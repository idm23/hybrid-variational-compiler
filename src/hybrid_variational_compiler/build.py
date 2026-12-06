"""Compile a system's kernels into an importable module, with a cache.

:func:`build` prints a :class:`~hybrid_variational_compiler.system.System` as C
(:mod:`~hybrid_variational_compiler.kernels`) and adds a Cython wrapper that
plugs the kernels into fast-numerical-integration's GIL-free C API. It
compiles both and returns :class:`Kernels`.

Builds are cached by a hash of the generated code and of the toolchain
(Python, Cython, FNI's ``.pxd``): the first build of a system takes seconds,
and later calls, in this process or another, load the cached module. The cache
lives in ``$HYBRID_VARIATIONAL_COMPILER_CACHE``, or else
``$XDG_CACHE_HOME/hybrid-variational-compiler``
(``~/.cache/hybrid-variational-compiler``).

A C compiler is required, as for any Cython extension.
"""

import hashlib
import importlib.util
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Protocol, TypedDict, cast

import fast_numerical_integration
import numpy as np
import numpy.typing as npt
from fast_numerical_integration.integrators import OdeSystem

from hybrid_variational_compiler.graph import FloatArray
from hybrid_variational_compiler.kernels import c_identifier, generate
from hybrid_variational_compiler.system import System

logger = logging.getLogger(__name__)

_TEMPLATE = Path(__file__).with_name("wrapper_template.pyx")

_SETUP = '''\
import os

from concurrent.futures import ThreadPoolExecutor

from Cython.Build import cythonize
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

MOD = {mod!r}
FNI_INCLUDE = {fni_include!r}
# No FMA contraction, as in fast-numerical-integration, so results do not depend on the
# compiler's choice to fuse multiply-adds. The kernels are the hot code; the wrapper is
# argument handling and takes far longer to optimize, and -O1 runs as fast there. No debug
# info: Python's own flags would ask for it.
if os.name == "nt":
    KERNELS, WRAPPER = ["/O2", "/fp:precise"], ["/O1", "/fp:precise"]
else:
    KERNELS = ["-O3", "-g0", "-ffp-contract=off"]
    WRAPPER = ["-O1", "-g0", "-ffp-contract=off"]


class Build(build_ext):
    """The kernels with their own flags, alongside the wrapper."""

    def build_extension(self, ext):
        compiler, link = self.compiler, self.compiler.link_shared_object
        with ThreadPoolExecutor(1) as pool:
            kernels = pool.submit(compiler.compile, [MOD + "_kernels.c"],
                                  output_dir=self.build_temp, extra_postargs=KERNELS)
            compiler.link_shared_object = lambda objects, *args, **kwargs: link(
                [*objects, *kernels.result()], *args, **kwargs)
            super().build_extension(ext)


ext = Extension(MOD, [MOD + ".pyx"], extra_compile_args=WRAPPER)
setup(
    name=MOD,
    ext_modules=cythonize([ext], include_path=[FNI_INCLUDE], quiet=True,
                          compiler_directives={{"language_level": 3}}),
    cmdclass={{"build_ext": Build}},
    script_args=["build_ext", "--inplace"],
)
'''


class BuildError(RuntimeError):
    """The generated kernels failed to compile; the message holds the build log."""


class Propagated(TypedDict):
    """What :meth:`KernelModule.propagate` returns."""

    t: float
    x: FloatArray
    mode: FloatArray
    Phi: FloatArray | None
    Psi: FloatArray | None
    event_t: FloatArray
    event_k: npt.NDArray[np.intp]
    status: int
    nfev: int


class KernelModule(Protocol):
    """The compiled module of a system's kernels (``wrapper_template.pyx``)."""

    __name__: str
    N_STATES: int
    N_PARAMS: int
    N_MODES: int
    N_EVENTS: int
    N_PHI: int
    SPARSE_STM: bool
    NAME: str
    STATE_NAMES: tuple[str, ...]
    PARAM_NAMES: tuple[str, ...]
    MODE_NAMES: tuple[str, ...]
    EVENT_NAMES: tuple[str, ...]
    STATUS_FAILED: int
    STATUS_FINISHED: int
    STATUS_TERMINAL: int
    STATUS_EVENT_LIMIT: int
    STATUS_ZENO: int
    STATUS_JUMP_FAILED: int
    #: ``Dynamics(params=None, mode=None)``: the system at a fixed mode, as an FNI ``OdeSystem``.
    Dynamics: Callable[..., OdeSystem]

    def rhs(self, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
            mode: npt.ArrayLike | None = None) -> FloatArray: ...
    def jacobian(self, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
                 mode: npt.ArrayLike | None = None) -> FloatArray: ...
    def dfdp(self, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
             mode: npt.ArrayLike | None = None) -> FloatArray: ...
    def dfdt(self, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
             mode: npt.ArrayLike | None = None) -> FloatArray: ...
    def vjp(self, t: float, x: npt.ArrayLike, w: npt.ArrayLike, params: npt.ArrayLike | None = None,
            mode: npt.ArrayLike | None = None) -> tuple[FloatArray, FloatArray]: ...
    def jvp(self, t: float, x: npt.ArrayLike, v: npt.ArrayLike, params: npt.ArrayLike | None = None,
            mode: npt.ArrayLike | None = None) -> FloatArray: ...
    def guards(self, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
               mode: npt.ArrayLike | None = None) -> FloatArray: ...
    def guard_gradient(self, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
                       mode: npt.ArrayLike | None = None) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    def reset(self, k: int, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
              mode: npt.ArrayLike | None = None) -> FloatArray: ...
    def reset_jacobian(self, k: int, t: float, x: npt.ArrayLike, params: npt.ArrayLike | None = None,
                       mode: npt.ArrayLike | None = None) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    def phi_indices(self) -> npt.NDArray[np.intp]: ...
    def propagate(self, t0: float, x0: npt.ArrayLike, t1: float, params: npt.ArrayLike | None = None,
                  mode: npt.ArrayLike | None = None, *, stm: bool = False, sensitivities: bool = False,
                  method: str = "DOP853", rtol: float = 1e-10, atol: float = 1e-12,
                  stm_rtol: float | None = None, stm_atol: float | None = None, max_events: int = 10000,
                  first_step: float | None = None, max_step: float | None = None,
                  event_detection: str = "endpoints", n_interior: int = 4,
                  step_to_event: bool = False) -> Propagated: ...


def cache_root() -> Path:
    env = os.environ.get("HYBRID_VARIATIONAL_COMPILER_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or Path("~").expanduser() / ".cache"
    return Path(base) / "hybrid-variational-compiler"


def _fni_include() -> str:
    return str(Path(fast_numerical_integration.__file__).parent.parent)


def _render(system: System, prefix: str, header_name: str, macros: Mapping[str, int]) -> str:
    values = {
        "name!r": repr(system.name),
        "header": header_name,
        "P": prefix,
        "state_names": repr(tuple(system.states)),
        "param_names": repr(tuple(system.params)),
        "mode_names": repr(tuple(system.modes)),
        "event_names": repr(tuple(e.name or f"event_{k}" for k, e in enumerate(system.events))),
    }
    for key in ("NX", "NP", "NM", "NE", "NPHI", "SPARSE"):
        values[key] = str(macros[key])
    for key in ("NX", "NP", "NM", "NE"):
        values[key + "1"] = str(max(macros[key], 1))
    text = _TEMPLATE.read_text()
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def _fingerprint(*texts: str) -> str:
    h = hashlib.sha256()
    pxd = Path(fast_numerical_integration.__file__).with_name("integrators.pxd")
    for part in (*texts, pxd.read_text(), version("Cython"), sys.version, platform.machine(),
                 platform.system()):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def _find_extension(directory: Path, mod: str) -> Path | None:
    hits = sorted(directory.glob(mod + "*.so")) + sorted(directory.glob(mod + "*.pyd"))
    return hits[0] if hits else None


def _compile(directory: Path, mod: str, files: Mapping[str, str], verbose: bool) -> None:
    for fname, text in files.items():
        (directory / fname).write_text(text)
    proc = subprocess.run([sys.executable, "setup.py"], cwd=directory, capture_output=True,
                          text=True, check=False)
    if verbose:
        logger.info("building %s:\n%s\n%s", mod, proc.stdout, proc.stderr)
    if proc.returncode != 0 or _find_extension(directory, mod) is None:
        log = (proc.stdout + "\n" + proc.stderr)[-8000:]
        raise BuildError(f"building {mod} failed in {directory}:\n{log}")


def _load(mod: str, path: Path) -> ModuleType:
    if mod in sys.modules:
        return sys.modules[mod]
    spec = importlib.util.spec_from_file_location(mod, path)
    if spec is None or spec.loader is None:
        raise BuildError(f"{path} cannot be imported as {mod}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[mod] = module
    return module


def build(system: System, *, cache_dir: str | Path | None = None, force: bool = False,
          verbose: bool = False) -> "Kernels":
    """Generate, compile (or load from the cache) and return the kernels of ``system``."""
    ident = c_identifier(system.name)
    prefix, header, source, macros = generate(system, ident)
    probe = "hvc_" + ident
    wrapper = _render(system, prefix, probe + "_kernels.h", macros)
    key = _fingerprint(header, source, wrapper, _SETUP)
    mod = f"hvc_{ident}_{key[:16]}"
    header_name = mod + "_kernels.h"
    wrapper = wrapper.replace(probe + "_kernels.h", header_name)
    source = source.replace("{header}", header_name)

    root = Path(cache_dir) if cache_dir is not None else cache_root()
    root.mkdir(parents=True, exist_ok=True)
    final = root / mod
    path = None if force else _find_extension(final, mod)
    if path is None:
        if force and final.exists():
            shutil.rmtree(final)
        tmp = Path(tempfile.mkdtemp(prefix=mod + ".", dir=root))
        try:
            _compile(tmp, mod, {
                mod + ".pyx": wrapper,
                header_name: header,
                mod + "_kernels.c": source,
                "setup.py": _SETUP.format(mod=mod, fni_include=_fni_include()),
            }, verbose)
            try:
                tmp.rename(final)
            except OSError:              # another process finished first
                shutil.rmtree(tmp, ignore_errors=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        path = _find_extension(final, mod)
        if path is None:
            raise BuildError(f"building {mod} left no extension module in {final}")
    module = cast(KernelModule, _load(mod, path))
    return Kernels(system, module, prefix, header, source, path)


class Kernels:
    """The compiled kernels of a :class:`~hybrid_variational_compiler.system.System`.

    The module's functions are attributes: ``rhs``, ``jacobian``, ``dfdp``,
    ``dfdt``, ``vjp``, ``jvp``, ``guards``, ``guard_gradient``, ``reset``,
    ``reset_jacobian``, ``phi_indices``, ``propagate``, and the FNI ``OdeSystem``
    ``Dynamics``; ``module`` has the rest (:class:`KernelModule`). States, parameters
    and modes go in the orders of ``system.states``, ``system.params`` and
    ``system.modes``.
    """

    def __init__(self, system: System, module: KernelModule, prefix: str, header: str, source: str,
                 path: Path) -> None:
        self.system = system
        self.module = module
        self.prefix = prefix
        self.header = header
        self.source = source
        self.path = path
        # the module's own functions, found once: a solve calls these often
        self.rhs = module.rhs
        self.jacobian = module.jacobian
        self.dfdp = module.dfdp
        self.dfdt = module.dfdt
        self.vjp = module.vjp
        self.jvp = module.jvp
        self.guards = module.guards
        self.guard_gradient = module.guard_gradient
        self.reset = module.reset
        self.reset_jacobian = module.reset_jacobian
        self.phi_indices = module.phi_indices
        self.propagate = module.propagate
        self.Dynamics = module.Dynamics

    def __repr__(self) -> str:
        return f"<Kernels {self.module.__name__} at {self.path}>"

    def write_c(self, directory: str | Path) -> tuple[Path, Path]:
        """Write the plain-C kernels (``<prefix>kernels.h`` / ``.c``) to ``directory``."""
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        stem = self.prefix + "kernels"
        source = self.source.replace(f'#include "{self.module.__name__}_kernels.h"',
                                     f'#include "{stem}.h"')
        (out / f"{stem}.h").write_text(self.header)
        (out / f"{stem}.c").write_text(source)
        return out / f"{stem}.h", out / f"{stem}.c"
