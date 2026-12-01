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

import glob
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import Cython

import fast_numerical_integration
from hybrid_variational_compiler.kernels import c_identifier, generate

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


def cache_root():
    env = os.environ.get("HYBRID_VARIATIONAL_COMPILER_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "hybrid-variational-compiler"


def _fni_include():
    return os.path.dirname(os.path.dirname(fast_numerical_integration.__file__))


def _render(system, prefix, header_name, macros):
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


def _fingerprint(*texts):
    h = hashlib.sha256()
    pxd = Path(fast_numerical_integration.__file__).with_name("integrators.pxd")
    for part in (*texts, pxd.read_text(), Cython.__version__, sys.version, platform.machine(),
                 platform.system()):
        h.update(part.encode())
        h.update(b"\0")
    return h.hexdigest()


def _find_extension(directory, mod):
    hits = glob.glob(os.path.join(directory, mod + "*.so")) + glob.glob(
        os.path.join(directory, mod + "*.pyd"))
    return hits[0] if hits else None


def _compile(directory, mod, files, verbose):
    for fname, text in files.items():
        Path(directory, fname).write_text(text)
    proc = subprocess.run([sys.executable, "setup.py"], cwd=directory, capture_output=True,
                          text=True)
    if verbose:
        print(proc.stdout, proc.stderr, sep="\n")
    if proc.returncode != 0 or _find_extension(directory, mod) is None:
        log = (proc.stdout + "\n" + proc.stderr)[-8000:]
        raise BuildError(f"building {mod} failed in {directory}:\n{log}")


def _load(mod, path):
    if mod in sys.modules:
        return sys.modules[mod]
    spec = importlib.util.spec_from_file_location(mod, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[mod] = module
    return module


def build(system, *, cache_dir=None, force=False, verbose=False):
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
        tmp = tempfile.mkdtemp(prefix=mod + ".", dir=root)
        try:
            _compile(tmp, mod, {
                mod + ".pyx": wrapper,
                header_name: header,
                mod + "_kernels.c": source,
                "setup.py": _SETUP.format(mod=mod, fni_include=_fni_include()),
            }, verbose)
            try:
                os.rename(tmp, final)
            except OSError:              # another process finished first
                shutil.rmtree(tmp, ignore_errors=True)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        path = _find_extension(final, mod)
    module = _load(mod, path)
    return Kernels(system, module, prefix, header, source, Path(path))


class Kernels:
    """The compiled kernels of a :class:`~hybrid_variational_compiler.system.System`.

    The module's functions are attributes: ``rhs``, ``jacobian``, ``dfdp``,
    ``dfdt``, ``vjp``, ``jvp``, ``guards``, ``guard_gradient``, ``reset``,
    ``reset_jacobian``, ``propagate``, and the FNI ``OdeSystem`` ``Dynamics``.
    States, parameters and modes go in the orders of ``system.states``,
    ``system.params`` and ``system.modes``.
    """

    def __init__(self, system, module, prefix, header, source, path):
        self.system = system
        self.module = module
        self.prefix = prefix
        self.header = header
        self.source = source
        self.path = path

    def __getattr__(self, attr):
        if attr.startswith("_"):
            raise AttributeError(attr)
        value = getattr(self.module, attr)
        self.__dict__[attr] = value      # found once; a solve looks these up often
        return value

    def __repr__(self):
        return f"<Kernels {self.module.__name__} at {self.path}>"

    def write_c(self, directory):
        """Write the plain-C kernels (``<prefix>kernels.h`` / ``.c``) to ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stem = self.prefix + "kernels"
        source = self.source.replace(f'#include "{self.module.__name__}_kernels.h"',
                                     f'#include "{stem}.h"')
        (directory / f"{stem}.h").write_text(self.header)
        (directory / f"{stem}.c").write_text(source)
        return directory / f"{stem}.h", directory / f"{stem}.c"
