"""Generated C, compiled with the system compiler and called through ctypes, against the
graph's own evaluation."""

import ctypes
import math
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

import hybrid_variational_compiler as hvc
from hybrid_variational_compiler import Extern, Graph, cgen
from hybrid_variational_compiler.graph import FloatArray
from hybrid_variational_compiler.rewrite import Rewriter, Rewritten, available

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
pytestmark = pytest.mark.skipif(CC is None, reason="no C compiler")

HYPOT3 = Extern(
    "hypot3", 3, lambda a, b, c: np.sqrt(a * a + b * b + c * c),
    lambda g, args: [g.div(a, g.call(HYPOT3, args)) for a in args],
    c_source="static double hypot3(double a, double b, double c) "
             "{ return sqrt(a * a + b * b + c * c); }")


def compile_function(tmp_path: Path, source: str, name: str = "f") -> Callable[[npt.ArrayLike, int], FloatArray]:
    """Compile C source and return a Python callable ``(x, n_out) -> outputs`` for one of its functions."""
    assert CC is not None
    c = tmp_path / f"{name}.c"
    so = tmp_path / f"{name}.so"
    c.write_text("#include <math.h>\n\n" + source)
    subprocess.run([CC, "-O1", "-shared", "-fPIC", "-o", str(so), str(c), "-lm"], check=True)
    fn = getattr(ctypes.CDLL(str(so)), name)
    fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    fn.restype = ctypes.c_int

    def call(x: npt.ArrayLike, n_out: int) -> FloatArray:
        xa = np.ascontiguousarray(x, dtype=float)
        out = np.zeros(n_out)
        rc = fn(xa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
        assert rc == 0
        return out
    return call


def a_program() -> tuple[Graph, list[int]]:
    """A graph that uses every operation, and the steps of its outputs."""
    g = Graph()
    x = g.vars("a b c")
    a, b, c = x
    outs = [
        hvc.sin(a) * hvc.cos(b) + hvc.tan(c), hvc.exp(a * b) / (1 + c ** 2) - hvc.log(b),
        hvc.sqrt(b) + b ** 2.5 + b ** 0.3, hvc.asin(a / 3) + hvc.acos(c / 2) + hvc.atan(b),
        hvc.sinh(a) * hvc.cosh(c) + hvc.tanh(b), hvc.atan2(b, a - 2), abs(c) - abs(a),
        hvc.where(a - b, a * a, b), hvc.minimum(a, c) + hvc.maximum(b, c),
        HYPOT3(a, b, c) * a, g.constant(-2.5) * a,
    ]
    outs += [g.node(i) for i in g.gradient(outs[-2].id, ["a", "b", "c"])]
    return g, [o.id for o in outs]


@pytest.mark.parametrize("chunk", [cgen.CHUNK, 3])
def test_c_matches_the_graph(tmp_path: Path, chunk: int) -> None:
    """The printed C computes what the graph evaluates to, in one function or split into helpers."""
    g, outs = a_program()
    names = {"a": "x[0]", "b": "x[1]", "c": "x[2]"}
    params = [("const double*", "x"), ("double*", "out")]
    source = "\n\n".join([*cgen.extern_sources(g, outs), cgen.function(
        g, "f", params, names, [(f"out[{k}]", s) for k, s in enumerate(outs)], chunk=chunk)])
    if chunk == 3:
        assert "static void f_h_0(" in source
    f = compile_function(tmp_path, source)
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.uniform([-1, 0.2, -1], [1, 2, 1])
        want = np.array(g.evaluate(outs, dict(zip("abc", p, strict=True))), dtype=float)
        assert f(p, len(outs)) == pytest.approx(want, rel=1e-13, abs=1e-14)


def test_literals() -> None:
    """Constants print as C doubles, the infinite and undefined ones included."""
    assert cgen.literal(1.5) == "1.5"
    assert cgen.literal(-2.0) == "(-2.0)"
    assert cgen.literal(math.inf) == "HUGE_VAL" and cgen.literal(-math.inf) == "(-HUGE_VAL)"
    assert cgen.literal(math.nan) == "NAN"


def test_extern_sources_are_emitted_once() -> None:
    """An extern that several steps call is defined once."""
    g, outs = a_program()
    assert cgen.extern_sources(g, outs) == [HYPOT3.c_source]


def test_shared_c_is_emitted_once_before_the_externs(tmp_path: Path) -> None:
    """Two externs on one table: the table once, first; and the C computes."""
    table = "static const double scale_table[2] = {2.0, 3.0};"
    scaled = [Extern(f"scaled{i}", 1, lambda x, i=i: (2.0, 3.0)[i] * x, lambda g, args: [g.const(1.0)],
                     c_source=f"static double scaled{i}(double x) {{ return scale_table[{i}] * x; }}",
                     c_shared=table) for i in range(2)]
    g = Graph()
    x = g.input("x")
    out = g.add(g.call(scaled[0], [x]), g.call(scaled[1], [x]))
    sources = cgen.extern_sources(g, [out])
    assert sources[0] == table and len(sources) == 3 and sources.count(table) == 1
    params = [("const double*", "x"), ("double*", "out")]
    source = "\n\n".join([*sources, cgen.function(g, "f", params, {"x": "x[0]"}, [("out[0]", out)])])
    assert compile_function(tmp_path, source)([1.5], 1) == pytest.approx([7.5])


@pytest.mark.skipif(not available(), reason="egglog is not installed (Python 3.12 or later)")
def test_rewritten_c_matches_the_graph(tmp_path: Path) -> None:

    """C printed through a rewriter still computes the original outputs."""
    g = Graph()
    a, b, c = g.vars("a b c")
    outs = [(a * b + a * c).id, (hvc.sin(a) * b - hvc.sin(a) * c).id,
            (hvc.exp(b) / (1 + c ** 2) - hvc.log(b)).id, hvc.where(a - b, a * a, b).id]
    names = {"a": "x[0]", "b": "x[1]", "c": "x[2]"}
    params = [("const double*", "x"), ("double*", "out")]
    rewriter = Rewriter()
    source = cgen.function(g, "f", params, names, [(f"out[{k}]", s) for k, s in enumerate(outs)],
                           rewriter=rewriter)
    assert any(isinstance(r, Rewritten) for _, r in rewriter.done.values())
    f = compile_function(tmp_path, source)
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.uniform([-1, 0.2, -1], [1, 2, 1])
        want = np.array(g.evaluate(outs, dict(zip("abc", p, strict=True))), dtype=float)
        assert f(p, len(outs)) == pytest.approx(want, rel=1e-12, abs=1e-13)
