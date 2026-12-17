"""Quadratures: their values, their derivatives in forward and reverse mode (the limits'
included), nesting and substitution, SymPy in and out, and the C loops, whole and cut
into helper functions, against the graph."""

import ctypes
import math
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import sympy as sp

import hybrid_variational_compiler as hvc
from hybrid_variational_compiler import Graph, Node, cgen, gauss_legendre, periodic_nodes
from hybrid_variational_compiler.graph import FloatArray

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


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
        assert fn(xa.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                  out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == 0
        return out
    return call


def mean_square() -> tuple[Graph, Node]:
    """The mean over L of (a cos L + b sin 2L + c)^2 = a^2/2 + b^2/2 + c^2."""
    g = Graph()
    a, b, c, angle = g.vars("a b c L")
    nodes, weights = periodic_nodes(8)
    return g, hvc.quadrature((a * hvc.cos(angle) + b * hvc.sin(2 * angle) + c) ** 2, "L", nodes, weights)


def test_a_periodic_mean_and_its_derivatives() -> None:
    """A periodic mean and its derivatives match the closed form."""
    g, m = mean_square()
    vals = {"a": 0.7, "b": -1.3, "c": 0.4}
    assert g.evaluate([m.id], vals)[0] == pytest.approx(0.7 ** 2 / 2 + 1.3 ** 2 / 2 + 0.4 ** 2, rel=1e-14)
    assert g.input_names(m.id) == ["a", "b", "c"]
    want = [0.7, -1.3, 0.8]                       # a, b, 2c
    fwd = [g.diff(m.id, n) for n in "abc"]
    rev = g.gradient(m.id, list("abc"))
    assert g.evaluate(fwd, vals) == pytest.approx(want, rel=1e-13)
    assert g.evaluate(rev, vals) == pytest.approx(want, rel=1e-13)
    jvp = g.jvp([m.id], {"a": g.const(1.0), "c": g.const(2.0)})
    assert g.evaluate(jvp, vals)[0] == pytest.approx(0.7 + 2 * 0.8, rel=1e-13)
    # second derivatives: the Hessian is diag(1, 1, 2), in either mode
    hessian = g.jacobian(fwd, list("abc"), mode="forward")
    hessian_rev = g.jacobian(rev, list("abc"), mode="reverse")
    assert np.array(g.evaluate([h for row in hessian for h in row], vals)) == pytest.approx(
        np.diag([1.0, 1.0, 2.0]).ravel(), abs=1e-13)
    assert np.array(g.evaluate([h for row in hessian_rev for h in row], vals)) == pytest.approx(
        np.diag([1.0, 1.0, 2.0]).ravel(), abs=1e-13)


def test_moving_limits_give_leibniz_rule() -> None:
    """int_a^b x^3 y dx over fixed Gauss nodes s, x = a + (b - a) s: the chain rule through
    the limits is d/db = b^3 y, d/da = -a^3 y, exactly (the rule is exact for cubics)."""
    g = Graph()
    a, b, y, s = g.vars("a b y s")
    x = a + (b - a) * s
    nodes, weights = gauss_legendre(3)
    integral = hvc.quadrature(x ** 3 * y * (b - a), "s", nodes, weights)
    vals = {"a": 0.3, "b": 1.7, "y": 2.5}
    assert g.evaluate([integral.id], vals)[0] == pytest.approx((1.7 ** 4 - 0.3 ** 4) / 4 * 2.5, rel=1e-14)
    grad = g.gradient(integral.id, ["a", "b", "y"])
    assert g.evaluate(grad, vals) == pytest.approx([-0.3 ** 3 * 2.5, 1.7 ** 3 * 2.5, (1.7 ** 4 - 0.3 ** 4) / 4],
                                                   rel=1e-13)
    assert g.evaluate([g.diff(integral.id, "b")], vals)[0] == pytest.approx(1.7 ** 3 * 2.5, rel=1e-13)


def nested() -> tuple[Graph, Node]:
    """The mean over u and v of a sin(u + c v)^2 cos(v)^2 + b u: nested quadratures, the inner
    one's body depending on the outer's bound input."""
    g = Graph()
    a, b, c, u, v = g.vars("a b c u v")
    nu, wu = gauss_legendre(6)
    nv, wv = periodic_nodes(10)
    inner = hvc.quadrature(a * hvc.sin(u + c * v) ** 2 * hvc.cos(v) ** 2, "v", nv, wv)
    return g, hvc.quadrature(inner + b * u, "u", nu, wu)


def _brute(a: float, b: float, c: float) -> float:
    nu, wu = gauss_legendre(6)
    nv, wv = periodic_nodes(10)
    return sum(wi * (sum(wj * a * math.sin(ui + c * vj) ** 2 * math.cos(vj) ** 2
                         for vj, wj in zip(nv, wv, strict=True))
                     + b * ui) for ui, wi in zip(nu, wu, strict=True))


def test_nested_quadratures() -> None:
    """A quadrature inside another matches a brute-force sum, derivatives included."""
    g, mean = nested()
    vals = {"a": 1.3, "b": -0.4, "c": 0.8}
    assert g.evaluate([mean.id], vals)[0] == pytest.approx(_brute(1.3, -0.4, 0.8), rel=1e-14)
    h = 1e-6
    fd = [(_brute(*[x + h * (k == j) for k, x in enumerate((1.3, -0.4, 0.8))])
           - _brute(*[x - h * (k == j) for k, x in enumerate((1.3, -0.4, 0.8))])) / (2 * h) for j in range(3)]
    assert g.evaluate(g.gradient(mean.id, list("abc")), vals) == pytest.approx(fd, rel=1e-8)
    assert g.evaluate([g.diff(mean.id, n) for n in "abc"], vals) == pytest.approx(fd, rel=1e-8)


def test_substitution_reaches_into_the_body_and_the_bound_input_is_kept() -> None:
    """Free inputs of the body can be replaced; the bound one cannot."""
    g, m = mean_square()
    r = g.var("r")
    (sub,) = g.substitute([m.id], {"c": (r * r).id})
    assert g.input_names(sub) == ["a", "b", "r"]
    assert g.evaluate([sub], {"a": 0.7, "b": -1.3, "r": 0.5})[0] == pytest.approx(
        0.7 ** 2 / 2 + 1.3 ** 2 / 2 + 0.25 ** 2, rel=1e-14)
    with pytest.raises(ValueError, match="bound"):
        g.substitute([m.id], {"L": g.const(0.0)})
    # a body that does not depend on the bound input: the weights' sum times it
    a = g.var("a")
    assert g.quadrature(a.id, "L", [0.0, 1.0], [0.25, 0.5]) == g.mul(g.const(0.75), a.id)


def test_sympy_in_and_out() -> None:
    """A quadrature writes out to SymPy and differentiates there as an outlined step."""
    g, m = mean_square()
    written = g.to_sympy(m.id)
    a, b, c = sp.symbols("a b c")
    value = written.subs({a: 0.7, b: -1.3, c: 0.4})
    assert isinstance(value, sp.Expr)
    assert float(value) == pytest.approx(0.7 ** 2 / 2 + 1.3 ** 2 / 2 + 0.16)
    o = g.outlined(m.id)
    assert o.args[1:] == tuple(g.symbols.get(n) or sp.Symbol(n) for n in "abc")
    d = sp.diff(o, o.args[1])
    assert g.evaluate([g.from_sympy(d)], {"a": 0.7, "b": -1.3, "c": 0.4})[0] == pytest.approx(0.7)


def a_program() -> tuple[Graph, list[int]]:
    """Quadratures over the same nodes (one loop), one that needs another (two loops), a
    nested pair, a moving-limit integral, and their gradients."""
    g = Graph()
    a, b, c, angle, s = g.vars("a b c L s")
    nodes, weights = periodic_nodes(12)
    m1 = hvc.quadrature(hvc.exp(a * hvc.cos(angle)) * b, "L", nodes, weights)
    m2 = hvc.quadrature(hvc.sin(angle + c) ** 2 * a, "L", nodes, weights)
    m3 = hvc.quadrature(hvc.cos(angle) * m1 + c, "L", nodes, weights)         # needs m1: its own loop
    x = a + (b - a) * s
    gn, gw = gauss_legendre(5)
    f = hvc.quadrature(hvc.sin(x) * (b - a), "s", gn, gw)
    outs = [m1, m2, m3, f, m1 * m2 + f]
    outs += [g.node(i) for i in g.gradient((m1 * m2 + m3 * f).id, list("abc"))]
    return g, [o.id for o in outs]


@pytest.mark.skipif(CC is None, reason="no C compiler")
@pytest.mark.parametrize("chunk", [cgen.CHUNK, 4])
def test_c_loops_match_the_graph(tmp_path: Path, chunk: int) -> None:
    """The printed loops compute what the graph evaluates to, whole or split into helpers."""
    g, outs = a_program()
    names = {"a": "x[0]", "b": "x[1]", "c": "x[2]"}
    params = [("const double*", "x"), ("double*", "out")]
    source = cgen.function(g, "f", params, names, [(f"out[{k}]", s) for k, s in enumerate(outs)],
                           chunk=chunk)
    assert "for (int i" in source
    if chunk == 4:
        assert "static void f_h_1(" in source
    f = compile_function(tmp_path, source)
    rng = np.random.default_rng(1)
    for _ in range(10):
        p = rng.uniform([-1, 0.2, -1], [1, 2, 1])
        want = np.array(g.evaluate(outs, dict(zip("abc", p, strict=True))), dtype=float)
        assert f(p, len(outs)) == pytest.approx(want, rel=1e-12, abs=1e-13)


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_c_nested_loops(tmp_path: Path) -> None:
    """Nested quadratures print as nested loops with the same values."""
    g, mean = nested()
    outs = [mean.id, *g.gradient(mean.id, list("abc"))]
    names = {"a": "x[0]", "b": "x[1]", "c": "x[2]"}
    params = [("const double*", "x"), ("double*", "out")]
    source = cgen.function(g, "f", params, names, [(f"out[{k}]", s) for k, s in enumerate(outs)])
    f = compile_function(tmp_path, source)
    want = np.array(g.evaluate(outs, {"a": 1.3, "b": -0.4, "c": 0.8}), dtype=float)
    assert f([1.3, -0.4, 0.8], len(outs)) == pytest.approx(want, rel=1e-13)


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_a_system_with_averaged_rates(tmp_path: Path) -> None:
    """x' = -mean_L(k x (1 + e cos L)^2): the averaged rate k x (1 + e^2/2), its kernels'
    Jacobians and a propagation."""
    g = Graph()
    x, k, e, angle = g.vars("x k e L")
    nodes, weights = periodic_nodes(6)
    rate = -hvc.quadrature(k * x * (1 + e * hvc.cos(angle)) ** 2, "L", nodes, weights)
    sysm = hvc.System(g, ["x"], [rate.id], params=["k", "e"], name="test_averaged")
    kern = sysm.compile(cache_dir=tmp_path)
    p = np.array([0.3, 0.5])
    assert kern.rhs(0.0, np.array([2.0]), p) == pytest.approx([-0.3 * 2.0 * 1.125], rel=1e-14)
    assert kern.jacobian(0.0, np.array([2.0]), p) == pytest.approx(np.array([[-0.3 * 1.125]]), rel=1e-14)
    assert kern.dfdp(0.0, np.array([2.0]), p) == pytest.approx(np.array([[-2.0 * 1.125, -0.3 * 2.0 * 0.5]]), rel=1e-13)
    out = kern.propagate(0.0, np.array([2.0]), 3.0, p, rtol=1e-12, atol=1e-14)
    assert out.x == pytest.approx([2.0 * math.exp(-0.3 * 1.125 * 3.0)], rel=1e-10)
