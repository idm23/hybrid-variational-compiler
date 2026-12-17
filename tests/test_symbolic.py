"""SymPy in and out of a graph: recording every supported function, Outlined steps,
and writing steps back out."""

import numpy as np
import pytest
import sympy as sp

from hybrid_variational_compiler import Graph, UnsupportedError

x, y, z = sp.symbols("x y z", real=True)
POINTS = [{"x": 0.3, "y": 1.7, "z": -0.4}, {"x": -1.1, "y": 0.6, "z": 0.9},
          {"x": 0.0, "y": 0.5, "z": 0.0}]

EXPRS = [
    sp.sin(x) * sp.cos(y) + sp.tan(z),
    sp.exp(x * y) / (1 + z ** 2) - sp.log(y),
    sp.sqrt(y) + y ** sp.Rational(3, 2) - y ** sp.Rational(-1, 2) + y ** 0.3,
    x ** 3 / y ** 2 + 2 ** z,
    sp.asin(x / 3) + sp.acos(z / 2) + sp.atan(y),
    sp.sinh(x) * sp.cosh(z) + sp.tanh(y),
    sp.atan2(y, x - 2) + sp.pi * sp.E,
    sp.Abs(x) + sp.Min(x, y, z) * sp.Max(x, y, z),
    sp.sign(x) + sp.sign(z) * y,
    sp.Heaviside(x - 0.1) * y,
    sp.Piecewise((x ** 2, x > y), (y, z <= 0), (z, True)),
]


def at(expr: sp.Basic, p: dict[str, float]) -> float:
    """``expr`` at the point ``p``, as a float."""
    value = expr.subs({x: p["x"], y: p["y"], z: p["z"]})
    assert isinstance(value, sp.Expr)
    return float(value)


@pytest.mark.parametrize("expr", EXPRS, ids=[str(i) for i in range(len(EXPRS))])
def test_recorded_expressions_evaluate_as_sympy(expr: sp.Expr) -> None:
    """Each recorded expression evaluates as SymPy evaluates it."""
    g = Graph()
    i = g.from_sympy(expr)
    for p in POINTS:
        ref = at(expr, p)
        assert g.evaluate([i], p)[0] == pytest.approx(ref, rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("expr", EXPRS[:7], ids=[str(i) for i in range(7)])
def test_derivatives_agree_with_sympy(expr: sp.Expr) -> None:
    """Each derivative on the graph matches SymPy's own."""
    g = Graph()
    i = g.from_sympy(expr)
    for s in (x, y, z):
        d = g.diff(i, s.name)
        ref = sp.diff(expr, s)
        for p in POINTS[:2]:
            want = at(ref, p)
            assert g.evaluate([d], p)[0] == pytest.approx(want, rel=1e-12, abs=1e-13)


def test_shared_subexpressions_are_recorded_once() -> None:
    """A subexpression already on the graph adds no steps."""
    g = Graph()
    e = sp.sin(x * y)
    a = g.from_sympy(e + x)
    n = len(g)
    b = g.from_sympy(e * z)
    assert len(g) == n + 2              # z and the product: sin(x y) is already there
    assert g.from_sympy(e + x) == a and b != a


def test_symbols_and_handlers() -> None:
    """Symbols can be mapped to other inputs, and unknown functions given a handler."""
    g = Graph()
    zi = g.input("z[0]")
    i = g.from_sympy(x * y, symbols={x: zi})
    assert g.input_names(i) == ["z[0]", "y"]
    twice = sp.Function("twice")
    j = g.from_sympy(twice(x) + 1, handlers={twice: lambda g, a: g.mul(g.const(2.0), a[0])})
    assert g.evaluate([j], {"x": 1.5})[0] == 4.0


@pytest.mark.parametrize("expr", [sp.floor(x), sp.I * x,
                                  sp.Piecewise((x, sp.Eq(x, y)), (y, True))])
def test_unsupported_expressions_raise(expr: sp.Expr) -> None:
    """An expression a graph cannot record raises instead of being approximated."""
    with pytest.raises(UnsupportedError):
        Graph().from_sympy(expr)


def test_outlined_steps_differentiate_and_substitute_in_sympy() -> None:
    """An outlined step behaves as its expression under SymPy's diff and subs."""
    g = Graph()
    i = g.from_sympy(sp.sin(x * y) * sp.exp(z))
    o = g.outlined(i)
    assert o.free_symbols == {x, y, z}
    p = {"x": 0.4, "y": -0.9, "z": 0.2}
    d = sp.diff(o, x)                      # another outlined step
    back = g.from_sympy(d)
    ref = at(sp.diff(sp.sin(x * y) * sp.exp(z), x), {"x": 0.4, "y": -0.9, "z": 0.2})
    assert g.evaluate([back], p)[0] == pytest.approx(ref, rel=1e-13)
    # Substituting into an outlined step substitutes into the step it stands for.
    sub = o.subs(y, 2 * x)
    j = g.from_sympy(sub)
    assert g.evaluate([j], p)[0] == pytest.approx(np.sin(2 * 0.4 ** 2) * np.exp(0.2))
    # And a derivative taken after the substitution is the total derivative.
    k = g.from_sympy(sp.diff(sub, x))
    h = 1e-6
    fd = (np.sin(2 * (0.4 + h) ** 2) - np.sin(2 * (0.4 - h) ** 2)) / (2 * h) * np.exp(0.2)
    assert g.evaluate([k], p)[0] == pytest.approx(fd, rel=1e-7)


def test_outlined_prints_as_its_c_local() -> None:
    """An outlined step prints in C as the local variable that holds it."""
    g = Graph()
    o = g.outlined(g.from_sympy(sp.sin(x) * y))
    assert sp.ccode(o + 1).startswith("o_")


def test_written_out_round_trips() -> None:
    """Writing a step out and evaluating it in SymPy gives the original values."""
    for expr in EXPRS:
        g = Graph()
        i = g.from_sympy(expr)
        back = g.to_sympy(i)
        for p in POINTS:
            assert at(back, p) == pytest.approx(at(expr, p), rel=1e-12, abs=1e-14)
