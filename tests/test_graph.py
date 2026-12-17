"""Graphs: recording, folding, evaluation, and derivatives in forward and reverse mode,
checked against NumPy and central differences."""

import time
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pytest

import hybrid_variational_compiler as hvc
from hybrid_variational_compiler import Extern, Graph, Node
from hybrid_variational_compiler.graph import Numeric

Point = Mapping[str, float]


def central(fn: Callable[[dict[str, float]], float], x: Point, h: float = 1e-6) -> dict[str, float]:
    """Central difference of ``fn`` (a function of a dict) along each input."""
    out = {}
    for k in x:
        hi, lo = dict(x), dict(x)
        hi[k] += h
        lo[k] -= h
        out[k] = (fn(hi) - fn(lo)) / (2 * h)
    return out


def value_of(g: Graph, f: int) -> Callable[[Point], float]:
    """Step ``f``'s value at a point, as a float."""
    def value(p: Point) -> float:
        return float(np.asarray(g.evaluate([f], p)[0]))
    return value


def check_derivatives(g: Graph, f: int, point: Point, rtol: float = 1e-6, atol: float = 1e-8) -> None:
    """diff, jvp, vjp and the Jacobian of ``f`` against central differences."""
    names = list(point)
    fd = central(value_of(g, f), point)
    by_diff = g.evaluate([g.diff(f, n) for n in names], point)
    by_vjp = g.evaluate(g.vjp([f], [g.one], names), point)
    seeds = {n: g.input(f"d_{n}") for n in names}
    tangent = g.jvp([f], seeds)[0]
    for n in names:
        assert by_diff[names.index(n)] == pytest.approx(fd[n], rel=rtol, abs=atol), n
        assert by_vjp[names.index(n)] == pytest.approx(fd[n], rel=rtol, abs=atol), n
        unit = {**point, **{f"d_{m}": float(m == n) for m in names}}
        assert g.evaluate([tangent], unit)[0] == pytest.approx(fd[n], rel=rtol, abs=atol), n


UNARY = [  # (function, NumPy, a point inside its domain)
    (hvc.sqrt, np.sqrt, 1.7), (hvc.sin, np.sin, 0.4), (hvc.cos, np.cos, 0.4),
    (hvc.tan, np.tan, 0.4), (hvc.exp, np.exp, 0.4), (hvc.log, np.log, 1.7),
    (hvc.asin, np.arcsin, 0.3), (hvc.acos, np.arccos, 0.3), (hvc.atan, np.arctan, 0.4),
    (hvc.sinh, np.sinh, 0.4), (hvc.cosh, np.cosh, 0.4), (hvc.tanh, np.tanh, 0.4),
    (abs, np.abs, -0.4), (abs, np.abs, 0.4),
]


@pytest.mark.parametrize("fn, ref, x0", UNARY)
def test_unary_values_and_derivatives(fn: Callable[[Node], Node], ref: Callable[[float], float],
                                      x0: float) -> None:
    """Each unary function matches its reference, and its derivatives match differences."""
    g = Graph()
    x, y = g.vars("x y")
    f = fn(x * y)                       # composed, so the chain rule is exercised
    assert g.evaluate([f.id], {"x": x0, "y": 1.0})[0] == pytest.approx(ref(x0))
    check_derivatives(g, f.id, {"x": x0, "y": 1.0})


@pytest.mark.parametrize("build, ref", [
    (lambda x, y: x / y, lambda x, y: x / y),
    (lambda x, y: x ** y, lambda x, y: x ** y),
    (lambda x, y: x ** 3, lambda x, y: x ** 3),
    (lambda x, y: x ** -2, lambda x, y: x ** -2.0),
    (lambda x, y: x ** 2.5, lambda x, y: x ** 2.5),
    (lambda x, y: x ** -1.5, lambda x, y: x ** -1.5),
    (lambda x, y: x ** 0.3, lambda x, y: x ** 0.3),
    (lambda x, y: 2.0 ** y, lambda x, y: 2.0 ** y),
    (lambda x, y: hvc.atan2(y, x - 2), lambda x, y: np.arctan2(y, x - 2)),
    (lambda x, y: hvc.where(x - y, x * x, y), lambda x, y: np.where(x >= y, x * x, y)),
    (lambda x, y: hvc.minimum(x, y), np.minimum),
    (lambda x, y: hvc.maximum(x, y), np.maximum),
])
def test_binary_values_and_derivatives(build: Callable[[Node, Node], Node],
                                       ref: Callable[[float, float], Numeric]) -> None:
    """Each binary function matches its reference, and its derivatives match differences."""
    g = Graph()
    x, y = g.vars("x y")
    f = build(x, y)
    for point in ({"x": 1.3, "y": 0.7}, {"x": 0.6, "y": 1.9}):
        assert g.evaluate([f.id], point)[0] == pytest.approx(ref(point["x"], point["y"]))
        check_derivatives(g, f.id, point)


def test_equal_steps_merge_and_constants_fold() -> None:
    """Recording the same value twice gives one step, and arithmetic on constants gives a constant."""
    g = Graph()
    x, y = g.vars("x y")
    assert (x * y).id == (y * x).id
    assert (x + y).id == (y + x).id
    assert (x - x).id == g.zero
    assert (0 * x).id == g.zero and (1 * x).id == x.id
    assert (x - y).id == (-(y - x)).id
    assert hvc.sin(g.constant(0.0)).id == g.zero
    assert g.value((g.constant(2.0) ** 3).id) == 8.0
    assert hvc.where(g.constant(-1.0), x, y).id == y.id
    assert abs(hvc.sqrt(x)).id == hvc.sqrt(x).id
    n = len(g)
    _ = x * y + hvc.sin(x * y)
    _ = x * y + hvc.sin(x * y)
    assert len(g) == n + 2              # sin(x y) and the sum, once


def test_numbers_are_constants_not_step_ids() -> None:
    """A plain integer passed to a function is a number, not the step of that id."""
    g = Graph()
    x, _ = g.vars("x y")
    f = hvc.where(x, 2, 0) + hvc.atan2(1, x)
    assert g.evaluate([f.id], {"x": 0.5, "y": 9.0})[0] == pytest.approx(2 + np.arctan2(1, 0.5))


def test_evaluate_broadcasts_over_arrays() -> None:
    """One evaluation over arrays gives the value at every point."""
    g = Graph()
    x, y = g.vars("x y")
    f = hvc.where(x - y, hvc.sin(x), y * y)
    xs, ys = np.linspace(-1, 1, 7), np.linspace(1, -1, 7)
    out = g.evaluate([f.id], {"x": xs, "y": ys})[0]
    assert out == pytest.approx(np.where(xs >= ys, np.sin(xs), ys * ys))


def test_jacobian_modes_agree_and_skip_structural_zeros() -> None:
    """Forward, reverse and automatic Jacobians agree, with zeros outside the structure."""
    g = Graph()
    x = g.vars("x0 x1 x2 x3")
    outs = [x[0] * x[1], hvc.sin(x[1]) + x[2] ** 2, hvc.exp(x[0] - x[3]), x[2] / x[3]]
    ids = [o.id for o in outs]
    names = [f"x{i}" for i in range(4)]
    point = dict(zip(names, [0.3, -0.7, 1.1, 0.9], strict=True))
    pattern = g.structure(ids, names)
    assert pattern.tolist() == [[1, 1, 0, 0], [0, 1, 1, 0], [1, 0, 0, 1], [0, 0, 1, 1]]
    ref = None
    for mode in ("forward", "reverse", "auto"):
        jac = g.jacobian(ids, names, mode=mode)
        values = np.array([g.evaluate(row, point) for row in jac], dtype=float)
        assert all(jac[i][j] == g.zero for i, j in zip(*np.nonzero(~pattern), strict=True))
        if ref is None:
            ref = values
        assert values == pytest.approx(ref, rel=1e-14, abs=0)
    assert ref is not None
    for i, f in enumerate(ids):
        fd = central(value_of(g, f), point)
        assert ref[i] == pytest.approx([fd[n] for n in names], rel=1e-6, abs=1e-9)


def test_vjp_is_the_transposed_jacobian_times_the_cotangents() -> None:
    """One reverse pass equals the Jacobian transposed times the cotangents."""
    g = Graph()
    x = g.vars("a b c")
    w = g.vars("wa wb")
    outs = [x[0] * x[1] * x[2], hvc.cos(x[0]) * x[2]]
    names = ["a", "b", "c"]
    vjp = g.vjp([o.id for o in outs], [v.id for v in w], names)
    jac = g.jacobian([o.id for o in outs], names)
    point = {"a": 0.4, "b": 1.2, "c": -0.8, "wa": 0.7, "wb": -1.3}
    jac_values = np.array([g.evaluate(row, point) for row in jac], dtype=float)
    assert g.evaluate(vjp, point) == pytest.approx(np.array([0.7, -1.3]) @ jac_values)


def test_second_derivatives() -> None:
    """Derivatives differentiate again, in either mode."""
    g = Graph()
    x, y = g.vars("x y")
    f = (hvc.sin(x * y) + x ** 3 * hvc.exp(y)).id
    fx = g.diff(f, "x")
    point = {"x": 0.6, "y": -0.4}
    fxy_fd = central(value_of(g, fx), point)["y"]
    assert g.evaluate([g.diff(fx, "y")], point)[0] == pytest.approx(fxy_fd, rel=1e-6)
    assert g.evaluate([g.gradient(fx, ["y"])[0]], point)[0] == pytest.approx(fxy_fd, rel=1e-6)


def test_substitution_composes_and_differentiates_by_the_chain_rule() -> None:
    """Substituting a law for an input gives the composition and its total derivative."""
    g = Graph()
    x, u = g.vars("x u")
    f = (x * hvc.sin(u) + u ** 2).id
    law = (hvc.atan(x) * 2).id            # u*(x)
    (fx_star,) = g.substitute([f], {"u": law})
    point = {"x": 0.8}
    u_star = 2 * np.arctan(0.8)
    assert g.evaluate([fx_star], point)[0] == pytest.approx(0.8 * np.sin(u_star) + u_star ** 2)
    total = g.diff(fx_star, "x")
    fd = central(value_of(g, fx_star), point)["x"]
    assert g.evaluate([total], point)[0] == pytest.approx(fd, rel=1e-7)
    assert g.substitute([f], {}) == [f]


def _exp_times(g: Graph, args: Sequence[int]) -> list[int]:
    a, b = args
    return [g.call(EXP_TIMES_DA, [a, b]), g.mul(a, g.call(EXP_TIMES_DA, [a, b]))]


EXP_TIMES_DA = Extern("exp_times_da", 2, lambda a, b: np.exp(b),
                      lambda g, args: [g.zero, g.call(EXP_TIMES_DA, args)])
EXP_TIMES = Extern("exp_times", 2, lambda a, b: a * np.exp(b), _exp_times)


def test_externs_evaluate_and_differentiate_through_their_partials() -> None:
    """An extern's partials give its first and second derivatives."""
    g = Graph()
    x, y = g.vars("x y")
    f = EXP_TIMES(x * x, hvc.sin(y)) + y
    point = {"x": 0.7, "y": 0.3}
    assert g.evaluate([f.id], point)[0] == pytest.approx(0.49 * np.exp(np.sin(0.3)) + 0.3)
    check_derivatives(g, f.id, point)
    fy = g.diff(f.id, "y")                # the partials are externs too: second order
    fd = central(value_of(g, fy), point)
    assert g.evaluate([g.diff(fy, "y")], point)[0] == pytest.approx(fd["y"], rel=1e-6)
    assert EXP_TIMES(2.0, 0.0) == 2.0     # on numbers, the function itself


def test_a_recursion_differentiates_at_the_size_of_its_graph() -> None:
    """Forty levels of ``x <- x sin(x) + y x``: written out, the expression doubles at
    every level; as a graph it grows by a few steps, and so do its derivatives."""
    g = Graph()
    x0, y = g.vars("x0 y")
    x = x0
    for _ in range(40):
        x = x * hvc.sin(x) + y * x
    start = time.perf_counter()
    grad = g.gradient(x.id, ["x0", "y"])
    row = g.jacobian([x.id], ["x0", "y"], mode="forward")[0]
    assert time.perf_counter() - start < 2.0
    assert g.count([x.id]) < 200
    assert g.count(grad) < 1500
    point = {"x0": 0.3, "y": 0.05}
    fd = central(value_of(g, x.id), point, h=1e-7)
    assert g.evaluate(grad, point) == pytest.approx([fd["x0"], fd["y"]], rel=1e-5)
    assert g.evaluate(row, point) == pytest.approx(g.evaluate(grad, point), rel=1e-12)


def test_nodes_of_different_graphs_do_not_mix() -> None:
    """Combining nodes of two graphs raises."""
    a, b = Graph().var("x"), Graph().var("x")
    with pytest.raises(ValueError):
        _ = a + b


def test_costates_as_reverse_products_match_sympy() -> None:
    """A planar rocket's state-costate system and its Jacobian, with ``H_u`` and ``H_x`` as
    vector-Jacobian products and the law substituted afterwards, against SymPy's ``diff``."""
    import sympy as sp

    r, _th, vr, vt, m = x = sp.symbols("r th vr vt m", real=True)
    lam = sp.symbols("l_r l_th l_vr l_vt l_m", real=True)
    u = sp.symbols("u1 u2", real=True)
    thrust, c = sp.symbols("T c", positive=True)
    f = [vr, vt / r, vt ** 2 / r - 1 / r ** 2 + thrust * u[0] / m, -vr * vt / r + thrust * u[1] / m, -thrust / c]

    ham = 1 + sum(lm * e for lm, e in zip(lam, f, strict=True))
    ham_u = [sp.diff(ham, s) for s in u]
    law = {s: -h / sp.sqrt(ham_u[0] ** 2 + ham_u[1] ** 2) for s, h in zip(u, ham_u, strict=True)}
    rates_ref = [e.subs(law) for e in f] + [-sp.diff(ham, s).subs(law) for s in x]
    z = [*x, *lam]
    jac_ref = [[sp.diff(e, s) for s in z] for e in rates_ref]

    g = Graph()
    fx = [g.from_sympy(e) for e in f]
    lam_ids = [g.input(s.name) for s in lam]
    a = g.vjp(fx, lam_ids, ["u1", "u2"])
    norm = g.sqrt(g.add(g.mul(a[0], a[0]), g.mul(a[1], a[1])))
    sub = {s.name: g.neg(g.div(ai, norm)) for s, ai in zip(u, a, strict=True)}
    rates = g.substitute(fx + [g.neg(v) for v in g.vjp(fx, lam_ids, [s.name for s in x])], sub)
    jac = g.jacobian(rates, [s.name for s in z])

    rng = np.random.default_rng(1)
    symbols = [*z, thrust, c]
    ref = sp.lambdify(symbols, [rates_ref, jac_ref], modules="numpy")
    for _ in range(5):
        values = [rng.uniform(1, 2), rng.uniform(-3, 3), *rng.normal(size=2),
                  rng.uniform(0.5, 1), *rng.normal(size=5), 0.1, 0.5]
        point = {s.name: v for s, v in zip(symbols, values, strict=True)}
        rates_want, jac_want = ref(*values)
        assert g.evaluate(rates, point) == pytest.approx(np.array(rates_want, dtype=float), rel=1e-12)
        got = np.array([g.evaluate(row, point) for row in jac], dtype=float)
        assert got == pytest.approx(np.array(jac_want, dtype=float), rel=1e-11, abs=1e-13)
