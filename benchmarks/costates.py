"""The state-costate system of a minimum-time low-thrust transfer, two ways.

The dynamics are Gauss's equations in modified equinoctial elements with the
zonal harmonics J2..J_degree as parameters (analytical-astro-prop), a thrust
``T u / m`` along a unit vector ``u`` in the radial / transverse / normal
frame, and ``m' = -T / c``. With ``H = 1 + lambda . f``, Pontryagin's principle
gives ``u* = -B^T lambda / |B^T lambda|`` (``B = df/du``) and
``lambda' = -dH/dx`` at ``u*``. An indirect method then needs the system
``F = [f(x, u*), -H_x(x, lambda, u*)]`` and, for its STM, ``dF/dz``.

- **SymPy** (what auto-optimal-control does today): ``diff`` for ``H_u`` and
  ``H_x``, substitution of ``u*``, ``diff`` again for the Jacobian, then
  common subexpressions (``cse``).
- **Graph**: record ``f`` once; ``B^T lambda`` and ``H_x`` are each one reverse
  pass (vector-Jacobian products, nothing written out); substitute ``u*``;
  the Jacobian in forward or reverse mode.

Both are checked against each other at random points, and the graph's C is
compiled. Run ``python benchmarks/costates.py --degree 2 --sympy``.
"""

import argparse
import logging
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sympy as sp
from analytical_astro_prop import Gravity, equinoctial

from hybrid_variational_compiler import Graph, System, cgen

logger = logging.getLogger(__name__)

ELEMENTS = ("p", "f", "g", "h", "k", "L")


@dataclass
class Transfer:
    """The dynamics as SymPy expressions: states, costates, controls, parameters, rates."""

    x: list[sp.Symbol]
    lam: list[sp.Symbol]
    u: list[sp.Symbol]
    params: list[sp.Symbol]
    f: list[sp.Expr]


@dataclass
class SympyRoute:
    exprs: list[sp.Expr]
    t_system: float
    t_jacobian: float
    t_cse: float
    ops: int


@dataclass
class GraphRoute:
    graph: Graph
    rates: list[int]
    outs: list[int]
    t_system: float
    t_jacobian: float
    ops: int
    ops_rates: int


@dataclass
class CBuild:
    t_emit: float
    n_bytes: int
    t_cc: float | None


def transfer(degree: int) -> Transfer:
    """The minimum-time transfer's dynamics with zonal harmonics up to ``degree``."""
    mee = [sp.Symbol(n, real=True) for n in ELEMENTS]
    m = sp.Symbol("m", positive=True)
    u = [sp.Symbol(n, real=True) for n in ("u_r", "u_t", "u_n")]
    thrust, c = sp.Symbol("T_max", positive=True), sp.Symbol("c", positive=True)
    zonal = {n: sp.Symbol(f"J{n}", real=True) for n in range(2, degree + 1)}
    gravity = Gravity(1, 1, zonal)          # canonical units: mu = 1, lengths in body radii
    f = [*equinoctial(gravity, mee, [thrust * ui / m for ui in u]), -thrust / c]
    x = [*mee, m]
    lam = [sp.Symbol(f"lam_{s.name}", real=True) for s in x]
    return Transfer(x, lam, u, [thrust, c, *zonal.values()], f)


def by_sympy(tr: Transfer) -> SympyRoute:
    """Derive the costate system and its Jacobian with SymPy alone, timing each stage."""
    t0 = time.perf_counter()
    ham = 1 + sum(lm * e for lm, e in zip(tr.lam, tr.f, strict=True))
    ham_u = [sp.diff(ham, ui) for ui in tr.u]
    norm = sp.sqrt(sum(h ** 2 for h in ham_u))
    law = {ui: -h / norm for ui, h in zip(tr.u, ham_u, strict=True)}
    pairs = list(law.items())
    rates = [e.subs(pairs) for e in tr.f] + [-sp.diff(ham, s).subs(pairs) for s in tr.x]
    t_system = time.perf_counter() - t0
    z = [*tr.x, *tr.lam]
    jac = [sp.diff(e, s) for e in rates for s in z]
    t_jacobian = time.perf_counter() - t0 - t_system
    repl, reduced = sp.cse(rates + jac)
    t_cse = time.perf_counter() - t0 - t_system - t_jacobian
    ops = sum(sp.count_ops(e) for _, e in repl) + sum(sp.count_ops(e) for e in reduced)
    return SympyRoute(rates + jac, t_system, t_jacobian, t_cse, int(ops))


def by_graph(tr: Transfer) -> GraphRoute:
    """Derive the costate system and its Jacobian on a graph, timing each stage."""
    t0 = time.perf_counter()
    g = Graph()
    fx = [g.from_sympy(e) for e in tr.f]
    lam_ids = [g.input(s.name) for s in tr.lam]
    a = g.vjp(fx, lam_ids, [s.name for s in tr.u])                  # B^T lambda = H_u
    norm = g.sqrt(g.add(g.add(g.mul(a[0], a[0]), g.mul(a[1], a[1])), g.mul(a[2], a[2])))
    law = {s.name: g.neg(g.div(ai, norm)) for s, ai in zip(tr.u, a, strict=True)}
    ham_x = g.vjp(fx, lam_ids, [s.name for s in tr.x])               # H_x, u still free
    rates = g.substitute(fx + [g.neg(v) for v in ham_x], law)
    t_system = time.perf_counter() - t0
    z = [s.name for s in (*tr.x, *tr.lam)]
    jac = [e for row in g.jacobian(rates, z) for e in row]
    t_jacobian = time.perf_counter() - t0 - t_system
    return GraphRoute(g, rates, rates + jac, t_system, t_jacobian, g.count(rates + jac), g.count(rates))


def compile_c(g: Graph, outs: Sequence[int], names: dict[str, str]) -> CBuild:
    """Print the outputs as C and compile them, timing both; without a compiler only the printing is timed."""
    params = [("double", "t"), ("const double*", "z"), ("const double*", "p"), ("double*", "out")]
    t0 = time.perf_counter()
    source = "#include <math.h>\n\n" + cgen.function(
        g, "system", params, names, [(f"out[{k}]", s) for k, s in enumerate(outs)])
    t_emit = time.perf_counter() - t0
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        return CBuild(t_emit, len(source), None)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "system.c")
        path.write_text(source)
        t0 = time.perf_counter()
        subprocess.run([cc, "-O3", "-ffp-contract=off", "-c", "-o", str(Path(tmp, "s.o")),
                        str(path)], check=True)
        t_cc = time.perf_counter() - t0
    return CBuild(t_emit, len(source), t_cc)


def random_points(tr: Transfer, n: int) -> list[dict[str, float]]:
    """``n`` random states, costates and parameters, by name."""
    rng = np.random.default_rng(0)
    points = []
    for _ in range(n):
        el = [rng.uniform(1.1, 3.0), *rng.uniform(-0.3, 0.3, 4), rng.uniform(-np.pi, np.pi)]
        point = {s.name: float(v) for s, v in zip(tr.x, [*el, rng.uniform(0.5, 1.0)], strict=True)}
        point.update({s.name: float(v) for s, v in zip(tr.lam, rng.normal(size=len(tr.lam)), strict=True)})
        point.update({"T_max": 0.01, "c": 0.4})
        point.update({s.name: 1e-3 * float(rng.normal()) for s in tr.params[2:]})
        points.append(point)
    return points


def time_propagation(tr: Transfer, route: GraphRoute, point: dict[str, float], degree: int) -> None:
    """Compile the system and time its propagation, with and without the STM."""
    z = [*tr.x, *tr.lam]
    system = System(route.graph, [s.name for s in z], route.rates, params=[s.name for s in tr.params],
                    name=f"transfer_j{degree}")
    t0 = time.perf_counter()
    k = system.compile()
    logger.info("compiled kernels (or loaded them from the cache) in %.1f s", time.perf_counter() - t0)
    z0 = [point[s.name] for s in z]
    pv = [point[s.name] for s in tr.params]
    for stm in (False, True):
        k.propagate(0.0, z0, 0.1, pv, stm=stm)                   # warm up
        t0 = time.perf_counter()
        r = k.propagate(0.0, z0, 10.0, pv, stm=stm, rtol=1e-10, atol=1e-12)
        dt = time.perf_counter() - t0
        logger.info("propagate 10 time units%s: %.1f ms, %d evaluations: %s",
                    " with the 14 x 14 STM" if stm else "", 1e3 * dt, r.nfev, r.message)


def compare_with_sympy(tr: Transfer, route: GraphRoute, points: Sequence[dict[str, float]]) -> None:
    """Time the SymPy route and log the largest difference between the two at some points."""
    ss = by_sympy(tr)
    logger.info("sympy:  system %.2f s, Jacobian %.2f s, cse %.2f s; %d operations after cse",
                ss.t_system, ss.t_jacobian, ss.t_cse, ss.ops)
    symbols = [*tr.x, *tr.lam, *tr.params]
    fn = sp.lambdify(symbols, ss.exprs, modules="numpy", cse=True)
    worst = 0.0
    for point in points:
        want = np.array(fn(*[point[s.name] for s in symbols]), dtype=float)
        got = np.array(route.graph.evaluate(route.outs, point), dtype=float)
        worst = max(worst, float(np.max(np.abs(got - want) / (1 + np.abs(want)))))
    logger.info("graph against sympy: largest difference %.1e (relative)", worst)


def main() -> None:
    """Run the comparison from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--degree", type=int, default=2, help="highest zonal harmonic (1: two-body)")
    ap.add_argument("--sympy", action="store_true", help="also time the SymPy route")
    ap.add_argument("--propagate", action="store_true",
                    help="compile the system and time a propagation with its STM")
    args = ap.parse_args()
    degree: int = args.degree

    tr = transfer(degree)
    z = [*tr.x, *tr.lam]
    logger.info("zonal degree %d: %d states and costates, %d parameters", degree, len(z), len(tr.params))

    route = by_graph(tr)
    logger.info("graph:  system %.0f ms, Jacobian %.0f ms; %d operations for F, %d for F and dF/dz",
                1e3 * route.t_system, 1e3 * route.t_jacobian, route.ops_rates, route.ops)
    names = {s.name: f"z[{i}]" for i, s in enumerate(z)}
    names.update({s.name: f"p[{j}]" for j, s in enumerate(tr.params)})
    cs = compile_c(route.graph, route.outs, names)
    compiled = "" if cs.t_cc is None else f", compiled (-O3) in {cs.t_cc:.1f} s"
    logger.info("        C %.0f kB emitted in %.2f s%s", cs.n_bytes / 1e3, cs.t_emit, compiled)

    points = random_points(tr, 5)
    if args.propagate:
        time_propagation(tr, route, points[0], degree)
    if args.sympy:
        compare_with_sympy(tr, route, points)


if __name__ == "__main__":
    main()
