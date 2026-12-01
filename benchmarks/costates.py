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
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import sympy as sp
from analytical_astro_prop import Gravity, equinoctial

from hybrid_variational_compiler import Graph, System, cgen

ELEMENTS = ("p", "f", "g", "h", "k", "L")


def transfer(degree):
    """``(x, lam, u, params, f)``: the dynamics as SymPy expressions."""
    mee = sp.symbols(ELEMENTS, real=True)
    m = sp.Symbol("m", positive=True)
    u = sp.symbols("u_r u_t u_n", real=True)
    T, c = sp.symbols("T_max c", positive=True)
    J = {n: sp.Symbol(f"J{n}", real=True) for n in range(2, degree + 1)}
    gravity = Gravity(1, 1, J)          # canonical units: mu = 1, lengths in body radii
    f = [*equinoctial(gravity, mee, [T * ui / m for ui in u]), -T / c]
    x = [*mee, m]
    lam = sp.symbols([f"lam_{s.name}" for s in x], real=True)
    return x, lam, u, [T, c, *J.values()], f


def by_sympy(x, lam, u, f):
    t0 = time.perf_counter()
    H = 1 + sum(l * e for l, e in zip(lam, f))
    Hu = [sp.diff(H, ui) for ui in u]
    norm = sp.sqrt(sum(h ** 2 for h in Hu))
    law = {ui: -h / norm for ui, h in zip(u, Hu)}
    F = [e.subs(law) for e in f] + [-sp.diff(H, s).subs(law) for s in x]
    t_system = time.perf_counter() - t0
    z = [*x, *lam]
    A = [sp.diff(e, s) for e in F for s in z]
    t_jacobian = time.perf_counter() - t0 - t_system
    repl, reduced = sp.cse(F + A)
    t_cse = time.perf_counter() - t0 - t_system - t_jacobian
    ops = sum(sp.count_ops(e) for _, e in repl) + sum(sp.count_ops(e) for e in reduced)
    return F + A, {"system": t_system, "jacobian": t_jacobian, "cse": t_cse, "ops": ops}


def by_graph(x, lam, u, f):
    t0 = time.perf_counter()
    g = Graph()
    fx = [g.from_sympy(e) for e in f]
    lam_ids = [g.input(s.name) for s in lam]
    a = g.vjp(fx, lam_ids, [s.name for s in u])                  # B^T lambda = H_u
    norm = g.sqrt(g.add(g.add(g.mul(a[0], a[0]), g.mul(a[1], a[1])), g.mul(a[2], a[2])))
    law = {s.name: g.neg(g.div(ai, norm)) for s, ai in zip(u, a)}
    Hx = g.vjp(fx, lam_ids, [s.name for s in x])                  # H_x, u still free
    F = g.substitute(fx + [g.neg(v) for v in Hx], law)
    t_system = time.perf_counter() - t0
    z = [s.name for s in (*x, *lam)]
    J = g.jacobian(F, z)
    A = [e for row in J for e in row]
    t_jacobian = time.perf_counter() - t0 - t_system
    return g, F, F + A, {"system": t_system, "jacobian": t_jacobian, "ops": g.count(F + A),
                         "ops_F": g.count(F)}


def compile_c(g, outs, names):
    params = [("double", "t"), ("const double*", "z"), ("const double*", "p"), ("double*", "out")]
    t0 = time.perf_counter()
    source = "#include <math.h>\n\n" + cgen.function(
        g, "system", params, names, [(f"out[{k}]", s) for k, s in enumerate(outs)])
    t_emit = time.perf_counter() - t0
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        return {"emit": t_emit, "bytes": len(source)}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "system.c")
        path.write_text(source)
        t0 = time.perf_counter()
        subprocess.run([cc, "-O3", "-ffp-contract=off", "-c", "-o", str(Path(tmp, "s.o")),
                        str(path)], check=True)
        t_cc = time.perf_counter() - t0
    return {"emit": t_emit, "bytes": len(source), "cc": t_cc}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--degree", type=int, default=2, help="highest zonal harmonic (1: two-body)")
    ap.add_argument("--sympy", action="store_true", help="also time the SymPy route")
    ap.add_argument("--propagate", action="store_true",
                    help="compile the system and time a propagation with its STM")
    args = ap.parse_args()

    x, lam, u, params, f = transfer(args.degree)
    z = [*x, *lam]
    print(f"zonal degree {args.degree}: {len(z)} states and costates, {len(params)} parameters")

    g, F, outs, gs = by_graph(x, lam, u, f)
    print(f"graph:  system {1e3 * gs['system']:.0f} ms, Jacobian {1e3 * gs['jacobian']:.0f} ms; "
          f"{gs['ops_F']} operations for F, {gs['ops']} for F and dF/dz")
    names = {s.name: f"z[{i}]" for i, s in enumerate(z)}
    names.update({s.name: f"p[{j}]" for j, s in enumerate(params)})
    cs = compile_c(g, outs, names)
    print(f"        C {cs['bytes'] / 1e3:.0f} kB emitted in {cs['emit']:.2f} s"
          + (f", compiled (-O3) in {cs['cc']:.1f} s" if "cc" in cs else ""))

    rng = np.random.default_rng(0)
    points = []
    for _ in range(5):
        el = [rng.uniform(1.1, 3.0), *rng.uniform(-0.3, 0.3, 4), rng.uniform(-np.pi, np.pi)]
        point = dict(zip([s.name for s in x], [*el, rng.uniform(0.5, 1.0)]))
        point.update({s.name: v for s, v in zip(lam, rng.normal(size=len(lam)))})
        point.update({"T_max": 0.01, "c": 0.4})
        point.update({s.name: 1e-3 * rng.normal() for s in params[2:]})
        points.append(point)

    if args.propagate:
        system = System(g, [s.name for s in z], F, params=[s.name for s in params],
                        name=f"transfer_j{args.degree}")
        t0 = time.perf_counter()
        k = system.compile()
        print(f"compiled kernels (or loaded them from the cache) in {time.perf_counter() - t0:.1f} s")
        point = points[0]
        z0 = [point[s.name] for s in z]
        pv = [point[s.name] for s in params]
        for stm in (False, True):
            k.propagate(0.0, z0, 0.1, pv, stm=stm)                   # warm up
            t0 = time.perf_counter()
            r = k.propagate(0.0, z0, 10.0, pv, stm=stm, rtol=1e-10, atol=1e-12)
            dt = time.perf_counter() - t0
            print(f"propagate 10 time units{' with the 14 x 14 STM' if stm else ''}: "
                  f"{1e3 * dt:.1f} ms, {r['nfev']} evaluations, status {r['status']}")

    if args.sympy:
        exprs, ss = by_sympy(x, lam, u, f)
        print(f"sympy:  system {ss['system']:.2f} s, Jacobian {ss['jacobian']:.2f} s, "
              f"cse {ss['cse']:.2f} s; {ss['ops']} operations after cse")
        symbols = [*z, *params]
        fn = sp.lambdify(symbols, exprs, modules="numpy", cse=True)
        worst = 0.0
        for point in points:
            want = np.array(fn(*[point[s.name] for s in symbols]), dtype=float)
            got = np.array(g.evaluate(outs, point), dtype=float)
            worst = max(worst, float(np.max(np.abs(got - want) / (1 + np.abs(want)))))
        print(f"graph against sympy: largest difference {worst:.1e} (relative)")


if __name__ == "__main__":
    main()
