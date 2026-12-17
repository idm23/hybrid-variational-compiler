"""A :class:`~hybrid_variational_compiler.system.System` as C99 kernels.

For a prefix ``P`` (``hvc_<name>_``), with ``tx`` standing for
``double t, const double* x, const double* p, const double* mode``, every
function returns 0 on success::

    P_rhs(tx, dx)                     x' = f                            (NX)
    P_jac(tx, A)                      A = df/dx                         (NX x NX)
    P_dfdp(tx, B)                     B = df/dp                         (NX x NP)
    P_dfdt(tx, Ft)                    df/dt                             (NX)
    P_vjp(tx, w, wA, wB)              w^T A (NX) and w^T B (NP), one reverse pass
    P_jvp(tx, v, Av)                  A v (NX), one forward pass
    P_guard(k, tx, g)                 event k's guard
    P_guards(tx, g)                   every guard                       (NE)
    P_guard_grad(tx, gt, gx, gp)      dg/dt (NE), dg/dx (NE x NX), dg/dp (NE x NP)
    P_reset(k, tx, xr)                event k's state after             (NX)
    P_reset_jac(k, tx, Rx, Rt, Rp)    its derivatives                   (NX x NX, NX, NX x NP)
    P_event_info(k, flag, on_when, terminal)
    P_stm_rhs(t, y, p, mode, with_p, dy)
                                      y = [x, Phi, Psi if with_p]: Phi' = A Phi over the
                                      entries Phi can hold (all NX x NX, or NPHI of them),
                                      Psi' = A Psi + B (NX x NP)
    P_stm_jump(k, t, xm, xp, p, mm, mp, s, with_p)
                                      the saltation jump of s = [Phi, Psi] at event k
    P_stm_indices(out)                where Phi's NPHI entries sit in NX x NX

Arrays are row-major. Inputs are named in C as ``t``, ``x[i]``, ``p[j]`` and
``mode[k]``.
"""

import re
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from hybrid_variational_compiler import cgen
from hybrid_variational_compiler.cgen import Param
from hybrid_variational_compiler.graph import Graph
from hybrid_variational_compiler.system import System

_TX: list[Param] = [("double", "t"), ("const double*", "x"), ("const double*", "p"), ("const double*", "mode")]


def c_identifier(name: str | None) -> str:
    """A C identifier derived from a name.

    Parameters
    ----------
    name : str | None
        Any text, or None for ``"system"``.

    Returns
    -------
    str
        The name with everything C does not allow replaced by underscores.
    """
    ident = re.sub(r"\W", "_", name or "system")
    if not ident or ident[0].isdigit():
        ident = "s_" + ident
    return ident


def _scratch(graph: Graph, stem: str, n: int) -> list[str]:
    """``n`` fresh inputs named ``stem<i>`` that the system does not use."""
    names = [f"__{stem}{i}" for i in range(n)]
    taken = set(graph.inputs)
    for name in names:
        if name in taken:
            raise ValueError(f"input name {name} is reserved")
    return names


def _flat(matrix: Sequence[Sequence[int]]) -> list[int]:
    return [s for row in matrix for s in row]


def _assigned(lhs: str, values: Sequence[int]) -> list[tuple[str, int]]:
    return [(f"{lhs}[{i}]", s) for i, s in enumerate(values)]


def _table(name: str, values: Sequence[int]) -> str:
    return f"static const int {name}[{max(len(values), 1)}] = {{{', '.join(map(str, values or [0]))}}};"


def generate(system: System, ident: str) -> tuple[str, str, str, dict[str, int]]:
    """The kernels of a system as C.

    Parameters
    ----------
    system : System
        The system to print.
    ident : str
        C identifier that makes the kernels' names unique.

    Returns
    -------
    tuple[str, str, str, dict[str, int]]
        ``(prefix, header, source, macros)``: the kernels' common prefix, the two files' text, and the sizes the wrapper
        is compiled with.
    """
    g = system.graph
    prefix = f"hvc_{ident}_"
    n_x, n_p, n_m, n_e = len(system.states), len(system.params), len(system.modes), len(system.events)

    names = {system.time: "t"}
    names.update({s: f"x[{i}]" for i, s in enumerate(system.states)})
    names.update({s: f"p[{j}]" for j, s in enumerate(system.params)})
    names.update({s: f"mode[{k}]" for k, s in enumerate(system.modes)})
    w_names, v_names = _scratch(g, "w", n_x), _scratch(g, "v", n_x)
    names.update({s: f"w[{i}]" for i, s in enumerate(w_names)})
    names.update({s: f"v[{i}]" for i, s in enumerate(v_names)})

    rates = system.rates
    jac_x = g.jacobian(rates, system.states)
    jac_p = g.jacobian(rates, system.params) if n_p else [[] for _ in rates]
    rates_t = [g.diff(r, system.time) for r in rates]
    w = [g.input(s) for s in w_names]
    w_jac = g.vjp(rates, w, system.states + system.params)
    jac_v = g.jvp(rates, {s: g.input(v) for s, v in zip(system.states, v_names, strict=True)})
    guards = system.guards()
    guards_x = g.jacobian(guards, system.states) if n_e else []
    guards_p = g.jacobian(guards, system.params) if n_e and n_p else [[] for _ in guards]
    guards_t = [g.diff(e, system.time) for e in guards]

    fns: list[tuple[str, list[Param]]] = []
    outputs: list[int] = []

    def emit(name: str, params: list[Param], outs: Sequence[tuple[str, int]]) -> str:
        fns.append((name, params))
        outputs.extend(s for _, s in outs)
        return cgen.function(g, prefix + name, params, names, outs)

    bodies = [
        emit("rhs", [*_TX, ("double*", "dx")], _assigned("dx", rates)),
        emit("jac", [*_TX, ("double*", "A")], _assigned("A", _flat(jac_x))),
        emit("dfdp", [*_TX, ("double*", "B")], _assigned("B", _flat(jac_p))),
        emit("dfdt", [*_TX, ("double*", "Ft")], _assigned("Ft", rates_t)),
        emit("vjp", [*_TX, ("const double*", "w"), ("double*", "wA"), ("double*", "wB")],
             _assigned("wA", w_jac[:n_x]) + _assigned("wB", w_jac[n_x:])),
        emit("jvp", [*_TX, ("const double*", "v"), ("double*", "Av")], _assigned("Av", jac_v)),
        emit("guards", [*_TX, ("double*", "g")], _assigned("g", guards)),
        emit("guard_grad", [*_TX, ("double*", "gt"), ("double*", "gx"), ("double*", "gp")],
             _assigned("gt", guards_t) + _assigned("gx", _flat(guards_x)) + _assigned("gp", _flat(guards_p))),
    ]
    for k in range(n_e):
        reset = system.resets(k)
        reset_x = g.jacobian(reset, system.states)
        reset_p = g.jacobian(reset, system.params) if n_p else [[] for _ in reset]
        reset_t = [g.diff(r, system.time) for r in reset]
        bodies.append(emit(f"guard_{k}", [*_TX, ("double*", "g")], [("g[0]", guards[k])]))
        bodies.append(emit(f"reset_{k}", [*_TX, ("double*", "xr")], _assigned("xr", reset)))
        bodies.append(emit(f"reset_jac_{k}", [*_TX, ("double*", "Rx"), ("double*", "Rt"), ("double*", "Rp")],
                           _assigned("Rx", _flat(reset_x)) + _assigned("Rt", reset_t)
                           + _assigned("Rp", _flat(reset_p))))

    tx_args = "t, x, p, mode"
    sig_tx = ", ".join(f"{t} {n}" for t, n in _TX)

    def dispatch(name: str, extra_params: str, extra_args: str) -> tuple[str, str]:
        cases = "\n".join(f"    case {k}: return {prefix}{name}_{k}({tx_args}{extra_args});"
                          for k in range(n_e))
        sig = f"int {prefix}{name}(int k, {sig_tx}{extra_params})"
        return sig, f"{sig} {{\n    switch (k) {{\n{cases}\n    default: return 1;\n    }}\n}}"

    dispatchers = [dispatch("guard", ", double* g", ", g"),
                   dispatch("reset", ", double* xr", ", xr"),
                   dispatch("reset_jac", ", double* Rx, double* Rt, double* Rp", ", Rx, Rt, Rp")]

    # The C table: no flag is -1 (and its on_when, -1, is never read).
    flags = [-1 if e.flag is None else e.flag.index for e in system.events]
    on_when = [-1 if e.flag is None else e.flag.on_when for e in system.events]
    terminal = [int(e.terminal) for e in system.events]
    info_sig = f"int {prefix}event_info(int k, int* flag, int* on_when, int* terminal)"
    info = "\n".join([_table(f"{prefix}ev_flag", flags), _table(f"{prefix}ev_on_when", on_when),
                      _table(f"{prefix}ev_terminal", terminal), f"""{info_sig} {{
    if (k < 0 || k >= {n_e}) return 1;
    *flag = {prefix}ev_flag[k];
    *on_when = {prefix}ev_on_when[k];
    *terminal = {prefix}ev_terminal[k];
    return 0;
}}"""])

    depends, reach = system.stm_pattern()
    n_phi, sparse, stm_source = _stm(prefix, n_x, n_p, n_e, depends, reach)

    macros = {"NX": n_x, "NP": n_p, "NM": n_m, "NE": n_e, "NPHI": n_phi, "SPARSE": sparse}
    guard = f"HVC_{ident.upper()}_H"
    header = [f"/* Generated by hybrid-variational-compiler for system {system.name!r}. "
              "Do not edit. */", f"#ifndef {guard}", f"#define {guard}", ""]
    header += [f"#define {prefix.upper()}{k} {v}" for k, v in macros.items()]
    header.append("")
    header += [f"int {prefix}{name}(" + ", ".join(f"{t} {n}" for t, n in params) + ");"
               for name, params in fns]
    header += [sig + ";" for sig, _ in dispatchers]
    header += [info_sig + ";"]
    header += [
        f"int {prefix}stm_rhs(double t, const double* y, const double* p, const double* mode, "
        "int with_p, double* dy);",
        f"int {prefix}stm_jump(int k, double t, const double* xm, const double* xp, const double* p, "
        "const double* mm, const double* mp, double* s, int with_p);",
        f"void {prefix}stm_indices(int* out);",
        "", f"#endif /* {guard} */", ""]
    source = "\n\n".join([
        f"/* Generated by hybrid-variational-compiler for system {system.name!r}. "
        "Do not edit. */\n#include <math.h>\n#include <stdlib.h>\n#include \"{header}\"",
        *cgen.extern_sources(g, outputs),
        *bodies,
        *(text for _, text in dispatchers),
        info,
        stm_source,
    ]) + "\n"
    return prefix, "\n".join(header), source, macros


def _stm(prefix: str, n_x: int, n_p: int, n_e: int, depends: npt.NDArray[np.bool_],
         reach: npt.NDArray[np.bool_]) -> tuple[int, int, str]:
    """``(NPHI, SPARSE, C)``: the variational right-hand side and the saltation jump."""
    n_x1, n_p1, n_e1 = max(n_x, 1), max(n_p, 1), max(n_e, 1)
    n_phi = int(reach.sum())
    sparse = n_phi <= n_x * n_x // 2              # else not worth an indirection per entry
    if not sparse:
        n_phi = n_x * n_x
    jump = f"""
static int {prefix}jump(int k, double t, const double* xm, const double* xp, const double* p,
                   const double* mm, const double* mp, double* Phi, double* Psi) {{
    /* Phi+ = R_x Phi- + c (g_x Phi-) / gdot,  Psi+ = R_x Psi- + R_p + c (g_x Psi- + g_p) / gdot,
       c = F+ - R_x F- - R_t,  gdot = g_t + g_x F-. */
    int rc = 1;
    double* Fm = malloc(sizeof(double) * (5 * {n_x1} + {n_e1} * (1 + {n_x1} + {n_p1})
                                          + {n_x1} * {n_x1} + {n_x1} * {n_p1} + {n_x1} * {n_x1}
                                          + {n_x1} * {n_p1} + 2 * {n_p1}));
    if (!Fm) return 3;
    double* Fp = Fm + {n_x1};
    double* c = Fp + {n_x1};
    double* Rt = c + {n_x1};
    double* r = Rt + {n_x1};
    double* gt = r + {n_x1};
    double* gx = gt + {n_e1};
    double* gp = gx + {n_e1} * {n_x1};
    double* Rx = gp + {n_e1} * {n_p1};
    double* Rp = Rx + {n_x1} * {n_x1};
    double* Phi0 = Rp + {n_x1} * {n_p1};
    double* Psi0 = Phi0 + {n_x1} * {n_x1};
    double* s = Psi0 + {n_x1} * {n_p1};
    if ((rc = {prefix}rhs(t, xm, p, mm, Fm))) goto done;
    if ((rc = {prefix}rhs(t, xp, p, mp, Fp))) goto done;
    if ((rc = {prefix}guard_grad(t, xm, p, mm, gt, gx, gp))) goto done;
    if ((rc = {prefix}reset_jac(k, t, xm, p, mm, Rx, Rt, Rp))) goto done;
    const double* g = gx + k * {n_x1};
    double gdot = gt[k];
    for (int i = 0; i < {n_x}; ++i) gdot += g[i] * Fm[i];
    if (gdot == 0.0) {{ rc = 2; goto done; }}     /* tangential crossing: no jump defined */
    for (int i = 0; i < {n_x}; ++i) {{
        double v = Fp[i] - Rt[i];
        for (int j = 0; j < {n_x}; ++j) v -= Rx[i * {n_x1} + j] * Fm[j];
        c[i] = v;
    }}
    for (int i = 0; i < {n_x} * {n_x}; ++i) Phi0[i] = Phi[i];
    for (int j = 0; j < {n_x}; ++j) {{
        double v = 0.0;
        for (int i = 0; i < {n_x}; ++i) v += g[i] * Phi0[i * {n_x} + j];
        r[j] = v / gdot;
    }}
    for (int i = 0; i < {n_x}; ++i)
        for (int j = 0; j < {n_x}; ++j) {{
            double v = c[i] * r[j];
            for (int m = 0; m < {n_x}; ++m) v += Rx[i * {n_x1} + m] * Phi0[m * {n_x} + j];
            Phi[i * {n_x} + j] = v;
        }}
    if (Psi && {n_p} > 0) {{
        for (int i = 0; i < {n_x} * {n_p}; ++i) Psi0[i] = Psi[i];
        for (int j = 0; j < {n_p}; ++j) {{
            double v = gp[k * {n_p1} + j];
            for (int i = 0; i < {n_x}; ++i) v += g[i] * Psi0[i * {n_p1} + j];
            s[j] = v / gdot;
        }}
        for (int i = 0; i < {n_x}; ++i)
            for (int j = 0; j < {n_p}; ++j) {{
                double v = Rp[i * {n_p1} + j] + c[i] * s[j];
                for (int m = 0; m < {n_x}; ++m) v += Rx[i * {n_x1} + m] * Psi0[m * {n_p1} + j];
                Psi[i * {n_p1} + j] = v;
            }}
    }}
    rc = 0;
done:
    free(Fm);
    return rc;
}}
"""
    psi = f"""
    if (with_p && {n_p} > 0) {{
        const double* Psi = phi + {n_phi};
        double* dPsi = dphi + {n_phi};
        rc = {prefix}dfdp(t, y, p, mode, B);
        if (rc) goto done;
        for (int i = 0; i < {n_x}; ++i)
            for (int j = 0; j < {n_p}; ++j) {{
                double v = B[i * {n_p1} + j];
                for (int k = 0; k < {n_x}; ++k) v += A[i * {n_x1} + k] * Psi[k * {n_p1} + j];
                dPsi[i * {n_p1} + j] = v;
            }}
    }}"""
    head = f"""
int {prefix}stm_rhs(double t, const double* y, const double* p, const double* mode, int with_p,
               double* dy) {{
    const double* phi = y + {n_x};
    double* dphi = dy + {n_x};
    double* A = malloc(sizeof(double) * ({n_x1} * {n_x1} + {n_x1} * {n_p1}));
    if (!A) return 3;
    double* B = A + {n_x1} * {n_x1};
    int rc = {prefix}rhs(t, y, p, mode, dy);
    if (rc) goto done;
    rc = {prefix}jac(t, y, p, mode, A);
    if (rc) goto done;"""
    tail = """
done:
    free(A);
    return rc;
}
"""
    if not sparse:
        body = f"""
    for (int i = 0; i < {n_x}; ++i) {{    /* A is mostly zeros for a large system */
        double* row = dphi + i * {n_x};
        for (int j = 0; j < {n_x}; ++j) row[j] = 0.0;
        for (int k = 0; k < {n_x}; ++k) {{
            const double a = A[i * {n_x1} + k];
            if (a == 0.0) continue;
            const double* from = phi + k * {n_x};
            for (int j = 0; j < {n_x}; ++j) row[j] += a * from[j];
        }}
    }}"""
        rest = f"""
int {prefix}stm_jump(int k, double t, const double* xm, const double* xp, const double* p,
                const double* mm, const double* mp, double* s, int with_p) {{
    return {prefix}jump(k, t, xm, xp, p, mm, mp, s, with_p ? s + {n_phi} : 0);
}}

void {prefix}stm_indices(int* out) {{ for (int i = 0; i < {n_phi}; ++i) out[i] = i; }}
"""
        return n_phi, 0, jump + head + body + psi + tail + rest

    position: dict[tuple[int, int], int] = {}
    for i in range(n_x):
        for j in range(n_x):
            if reach[i, j]:
                position[i, j] = len(position)
    index: list[int] = []
    ptr = [0]
    a: list[int] = []
    b: list[int] = []
    for i, j in position:
        index.append(i * n_x + j)
        for k in range(n_x):
            if depends[i, k] and (k, j) in position:
                a.append(i * n_x1 + k)
                b.append(position[k, j])
        ptr.append(len(a))
    tables = "\n".join([_table(f"{prefix}stm_index", index), _table(f"{prefix}stm_ptr", ptr),
                        _table(f"{prefix}stm_a", a), _table(f"{prefix}stm_b", b)])
    body = f"""
    for (int s = 0; s < {n_phi}; ++s) {{
        double v = 0.0;
        for (int e = {prefix}stm_ptr[s]; e < {prefix}stm_ptr[s + 1]; ++e)
            v += A[{prefix}stm_a[e]] * phi[{prefix}stm_b[e]];
        dphi[s] = v;
    }}"""
    rest = f"""
int {prefix}stm_jump(int k, double t, const double* xm, const double* xp, const double* p,
                const double* mm, const double* mp, double* s, int with_p) {{
    double* Phi = calloc({n_x1} * {n_x1}, sizeof(double));
    if (!Phi) return 3;
    for (int e = 0; e < {n_phi}; ++e) Phi[{prefix}stm_index[e]] = s[e];
    int rc = {prefix}jump(k, t, xm, xp, p, mm, mp, Phi, with_p ? s + {n_phi} : 0);
    for (int e = 0; e < {n_phi}; ++e) s[e] = Phi[{prefix}stm_index[e]];
    free(Phi);
    return rc;
}}

void {prefix}stm_indices(int* out) {{ for (int e = 0; e < {n_phi}; ++e) out[e] = {prefix}stm_index[e]; }}
"""
    return n_phi, 1, tables + "\n" + jump + head + body + psi + tail + rest
