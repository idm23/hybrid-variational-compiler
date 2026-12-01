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

from hybrid_variational_compiler import cgen

_TX = [("double", "t"), ("const double*", "x"), ("const double*", "p"),
       ("const double*", "mode")]


def c_identifier(name):
    """A C identifier derived from ``name``."""
    ident = re.sub(r"\W", "_", name or "system")
    if not ident or ident[0].isdigit():
        ident = "s_" + ident
    return ident


def _scratch(graph, stem, n):
    """``n`` fresh inputs named ``stem<i>`` that the system does not use."""
    names = [f"__{stem}{i}" for i in range(n)]
    taken = set(graph.inputs)
    for name in names:
        if name in taken:
            raise ValueError(f"input name {name} is reserved")
    return names


def generate(system, ident):
    """``(prefix, header, source, macros)``: the kernels of ``system`` as C."""
    g = system.graph
    P = f"hvc_{ident}_"
    NX, NP, NM, NE = (len(system.states), len(system.params), len(system.modes),
                      len(system.events))
    NX1, NP1, NM1, NE1 = (max(v, 1) for v in (NX, NP, NM, NE))

    names = {system.time: "t"}
    names.update({s: f"x[{i}]" for i, s in enumerate(system.states)})
    names.update({s: f"p[{j}]" for j, s in enumerate(system.params)})
    names.update({s: f"mode[{k}]" for k, s in enumerate(system.modes)})
    w_names, v_names = _scratch(g, "w", NX), _scratch(g, "v", NX)
    names.update({s: f"w[{i}]" for i, s in enumerate(w_names)})
    names.update({s: f"v[{i}]" for i, s in enumerate(v_names)})

    F = system.rates
    A = g.jacobian(F, system.states)
    B = g.jacobian(F, system.params) if NP else [[] for _ in F]
    Ft = [g.diff(r, system.time) for r in F]
    w = [g.input(s) for s in w_names]
    wAB = g.vjp(F, w, system.states + system.params)
    Av = g.jvp(F, {s: g.input(v) for s, v in zip(system.states, v_names)})
    G = [e.guard for e in system.events]
    Gx = g.jacobian(G, system.states) if NE else []
    Gp = g.jacobian(G, system.params) if NE and NP else [[] for _ in G]
    Gt = [g.diff(e, system.time) for e in G]

    fns, outputs = [], []

    def emit(name, params, outs):
        fns.append((name, params))
        outputs.extend(s for _, s in outs)
        return cgen.function(g, P + name, params, names, outs)

    def arr(lhs, values):
        return [(f"{lhs}[{i}]", s) for i, s in enumerate(values)]

    flat = lambda M: [s for row in M for s in row]
    bodies = [
        emit("rhs", _TX + [("double*", "dx")], arr("dx", F)),
        emit("jac", _TX + [("double*", "A")], arr("A", flat(A))),
        emit("dfdp", _TX + [("double*", "B")], arr("B", flat(B))),
        emit("dfdt", _TX + [("double*", "Ft")], arr("Ft", Ft)),
        emit("vjp", _TX + [("const double*", "w"), ("double*", "wA"), ("double*", "wB")],
             arr("wA", wAB[:NX]) + arr("wB", wAB[NX:])),
        emit("jvp", _TX + [("const double*", "v"), ("double*", "Av")], arr("Av", Av)),
        emit("guards", _TX + [("double*", "g")], arr("g", G)),
        emit("guard_grad", _TX + [("double*", "gt"), ("double*", "gx"), ("double*", "gp")],
             arr("gt", Gt) + arr("gx", flat(Gx)) + arr("gp", flat(Gp))),
    ]
    for k in range(NE):
        R = system.resets(k)
        Rx = g.jacobian(R, system.states)
        Rp = g.jacobian(R, system.params) if NP else [[] for _ in R]
        Rt = [g.diff(r, system.time) for r in R]
        bodies.append(emit(f"guard_{k}", _TX + [("double*", "g")], [("g[0]", G[k])]))
        bodies.append(emit(f"reset_{k}", _TX + [("double*", "xr")], arr("xr", R)))
        bodies.append(emit(f"reset_jac_{k}", _TX + [("double*", "Rx"), ("double*", "Rt"),
                                                   ("double*", "Rp")],
                           arr("Rx", flat(Rx)) + arr("Rt", Rt) + arr("Rp", flat(Rp))))

    tx_args = "t, x, p, mode"
    sig_tx = ", ".join(f"{t} {n}" for t, n in _TX)

    def dispatch(name, extra_params, extra_args):
        cases = "\n".join(f"    case {k}: return {P}{name}_{k}({tx_args}{extra_args});"
                          for k in range(NE))
        sig = f"int {P}{name}(int k, {sig_tx}{extra_params})"
        return sig, f"{sig} {{\n    switch (k) {{\n{cases}\n    default: return 1;\n    }}\n}}"

    dispatchers = [dispatch("guard", ", double* g", ", g"),
                   dispatch("reset", ", double* xr", ", xr"),
                   dispatch("reset_jac", ", double* Rx, double* Rt, double* Rp", ", Rx, Rt, Rp")]

    flags = [-1 if e.flag is None else e.flag for e in system.events]
    on_when = [e.on_when for e in system.events]
    terminal = [int(e.terminal) for e in system.events]
    table = lambda name, values: (f"static const int {P}{name}[{max(len(values), 1)}] = "
                                  f"{{{', '.join(map(str, values or [0]))}}};")
    info_sig = f"int {P}event_info(int k, int* flag, int* on_when, int* terminal)"
    info = "\n".join([table("ev_flag", flags), table("ev_on_when", on_when),
                      table("ev_terminal", terminal), f"""{info_sig} {{
    if (k < 0 || k >= {NE}) return 1;
    *flag = {P}ev_flag[k];
    *on_when = {P}ev_on_when[k];
    *terminal = {P}ev_terminal[k];
    return 0;
}}"""])

    depends, reach = system.stm_pattern()
    NPHI, SPARSE, stm_source = _stm(P, NX, NP, NM, NE, depends, reach)

    macros = dict(NX=NX, NP=NP, NM=NM, NE=NE, NPHI=NPHI, SPARSE=SPARSE)
    guard = f"HVC_{ident.upper()}_H"
    header = [f"/* Generated by hybrid-variational-compiler for system {system.name!r}. "
              "Do not edit. */", f"#ifndef {guard}", f"#define {guard}", ""]
    header += [f"#define {P.upper()}{k} {v}" for k, v in macros.items()]
    header.append("")
    header += [f"int {P}{name}(" + ", ".join(f"{t} {n}" for t, n in params) + ");"
               for name, params in fns]
    header += [sig + ";" for sig, _ in dispatchers]
    header += [info_sig + ";"]
    header += [
        f"int {P}stm_rhs(double t, const double* y, const double* p, const double* mode, "
        "int with_p, double* dy);",
        f"int {P}stm_jump(int k, double t, const double* xm, const double* xp, const double* p, "
        "const double* mm, const double* mp, double* s, int with_p);",
        f"void {P}stm_indices(int* out);",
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
    return P, "\n".join(header), source, macros


def _stm(P, NX, NP, NM, NE, depends, reach):
    """``(NPHI, SPARSE, C)``: the variational right-hand side and the saltation jump."""
    NX1, NP1, NE1 = max(NX, 1), max(NP, 1), max(NE, 1)
    NPHI = int(reach.sum())
    sparse = NPHI <= NX * NX // 2              # else not worth an indirection per entry
    if not sparse:
        NPHI = NX * NX
    jump = f"""
static int {P}jump(int k, double t, const double* xm, const double* xp, const double* p,
                   const double* mm, const double* mp, double* Phi, double* Psi) {{
    /* Phi+ = R_x Phi- + c (g_x Phi-) / gdot,  Psi+ = R_x Psi- + R_p + c (g_x Psi- + g_p) / gdot,
       c = F+ - R_x F- - R_t,  gdot = g_t + g_x F-. */
    int rc = 1;
    double* Fm = malloc(sizeof(double) * (5 * {NX1} + {NE1} * (1 + {NX1} + {NP1})
                                          + {NX1} * {NX1} + {NX1} * {NP1} + {NX1} * {NX1}
                                          + {NX1} * {NP1} + 2 * {NP1}));
    if (!Fm) return 3;
    double* Fp = Fm + {NX1};
    double* c = Fp + {NX1};
    double* Rt = c + {NX1};
    double* r = Rt + {NX1};
    double* gt = r + {NX1};
    double* gx = gt + {NE1};
    double* gp = gx + {NE1} * {NX1};
    double* Rx = gp + {NE1} * {NP1};
    double* Rp = Rx + {NX1} * {NX1};
    double* Phi0 = Rp + {NX1} * {NP1};
    double* Psi0 = Phi0 + {NX1} * {NX1};
    double* s = Psi0 + {NX1} * {NP1};
    if ((rc = {P}rhs(t, xm, p, mm, Fm))) goto done;
    if ((rc = {P}rhs(t, xp, p, mp, Fp))) goto done;
    if ((rc = {P}guard_grad(t, xm, p, mm, gt, gx, gp))) goto done;
    if ((rc = {P}reset_jac(k, t, xm, p, mm, Rx, Rt, Rp))) goto done;
    const double* g = gx + k * {NX1};
    double gdot = gt[k];
    for (int i = 0; i < {NX}; ++i) gdot += g[i] * Fm[i];
    if (gdot == 0.0) {{ rc = 2; goto done; }}     /* tangential crossing: no jump defined */
    for (int i = 0; i < {NX}; ++i) {{
        double v = Fp[i] - Rt[i];
        for (int j = 0; j < {NX}; ++j) v -= Rx[i * {NX1} + j] * Fm[j];
        c[i] = v;
    }}
    for (int i = 0; i < {NX} * {NX}; ++i) Phi0[i] = Phi[i];
    for (int j = 0; j < {NX}; ++j) {{
        double v = 0.0;
        for (int i = 0; i < {NX}; ++i) v += g[i] * Phi0[i * {NX} + j];
        r[j] = v / gdot;
    }}
    for (int i = 0; i < {NX}; ++i)
        for (int j = 0; j < {NX}; ++j) {{
            double v = c[i] * r[j];
            for (int m = 0; m < {NX}; ++m) v += Rx[i * {NX1} + m] * Phi0[m * {NX} + j];
            Phi[i * {NX} + j] = v;
        }}
    if (Psi && {NP} > 0) {{
        for (int i = 0; i < {NX} * {NP}; ++i) Psi0[i] = Psi[i];
        for (int j = 0; j < {NP}; ++j) {{
            double v = gp[k * {NP1} + j];
            for (int i = 0; i < {NX}; ++i) v += g[i] * Psi0[i * {NP1} + j];
            s[j] = v / gdot;
        }}
        for (int i = 0; i < {NX}; ++i)
            for (int j = 0; j < {NP}; ++j) {{
                double v = Rp[i * {NP1} + j] + c[i] * s[j];
                for (int m = 0; m < {NX}; ++m) v += Rx[i * {NX1} + m] * Psi0[m * {NP1} + j];
                Psi[i * {NP1} + j] = v;
            }}
    }}
    rc = 0;
done:
    free(Fm);
    return rc;
}}
"""
    psi = f"""
    if (with_p && {NP} > 0) {{
        const double* Psi = phi + {NPHI};
        double* dPsi = dphi + {NPHI};
        rc = {P}dfdp(t, y, p, mode, B);
        if (rc) goto done;
        for (int i = 0; i < {NX}; ++i)
            for (int j = 0; j < {NP}; ++j) {{
                double v = B[i * {NP1} + j];
                for (int k = 0; k < {NX}; ++k) v += A[i * {NX1} + k] * Psi[k * {NP1} + j];
                dPsi[i * {NP1} + j] = v;
            }}
    }}"""
    head = f"""
int {P}stm_rhs(double t, const double* y, const double* p, const double* mode, int with_p,
               double* dy) {{
    const double* phi = y + {NX};
    double* dphi = dy + {NX};
    double* A = malloc(sizeof(double) * ({NX1} * {NX1} + {NX1} * {NP1}));
    if (!A) return 3;
    double* B = A + {NX1} * {NX1};
    int rc = {P}rhs(t, y, p, mode, dy);
    if (rc) goto done;
    rc = {P}jac(t, y, p, mode, A);
    if (rc) goto done;"""
    tail = """
done:
    free(A);
    return rc;
}
"""
    if not sparse:
        body = f"""
    for (int i = 0; i < {NX}; ++i) {{    /* A is mostly zeros for a large system */
        double* row = dphi + i * {NX};
        for (int j = 0; j < {NX}; ++j) row[j] = 0.0;
        for (int k = 0; k < {NX}; ++k) {{
            const double a = A[i * {NX1} + k];
            if (a == 0.0) continue;
            const double* from = phi + k * {NX};
            for (int j = 0; j < {NX}; ++j) row[j] += a * from[j];
        }}
    }}"""
        rest = f"""
int {P}stm_jump(int k, double t, const double* xm, const double* xp, const double* p,
                const double* mm, const double* mp, double* s, int with_p) {{
    return {P}jump(k, t, xm, xp, p, mm, mp, s, with_p ? s + {NPHI} : 0);
}}

void {P}stm_indices(int* out) {{ for (int i = 0; i < {NPHI}; ++i) out[i] = i; }}
"""
        return NPHI, 0, jump + head + body + psi + tail + rest

    position = {}
    for i in range(NX):
        for j in range(NX):
            if reach[i, j]:
                position[i, j] = len(position)
    index, ptr, a, b = [], [0], [], []
    for (i, j), _ in position.items():
        index.append(i * NX + j)
        for k in range(NX):
            if depends[i, k] and (k, j) in position:
                a.append(i * NX1 + k)
                b.append(position[k, j])
        ptr.append(len(a))
    table = lambda name, values: (f"static const int {P}stm_{name}[{max(len(values), 1)}] = "
                                  f"{{{', '.join(map(str, values or [0]))}}};")
    tables = "\n".join([table("index", index), table("ptr", ptr), table("a", a), table("b", b)])
    body = f"""
    for (int s = 0; s < {NPHI}; ++s) {{
        double v = 0.0;
        for (int e = {P}stm_ptr[s]; e < {P}stm_ptr[s + 1]; ++e) v += A[{P}stm_a[e]] * phi[{P}stm_b[e]];
        dphi[s] = v;
    }}"""
    rest = f"""
int {P}stm_jump(int k, double t, const double* xm, const double* xp, const double* p,
                const double* mm, const double* mp, double* s, int with_p) {{
    double* Phi = calloc({NX1} * {NX1}, sizeof(double));
    if (!Phi) return 3;
    for (int e = 0; e < {NPHI}; ++e) Phi[{P}stm_index[e]] = s[e];
    int rc = {P}jump(k, t, xm, xp, p, mm, mp, Phi, with_p ? s + {NPHI} : 0);
    for (int e = 0; e < {NPHI}; ++e) s[e] = Phi[{P}stm_index[e]];
    free(Phi);
    return rc;
}}

void {P}stm_indices(int* out) {{ for (int e = 0; e < {NPHI}; ++e) out[e] = {P}stm_index[e]; }}
"""
    return NPHI, 1, tables + "\n" + jump + head + body + psi + tail + rest
