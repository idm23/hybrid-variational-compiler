"""Graphs as C99.

:func:`block` turns the steps some outputs need into C statements, one
``const double`` local per step. A long program is cut into helper functions:
a C compiler's time grows faster than the length of one function, and 60,000
statements take minutes as one function and seconds in pieces of 500.
:func:`function` wraps a block into a complete C function, and
:func:`extern_sources` gives the definitions of the :class:`Extern`\\ s a block
calls, to emit once per translation unit.

The C depends only on ``<math.h>``.
"""

import math

from hybrid_variational_compiler.graph import operands

CHUNK = 500              # statements per generated helper function

_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_C_NAME = {"abs": "fabs"}


def literal(value):
    """A double as C text."""
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "HUGE_VAL" if value > 0 else "(-HUGE_VAL)"
    text = repr(float(value))
    return text if value >= 0 else f"({text})"


def operand(graph, i, names):
    """The C text of step ``i`` as an operand: a constant, an input, or its local ``s<i>``."""
    step = graph.steps[i]
    if step[0] == "const":
        return literal(step[1])
    if step[0] == "input":
        return names[step[1]]
    return f"s{i}"


def statement(graph, k, operand):
    """The C expression computing step ``k``, its operands named by ``operand(id)``."""
    step = graph.steps[k]
    op = step[0]
    if op in _INFIX:
        return f"{operand(step[1])} {_INFIX[op]} {operand(step[2])}"
    if op == "neg":
        return f"-{operand(step[1])}"
    if op == "select":
        return f"({operand(step[1])} >= 0.0 ? {operand(step[2])} : {operand(step[3])})"
    if op == "call":
        return f"{step[1].name}({', '.join(operand(a) for a in step[2:])})"
    if op in ("pow", "atan2"):
        return f"{op}({operand(step[1])}, {operand(step[2])})"
    return f"{_C_NAME.get(op, op)}({operand(step[1])})"


def block(graph, outputs, names, prefix, params, chunk=CHUNK):
    """C for ``outputs``: ``(helpers, lines, operand)``.

    ``lines`` go in the calling function and define what ``operand(step)`` names.
    ``names`` maps input names to C text over the calling function's parameters
    ``params``, a list of ``(c_type, name)``, which helpers receive too.
    ``prefix`` makes the helpers' names unique.
    """
    order = graph.reachable(outputs)
    wanted = set(int(o) for o in outputs)
    if len(order) <= chunk:
        local = lambda i: operand(graph, i, names)
        lines = [f"    const double s{k} = {statement(graph, k, local)};" for k in order]
        return [], lines, local

    pieces = [order[i:i + chunk] for i in range(0, len(order), chunk)]
    piece_of = {k: n for n, piece in enumerate(pieces) for k in piece}
    # A value crosses pieces through an array; within a piece it is a local.
    shared = {k for k in order if k in wanted}
    for k in order:
        for a in operands(graph.steps[k]):
            if a in piece_of and piece_of[a] != piece_of[k]:
                shared.add(a)
    slot = {k: n for n, k in enumerate(sorted(shared))}

    def within(i):
        return f"v_[{slot[i]}]" if i in slot else operand(graph, i, names)

    signature = ", ".join([f"{t} {n}" for t, n in params] + ["double* restrict v_"])
    voids = " ".join(f"(void){n};" for _, n in params)
    call_args = ", ".join([n for _, n in params] + ["v_"])
    helpers = []
    lines = [f"    double v_[{max(len(slot), 1)}];", "    (void)v_;"]
    for n, piece in enumerate(pieces):
        body = [f"static void {prefix}_{n}({signature}) {{", f"    {voids}"]
        for k in piece:
            text = statement(graph, k, within)
            body.append(f"    v_[{slot[k]}] = {text};" if k in slot
                        else f"    const double s{k} = {text};")
        body.append("}")
        helpers.append("\n".join(body))
        lines.append(f"    {prefix}_{n}({call_args});")
    return helpers, lines, within


def function(graph, name, params, names, outputs, *, chunk=CHUNK, returns="int",
             static=False):
    """A C function ``name(params)`` assigning each ``(lvalue, step)`` of ``outputs``.

    ``params`` is a list of ``(c_type, name)`` and ``names`` maps the graph's
    input names to C text over them (``{"x": "y[0]"}``). It returns 0.
    """
    helpers, lines, local = block(graph, [s for _, s in outputs], names, f"{name}_h", params,
                                  chunk)
    head = ("static " if static else "") + f"{returns} {name}(" + ", ".join(
        f"{t} {n}" for t, n in params) + ")"
    body = [head + " {"]
    body += [f"    (void){n};" for _, n in params]
    body += lines
    body += [f"    {lhs} = {local(int(s))};" for lhs, s in outputs]
    body += ["    return 0;", "}"]
    return "\n\n".join(helpers + ["\n".join(body)])


def extern_sources(graph, outputs):
    """The C definitions of the externs ``outputs`` call, each once, in a stable order:
    the C they share first (each text once), then their own."""
    seen, shared, own = set(), [], []
    for k in graph.reachable(outputs):
        step = graph.steps[k]
        if step[0] == "call" and step[1].name not in seen:
            seen.add(step[1].name)
            text = (step[1].c_shared or "").strip()
            if text and text not in shared:
                shared.append(text)
            if step[1].c_source:
                own.append(step[1].c_source.strip())
    return shared + own
