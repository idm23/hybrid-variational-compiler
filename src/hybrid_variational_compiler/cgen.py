"""Graphs as C99.

:func:`block` turns the steps some outputs need into C statements, one
``const double`` local per step. A long program is cut into helper functions:
a C compiler's time grows faster than the length of one function, and 60,000
statements take minutes as one function and seconds in pieces of 500.
:func:`function` wraps a block into a complete C function, and
:func:`extern_sources` gives the definitions of the :class:`Extern`\\ s a block
calls, to emit once per translation unit.

A quadrature (:meth:`~hybrid_variational_compiler.graph.Graph.quadrature`) becomes a
loop over its nodes, holding its body's steps that depend on the bound input; the
quadratures over the same input and nodes share one loop (unless one needs another),
and a loop is never cut between helper functions.

The C depends only on ``<math.h>``.
"""

import heapq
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


def _units(graph, steps, active):
    """The ``steps`` (ascending) of one level of the C, as units in an order to evaluate
    them: ``("step", k)``, or ``("loop", v, nodes, weights, members, inner)`` for the
    quadratures ``members`` over the bound input ``v`` at the same nodes, whose bodies'
    steps that depend on a bound input not yet looped over (``inner``) are computed
    once per node. ``active`` holds the bits of the inputs bound by enclosing loops."""
    dep = graph._depends
    inactive = graph._bound & ~active
    level = [k for k in steps if not dep[k] & inactive]
    quads = [k for k in level if graph.steps[k][0] == "quad"]
    if not quads:
        return [("step", k) for k in level]
    # A quadrature's depth is the longest chain of quadratures it needs, itself included.
    # Those over the same input and nodes at the same depth share a loop: none needs
    # another, and a loop only needs loops of smaller depth, so the loops order.
    depth = {}
    for k in steps:
        d = max((depth.get(a, 0) for a in operands(graph.steps[k])), default=0)
        depth[k] = d + 1 if graph.steps[k][0] == "quad" else d
    groups = {}
    for k in quads:
        groups.setdefault((*graph.steps[k][1:4], depth[k]), []).append(k)
    groups = [(key[:3], members) for key, members in groups.items()]
    level_set, step_set = set(level), set(steps)
    units, unit_of = [], {}
    for k in level:
        if graph.steps[k][0] != "quad":
            unit_of[k] = len(units)
            units.append(("step", k))
    for key, members in groups:
        inner, stack = set(), [graph.steps[m][4] for m in members]
        while stack:
            j = stack.pop()
            if j in inner or j in level_set or j not in step_set:
                continue
            inner.add(j)
            stack.extend(operands(graph.steps[j]))
        for m in members:
            unit_of[m] = len(units)
        units.append(("loop", *key, members, sorted(inner)))
    # in an order to evaluate them, each as early as the steps' ids allow
    users, count = [[] for _ in units], [0] * len(units)
    for u, unit in enumerate(units):
        reads = (operands(graph.steps[unit[1]]) if unit[0] == "step"
                 else [a for j in unit[5] for a in operands(graph.steps[j])])
        for d in {unit_of[a] for a in reads if a in unit_of} - {u}:
            count[u] += 1
            users[d].append(u)
    first = lambda u: units[u][1] if units[u][0] == "step" else units[u][4][0]
    heap = [(first(u), u) for u in range(len(units)) if not count[u]]
    heapq.heapify(heap)
    out = []
    while heap:
        _, u = heapq.heappop(heap)
        out.append(units[u])
        for w in users[u]:
            count[w] -= 1
            if not count[w]:
                heapq.heappush(heap, (first(w), w))
    if len(out) != len(units):
        raise RuntimeError("the loops of the quadratures do not order")
    return out


def _size(unit):
    return 1 if unit[0] == "step" else len(unit[4]) + len(unit[5])


def _products(unit):
    return [unit[1]] if unit[0] == "step" else list(unit[4])


def _reads(graph, unit):
    if unit[0] == "step":
        return list(operands(graph.steps[unit[1]]))
    inner = set(unit[5])
    return [a for j in unit[5] for a in operands(graph.steps[j]) if a not in inner]


def _emit(graph, unit, name, assign, accumulate, indent, active, loops):
    """C lines for ``unit``. ``name(i)`` is the C text of step ``i``'s value at this
    level, ``assign(k, text)`` the statement defining step ``k`` there, and
    ``accumulate(m)`` the ``(declaration, lvalue)`` of quadrature ``m``'s sum."""
    if unit[0] == "step":
        k = unit[1]
        return [indent + assign(k, statement(graph, k, name))]
    _, v, nodes, weights, members, inner = unit
    u = members[0]
    n = len(nodes)
    loop_var = f"q{u}"
    lines = [f"{indent}static const double qn{u}[{n}] = {{{', '.join(literal(x) for x in nodes)}}};",
             f"{indent}static const double qw{u}[{n}] = {{{', '.join(literal(w) for w in weights)}}};"]
    sums = {}
    for m in members:
        declaration, lvalue = accumulate(m)
        lines.append(indent + declaration)
        sums[m] = lvalue
    lines.append(f"{indent}for (int i{u} = 0; i{u} < {n}; ++i{u}) {{")
    inside = indent + "    "
    lines.append(f"{inside}const double {loop_var} = qn{u}[i{u}];")
    loops = {**loops, v: loop_var}

    def local(i):
        if i in loops:
            return loops[i]
        return name(i)

    active = active | graph._bit[v]
    for sub in _units(graph, inner, active):
        lines += _emit(graph, sub, local, lambda k, text: f"const double s{k} = {text};",
                       lambda m: (f"double s{m} = 0.0;", f"s{m}"), inside, active, loops)
    for m in members:
        lines.append(f"{inside}{sums[m]} += qw{u}[i{u}] * {local(graph.steps[m][4])};")
    lines.append(f"{indent}}}")
    return lines


def block(graph, outputs, names, prefix, params, chunk=CHUNK):
    """C for ``outputs``: ``(helpers, lines, operand)``.

    ``lines`` go in the calling function and define what ``operand(step)`` names.
    ``names`` maps input names to C text over the calling function's parameters
    ``params``, a list of ``(c_type, name)``, which helpers receive too.
    ``prefix`` makes the helpers' names unique.
    """
    order = graph.reachable(outputs)
    wanted = set(int(o) for o in outputs)
    units = _units(graph, order, 0)
    local_sum = lambda m: (f"double s{m} = 0.0;", f"s{m}")
    if sum(_size(u) for u in units) <= chunk:
        local = lambda i: operand(graph, i, names)
        lines = []
        for unit in units:
            lines += _emit(graph, unit, local, lambda k, text: f"const double s{k} = {text};",
                           local_sum, "    ", 0, {})
        return [], lines, local

    pieces, size = [[]], 0
    for unit in units:
        if size and size + _size(unit) > chunk:
            pieces.append([])
            size = 0
        pieces[-1].append(unit)
        size += _size(unit)
    piece_of = {k: n for n, piece in enumerate(pieces) for unit in piece for k in _products(unit)}
    # A value crosses pieces through an array; within a piece it is a local.
    shared = {k for k in piece_of if k in wanted}
    for n, piece in enumerate(pieces):
        for unit in piece:
            for a in _reads(graph, unit):
                if a in piece_of and piece_of[a] != n:
                    shared.add(a)
    slot = {k: n for n, k in enumerate(sorted(shared))}

    def within(i):
        return f"v_[{slot[i]}]" if i in slot else operand(graph, i, names)

    def assign(k, text):
        return f"v_[{slot[k]}] = {text};" if k in slot else f"const double s{k} = {text};"

    def accumulate(m):
        if m in slot:
            return f"v_[{slot[m]}] = 0.0;", f"v_[{slot[m]}]"
        return local_sum(m)

    signature = ", ".join([f"{t} {n}" for t, n in params] + ["double* restrict v_"])
    voids = " ".join(f"(void){n};" for _, n in params)
    call_args = ", ".join([n for _, n in params] + ["v_"])
    helpers = []
    lines = [f"    double v_[{max(len(slot), 1)}];", "    (void)v_;"]
    for n, piece in enumerate(pieces):
        body = [f"static void {prefix}_{n}({signature}) {{", f"    {voids}"]
        for unit in piece:
            body += _emit(graph, unit, within, assign, accumulate, "    ", 0, {})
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
