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
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, TypeAlias

from hybrid_variational_compiler.graph import Graph
from hybrid_variational_compiler.program.steps import operands, quadrature_step
from hybrid_variational_compiler.program.tape import Program, Steps

if TYPE_CHECKING:
    from hybrid_variational_compiler.rewrite import Rewriter

CHUNK = 500              # statements per generated helper function

_INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/"}
_C_NAME = {"abs": "fabs"}

#: One step of the C: ``("step", id)``.
StepUnit: TypeAlias = tuple[Literal["step"], int]
#: Quadratures sharing a loop: ``("loop", bound input, nodes, weights, members, inner)``.
LoopUnit: TypeAlias = tuple[Literal["loop"], int, tuple[float, ...], tuple[float, ...], list[int], list[int]]
Unit: TypeAlias = StepUnit | LoopUnit
#: A C parameter: ``(c_type, name)``.
Param: TypeAlias = tuple[str, str]
#: The C text of a step's value.
Namer: TypeAlias = Callable[[int], str]


def literal(value: float) -> str:
    """A double as C text.

    Parameters
    ----------
    value : float
        The number, which may be infinite or NaN.

    Returns
    -------
    str
        A C expression that reads back as the same double.
    """
    if math.isnan(value):
        return "NAN"
    if math.isinf(value):
        return "HUGE_VAL" if value > 0 else "(-HUGE_VAL)"
    text = repr(float(value))
    return text if value >= 0 else f"({text})"


def operand(graph: Steps, i: int, names: Mapping[str, str]) -> str:
    """The C text of step ``i`` as an operand: a constant, an input, or its local ``s<i>``.

    Parameters
    ----------
    graph : Steps
        The graph the step is on.
    i : int
        The step.
    names : Mapping[str, str]
        C text for each input name.

    Returns
    -------
    str
        The C text.
    """
    step = graph.steps[i]
    if step[0] == "const":
        return literal(step[1])
    if step[0] == "input":
        return names[step[1]]
    return f"s{i}"


def statement(graph: Steps, k: int, name: Namer) -> str:
    """The C expression computing step ``k``, its operands named by ``name(id)``.

    Parameters
    ----------
    graph : Steps
        The graph the step is on.
    k : int
        The step, an operation.
    name : Namer
        Gives the C text of an operand.

    Returns
    -------
    str
        The C expression, with no trailing semicolon.

    Raises
    ------
    ValueError
        If step ``k`` is an input, a constant or a quadrature.
    """
    step = graph.steps[k]
    if step[0] == "input" or step[0] == "const":
        raise ValueError(f"step {k} is an input or a constant, not an operation")
    if step[0] == "select":
        return f"({name(step[1])} >= 0.0 ? {name(step[2])} : {name(step[3])})"
    if step[0] == "call":
        return f"{step[1].name}({', '.join(name(a) for a in step[2])})"
    if step[0] == "quad":
        raise ValueError(f"step {k} is a quadrature: its loop computes it")
    if len(step) == 3:
        op = step[0]
        if op in _INFIX:
            return f"{name(step[1])} {_INFIX[op]} {name(step[2])}"
        return f"{op}({name(step[1])}, {name(step[2])})"
    if step[0] == "neg":
        return f"-{name(step[1])}"
    return f"{_C_NAME.get(step[0], step[0])}({name(step[1])})"


def _first(unit: Unit) -> int:
    """The step a unit is ordered by: its own, or its first quadrature."""
    return unit[1] if unit[0] == "step" else unit[4][0]


def _units(graph: Program, steps: Sequence[int], active: int) -> list[Unit]:
    """The ``steps`` (ascending) of one level of the C, as units in an order to evaluate
    them: ``("step", k)``, or ``("loop", v, nodes, weights, members, inner)`` for the
    quadratures ``members`` over the bound input ``v`` at the same nodes, whose bodies'
    steps that depend on a bound input not yet looped over (``inner``) are computed
    once per node. ``active`` holds the bits of the inputs bound by enclosing loops."""
    dep = graph.tape.dependencies
    inactive = graph.tape.bound & ~active
    level = [k for k in steps if not dep[k] & inactive]
    quads = [k for k in level if graph.steps[k][0] == "quad"]
    if not quads:
        return [("step", k) for k in level]
    # A quadrature's depth is the longest chain of quadratures it needs, itself included.
    # Those over the same input and nodes at the same depth share a loop: none needs
    # another, and a loop only needs loops of smaller depth, so the loops order.
    depth: dict[int, int] = {}
    for k in steps:
        d = max((depth.get(a, 0) for a in operands(graph.steps[k])), default=0)
        depth[k] = d + 1 if graph.steps[k][0] == "quad" else d
    grouped: dict[tuple[int, tuple[float, ...], tuple[float, ...], int], list[int]] = {}
    bodies: dict[int, int] = {}
    for k in quads:
        _, v, nodes, weights, body = quadrature_step(graph, k)
        grouped.setdefault((v, nodes, weights, depth[k]), []).append(k)
        bodies[k] = body
    level_set, step_set = set(level), set(steps)
    units: list[Unit] = []
    unit_of: dict[int, int] = {}
    for k in level:
        if graph.steps[k][0] != "quad":
            unit_of[k] = len(units)
            units.append(("step", k))
    for (v, nodes, weights, _), members in grouped.items():
        inner: set[int] = set()
        stack = [bodies[m] for m in members]
        while stack:
            j = stack.pop()
            if j in inner or j in level_set or j not in step_set:
                continue
            inner.add(j)
            stack.extend(operands(graph.steps[j]))
        for m in members:
            unit_of[m] = len(units)
        units.append(("loop", v, nodes, weights, members, sorted(inner)))
    # in an order to evaluate them, each as early as the steps' ids allow
    users: list[list[int]] = [[] for _ in units]
    count = [0] * len(units)
    for u, unit in enumerate(units):
        reads = (operands(graph.steps[unit[1]]) if unit[0] == "step"
                 else [a for j in unit[5] for a in operands(graph.steps[j])])
        for d in {unit_of[a] for a in reads if a in unit_of} - {u}:
            count[u] += 1
            users[d].append(u)
    heap = [(_first(units[u]), u) for u in range(len(units)) if not count[u]]
    heapq.heapify(heap)
    out = []
    while heap:
        _, u = heapq.heappop(heap)
        out.append(units[u])
        for w in users[u]:
            count[w] -= 1
            if not count[w]:
                heapq.heappush(heap, (_first(units[w]), w))
    if len(out) != len(units):
        raise RuntimeError("the loops of the quadratures do not order")
    return out


def _size(unit: Unit) -> int:
    return 1 if unit[0] == "step" else len(unit[4]) + len(unit[5])


def _products(unit: Unit) -> list[int]:
    return [unit[1]] if unit[0] == "step" else list(unit[4])


def _reads(graph: Steps, unit: Unit) -> list[int]:
    if unit[0] == "step":
        return list(operands(graph.steps[unit[1]]))
    inner = set(unit[5])
    return [a for j in unit[5] for a in operands(graph.steps[j]) if a not in inner]


def _local_assign(k: int, text: str) -> str:
    return f"const double s{k} = {text};"


def _local_sum(m: int) -> tuple[str, str]:
    return f"double s{m} = 0.0;", f"s{m}"


def _emit(graph: Program, unit: Unit, name: Namer, assign: Callable[[int, str], str],
          accumulate: Callable[[int], tuple[str, str]], indent: str, active: int,
          loops: Mapping[int, str]) -> list[str]:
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
    looped = {**loops, v: loop_var}

    def local(i: int) -> str:
        if i in looped:
            return looped[i]
        return name(i)

    active = active | graph.tape.bit(v)
    for sub in _units(graph, inner, active):
        lines += _emit(graph, sub, local, _local_assign, _local_sum, inside, active, looped)
    for m in members:
        lines.append(f"{inside}{sums[m]} += qw{u}[i{u}] * {local(quadrature_step(graph, m)[4])};")
    lines.append(f"{indent}}}")
    return lines


def block(graph: Graph, outputs: Iterable[int], names: Mapping[str, str], prefix: str,
          params: Sequence[Param], chunk: int = CHUNK,
          rewriter: "Rewriter | None" = None) -> tuple[list[str], list[str], Namer]:
    """C for ``outputs``, split into helper functions when it is long.

    The lines go in the calling function and define what the returned ``operand`` names.

    Parameters
    ----------
    graph : Graph
        The graph the outputs are on.
    outputs : Iterable[int]
        Steps to compute.
    names : Mapping[str, str]
        C text for each input name, over the calling function's parameters.
    prefix : str
        Makes the helpers' names unique.
    params : Sequence[Param]
        The calling function's parameters as ``(c_type, name)``, which helpers receive too.
    chunk : int, default CHUNK
        Most statements one function may hold.
    rewriter : Rewriter | None, default None
        If given, the C computes the outputs by the cheaper program it finds, if it finds one.

    Returns
    -------
    tuple[list[str], list[str], Namer]
        The helper functions, the lines, and the function naming an output's C text. That function takes steps of
        ``graph`` even when the program was rewritten.
    """
    wanted = {int(o) for o in outputs}
    if rewriter is not None:
        from hybrid_variational_compiler.rewrite import Rewritten

        result = rewriter(graph, wanted)
        if isinstance(result, Rewritten):
            helpers, lines, inner = _block(result.graph, set(result.outputs.values()), names, prefix,
                                           params, chunk)
            outputs_of = result.outputs

            def operand_of(i: int) -> str:
                return inner(outputs_of[i])

            return helpers, lines, operand_of
    return _block(graph, wanted, names, prefix, params, chunk)


def _block(graph: Graph, wanted: set[int], names: Mapping[str, str], prefix: str,
           params: Sequence[Param], chunk: int) -> tuple[list[str], list[str], Namer]:
    order = graph.reachable(wanted)
    units = _units(graph, order, 0)
    if sum(_size(u) for u in units) <= chunk:

        def local(i: int) -> str:
            return operand(graph, i, names)

        lines = []
        for unit in units:
            lines += _emit(graph, unit, local, _local_assign, _local_sum, "    ", 0, {})
        return [], lines, local

    pieces: list[list[Unit]] = [[]]
    size = 0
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

    def within(i: int) -> str:
        return f"v_[{slot[i]}]" if i in slot else operand(graph, i, names)

    def assign(k: int, text: str) -> str:
        return f"v_[{slot[k]}] = {text};" if k in slot else f"const double s{k} = {text};"

    def accumulate(m: int) -> tuple[str, str]:
        if m in slot:
            return f"v_[{slot[m]}] = 0.0;", f"v_[{slot[m]}]"
        return _local_sum(m)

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


def function(graph: Graph, name: str, params: Sequence[Param], names: Mapping[str, str],
             outputs: Sequence[tuple[str, int]], *, chunk: int = CHUNK, returns: str = "int",
             static: bool = False, rewriter: "Rewriter | None" = None) -> str:
    """A C function ``name(params)`` assigning each output. It returns 0.

    Parameters
    ----------
    graph : Graph
        The graph the outputs are on.
    name : str
        The function's name.
    params : Sequence[Param]
        Its parameters as ``(c_type, name)``.
    names : Mapping[str, str]
        C text for each input name, over the parameters (``{"x": "y[0]"}``).
    outputs : Sequence[tuple[str, int]]
        What to assign, as ``(lvalue, step)``.
    chunk : int, default CHUNK
        Most statements one function may hold.
    returns : str, default 'int'
        The function's return type.
    static : bool, default False
        Whether the function is private to its file.
    rewriter : Rewriter | None, default None
        If given, looks for a cheaper program for the outputs first.

    Returns
    -------
    str
        The function's C text, after any helpers it calls.
    """
    helpers, lines, local = block(graph, [s for _, s in outputs], names, f"{name}_h", params, chunk, rewriter)
    head = ("static " if static else "") + f"{returns} {name}(" + ", ".join(
        f"{t} {n}" for t, n in params) + ")"
    body = [head + " {"]
    body += [f"    (void){n};" for _, n in params]
    body += lines
    body += [f"    {lhs} = {local(int(s))};" for lhs, s in outputs]
    body += ["    return 0;", "}"]
    return "\n\n".join([*helpers, "\n".join(body)])


def extern_sources(graph: Program, outputs: Iterable[int]) -> list[str]:
    """The C definitions of the externs that outputs call, each once, in a stable order.

    Parameters
    ----------
    graph : Program
        The graph the outputs are on.
    outputs : Iterable[int]
        Steps whose externs are wanted.

    Returns
    -------
    list[str]
        The C the externs share first (each text once), then their own.
    """
    seen: set[str] = set()
    shared: list[str] = []
    own: list[str] = []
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
