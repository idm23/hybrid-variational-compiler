"""Derivatives of a graph's steps, recorded as more steps on the same graph.

Forward mode pushes tangents from the inputs (:func:`diff`, :func:`jvp`); reverse mode pulls
cotangents back from the outputs (:func:`vjp`, :func:`gradient`). :func:`tangent` and
:func:`pullback` hold the rule of each operation. :func:`diff`, :func:`jvp`,
:func:`directional`, :func:`vjp`, :func:`gradient` and :func:`jacobian` are bound as methods
of :class:`~hybrid_variational_compiler.graph.Graph`.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

from hybrid_variational_compiler.program.arithmetic import record_quadrature
from hybrid_variational_compiler.program.operations import UnsupportedError
from hybrid_variational_compiler.program.steps import operands, quadrature_step

if TYPE_CHECKING:
    from hybrid_variational_compiler.graph import Graph


def partials_of(graph: "Graph", k: int) -> list[int]:
    """The partial derivatives of an extern's call, recorded once.

    Parameters
    ----------
    graph : Graph
        The graph the call is on.
    k : int
        The call's step.

    Returns
    -------
    list[int]
        One step per argument.

    Raises
    ------
    ValueError
        If step ``k`` is not a call, or its extern gives the wrong number of partials.
    """
    p = graph.derived.partials.get(k)
    if p is None:
        step = graph.steps[k]
        if step[0] != "call":
            raise ValueError(f"step {k} is not a call")
        p = [int(i) for i in step[1].partials(graph, list(step[2]))]
        if len(p) != step[1].arity:
            raise ValueError(f"{step[1].name}: partials must give one step per argument")
        graph.derived.partials[k] = p
    return p


def tangent(graph: "Graph", k: int, var: int, d: Mapping[int, int]) -> int:
    """The tangent of step ``k`` from its operands' tangents.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    k : int
        The step to differentiate.
    var : int
        The input whose tangent is one, or -1 when ``d`` already holds the inputs' tangents.
    d : Mapping[int, int]
        Each operand's tangent, step to step.

    Returns
    -------
    int
        The tangent's step.

    Raises
    ------
    UnsupportedError
        If the step's operation has no derivative rule.
    """
    step = graph.steps[k]
    if step[0] == "input":
        return graph.one if k == var else graph.zero
    if step[0] == "const":
        return graph.zero
    if step[0] == "call":
        out = graph.zero
        for arg, partial in zip(step[2], partials_of(graph, k), strict=True):
            if d[arg] != graph.zero:
                out = graph.add(out, graph.mul(partial, d[arg]))
        return out
    if step[0] == "quad":
        return record_quadrature(graph, d[step[4]], *step[1:4])
    if step[0] == "select":
        return graph.select(step[1], d[step[2]], d[step[3]])
    a = step[1]
    if step[0] == "add":
        return graph.add(d[a], d[step[2]])
    if step[0] == "sub":
        return graph.sub(d[a], d[step[2]])
    if step[0] == "mul":
        b = step[2]
        return graph.add(graph.mul(d[a], b), graph.mul(a, d[b]))
    if step[0] == "div":
        b = step[2]
        return graph.div(graph.sub(d[a], graph.mul(k, d[b])), b)
    if step[0] == "atan2":
        y, x = a, step[2]
        num = graph.sub(graph.mul(x, d[y]), graph.mul(y, d[x]))
        return graph.div(num, graph.add(graph.mul(x, x), graph.mul(y, y)))
    if step[0] == "pow":
        b = step[2]
        out = graph.zero
        if d[a] != graph.zero:
            out = graph.mul(graph.mul(b, graph.pow(a, graph.sub(b, graph.one))), d[a])
        if d[b] != graph.zero:
            out = graph.add(out, graph.mul(graph.mul(graph.unary("log", a), k), d[b]))
        return out
    op, da = step[0], d[a]
    if op == "neg":
        return graph.neg(da)
    if op == "sqrt":
        return graph.div(da, graph.mul(graph.const(2.0), k))
    if op == "sin":
        return graph.mul(graph.unary("cos", a), da)
    if op == "cos":
        return graph.neg(graph.mul(graph.unary("sin", a), da))
    if op == "tan":
        return graph.mul(graph.add(graph.one, graph.mul(k, k)), da)
    if op == "exp":
        return graph.mul(k, da)
    if op == "log":
        return graph.div(da, a)
    if op == "asin":
        return graph.div(da, graph.sqrt(graph.sub(graph.one, graph.mul(a, a))))
    if op == "acos":
        return graph.neg(graph.div(da, graph.sqrt(graph.sub(graph.one, graph.mul(a, a)))))
    if op == "atan":
        return graph.div(da, graph.add(graph.one, graph.mul(a, a)))
    if op == "sinh":
        return graph.mul(graph.unary("cosh", a), da)
    if op == "cosh":
        return graph.mul(graph.unary("sinh", a), da)
    if op == "tanh":
        return graph.mul(graph.sub(graph.one, graph.mul(k, k)), da)
    if op == "abs":
        return graph.select(a, da, graph.neg(da))
    raise UnsupportedError(op)


def pullback(graph: "Graph", k: int, a: int) -> list[tuple[int, int]]:
    """How a step's cotangent is shared among its operands.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    k : int
        The step to pull back through.
    a : int
        Its cotangent.

    Returns
    -------
    list[tuple[int, int]]
        Pairs of an operand and its share. An operand read twice appears twice.

    Raises
    ------
    UnsupportedError
        If the step's operation has no derivative rule.
    """
    step = graph.steps[k]
    if step[0] == "call":
        return [(arg, graph.mul(a, p)) for arg, p in zip(step[2], partials_of(graph, k), strict=True)]
    if step[0] == "quad":
        return quadrature_pullback(graph, k, a)
    if step[0] == "input" or step[0] == "const":
        return []
    if step[0] == "select":
        return [(step[2], graph.select(step[1], a, graph.zero)),
                (step[3], graph.select(step[1], graph.zero, a))]
    x = step[1]
    if step[0] == "add":
        return [(x, a), (step[2], a)]
    if step[0] == "sub":
        return [(x, a), (step[2], graph.neg(a))]
    if step[0] == "mul":
        return [(x, graph.mul(a, step[2])), (step[2], graph.mul(a, x))]
    if step[0] == "div":
        y = step[2]
        q = graph.div(a, y)
        return [(x, q), (y, graph.neg(graph.mul(q, k)))]
    if step[0] == "atan2":
        y_, x_ = x, step[2]
        r2 = graph.add(graph.mul(x_, x_), graph.mul(y_, y_))
        return [(y_, graph.div(graph.mul(a, x_), r2)),
                (x_, graph.neg(graph.div(graph.mul(a, y_), r2)))]
    if step[0] == "pow":
        y = step[2]
        pushes = [(x, graph.mul(a, graph.mul(y, graph.pow(x, graph.sub(y, graph.one)))))]
        if graph.tape.dependencies[y]:
            pushes.append((y, graph.mul(a, graph.mul(graph.unary("log", x), k))))
        return pushes
    op = step[0]
    if op == "neg":
        return [(x, graph.neg(a))]
    if op == "sqrt":
        return [(x, graph.div(a, graph.mul(graph.const(2.0), k)))]
    if op == "sin":
        return [(x, graph.mul(a, graph.unary("cos", x)))]
    if op == "cos":
        return [(x, graph.neg(graph.mul(a, graph.unary("sin", x))))]
    if op == "tan":
        return [(x, graph.mul(a, graph.add(graph.one, graph.mul(k, k))))]
    if op == "exp":
        return [(x, graph.mul(a, k))]
    if op == "log":
        return [(x, graph.div(a, x))]
    if op == "asin":
        return [(x, graph.div(a, graph.sqrt(graph.sub(graph.one, graph.mul(x, x)))))]
    if op == "acos":
        return [(x, graph.neg(graph.div(a, graph.sqrt(graph.sub(graph.one, graph.mul(x, x))))))]
    if op == "atan":
        return [(x, graph.div(a, graph.add(graph.one, graph.mul(x, x))))]
    if op == "sinh":
        return [(x, graph.mul(a, graph.unary("cosh", x)))]
    if op == "cosh":
        return [(x, graph.mul(a, graph.unary("sinh", x)))]
    if op == "tanh":
        return [(x, graph.mul(a, graph.sub(graph.one, graph.mul(k, k))))]
    if op == "abs":
        return [(x, graph.select(x, a, graph.neg(a)))]
    raise UnsupportedError(op)


def quadrature_pullback(graph: "Graph", k: int, a: int) -> list[tuple[int, int]]:
    """Pull a quadrature's cotangent back through its body, node by node.

    The shares of the steps outside the body, which do not depend on the bound input,
    are quadratures of what reaches them.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    k : int
        The quadrature's step.
    a : int
        Its cotangent.

    Returns
    -------
    list[tuple[int, int]]
        Pairs of a step outside the body and its share.
    """
    _, v, nodes, weights, body = quadrature_step(graph, k)
    bit = graph.tape.bit(v)
    inside = {body: a}
    outside: dict[int, int] = {}
    for j in reversed([j for j in graph.reachable([body]) if graph.tape.dependencies[j] & bit]):
        c = inside.get(j)
        if c is None or c == graph.zero:
            continue
        for arg, share in pullback(graph, j, c):
            if share == graph.zero or not graph.tape.dependencies[arg]:
                continue
            if graph.tape.dependencies[arg] & bit:
                if graph.steps[arg][0] != "input":          # not the bound input itself
                    inside[arg] = graph.add(inside[arg], share) if arg in inside else share
            else:
                outside[arg] = graph.add(outside[arg], share) if arg in outside else share
    return [(arg, record_quadrature(graph, share, v, nodes, weights)) for arg, share in outside.items()]


def diff(graph: "Graph", i: int, name: str) -> int:
    """The step of ``d(step i)/d(input name)``, recorded on this graph.

    Derivatives with respect to one input are remembered, so the columns of a
    Jacobian share their work.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    i : int
        The step to differentiate.
    name : str
        The input to differentiate with respect to.

    Returns
    -------
    int
        The derivative's step.
    """
    if not graph.depends_on(i, name):
        return graph.zero
    var = graph.inputs[name]
    grad = graph.derived.along.setdefault(var, {})
    if i in grad:
        return grad[i]
    bit = graph.tape.bit(var)
    stack = [i]
    while stack:
        k = stack[-1]
        if k in grad:
            stack.pop()
            continue
        args = operands(graph.steps[k])
        missing = [a for a in args if graph.tape.dependencies[a] & bit and a not in grad]
        if missing:
            stack.extend(missing)
            continue
        d = {a: grad[a] if graph.tape.dependencies[a] & bit else graph.zero for a in args}
        grad[k] = tangent(graph, k, var, d)
        stack.pop()
    return grad[i]


def jvp(graph: "Graph", outputs: Iterable[int], tangents: Mapping[str, int]) -> list[int]:
    """Forward mode: the outputs' derivatives along one direction, in one pass.

    Output ``i`` gives ``sum_j d(output i)/d(input j) * tangents[j]``.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    outputs : Iterable[int]
        Steps to differentiate.
    tangents : Mapping[str, int]
        The direction, from input name to step; inputs left out are held fixed.

    Returns
    -------
    list[int]
        One step per output.
    """
    bits = graph.tape.bits(tangents)
    seen: dict[int, int] = {}
    out = []
    for output in outputs:
        i = int(output)
        if not graph.tape.dependencies[i] & bits:
            out.append(graph.zero)
            continue
        stack = [i]
        while stack:
            k = stack[-1]
            if k in seen:
                stack.pop()
                continue
            step = graph.steps[k]
            if step[0] == "input":
                seen[k] = int(tangents.get(step[1], graph.zero))
                stack.pop()
                continue
            args = operands(step)
            missing = [a for a in args if graph.tape.dependencies[a] & bits and a not in seen]
            if missing:
                stack.extend(missing)
                continue
            d = {a: seen[a] if graph.tape.dependencies[a] & bits else graph.zero for a in args}
            seen[k] = tangent(graph, k, -1, d)
            stack.pop()
        out.append(seen[i])
    return out


def directional(graph: "Graph", i: int, seeds: Mapping[str, int]) -> int:
    """The derivative of one step along a direction.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    i : int
        The step to differentiate.
    seeds : Mapping[str, int]
        The direction, from input name to step.

    Returns
    -------
    int
        The step of ``sum d(step i)/d(input) * seed``.
    """
    return graph.jvp([i], seeds)[0]


def vjp(graph: "Graph", outputs: Sequence[int], cotangents: Sequence[int], wrt: Iterable[str]) -> list[int]:
    """Reverse mode: ``sum_i cotangents[i] * d(outputs[i])/d(name)`` for each name, in one backward pass.

    With the costates as cotangents and the dynamics as outputs, this is
    ``(df/dx)^T lambda``: the costate equations without writing out ``df/dx``.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    outputs : Sequence[int]
        Steps to differentiate.
    cotangents : Sequence[int]
        One weight per output, as steps.
    wrt : Iterable[str]
        Names of the inputs to differentiate with respect to.

    Returns
    -------
    list[int]
        One step per name in ``wrt``.
    """
    adjoint: dict[int, int] = {}
    for output, cotangent in zip(outputs, cotangents, strict=True):
        o, c = int(output), int(cotangent)
        if c != graph.zero:
            adjoint[o] = graph.add(adjoint[o], c) if o in adjoint else c
    order = sorted(set(graph.reachable(list(adjoint))) | set(adjoint), reverse=True)
    for k in order:
        a = adjoint.get(k)
        if a is None or a == graph.zero:
            continue
        if graph.steps[k][0] in ("input", "const"):
            continue
        for arg, share in pullback(graph, k, a):
            if graph.tape.dependencies[arg] and share != graph.zero:
                adjoint[arg] = graph.add(adjoint[arg], share) if arg in adjoint else share
    return [adjoint.get(graph.inputs[n], graph.zero) if n in graph.inputs else graph.zero
            for n in wrt]


def gradient(graph: "Graph", i: int, names: Iterable[str]) -> list[int]:
    """The gradient of one step, in one reverse pass.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    i : int
        The step to differentiate.
    names : Iterable[str]
        Names of the inputs to differentiate with respect to.

    Returns
    -------
    list[int]
        One step per name.
    """
    return graph.vjp([i], [graph.one], names)


def jacobian(graph: "Graph", outputs: Iterable[int], wrt: Sequence[str],
             mode: Literal["auto", "forward", "reverse"] = "auto") -> list[list[int]]:
    """``J[i][j] = d(outputs[i])/d(wrt[j])`` as steps. Entries zero by structure cost nothing.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    outputs : Iterable[int]
        Steps to differentiate, one per row.
    wrt : Sequence[str]
        Names of the inputs, one per column.
    mode : Literal[auto, forward, reverse], default 'auto'
        ``"forward"`` takes one pass per input, ``"reverse"`` one per output, and ``"auto"`` whichever is fewer.

    Returns
    -------
    list[list[int]]
        The Jacobian's rows.

    Raises
    ------
    ValueError
        If ``mode`` is none of the three.
    """
    ids = [int(o) for o in outputs]
    pattern = graph.structure(ids, wrt)
    if mode == "auto":
        live_in = int(pattern.any(axis=0).sum())
        live_out = int(pattern.any(axis=1).sum())
        mode = "forward" if live_in <= live_out else "reverse"
    jac = [[graph.zero] * len(wrt) for _ in ids]
    if mode == "forward":
        for j, name in enumerate(wrt):
            for i, o in enumerate(ids):
                if pattern[i, j]:
                    jac[i][j] = graph.diff(o, name)
    elif mode == "reverse":
        for i, o in enumerate(ids):
            if pattern[i].any():
                jac[i] = graph.vjp([o], [graph.one], wrt)
    else:
        raise ValueError(f"mode is 'forward', 'reverse' or 'auto', not {mode!r}")
    return jac
