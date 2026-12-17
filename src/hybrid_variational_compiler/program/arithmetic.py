"""Recording operations on a graph, with constants folded and signs normalized.

Every function is bound as a method of :class:`~hybrid_variational_compiler.graph.Graph`.
Operands and results are step ids.
"""

import math
from collections.abc import Iterable

from hybrid_variational_compiler.program.nodes import Extern
from hybrid_variational_compiler.program.operations import FOLD, BinaryOp, UnaryOp, UnsupportedError
from hybrid_variational_compiler.program.tape import Recorder


def add(graph: Recorder, a: int, b: int) -> int:
    """Record ``a + b``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        First term.
    b : int
        Second term.

    Returns
    -------
    int
        The sum's step. Equal sums merge whatever their order, and a negated term becomes a subtraction.
    """
    x, y = graph.value(a), graph.value(b)
    if x is not None and y is not None:
        return graph.const(x + y)
    if x == 0.0:
        return b
    if y == 0.0:
        return a
    sa, sb = graph.steps[a], graph.steps[b]
    if sa[0] == "neg" and sb[0] == "neg":
        return graph.neg(graph.add(sa[1], sb[1]))
    if sb[0] == "neg":
        return graph.sub(a, sb[1])
    if sa[0] == "neg":
        return graph.sub(b, sa[1])
    if a > b:
        a, b = b, a
    return graph.tape.record(("add", a, b))


def neg(graph: Recorder, a: int) -> int:
    """Record ``-a``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        The step to negate.

    Returns
    -------
    int
        The negation's step; a double negation gives back the original.
    """
    x = graph.value(a)
    if x is not None:
        return graph.const(-x)
    step = graph.steps[a]
    if step[0] == "neg":
        return step[1]
    return graph.tape.record(("neg", a))


def sub(graph: Recorder, a: int, b: int) -> int:
    """Record ``a - b``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        The step to subtract from.
    b : int
        The step to subtract.

    Returns
    -------
    int
        The difference's step. ``a - b`` and ``b - a`` are one step, negated.
    """
    if a == b:
        return graph.zero
    x, y = graph.value(a), graph.value(b)
    if x is not None and y is not None:
        return graph.const(x - y)
    if y == 0.0:
        return a
    if x == 0.0:
        return graph.neg(b)
    sa, sb = graph.steps[a], graph.steps[b]
    if sb[0] == "neg":
        return graph.add(a, sb[1])
    if sa[0] == "neg":
        return graph.neg(graph.add(sa[1], b))
    if a > b:              # a - b and b - a are one step, negated
        return graph.neg(graph.sub(b, a))
    return graph.tape.record(("sub", a, b))


def mul(graph: Recorder, a: int, b: int) -> int:
    """Record ``a * b``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        First factor.
    b : int
        Second factor.

    Returns
    -------
    int
        The product's step, with signs pulled out so that equal products merge.
    """
    x, y = graph.value(a), graph.value(b)
    if x is not None and y is not None:
        return graph.const(x * y)
    if x == 0.0 or y == 0.0:
        return graph.zero
    if x == 1.0:
        return b
    if y == 1.0:
        return a
    if x == -1.0:
        return graph.neg(b)
    if y == -1.0:
        return graph.neg(a)
    sa, sb = graph.steps[a], graph.steps[b]
    if sa[0] == "neg":
        return graph.neg(graph.mul(sa[1], b))
    if sb[0] == "neg":
        return graph.neg(graph.mul(a, sb[1]))
    if x is not None and x < 0.0:
        return graph.neg(graph.mul(graph.const(-x), b))
    if y is not None and y < 0.0:
        return graph.neg(graph.mul(a, graph.const(-y)))
    if a > b:
        a, b = b, a
    return graph.tape.record(("mul", a, b))


def div(graph: Recorder, a: int, b: int) -> int:
    """Record ``a / b``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        Numerator.
    b : int
        Denominator. A constant becomes a multiplication by its reciprocal.

    Returns
    -------
    int
        The quotient's step.
    """
    x, y = graph.value(a), graph.value(b)
    if x == 0.0:
        return graph.zero
    if y is not None:
        return graph.mul(a, graph.const(1.0 / y))
    sa, sb = graph.steps[a], graph.steps[b]
    if sa[0] == "neg":
        return graph.neg(graph.div(sa[1], b))
    if sb[0] == "neg":
        return graph.neg(graph.div(a, sb[1]))
    return graph.tape.record(("div", a, b))


def unary(graph: Recorder, op: UnaryOp, a: int) -> int:
    """Record a unary operation.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    op : UnaryOp
        The operation's name.
    a : int
        Its operand.

    Returns
    -------
    int
        The result's step: a constant when ``a`` is one inside the operation's domain.

    Raises
    ------
    UnsupportedError
        If ``op`` is not a unary operation a graph records.
    """
    if op == "neg":
        return graph.neg(a)
    if op not in FOLD:
        raise UnsupportedError(op)
    x = graph.value(a)
    if x is not None:
        try:
            return graph.const(float(FOLD[op](x)))
        except (ValueError, OverflowError):
            pass                       # outside the domain: keep it as a step
    if op == "abs" and graph.steps[a][0] in ("abs", "sqrt", "exp"):
        return a
    return graph.tape.record((op, a))


def binary(graph: Recorder, op: BinaryOp, a: int, b: int) -> int:
    """Record the binary operation ``op`` of steps ``a`` and ``b``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    op : BinaryOp
        The operation's name.
    a : int
        First operand.
    b : int
        Second operand.

    Returns
    -------
    int
        The result's step.
    """
    if op == "add":
        return graph.add(a, b)
    if op == "sub":
        return graph.sub(a, b)
    if op == "mul":
        return graph.mul(a, b)
    if op == "div":
        return graph.div(a, b)
    if op == "pow":
        return graph.pow(a, b)
    return graph.atan2(a, b)


def sqrt(graph: Recorder, a: int) -> int:
    """Record the square root of ``a``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        The radicand.

    Returns
    -------
    int
        The root's step.
    """
    return graph.unary("sqrt", a)


def power(graph: Recorder, a: int, k: int) -> int:
    """Record ``a ** k`` for an integer ``k``, as multiplications.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        The base.
    k : int
        The exponent; a negative one divides.

    Returns
    -------
    int
        The power's step.
    """
    k = int(k)
    if k < 0:
        return graph.div(graph.one, graph.power(a, -k))
    out, base = graph.one, a
    while k:
        if k & 1:
            out = graph.mul(out, base)
        k >>= 1
        if k:
            base = graph.mul(base, base)
    return out


def pow(graph: Recorder, a: int, b: int) -> int:
    """Record ``a ** b``. A constant integer or half-integer ``b`` becomes multiplications and a square root.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        The base.
    b : int
        The exponent.

    Returns
    -------
    int
        The power's step.
    """
    y = graph.value(b)
    if y is not None and math.isfinite(y):
        if y == int(y) and abs(y) <= 64:
            return graph.power(a, int(y))
        if 2 * y == int(2 * y) and abs(y) <= 64:
            m = math.floor(y)          # a**(m + 1/2) = a**m * sqrt(a)
            return graph.mul(graph.power(a, m), graph.sqrt(a))
    x = graph.value(a)
    if x is not None and y is not None:
        try:
            return graph.const(x ** y)
        except (ZeroDivisionError, OverflowError):
            pass
    return graph.tape.record(("pow", a, b))


def atan2(graph: Recorder, y: int, x: int) -> int:
    """Record the angle of the point ``(x, y)``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    y : int
        Ordinate.
    x : int
        Abscissa.

    Returns
    -------
    int
        The angle's step.
    """
    u, v = graph.value(y), graph.value(x)
    if u is not None and v is not None:
        return graph.const(math.atan2(u, v))
    return graph.tape.record(("atan2", y, x))


def select(graph: Recorder, c: int, a: int, b: int) -> int:
    """Record ``a`` where ``c >= 0``, else ``b``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    c : int
        The condition, true where it is not negative.
    a : int
        The value where the condition holds.
    b : int
        The value elsewhere.

    Returns
    -------
    int
        The selection's step, or the branch itself when only one is possible.
    """
    x = graph.value(c)
    if x is not None:
        return a if x >= 0.0 else b
    if a == b:
        return a
    return graph.tape.record(("select", c, a, b))


def minimum(graph: Recorder, a: int, b: int) -> int:
    """Record the smaller of two steps.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        First step.
    b : int
        Second step.

    Returns
    -------
    int
        The minimum's step.
    """
    return a if a == b else graph.select(graph.sub(a, b), b, a)


def maximum(graph: Recorder, a: int, b: int) -> int:
    """Record the larger of two steps.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    a : int
        First step.
    b : int
        Second step.

    Returns
    -------
    int
        The maximum's step.
    """
    return a if a == b else graph.select(graph.sub(a, b), a, b)


def call(graph: Recorder, fn: Extern, args: Iterable[int]) -> int:
    """Record a call of the :class:`~hybrid_variational_compiler.program.nodes.Extern` ``fn``.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    fn : Extern
        The function to call.
    args : Iterable[int]
        Its arguments, as steps.

    Returns
    -------
    int
        The call's step.

    Raises
    ------
    ValueError
        If the number of arguments is not the function's arity.
    """
    ids = tuple(int(a) for a in args)
    if len(ids) != fn.arity:
        raise ValueError(f"{fn.name} takes {fn.arity} arguments, not {len(ids)}")
    return graph.tape.record(("call", fn, ids))


def quadrature(graph: Recorder, body: int, var: str, nodes: Iterable[float], weights: Iterable[float]) -> int:
    """Record ``sum_k weights[k] * body`` with the input ``var`` at ``nodes[k]``.

    ``var`` is bound by the quadrature: the step depends on the body's other
    inputs only. Bind an input to quadratures only (never use it as a free
    input elsewhere); quadratures may nest, over different inputs.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    body : int
        The step to sum.
    var : str
        Name of the input the nodes are values of.
    nodes : Iterable[float]
        Values of ``var``.
    weights : Iterable[float]
        One weight per node.

    Returns
    -------
    int
        The quadrature's step.

    Raises
    ------
    ValueError
        If there are no nodes, or not one weight for each.
    """
    xs = tuple(float(x) for x in nodes)
    ws = tuple(float(w) for w in weights)
    if not xs or len(xs) != len(ws):
        raise ValueError("a quadrature needs as many weights as nodes, and at least one")
    return record_quadrature(graph, int(body), graph.input(var), xs, ws)


def record_quadrature(graph: Recorder, body: int, v: int, nodes: tuple[float, ...], weights: tuple[float, ...]) -> int:
    """Record a quadrature whose nodes and weights are already tuples.

    Parameters
    ----------
    graph : Recorder
        The graph to record on.
    body : int
        The step to sum.
    v : int
        The bound input, as a step.
    nodes : tuple[float, ...]
        Values of the bound input.
    weights : tuple[float, ...]
        One weight per node.

    Returns
    -------
    int
        The quadrature's step, or the body times the weights' sum when it does not depend on ``v``.
    """
    bit = graph.tape.bind(v)
    if not graph.tape.dependencies[body] & bit:
        return graph.mul(graph.const(math.fsum(weights)), body)
    return graph.tape.record(("quad", v, nodes, weights, body))
