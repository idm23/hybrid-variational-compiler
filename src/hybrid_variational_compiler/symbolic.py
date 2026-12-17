"""SymPy in and out of a :class:`~hybrid_variational_compiler.graph.Graph`.

:func:`record` puts a SymPy expression on a graph. Each distinct subexpression is
recorded once, keyed on SymPy's own nodes, so an expression built with shared
subexpressions (a recursion, say) records at the size of its graph as long as
nothing has expanded it first. Nothing is simplified: the graph folds constants
and merges equal steps, and that is all.

``Min``, ``Max``, ``Abs``, ``sign``, ``Heaviside`` and ``Piecewise`` are recorded
with ``select``. A ``Piecewise`` condition must be a comparison (``a >= b``,
``a < b``, ...); a strict and a non-strict comparison are recorded alike, which
differs only where the two sides are equal.

:class:`Outlined` goes the other way: a step standing in a SymPy expression as
one opaque function, so SymPy can carry a large graph around (substitute into
it, differentiate it) without writing it out.
"""

from collections.abc import Callable, Mapping, MutableMapping
from typing import TypeAlias, cast

import sympy as sp
from sympy.printing.codeprinter import CodePrinter

from hybrid_variational_compiler.graph import Graph
from hybrid_variational_compiler.program.operations import UnaryOp, UnsupportedError

OUTLINED_PREFIX = "o_"   # the C local holding an outlined step's value

#: Records a SymPy function the graph does not know: ``handler(graph, arg_ids) -> id``.
Handler: TypeAlias = Callable[[Graph, list[int]], int]

_UNARY: dict[type[sp.Basic], UnaryOp] = {
    sp.sin: "sin", sp.cos: "cos", sp.tan: "tan", sp.exp: "exp", sp.log: "log", sp.asin: "asin",
    sp.acos: "acos", sp.atan: "atan", sp.sinh: "sinh", sp.cosh: "cosh", sp.tanh: "tanh", sp.Abs: "abs"}
_TO_SYMPY: dict[str, Callable[[sp.Basic], sp.Expr]] = {
    "sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh,
    "tanh": sp.tanh, "abs": sp.Abs}
_GREATER = (sp.GreaterThan, sp.StrictGreaterThan)
_LESSER = (sp.LessThan, sp.StrictLessThan)


def _is_own_outlined(graph: Graph, e: sp.Basic) -> bool:
    return isinstance(e, Outlined) and e.graph is graph


def _expr(x: sp.Basic) -> sp.Expr:
    """``x`` as an expression, which every SymPy object a graph records or writes is."""
    if not isinstance(x, sp.Expr):
        raise TypeError(f"expected a SymPy expression, not {type(x).__name__}")
    return x


def _step_of(e: sp.Basic) -> int:
    """The step id an :class:`Outlined` carries as its first argument."""
    arg = e.args[0]
    if not isinstance(arg, sp.Integer):
        raise TypeError(f"an outlined step's id is an integer, not {arg}")
    return int(arg)


def _pieces(e: sp.Piecewise) -> list[tuple[sp.Basic, sp.Basic]]:
    """A ``Piecewise``'s ``(expression, condition)`` pairs."""
    out = []
    for pair in e.args:
        expr, cond = pair.args
        out.append((expr, cond))
    return out


def _children(graph: Graph, e: sp.Basic) -> list[sp.Basic]:
    if isinstance(e, sp.Piecewise):
        out = []
        for expr, cond in _pieces(e):
            out.append(expr)
            if isinstance(cond, sp.core.relational.Relational):
                out.extend([cond.lhs, cond.rhs])
        return out
    if _is_own_outlined(graph, e):
        return list(e.args[1:])
    return list(e.args)


def _condition(graph: Graph, cond: sp.Basic | bool, memo: Mapping[sp.Basic, int]) -> int | bool:
    """The step whose sign decides ``cond`` (``>= 0``: true), or True/False."""
    if cond is sp.true or cond is True:
        return True
    if cond is sp.false or cond is False:
        return False
    if isinstance(cond, _GREATER):
        return graph.sub(memo[cond.lhs], memo[cond.rhs])
    if isinstance(cond, _LESSER):
        return graph.sub(memo[cond.rhs], memo[cond.lhs])
    raise UnsupportedError(f"a Piecewise condition must be a comparison, not {cond}")


def _build(graph: Graph, e: sp.Basic, memo: Mapping[sp.Basic, int],
           handlers: Mapping[type[sp.Basic], Handler] | None) -> int:
    g = graph
    if handlers and e.func in handlers:
        return int(handlers[e.func](g, [memo[a] for a in e.args]))
    if e.is_Add:
        out = g.zero
        for a in e.args:
            out = g.add(out, memo[a])
        return out
    if e.is_Mul:
        num, den = g.one, g.one
        for a in e.args:
            if isinstance(a, sp.Pow) and isinstance(a.exp, sp.Integer) and a.exp < 0:
                den = g.mul(den, g.power(memo[a.base], -int(a.exp)))
            else:
                num = g.mul(num, memo[a])
        return num if den == g.one else g.div(num, den)
    if e.is_Pow:
        base, power = e.args
        if isinstance(power, sp.Integer):
            return g.power(memo[base], int(power))
        if isinstance(power, sp.Number):
            return g.pow(memo[base], g.const(float(power)))
        return g.pow(memo[base], memo[power])
    func = e.func
    if func in _UNARY:
        return g.unary(_UNARY[func], memo[e.args[0]])
    if func is sp.atan2:
        return g.atan2(memo[e.args[0]], memo[e.args[1]])
    if func is sp.Min or func is sp.Max:
        pick = g.minimum if func is sp.Min else g.maximum
        out = memo[e.args[0]]
        for a in e.args[1:]:
            out = pick(out, memo[a])
        return out
    if func is sp.Heaviside:
        return g.select(memo[e.args[0]], g.one, g.zero)
    if func is sp.sign:
        x = memo[e.args[0]]
        return g.select(x, g.select(g.neg(x), g.zero, g.one), g.const(-1.0))
    if isinstance(e, sp.Piecewise):
        out = None
        for expr, cond in reversed(_pieces(e)):
            c = _condition(g, cond, memo)
            if out is None:
                if c is not True:
                    raise UnsupportedError("a Piecewise must end with a condition that is always true")
                out = memo[expr]
            elif c is True:
                out = memo[expr]
            elif c is not False:
                out = g.select(c, memo[expr], out)
        if out is None:
            raise UnsupportedError("a Piecewise needs at least one piece")
        return out
    if _is_own_outlined(g, e):
        step = _step_of(e)
        names = g.input_names(step)
        args = [memo[a] for a in e.args[1:]]
        if all(a == g.inputs[n] for n, a in zip(names, args, strict=True)):
            return step
        return g.substitute([step], dict(zip(names, args, strict=True)))[0]
    raise UnsupportedError(f"{type(e).__name__} cannot be put on a graph")


def record(graph: Graph, expr: sp.Basic | float, symbols: Mapping[sp.Basic | str, int] | None = None,
           handlers: Mapping[type[sp.Basic], Handler] | None = None) -> int:
    """Record a SymPy expression on a graph (see :meth:`Graph.from_sympy`).

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    expr : sp.Basic | float
        The expression.
    symbols : Mapping[sp.Basic | str, int] | None, default None
        Steps that stand for symbols. Any other symbol becomes the input of its name.
    handlers : Mapping[type[sp.Basic], Handler] | None, default None
        For SymPy function classes this module does not know, ``handler(graph, arg_ids) -> id``.

    Returns
    -------
    int
        The expression's step.
    """
    memo: MutableMapping[sp.Basic, int]
    if symbols is None and handlers is None:
        memo = graph.sympy.steps
    else:
        memo = {}
        for s, i in (symbols or {}).items():
            memo[sp.sympify(s)] = int(i)
    root = sp.sympify(expr)
    stack = [root]
    while stack:
        e = stack[-1]
        if e in memo:
            stack.pop()
            continue
        if isinstance(e, sp.Expr) and (e.is_Number or e.is_NumberSymbol):
            memo[e] = graph.const(float(e))
        elif isinstance(e, sp.Symbol):
            memo[e] = graph.input(e.name)
            graph.symbols.setdefault(e.name, e)
        else:
            missing = [a for a in _children(graph, e) if a not in memo]
            if missing:
                stack.extend(missing)
                continue
            memo[e] = _build(graph, e, memo, handlers)
        stack.pop()
    return memo[root]


def _default_symbols(graph: Graph) -> dict[str, sp.Basic]:
    return {n: graph.symbols.get(n) or sp.Symbol(n) for n in graph.inputs}


def outlined(graph: Graph, i: int, symbols: Mapping[str, sp.Basic] | None = None) -> sp.Expr:
    """A SymPy expression for a step, written around it instead of out of it.

    Parameters
    ----------
    graph : Graph
        The graph the step is on.
    i : int
        The step.
    symbols : Mapping[str, sp.Basic] | None, default None
        What stands for each input name; by default the symbols they were recorded from.

    Returns
    -------
    sp.Expr
        A number or a symbol where the step is one, else an :class:`Outlined` atom.
    """
    names = _default_symbols(graph) if symbols is None else symbols
    step = graph.steps[i]
    if step[0] == "const":
        v = step[1]
        return sp.Integer(int(v)) if v in (0.0, 1.0, -1.0) else sp.Float(v)
    if step[0] == "input":
        return _expr(names[step[1]])
    if step[0] == "neg":
        return -outlined(graph, step[1], names)
    cls = graph.sympy.outlined
    if cls is None:
        cls = graph.sympy.outlined = type("Outlined", (Outlined,), {"graph": graph})
    # SymPy annotates calling a Function class as returning the class: it returns an
    # expression, an instance of it.
    return cast(sp.Expr, cls(sp.Integer(i), *[names[n] for n in graph.input_names(i)]))


class Outlined(sp.Function):
    """A step of a :class:`~hybrid_variational_compiler.graph.Graph` standing in a SymPy
    expression as one opaque function.

    Its arguments are the step's id and the inputs it depends on, in the order
    of :meth:`Graph.input_names`, so substituting for a symbol still reaches it,
    and differentiating gives another step (or zero where the step does not
    depend on the variable). It prints as C as the name of the step's value,
    ``o_<id>``. Recording it back on its own graph gives the step, with any
    substituted arguments substituted into it.
    """

    graph: Graph

    def fdiff(self, argindex: int = 1) -> sp.Expr:
        """The derivative with respect to one argument, as SymPy's chain rule asks for it.

        Parameters
        ----------
        argindex : int, default 1
            The argument, counted from 1 (the step's own id); the step's inputs start at 2.

        Returns
        -------
        sp.Expr
            The derivative, itself outlined.
        """
        step = _step_of(self)
        names = self.graph.input_names(step)
        # Whatever has been substituted for the inputs carries over to the
        # derivative, so a second derivative after a substitution is not zero.
        return outlined(self.graph, self.graph.diff(step, names[argindex - 2]),
                        dict(zip(names, self.args[1:], strict=True)))

    def _eval_is_extended_real(self) -> bool:
        return True

    def _ccode(self, printer: CodePrinter) -> str:
        return f"{OUTLINED_PREFIX}{_step_of(self)}"


def written_out(graph: Graph, i: int, symbols: Mapping[str, sp.Basic] | None = None) -> sp.Expr:
    """A step as an ordinary SymPy expression.

    It is exponentially large for some graphs: use it for checks on small ones.

    Parameters
    ----------
    graph : Graph
        The graph the step is on.
    i : int
        The step.
    symbols : Mapping[str, sp.Basic] | None, default None
        What stands for each input name; by default the symbols they were recorded from.

    Returns
    -------
    sp.Expr
        The expression.
    """
    names = _default_symbols(graph) if symbols is None else symbols
    memo: dict[int, sp.Expr] = {}

    def get(k: int) -> sp.Expr:
        step = graph.steps[k]
        if step[0] == "const":
            v = step[1]
            return sp.Integer(int(v)) if v == int(v) and abs(v) < 2 ** 53 else sp.Float(v)
        if step[0] == "input":
            return _expr(names[step[1]])
        return memo[k]

    for k in graph.reachable([i]):
        step = graph.steps[k]
        if step[0] == "input" or step[0] == "const":
            continue
        if step[0] == "call":
            memo[k] = sp.Function(step[1].name)(*[get(a) for a in step[2]])
            continue
        if step[0] == "quad":
            _, var, nodes, weights, body = step
            x = get(var)
            expr = get(body)
            memo[k] = sp.Add(*[sp.Float(w) * expr.xreplace({x: sp.Float(n)})
                               for n, w in zip(nodes, weights, strict=True)])
            continue
        if step[0] == "select":
            memo[k] = sp.Piecewise((get(step[2]), get(step[1]) >= 0), (get(step[3]), True))
            continue
        if len(step) == 3:
            op, a, b = step[0], get(step[1]), get(step[2])
            if op == "add":
                memo[k] = a + b
            elif op == "sub":
                memo[k] = a - b
            elif op == "mul":
                memo[k] = a * b
            elif op == "div":
                memo[k] = a / b
            elif op == "pow":
                memo[k] = a ** b
            else:
                memo[k] = sp.atan2(a, b)
            continue
        a = get(step[1])
        memo[k] = -a if step[0] == "neg" else _TO_SYMPY[step[0]](a)
    return get(i)
