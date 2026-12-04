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

import sympy as sp

from hybrid_variational_compiler.graph import Unsupported

OUTLINED_PREFIX = "o_"   # the C local holding an outlined step's value

_UNARY = {sp.sin: "sin", sp.cos: "cos", sp.tan: "tan", sp.exp: "exp", sp.log: "log",
          sp.asin: "asin", sp.acos: "acos", sp.atan: "atan", sp.sinh: "sinh",
          sp.cosh: "cosh", sp.tanh: "tanh", sp.Abs: "abs"}
_TO_SYMPY = {"sqrt": sp.sqrt, "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp,
             "log": sp.log, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
             "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "abs": sp.Abs}
_GREATER = (sp.GreaterThan, sp.StrictGreaterThan)
_LESSER = (sp.LessThan, sp.StrictLessThan)


def _is_own_outlined(graph, e):
    return isinstance(e, Outlined) and e.graph is graph


def _children(graph, e):
    if isinstance(e, sp.Piecewise):
        out = []
        for expr, cond in e.args:
            out.append(expr)
            if isinstance(cond, sp.core.relational.Relational):
                out.extend([cond.lhs, cond.rhs])
        return out
    if _is_own_outlined(graph, e):
        return list(e.args[1:])
    return list(e.args)


def _condition(graph, cond, memo):
    """The step whose sign decides ``cond`` (``>= 0``: true), or True/False."""
    if cond is sp.true or cond is True:
        return True
    if cond is sp.false or cond is False:
        return False
    if isinstance(cond, _GREATER):
        return graph.sub(memo[cond.lhs], memo[cond.rhs])
    if isinstance(cond, _LESSER):
        return graph.sub(memo[cond.rhs], memo[cond.lhs])
    raise Unsupported(f"a Piecewise condition must be a comparison, not {cond}")


def _build(graph, e, memo, handlers):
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
            if a.is_Pow and a.exp.is_Integer and a.exp < 0:
                den = g.mul(den, g.power(memo[a.base], -int(a.exp)))
            else:
                num = g.mul(num, memo[a])
        return num if den == g.one else g.div(num, den)
    if e.is_Pow:
        base, power = e.args
        if power.is_Integer:
            return g.power(memo[base], int(power))
        if power.is_Number:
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
        for expr, cond in reversed(e.args):
            c = _condition(g, cond, memo)
            if out is None:
                if c is not True:
                    raise Unsupported("a Piecewise must end with a condition that is always true")
                out = memo[expr]
            elif c is True:
                out = memo[expr]
            elif c is not False:
                out = g.select(c, memo[expr], out)
        return out
    if _is_own_outlined(g, e):
        step = int(e.args[0])
        names = g.input_names(step)
        args = [memo[a] for a in e.args[1:]]
        if all(a == g.inputs[n] for n, a in zip(names, args)):
            return step
        return g.substitute([step], dict(zip(names, args)))[0]
    raise Unsupported(f"{type(e).__name__} cannot be put on a graph")


def record(graph, expr, symbols=None, handlers=None):
    """Record ``expr`` on ``graph`` and return its step id (see :meth:`Graph.from_sympy`)."""
    if symbols is None and handlers is None:
        memo = graph._sympy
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
        if e.is_Number or e.is_NumberSymbol:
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


def outlined(graph, i, symbols=None):
    """A SymPy expression for step ``i``, written around it instead of out of it."""
    if symbols is None:
        symbols = {n: graph.symbols.get(n) or sp.Symbol(n) for n in graph.inputs}
    step = graph.steps[i]
    if step[0] == "const":
        v = step[1]
        return sp.Integer(int(v)) if v in (0.0, 1.0, -1.0) else sp.Float(v)
    if step[0] == "input":
        return symbols[step[1]]
    if step[0] == "neg":
        return -outlined(graph, step[1], symbols)
    cls = graph._outlined_class
    if cls is None:
        cls = graph._outlined_class = type("Outlined", (Outlined,), {"graph": graph})
    return cls(sp.Integer(i), *[symbols[n] for n in graph.input_names(i)])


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

    graph = None

    def fdiff(self, argindex=1):
        step = int(self.args[0])
        names = self.graph.input_names(step)
        # Whatever has been substituted for the inputs carries over to the
        # derivative, so a second derivative after a substitution is not zero.
        return outlined(self.graph, self.graph.diff(step, names[argindex - 2]),
                        dict(zip(names, self.args[1:])))

    def _eval_is_extended_real(self):
        return True

    def _ccode(self, printer):
        return f"{OUTLINED_PREFIX}{int(self.args[0])}"


def written_out(graph, i, symbols=None):
    """Step ``i`` as an ordinary SymPy expression (exponentially large for some graphs:
    for checks on small ones)."""
    if symbols is None:
        symbols = {n: graph.symbols.get(n) or sp.Symbol(n) for n in graph.inputs}
    memo = {}

    def get(k):
        step = graph.steps[k]
        if step[0] == "const":
            v = step[1]
            return sp.Integer(int(v)) if v == int(v) and abs(v) < 2 ** 53 else sp.Float(v)
        if step[0] == "input":
            return symbols[step[1]]
        return memo[k]

    for k in graph.reachable([i]):
        step = graph.steps[k]
        op = step[0]
        if op == "call":
            memo[k] = sp.Function(step[1].name)(*[get(a) for a in step[2:]])
            continue
        if op == "quad":
            _, var, nodes, weights, body = step
            x = get(var)
            expr = get(body)
            memo[k] = sp.Add(*[sp.Float(w) * expr.xreplace({x: sp.Float(n)})
                               for n, w in zip(nodes, weights)])
            continue
        args = [get(a) for a in step[1:]]
        if op == "add":
            memo[k] = args[0] + args[1]
        elif op == "sub":
            memo[k] = args[0] - args[1]
        elif op == "mul":
            memo[k] = args[0] * args[1]
        elif op == "div":
            memo[k] = args[0] / args[1]
        elif op == "neg":
            memo[k] = -args[0]
        elif op == "pow":
            memo[k] = args[0] ** args[1]
        elif op == "atan2":
            memo[k] = sp.atan2(args[0], args[1])
        elif op == "select":
            memo[k] = sp.Piecewise((args[1], args[0] >= 0), (args[2], True))
        else:
            memo[k] = _TO_SYMPY[op](args[0])
    return get(i)
