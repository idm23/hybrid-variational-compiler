"""Programs as graphs: straight-line code with shared steps, and their derivatives.

A :class:`Graph` holds steps. A step is an operation on earlier steps, a constant,
or a named input, and is identified by an integer id; ids only refer to smaller
ids, so their order is an order to evaluate them in. Equal steps are merged when
they are recorded (``x * y`` recorded twice is one step), and constants are
folded, so a program built with shared subexpressions stays the size of its
graph.

A derivative is more steps on the same graph. Differentiating costs the size of
the graph, not of the expression it would be written out as, and a derivative
can be differentiated again. Forward mode (:meth:`Graph.diff`, :meth:`Graph.jvp`)
pushes tangents from the inputs; reverse mode (:meth:`Graph.vjp`,
:meth:`Graph.gradient`) pulls cotangents back from the outputs, so the gradient
of one output with respect to every input costs about one pass.

Graphs are built from SymPy (:meth:`Graph.from_sympy`) or directly in Python,
through :class:`Node`'s operators and the functions of this module (``sin``,
``sqrt``, ``where``, ...). An :class:`Extern` is a function the graph calls but
does not see into, such as an interpolant, with its partial derivatives given
as more steps.

A *quadrature* (:meth:`Graph.quadrature`) is ``sum_k w_k * body`` with an input of the
body bound to fixed nodes ``x_k``: an average over an angle, say. The body's steps that
depend on the bound input are evaluated once per node (in C, in one loop for all the
quadratures over the same nodes); the quadrature depends on the body's other inputs,
and its derivatives are quadratures of the body's derivatives, in forward and reverse
mode. Nodes that move with other inputs are written into the body
(``x = a + (b - a) s`` over fixed nodes ``s``), and the chain rule then differentiates
the limits too.

``select(c, a, b)`` is ``a`` where ``c >= 0`` and ``b`` elsewhere. ``abs``,
``Min``, ``Max``, ``Piecewise``, ``Heaviside`` and ``sign`` are recorded through
it, and its derivative is the derivative of the branch taken, which is right
away from ``c = 0``.
"""

import math

import numpy as np

UNARY = ("neg", "sqrt", "sin", "cos", "tan", "exp", "log", "asin", "acos", "atan",
         "sinh", "cosh", "tanh", "abs")
BINARY = ("add", "sub", "mul", "div", "pow", "atan2")

_FOLD = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
         "exp": math.exp, "log": math.log, "asin": math.asin, "acos": math.acos,
         "atan": math.atan, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
         "abs": abs}

_NUMPY = {"neg": np.negative, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan,
          "exp": np.exp, "log": np.log, "asin": np.arcsin, "acos": np.arccos,
          "atan": np.arctan, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
          "abs": np.abs, "add": np.add, "sub": np.subtract, "mul": np.multiply,
          "div": np.divide, "pow": np.power, "atan2": np.arctan2}


class Unsupported(ValueError):
    """The expression uses an operation a graph does not record."""


class Extern:
    """A function of scalars that a graph calls without seeing into it.

    ``name`` is its C name and ``arity`` its number of arguments. ``py`` evaluates
    it on NumPy arrays (or floats), for :meth:`Graph.evaluate`. ``partials(graph,
    args)`` returns its partial derivatives at ``args`` (step ids), one step per
    argument, recorded on ``graph``; they may call other externs. ``c_source`` is
    C text defining ``double name(double, ...)``, emitted once into any C that
    uses it; leave it ``None`` for a function C already has (``hypot``, say) or
    that is linked in. ``c_shared`` is C text that several externs need (tables and
    helpers they all call): emitted once into any C that uses one of them, before the
    externs' own definitions, however many share it.
    """

    def __init__(self, name, arity, py, partials, c_source=None, c_shared=None):
        self.name = name
        self.arity = arity
        self.py = py
        self.partials = partials
        self.c_source = c_source
        self.c_shared = c_shared

    def __repr__(self):
        return f"<Extern {self.name}/{self.arity}>"

    def __call__(self, *args):
        nodes = [a for a in args if isinstance(a, Node)]
        if not nodes:
            return self.py(*args)
        g = nodes[0].graph
        return Node(g, g.call(self, [g.lift(a) for a in args]))


def operands(step):
    """The step ids a step reads."""
    op = step[0]
    if op == "const" or op == "input":
        return ()
    if op == "call":
        return step[2:]
    if op == "quad":
        return (step[4],)
    return step[1:]


def periodic_nodes(n, period=2 * math.pi):
    """``(nodes, weights)`` of the trapezoidal rule for the mean over one period: ``n``
    equally spaced nodes, weights ``1/n``. For a smooth periodic function its error
    falls faster than any power of ``n``."""
    return [period * k / n for k in range(n)], [1.0 / n] * n


def gauss_legendre(n, a=0.0, b=1.0):
    """``(nodes, weights)`` of the ``n``-point Gauss-Legendre rule for the integral over
    ``[a, b]``: exact for polynomials of degree ``2n - 1``."""
    x, w = np.polynomial.legendre.leggauss(n)
    half = (b - a) / 2
    return list(a + half * (x + 1)), list(half * w)


class Graph:
    """Steps of a straight-line program over named inputs."""

    def __init__(self):
        self.steps = []          # (op, *args): ("input", name), ("const", value), ...
        self._ids = {}           # step -> id, so equal steps are merged
        self._depends = []       # id -> bitmask of the inputs it depends on
        self.inputs = {}         # name -> id
        self._bit = {}           # input id -> bit
        self.symbols = {}        # input name -> the SymPy symbol it was recorded from
        self._sympy = {}         # SymPy node -> id
        self._grad = {}          # input id -> {step id -> id of its derivative}
        self._partials = {}      # call step id -> its partials' ids
        self._bound = 0          # bits of the inputs that quadratures bind
        self._outlined_class = None
        self.zero = self.const(0.0)
        self.one = self.const(1.0)

    def __len__(self):
        return len(self.steps)

    def __repr__(self):
        return f"<Graph: {len(self.steps)} steps, {len(self.inputs)} inputs>"

    # ------------------------------------------------------------------ recording

    def _record(self, step, depends):
        i = self._ids.get(step)
        if i is None:
            i = len(self.steps)
            self.steps.append(step)
            self._ids[step] = i
            self._depends.append(depends)
        return i

    def _dep(self, *ids):
        out = 0
        for i in ids:
            out |= self._depends[i]
        return out

    def const(self, value):
        return self._record(("const", float(value)), 0)

    def input(self, name):
        i = self.inputs.get(name)
        if i is None:
            i = self._record(("input", name), 1 << len(self.inputs))
            self.inputs[name] = i
            self._bit[i] = 1 << (len(self.inputs) - 1)
        return i

    def lift(self, x):
        """A step id for ``x``: a :class:`Node` of this graph, or a number (a constant)."""
        if isinstance(x, Node):
            if x.graph is not self:
                raise ValueError("a node of another graph")
            return x.id
        return self.const(float(x))

    def value(self, i):
        """The value of step ``i`` if it is a constant, else None."""
        step = self.steps[i]
        return step[1] if step[0] == "const" else None

    def depends_on(self, i, name):
        """Whether step ``i`` depends on input ``name`` (by structure)."""
        return name in self.inputs and bool(self._depends[i] & self._bit[self.inputs[name]])

    def input_names(self, i):
        """The inputs step ``i`` depends on, in the order they were first seen."""
        return [n for n, k in self.inputs.items() if self._depends[i] & self._bit[k]]

    def add(self, a, b):
        x, y = self.value(a), self.value(b)
        if x is not None and y is not None:
            return self.const(x + y)
        if x == 0.0:
            return b
        if y == 0.0:
            return a
        an, bn = self.steps[a][0] == "neg", self.steps[b][0] == "neg"
        if an and bn:
            return self.neg(self.add(self.steps[a][1], self.steps[b][1]))
        if bn:
            return self.sub(a, self.steps[b][1])
        if an:
            return self.sub(b, self.steps[a][1])
        if a > b:
            a, b = b, a
        return self._record(("add", a, b), self._dep(a, b))

    def neg(self, a):
        x = self.value(a)
        if x is not None:
            return self.const(-x)
        if self.steps[a][0] == "neg":
            return self.steps[a][1]
        return self._record(("neg", a), self._depends[a])

    def sub(self, a, b):
        if a == b:
            return self.zero
        x, y = self.value(a), self.value(b)
        if x is not None and y is not None:
            return self.const(x - y)
        if y == 0.0:
            return a
        if x == 0.0:
            return self.neg(b)
        if self.steps[b][0] == "neg":
            return self.add(a, self.steps[b][1])
        if self.steps[a][0] == "neg":
            return self.neg(self.add(self.steps[a][1], b))
        if a > b:              # a - b and b - a are one step, negated
            return self.neg(self.sub(b, a))
        return self._record(("sub", a, b), self._dep(a, b))

    def mul(self, a, b):
        x, y = self.value(a), self.value(b)
        if x is not None and y is not None:
            return self.const(x * y)
        if x == 0.0 or y == 0.0:
            return self.zero
        if x == 1.0:
            return b
        if y == 1.0:
            return a
        if x == -1.0:
            return self.neg(b)
        if y == -1.0:
            return self.neg(a)
        if self.steps[a][0] == "neg":
            return self.neg(self.mul(self.steps[a][1], b))
        if self.steps[b][0] == "neg":
            return self.neg(self.mul(a, self.steps[b][1]))
        if x is not None and x < 0.0:
            return self.neg(self.mul(self.const(-x), b))
        if y is not None and y < 0.0:
            return self.neg(self.mul(a, self.const(-y)))
        if a > b:
            a, b = b, a
        return self._record(("mul", a, b), self._dep(a, b))

    def div(self, a, b):
        x, y = self.value(a), self.value(b)
        if x == 0.0:
            return self.zero
        if y is not None:
            return self.mul(a, self.const(1.0 / y))
        if self.steps[a][0] == "neg":
            return self.neg(self.div(self.steps[a][1], b))
        if self.steps[b][0] == "neg":
            return self.neg(self.div(a, self.steps[b][1]))
        return self._record(("div", a, b), self._dep(a, b))

    def unary(self, op, a):
        if op == "neg":
            return self.neg(a)
        if op not in _FOLD:
            raise Unsupported(op)
        x = self.value(a)
        if x is not None:
            try:
                return self.const(float(_FOLD[op](x)))
            except (ValueError, OverflowError):
                pass                       # outside the domain: keep it as a step
        if op == "abs" and self.steps[a][0] in ("abs", "sqrt", "exp"):
            return a
        return self._record((op, a), self._depends[a])

    def sqrt(self, a):
        return self.unary("sqrt", a)

    def power(self, a, k):
        """``a ** k`` for an integer ``k``, as multiplications."""
        k = int(k)
        if k < 0:
            return self.div(self.one, self.power(a, -k))
        out, base = self.one, a
        while k:
            if k & 1:
                out = self.mul(out, base)
            k >>= 1
            if k:
                base = self.mul(base, base)
        return out

    def pow(self, a, b):
        """``a ** b``. A constant integer or half-integer ``b`` becomes multiplications
        and a square root."""
        y = self.value(b)
        if y is not None and math.isfinite(y):
            if y == int(y) and abs(y) <= 64:
                return self.power(a, int(y))
            if 2 * y == int(2 * y) and abs(y) <= 64:
                m = math.floor(y)          # a**(m + 1/2) = a**m * sqrt(a)
                return self.mul(self.power(a, m), self.sqrt(a))
        x = self.value(a)
        if x is not None and y is not None:
            try:
                return self.const(x ** y)
            except (ZeroDivisionError, OverflowError):
                pass
        return self._record(("pow", a, b), self._dep(a, b))

    def atan2(self, y, x):
        u, v = self.value(y), self.value(x)
        if u is not None and v is not None:
            return self.const(math.atan2(u, v))
        return self._record(("atan2", y, x), self._dep(y, x))

    def select(self, c, a, b):
        """``a`` where ``c >= 0``, else ``b``."""
        x = self.value(c)
        if x is not None:
            return a if x >= 0.0 else b
        if a == b:
            return a
        return self._record(("select", c, a, b), self._dep(c, a, b))

    def minimum(self, a, b):
        return a if a == b else self.select(self.sub(a, b), b, a)

    def maximum(self, a, b):
        return a if a == b else self.select(self.sub(a, b), a, b)

    def call(self, fn, args):
        """A call of the :class:`Extern` ``fn`` on the steps ``args``."""
        args = tuple(int(a) for a in args)
        if len(args) != fn.arity:
            raise ValueError(f"{fn.name} takes {fn.arity} arguments, not {len(args)}")
        return self._record(("call", fn, *args), self._dep(*args))

    def quadrature(self, body, var, nodes, weights):
        """``sum_k weights[k] * body`` with the input ``var`` at ``nodes[k]``.

        ``var`` is bound by the quadrature: the step depends on the body's other
        inputs only. Bind an input to quadratures only (never use it as a free
        input elsewhere); quadratures may nest, over different inputs.
        """
        nodes = tuple(float(x) for x in nodes)
        weights = tuple(float(w) for w in weights)
        if not nodes or len(nodes) != len(weights):
            raise ValueError("a quadrature needs as many weights as nodes, and at least one")
        return self._quad(int(body), self.input(var), nodes, weights)

    def _quad(self, body, v, nodes, weights):
        bit = self._bit[v]
        self._bound |= bit
        if not self._depends[body] & bit:
            return self.mul(self.const(math.fsum(weights)), body)
        return self._record(("quad", v, nodes, weights, body), self._depends[body] & ~bit)

    # ------------------------------------------------------------------ Python front end

    def var(self, name):
        """The input ``name`` as a :class:`Node`."""
        return Node(self, self.input(name))

    def vars(self, names):
        """Inputs as :class:`Node`\\ s: ``names`` is a sequence, or a space-separated string."""
        if isinstance(names, str):
            names = names.split()
        return [self.var(n) for n in names]

    def node(self, i):
        return Node(self, int(i))

    def constant(self, value):
        return Node(self, self.const(value))

    # ------------------------------------------------------------------ structure

    def reachable(self, outputs):
        """The non-constant, non-input steps ``outputs`` need, in evaluation order."""
        seen, stack = set(), [int(i) for i in outputs]
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            stack.extend(operands(self.steps[k]))
        return sorted(k for k in seen if self.steps[k][0] not in ("const", "input"))

    def count(self, outputs):
        """The number of operations ``outputs`` need: the size of their program."""
        return len(self.reachable(outputs))

    def structure(self, outputs, wrt):
        """``S[i, j]``: whether output ``i`` depends on input ``wrt[j]``, by structure. A
        derivative that is not in ``S`` is zero."""
        out = np.zeros((len(outputs), len(wrt)), dtype=bool)
        for j, name in enumerate(wrt):
            if name not in self.inputs:
                continue
            bit = self._bit[self.inputs[name]]
            for i, o in enumerate(outputs):
                out[i, j] = bool(self._depends[o] & bit)
        return out

    # ------------------------------------------------------------------ derivatives

    def _partials_of(self, k):
        p = self._partials.get(k)
        if p is None:
            step = self.steps[k]
            p = [int(i) for i in step[1].partials(self, list(step[2:]))]
            if len(p) != step[1].arity:
                raise ValueError(f"{step[1].name}: partials must give one step per argument")
            self._partials[k] = p
        return p

    def _derivative(self, k, var, d):
        """The tangent of step ``k`` from its operands' tangents ``d`` (id -> id)."""
        step = self.steps[k]
        op = step[0]
        if op == "input":
            return self.one if k == var else self.zero
        if op == "const":
            return self.zero
        if op == "call":
            out = self.zero
            for arg, partial in zip(step[2:], self._partials_of(k)):
                if d[arg] != self.zero:
                    out = self.add(out, self.mul(partial, d[arg]))
            return out
        if op == "quad":
            return self._quad(d[step[4]], *step[1:4])
        a = step[1]
        if op == "add":
            return self.add(d[a], d[step[2]])
        if op == "sub":
            return self.sub(d[a], d[step[2]])
        if op == "neg":
            return self.neg(d[a])
        if op == "mul":
            b = step[2]
            return self.add(self.mul(d[a], b), self.mul(a, d[b]))
        if op == "div":
            b = step[2]
            return self.div(self.sub(d[a], self.mul(k, d[b])), b)
        if op == "select":
            return self.select(a, d[step[2]], d[step[3]])
        if op == "atan2":
            y, x = a, step[2]
            num = self.sub(self.mul(x, d[y]), self.mul(y, d[x]))
            return self.div(num, self.add(self.mul(x, x), self.mul(y, y)))
        if op == "pow":
            b = step[2]
            out = self.zero
            if d[a] != self.zero:
                out = self.mul(self.mul(b, self.pow(a, self.sub(b, self.one))), d[a])
            if d[b] != self.zero:
                out = self.add(out, self.mul(self.mul(self.unary("log", a), k), d[b]))
            return out
        da = d[a]
        if op == "sqrt":
            return self.div(da, self.mul(self.const(2.0), k))
        if op == "sin":
            return self.mul(self.unary("cos", a), da)
        if op == "cos":
            return self.neg(self.mul(self.unary("sin", a), da))
        if op == "tan":
            return self.mul(self.add(self.one, self.mul(k, k)), da)
        if op == "exp":
            return self.mul(k, da)
        if op == "log":
            return self.div(da, a)
        if op == "asin":
            return self.div(da, self.sqrt(self.sub(self.one, self.mul(a, a))))
        if op == "acos":
            return self.neg(self.div(da, self.sqrt(self.sub(self.one, self.mul(a, a)))))
        if op == "atan":
            return self.div(da, self.add(self.one, self.mul(a, a)))
        if op == "sinh":
            return self.mul(self.unary("cosh", a), da)
        if op == "cosh":
            return self.mul(self.unary("sinh", a), da)
        if op == "tanh":
            return self.mul(self.sub(self.one, self.mul(k, k)), da)
        if op == "abs":
            return self.select(a, da, self.neg(da))
        raise Unsupported(op)

    def _pullback(self, k, a):
        """``[(operand, its share of the cotangent a)]`` for step ``k``."""
        step = self.steps[k]
        op = step[0]
        if op == "call":
            return [(arg, self.mul(a, p)) for arg, p in zip(step[2:], self._partials_of(k))]
        if op == "quad":
            return self._quad_pullback(k, a)
        x = step[1]
        if op == "add":
            return [(x, a), (step[2], a)]
        if op == "sub":
            return [(x, a), (step[2], self.neg(a))]
        if op == "neg":
            return [(x, self.neg(a))]
        if op == "mul":
            return [(x, self.mul(a, step[2])), (step[2], self.mul(a, x))]
        if op == "div":
            y = step[2]
            q = self.div(a, y)
            return [(x, q), (y, self.neg(self.mul(q, k)))]
        if op == "select":
            return [(step[2], self.select(x, a, self.zero)),
                    (step[3], self.select(x, self.zero, a))]
        if op == "atan2":
            y_, x_ = x, step[2]
            r2 = self.add(self.mul(x_, x_), self.mul(y_, y_))
            return [(y_, self.div(self.mul(a, x_), r2)),
                    (x_, self.neg(self.div(self.mul(a, y_), r2)))]
        if op == "pow":
            y = step[2]
            pushes = [(x, self.mul(a, self.mul(y, self.pow(x, self.sub(y, self.one)))))]
            if self._depends[y]:
                pushes.append((y, self.mul(a, self.mul(self.unary("log", x), k))))
            return pushes
        if op == "sqrt":
            return [(x, self.div(a, self.mul(self.const(2.0), k)))]
        if op == "sin":
            return [(x, self.mul(a, self.unary("cos", x)))]
        if op == "cos":
            return [(x, self.neg(self.mul(a, self.unary("sin", x))))]
        if op == "tan":
            return [(x, self.mul(a, self.add(self.one, self.mul(k, k))))]
        if op == "exp":
            return [(x, self.mul(a, k))]
        if op == "log":
            return [(x, self.div(a, x))]
        if op == "asin":
            return [(x, self.div(a, self.sqrt(self.sub(self.one, self.mul(x, x)))))]
        if op == "acos":
            return [(x, self.neg(self.div(a, self.sqrt(self.sub(self.one, self.mul(x, x))))))]
        if op == "atan":
            return [(x, self.div(a, self.add(self.one, self.mul(x, x))))]
        if op == "sinh":
            return [(x, self.mul(a, self.unary("cosh", x)))]
        if op == "cosh":
            return [(x, self.mul(a, self.unary("sinh", x)))]
        if op == "tanh":
            return [(x, self.mul(a, self.sub(self.one, self.mul(k, k))))]
        if op == "abs":
            return [(x, self.select(x, a, self.neg(a)))]
        raise Unsupported(op)

    def _quad_pullback(self, k, a):
        """A quadrature's cotangent pulled back through its body, node by node: the shares
        of the steps outside the body (which do not depend on the bound input) are
        quadratures of what reaches them."""
        _, v, nodes, weights, body = self.steps[k]
        bit = self._bit[v]
        inside = {body: a}
        outside = {}
        for j in reversed([j for j in self.reachable([body]) if self._depends[j] & bit]):
            c = inside.get(j)
            if c is None or c == self.zero:
                continue
            for arg, share in self._pullback(j, c):
                if share == self.zero or not self._depends[arg]:
                    continue
                if self._depends[arg] & bit:
                    if self.steps[arg][0] != "input":          # not the bound input itself
                        inside[arg] = self.add(inside[arg], share) if arg in inside else share
                else:
                    outside[arg] = self.add(outside[arg], share) if arg in outside else share
        return [(arg, self._quad(share, v, nodes, weights)) for arg, share in outside.items()]

    def diff(self, i, name):
        """The step of ``d(step i)/d(input name)``, recorded on this graph.

        Derivatives with respect to one input are remembered, so the columns of a
        Jacobian share their work.
        """
        if not self.depends_on(i, name):
            return self.zero
        var = self.inputs[name]
        grad = self._grad.setdefault(var, {})
        if i in grad:
            return grad[i]
        bit = self._bit[var]
        stack = [i]
        while stack:
            k = stack[-1]
            if k in grad:
                stack.pop()
                continue
            args = operands(self.steps[k])
            missing = [a for a in args if self._depends[a] & bit and a not in grad]
            if missing:
                stack.extend(missing)
                continue
            d = {a: grad[a] if self._depends[a] & bit else self.zero for a in args}
            grad[k] = self._derivative(k, var, d)
            stack.pop()
        return grad[i]

    def jvp(self, outputs, tangents):
        """Forward mode: ``[sum_j d(output)/d(input j) * tangents[j]]``, with
        ``tangents`` a dict from input name to step, in one pass for all outputs."""
        bits = 0
        for name in tangents:
            if name in self.inputs:
                bits |= self._bit[self.inputs[name]]
        seen = {}
        out = []
        for i in outputs:
            i = int(i)
            if not self._depends[i] & bits:
                out.append(self.zero)
                continue
            stack = [i]
            while stack:
                k = stack[-1]
                if k in seen:
                    stack.pop()
                    continue
                step = self.steps[k]
                if step[0] == "input":
                    seen[k] = int(tangents.get(step[1], self.zero))
                    stack.pop()
                    continue
                args = operands(step)
                missing = [a for a in args if self._depends[a] & bits and a not in seen]
                if missing:
                    stack.extend(missing)
                    continue
                d = {a: seen[a] if self._depends[a] & bits else self.zero for a in args}
                seen[k] = self._derivative(k, -1, d)
                stack.pop()
            out.append(seen[i])
        return out

    def directional(self, i, seeds):
        """``sum d(step i)/d(input) * seed`` along ``seeds`` (input name -> step)."""
        return self.jvp([i], seeds)[0]

    def vjp(self, outputs, cotangents, wrt):
        """Reverse mode: ``[sum_i cotangents[i] * d(outputs[i])/d(name) for name in wrt]``
        in one backward pass over the steps the outputs need.

        With the costates as cotangents and the dynamics as outputs, this is
        ``(df/dx)^T lambda``: the costate equations without writing out ``df/dx``.
        """
        adjoint = {}
        for o, c in zip(outputs, cotangents):
            o, c = int(o), int(c)
            if c != self.zero:
                adjoint[o] = self.add(adjoint[o], c) if o in adjoint else c
        order = sorted({k for k in self.reachable(list(adjoint))} | set(adjoint), reverse=True)
        for k in order:
            a = adjoint.get(k)
            if a is None or a == self.zero:
                continue
            if self.steps[k][0] in ("input", "const"):
                continue
            for arg, share in self._pullback(k, a):
                if self._depends[arg] and share != self.zero:
                    adjoint[arg] = self.add(adjoint[arg], share) if arg in adjoint else share
        return [adjoint.get(self.inputs[n], self.zero) if n in self.inputs else self.zero
                for n in wrt]

    def gradient(self, i, names):
        """``[d(step i)/d(name) for name in names]`` in one reverse pass."""
        return self.vjp([i], [self.one], names)

    def jacobian(self, outputs, wrt, mode="auto"):
        """``J[i][j] = d(outputs[i])/d(wrt[j])`` as steps.

        ``mode`` is ``"forward"`` (one pass per input), ``"reverse"`` (one per output)
        or ``"auto"``, which takes the one with fewer passes. Entries that are zero
        by structure cost nothing either way.
        """
        outputs = [int(o) for o in outputs]
        S = self.structure(outputs, wrt)
        if mode == "auto":
            live_in = int(S.any(axis=0).sum())
            live_out = int(S.any(axis=1).sum())
            mode = "forward" if live_in <= live_out else "reverse"
        J = [[self.zero] * len(wrt) for _ in outputs]
        if mode == "forward":
            for j, name in enumerate(wrt):
                for i, o in enumerate(outputs):
                    if S[i, j]:
                        J[i][j] = self.diff(o, name)
        elif mode == "reverse":
            for i, o in enumerate(outputs):
                if S[i].any():
                    J[i] = self.vjp([o], [self.one], wrt)
        else:
            raise ValueError(f"mode is 'forward', 'reverse' or 'auto', not {mode!r}")
        return J

    def substitute(self, outputs, mapping):
        """``outputs`` with inputs replaced: ``mapping`` maps input names to steps.

        The steps are recorded again through the builders, so constants fold and
        equal steps merge with what is already on the graph.
        """
        mapping = {self.inputs[n]: int(s) for n, s in mapping.items() if n in self.inputs}
        bits = 0
        for i in mapping:
            bits |= self._bit[i]
        if bits & self._bound:
            raise ValueError("an input bound by a quadrature cannot be substituted")
        new = dict(mapping)

        def get(i):
            return new.get(i, i)

        for k in self.reachable([int(o) for o in outputs]):
            if not self._depends[k] & bits:
                continue
            step = self.steps[k]
            op = step[0]
            if op == "call":
                new[k] = self.call(step[1], [get(a) for a in step[2:]])
            elif op == "quad":
                new[k] = self._quad(get(step[4]), *step[1:4])
            elif op == "select":
                new[k] = self.select(get(step[1]), get(step[2]), get(step[3]))
            elif op in ("add", "sub", "mul", "div", "pow", "atan2"):
                new[k] = getattr(self, op)(get(step[1]), get(step[2]))
            else:
                new[k] = self.unary(op, get(step[1]))
        return [get(int(o)) for o in outputs]

    # ------------------------------------------------------------------ evaluation

    def evaluate(self, outputs, values):
        """The values of ``outputs``, with ``values`` mapping input names to numbers or
        NumPy arrays (which broadcast, so one call evaluates many points)."""
        return self._evaluate(outputs, values, {})

    def _evaluate(self, outputs, values, known):
        v = dict(known)
        unbound = 0                 # bound inputs without a value: their steps wait
        for name, i in self.inputs.items():
            if self._bit[i] & self._bound and name not in values:
                unbound |= self._bit[i]

        def get(i):
            step = self.steps[i]
            if step[0] == "const":
                return step[1]
            if step[0] == "input":
                return values[step[1]]
            return v[i]

        with np.errstate(all="ignore"):
            for k in self.reachable(outputs):
                if k in v or self._depends[k] & unbound:
                    continue
                step = self.steps[k]
                op = step[0]
                if op == "quad":
                    _, var, nodes, weights, body = step
                    name = self.steps[var][1]
                    total = 0.0
                    for x, w in zip(nodes, weights):
                        total = total + w * self._evaluate([body], {**values, name: x}, v)[0]
                    v[k] = total
                elif op == "select":
                    v[k] = np.where(get(step[1]) >= 0.0, get(step[2]), get(step[3]))
                elif op == "call":
                    v[k] = step[1].py(*[get(a) for a in step[2:]])
                elif op in BINARY:
                    v[k] = _NUMPY[op](get(step[1]), get(step[2]))
                else:
                    v[k] = _NUMPY[op](get(step[1]))
        return [get(int(i)) for i in outputs]

    # ------------------------------------------------------------------ SymPy

    def from_sympy(self, expr, symbols=None, handlers=None):
        """Record a SymPy expression; each distinct subexpression is recorded once.

        A symbol becomes the input of its name, unless ``symbols`` maps it to a
        step. ``handlers`` maps SymPy function classes this module does not know
        to ``handler(graph, arg_ids) -> id``. Returns the expression's step id.
        """
        from hybrid_variational_compiler import symbolic
        return symbolic.record(self, expr, symbols, handlers)

    def outlined(self, i, symbols=None):
        """A SymPy expression standing for step ``i`` without writing it out.

        ``symbols`` maps input names to what stands for them (default: the
        symbols they were recorded from). See :class:`~hybrid_variational_compiler.symbolic.Outlined`.
        """
        from hybrid_variational_compiler import symbolic
        return symbolic.outlined(self, i, symbols)

    def to_sympy(self, i, symbols=None):
        """Step ``i`` written out as a SymPy expression (for small steps and checks)."""
        from hybrid_variational_compiler import symbolic
        return symbolic.written_out(self, i, symbols)


class Node:
    """A step of a :class:`Graph`, with Python's arithmetic operators."""

    __slots__ = ("graph", "id")

    def __init__(self, graph, id):
        self.graph = graph
        self.id = int(id)

    def __repr__(self):
        return f"<Node {self.id}: {self.graph.steps[self.id][0]}>"

    def __index__(self):
        return self.id

    def _lift(self, other):
        if isinstance(other, Node):
            if other.graph is not self.graph:
                raise ValueError("a node of another graph")
            return other.id
        if isinstance(other, (int, float, np.integer, np.floating)) and not isinstance(other, bool):
            return self.graph.const(float(other))
        return None

    def _binary(self, other, fn, swap=False):
        o = self._lift(other)
        if o is None:
            return NotImplemented
        a, b = (o, self.id) if swap else (self.id, o)
        return Node(self.graph, fn(a, b))

    def __add__(self, other):
        return self._binary(other, self.graph.add)

    def __radd__(self, other):
        return self._binary(other, self.graph.add, swap=True)

    def __sub__(self, other):
        return self._binary(other, self.graph.sub)

    def __rsub__(self, other):
        return self._binary(other, self.graph.sub, swap=True)

    def __mul__(self, other):
        return self._binary(other, self.graph.mul)

    def __rmul__(self, other):
        return self._binary(other, self.graph.mul, swap=True)

    def __truediv__(self, other):
        return self._binary(other, self.graph.div)

    def __rtruediv__(self, other):
        return self._binary(other, self.graph.div, swap=True)

    def __pow__(self, other):
        if isinstance(other, (int, np.integer)) and not isinstance(other, bool):
            return Node(self.graph, self.graph.power(self.id, int(other)))
        return self._binary(other, self.graph.pow)

    def __rpow__(self, other):
        return self._binary(other, self.graph.pow, swap=True)

    def __neg__(self):
        return Node(self.graph, self.graph.neg(self.id))

    def __pos__(self):
        return self

    def __abs__(self):
        return Node(self.graph, self.graph.unary("abs", self.id))


def _unary(op, fallback):
    def fn(x):
        if isinstance(x, Node):
            return Node(x.graph, x.graph.unary(op, x.id))
        return fallback(x)
    fn.__name__ = op
    fn.__doc__ = f"``{op}`` of a :class:`Node`, or of a number."
    return fn


sqrt = _unary("sqrt", np.sqrt)
sin = _unary("sin", np.sin)
cos = _unary("cos", np.cos)
tan = _unary("tan", np.tan)
exp = _unary("exp", np.exp)
log = _unary("log", np.log)
asin = _unary("asin", np.arcsin)
acos = _unary("acos", np.arccos)
atan = _unary("atan", np.arctan)
sinh = _unary("sinh", np.sinh)
cosh = _unary("cosh", np.cosh)
tanh = _unary("tanh", np.tanh)


def _graph_of(*xs):
    for x in xs:
        if isinstance(x, Node):
            return x.graph
    return None


def quadrature(body, var, nodes, weights):
    """``sum_k weights[k] * body`` with the input ``var`` at ``nodes[k]``, for a
    :class:`Node` (see :meth:`Graph.quadrature`)."""
    g = body.graph
    return Node(g, g.quadrature(body.id, var, nodes, weights))


def atan2(y, x):
    """``atan2(y, x)`` of nodes or numbers."""
    g = _graph_of(y, x)
    if g is None:
        return np.arctan2(y, x)
    return Node(g, g.atan2(g.lift(y), g.lift(x)))


def where(c, a, b):
    """``a`` where ``c >= 0``, else ``b``, for nodes or numbers."""
    g = _graph_of(c, a, b)
    if g is None:
        return np.where(np.asarray(c) >= 0, a, b)
    return Node(g, g.select(g.lift(c), g.lift(a), g.lift(b)))


def minimum(a, b):
    g = _graph_of(a, b)
    if g is None:
        return np.minimum(a, b)
    return Node(g, g.minimum(g.lift(a), g.lift(b)))


def maximum(a, b):
    g = _graph_of(a, b)
    if g is None:
        return np.maximum(a, b)
    return Node(g, g.maximum(g.lift(a), g.lift(b)))
