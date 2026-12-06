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
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, TypeAlias, overload

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import sympy as sp

    from hybrid_variational_compiler.symbolic import Handler, Outlined

FloatArray: TypeAlias = npt.NDArray[np.float64]
#: What a graph evaluates to: a number, or an array where its inputs are arrays.
Numeric: TypeAlias = float | FloatArray

UnaryOp: TypeAlias = Literal["neg", "sqrt", "sin", "cos", "tan", "exp", "log", "asin", "acos", "atan",
                             "sinh", "cosh", "tanh", "abs"]
BinaryOp: TypeAlias = Literal["add", "sub", "mul", "div", "pow", "atan2"]

UNARY: tuple[UnaryOp, ...] = ("neg", "sqrt", "sin", "cos", "tan", "exp", "log", "asin", "acos", "atan",
                              "sinh", "cosh", "tanh", "abs")
BINARY: tuple[BinaryOp, ...] = ("add", "sub", "mul", "div", "pow", "atan2")

_FOLD: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "sinh": math.sinh, "cosh": math.cosh,
    "tanh": math.tanh, "abs": abs}

_NUMPY: dict[str, np.ufunc] = {
    "neg": np.negative, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
    "log": np.log, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh,
    "cosh": np.cosh, "tanh": np.tanh, "abs": np.abs, "add": np.add, "sub": np.subtract,
    "mul": np.multiply, "div": np.divide, "pow": np.power, "atan2": np.arctan2}


class UnsupportedError(ValueError):
    """The expression uses an operation a graph does not record."""


#: The old name of :class:`UnsupportedError`.
Unsupported = UnsupportedError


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

    def __init__(self, name: str, arity: int, py: Callable[..., Numeric],
                 partials: "Callable[[Graph, list[int]], Sequence[int]]", c_source: str | None = None,
                 c_shared: str | None = None) -> None:
        self.name = name
        self.arity = arity
        self.py = py
        self.partials = partials
        self.c_source = c_source
        self.c_shared = c_shared

    def __repr__(self) -> str:
        return f"<Extern {self.name}/{self.arity}>"

    @overload
    def __call__(self, first: "Node", /, *rest: "Node | Numeric") -> "Node": ...
    @overload
    def __call__(self, first: Numeric, second: "Node", /, *rest: "Node | Numeric") -> "Node": ...
    @overload
    def __call__(self, *args: Numeric) -> Numeric: ...
    def __call__(self, *args: "Node | Numeric") -> "Node | Numeric":
        nodes = [a for a in args if isinstance(a, Node)]
        if not nodes:
            return self.py(*args)
        g = nodes[0].graph
        return Node(g, g.call(self, [_lifted(g, a) for a in args]))


InputStep: TypeAlias = tuple[Literal["input"], str]
ConstStep: TypeAlias = tuple[Literal["const"], float]
UnaryStep: TypeAlias = tuple[UnaryOp, int]
BinaryStep: TypeAlias = tuple[BinaryOp, int, int]
SelectStep: TypeAlias = tuple[Literal["select"], int, int, int]
#: ``("call", extern, argument ids)``
CallStep: TypeAlias = tuple[Literal["call"], Extern, tuple[int, ...]]
#: ``("quad", bound input, nodes, weights, body)``
QuadStep: TypeAlias = tuple[Literal["quad"], int, tuple[float, ...], tuple[float, ...], int]
#: A step: its operation's name first, then what it reads.
Step: TypeAlias = InputStep | ConstStep | UnaryStep | BinaryStep | SelectStep | CallStep | QuadStep


def operands(step: Step) -> tuple[int, ...]:
    """The step ids a step reads."""
    if step[0] == "const" or step[0] == "input":
        return ()
    if step[0] == "call":
        return step[2]
    if step[0] == "quad":
        return (step[4],)
    return step[1:]


def periodic_nodes(n: int, period: float = 2 * math.pi) -> tuple[list[float], list[float]]:
    """``(nodes, weights)`` of the trapezoidal rule for the mean over one period: ``n``
    equally spaced nodes, weights ``1/n``. For a smooth periodic function its error
    falls faster than any power of ``n``."""
    return [period * k / n for k in range(n)], [1.0 / n] * n


def gauss_legendre(n: int, a: float = 0.0, b: float = 1.0) -> tuple[list[float], list[float]]:
    """``(nodes, weights)`` of the ``n``-point Gauss-Legendre rule for the integral over
    ``[a, b]``: exact for polynomials of degree ``2n - 1``."""
    x, w = np.polynomial.legendre.leggauss(n)
    half = (b - a) / 2
    return [float(v) for v in a + half * (x + 1)], [float(v) for v in half * w]


class Graph:
    """Steps of a straight-line program over named inputs."""

    def __init__(self) -> None:
        self.steps: list[Step] = []       # ("input", name), ("const", value), (op, *ids), ...
        self._ids: dict[Step, int] = {}  # step -> id, so equal steps are merged
        self._depends: list[int] = []     # id -> bitmask of the inputs it depends on
        self.inputs: dict[str, int] = {}  # name -> id
        self._bit: dict[int, int] = {}    # input id -> bit
        self.symbols: dict[str, sp.Symbol] = {}  # input name -> the SymPy symbol it was recorded from
        self._sympy: dict[sp.Basic, int] = {}    # SymPy node -> id
        self._grad: dict[int, dict[int, int]] = {}  # input id -> {step id -> id of its derivative}
        self._partials: dict[int, list[int]] = {}   # call step id -> its partials' ids
        self._bound = 0                   # bits of the inputs that quadratures bind
        self._outlined_class: type[Outlined] | None = None
        self.zero = self.const(0.0)
        self.one = self.const(1.0)

    def __len__(self) -> int:
        return len(self.steps)

    def __repr__(self) -> str:
        return f"<Graph: {len(self.steps)} steps, {len(self.inputs)} inputs>"

    # ------------------------------------------------------------------ recording

    def _record(self, step: Step, depends: int) -> int:
        i = self._ids.get(step)
        if i is None:
            i = len(self.steps)
            self.steps.append(step)
            self._ids[step] = i
            self._depends.append(depends)
        return i

    def _dep(self, *ids: int) -> int:
        out = 0
        for i in ids:
            out |= self._depends[i]
        return out

    def const(self, value: float) -> int:
        return self._record(("const", float(value)), 0)

    def input(self, name: str) -> int:
        i = self.inputs.get(name)
        if i is None:
            i = self._record(("input", name), 1 << len(self.inputs))
            self.inputs[name] = i
            self._bit[i] = 1 << (len(self.inputs) - 1)
        return i

    def lift(self, x: "Node | float") -> int:
        """A step id for ``x``: a :class:`Node` of this graph, or a number (a constant)."""
        if isinstance(x, Node):
            if x.graph is not self:
                raise ValueError("a node of another graph")
            return x.id
        return self.const(float(x))

    def value(self, i: int) -> float | None:
        """The value of step ``i`` if it is a constant, else None."""
        step = self.steps[i]
        return step[1] if step[0] == "const" else None

    def depends_on(self, i: int, name: str) -> bool:
        """Whether step ``i`` depends on input ``name`` (by structure)."""
        return name in self.inputs and bool(self._depends[i] & self._bit[self.inputs[name]])

    def input_names(self, i: int) -> list[str]:
        """The inputs step ``i`` depends on, in the order they were first seen."""
        return [n for n, k in self.inputs.items() if self._depends[i] & self._bit[k]]

    def add(self, a: int, b: int) -> int:
        x, y = self.value(a), self.value(b)
        if x is not None and y is not None:
            return self.const(x + y)
        if x == 0.0:
            return b
        if y == 0.0:
            return a
        sa, sb = self.steps[a], self.steps[b]
        if sa[0] == "neg" and sb[0] == "neg":
            return self.neg(self.add(sa[1], sb[1]))
        if sb[0] == "neg":
            return self.sub(a, sb[1])
        if sa[0] == "neg":
            return self.sub(b, sa[1])
        if a > b:
            a, b = b, a
        return self._record(("add", a, b), self._dep(a, b))

    def neg(self, a: int) -> int:
        x = self.value(a)
        if x is not None:
            return self.const(-x)
        step = self.steps[a]
        if step[0] == "neg":
            return step[1]
        return self._record(("neg", a), self._depends[a])

    def sub(self, a: int, b: int) -> int:
        if a == b:
            return self.zero
        x, y = self.value(a), self.value(b)
        if x is not None and y is not None:
            return self.const(x - y)
        if y == 0.0:
            return a
        if x == 0.0:
            return self.neg(b)
        sa, sb = self.steps[a], self.steps[b]
        if sb[0] == "neg":
            return self.add(a, sb[1])
        if sa[0] == "neg":
            return self.neg(self.add(sa[1], b))
        if a > b:              # a - b and b - a are one step, negated
            return self.neg(self.sub(b, a))
        return self._record(("sub", a, b), self._dep(a, b))

    def mul(self, a: int, b: int) -> int:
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
        sa, sb = self.steps[a], self.steps[b]
        if sa[0] == "neg":
            return self.neg(self.mul(sa[1], b))
        if sb[0] == "neg":
            return self.neg(self.mul(a, sb[1]))
        if x is not None and x < 0.0:
            return self.neg(self.mul(self.const(-x), b))
        if y is not None and y < 0.0:
            return self.neg(self.mul(a, self.const(-y)))
        if a > b:
            a, b = b, a
        return self._record(("mul", a, b), self._dep(a, b))

    def div(self, a: int, b: int) -> int:
        x, y = self.value(a), self.value(b)
        if x == 0.0:
            return self.zero
        if y is not None:
            return self.mul(a, self.const(1.0 / y))
        sa, sb = self.steps[a], self.steps[b]
        if sa[0] == "neg":
            return self.neg(self.div(sa[1], b))
        if sb[0] == "neg":
            return self.neg(self.div(a, sb[1]))
        return self._record(("div", a, b), self._dep(a, b))

    def unary(self, op: UnaryOp, a: int) -> int:
        if op == "neg":
            return self.neg(a)
        if op not in _FOLD:
            raise UnsupportedError(op)
        x = self.value(a)
        if x is not None:
            try:
                return self.const(float(_FOLD[op](x)))
            except (ValueError, OverflowError):
                pass                       # outside the domain: keep it as a step
        if op == "abs" and self.steps[a][0] in ("abs", "sqrt", "exp"):
            return a
        return self._record((op, a), self._depends[a])

    def binary(self, op: BinaryOp, a: int, b: int) -> int:
        """The binary operation ``op`` of steps ``a`` and ``b``."""
        if op == "add":
            return self.add(a, b)
        if op == "sub":
            return self.sub(a, b)
        if op == "mul":
            return self.mul(a, b)
        if op == "div":
            return self.div(a, b)
        if op == "pow":
            return self.pow(a, b)
        return self.atan2(a, b)

    def sqrt(self, a: int) -> int:
        return self.unary("sqrt", a)

    def power(self, a: int, k: int) -> int:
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

    def pow(self, a: int, b: int) -> int:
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

    def atan2(self, y: int, x: int) -> int:
        u, v = self.value(y), self.value(x)
        if u is not None and v is not None:
            return self.const(math.atan2(u, v))
        return self._record(("atan2", y, x), self._dep(y, x))

    def select(self, c: int, a: int, b: int) -> int:
        """``a`` where ``c >= 0``, else ``b``."""
        x = self.value(c)
        if x is not None:
            return a if x >= 0.0 else b
        if a == b:
            return a
        return self._record(("select", c, a, b), self._dep(c, a, b))

    def minimum(self, a: int, b: int) -> int:
        return a if a == b else self.select(self.sub(a, b), b, a)

    def maximum(self, a: int, b: int) -> int:
        return a if a == b else self.select(self.sub(a, b), a, b)

    def call(self, fn: Extern, args: Iterable[int]) -> int:
        """A call of the :class:`Extern` ``fn`` on the steps ``args``."""
        ids = tuple(int(a) for a in args)
        if len(ids) != fn.arity:
            raise ValueError(f"{fn.name} takes {fn.arity} arguments, not {len(ids)}")
        return self._record(("call", fn, ids), self._dep(*ids))

    def quadrature(self, body: int, var: str, nodes: Iterable[float], weights: Iterable[float]) -> int:
        """``sum_k weights[k] * body`` with the input ``var`` at ``nodes[k]``.

        ``var`` is bound by the quadrature: the step depends on the body's other
        inputs only. Bind an input to quadratures only (never use it as a free
        input elsewhere); quadratures may nest, over different inputs.
        """
        xs = tuple(float(x) for x in nodes)
        ws = tuple(float(w) for w in weights)
        if not xs or len(xs) != len(ws):
            raise ValueError("a quadrature needs as many weights as nodes, and at least one")
        return self._quad(int(body), self.input(var), xs, ws)

    def _quad(self, body: int, v: int, nodes: tuple[float, ...], weights: tuple[float, ...]) -> int:
        bit = self._bit[v]
        self._bound |= bit
        if not self._depends[body] & bit:
            return self.mul(self.const(math.fsum(weights)), body)
        return self._record(("quad", v, nodes, weights, body), self._depends[body] & ~bit)

    def _quad_step(self, k: int) -> QuadStep:
        step = self.steps[k]
        if step[0] != "quad":
            raise ValueError(f"step {k} is not a quadrature")
        return step

    # ------------------------------------------------------------------ Python front end

    def var(self, name: str) -> "Node":
        """The input ``name`` as a :class:`Node`."""
        return Node(self, self.input(name))

    def vars(self, names: str | Iterable[str]) -> "list[Node]":
        """Inputs as :class:`Node`\\ s: ``names`` is a sequence, or a space-separated string."""
        if isinstance(names, str):
            names = names.split()
        return [self.var(n) for n in names]

    def node(self, i: int) -> "Node":
        return Node(self, int(i))

    def constant(self, value: float) -> "Node":
        return Node(self, self.const(value))

    # ------------------------------------------------------------------ structure

    def reachable(self, outputs: Iterable[int]) -> list[int]:
        """The non-constant, non-input steps ``outputs`` need, in evaluation order."""
        seen: set[int] = set()
        stack = [int(i) for i in outputs]
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            stack.extend(operands(self.steps[k]))
        return sorted(k for k in seen if self.steps[k][0] not in ("const", "input"))

    def count(self, outputs: Iterable[int]) -> int:
        """The number of operations ``outputs`` need: the size of their program."""
        return len(self.reachable(outputs))

    def structure(self, outputs: Sequence[int], wrt: Sequence[str]) -> npt.NDArray[np.bool_]:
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

    def _partials_of(self, k: int) -> list[int]:
        p = self._partials.get(k)
        if p is None:
            step = self.steps[k]
            if step[0] != "call":
                raise ValueError(f"step {k} is not a call")
            p = [int(i) for i in step[1].partials(self, list(step[2]))]
            if len(p) != step[1].arity:
                raise ValueError(f"{step[1].name}: partials must give one step per argument")
            self._partials[k] = p
        return p

    def _derivative(self, k: int, var: int, d: Mapping[int, int]) -> int:
        """The tangent of step ``k`` from its operands' tangents ``d`` (id -> id)."""
        step = self.steps[k]
        if step[0] == "input":
            return self.one if k == var else self.zero
        if step[0] == "const":
            return self.zero
        if step[0] == "call":
            out = self.zero
            for arg, partial in zip(step[2], self._partials_of(k), strict=True):
                if d[arg] != self.zero:
                    out = self.add(out, self.mul(partial, d[arg]))
            return out
        if step[0] == "quad":
            return self._quad(d[step[4]], *step[1:4])
        if step[0] == "select":
            return self.select(step[1], d[step[2]], d[step[3]])
        a = step[1]
        if step[0] == "add":
            return self.add(d[a], d[step[2]])
        if step[0] == "sub":
            return self.sub(d[a], d[step[2]])
        if step[0] == "mul":
            b = step[2]
            return self.add(self.mul(d[a], b), self.mul(a, d[b]))
        if step[0] == "div":
            b = step[2]
            return self.div(self.sub(d[a], self.mul(k, d[b])), b)
        if step[0] == "atan2":
            y, x = a, step[2]
            num = self.sub(self.mul(x, d[y]), self.mul(y, d[x]))
            return self.div(num, self.add(self.mul(x, x), self.mul(y, y)))
        if step[0] == "pow":
            b = step[2]
            out = self.zero
            if d[a] != self.zero:
                out = self.mul(self.mul(b, self.pow(a, self.sub(b, self.one))), d[a])
            if d[b] != self.zero:
                out = self.add(out, self.mul(self.mul(self.unary("log", a), k), d[b]))
            return out
        op, da = step[0], d[a]
        if op == "neg":
            return self.neg(da)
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
        raise UnsupportedError(op)

    def _pullback(self, k: int, a: int) -> list[tuple[int, int]]:
        """``[(operand, its share of the cotangent a)]`` for step ``k``."""
        step = self.steps[k]
        if step[0] == "call":
            return [(arg, self.mul(a, p)) for arg, p in zip(step[2], self._partials_of(k), strict=True)]
        if step[0] == "quad":
            return self._quad_pullback(k, a)
        if step[0] == "input" or step[0] == "const":
            return []
        if step[0] == "select":
            return [(step[2], self.select(step[1], a, self.zero)),
                    (step[3], self.select(step[1], self.zero, a))]
        x = step[1]
        if step[0] == "add":
            return [(x, a), (step[2], a)]
        if step[0] == "sub":
            return [(x, a), (step[2], self.neg(a))]
        if step[0] == "mul":
            return [(x, self.mul(a, step[2])), (step[2], self.mul(a, x))]
        if step[0] == "div":
            y = step[2]
            q = self.div(a, y)
            return [(x, q), (y, self.neg(self.mul(q, k)))]
        if step[0] == "atan2":
            y_, x_ = x, step[2]
            r2 = self.add(self.mul(x_, x_), self.mul(y_, y_))
            return [(y_, self.div(self.mul(a, x_), r2)),
                    (x_, self.neg(self.div(self.mul(a, y_), r2)))]
        if step[0] == "pow":
            y = step[2]
            pushes = [(x, self.mul(a, self.mul(y, self.pow(x, self.sub(y, self.one)))))]
            if self._depends[y]:
                pushes.append((y, self.mul(a, self.mul(self.unary("log", x), k))))
            return pushes
        op = step[0]
        if op == "neg":
            return [(x, self.neg(a))]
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
        raise UnsupportedError(op)

    def _quad_pullback(self, k: int, a: int) -> list[tuple[int, int]]:
        """A quadrature's cotangent pulled back through its body, node by node: the shares
        of the steps outside the body (which do not depend on the bound input) are
        quadratures of what reaches them."""
        _, v, nodes, weights, body = self._quad_step(k)
        bit = self._bit[v]
        inside = {body: a}
        outside: dict[int, int] = {}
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

    def diff(self, i: int, name: str) -> int:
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

    def jvp(self, outputs: Iterable[int], tangents: Mapping[str, int]) -> list[int]:
        """Forward mode: ``[sum_j d(output)/d(input j) * tangents[j]]``, with
        ``tangents`` a dict from input name to step, in one pass for all outputs."""
        bits = 0
        for name in tangents:
            if name in self.inputs:
                bits |= self._bit[self.inputs[name]]
        seen: dict[int, int] = {}
        out = []
        for output in outputs:
            i = int(output)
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

    def directional(self, i: int, seeds: Mapping[str, int]) -> int:
        """``sum d(step i)/d(input) * seed`` along ``seeds`` (input name -> step)."""
        return self.jvp([i], seeds)[0]

    def vjp(self, outputs: Sequence[int], cotangents: Sequence[int], wrt: Iterable[str]) -> list[int]:
        """Reverse mode: ``[sum_i cotangents[i] * d(outputs[i])/d(name) for name in wrt]``
        in one backward pass over the steps the outputs need.

        With the costates as cotangents and the dynamics as outputs, this is
        ``(df/dx)^T lambda``: the costate equations without writing out ``df/dx``.
        """
        adjoint: dict[int, int] = {}
        for output, cotangent in zip(outputs, cotangents, strict=True):
            o, c = int(output), int(cotangent)
            if c != self.zero:
                adjoint[o] = self.add(adjoint[o], c) if o in adjoint else c
        order = sorted(set(self.reachable(list(adjoint))) | set(adjoint), reverse=True)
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

    def gradient(self, i: int, names: Iterable[str]) -> list[int]:
        """``[d(step i)/d(name) for name in names]`` in one reverse pass."""
        return self.vjp([i], [self.one], names)

    def jacobian(self, outputs: Iterable[int], wrt: Sequence[str],
                 mode: Literal["auto", "forward", "reverse"] = "auto") -> list[list[int]]:
        """``J[i][j] = d(outputs[i])/d(wrt[j])`` as steps.

        ``mode`` is ``"forward"`` (one pass per input), ``"reverse"`` (one per output)
        or ``"auto"``, which takes the one with fewer passes. Entries that are zero
        by structure cost nothing either way.
        """
        ids = [int(o) for o in outputs]
        pattern = self.structure(ids, wrt)
        if mode == "auto":
            live_in = int(pattern.any(axis=0).sum())
            live_out = int(pattern.any(axis=1).sum())
            mode = "forward" if live_in <= live_out else "reverse"
        jac = [[self.zero] * len(wrt) for _ in ids]
        if mode == "forward":
            for j, name in enumerate(wrt):
                for i, o in enumerate(ids):
                    if pattern[i, j]:
                        jac[i][j] = self.diff(o, name)
        elif mode == "reverse":
            for i, o in enumerate(ids):
                if pattern[i].any():
                    jac[i] = self.vjp([o], [self.one], wrt)
        else:
            raise ValueError(f"mode is 'forward', 'reverse' or 'auto', not {mode!r}")
        return jac

    def substitute(self, outputs: Iterable[int], mapping: Mapping[str, int]) -> list[int]:
        """``outputs`` with inputs replaced: ``mapping`` maps input names to steps.

        The steps are recorded again through the builders, so constants fold and
        equal steps merge with what is already on the graph.
        """
        ids = [int(o) for o in outputs]
        replaced = {self.inputs[n]: int(s) for n, s in mapping.items() if n in self.inputs}
        bits = 0
        for i in replaced:
            bits |= self._bit[i]
        if bits & self._bound:
            raise ValueError("an input bound by a quadrature cannot be substituted")
        new = dict(replaced)

        def get(i: int) -> int:
            return new.get(i, i)

        for k in self.reachable(ids):
            if not self._depends[k] & bits:
                continue
            step = self.steps[k]
            if step[0] == "input" or step[0] == "const":
                continue
            if step[0] == "call":
                new[k] = self.call(step[1], [get(a) for a in step[2]])
            elif step[0] == "quad":
                new[k] = self._quad(get(step[4]), *step[1:4])
            elif step[0] == "select":
                new[k] = self.select(get(step[1]), get(step[2]), get(step[3]))
            elif len(step) == 3:
                new[k] = self.binary(step[0], get(step[1]), get(step[2]))
            else:
                new[k] = self.unary(step[0], get(step[1]))
        return [get(o) for o in ids]

    # ------------------------------------------------------------------ evaluation

    def evaluate(self, outputs: Iterable[int], values: Mapping[str, Numeric]) -> list[Numeric]:
        """The values of ``outputs``, with ``values`` mapping input names to numbers or
        NumPy arrays (which broadcast, so one call evaluates many points)."""
        return self._evaluate(outputs, values, {})

    def _evaluate(self, outputs: Iterable[int], values: Mapping[str, Numeric],
                  known: Mapping[int, Numeric]) -> list[Numeric]:
        ids = [int(i) for i in outputs]
        v = dict(known)
        unbound = 0                 # bound inputs without a value: their steps wait
        for name, i in self.inputs.items():
            if self._bit[i] & self._bound and name not in values:
                unbound |= self._bit[i]

        def get(i: int) -> Numeric:
            step = self.steps[i]
            if step[0] == "const":
                return step[1]
            if step[0] == "input":
                return values[step[1]]
            return v[i]

        with np.errstate(all="ignore"):
            for k in self.reachable(ids):
                if k in v or self._depends[k] & unbound:
                    continue
                step = self.steps[k]
                if step[0] == "input" or step[0] == "const":
                    continue
                if step[0] == "quad":
                    _, var, nodes, weights, body = step
                    var_step = self.steps[var]
                    name = var_step[1] if var_step[0] == "input" else ""
                    total: Numeric = 0.0
                    for x, w in zip(nodes, weights, strict=True):
                        total = total + w * self._evaluate([body], {**values, name: x}, v)[0]
                    v[k] = total
                elif step[0] == "select":
                    v[k] = np.where(np.asarray(get(step[1])) >= 0.0, get(step[2]), get(step[3]))
                elif step[0] == "call":
                    v[k] = step[1].py(*[get(a) for a in step[2]])
                elif len(step) == 3:
                    v[k] = _NUMPY[step[0]](get(step[1]), get(step[2]))
                else:
                    v[k] = _NUMPY[step[0]](get(step[1]))
        return [get(i) for i in ids]

    # ------------------------------------------------------------------ SymPy

    def from_sympy(self, expr: "sp.Basic | float", symbols: "Mapping[sp.Basic | str, int] | None" = None,
                   handlers: "Mapping[type[sp.Basic], Handler] | None" = None) -> int:
        """Record a SymPy expression; each distinct subexpression is recorded once.

        A symbol becomes the input of its name, unless ``symbols`` maps it to a
        step. ``handlers`` maps SymPy function classes this module does not know
        to ``handler(graph, arg_ids) -> id``. Returns the expression's step id.
        """
        from hybrid_variational_compiler import symbolic
        return symbolic.record(self, expr, symbols, handlers)

    def outlined(self, i: int, symbols: "Mapping[str, sp.Basic] | None" = None) -> "sp.Expr":
        """A SymPy expression standing for step ``i`` without writing it out.

        ``symbols`` maps input names to what stands for them (default: the
        symbols they were recorded from). See :class:`~hybrid_variational_compiler.symbolic.Outlined`.
        """
        from hybrid_variational_compiler import symbolic
        return symbolic.outlined(self, i, symbols)

    def to_sympy(self, i: int, symbols: "Mapping[str, sp.Basic] | None" = None) -> "sp.Expr":
        """Step ``i`` written out as a SymPy expression (for small steps and checks)."""
        from hybrid_variational_compiler import symbolic
        return symbolic.written_out(self, i, symbols)


#: What a :class:`Node`'s arithmetic accepts besides another node.
Scalar: TypeAlias = float | np.integer | np.floating


class Node:
    """A step of a :class:`Graph`, with Python's arithmetic operators."""

    __slots__ = ("graph", "id")

    def __init__(self, graph: Graph, id: int) -> None:
        self.graph = graph
        self.id = int(id)

    def __repr__(self) -> str:
        return f"<Node {self.id}: {self.graph.steps[self.id][0]}>"

    def __index__(self) -> int:
        return self.id

    def _lift(self, other: "Node | Scalar") -> int | None:
        if isinstance(other, Node):
            if other.graph is not self.graph:
                raise ValueError("a node of another graph")
            return other.id
        if isinstance(other, (int, float, np.integer, np.floating)) and not isinstance(other, bool):
            return self.graph.const(float(other))
        return None

    def _binary(self, other: "Node | Scalar", fn: Callable[[int, int], int], swap: bool = False) -> "Node":
        o = self._lift(other)
        if o is None:
            return NotImplemented
        a, b = (o, self.id) if swap else (self.id, o)
        return Node(self.graph, fn(a, b))

    def __add__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.add)

    def __radd__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.add, swap=True)

    def __sub__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.sub)

    def __rsub__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.sub, swap=True)

    def __mul__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.mul)

    def __rmul__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.mul, swap=True)

    def __truediv__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.div)

    def __rtruediv__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.div, swap=True)

    def __pow__(self, other: "Node | Scalar") -> "Node":
        if isinstance(other, (int, np.integer)) and not isinstance(other, bool):
            return Node(self.graph, self.graph.power(self.id, int(other)))
        return self._binary(other, self.graph.pow)

    def __rpow__(self, other: "Node | Scalar") -> "Node":
        return self._binary(other, self.graph.pow, swap=True)

    def __neg__(self) -> "Node":
        return Node(self.graph, self.graph.neg(self.id))

    def __pos__(self) -> "Node":
        return self

    def __abs__(self) -> "Node":
        return Node(self.graph, self.graph.unary("abs", self.id))


class Elementwise:
    """A unary function of a :class:`Node` (a step on its graph), or of a number or an
    array (NumPy's own function)."""

    def __init__(self, op: UnaryOp, fallback: np.ufunc) -> None:
        self.op: UnaryOp = op
        self.fallback = fallback
        self.__name__ = op
        self.__doc__ = f"``{op}`` of a :class:`Node`, or of a number."

    def __repr__(self) -> str:
        return f"<Elementwise {self.op}>"

    @overload
    def __call__(self, x: Node) -> Node: ...
    @overload
    def __call__(self, x: float) -> float: ...
    @overload
    def __call__(self, x: FloatArray) -> FloatArray: ...
    def __call__(self, x: Node | Numeric) -> Node | Numeric:
        if isinstance(x, Node):
            return Node(x.graph, x.graph.unary(self.op, x.id))
        return self.fallback(x)


sqrt = Elementwise("sqrt", np.sqrt)
sin = Elementwise("sin", np.sin)
cos = Elementwise("cos", np.cos)
tan = Elementwise("tan", np.tan)
exp = Elementwise("exp", np.exp)
log = Elementwise("log", np.log)
asin = Elementwise("asin", np.arcsin)
acos = Elementwise("acos", np.arccos)
atan = Elementwise("atan", np.arctan)
sinh = Elementwise("sinh", np.sinh)
cosh = Elementwise("cosh", np.cosh)
tanh = Elementwise("tanh", np.tanh)


def _graph_of(*xs: Node | Numeric) -> Graph | None:
    for x in xs:
        if isinstance(x, Node):
            return x.graph
    return None


def _lifted(g: Graph, x: Node | Numeric) -> int:
    if isinstance(x, Node):
        return g.lift(x)
    return g.const(float(np.asarray(x)))


def quadrature(body: Node, var: str, nodes: Iterable[float], weights: Iterable[float]) -> Node:
    """``sum_k weights[k] * body`` with the input ``var`` at ``nodes[k]``, for a
    :class:`Node` (see :meth:`Graph.quadrature`)."""
    g = body.graph
    return Node(g, g.quadrature(body.id, var, nodes, weights))


@overload
def atan2(y: Node, x: Node | float) -> Node: ...
@overload
def atan2(y: float, x: Node) -> Node: ...
@overload
def atan2(y: float, x: float) -> float: ...
@overload
def atan2(y: Numeric, x: Numeric) -> Numeric: ...
def atan2(y: Node | Numeric, x: Node | Numeric) -> Node | Numeric:
    """``atan2(y, x)`` of nodes or numbers."""
    g = _graph_of(y, x)
    if g is None or isinstance(y, np.ndarray) or isinstance(x, np.ndarray):
        return np.arctan2(y, x)
    return Node(g, g.atan2(_lifted(g, y), _lifted(g, x)))


@overload
def where(c: Node, a: Node | float, b: Node | float) -> Node: ...
@overload
def where(c: Node | float, a: Node, b: Node | float) -> Node: ...
@overload
def where(c: Node | float, a: Node | float, b: Node) -> Node: ...
@overload
def where(c: float, a: float, b: float) -> float: ...
@overload
def where(c: Numeric, a: Numeric, b: Numeric) -> Numeric: ...
def where(c: Node | Numeric, a: Node | Numeric, b: Node | Numeric) -> Node | Numeric:
    """``a`` where ``c >= 0``, else ``b``, for nodes or numbers."""
    g = _graph_of(c, a, b)
    if g is None or any(isinstance(v, np.ndarray) for v in (c, a, b)):
        return np.where(np.asarray(c) >= 0, a, b)
    return Node(g, g.select(_lifted(g, c), _lifted(g, a), _lifted(g, b)))


@overload
def minimum(a: Node, b: Node | float) -> Node: ...
@overload
def minimum(a: float, b: Node) -> Node: ...
@overload
def minimum(a: float, b: float) -> float: ...
@overload
def minimum(a: Numeric, b: Numeric) -> Numeric: ...
def minimum(a: Node | Numeric, b: Node | Numeric) -> Node | Numeric:
    """The smaller of ``a`` and ``b``, nodes or numbers."""
    g = _graph_of(a, b)
    if g is None or isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.minimum(a, b)
    return Node(g, g.minimum(_lifted(g, a), _lifted(g, b)))


@overload
def maximum(a: Node, b: Node | float) -> Node: ...
@overload
def maximum(a: float, b: Node) -> Node: ...
@overload
def maximum(a: float, b: float) -> float: ...
@overload
def maximum(a: Numeric, b: Numeric) -> Numeric: ...
def maximum(a: Node | Numeric, b: Node | Numeric) -> Node | Numeric:
    """The larger of ``a`` and ``b``, nodes or numbers."""
    g = _graph_of(a, b)
    if g is None or isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.maximum(a, b)
    return Node(g, g.maximum(_lifted(g, a), _lifted(g, b)))
