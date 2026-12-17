"""The Python front end: steps of a graph with operators, and functions of them.

A :class:`Node` is a step of a :class:`~hybrid_variational_compiler.graph.Graph` with
Python's arithmetic. The functions here (``sin``, ``sqrt``, ``where``, ...) record a step
when given a node and compute with NumPy when given numbers or arrays, so code written once
serves both. An :class:`Extern` is a function the graph calls without seeing into it.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, TypeAlias, overload

import numpy as np

from hybrid_variational_compiler.program.operations import FloatArray, Numeric, UnaryOp

if TYPE_CHECKING:
    from hybrid_variational_compiler.graph import Graph


#: What a :class:`Node`'s arithmetic accepts besides another node.
Scalar: TypeAlias = float | np.integer | np.floating


class Node:
    """A step of a :class:`Graph`, with Python's arithmetic operators."""

    __slots__ = ("graph", "id")

    def __init__(self, graph: "Graph", id: int) -> None:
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
        """Call the function on nodes, or evaluate it on numbers.

        Parameters
        ----------
        *args : Node | Numeric
            One value per argument.

        Returns
        -------
        Node | Numeric
            A node recording the call if any argument is a node, else ``py``'s value.
        """
        nodes = [a for a in args if isinstance(a, Node)]
        if not nodes:
            return self.py(*args)
        g = nodes[0].graph
        return Node(g, g.call(self, [_lifted(g, a) for a in args]))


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
        """Apply the function to a node, a number or an array.

        Parameters
        ----------
        x : Node | Numeric
            The argument.

        Returns
        -------
        Node | Numeric
            A node if ``x`` is one, else NumPy's value.
        """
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


def _graph_of(*xs: Node | Numeric) -> "Graph | None":
    for x in xs:
        if isinstance(x, Node):
            return x.graph
    return None


def _lifted(g: "Graph", x: Node | Numeric) -> int:
    if isinstance(x, Node):
        return g.lift(x)
    return g.const(float(np.asarray(x)))


def quadrature(body: Node, var: str, nodes: Iterable[float], weights: Iterable[float]) -> Node:
    """Sum a node over quadrature nodes (see :meth:`Graph.quadrature`).

    Parameters
    ----------
    body : Node
        What to sum.
    var : str
        Name of the input the nodes are values of.
    nodes : Iterable[float]
        Values of ``var``.
    weights : Iterable[float]
        One weight per node.

    Returns
    -------
    Node
        The node of ``sum_k weights[k] * body`` with ``var`` at ``nodes[k]``.
    """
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
    """The angle of the point ``(x, y)``, for nodes or numbers.

    Parameters
    ----------
    y : Node | Numeric
        Ordinate.
    x : Node | Numeric
        Abscissa.

    Returns
    -------
    Node | Numeric
        A node if either argument is one, else NumPy's value.
    """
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
    """``a`` where ``c >= 0``, else ``b``, for nodes or numbers.

    Parameters
    ----------
    c : Node | Numeric
        The condition, true where it is not negative.
    a : Node | Numeric
        The value where the condition holds.
    b : Node | Numeric
        The value elsewhere.

    Returns
    -------
    Node | Numeric
        A node if any argument is one, else NumPy's value.
    """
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
    """The smaller of ``a`` and ``b``, nodes or numbers.

    Parameters
    ----------
    a : Node | Numeric
        First value.
    b : Node | Numeric
        Second value.

    Returns
    -------
    Node | Numeric
        A node if either argument is one, else NumPy's value.
    """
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
    """The larger of ``a`` and ``b``, nodes or numbers.

    Parameters
    ----------
    a : Node | Numeric
        First value.
    b : Node | Numeric
        Second value.

    Returns
    -------
    Node | Numeric
        A node if either argument is one, else NumPy's value.
    """
    g = _graph_of(a, b)
    if g is None or isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.maximum(a, b)
    return Node(g, g.maximum(_lifted(g, a), _lifted(g, b)))
