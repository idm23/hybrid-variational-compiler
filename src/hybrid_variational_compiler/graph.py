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

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from hybrid_variational_compiler.program import arithmetic, derivatives, evaluation
from hybrid_variational_compiler.program.nodes import Node
from hybrid_variational_compiler.program.operations import FloatArray, Numeric, UnsupportedError
from hybrid_variational_compiler.program.steps import Step, operands

if TYPE_CHECKING:
    import sympy as sp

    from hybrid_variational_compiler.symbolic import Handler, Outlined

#: ``FloatArray``, ``Numeric`` and ``UnsupportedError`` are part of this module's interface.
__all__ = ["FloatArray", "Graph", "Numeric", "UnsupportedError"]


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
        """Record a constant.

        Parameters
        ----------
        value : float
            The number.

        Returns
        -------
        int
            Its step; equal constants share one.
        """
        return self._record(("const", float(value)), 0)

    def input(self, name: str) -> int:
        """The input of a given name, recorded the first time it is asked for.

        Parameters
        ----------
        name : str
            The input's name.

        Returns
        -------
        int
            Its step.
        """
        i = self.inputs.get(name)
        if i is None:
            i = self._record(("input", name), 1 << len(self.inputs))
            self.inputs[name] = i
            self._bit[i] = 1 << (len(self.inputs) - 1)
        return i

    def lift(self, x: "Node | float") -> int:
        """A step id for a node or a number.

        Parameters
        ----------
        x : Node | float
            A :class:`Node` of this graph, or a number, which becomes a constant.

        Returns
        -------
        int
            The step.

        Raises
        ------
        ValueError
            If ``x`` is a node of another graph.
        """
        if isinstance(x, Node):
            if x.graph is not self:
                raise ValueError("a node of another graph")
            return x.id
        return self.const(float(x))

    def value(self, i: int) -> float | None:
        """The value of a constant step.

        Parameters
        ----------
        i : int
            The step to look at.

        Returns
        -------
        float | None
            The constant, or None if the step is not one.
        """
        step = self.steps[i]
        return step[1] if step[0] == "const" else None

    def depends_on(self, i: int, name: str) -> bool:
        """Whether a step depends on an input, by structure.

        Parameters
        ----------
        i : int
            The step.
        name : str
            The input's name.

        Returns
        -------
        bool
            False also when the graph has no such input.
        """
        return name in self.inputs and bool(self._depends[i] & self._bit[self.inputs[name]])

    def input_names(self, i: int) -> list[str]:
        """The inputs a step depends on.

        Parameters
        ----------
        i : int
            The step.

        Returns
        -------
        list[str]
            Their names, in the order they were first seen.
        """
        return [n for n, k in self.inputs.items() if self._depends[i] & self._bit[k]]

    # ------------------------------------------------------------------ arithmetic

    add = arithmetic.add
    neg = arithmetic.neg
    sub = arithmetic.sub
    mul = arithmetic.mul
    div = arithmetic.div
    unary = arithmetic.unary
    binary = arithmetic.binary
    sqrt = arithmetic.sqrt
    power = arithmetic.power
    pow = arithmetic.pow
    atan2 = arithmetic.atan2
    select = arithmetic.select
    minimum = arithmetic.minimum
    maximum = arithmetic.maximum
    call = arithmetic.call
    quadrature = arithmetic.quadrature

    # ------------------------------------------------------------------ Python front end

    def var(self, name: str) -> "Node":
        """An input as a :class:`Node`.

        Parameters
        ----------
        name : str
            The input's name.

        Returns
        -------
        Node
            The node, recorded if the input is new.
        """
        return Node(self, self.input(name))

    def vars(self, names: str | Iterable[str]) -> "list[Node]":
        """Several inputs as :class:`Node` objects.

        Parameters
        ----------
        names : str | Iterable[str]
            A sequence of names, or one space-separated string.

        Returns
        -------
        list[Node]
            One node per name.
        """
        if isinstance(names, str):
            names = names.split()
        return [self.var(n) for n in names]

    def node(self, i: int) -> "Node":
        """A step as a :class:`Node`, to go on computing with it.

        Parameters
        ----------
        i : int
            The step.

        Returns
        -------
        Node
            The node.
        """
        return Node(self, int(i))

    def constant(self, value: float) -> "Node":
        """A constant as a :class:`Node`.

        Parameters
        ----------
        value : float
            The number.

        Returns
        -------
        Node
            The node.
        """
        return Node(self, self.const(value))

    # ------------------------------------------------------------------ structure

    def reachable(self, outputs: Iterable[int]) -> list[int]:
        """The operations that outputs need.

        Parameters
        ----------
        outputs : Iterable[int]
            Steps to compute.

        Returns
        -------
        list[int]
            The non-constant, non-input steps, in evaluation order.
        """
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
        """The number of operations that outputs need: the size of their program.

        Parameters
        ----------
        outputs : Iterable[int]
            Steps to compute.

        Returns
        -------
        int
            The count, with each shared step counted once.
        """
        return len(self.reachable(outputs))

    def structure(self, outputs: Sequence[int], wrt: Sequence[str]) -> npt.NDArray[np.bool_]:
        """Which outputs depend on which inputs. A derivative outside this pattern is zero.

        Parameters
        ----------
        outputs : Sequence[int]
            Steps, one per row.
        wrt : Sequence[str]
            Input names, one per column.

        Returns
        -------
        npt.NDArray[np.bool_]
            ``S[i, j]``, true where output ``i`` depends on input ``wrt[j]``.
        """
        out = np.zeros((len(outputs), len(wrt)), dtype=bool)
        for j, name in enumerate(wrt):
            if name not in self.inputs:
                continue
            bit = self._bit[self.inputs[name]]
            for i, o in enumerate(outputs):
                out[i, j] = bool(self._depends[o] & bit)
        return out

    # ------------------------------------------------------------------ derivatives

    diff = derivatives.diff
    jvp = derivatives.jvp
    directional = derivatives.directional
    vjp = derivatives.vjp
    gradient = derivatives.gradient
    jacobian = derivatives.jacobian

    # ------------------------------------------------------------------ evaluation

    substitute = evaluation.substitute
    evaluate = evaluation.evaluate

    # ------------------------------------------------------------------ SymPy

    def from_sympy(self, expr: "sp.Basic | float", symbols: "Mapping[sp.Basic | str, int] | None" = None,
                   handlers: "Mapping[type[sp.Basic], Handler] | None" = None) -> int:
        """Record a SymPy expression; each distinct subexpression is recorded once.

        Parameters
        ----------
        expr : sp.Basic | float
            The expression.
        symbols : Mapping[sp.Basic | str, int] | None, default None
            Steps that stand for symbols. Any other symbol becomes the input of its name.
        handlers : Mapping[type[sp.Basic], Handler] | None, default None
            For SymPy function classes this package does not know, ``handler(graph, arg_ids) -> id``.

        Returns
        -------
        int
            The expression's step.
        """
        from hybrid_variational_compiler import symbolic
        return symbolic.record(self, expr, symbols, handlers)

    def outlined(self, i: int, symbols: "Mapping[str, sp.Basic] | None" = None) -> "sp.Expr":
        """A SymPy expression standing for a step without writing it out.

        See :class:`~hybrid_variational_compiler.symbolic.Outlined`.

        Parameters
        ----------
        i : int
            The step.
        symbols : Mapping[str, sp.Basic] | None, default None
            What stands for each input name; by default the symbols they were recorded from.

        Returns
        -------
        sp.Expr
            The expression.
        """
        from hybrid_variational_compiler import symbolic
        return symbolic.outlined(self, i, symbols)

    def to_sympy(self, i: int, symbols: "Mapping[str, sp.Basic] | None" = None) -> "sp.Expr":
        """A step written out as a SymPy expression, for small steps and checks.

        Parameters
        ----------
        i : int
            The step.
        symbols : Mapping[str, sp.Basic] | None, default None
            What stands for each input name; by default the symbols they were recorded from.

        Returns
        -------
        sp.Expr
            The expression.
        """
        from hybrid_variational_compiler import symbolic
        return symbolic.written_out(self, i, symbols)
