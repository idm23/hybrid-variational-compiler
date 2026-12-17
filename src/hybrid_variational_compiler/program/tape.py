"""Where a program's steps are recorded, and what the modules around it need of them.

A :class:`Tape` keeps the steps, each one once, with the inputs it depends on. The
protocols say how much of a graph a function uses: :class:`Steps` to read steps,
:class:`Program` to run or print them, and :class:`Recorder` to record more.
:class:`~hybrid_variational_compiler.graph.Graph` is all three.
"""

from collections.abc import Iterable, Sequence
from typing import Protocol

from hybrid_variational_compiler.program.nodes import Extern
from hybrid_variational_compiler.program.operations import BinaryOp, UnaryOp
from hybrid_variational_compiler.program.steps import Step, operands


class Tape:
    """Steps in the order they were recorded, equal ones merged.

    The inputs a step depends on are a set of bits, one per input in the order they were
    first seen, so a question about many inputs is one integer operation.
    """

    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.inputs: dict[str, int] = {}     # name -> id
        #: Per step, the bits of the inputs it depends on.
        self.dependencies: list[int] = []
        #: Bits of the inputs that quadratures bind.
        self.bound = 0
        self._ids: dict[Step, int] = {}      # so equal steps are merged
        self._bits: dict[int, int] = {}      # input id -> bit

    def record(self, step: Step) -> int:
        """Record a step, or find the one equal to it.

        Parameters
        ----------
        step : Step
            The operation's name, then what it reads.

        Returns
        -------
        int
            Its id.
        """
        i = self._ids.get(step)
        if i is not None:
            return i
        i = len(self.steps)
        depends = 0
        if step[0] == "input":
            depends = self._bits[i] = 1 << len(self.inputs)
            self.inputs[step[1]] = i
        else:
            for a in operands(step):
                depends |= self.dependencies[a]
            if step[0] == "quad":                # the sum no longer depends on what it sums over
                depends &= ~self._bits[step[1]]
        self.steps.append(step)
        self._ids[step] = i
        self.dependencies.append(depends)
        return i

    def bits(self, names: Iterable[str]) -> int:
        """The inputs of these names, as one set of bits.

        Parameters
        ----------
        names : Iterable[str]
            The inputs' names; those the program does not have are left out.

        Returns
        -------
        int
            The bits, to compare with a step's dependencies.
        """
        out = 0
        for name in names:
            if name in self.inputs:
                out |= self._bits[self.inputs[name]]
        return out

    def bit(self, i: int) -> int:
        """The bit of one input.

        Parameters
        ----------
        i : int
            The input's step.

        Returns
        -------
        int
            Its bit.
        """
        return self._bits[i]

    def bind(self, i: int) -> int:
        """Mark an input as one that quadratures sum over.

        Parameters
        ----------
        i : int
            The input's step.

        Returns
        -------
        int
            Its bit.
        """
        self.bound |= self._bits[i]
        return self._bits[i]


class Steps(Protocol):
    """Steps to read, by id."""

    @property
    def steps(self) -> Sequence[Step]:
        """Every step, at its id."""
        ...


class Program(Steps, Protocol):
    """Steps to run or print: what each needs, and which inputs it depends on."""

    @property
    def tape(self) -> Tape:
        """Where the steps are recorded."""
        ...
    def reachable(self, outputs: Iterable[int]) -> list[int]:
        """The operations that outputs need, in evaluation order."""
        ...


class Recorder(Program, Protocol):
    """A program to record more steps on, through builders that fold and merge."""

    zero: int
    one: int

    def const(self, value: float) -> int:
        """Record a constant."""
        ...
    def input(self, name: str) -> int:
        """The input of a given name."""
        ...
    def value(self, i: int) -> float | None:
        """The value of a constant step, or None."""
        ...
    def add(self, a: int, b: int) -> int:
        """Record ``a + b``."""
        ...
    def neg(self, a: int) -> int:
        """Record ``-a``."""
        ...
    def sub(self, a: int, b: int) -> int:
        """Record ``a - b``."""
        ...
    def mul(self, a: int, b: int) -> int:
        """Record ``a * b``."""
        ...
    def div(self, a: int, b: int) -> int:
        """Record ``a / b``."""
        ...
    def unary(self, op: UnaryOp, a: int) -> int:
        """Record a unary operation."""
        ...
    def binary(self, op: BinaryOp, a: int, b: int) -> int:
        """Record a binary operation."""
        ...
    def sqrt(self, a: int) -> int:
        """Record the square root of ``a``."""
        ...
    def power(self, a: int, k: int) -> int:
        """Record ``a ** k`` for an integer ``k``."""
        ...
    def pow(self, a: int, b: int) -> int:
        """Record ``a ** b``."""
        ...
    def atan2(self, y: int, x: int) -> int:
        """Record the angle of the point ``(x, y)``."""
        ...
    def select(self, c: int, a: int, b: int) -> int:
        """Record ``a`` where ``c >= 0``, else ``b``."""
        ...
    def call(self, fn: Extern, args: Iterable[int]) -> int:
        """Record a call of an extern."""
        ...
