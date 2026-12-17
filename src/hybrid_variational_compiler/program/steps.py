"""The steps a graph holds: an operation's name, then what it reads."""

from typing import TYPE_CHECKING, Literal, TypeAlias

from hybrid_variational_compiler.program.nodes import Extern
from hybrid_variational_compiler.program.operations import BinaryOp, UnaryOp

if TYPE_CHECKING:
    from hybrid_variational_compiler.program.tape import Steps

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
    """The steps a step reads.

    Parameters
    ----------
    step : Step
        The step to look into.

    Returns
    -------
    tuple[int, ...]
        The step ids, in the order the operation takes them.
    """
    if step[0] == "const" or step[0] == "input":
        return ()
    if step[0] == "call":
        return step[2]
    if step[0] == "quad":
        return (step[4],)
    return step[1:]


def quadrature_step(graph: "Steps", k: int) -> QuadStep:
    """A step known to be a quadrature, with its fields typed as one.

    Parameters
    ----------
    graph : Steps
        The graph the step is on.
    k : int
        The quadrature's step.

    Returns
    -------
    QuadStep
        The step.

    Raises
    ------
    ValueError
        If step ``k`` is not a quadrature.
    """
    step = graph.steps[k]
    if step[0] != "quad":
        raise ValueError(f"step {k} is not a quadrature")
    return step
