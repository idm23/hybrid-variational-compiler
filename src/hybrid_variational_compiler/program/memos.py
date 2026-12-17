"""What a graph remembers of earlier work, so that asking again costs nothing."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sympy as sp

    from hybrid_variational_compiler.symbolic import Outlined


@dataclass
class DerivativeMemo:
    """Derivatives already recorded."""

    #: Per input, each step's derivative with respect to it.
    along: dict[int, dict[int, int]] = field(default_factory=dict)
    #: Per call of an extern, its partial derivatives.
    partials: dict[int, list[int]] = field(default_factory=dict)


@dataclass
class SympyMemo:
    """What has passed between a graph and SymPy."""

    #: Per SymPy node recorded, its step.
    steps: "dict[sp.Basic, int]" = field(default_factory=dict)
    #: This graph's own class of outlined steps (made when the first is).
    outlined: "type[Outlined] | None" = None
