"""What a compiled system's ``propagate`` returns: a success or a failure.

Narrow a :data:`PropagationResult` with ``isinstance`` or ``match`` before reading the
fields only one side has. A failure keeps the state it reached and the events before it.
"""

from dataclasses import dataclass
from enum import IntEnum
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.intp]


class Stop(IntEnum):
    """How a successful propagation ended. The values are the module's ``STATUS_*``."""

    #: It reached ``t1``.
    FINISHED = 0
    #: A terminal event ended it.
    TERMINAL = 1

    @property
    def message(self) -> str:
        """What ended the integration, in words."""
        return _STOP_MESSAGES[self]


class FailureReason(IntEnum):
    """Why a propagation failed. The values are the module's ``STATUS_*``."""

    #: The step size fell below the spacing between floating-point numbers.
    STEP_TOO_SMALL = -1
    #: More than ``max_events`` events.
    EVENT_LIMIT = -2
    #: Zeno behaviour: events closer together than the integrator allows.
    ZENO = -3
    #: The saltation jump of the state transition matrix is undefined at an event: the
    #: guard crossed tangentially.
    JUMP_FAILED = -10

    @property
    def message(self) -> str:
        """What went wrong, in words."""
        return _FAILURE_MESSAGES[self]


_STOP_MESSAGES = {
    Stop.FINISHED: "The propagation reached the end time.",
    Stop.TERMINAL: "A terminal event ended the propagation.",
}
_FAILURE_MESSAGES = {
    FailureReason.STEP_TOO_SMALL: "Required step size is less than spacing between numbers.",
    FailureReason.EVENT_LIMIT: "Event limit reached: more than `max_events` events.",
    FailureReason.ZENO: "Zeno behaviour: events closer together than the integrator allows.",
    FailureReason.JUMP_FAILED: "The saltation jump is undefined at a tangential guard crossing.",
}


@dataclass(frozen=True, eq=False)
class Variations:
    """The derivatives of the final state, as asked for (``stm`` or ``sensitivities``)."""

    #: ``dx(t)/dx0``, NX x NX.
    Phi: FloatArray
    #: ``dx(t)/dp``, NX x NP, with ``sensitivities=True``; None without.
    Psi: FloatArray | None


@dataclass(frozen=True, eq=False)
class PropagationSuccess:
    """A propagation that reached ``t1`` or a terminal event."""

    #: The final time.
    t: float
    #: The final state.
    x: FloatArray
    #: The final mode flags.
    mode: FloatArray
    #: When each event happened, in order.
    event_t: FloatArray
    #: Which event it was.
    event_k: IntArray
    nfev: int
    stop: Stop
    #: With ``stm`` or ``sensitivities``; None without.
    variations: Variations | None

    @property
    def message(self) -> str:
        """What ended the integration, in words."""
        return self.stop.message


@dataclass(frozen=True, eq=False)
class PropagationFailure:
    """A propagation that stopped early, with the state it reached."""

    reason: FailureReason
    t: float
    x: FloatArray
    mode: FloatArray
    event_t: FloatArray
    event_k: IntArray
    nfev: int

    @property
    def message(self) -> str:
        """What went wrong, in words."""
        return self.reason.message


PropagationResult: TypeAlias = PropagationSuccess | PropagationFailure
