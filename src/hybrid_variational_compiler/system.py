"""Hybrid systems: rates, mode flags, and events with guards, resets and mode rules.

A :class:`System` is ``x' = f(t, x, p, mode)`` on a :class:`~hybrid_variational_compiler.graph.Graph`:
named states ``x``, parameters ``p`` and mode flags (inputs that are 0 or 1, such
as which bound a bang-bang control sits on, whether a satellite is in shadow, or
whether a foot is in contact), and the rates as steps.

An :class:`Event` fires where its guard ``g(t, x, p, mode)`` crosses zero. It
may jump the state by a reset map ``x+ = R(t, x-, p, mode-)`` (an impact, an
impulsive maneuver), set one mode flag by the direction of the crossing, and
end the integration. Across it, the state transition matrix and the parameter
sensitivities jump by the saltation matrix:

    gdot = g_t + g_x F-                    (the guard's rate just before)
    c    = F+ - R_x F- - R_t
    Phi+ = R_x Phi- + c (g_x Phi-) / gdot
    Psi+ = R_x Psi- + R_p + c (g_x Psi- + g_p) / gdot

with ``F-`` and ``F+`` the rates just before and after. Without a reset map
(``R`` the identity) this is the jump of a switch between arcs.

:meth:`System.compile` turns a system into compiled kernels
(:mod:`~hybrid_variational_compiler.build`).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
import numpy.typing as npt
import sympy as sp

from hybrid_variational_compiler.graph import Graph, Node

if TYPE_CHECKING:
    from hybrid_variational_compiler.build import Kernels
    from hybrid_variational_compiler.symbolic import Handler

#: A step of a system's graph: its id, a :class:`Node`, or a number (a constant).
StepLike: TypeAlias = int | float | Node | np.integer | np.floating
#: What an event's guard or reset may be given as: a step, or (for
#: :meth:`System.from_sympy`) a SymPy expression.
Expression: TypeAlias = StepLike | sp.Basic


def _id(graph: Graph, x: Expression) -> int:
    if isinstance(x, Node):
        if x.graph is not graph:
            raise ValueError("a node of another graph")
        return x.id
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return graph.const(float(x))
    raise TypeError(f"expected a step id or a Node, not {type(x).__name__}")


@dataclass(frozen=True)
class ModeFlag:
    """The mode flag an event sets: flag ``index`` becomes 1 when the guard crosses in
    the direction ``on_when`` (-1: decreasing, +1: increasing), and 0 when it crosses
    the other way."""

    index: int
    on_when: int = -1


@dataclass
class Event:
    """Where ``guard`` crosses zero.

    ``reset`` is the state after the event (one step per state), or None to
    keep it. ``flag`` is the mode flag the event sets, or None to leave the mode
    alone. A ``terminal`` event ends the integration (after its reset).
    """

    guard: Expression
    reset: Sequence[Expression] | None = None
    flag: ModeFlag | None = None
    terminal: bool = False
    name: str | None = None


class System:
    """``x' = f(t, x, p, mode)`` with events; see the module.

    ``states``, ``params`` and ``modes`` are input names of ``graph``, ``time``
    the name of its time input, and ``rates`` one step (id or Node) per state.
    """

    def __init__(self, graph: Graph, states: Sequence[str], rates: Sequence[StepLike],
                 params: Sequence[str] = (), modes: Sequence[str] = (), events: Sequence[Event] = (),
                 time: str = "t", name: str = "system") -> None:
        g = self.graph = graph
        self.states = list(states)
        self.params = list(params)
        self.modes = list(modes)
        self.time = time
        self.name = name
        if len(rates) != len(self.states):
            raise ValueError(f"{len(rates)} rates for {len(self.states)} states")
        names = [self.time, *self.states, *self.params, *self.modes]
        if len(set(names)) != len(names):
            raise ValueError("time, state, parameter and mode names must differ")
        for n in names:
            g.input(n)
        self.rates = [_id(g, r) for r in rates]
        self.events: list[Event] = []
        for e in events:
            reset = None if e.reset is None else [_id(g, r) for r in e.reset]
            if reset is not None and len(reset) != len(self.states):
                raise ValueError(f"a reset map needs {len(self.states)} steps, not {len(reset)}")
            if e.flag is not None and not 0 <= e.flag.index < len(self.modes):
                raise ValueError(f"flag {e.flag.index} is not a mode flag")
            if e.flag is not None and e.flag.on_when not in (-1, 1):
                raise ValueError("on_when is -1 (decreasing) or +1 (increasing)")
            self.events.append(Event(_id(g, e.guard), reset, e.flag, bool(e.terminal), e.name))
        allowed = set(names)
        for i in [*self.rates, *self.guards(), *(r for k in range(len(self.events)) for r in self.resets(k))]:
            extra = set(g.input_names(i)) - allowed
            if extra:
                raise ValueError(f"steps depend on inputs that are not states, parameters, "
                                 f"modes or time: {sorted(extra)}")

    def __repr__(self) -> str:
        return (f"System(name={self.name!r}, states={self.states!r}, params={self.params!r}, "
                f"modes={self.modes!r}, events={len(self.events)})")

    @classmethod
    def from_sympy(cls, time: sp.Symbol, states: Sequence[sp.Symbol], rates: Sequence[sp.Basic],
                   params: Sequence[sp.Symbol] = (), modes: Sequence[sp.Symbol] = (),
                   events: Sequence[Event] = (), name: str = "system",
                   handlers: "Mapping[type[sp.Basic], Handler] | None" = None) -> "System":
        """A system from SymPy symbols and expressions.

        Parameters
        ----------
        time : sp.Symbol
            The time's symbol.
        states : Sequence[sp.Symbol]
            The states' symbols.
        rates : Sequence[sp.Basic]
            One rate per state.
        params : Sequence[sp.Symbol], default ()
            The parameters' symbols.
        modes : Sequence[sp.Symbol], default ()
            The mode flags' symbols.
        events : Sequence[Event], default ()
            Events, whose guards and resets may be SymPy expressions too.
        name : str, default 'system'
            The system's name, which the compiled kernels carry.
        handlers : Mapping[type[sp.Basic], Handler] | None, default None
            For SymPy function classes the package does not know (see :meth:`Graph.from_sympy`).

        Returns
        -------
        System
            The system, recorded on a graph of its own.
        """
        g = Graph()

        def rec(e: Expression) -> int:
            if isinstance(e, sp.Basic):
                return g.from_sympy(e, handlers=handlers)
            return _id(g, e)

        evs = []
        for e in events:
            evs.append(Event(rec(e.guard), None if e.reset is None else [rec(r) for r in e.reset],
                             e.flag, e.terminal, e.name))
        return cls(g, [s.name for s in states], [rec(r) for r in rates],
                   [s.name for s in params], [s.name for s in modes], evs, time.name, name)

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self.states)

    def guards(self) -> list[int]:
        """The events' guards, as steps.

        Returns
        -------
        list[int]
            One step per event.
        """
        return [_id(self.graph, e.guard) for e in self.events]

    def resets(self, k: int) -> list[int]:
        """Event ``k``'s reset map, the identity when it has none.

        Parameters
        ----------
        k : int
            The event's index.

        Returns
        -------
        list[int]
            One step per state.
        """
        e = self.events[k]
        if e.reset is not None:
            return [_id(self.graph, r) for r in e.reset]
        return [self.graph.inputs[s] for s in self.states]

    def stm_pattern(self) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """Which entries of the state transition matrix can be nonzero.

        Returns
        -------
        tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]
            ``(depends, reach)``, both ``n x n``: ``depends[i, k]`` when ``f_i`` involves ``x_k``, and ``reach[i, j]``
            when ``x_i`` can respond to its start ``x_j``, by the flow or by an event's jump. ``Phi`` holds nothing
            outside ``reach``.
        """
        g, n = self.graph, self.n_states
        depends = g.structure(self.rates, self.states)
        edges = depends | np.eye(n, dtype=bool)
        mode_rows = {}
        for m, flag in enumerate(self.modes):
            mode_rows[m] = g.structure(self.rates, [flag])[:, 0]
        guards = self.guards()
        for k, e in enumerate(self.events):
            # Phi+ = R_x Phi- + c (g_x Phi-) / gdot: R_x's pattern, and c's rows (where the
            # rates change across the event) times the guard's columns.
            reset = self.resets(k)
            edges |= g.structure(reset, self.states)
            changed = np.zeros(n, dtype=bool)
            if e.reset is not None:
                changed |= g.structure(reset, self.states).any(axis=1) | depends.any(axis=1)
            if e.flag is not None:
                changed |= mode_rows[e.flag.index]
            cols = g.structure([guards[k]], self.states)[0]
            edges[np.ix_(changed, cols)] = True
        reach = edges
        while True:
            wider = (reach.astype(int) @ reach.astype(int)) > 0
            if (wider == reach).all():
                return depends, reach
            reach = wider

    def compile(self, *, cache_dir: str | Path | None = None, force: bool = False,
                verbose: bool = False) -> "Kernels":
        """Generate, compile (or load from the cache) and return the :class:`Kernels`.

        Parameters
        ----------
        cache_dir : str | Path | None, default None
            Where to keep the build; by default the user's cache.
        force : bool, default False
            Compile even if the cache has this build.
        verbose : bool, default False
            Let the compiler's output through.

        Returns
        -------
        Kernels
            The loaded kernels.
        """
        from hybrid_variational_compiler.build import build
        return build(self, cache_dir=cache_dir, force=force, verbose=verbose)
