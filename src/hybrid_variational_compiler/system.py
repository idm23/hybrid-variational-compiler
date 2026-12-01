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

from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from hybrid_variational_compiler.graph import Graph, Node


def _id(graph, x):
    if isinstance(x, Node):
        if x.graph is not graph:
            raise ValueError("a node of another graph")
        return x.id
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return graph.const(float(x))
    raise TypeError(f"expected a step id or a Node, not {type(x).__name__}")


@dataclass
class Event:
    """Where ``guard`` crosses zero.

    ``reset`` is the state after the event (one step per state), or None to
    keep it. ``flag`` is the index of the mode flag the event sets: to 1 when the
    guard crosses in the direction ``on_when`` (-1: decreasing, +1: increasing)
    and to 0 when it crosses the other way; None leaves the mode alone. A
    ``terminal`` event ends the integration (after its reset).
    """

    guard: object
    reset: object = None
    flag: int = None
    on_when: int = -1
    terminal: bool = False
    name: str = None


@dataclass
class System:
    """``x' = f(t, x, p, mode)`` with events; see the module.

    ``states``, ``params`` and ``modes`` are input names of ``graph``, ``time``
    the name of its time input, and ``rates`` one step (id or Node) per state.
    """

    graph: Graph
    states: list
    rates: list
    params: list = field(default_factory=list)
    modes: list = field(default_factory=list)
    events: list = field(default_factory=list)
    time: str = "t"
    name: str = "system"

    def __post_init__(self):
        g = self.graph
        self.states = list(self.states)
        self.params = list(self.params)
        self.modes = list(self.modes)
        if len(self.rates) != len(self.states):
            raise ValueError(f"{len(self.rates)} rates for {len(self.states)} states")
        names = [self.time, *self.states, *self.params, *self.modes]
        if len(set(names)) != len(names):
            raise ValueError("time, state, parameter and mode names must differ")
        for n in names:
            g.input(n)
        self.rates = [_id(g, r) for r in self.rates]
        events = []
        for e in self.events:
            reset = None if e.reset is None else [_id(g, r) for r in e.reset]
            if reset is not None and len(reset) != len(self.states):
                raise ValueError(f"a reset map needs {len(self.states)} steps, not {len(reset)}")
            if e.flag is not None and not 0 <= e.flag < len(self.modes):
                raise ValueError(f"flag {e.flag} is not a mode flag")
            if e.on_when not in (-1, 1):
                raise ValueError("on_when is -1 (decreasing) or +1 (increasing)")
            events.append(Event(_id(g, e.guard), reset, e.flag, e.on_when, bool(e.terminal),
                                e.name))
        self.events = events
        allowed = set(names)
        for i in [*self.rates, *(e.guard for e in self.events),
                  *(r for e in self.events for r in (e.reset or ()))]:
            extra = set(g.input_names(i)) - allowed
            if extra:
                raise ValueError(f"steps depend on inputs that are not states, parameters, "
                                 f"modes or time: {sorted(extra)}")

    @classmethod
    def from_sympy(cls, time, states, rates, params=(), modes=(), events=(), name="system",
                   handlers=None):
        """A system from SymPy symbols and expressions; an event's ``guard`` and
        ``reset`` may be SymPy expressions too."""
        g = Graph()
        rec = lambda e: g.from_sympy(e, handlers=handlers)
        evs = []
        for e in events:
            evs.append(Event(rec(e.guard), None if e.reset is None else [rec(r) for r in e.reset],
                             e.flag, e.on_when, e.terminal, e.name))
        return cls(g, [s.name for s in states], [rec(r) for r in rates],
                   [s.name for s in params], [s.name for s in modes], evs, time.name, name)

    @property
    def n_states(self):
        return len(self.states)

    def resets(self, k):
        """Event ``k``'s reset map, the identity when it has none."""
        e = self.events[k]
        if e.reset is not None:
            return e.reset
        return [self.graph.inputs[s] for s in self.states]

    def stm_pattern(self):
        """``(depends, reach)``, both ``n x n``: ``depends[i, k]`` when ``f_i`` involves
        ``x_k``, and ``reach[i, j]`` when ``x_i`` can respond to its start ``x_j``, by the
        flow or by an event's jump. ``Phi`` holds nothing outside ``reach``."""
        g, n = self.graph, self.n_states
        depends = g.structure(self.rates, self.states)
        edges = depends | np.eye(n, dtype=bool)
        mode_rows = {}
        for m, flag in enumerate(self.modes):
            mode_rows[m] = g.structure(self.rates, [flag])[:, 0]
        for k, e in enumerate(self.events):
            # Phi+ = R_x Phi- + c (g_x Phi-) / gdot: R_x's pattern, and c's rows (where the
            # rates change across the event) times the guard's columns.
            R = self.resets(k)
            edges |= g.structure(R, self.states)
            changed = np.zeros(n, dtype=bool)
            if e.reset is not None:
                changed |= g.structure(R, self.states).any(axis=1) | depends.any(axis=1)
            if e.flag is not None:
                changed |= mode_rows[e.flag]
            cols = g.structure([e.guard], self.states)[0]
            edges[np.ix_(changed, cols)] = True
        reach = edges
        while True:
            wider = (reach.astype(int) @ reach.astype(int)) > 0
            if (wider == reach).all():
                return depends, reach
            reach = wider

    def compile(self, *, cache_dir=None, force=False, verbose=False):
        """Generate, compile (or load from the cache) and return the :class:`Kernels`."""
        from hybrid_variational_compiler.build import build
        return build(self, cache_dir=cache_dir, force=force, verbose=verbose)
