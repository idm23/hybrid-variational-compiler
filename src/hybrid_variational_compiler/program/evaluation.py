"""Running a graph on numbers, and recording it again with inputs replaced.

:func:`substitute` and :func:`evaluate` are bound as methods of
:class:`~hybrid_variational_compiler.graph.Graph`.
"""

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from hybrid_variational_compiler.program.arithmetic import record_quadrature
from hybrid_variational_compiler.program.operations import NUMPY, Numeric

if TYPE_CHECKING:
    from hybrid_variational_compiler.graph import Graph


def substitute(graph: "Graph", outputs: Iterable[int], mapping: Mapping[str, int]) -> list[int]:
    """Record ``outputs`` again with inputs replaced.

    The steps go through the builders again, so constants fold and
    equal steps merge with what is already on the graph.

    Parameters
    ----------
    graph : Graph
        The graph to record on.
    outputs : Iterable[int]
        Steps to rewrite.
    mapping : Mapping[str, int]
        What replaces each input, from input name to step.

    Returns
    -------
    list[int]
        The outputs' new steps.

    Raises
    ------
    ValueError
        If ``mapping`` replaces an input that a quadrature binds.
    """
    ids = [int(o) for o in outputs]
    replaced = {graph.inputs[n]: int(s) for n, s in mapping.items() if n in graph.inputs}
    bits = 0
    for i in replaced:
        bits |= graph._bit[i]
    if bits & graph._bound:
        raise ValueError("an input bound by a quadrature cannot be substituted")
    new = dict(replaced)

    def get(i: int) -> int:
        return new.get(i, i)

    for k in graph.reachable(ids):
        if not graph._depends[k] & bits:
            continue
        step = graph.steps[k]
        if step[0] == "input" or step[0] == "const":
            continue
        if step[0] == "call":
            new[k] = graph.call(step[1], [get(a) for a in step[2]])
        elif step[0] == "quad":
            new[k] = record_quadrature(graph, get(step[4]), *step[1:4])
        elif step[0] == "select":
            new[k] = graph.select(get(step[1]), get(step[2]), get(step[3]))
        elif len(step) == 3:
            new[k] = graph.binary(step[0], get(step[1]), get(step[2]))
        else:
            new[k] = graph.unary(step[0], get(step[1]))
    return [get(o) for o in ids]


def evaluate(graph: "Graph", outputs: Iterable[int], values: Mapping[str, Numeric]) -> list[Numeric]:
    """The values of ``outputs`` at given inputs.

    Parameters
    ----------
    graph : Graph
        The graph to run.
    outputs : Iterable[int]
        Steps to evaluate.
    values : Mapping[str, Numeric]
        Numbers or arrays by input name. Arrays broadcast, so one call evaluates many points.

    Returns
    -------
    list[Numeric]
        One value per output.
    """
    return evaluate_with(graph, outputs, values, {})


def evaluate_with(graph: "Graph", outputs: Iterable[int], values: Mapping[str, Numeric],
              known: Mapping[int, Numeric]) -> list[Numeric]:
    """Evaluate ``outputs`` when some steps are already known, as inside a quadrature's body.

    Parameters
    ----------
    graph : Graph
        The graph to run.
    outputs : Iterable[int]
        Steps to evaluate.
    values : Mapping[str, Numeric]
        Numbers or arrays by input name.
    known : Mapping[int, Numeric]
        Values already computed, by step.

    Returns
    -------
    list[Numeric]
        One value per output.
    """
    ids = [int(i) for i in outputs]
    v = dict(known)
    unbound = 0                 # bound inputs without a value: their steps wait
    for name, i in graph.inputs.items():
        if graph._bit[i] & graph._bound and name not in values:
            unbound |= graph._bit[i]

    def get(i: int) -> Numeric:
        step = graph.steps[i]
        if step[0] == "const":
            return step[1]
        if step[0] == "input":
            return values[step[1]]
        return v[i]

    with np.errstate(all="ignore"):
        for k in graph.reachable(ids):
            if k in v or graph._depends[k] & unbound:
                continue
            step = graph.steps[k]
            if step[0] == "input" or step[0] == "const":
                continue
            if step[0] == "quad":
                _, var, nodes, weights, body = step
                var_step = graph.steps[var]
                name = var_step[1] if var_step[0] == "input" else ""
                total: Numeric = 0.0
                for x, w in zip(nodes, weights, strict=True):
                    total = total + w * evaluate_with(graph, [body], {**values, name: x}, v)[0]
                v[k] = total
            elif step[0] == "select":
                v[k] = np.where(np.asarray(get(step[1])) >= 0.0, get(step[2]), get(step[3]))
            elif step[0] == "call":
                v[k] = step[1].py(*[get(a) for a in step[2]])
            elif len(step) == 3:
                v[k] = NUMPY[step[0]](get(step[1]), get(step[2]))
            else:
                v[k] = NUMPY[step[0]](get(step[1]))
    return [get(i) for i in ids]
