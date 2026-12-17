"""Graphs rewritten by equality saturation, for cheaper C.

A graph merges equal steps and folds constants as it records them, but it never
regroups arithmetic: ``a b + a c`` stays three operations, and two quotients by one
denominator stay two divisions. :class:`Rewriter` loads the steps some outputs need
into an e-graph (`egglog <https://github.com/egraphs-good/egglog>`_), applies
algebraic rewrites for a few rounds (commutativity, associativity, factoring,
negations, shared reciprocals), and extracts the cheapest program that computes
every output, by a cost per operation (:data:`COST`). The result is a new
:class:`~hybrid_variational_compiler.graph.Graph`; :func:`hybrid_variational_compiler.cgen.block`
prints it in place of the original when given a rewriter.

An e-graph grows several times over in each round, so a pass stops before a round
that would take it past ``growth`` times its starting size (or ``max_size``
e-nodes), and ``passes`` load each pass's result into a fresh e-graph: the passes
compound while every e-graph stays small. The rewrites are exact in real
arithmetic, and only reorder rounding: every result is evaluated against the
original at random inputs and kept only if the two agree to ``tolerance`` relative
to the outputs' scale.

On the six-joint arm's kernels (46 blocks, 528,000 steps) the default settings cut
the cost by 40%, and the arm's shooting Jacobian evaluates about 10% faster.

Requires the ``rewrite`` extra (``egglog``, Python 3.12 or later). Without it,
:func:`available` is false and every rewrite is :class:`Unchanged`.
"""

import importlib.metadata
import importlib.util
import logging
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np

from hybrid_variational_compiler.graph import Graph
from hybrid_variational_compiler.program.operations import BINARY, UNARY, BinaryOp, UnaryOp

if TYPE_CHECKING:
    from egglog import bindings

logger = logging.getLogger(__name__)
# egglog's own log echoes every command it runs at INFO.
for _name in ("egglog", "egglog_experimental"):
    logging.getLogger(_name).setLevel(logging.WARNING)

#: The cost of one step of each operation, in rough flops: what extraction minimizes.
COST: Mapping[str, int] = {
    "add": 1, "sub": 1, "mul": 1, "neg": 1, "div": 4, "select": 1, "abs": 1,
    "sqrt": 6, "sin": 20, "cos": 20, "tan": 25, "exp": 20, "log": 20, "asin": 30, "acos": 30,
    "atan": 30, "sinh": 25, "cosh": 25, "tanh": 25, "pow": 40, "atan2": 40,
}

_BINARY_NAME: Mapping[BinaryOp, str] = {op: op.capitalize() for op in BINARY}
_UNARY_NAME: Mapping[UnaryOp, str] = {op: "U" + op.capitalize() for op in UNARY}
_BINARY_OP: Mapping[str, BinaryOp] = {name: op for op, name in _BINARY_NAME.items()}
_UNARY_OP: Mapping[str, UnaryOp] = {name: op for op, name in _UNARY_NAME.items()}

#: A group of rewrites.
RuleGroup: TypeAlias = Literal["comm", "assoc", "neg", "factor", "factor_sub", "div", "const", "trig"]

#: The rewrites of each group, in egglog. ``(C x)`` is the constant ``x``.
RULES: Mapping[RuleGroup, str] = {
    "comm": """
(rewrite (Add a b) (Add b a) :ruleset alg)
(rewrite (Mul a b) (Mul b a) :ruleset alg)""",
    "assoc": """
(rewrite (Add (Add a b) c) (Add a (Add b c)) :ruleset alg)
(rewrite (Add a (Add b c)) (Add (Add a b) c) :ruleset alg)
(rewrite (Mul (Mul a b) c) (Mul a (Mul b c)) :ruleset alg)
(rewrite (Mul a (Mul b c)) (Mul (Mul a b) c) :ruleset alg)""",
    "neg": """
(rewrite (Sub a b) (Add a (UNeg b)) :ruleset alg)
(rewrite (Add a (UNeg b)) (Sub a b) :ruleset alg)
(rewrite (UNeg (UNeg a)) a :ruleset alg)
(rewrite (Mul (UNeg a) b) (UNeg (Mul a b)) :ruleset alg)
(rewrite (UNeg (Mul a b)) (Mul (UNeg a) b) :ruleset alg)
(rewrite (Add (UNeg a) (UNeg b)) (UNeg (Add a b)) :ruleset alg)
(rewrite (UNeg (Add a b)) (Add (UNeg a) (UNeg b)) :ruleset alg)""",
    "factor": """
(rewrite (Add (Mul a b) (Mul a c)) (Mul a (Add b c)) :ruleset alg)
(rewrite (Add (Mul a b) a) (Mul a (Add b (C 1.0))) :ruleset alg)""",
    "factor_sub": """
(rewrite (Sub (Mul a b) (Mul a c)) (Mul a (Sub b c)) :ruleset alg)
(rewrite (Sub (Mul a b) a) (Mul a (Sub b (C 1.0))) :ruleset alg)
(rewrite (Sub a (Mul a b)) (Mul a (Sub (C 1.0) b)) :ruleset alg)""",
    "div": """
(rewrite (Div a b) (Mul a (Div (C 1.0) b)) :ruleset alg)
(rewrite (Mul (Div (C 1.0) a) (Div (C 1.0) b)) (Div (C 1.0) (Mul a b)) :ruleset alg)
(rewrite (Mul (Div a b) c) (Div (Mul a c) b) :ruleset alg)""",
    "const": """
(rewrite (Add (C x) (C y)) (C (+ x y)) :ruleset alg)
(rewrite (Mul (C x) (C y)) (C (* x y)) :ruleset alg)
(rewrite (Sub (C x) (C y)) (C (- x y)) :ruleset alg)
(rewrite (UNeg (C x)) (C (neg x)) :ruleset alg)""",
    "trig": """
(rewrite (Add (Mul (USin x) (USin x)) (Mul (UCos x) (UCos x))) (C 1.0) :ruleset alg)
(rewrite (Sub (C 1.0) (Mul (USin x) (USin x))) (Mul (UCos x) (UCos x)) :ruleset alg)
(rewrite (Sub (C 1.0) (Mul (UCos x) (UCos x))) (Mul (USin x) (USin x)) :ruleset alg)""",
}


@dataclass(frozen=True)
class RewriteSettings:
    """What a :class:`Rewriter` does: the rule groups, the rounds of rewrites per pass,
    the passes, the e-graph's bounds (``growth`` times its starting size, and
    ``max_size`` e-nodes), the check's ``tolerance`` and whether divisions by one
    denominator share its reciprocal (:func:`share_reciprocals`).

    The default groups are the ones that paid on the arm's kernels. ``const`` (the
    graph already folds constants) and ``trig`` (its kernels never form ``sin^2 +
    cos^2``) cost e-nodes there for nothing. Sharing reciprocals saved 0.02% there
    and rounds ``a * (1/d)`` twice, which was enough to turn a jerk-limited move's
    barrier route (sensitive to its last bits) onto the active-set fallback: off.
    """

    rules: tuple[RuleGroup, ...] = ("comm", "assoc", "neg", "factor", "factor_sub", "div")
    rounds: int = 3
    passes: int = 4
    growth: int = 80
    max_size: int = 1_500_000
    tolerance: float = 1e-9
    share_reciprocals: bool = False

    def fingerprint(self) -> str:
        """Text that changes whenever the rewritten programs could: for build caches.
        Empty where egglog is missing, as nothing is rewritten then.

        Returns
        -------
        str
            The text, for build caches to hash.
        """
        if not available():
            return ""
        return f"{self!r} {COST!r} egglog {importlib.metadata.version('egglog')}"

    def program(self) -> str:
        """The e-graph's declarations and rules, in egglog.

        Returns
        -------
        str
            The program's text.
        """
        return "\n".join([
            "(datatype Num)",
            "(constructor V (String) Num :cost 0)",
            "(constructor C (f64) Num :cost 0)",
            "(constructor K (i64) Num :cost 0)",
            f"(constructor Sel (Num Num Num) Num :cost {COST['select']})",
            *[f"(constructor {name} (Num Num) Num :cost {COST[op]})" for op, name in _BINARY_NAME.items()],
            *[f"(constructor {name} (Num) Num :cost {COST[op]})" for op, name in _UNARY_NAME.items()],
            "(datatype Root)",
            "(constructor Nil () Root :cost 0)",
            "(constructor Cons (Num Root) Root :cost 0)",
            "(ruleset alg)",
            *[RULES[group] for group in self.rules],
        ])


@dataclass(frozen=True)
class PassReport:
    """One pass: steps and cost before and after, the e-graph's size after each round,
    and its seconds."""

    steps_before: int
    steps_after: int
    cost_before: int
    cost_after: int
    sizes: tuple[int, ...]
    seconds: float


@dataclass(frozen=True)
class Rewritten:
    """A cheaper graph computing the same outputs: ``outputs`` maps each output's step
    in the original graph to its step in ``graph``."""

    graph: Graph
    outputs: Mapping[int, int]
    passes: tuple[PassReport, ...]
    error: float

    @property
    def cost_before(self) -> int:
        """Cost of the program the first pass was given."""
        return self.passes[0].cost_before

    @property
    def cost_after(self) -> int:
        """Cost of the program the last pass found."""
        return self.passes[-1].cost_after


@dataclass(frozen=True)
class Unchanged:
    """No rewrite: the original graph stands. ``reason`` says why."""

    reason: str
    passes: tuple[PassReport, ...] = ()


RewriteResult: TypeAlias = Rewritten | Unchanged


def available() -> bool:
    """Whether egglog is installed, so that graphs can be rewritten.

    Returns
    -------
    bool
        False where the optional dependency is missing.
    """
    return importlib.util.find_spec("egglog") is not None


def cost(graph: Graph, outputs: Iterable[int]) -> int:
    """The cost (:data:`COST`) of the steps ``outputs`` need, each counted once.

    Parameters
    ----------
    graph : Graph
        The graph the outputs are on.
    outputs : Iterable[int]
        Steps to price.

    Returns
    -------
    int
        The total cost.
    """
    return sum(COST.get(graph.steps[k][0], 0) for k in graph.reachable(outputs))


@dataclass
class Rewriter:
    """Rewrites graphs with one :class:`RewriteSettings`, and remembers each result: a
    program printed twice (one kernel in two functions) is rewritten once."""

    settings: RewriteSettings = field(default_factory=RewriteSettings)
    #: ``(id(graph), outputs) -> (graph, result)``, the graph kept so its id is not reused.
    done: dict[tuple[int, tuple[int, ...]], tuple[Graph, RewriteResult]] = field(default_factory=dict)

    def __call__(self, graph: Graph, outputs: Iterable[int]) -> RewriteResult:
        """``outputs`` of ``graph``, rewritten (or why not)."""
        wanted = tuple(sorted({int(o) for o in outputs}))
        key = (id(graph), wanted)     # a graph only grows: its id and outputs name one program
        if key not in self.done:
            result = rewrite(graph, wanted, self.settings)
            self.done[key] = (graph, result)
            if isinstance(result, Rewritten):
                logger.debug("rewrote %d outputs: cost %d -> %d in %d passes, %.2f s, error %.1e",
                             len(wanted), result.cost_before, result.cost_after, len(result.passes),
                             sum(p.seconds for p in result.passes), result.error)
            else:
                logger.debug("kept %d outputs: %s", len(wanted), result.reason)
        return self.done[key][1]


def rewrite(graph: Graph, outputs: Iterable[int], settings: RewriteSettings) -> RewriteResult:
    """Look for a cheaper program for the outputs.

    Parameters
    ----------
    graph : Graph
        The graph the outputs are on.
    outputs : Iterable[int]
        Steps to compute.
    settings : RewriteSettings
        Rules, limits and number of passes.

    Returns
    -------
    RewriteResult
        A new graph that computes the outputs, or why there is none.
    """
    wanted = sorted({int(o) for o in outputs})
    ops = [o for o in wanted if graph.steps[o][0] not in ("input", "const")]
    if not available():
        return Unchanged("egglog is not installed")
    if not ops:
        return Unchanged("no operations")
    if any(graph.steps[k][0] in ("call", "quad") for k in graph.reachable(ops)):
        return Unchanged("calls or quadratures, which the rewrites do not see into")
    reports: list[PassReport] = []
    g, outs = graph, ops
    for _ in range(settings.passes):
        new, news, report = _pass(g, outs, settings)
        reports.append(report)
        if report.cost_after >= report.cost_before:
            break
        g, outs = new, news
    if settings.share_reciprocals:
        shared, shared_outs = share_reciprocals(g, outs)
        if cost(shared, shared_outs) < cost(g, outs):
            g, outs = shared, shared_outs
    if g is graph:
        return Unchanged("no cheaper program", tuple(reports))
    error = _difference(graph, ops, g, outs)
    if not error <= settings.tolerance:
        return Unchanged(f"the rewritten program differs by {error:.1e}", tuple(reports))
    mapping = dict(zip(ops, outs, strict=True))
    for o in wanted:
        if o not in mapping:
            mapping[o] = _leaf(g, graph, o)
    return Rewritten(g, mapping, tuple(reports), error)


def share_reciprocals(graph: Graph, outputs: Sequence[int]) -> tuple[Graph, list[int]]:
    """``outputs`` of ``graph`` with one reciprocal per denominator divided by more than
    once: ``a / d`` and ``b / d`` become ``a r`` and ``b r`` with ``r = 1 / d``.

    Extraction from an e-graph cannot find this: it prices each output's program as
    if nothing were shared, so ``a (1 / d)`` costs a division and a product, more
    than ``a / d``, however many outputs divide by ``d``.

    Parameters
    ----------
    graph : Graph
        The graph the outputs are on.
    outputs : Sequence[int]
        Steps to compute.

    Returns
    -------
    tuple[Graph, list[int]]
        The new graph and the outputs' steps on it.
    """
    order = graph.reachable(outputs)
    divisions: dict[int, int] = {}
    for k in order:
        step = graph.steps[k]
        if step[0] == "div" and graph.value(step[1]) != 1.0:
            divisions[step[2]] = divisions.get(step[2], 0) + 1
    g = Graph()
    for name in graph.inputs:
        g.input(name)
    made: dict[int, int] = {}

    def get(i: int) -> int:
        if i not in made:
            made[i] = _leaf(g, graph, i)
        return made[i]

    for k in order:
        step = graph.steps[k]
        if step[0] == "div" and divisions.get(step[2], 0) > 1 and graph.value(step[1]) != 1.0:
            made[k] = g.mul(get(step[1]), g.div(g.one, get(step[2])))
        elif step[0] == "select":
            made[k] = g.select(get(step[1]), get(step[2]), get(step[3]))
        elif step[0] == "input" or step[0] == "const":
            get(k)
        elif step[0] == "call" or step[0] == "quad":
            raise ValueError("calls and quadratures are not rewritten")
        elif len(step) == 3:
            made[k] = g.binary(step[0], get(step[1]), get(step[2]))
        else:
            made[k] = g.unary(step[0], get(step[1]))
    return g, [get(o) for o in outputs]


def _leaf(new: Graph, old: Graph, i: int) -> int:
    step = old.steps[i]
    if step[0] == "input":
        return new.input(step[1])
    if step[0] == "const":
        return new.const(step[1])
    raise ValueError(f"step {i} is an operation, not an input or a constant")


def _literal(value: float) -> str:
    text = repr(float(value))
    return text if any(ch in text for ch in ".en") else text + ".0"


def _program(graph: Graph, order: Sequence[int], outputs: Sequence[int], odd: dict[float, int]) -> str:
    """``outputs`` of ``graph`` as egglog bindings, with ``$root`` the list of them.
    Constants that are not finite go in ``odd``, by index."""

    def ref(i: int) -> str:
        step = graph.steps[i]
        if step[0] == "input":
            return f'(V "{step[1]}")'
        if step[0] == "const":
            value = step[1]
            return f"(C {_literal(value)})" if math.isfinite(value) else f"(K {odd.setdefault(value, len(odd))})"
        return f"$s{i}"

    lines = []
    for k in order:
        step = graph.steps[k]
        if step[0] == "input" or step[0] == "const" or step[0] == "call" or step[0] == "quad":
            continue
        if step[0] == "select":
            text = f"(Sel {ref(step[1])} {ref(step[2])} {ref(step[3])})"
        elif len(step) == 3:
            text = f"({_BINARY_NAME[step[0]]} {ref(step[1])} {ref(step[2])})"
        else:
            text = f"({_UNARY_NAME[step[0]]} {ref(step[1])})"
        lines.append(f"(let $s{k} {text})")
    root = "(Nil)"
    for o in reversed(outputs):
        root = f"(Cons {ref(o)} {root})"
    lines.append(f"(let $root {root})")
    return "\n".join(lines)


def _size(egraph: "bindings.EGraph") -> int:
    """The number of e-nodes."""
    from egglog import bindings

    out = egraph.parse_and_run_program("(print-size)")
    return sum(n for o in out if isinstance(o, bindings.PrintAllFunctionsSize) for _, n in o.sizes)


def _extract(egraph: "bindings.EGraph") -> "bindings.ExtractBest":
    """The cheapest term of ``$root``, by tree extraction: the cheapest node of each
    e-class, its children's costs summed as if unshared. The termdag still shares
    every e-class it chooses. (egglog's greedy DAG extractor takes memory that grows
    with the square of the e-graph.)

    The command is built, not parsed. The text ``(extract $root 0)`` parses to
    egglog-experimental's extract, which prints the term it finds as a tree: a
    shared term only a few thousand steps long can be ``10**15`` steps as a tree,
    and printing it ran out of memory (the full-force raise's zonal-mean target,
    1,851 steps with 776 selects). egglog's own extract finds the same term without
    printing it."""
    from egglog import bindings

    span = bindings.PanicSpan()
    root = bindings.Var(span, "$root")
    out = egraph.run_program(bindings.Extract(span, root, bindings.Lit(span, bindings.Int(0))))
    return next(o for o in out if isinstance(o, bindings.ExtractBest))


def _pass(graph: Graph, outputs: Sequence[int], settings: RewriteSettings) -> tuple[Graph, list[int], PassReport]:
    """One pass: ``outputs`` of ``graph`` through a fresh e-graph."""
    from egglog import bindings

    t0 = time.perf_counter()
    order = graph.reachable(outputs)
    odd: dict[float, int] = {}
    egraph = bindings.EGraph()
    egraph.parse_and_run_program(settings.program() + "\n" + _program(graph, order, outputs, odd))
    sizes = [_size(egraph)]
    limit = min(settings.max_size, settings.growth * sizes[0])
    for _ in range(settings.rounds):
        # A round multiplies the e-graph by about 3, more as it fills: stop before the
        # one that would pass the limit.
        ratio = sizes[-1] / sizes[-2] if len(sizes) > 1 else 3.0
        if sizes[-1] * max(1.5 * ratio, 4.0) > limit:
            break
        egraph.parse_and_run_program("(run alg 1)")
        sizes.append(_size(egraph))
    best = _extract(egraph)
    constants = [0.0] * len(odd)
    for value, i in odd.items():
        constants[i] = value
    new, news = _rebuild(best.termdag, best.term, list(graph.inputs), constants)
    report = PassReport(len(order), len(new.reachable(news)), cost(graph, outputs), cost(new, news),
                        tuple(sizes), time.perf_counter() - t0)
    return new, news, report


def _rebuild(
    dag: "bindings.TermDag", root: int, inputs: Sequence[str], odd: Sequence[float],
) -> tuple[Graph, list[int]]:
    """The extracted list of outputs as a new graph (with ``inputs`` first, in order),
    and the outputs' steps in it."""
    from egglog import bindings

    g = Graph()
    for name in inputs:
        g.input(name)
    made: dict[int, int] = {}
    stack = [root]
    while stack:                       # post-order over the term DAG, without recursion
        t = stack[-1]
        if t in made:
            stack.pop()
            continue
        node = dag.get(t)
        if not isinstance(node, bindings.TermApp):
            raise TypeError(f"a bare literal or variable in the extracted program: {node}")
        if node.name in ("V", "C", "K"):
            made[t] = _atom(g, dag, node, odd)
            stack.pop()
            continue
        todo = [a for a in node.args if a not in made]
        if todo:
            stack.extend(todo)
            continue
        stack.pop()
        args = [made[a] for a in node.args]
        if node.name in ("Nil", "Cons"):
            made[t] = -1
        elif node.name == "Sel":
            made[t] = g.select(args[0], args[1], args[2])
        elif node.name in _BINARY_OP:
            made[t] = g.binary(_BINARY_OP[node.name], args[0], args[1])
        else:
            made[t] = g.unary(_UNARY_OP[node.name], args[0])
    outs = []
    t = root
    while True:
        node = dag.get(t)
        if not isinstance(node, bindings.TermApp):
            raise TypeError(f"the list of outputs ends in {node}")
        if node.name == "Nil":
            return g, outs
        outs.append(made[node.args[0]])
        t = node.args[1]


def _atom(g: Graph, dag: "bindings.TermDag", node: "bindings.TermApp", odd: Sequence[float]) -> int:
    """The step of an input ``(V name)``, a constant ``(C x)`` or an odd constant ``(K i)``."""
    from egglog import bindings

    lit = dag.get(node.args[0])
    if not isinstance(lit, bindings.TermLit):
        raise TypeError(f"{node.name} of {lit}")
    value = lit.value
    if isinstance(value, bindings.String):
        return g.input(value.value)
    if isinstance(value, bindings.Float):
        return g.const(value.value)
    if isinstance(value, bindings.Int):
        return g.const(odd[value.value])
    raise TypeError(f"{node.name} of {value}")


def _difference(old: Graph, olds: Sequence[int], new: Graph, news: Sequence[int]) -> float:
    """The largest difference of the outputs at random inputs (of both signs, and
    positive, where square roots and logarithms are defined), relative to the outputs'
    common scale: an output that is zero up to rounding differs between two programs by
    more than its own size. Infinite if one is finite where the other is not."""
    rng = np.random.default_rng(0)
    values = {name: np.concatenate([rng.uniform(-1.5, 1.5, 32), rng.uniform(0.5, 2.0, 32)])
              for name in old.inputs}
    a = [np.broadcast_to(np.asarray(x, dtype=float), (64,)) for x in old.evaluate(olds, values)]
    b = [np.broadcast_to(np.asarray(y, dtype=float), (64,)) for y in new.evaluate(news, values)]
    finite = [x[np.isfinite(x)] for x in a]
    scale = max((float(np.abs(x).max()) for x in finite if x.size), default=1.0)
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        if (np.isfinite(x) != np.isfinite(y)).any():
            return math.inf
        ok = np.isfinite(x)
        if ok.any():
            worst = max(worst, float(np.abs(x[ok] - y[ok]).max()) / max(scale, 1e-300))
    return worst
