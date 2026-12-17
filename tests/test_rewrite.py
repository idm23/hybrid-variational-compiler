"""Graphs rewritten by equality saturation: cheaper, and the same values."""

import numpy as np
import pytest

import hybrid_variational_compiler as hvc
from hybrid_variational_compiler import Extern, Graph
from hybrid_variational_compiler.rewrite import (
    Rewriter,
    RewriteSettings,
    Rewritten,
    Unchanged,
    available,
    cost,
    rewrite,
)

needs_egglog = pytest.mark.skipif(not available(), reason="egglog is not installed (Python 3.12 or later)")


def values(g: Graph, n: int = 16) -> dict[str, np.ndarray]:
    """Random values for the graph's inputs, ``n`` of each."""
    rng = np.random.default_rng(1)
    return {name: rng.uniform(0.2, 2.0, n) for name in g.inputs}


@needs_egglog
def test_factoring_is_cheaper_and_equal() -> None:
    """Factoring out a common term lowers the cost and keeps the values."""
    g = Graph()
    a, b, c, d = g.vars("a b c d")
    outs = [a * b + a * c - a * d, hvc.sin(a) * b + hvc.sin(a) * c]
    ids = [o.id for o in outs]
    result = rewrite(g, ids, RewriteSettings())
    assert isinstance(result, Rewritten)
    new_ids = [result.outputs[i] for i in ids]
    assert cost(result.graph, new_ids) < cost(g, ids)
    assert result.cost_after == cost(result.graph, new_ids)
    v = values(g)
    for x, y in zip(g.evaluate(ids, v), result.graph.evaluate(new_ids, v), strict=True):
        assert np.allclose(x, y, rtol=1e-14)


@needs_egglog
def test_one_division_for_one_denominator() -> None:
    """Terms over one denominator end up sharing a single division."""
    g = Graph()
    x, y, z, d = g.vars("x y z d")
    ids = [(x / d + y / d - z / d).id]
    result = rewrite(g, ids, RewriteSettings())
    assert isinstance(result, Rewritten)
    steps = [result.graph.steps[k][0] for k in result.graph.reachable(result.outputs.values())]
    assert steps.count("div") == 1


@needs_egglog
def test_separate_outputs_can_share_one_reciprocal() -> None:
    """Off by default: ``a * (1/d)`` is rounded twice where ``a / d`` is rounded once."""
    g = Graph()
    x, y, d = g.vars("x y d")
    ids = [(x / d + y).id, (y / d * x).id]
    result = rewrite(g, ids, RewriteSettings(share_reciprocals=True))
    assert isinstance(result, Rewritten)
    steps = [result.graph.steps[k][0] for k in result.graph.reachable(result.outputs.values())]
    assert steps.count("div") == 1


@needs_egglog
def test_outputs_that_are_inputs_or_constants_map_to_the_new_graph() -> None:
    """Outputs with nothing to compute are carried over as they are."""
    g = Graph()
    a, b, c = g.vars("a b c")
    ids = [(a * b + a * c).id, a.id, g.const(2.5)]
    result = rewrite(g, ids, RewriteSettings())
    assert isinstance(result, Rewritten)
    assert result.graph.steps[result.outputs[a.id]] == ("input", "a")
    assert result.graph.steps[result.outputs[ids[2]]] == ("const", 2.5)


@needs_egglog
def test_calls_are_left_alone() -> None:
    """Programs that call externs are not rewritten."""
    twice = Extern("twice", 1, lambda u: 2 * u, lambda g, args: [g.const(2.0)],
                   c_source="static double twice(double u) { return 2 * u; }")
    g = Graph()
    a, b = g.vars("a b")
    out = twice(a * b + a * a)
    assert isinstance(rewrite(g, [out.id], RewriteSettings()), Unchanged)


@needs_egglog
def test_nothing_to_rewrite() -> None:
    """A program with no cheaper form comes back unchanged, with the reason."""
    g = Graph()
    a, b = g.vars("a b")
    assert isinstance(rewrite(g, [a.id], RewriteSettings()), Unchanged)
    result = rewrite(g, [(a * b).id], RewriteSettings())
    assert isinstance(result, Unchanged)
    assert result.reason == "no cheaper program"


@needs_egglog
def test_a_deeply_shared_program_is_extracted_without_unsharing() -> None:
    """Each maximum reads its operand twice: 60 steps of it are a tree of about 4**60
    steps. The extracted term was once printed as that tree, which ran out of memory."""
    g = Graph()
    a, b, c = g.vars("a b c")
    m = a
    for _ in range(60):
        m = hvc.maximum(m * b + m * c, a)
    ids = [m.id]
    result = rewrite(g, ids, RewriteSettings())
    assert isinstance(result, Rewritten)
    new_ids = [result.outputs[i] for i in ids]
    assert cost(result.graph, new_ids) < cost(g, ids)
    v = values(g)
    for x, y in zip(g.evaluate(ids, v), result.graph.evaluate(new_ids, v), strict=True):
        assert np.allclose(x, y, rtol=1e-12)


@needs_egglog
def test_a_rewriter_remembers() -> None:
    """Asking for the same outputs twice does the work once."""
    g = Graph()
    a, b, c = g.vars("a b c")
    out = (a * b + a * c).id
    rewriter = Rewriter()
    first = rewriter(g, [out])
    assert rewriter(g, [out]) is first
    assert len(rewriter.done) == 1


@needs_egglog
def test_the_fingerprint_follows_the_settings() -> None:
    """The fingerprint changes with the settings and only with them."""
    assert RewriteSettings().fingerprint() == RewriteSettings().fingerprint()
    assert RewriteSettings(passes=1).fingerprint() != RewriteSettings().fingerprint()



@pytest.mark.skipif(available(), reason="egglog is installed")
def test_without_egglog_nothing_is_rewritten() -> None:
    """Without the optional dependency, rewriting reports itself unavailable."""
    g = Graph()
    a, b, c = g.vars("a b c")
    result = rewrite(g, [(a * b + a * c).id], RewriteSettings())
    assert result == Unchanged("egglog is not installed")
    assert RewriteSettings().fingerprint() == ""
