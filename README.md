# hybrid-variational-compiler

Compile differentiable hybrid ODEs into variational kernels. A system is
time, states and parameters, the rates `f(t, x, p)`, and optionally event
functions `g(t, x, p)` with jump maps. It is written in SymPy or built
directly as a graph. The compiler turns it into C kernels that
[fast-numerical-integration](https://github.com/idm23/fast-numerical-integration)
(FNI) integrates:

- the rates `f`, and their Jacobians `df/dx` and `df/dp`;
- the right-hand side of the state transition matrix and of the parameter
  sensitivities, for the entries its sparsity allows;
- event values and gradients, and the jumps of the STM where an event
  changes the mode (saltation matrices);

compiled once and cached.

> **Status: pre-alpha.** The graph (recording from SymPy or Python, forward
> and reverse mode, substitution, external functions, C) and compiled hybrid
> systems (kernels, the STM and parameter sensitivities through resets and
> mode switches, integrated by FNI) are in place.
> [auto-optimal-control](https://github.com/idm23/auto-optimal-control), whose
> tape and code generation this grew out of, moves onto it next.

## Why a graph, not SymPy

SymPy is a good language for writing dynamics in and a poor one for computing
on them at scale. Its `diff`, `simplify`, `subs` and `cse` work on expression
trees. A six-joint arm's joint torques are about a thousand operations as a
graph and a hundred thousand written out, and `trigsimp` on a low-thrust
transfer's rates runs for over ten minutes. So SymPy expressions are recorded
once into a graph, with equal steps shared, and every derivative and every
line of C comes from the graph. Recording memoizes on SymPy's nodes, so an
expression built with shared subexpressions, such as a recursion, records at
its graph size as long as nothing expands it first.

The graph is the interface; SymPy is one way to build it. A step can also be
an opaque function with a derivative rule (an ephemeris interpolant, a table
lookup, a user's C function and its Jacobian, a small network), so data and
learned models sit in the same kernels as the closed-form physics.

## The graph

```python
import sympy as sp
import hybrid_variational_compiler as hvc

g = hvc.Graph()
x, y = g.vars("x y")
f = hvc.sin(x * y) + x ** 2 / y              # or g.from_sympy(sympy_expression)
dfdx = g.diff(f.id, "x")                     # forward mode: a step on the same graph
grad = g.gradient(f.id, ["x", "y"])          # reverse mode: one pass for every input
g.evaluate([f.id, dfdx, *grad], {"x": 0.3, "y": 1.7})
```

- **Recording.** `Graph.from_sympy` records a SymPy expression with each
  distinct subexpression once. `Node` operators and `hvc.sin`, `hvc.sqrt`,
  `hvc.where`, ... build the same steps from Python, so a recursion can be
  written as a loop. Equal steps merge and constants fold.
- **Derivatives.** `diff` and `jvp` (forward), `vjp` and `gradient`
  (reverse), and `jacobian`, which takes whichever mode needs fewer passes and
  skips entries that are zero by structure. Derivatives are steps, so they
  differentiate again.
- **`select`.** `where(c, a, b)` is `a` where `c >= 0`. `Abs`, `Min`, `Max`,
  `Piecewise`, `sign` and `Heaviside` record through it.
- **Externs.** `Extern(name, arity, py, partials, c_source)` is a function the
  graph calls without seeing into, such as an interpolant, with its partials
  as more steps.
- **Quadratures.** `quadrature(body, var, nodes, weights)` is
  `sum_k w_k * body` with the input `var` bound to fixed nodes: an average over an
  orbit's angle (`periodic_nodes`), or an integral between limits that move with
  other inputs (`gauss_legendre` nodes `s`, `x = a + (b - a) s`, so the chain rule
  differentiates the limits). Its derivatives are quadratures of the body's, in
  either mode, and nest. In C it is a loop over the nodes, one for all the
  quadratures over the same nodes.
- **Substitution.** `substitute(outputs, {input: step})` composes, for example
  a control law into a Hamiltonian's derivatives.
- **SymPy out.** `Graph.outlined` stands a step in a SymPy expression as one
  function (`Outlined`) that SymPy can substitute into and differentiate;
  `to_sympy` writes a small step out.
- **C.** `cgen.function` prints a graph as a C99 function, cut into helpers
  when it is long.
- **Cheaper C.** With the `rewrite` extra (egglog, Python 3.12 or later),
  `cgen.function(..., rewriter=Rewriter())` prints the cheapest program that
  equality saturation finds for the same outputs (factoring, distributing, signs
  and divisions), checked numerically against the graph and kept only if it costs
  fewer flops. On auto-optimal-control's six-joint arm the kernels have 40% fewer
  flops and evaluate 16% faster. It takes minutes on large graphs, so cache what it
  prints. On Python 3.11 the extra installs nothing, `rewrite.available()` is false
  and the C is printed as it is.

### The costate equations as reverse passes

`benchmarks/costates.py` builds the state-costate system of a minimum-time
low-thrust transfer (Gauss's equations, zonal harmonics up to `J_degree`, 14
states and costates) and its Jacobian. `H_u = B^T lambda` and `H_x` are each
one `vjp`, the thrust law is substituted after, and the Jacobian is taken on
the graph. Against SymPy's `diff` and `cse`, which auto-optimal-control uses
today:

| zonal degree | graph: build | graph: operations | SymPy: build | SymPy: operations |
|---|---|---|---|---|
| 1 (two-body) | 5 ms | 2,992 | 5.2 s | 8,216 |
| 2 | 12 ms | 7,844 | not run | |
| 4 | 21 ms | 15,239 | not run | |
| 6 | 30 ms | 23,399 | not run | |

The two agree to 3e-16 on two-body. The graph's C for degree 6 (1 MB)
compiles at `-O3` in about 3 s. With `--propagate`, the J2 system compiles
with its Cython wrapper in 2.7 s and integrates 10 time units in 0.1 ms, or
in 1.4 ms with the 14 x 14 STM. On the same transfer, auto-optimal-control's
code generation currently spends 84 s, 64 s of it in `diff`, before compiling.

## Systems

```python
import sympy as sp
from hybrid_variational_compiler import Event, System
from hybrid_variational_compiler.results import PropagationFailure, PropagationSuccess, Variations

t, h, v, g, e = sp.symbols("t h v g e", real=True)
ball = System.from_sympy(t, [h, v], [v, -g], params=[g, e],
                         events=[Event(h, reset=[h, -e * v])])
k = ball.compile()                            # C kernels + Cython, cached
r = k.propagate(0.0, [1.0, 0.0], 2.0, [9.81, 0.8], stm=True, sensitivities=True)
match r:                                      # a PropagationSuccess or a PropagationFailure
    case PropagationSuccess(variations=Variations(Phi=phi, Psi=psi)):
        r.x, phi, psi, r.event_t              # state, dx/dx0, dx/dp, impact times
    case PropagationFailure():
        r.reason, r.message                   # e.g. FailureReason.EVENT_LIMIT
```

A `System` has states, parameters, mode flags (inputs that are 0 or 1) and
rates. An `Event` fires where its guard crosses zero. It can jump the state by
a reset map, set a mode flag by the direction of the crossing (a `ModeFlag`:
the flag's index and the direction that sets it), and end the
integration. `compile()` generates C for the rates, `df/dx`, `df/dp`, `df/dt`,
`vjp`, `jvp`, the guards and their gradients, and the resets and their
Jacobians. It then integrates everything with FNI in one GIL-free hybrid
integration. With `stm` or `sensitivities`, `Phi` and `Psi` are integrated
along, over only the entries `Phi` can hold when that is less than half of it,
and jump by the saltation matrix at each event:

    Phi+ = R_x Phi- + c (g_x Phi-) / gdot,   c = F+ - R_x F- - R_t,   gdot = g_t + g_x F-

An event with neither a reset nor a flag marks a point the integration
should restart at, such as a kink where the rates are continuous but not smooth
(a table's node, a shadow's edge). With `step_to_event=True` the event is
reached by stepping to it from the start of the step that crossed it, so `x`
and `Phi` carry no error from the far side of the kink.
`event_detection="interior"` (with `n_interior`) also looks for a pair of
crossings inside one step. Both are off by default.

`k.Dynamics(params, mode)` is an FNI `OdeSystem` for FNI's own `solve_ivp`.

## Goals

1. **Variational propagation.** The STM, parameter sensitivities,
   Jacobian-vector products, adjoint (reverse-mode) sensitivities for many
   parameters, and second-order state transition tensors.
2. **Vector-Jacobian products as kernels.** The costate equations of an
   indirect method, `lambda' = -(df/dx)^T lambda - L_x`, are a reverse pass
   over the graph, so they never need to be written out, and indirect optimal
   control scales to large force models and robots.
3. **Hybrid systems.** Guards, mode switches, jump maps and the STM's jumps
   at them, once and correctly, for bang-bang arcs, eclipses, impulsive
   maneuvers and contacts alike.
4. **Opaque steps.** Interpolants, tables, user C functions and networks,
   each with a value and a derivative rule that print as C.
5. **Structure.** Sparse Jacobians and STMs, forward or reverse mode chosen
   by cost, parameters fixed at compile time when they are constant, and many
   instances propagated in parallel without the GIL.
6. **One semantics, checked.** An interpreter for the graph, and generated C
   checked against it and against finite differences, so that comparisons
   with external references (Orekit, Pinocchio) test the models, not the
   compiler.
7. **Shipping kernels.** Prebuilt kernels in wheels, so a user needs no C
   compiler, and standalone C with no Python and no allocation, to run on a
   robot.

## Non-goals

- Optimization solvers (auto-optimal-control and white-whale-robotics own
  them).
- General array programming and GPUs.
- Domain physics: forces belong to
  [analytical-astro-prop](https://github.com/idm23/analytical-astro-prop),
  rigid-body dynamics to
  [white-whale-robotics](https://github.com/idm23/white-whale-robotics), and
  Pontryagin's principle to auto-optimal-control.

## Where it sits

```
fast-numerical-integration      integrates the kernels
  hybrid-variational-compiler     graph -> compiled variational kernels
    analytical-astro-prop           orbital force models
      auto-optimal-control            Pontryagin's principle, shooting
        white-whale-robotics            motion planning
```

## Installation

```bash
git clone https://github.com/idm23/hybrid-variational-compiler
cd hybrid-variational-compiler
uv sync
uv run pytest
```

From PyPI, `pip install hybrid-variational-compiler`, or
`pip install "hybrid-variational-compiler[rewrite]"` for the rewrites (which need
Python 3.12 or later: on 3.11 the extra adds nothing).

CI also runs `uv run ruff check .` and `uv run pyright` (with `uv sync --group bench`,
so the benchmarks' imports resolve). Every function is annotated (never with `Any`),
messages go through `logging` rather than `print`, and neither tool's suppression
comments are used.
