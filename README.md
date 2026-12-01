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

> **Status: planning.** The package installs; nothing is implemented yet. The
> first code comes out of
> [auto-optimal-control](https://github.com/idm23/auto-optimal-control), whose
> tape and generic code generation move here.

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
