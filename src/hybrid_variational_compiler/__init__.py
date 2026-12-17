"""Compile differentiable hybrid ODEs into variational kernels.

A system is time, states and parameters, the rates ``f(t, x, p)``, and
optionally event functions ``g(t, x, p)`` with jump maps. It is written in
SymPy or built directly as a graph, and is compiled to C kernels for ``f``,
its Jacobians, the state transition matrix, parameter sensitivities, event
values and gradients, and the STM's jumps at events, which
``fast_numerical_integration`` integrates.

- :mod:`~hybrid_variational_compiler.graph`: programs as graphs of shared
  steps, and their derivatives in forward and reverse mode.
- :mod:`~hybrid_variational_compiler.symbolic`: SymPy in and out of a graph.
- :mod:`~hybrid_variational_compiler.cgen`: graphs as C99.
- :mod:`~hybrid_variational_compiler.system`: hybrid systems (rates, mode flags,
  events with guards, resets and mode rules) and the saltation jump.
- :mod:`~hybrid_variational_compiler.kernels`: a system's kernels as C.
- :mod:`~hybrid_variational_compiler.build`: compiled, cached and integrated by
  fast-numerical-integration.
"""

from importlib.metadata import version as _version

from hybrid_variational_compiler.graph import Graph
from hybrid_variational_compiler.program.nodes import (
    Extern,
    Node,
    acos,
    asin,
    atan,
    atan2,
    cos,
    cosh,
    exp,
    log,
    maximum,
    minimum,
    quadrature,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    where,
)
from hybrid_variational_compiler.program.operations import Unsupported, UnsupportedError
from hybrid_variational_compiler.program.quadrature_rules import gauss_legendre, periodic_nodes
from hybrid_variational_compiler.symbolic import Outlined
from hybrid_variational_compiler.system import Event, ModeFlag, System

__version__ = _version("hybrid-variational-compiler")

__all__ = ["Event", "Extern", "Graph", "ModeFlag", "Node", "Outlined", "System", "Unsupported", "UnsupportedError",
           "acos", "asin", "atan", "atan2", "cos", "cosh", "exp", "gauss_legendre", "log", "maximum", "minimum",
           "periodic_nodes", "quadrature", "sin", "sinh", "sqrt", "tan", "tanh", "where"]
