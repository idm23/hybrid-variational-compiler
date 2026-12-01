"""Compile differentiable hybrid ODEs into variational kernels.

A system is time, states and parameters, the rates ``f(t, x, p)``, and
optionally event functions ``g(t, x, p)`` with jump maps. It is written in
SymPy or built directly as a graph, and is compiled to C kernels for ``f``,
its Jacobians, the state transition matrix, parameter sensitivities, event
values and gradients, and the STM's jumps at events, which
``fast_numerical_integration`` integrates.
"""

from importlib.metadata import version as _version

__version__ = _version("hybrid-variational-compiler")
