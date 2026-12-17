"""Nodes and weights for the quadratures a graph records."""

import math

import numpy as np


def periodic_nodes(n: int, period: float = 2 * math.pi) -> tuple[list[float], list[float]]:
    """The trapezoidal rule for the mean over one period.

    For a smooth periodic function its error falls faster than any power of ``n``.

    Parameters
    ----------
    n : int
        Number of equally spaced nodes.
    period : float, default 2 * math.pi
        Length of the period.

    Returns
    -------
    tuple[list[float], list[float]]
        The nodes, and their weights ``1/n``.
    """
    return [period * k / n for k in range(n)], [1.0 / n] * n


def gauss_legendre(n: int, a: float = 0.0, b: float = 1.0) -> tuple[list[float], list[float]]:
    """The Gauss-Legendre rule for the integral over ``[a, b]``, exact for polynomials of degree ``2n - 1``.

    Parameters
    ----------
    n : int
        Number of nodes.
    a : float, default 0.0
        Lower limit.
    b : float, default 1.0
        Upper limit.

    Returns
    -------
    tuple[list[float], list[float]]
        The nodes and their weights.
    """
    x, w = np.polynomial.legendre.leggauss(n)
    half = (b - a) / 2
    return [float(v) for v in a + half * (x + 1)], [float(v) for v in half * w]
