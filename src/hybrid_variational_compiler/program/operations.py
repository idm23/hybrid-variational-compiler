"""The operations a graph records, and how each is evaluated on numbers and on arrays."""

import math
from collections.abc import Callable
from typing import Literal, TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
#: What a graph evaluates to: a number, or an array where its inputs are arrays.
Numeric: TypeAlias = float | FloatArray

UnaryOp: TypeAlias = Literal["neg", "sqrt", "sin", "cos", "tan", "exp", "log", "asin", "acos", "atan",
                             "sinh", "cosh", "tanh", "abs"]
BinaryOp: TypeAlias = Literal["add", "sub", "mul", "div", "pow", "atan2"]

UNARY: tuple[UnaryOp, ...] = ("neg", "sqrt", "sin", "cos", "tan", "exp", "log", "asin", "acos", "atan",
                              "sinh", "cosh", "tanh", "abs")
BINARY: tuple[BinaryOp, ...] = ("add", "sub", "mul", "div", "pow", "atan2")

FOLD: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "exp": math.exp, "log": math.log,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "sinh": math.sinh, "cosh": math.cosh,
    "tanh": math.tanh, "abs": abs}

NUMPY: dict[str, np.ufunc] = {
    "neg": np.negative, "sqrt": np.sqrt, "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp,
    "log": np.log, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh,
    "cosh": np.cosh, "tanh": np.tanh, "abs": np.abs, "add": np.add, "sub": np.subtract,
    "mul": np.multiply, "div": np.divide, "pow": np.power, "atan2": np.arctan2}


class UnsupportedError(ValueError):
    """The expression uses an operation a graph does not record."""


#: The old name of :class:`UnsupportedError`.
Unsupported = UnsupportedError
