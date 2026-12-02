"""Strict type stubs for `keras.ops`."""

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
from keras import KerasTensor

from ml_switcheroo.enums import RuntimeTensorOrValue

def convert_to_tensor(x: RuntimeTensorOrValue, dtype: str | None = ...) -> KerasTensor:
  """Convert `x` to a backend `KerasTensor`.

  Args:
      x: Input array-like, scalar, or sequence value.
      dtype: Optional target dtype string.

  Returns:
      Converted `KerasTensor`.
  """

def convert_to_numpy(x: KerasTensor) -> npt.NDArray[np.float64]:
  """Convert `x` to a host NumPy array.

  Args:
      x: Input `KerasTensor`.

  Returns:
      Converted NumPy `ndarray`.
  """

def concatenate(xs: Sequence[KerasTensor], axis: int = ...) -> KerasTensor:
  """Concatenate `xs` along `axis`.

  Args:
      xs: Sequence of `KerasTensor` operands.
      axis: Axis along which tensors are joined.

  Returns:
      Concatenated `KerasTensor`.
  """

def cond(
  pred: KerasTensor | bool,
  true_fn: Callable[[], KerasTensor],
  false_fn: Callable[[], KerasTensor],
) -> KerasTensor:
  """Conditionally execute `true_fn` or `false_fn` based on `pred`.

  Args:
      pred: Scalar boolean `KerasTensor` or `bool`.
      true_fn: Nullary branch callable invoked when `pred` is truthy.
      false_fn: Nullary branch callable invoked when `pred` is falsy.

  Returns:
      Selected branch `KerasTensor`.
  """

def einsum(subscripts: str, *operands: KerasTensor) -> KerasTensor:
  """Evaluate Einstein summation `subscripts` over `operands`.

  Args:
      subscripts: Einstein summation specification string.
      *operands: Input `KerasTensor` operands.

  Returns:
      Contracted `KerasTensor`.
  """

def maximum(x1: KerasTensor | int | float, x2: KerasTensor | int | float) -> KerasTensor:
  """Compute elementwise maximum of `x1` and `x2`.

  Args:
      x1: First tensor or scalar operand.
      x2: Second tensor or scalar operand.

  Returns:
      Elementwise maximum `KerasTensor`.
  """

def mean(
  x: KerasTensor,
  axis: int | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> KerasTensor:
  """Compute mean of `x` along `axis`.

  Args:
      x: Input `KerasTensor`.
      axis: Optional axis or sequence of axes.
      keepdims: Whether reduced axes are retained as size 1.

  Returns:
      Mean `KerasTensor`.
  """

def shape(x: KerasTensor) -> tuple[int, ...]:
  """Return symbolic or concrete shape tuple of `x`.

  Args:
      x: Input `KerasTensor`.

  Returns:
      Dimension tuple of `x`.
  """

def split(
  x: KerasTensor,
  indices_or_sections: int | Sequence[int],
  axis: int = ...,
) -> KerasTensor:
  """Split `x` into sub-tensors along `axis`.

  Args:
      x: Input `KerasTensor`.
      indices_or_sections: Equal section count or split indices.
      axis: Axis along which to split.

  Returns:
      Container `KerasTensor` of split sections.
  """

def sqrt(x: KerasTensor | int | float) -> KerasTensor:
  """Compute elementwise non-negative square root of `x`.

  Args:
      x: Input `KerasTensor` or scalar.

  Returns:
      Square-root `KerasTensor`.
  """

def square(x: KerasTensor) -> KerasTensor:
  """Compute elementwise square of `x`.

  Args:
      x: Input `KerasTensor`.

  Returns:
      Squared `KerasTensor`.
  """

def stack(x: Sequence[KerasTensor], axis: int = ...) -> KerasTensor:
  """Stack sequence of tensors `x` along new dimension `axis`.

  Args:
      x: Sequence of `KerasTensor` elements.
      axis: Inserted axis index.

  Returns:
      Stacked `KerasTensor`.
  """

def sum(
  x: KerasTensor,
  axis: int | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> KerasTensor:
  """Compute sum of `x` along `axis`.

  Args:
      x: Input `KerasTensor`.
      axis: Optional axis or sequence of axes.
      keepdims: Whether reduced axes are kept as size 1.

  Returns:
      Reduced sum `KerasTensor`.
  """

def where(
  condition: KerasTensor | bool,
  x1: KerasTensor | int | float,
  x2: KerasTensor | int | float,
) -> KerasTensor:
  """Select elements from `x1` or `x2` according to `condition`.

  Args:
      condition: Boolean mask `KerasTensor` or `bool`.
      x1: Values chosen where `condition` is truthy.
      x2: Values chosen where `condition` is falsy.

  Returns:
      Selected `KerasTensor`.
  """

__all__ = [
  "concatenate",
  "cond",
  "convert_to_numpy",
  "convert_to_tensor",
  "einsum",
  "maximum",
  "mean",
  "shape",
  "split",
  "sqrt",
  "square",
  "stack",
  "sum",
  "where",
]
