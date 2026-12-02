"""Strict type stubs for `tensorflow`."""

from collections.abc import Callable, Iterator, Sequence
from types import TracebackType
from typing import TypeVar

import typing_extensions
from tensorflow import keras as keras
from tensorflow import math as math
from tensorflow import nn as nn

from ml_switcheroo.enums import RuntimeTensorOrValue

_SliceIndex = slice[int | None, int | None, int | None]
_EqOperandT = TypeVar("_EqOperandT")
_TargetT = TypeVar("_TargetT")
_VarT = TypeVar("_VarT")

class Tensor:
  """Typed stub for `tensorflow.Tensor`.

  Attributes:
      shape: Tuple of tensor dimension sizes.
      dtype: Canonical element dtype name.
  """

  shape: tuple[int, ...]
  dtype: str

  def __neg__(self) -> Tensor:
    """Negate tensor elementwise.

    Returns:
        Negated `Tensor`.
    """

  def __add__(self, other: Tensor | int | float) -> Tensor:
    """Add `other` elementwise.

    Args:
        other: Right-hand tensor or scalar operand.

    Returns:
        Sum `Tensor`.
    """

  def __radd__(self, other: Tensor | int | float) -> Tensor:
    """Add `self` to `other` elementwise.

    Args:
        other: Left-hand tensor or scalar operand.

    Returns:
        Sum `Tensor`.
    """

  def __sub__(self, other: Tensor | int | float) -> Tensor:
    """Subtract `other` elementwise.

    Args:
        other: Right-hand tensor or scalar operand.

    Returns:
        Difference `Tensor`.
    """

  def __rsub__(self, other: Tensor | int | float) -> Tensor:
    """Subtract `self` from `other` elementwise.

    Args:
        other: Left-hand tensor or scalar operand.

    Returns:
        Difference `Tensor`.
    """

  def __mul__(self, other: Tensor | int | float) -> Tensor:
    """Multiply by `other` elementwise.

    Args:
        other: Right-hand tensor or scalar operand.

    Returns:
        Product `Tensor`.
    """

  def __rmul__(self, other: Tensor | int | float) -> Tensor:
    """Multiply `other` by `self` elementwise.

    Args:
        other: Left-hand tensor or scalar operand.

    Returns:
        Product `Tensor`.
    """

  def __truediv__(self, other: Tensor | int | float) -> Tensor:
    """Divide by `other` elementwise.

    Args:
        other: Right-hand tensor or scalar divisor.

    Returns:
        Quotient `Tensor`.
    """

  def __rtruediv__(self, other: Tensor | int | float) -> Tensor:
    """Divide `other` by `self` elementwise.

    Args:
        other: Left-hand tensor or scalar dividend.

    Returns:
        Quotient `Tensor`.
    """

  def __matmul__(self, other: Tensor) -> Tensor:
    """Compute matrix multiplication with `other`.

    Args:
        other: Right-hand `Tensor` operand.

    Returns:
        Matrix product `Tensor`.
    """

  def __getitem__(self, idx: int | _SliceIndex | tuple[int | _SliceIndex, ...]) -> Tensor:
    """Index or slice into the tensor.

    Args:
        idx: Integer, slice, or tuple of indices.

    Returns:
        Sliced `Tensor`.
    """

  def __iter__(self) -> Iterator[Tensor]:
    """Iterate over leading tensor axis.

    Returns:
        Iterator yielding sub-tensors.
    """

  def __call__(self, *args: Tensor) -> Tensor:
    """Invoke callable handle on positional `Tensor` arguments.

    Args:
        *args: Positional `Tensor` operands.

    Returns:
        Output `Tensor`.
    """

  @typing_extensions.override
  def __eq__(self, other: _EqOperandT, /) -> bool:
    """Compare equality against `other`.

    Args:
        other: Comparison operand.

    Returns:
        Boolean equality result.
    """

  @typing_extensions.override
  def __ne__(self, other: _EqOperandT, /) -> bool:
    """Compare inequality against `other`.

    Args:
        other: Comparison operand.

    Returns:
        Boolean inequality result.
    """

class GradientTape:
  """Automatic differentiation tape context manager."""

  def __init__(self, persistent: bool = ..., watch_accessed_variables: bool = ...) -> None:
    """Initialize `GradientTape`.

    Args:
        persistent: Whether `gradient` may be called more than once.
        watch_accessed_variables: Whether accessed trainable variables are watched automatically.
    """

  def __enter__(self) -> GradientTape:
    """Enter tape recording context.

    Returns:
        Active `GradientTape` instance.
    """

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc_val: BaseException | None,
    exc_tb: TracebackType | None,
  ) -> None:
    """Exit tape recording context.

    Args:
        exc_type: Exception class raised inside context, if any.
        exc_val: Exception instance raised inside context, if any.
        exc_tb: Traceback raised inside context, if any.
    """

  def gradient(self, target: _TargetT, sources: Sequence[_VarT]) -> list[_VarT]:
    """Compute gradients of `target` with respect to `sources`.

    Args:
        target: Differentiated scalar or tensor target.
        sources: Sequence of source tensors or variables.

    Returns:
        List of gradients matching `sources`.
    """

def convert_to_tensor(value: RuntimeTensorOrValue, dtype: str | None = ...) -> Tensor:
  """Convert `value` to a TensorFlow `Tensor`.

  Args:
      value: Input array-like, scalar, or sequence value.
      dtype: Optional target dtype string.

  Returns:
      Converted `Tensor`.
  """

def cast(x: Tensor | int | float, dtype: str) -> Tensor:
  """Cast `x` to `dtype`.

  Args:
      x: Input `Tensor` or scalar.
      dtype: Target dtype name.

  Returns:
      Cast `Tensor`.
  """

def clip_by_global_norm(
  t_list: Sequence[Tensor],
  clip_norm: float,
) -> tuple[list[Tensor], Tensor]:
  """Clip a sequence of tensors `t_list` by their global L2 norm.

  Args:
      t_list: Sequence of gradient `Tensor` values.
      clip_norm: Maximum global norm scalar.

  Returns:
      Tuple `(clipped_tensors, global_norm)`.
  """

def concat(values: Sequence[Tensor], axis: int = ...) -> Tensor:
  """Concatenate `values` along `axis`.

  Args:
      values: Sequence of `Tensor` inputs.
      axis: Axis along which to concatenate.

  Returns:
      Concatenated `Tensor`.
  """

def cond(
  pred: Tensor | bool,
  true_fn: Callable[[], Tensor],
  false_fn: Callable[[], Tensor],
) -> Tensor:
  """Conditionally execute `true_fn` or `false_fn` based on `pred`.

  Args:
      pred: Scalar boolean `Tensor` or `bool`.
      true_fn: Callable evaluated when `pred` is True.
      false_fn: Callable evaluated when `pred` is False.

  Returns:
      Result `Tensor` from the selected branch.
  """

def einsum(equation: str, *inputs: Tensor) -> Tensor:
  """Evaluate Einstein summation `equation` over `inputs`.

  Args:
      equation: Subscript contraction equation string.
      *inputs: Input `Tensor` operands.

  Returns:
      Contracted `Tensor`.
  """

def equal(x: Tensor | int | float, y: Tensor | int | float) -> Tensor:
  """Return elementwise truth value of `x == y`.

  Args:
      x: Left-hand `Tensor` or scalar.
      y: Right-hand `Tensor` or scalar.

  Returns:
      Boolean mask `Tensor`.
  """

def scan(
  fn: Callable[[Tensor, Tensor], Tensor],
  elems: Tensor,
  initializer: Tensor | None = ...,
) -> Tensor:
  """Repeatedly apply callable `fn` across sequence `elems`.

  Args:
      fn: Step function taking `(accumulator, current_elem)`.
      elems: Input sequence `Tensor`.
      initializer: Optional initial accumulator `Tensor`.

  Returns:
      Stacked sequence of accumulator `Tensor` outputs.
  """

def split(
  value: Tensor,
  num_or_size_splits: int | Sequence[int],
  axis: int = ...,
) -> Tensor:
  """Split `value` into sub-tensors along `axis`.

  Args:
      value: Input `Tensor` to split.
      num_or_size_splits: Number of equal splits or explicit split sizes.
      axis: Axis along which to split.

  Returns:
      Split container `Tensor`.
  """

def where(
  condition: Tensor | bool,
  x: Tensor | int | float,
  y: Tensor | int | float,
) -> Tensor:
  """Select elements from `x` or `y` depending on `condition`.

  Args:
      condition: Boolean mask `Tensor` or `bool`.
      x: Values selected where `condition` is True.
      y: Values selected where `condition` is False.

  Returns:
      Selected `Tensor`.
  """

__all__ = [
  "GradientTape",
  "Tensor",
  "cast",
  "clip_by_global_norm",
  "concat",
  "cond",
  "convert_to_tensor",
  "einsum",
  "equal",
  "keras",
  "math",
  "nn",
  "scan",
  "split",
  "where",
]
