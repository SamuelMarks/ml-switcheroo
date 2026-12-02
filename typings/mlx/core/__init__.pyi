"""Strict type stubs for `mlx.core`."""

from collections.abc import Iterator, Mapping, Sequence
from typing import TypeVar

import typing_extensions

from ml_switcheroo.enums import RuntimeTensorOrValue

_SliceIndex = slice[int | None, int | None, int | None]
_EqOperandT = TypeVar("_EqOperandT")

bool_: str
float16: str
bfloat16: str
float32: str
int32: str
int64: str

class array:
  """Typed stub for `mlx.core.array`.

  Attributes:
      shape: Dimension size tuple of the array.
      dtype: Element dtype identifier string.
      state: Optimizer or module state dictionary when used as a stateful handle.
  """

  shape: tuple[int, ...]
  dtype: str
  state: dict[str, array]

  def __init__(self, val: RuntimeTensorOrValue, dtype: str | None = ...) -> None:
    """Construct an MLX `array` from `val`.

    Args:
        val: Scalar, sequence, or array-like value.
        dtype: Optional target dtype string.
    """

  def parameters(self) -> dict[str, array]:
    """Return trainable parameter dictionary when acting as a model handle.

    Returns:
        Mapping from parameter names to `array` leaves.
    """

  def update(self, model: array, gradients: array) -> None:
    """Apply `gradients` to `model` parameters in-place.

    Args:
        model: Target model handle.
        gradients: Gradient tree handle.
    """

  def __neg__(self) -> array:
    """Negate array elementwise.

    Returns:
        Negated `array`.
    """

  def __add__(self, other: array | int | float) -> array:
    """Add `other` elementwise.

    Args:
        other: Right-hand array or scalar operand.

    Returns:
        Sum `array`.
    """

  def __radd__(self, other: array | int | float) -> array:
    """Add `self` to `other` elementwise.

    Args:
        other: Left-hand array or scalar operand.

    Returns:
        Sum `array`.
    """

  def __sub__(self, other: array | int | float) -> array:
    """Subtract `other` elementwise.

    Args:
        other: Right-hand array or scalar operand.

    Returns:
        Difference `array`.
    """

  def __rsub__(self, other: array | int | float) -> array:
    """Subtract `self` from `other` elementwise.

    Args:
        other: Left-hand array or scalar operand.

    Returns:
        Difference `array`.
    """

  def __mul__(self, other: array | int | float) -> array:
    """Multiply by `other` elementwise.

    Args:
        other: Right-hand array or scalar operand.

    Returns:
        Product `array`.
    """

  def __rmul__(self, other: array | int | float) -> array:
    """Multiply `other` by `self` elementwise.

    Args:
        other: Left-hand array or scalar operand.

    Returns:
        Product `array`.
    """

  def __truediv__(self, other: array | int | float) -> array:
    """Divide by `other` elementwise.

    Args:
        other: Right-hand array or scalar divisor.

    Returns:
        Quotient `array`.
    """

  def __rtruediv__(self, other: array | int | float) -> array:
    """Divide `other` by `self` elementwise.

    Args:
        other: Left-hand array or scalar dividend.

    Returns:
        Quotient `array`.
    """

  def __matmul__(self, other: array) -> array:
    """Compute matrix product with `other`.

    Args:
        other: Right-hand `array` operand.

    Returns:
        Matrix product `array`.
    """

  def __getitem__(self, idx: int | _SliceIndex | tuple[int | _SliceIndex, ...]) -> array:
    """Index or slice into the array.

    Args:
        idx: Integer, slice, or tuple of indices.

    Returns:
        Indexed `array`.
    """

  def __iter__(self) -> Iterator[array]:
    """Iterate over the leading dimension of the array.

    Returns:
        Iterator yielding sub-array slices.
    """

  def __call__(self, *args: array) -> array:
    """Invoke callable handle on positional `array` operands.

    Args:
        *args: Input `array` arguments.

    Returns:
        Output `array`.
    """

  @typing_extensions.override
  def __eq__(self, other: _EqOperandT, /) -> bool:
    """Compare equality against `other`.

    Args:
        other: Right-hand comparison operand.

    Returns:
        Boolean equality result.
    """

  @typing_extensions.override
  def __ne__(self, other: _EqOperandT, /) -> bool:
    """Compare inequality against `other`.

    Args:
        other: Right-hand comparison operand.

    Returns:
        Boolean inequality result.
    """

def abs(a: array) -> array:
  """Compute elementwise absolute value of `a`.

  Args:
      a: Input `array`.

  Returns:
      Absolute value `array`.
  """

def add(a: array, b: array) -> array:
  """Compute elementwise sum of `a` and `b`.

  Args:
      a: First input `array`.
      b: Second input `array`.

  Returns:
      Sum `array`.
  """

def concatenate(arrays: Sequence[array], axis: int = ...) -> array:
  """Concatenate `arrays` along `axis`.

  Args:
      arrays: Sequence of input `array` tensors.
      axis: Concatenation axis index.

  Returns:
      Concatenated `array`.
  """

def eval(*args: array | Mapping[str, array]) -> None:
  """Evaluate lazy MLX computation graphs in `args`.

  Args:
      *args: Arrays or parameter/state dictionaries to materialize.
  """

def flatten(
  a: array,
  start_axis: int | array = ...,
  end_axis: int | array = ...,
) -> array:
  """Flatten dimensions of `a` between `start_axis` and `end_axis`.

  Args:
      a: Input `array`.
      start_axis: First axis to flatten.
      end_axis: Last axis to flatten.

  Returns:
      Flattened `array`.
  """

def matmul(a: array, b: array) -> array:
  """Compute matrix multiplication of `a` and `b`.

  Args:
      a: Left-hand `array`.
      b: Right-hand `array`.

  Returns:
      Matrix product `array`.
  """

def mean(
  a: array,
  axis: int | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> array:
  """Compute mean of `a` along `axis`.

  Args:
      a: Input `array`.
      axis: Optional axis or sequence of axes.
      keepdims: Whether reduced dimensions are kept as size 1.

  Returns:
      Reduced mean `array`.
  """

def ones(shape: int | Sequence[int], dtype: str | None = ...) -> array:
  """Create an `array` of ones with the specified `shape`.

  Args:
      shape: Target dimension size or tuple of sizes.
      dtype: Optional element dtype string.

  Returns:
      Ones-filled `array`.
  """

def split(
  a: array,
  indices_or_sections: int | Sequence[int],
  axis: int = ...,
) -> list[array]:
  """Split `a` into sub-arrays along `axis`.

  Args:
      a: Input `array` to partition.
      indices_or_sections: Equal section count or split indices.
      axis: Axis along which to split.

  Returns:
      List of split sub-arrays.
  """

def sqrt(a: array) -> array:
  """Compute elementwise square root of `a`.

  Args:
      a: Input `array`.

  Returns:
      Square-root `array`.
  """

def square(a: array) -> array:
  """Compute elementwise square of `a`.

  Args:
      a: Input `array`.

  Returns:
      Squared `array`.
  """

def stack(arrays: Sequence[array], axis: int = ...) -> array:
  """Stack `arrays` along a new dimension `axis`.

  Args:
      arrays: Sequence of input `array` tensors.
      axis: Inserted axis index.

  Returns:
      Stacked `array`.
  """

def sum(
  a: array,
  axis: int | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> array:
  """Sum elements of `a` along `axis`.

  Args:
      a: Input `array`.
      axis: Optional axis or sequence of axes.
      keepdims: Whether reduced dimensions are kept as size 1.

  Returns:
      Reduced sum `array`.
  """

def transpose(a: array, axes: Sequence[int] | None = ...) -> array:
  """Permute dimensions of `a`.

  Args:
      a: Input `array`.
      axes: Optional axis permutation sequence.

  Returns:
      Transposed `array`.
  """

def where(
  condition: array | bool,
  x: array | int | float,
  y: array | int | float,
) -> array:
  """Select elements from `x` or `y` based on `condition`.

  Args:
      condition: Boolean mask `array` or scalar `bool`.
      x: Value selected where `condition` is truthy.
      y: Value selected where `condition` is falsy.

  Returns:
      Selected `array`.
  """

__all__ = [
  "abs",
  "add",
  "array",
  "bfloat16",
  "bool_",
  "concatenate",
  "eval",
  "flatten",
  "float16",
  "float32",
  "int32",
  "int64",
  "matmul",
  "mean",
  "ones",
  "split",
  "sqrt",
  "square",
  "stack",
  "sum",
  "transpose",
  "where",
]
