"""Strict type stubs for `jax.numpy`."""

from collections.abc import Sequence

import typing_extensions
from jax import Array
from jax.numpy import linalg as linalg

from ml_switcheroo.enums import RuntimeTensorOrValue

ndarray: typing_extensions.TypeAlias = Array

class DTypeClass:
  """Marker class representing JAX NumPy scalar dtype descriptors."""

bool_: DTypeClass
bfloat16: DTypeClass
float32: DTypeClass
float64: DTypeClass
int32: DTypeClass
int64: DTypeClass
inf: float

_DTypeArg: typing_extensions.TypeAlias = DTypeClass | str | None

def array(val: RuntimeTensorOrValue, dtype: _DTypeArg = ...) -> Array:
  """Construct a JAX `Array` from `val`.

  Args:
      val: Input array-like, scalar, or nested sequence value.
      dtype: Optional target dtype descriptor or string.

  Returns:
      Constructed JAX `Array`.
  """

def asarray(a: RuntimeTensorOrValue, dtype: _DTypeArg = ...) -> Array:
  """Convert input `a` to a JAX `Array`.

  Args:
      a: Input array-like, scalar, or sequence value.
      dtype: Optional target dtype descriptor or string.

  Returns:
      Converted JAX `Array`.
  """

def array_equal(a1: RuntimeTensorOrValue, a2: RuntimeTensorOrValue) -> bool:
  """Return True if two arrays have the same shape and elements.

  Args:
      a1: First array-like value.
      a2: Second array-like value.

  Returns:
      True when `a1` and `a2` have identical shape and elements.
  """

def ones(shape: int | Sequence[int], dtype: _DTypeArg = ...) -> Array:
  """Return a new array of given `shape` filled with ones.

  Args:
      shape: Integer size or sequence of dimension sizes.
      dtype: Optional element dtype.

  Returns:
      Ones-initialized JAX `Array`.
  """

def zeros(shape: int | Sequence[int], dtype: _DTypeArg = ...) -> Array:
  """Return a new array of given `shape` filled with zeros.

  Args:
      shape: Integer size or sequence of dimension sizes.
      dtype: Optional element dtype.

  Returns:
      Zeros-initialized JAX `Array`.
  """

def abs(x: Array) -> Array:
  """Calculate the absolute value elementwise.

  Args:
      x: Input `Array`.

  Returns:
      Elementwise absolute value `Array`.
  """

def exp(x: Array) -> Array:
  """Calculate the exponential of all elements in `x`.

  Args:
      x: Input `Array`.

  Returns:
      Elementwise exponential `Array`.
  """

def log(x: Array) -> Array:
  """Calculate the natural logarithm elementwise.

  Args:
      x: Input `Array`.

  Returns:
      Elementwise natural logarithm `Array`.
  """

def sqrt(x: Array) -> Array:
  """Calculate the non-negative square root elementwise.

  Args:
      x: Input `Array`.

  Returns:
      Elementwise square root `Array`.
  """

def square(x: Array) -> Array:
  """Return the elementwise square of `x`.

  Args:
      x: Input `Array`.

  Returns:
      Elementwise squared `Array`.
  """

def maximum(x1: Array | int | float, x2: Array | int | float) -> Array:
  """Compute elementwise maximum of `x1` and `x2`.

  Args:
      x1: First input array or scalar.
      x2: Second input array or scalar.

  Returns:
      Elementwise maximum `Array`.
  """

def minimum(x1: Array | int | float, x2: Array | int | float) -> Array:
  """Compute elementwise minimum of `x1` and `x2`.

  Args:
      x1: First input array or scalar.
      x2: Second input array or scalar.

  Returns:
      Elementwise minimum `Array`.
  """

def mean(
  a: Array,
  axis: int | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> Array:
  """Compute the arithmetic mean along the specified `axis`.

  Args:
      a: Input `Array`.
      axis: Optional axis or sequence of axes to reduce.
      keepdims: Whether reduced dimensions are kept as size 1.

  Returns:
      Mean `Array`.
  """

def sum(
  a: Array,
  axis: int | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> Array:
  """Sum of array elements over a given `axis`.

  Args:
      a: Input `Array`.
      axis: Optional axis or sequence of axes to sum over.
      keepdims: Whether reduced dimensions are kept as size 1.

  Returns:
      Summed `Array`.
  """

def dot(a: Array, b: Array) -> Array:
  """Compute dot product of two arrays.

  Args:
      a: Left-hand `Array`.
      b: Right-hand `Array`.

  Returns:
      Dot product `Array`.
  """

def matmul(a: Array, b: Array) -> Array:
  """Compute matrix product of two arrays.

  Args:
      a: Left-hand `Array`.
      b: Right-hand `Array`.

  Returns:
      Matrix product `Array`.
  """

def einsum(subscripts: str, *operands: Array) -> Array:
  """Evaluate Einstein summation convention on `operands`.

  Args:
      subscripts: Einstein summation subscript specification string.
      *operands: Input `Array` operands.

  Returns:
      Contracted `Array`.
  """

def transpose(a: Array, axes: Sequence[int] | None = ...) -> Array:
  """Permute dimensions of array `a`.

  Args:
      a: Input `Array`.
      axes: Optional axis permutation sequence.

  Returns:
      Permuted `Array`.
  """

def concatenate(arrays: Sequence[Array], axis: int = ...) -> Array:
  """Join a sequence of arrays along an existing `axis`.

  Args:
      arrays: Sequence of input `Array` instances.
      axis: Axis along which arrays are joined.

  Returns:
      Concatenated `Array`.
  """

def stack(arrays: Sequence[Array], axis: int = ...) -> Array:
  """Join a sequence of arrays along a new `axis`.

  Args:
      arrays: Sequence of input `Array` instances.
      axis: Axis in the result array along which inputs are stacked.

  Returns:
      Stacked `Array`.
  """

def split(
  ary: Array,
  indices_or_sections: int | Sequence[int],
  axis: int = ...,
) -> Array:
  """Split an array into multiple sub-arrays along `axis`.

  Args:
      ary: Input `Array` to divide.
      indices_or_sections: Number of equal sections or split index positions.
      axis: Axis along which to split.

  Returns:
      Iterable container of split `Array` sections.
  """

def where(
  condition: Array | bool,
  x: Array | int | float,
  y: Array | int | float,
) -> Array:
  """Select elements from `x` or `y` depending on `condition`.

  Args:
      condition: Boolean mask `Array` or scalar `bool`.
      x: Values selected where `condition` is True.
      y: Values selected where `condition` is False.

  Returns:
      Selected `Array`.
  """

__all__ = [
  "DTypeClass",
  "abs",
  "array",
  "array_equal",
  "asarray",
  "bfloat16",
  "bool_",
  "concatenate",
  "dot",
  "einsum",
  "exp",
  "float32",
  "float64",
  "inf",
  "int32",
  "int64",
  "linalg",
  "log",
  "matmul",
  "maximum",
  "mean",
  "minimum",
  "ndarray",
  "ones",
  "split",
  "sqrt",
  "square",
  "stack",
  "sum",
  "transpose",
  "where",
  "zeros",
]
