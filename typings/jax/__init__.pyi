"""Strict type stubs for `jax`."""

from collections.abc import Callable, Iterator, Sequence
from typing import TypeVar

import typing_extensions
from jax import lax as lax
from jax import lib as lib
from jax import nn as nn
from jax import numpy as numpy
from jax import random as random

_SliceIndex = slice[int | None, int | None, int | None]
_EqOperandT = TypeVar("_EqOperandT")
_UpdateT = TypeVar("_UpdateT")

class Array:
  """Typed stub for `jax.Array`.

  Attributes:
      shape: Concrete dimension tuple of the array.
      dtype: Canonical dtype label of the array.
  """

  shape: tuple[int, ...]
  dtype: str

  def reshape(self, *shape: int | Sequence[int]) -> Array:
    """Return an array reshaped to `shape`.

    Args:
        *shape: Target dimension sizes or shape tuple.

    Returns:
        Reshaped `Array`.
    """

  def mean(
    self,
    axis: int | Sequence[int] | None = ...,
    keepdims: bool = ...,
  ) -> Array:
    """Compute the arithmetic mean along `axis`.

    Args:
        axis: Optional reduction axis or sequence of axes.
        keepdims: Whether reduced axes are retained with size 1.

    Returns:
        Reduced `Array`.
    """

  def swapaxes(self, axis1: int, axis2: int) -> Array:
    """Interchange two array axes.

    Args:
        axis1: First axis index.
        axis2: Second axis index.

    Returns:
        Transposed `Array`.
    """

  def transpose(self, *axes: int | Sequence[int]) -> Array:
    """Permute array dimensions.

    Args:
        *axes: Optional permutation of axis indices.

    Returns:
        Permuted `Array`.
    """

  def update(
    self,
    updates: _UpdateT,
    state: Array | None = ...,
    params: _UpdateT | None = ...,
  ) -> tuple[_UpdateT, Array]:
    """Apply parameter or gradient transformation updates.

    Args:
        updates: Gradient array or PyTree update payload.
        state: Optional optimizer state handle.
        params: Optional current parameter PyTree.

    Returns:
        Tuple `(transformed_updates, next_state)`.
    """

  def __neg__(self) -> Array:
    """Negate array elementwise.

    Returns:
        Negated `Array`.
    """

  def __add__(self, other: Array | int | float) -> Array:
    """Add `other` elementwise.

    Args:
        other: Right-hand array or scalar operand.

    Returns:
        Sum `Array`.
    """

  def __radd__(self, other: Array | int | float) -> Array:
    """Add `self` to scalar or array `other`.

    Args:
        other: Left-hand array or scalar operand.

    Returns:
        Sum `Array`.
    """

  def __sub__(self, other: Array | int | float) -> Array:
    """Subtract `other` elementwise.

    Args:
        other: Right-hand array or scalar operand.

    Returns:
        Difference `Array`.
    """

  def __rsub__(self, other: Array | int | float) -> Array:
    """Subtract `self` from `other`.

    Args:
        other: Left-hand array or scalar operand.

    Returns:
        Difference `Array`.
    """

  def __mul__(self, other: Array | int | float) -> Array:
    """Multiply by `other` elementwise.

    Args:
        other: Right-hand array or scalar operand.

    Returns:
        Product `Array`.
    """

  def __rmul__(self, other: Array | int | float) -> Array:
    """Multiply `other` by `self` elementwise.

    Args:
        other: Left-hand array or scalar operand.

    Returns:
        Product `Array`.
    """

  def __truediv__(self, other: Array | int | float) -> Array:
    """Divide by `other` elementwise.

    Args:
        other: Right-hand array or scalar divisor.

    Returns:
        Quotient `Array`.
    """

  def __rtruediv__(self, other: Array | int | float) -> Array:
    """Divide `other` by `self` elementwise.

    Args:
        other: Left-hand array or scalar dividend.

    Returns:
        Quotient `Array`.
    """

  def __floordiv__(self, other: Array | int | float) -> Array:
    """Floor-divide by `other` elementwise.

    Args:
        other: Right-hand array or scalar divisor.

    Returns:
        Floor-divided `Array`.
    """

  def __rfloordiv__(self, other: Array | int | float) -> Array:
    """Floor-divide `other` by `self` elementwise.

    Args:
        other: Left-hand array or scalar dividend.

    Returns:
        Floor-divided `Array`.
    """

  def __pow__(self, other: Array | int | float) -> Array:
    """Raise elements to power `other`.

    Args:
        other: Exponent array or scalar.

    Returns:
        Exponentiated `Array`.
    """

  def __matmul__(self, other: Array) -> Array:
    """Compute matrix product with `other`.

    Args:
        other: Right-hand matrix or tensor `Array`.

    Returns:
        Matrix product `Array`.
    """

  def __getitem__(self, idx: int | _SliceIndex | tuple[int | _SliceIndex, ...]) -> Array:
    """Slice or index into the array.

    Args:
        idx: Integer, slice, or tuple of indices/slices.

    Returns:
        Indexed sub-array `Array`.
    """

  def __iter__(self) -> Iterator[Array]:
    """Iterate over the leading axis of the array.

    Returns:
        Iterator of sub-array slices.
    """

  def __call__(self, *args: Array) -> Array:
    """Invoke callable array or module proxy.

    Args:
        *args: Positional `Array` operands.

    Returns:
        Resulting `Array`.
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

def pmap(
  fun: Callable[[Array], Array],
  axis_name: str | None = ...,
) -> Callable[[Array], Array]:
  """Compile `fun` for single-program multiple-data (SPMD) parallel execution.

  Args:
      fun: Pure function mapping a device shard `Array` to an output `Array`.
      axis_name: Optional mapped axis name for collective operations.

  Returns:
      Parallelized callable over the leading device axis.
  """

__all__ = [
  "Array",
  "lax",
  "lib",
  "nn",
  "numpy",
  "pmap",
  "random",
]
