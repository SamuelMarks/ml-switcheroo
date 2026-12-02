"""Strict type stubs for `torch`."""

from collections.abc import Iterator, Sequence
from typing import TypeVar

import numpy as np
import numpy.typing as npt
import typing_extensions
from torch import nn as nn
from torch import optim as optim
from torch import utils as utils

from ml_switcheroo.enums import RuntimeTensorOrValue

_SliceIndex = slice[int | None, int | None, int | None]
_EqOperandT = TypeVar("_EqOperandT")

class Tensor:
  """Typed stub for `torch.Tensor`.

  Attributes:
      shape: Concrete dimension tuple of the tensor.
  """

  shape: tuple[int, ...]

  def detach(self) -> Tensor:
    """Return a tensor detached from the autograd computation graph.

    Returns:
        Detached `Tensor`.
    """

  def cpu(self) -> Tensor:
    """Return a copy of this tensor in host CPU memory.

    Returns:
        CPU `Tensor`.
    """

  def numpy(self) -> npt.NDArray[np.float64]:
    """Convert this tensor to a NumPy array sharing or copying host storage.

    Returns:
        Converted NumPy `ndarray`.
    """

  def item(self) -> bool | int | float:
    """Extract the Python scalar value of a single-element tensor.

    Returns:
        Python scalar `bool`, `int`, or `float`.
    """

  def size(self, dim: int | None = ...) -> int:
    """Return the size of dimension `dim` (or leading size measure).

    Args:
        dim: Optional dimension index to query.

    Returns:
        Integer size of the queried dimension.
    """

  def backward(self) -> None:
    """Compute gradients of this scalar tensor wrt graph leaves."""

  def masked_fill(self, mask: Tensor | bool, value: float | int) -> Tensor:
    """Return a tensor with elements where `mask` is True replaced by `value`.

    Args:
        mask: Boolean mask `Tensor` or scalar `bool`.
        value: Fill scalar substituted where `mask` is True.

    Returns:
        Masked `Tensor`.
    """

  def permute(self, *dims: int) -> Tensor:
    """Return a view of the tensor with its dimensions permuted.

    Args:
        *dims: Desired ordering of dimension indices.

    Returns:
        Permuted `Tensor`.
    """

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

  def __iadd__(self, other: Tensor | int | float) -> Tensor:
    """Add `other` in-place elementwise.

    Args:
        other: Right-hand tensor or scalar operand.

    Returns:
        Updated `Tensor`.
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
    """Compute matrix product with `other`.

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
        Indexed `Tensor`.
    """

  def __iter__(self) -> Iterator[Tensor]:
    """Iterate over the first dimension of the tensor.

    Returns:
        Iterator yielding sub-tensor views.
    """

  def __call__(self, *args: Tensor) -> Tensor:
    """Invoke callable tensor proxy on positional `Tensor` arguments.

    Args:
        *args: Positional `Tensor` operands.

    Returns:
        Result `Tensor`.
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

def abs(input: Tensor) -> Tensor:
  """Compute elementwise absolute value of `input`.

  Args:
      input: Input `Tensor`.

  Returns:
      Absolute value `Tensor`.
  """

def relu(input: Tensor) -> Tensor:
  """Apply Rectified Linear Unit activation elementwise.

  Args:
      input: Input `Tensor`.

  Returns:
      Activated `Tensor`.
  """

def cat(tensors: Sequence[Tensor], dim: int = ...) -> Tensor:
  """Concatenate `tensors` along existing dimension `dim`.

  Args:
      tensors: Non-empty sequence of `Tensor` inputs.
      dim: Dimension along which tensors are concatenated.

  Returns:
      Concatenated `Tensor`.
  """

def stack(tensors: Sequence[Tensor], dim: int = ...) -> Tensor:
  """Stack `tensors` along a new dimension `dim`.

  Args:
      tensors: Sequence of `Tensor` inputs to join.
      dim: Dimension to insert.

  Returns:
      Stacked `Tensor`.
  """

def split(
  tensor: Tensor,
  split_size_or_sections: int | Sequence[int],
  dim: int = ...,
) -> Tensor:
  """Split `tensor` into chunks along `dim`.

  Args:
      tensor: Input `Tensor` to split.
      split_size_or_sections: Size of single chunk or list of sizes for each chunk.
      dim: Dimension along which to split.

  Returns:
      Split container `Tensor`.
  """

def flatten(input: Tensor, start_dim: int = ..., end_dim: int = ...) -> Tensor:
  """Flatten `input` by reshaping dimensions from `start_dim` to `end_dim`.

  Args:
      input: Input `Tensor`.
      start_dim: First dimension to flatten.
      end_dim: Last dimension to flatten.

  Returns:
      Flattened `Tensor`.
  """

def einsum(equation: str, *operands: Tensor) -> Tensor:
  """Sum the product of `operands` elements along dimensions specified by `equation`.

  Args:
      equation: Einstein summation subscript specification.
      *operands: Input `Tensor` operands.

  Returns:
      Contracted `Tensor`.
  """

def mean(
  input: Tensor,
  dim: int | Sequence[int] | None = ...,
  keepdim: bool = ...,
) -> Tensor:
  """Compute the mean value of `input` globally or along `dim`.

  Args:
      input: Input `Tensor`.
      dim: Optional dimension or sequence of dimensions to reduce.
      keepdim: Whether the output tensor retains reduced dimensions of size 1.

  Returns:
      Mean `Tensor`.
  """

def permute(input: Tensor, dims: Sequence[int]) -> Tensor:
  """Return a view of `input` with its dimensions permuted according to `dims`.

  Args:
      input: Input `Tensor`.
      dims: Desired ordering of dimensions.

  Returns:
      Permuted `Tensor`.
  """

def from_numpy(ndarray: RuntimeTensorOrValue) -> Tensor:
  """Create a `Tensor` from a NumPy `ndarray` or runtime value.

  Args:
      ndarray: Host NumPy array or runtime value.

  Returns:
      Constructed `Tensor`.
  """

def tensor(data: RuntimeTensorOrValue) -> Tensor:
  """Construct a `Tensor` copying `data`.

  Args:
      data: Scalar, sequence, or array-like input data.

  Returns:
      Constructed `Tensor`.
  """

__all__ = [
  "Tensor",
  "abs",
  "cat",
  "einsum",
  "flatten",
  "from_numpy",
  "mean",
  "nn",
  "optim",
  "permute",
  "relu",
  "split",
  "stack",
  "tensor",
  "utils",
]
