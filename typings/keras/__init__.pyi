"""Strict type stubs for `keras`."""

from collections.abc import Iterator, Sequence
from typing import TypeVar

import typing_extensions
from keras import activations as activations
from keras import layers as layers
from keras import losses as losses
from keras import ops as ops
from keras import optimizers as optimizers

_SliceIndex = slice[int | None, int | None, int | None]
_EqOperandT = TypeVar("_EqOperandT")

class KerasTensor:
  """Symbolic or backend-agnostic tensor stub for `keras.KerasTensor`.

  Attributes:
      shape: Tuple of tensor dimensions.
      dtype: Canonical element dtype name.
  """

  shape: tuple[int, ...]
  dtype: str

  def __neg__(self) -> KerasTensor:
    """Negate tensor elementwise.

    Returns:
        Negated `KerasTensor`.
    """

  def __add__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Add `other` elementwise.

    Args:
        other: Right-hand tensor or scalar operand.

    Returns:
        Sum `KerasTensor`.
    """

  def __radd__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Add `self` to `other` elementwise.

    Args:
        other: Left-hand tensor or scalar operand.

    Returns:
        Sum `KerasTensor`.
    """

  def __sub__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Subtract `other` elementwise.

    Args:
        other: Right-hand tensor or scalar operand.

    Returns:
        Difference `KerasTensor`.
    """

  def __rsub__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Subtract `self` from `other` elementwise.

    Args:
        other: Left-hand tensor or scalar operand.

    Returns:
        Difference `KerasTensor`.
    """

  def __mul__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Multiply by `other` elementwise.

    Args:
        other: Right-hand tensor or scalar operand.

    Returns:
        Product `KerasTensor`.
    """

  def __rmul__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Multiply `other` by `self` elementwise.

    Args:
        other: Left-hand tensor or scalar operand.

    Returns:
        Product `KerasTensor`.
    """

  def __truediv__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Divide by `other` elementwise.

    Args:
        other: Right-hand tensor or scalar divisor.

    Returns:
        Quotient `KerasTensor`.
    """

  def __rtruediv__(self, other: KerasTensor | int | float) -> KerasTensor:
    """Divide `other` by `self` elementwise.

    Args:
        other: Left-hand tensor or scalar dividend.

    Returns:
        Quotient `KerasTensor`.
    """

  def __matmul__(self, other: KerasTensor) -> KerasTensor:
    """Compute matrix product with `other`.

    Args:
        other: Right-hand `KerasTensor` operand.

    Returns:
        Matrix product `KerasTensor`.
    """

  def __getitem__(self, idx: int | _SliceIndex | tuple[int | _SliceIndex, ...]) -> KerasTensor:
    """Index or slice into the tensor.

    Args:
        idx: Integer, slice, or tuple of indices.

    Returns:
        Sliced `KerasTensor`.
    """

  def __iter__(self) -> Iterator[KerasTensor]:
    """Iterate over leading tensor axis.

    Returns:
        Iterator over sub-tensor slices.
    """

  def __call__(self, *args: KerasTensor) -> KerasTensor:
    """Invoke callable handle on positional `KerasTensor` arguments.

    Args:
        *args: Positional `KerasTensor` arguments.

    Returns:
        Output `KerasTensor`.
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

def Input(*, shape: Sequence[int | None], dtype: str | None = ...) -> KerasTensor:
  """Instantiate a symbolic Keras `Input` tensor.

  Args:
      shape: Unbatched input tensor shape tuple.
      dtype: Optional tensor dtype string.

  Returns:
      Symbolic `KerasTensor`.
  """

class Model:
  """Base class for Keras models.

  Attributes:
      trainable_variables: List of trainable `KerasTensor` variables.
  """

  trainable_variables: list[KerasTensor]

  def __init__(
    self,
    inputs: KerasTensor | None = ...,
    outputs: KerasTensor | None = ...,
  ) -> None:
    """Initialize a functional or subclassed Keras `Model`.

    Args:
        inputs: Optional functional graph input `KerasTensor`.
        outputs: Optional functional graph output `KerasTensor`.
    """

  def __call__(
    self,
    inputs: KerasTensor,
    *,
    training: bool | None = ...,
  ) -> KerasTensor:
    """Run forward pass of the model on `inputs`.

    Args:
        inputs: Input `KerasTensor`.
        training: Whether to execute in training mode.

    Returns:
        Output `KerasTensor`.
    """

class Sequential(Model):
  """Sequential stack of Keras layers."""

  def __init__(self, layers_list: Sequence[layers.Layer | KerasTensor] = ...) -> None:
    """Initialize `Sequential` model from `layers_list`.

    Args:
        layers_list: Ordered sequence of Keras layers or input tensors.
    """

Layer = layers.Layer

__all__ = [
  "Input",
  "KerasTensor",
  "Layer",
  "Model",
  "Sequential",
  "activations",
  "layers",
  "losses",
  "ops",
  "optimizers",
]
