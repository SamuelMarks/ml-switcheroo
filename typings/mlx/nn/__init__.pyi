"""Strict type stubs for `mlx.nn`."""

from collections.abc import Callable
from typing import ParamSpec

import typing_extensions
from mlx.core import array
from mlx.nn import losses as losses

_P = ParamSpec("_P")

class Module:
  """Base class for MLX neural network modules."""

  def parameters(self) -> dict[str, array]:
    """Return dictionary of module parameters.

    Returns:
        Mapping from parameter names to `array` values.
    """

class Linear(Module):
  """Affine linear transformation module.

  Attributes:
      weight: Learnable projection matrix `array`.
      bias: Learnable bias vector `array`.
  """

  weight: array
  bias: array

  def __init__(
    self,
    input_dims: int | array,
    output_dims: int | array,
    bias: bool = ...,
  ) -> None:
    """Initialize `Linear` layer.

    Args:
        input_dims: Input feature dimension.
        output_dims: Output feature dimension.
        bias: Whether to learn an additive bias vector.
    """

  def __call__(self, x: array) -> array:
    """Apply linear projection to `x`.

    Args:
        x: Input `array`.

    Returns:
        Projected `array`.
    """

class Conv2d(Module):
  """2D spatial convolution module."""

  def __init__(
    self,
    in_channels: int | array,
    out_channels: int | array,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] = ...,
    padding: int | tuple[int, int] = ...,
    dilation: int | tuple[int, int] = ...,
    bias: bool = ...,
  ) -> None:
    """Initialize `Conv2d` layer.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Spatial filter size.
        stride: Convolution stride.
        padding: Spatial zero-padding amount.
        dilation: Filter dilation factor.
        bias: Whether to include a learnable bias.
    """

  def __call__(self, x: array) -> array:
    """Apply 2D convolution to `x`.

    Args:
        x: Input `array`.

    Returns:
        Convolved `array`.
    """

class BatchNorm(Module):
  """Batch normalization module."""

  def __init__(
    self,
    num_features: int | array,
    eps: float = ...,
    momentum: float = ...,
    affine: bool = ...,
  ) -> None:
    """Initialize `BatchNorm` layer.

    Args:
        num_features: Number of feature channels.
        eps: Numerical stability epsilon.
        momentum: Running statistics momentum.
        affine: Whether to learn affine scale and shift parameters.
    """

  def __call__(self, x: array) -> array:
    """Normalize `x` across batch statistics.

    Args:
        x: Input `array`.

    Returns:
        Batch-normalized `array`.
    """

class LayerNorm(Module):
  """Layer normalization module."""

  def __init__(
    self,
    dims: int | array,
    eps: float = ...,
    affine: bool = ...,
  ) -> None:
    """Initialize `LayerNorm` layer.

    Args:
        dims: Feature dimension to normalize.
        eps: Numerical stability epsilon.
        affine: Whether to include learnable affine parameters.
    """

  def __call__(self, x: array) -> array:
    """Apply layer normalization to `x`.

    Args:
        x: Input `array`.

    Returns:
        Layer-normalized `array`.
    """

class GroupNorm(Module):
  """Group normalization module."""

  def __init__(
    self,
    num_groups: int,
    dims: int | array,
    eps: float = ...,
    affine: bool = ...,
    pytorch_compatible: bool = ...,
  ) -> None:
    """Initialize `GroupNorm` layer.

    Args:
        num_groups: Number of channel groups.
        dims: Total number of channels.
        eps: Numerical stability epsilon.
        affine: Whether to learn per-channel affine parameters.
        pytorch_compatible: Whether to match PyTorch group norm layout semantics.
    """

  def __call__(self, x: array) -> array:
    """Apply group normalization to `x`.

    Args:
        x: Input `array`.

    Returns:
        Group-normalized `array`.
    """

class Dropout(Module):
  """Stochastic dropout regularization module."""

  def __init__(self, p: float = ...) -> None:
    """Initialize `Dropout` layer.

    Args:
        p: Probability of zeroing an element.
    """

  def __call__(self, x: array) -> array:
    """Apply dropout to `x`.

    Args:
        x: Input `array`.

    Returns:
        Regularized `array`.
    """

class Embedding(Module):
  """Token embedding lookup table module."""

  def __init__(self, num_embeddings: int, dims: int) -> None:
    """Initialize `Embedding` table.

    Args:
        num_embeddings: Vocabulary size.
        dims: Embedding vector dimension.
    """

  def __call__(self, x: array) -> array:
    """Look up embeddings for integer indices `x`.

    Args:
        x: Token index `array`.

    Returns:
        Embedded `array`.
    """

class GELU(Module):
  """Gaussian Error Linear Unit activation module."""

  def __init__(self, approx: str = ...) -> None:
    """Initialize `GELU` module.

    Args:
        approx: Approximation mode (`'none'`, `'precise'`, `'fast'`).
    """

  def __call__(self, x: array) -> array:
    """Apply GELU activation to `x`.

    Args:
        x: Input `array`.

    Returns:
        Activated `array`.
    """

class MaxPool2d(Module):
  """2D spatial max-pooling module."""

  def __init__(
    self,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = ...,
    padding: int | tuple[int, int] = ...,
  ) -> None:
    """Initialize `MaxPool2d` layer.

    Args:
        kernel_size: Pooling window spatial size.
        stride: Pooling window stride.
        padding: Spatial padding size.
    """

  def __call__(self, x: array) -> array:
    """Apply 2D max pooling to `x`.

    Args:
        x: Input `array`.

    Returns:
        Pooled `array`.
    """

class MultiHeadAttention(Module):
  """Multi-head scaled dot-product attention module."""

  def __init__(self, dims: int, num_heads: int, bias: bool = ...) -> None:
    """Initialize `MultiHeadAttention` layer.

    Args:
        dims: Model embedding dimension.
        num_heads: Number of parallel attention heads.
        bias: Whether projection layers use bias.
    """

  def __call__(
    self,
    queries: array,
    keys: array,
    values: array,
    mask: array | None = ...,
  ) -> array:
    """Compute multi-head attention over `(queries, keys, values)`.

    Args:
        queries: Query sequence `array`.
        keys: Key sequence `array`.
        values: Value sequence `array`.
        mask: Optional additive or boolean attention mask.

    Returns:
        Context-attended `array`.
    """

class LSTM(Module):
  """Long Short-Term Memory recurrent module."""

  def __init__(self, input_size: int, hidden_size: int, bias: bool = ...) -> None:
    """Initialize `LSTM` layer.

    Args:
        input_size: Input feature dimension.
        hidden_size: Hidden state dimension.
        bias: Whether recurrent projections include bias.
    """

  def __call__(self, x: array) -> tuple[array, tuple[array, array]]:
    """Run LSTM recurrence over sequence `x`.

    Args:
        x: Input sequence `array`.

    Returns:
        Tuple `(output_sequence, (final_hidden, final_cell))`.
    """

class Sequential(Module, array):
  """Sequential container chaining MLX modules or callables."""

  def __init__(self, *modules: Module | Callable[[array], array]) -> None:
    """Initialize `Sequential` pipeline.

    Args:
        *modules: Ordered modules or array callables.
    """

  @typing_extensions.override
  def parameters(self) -> dict[str, array]:
    """Return dictionary of sequential container parameters.

    Returns:
        Mapping from parameter names to `array` values.
    """

  @typing_extensions.override
  def __call__(self, *args: array) -> array:
    """Apply sequential layers to `args`.

    Args:
        *args: Input `array` arguments.

    Returns:
        Output `array` from the final stage.
    """

def relu(x: array) -> array:
  """Apply Rectified Linear Unit activation elementwise.

  Args:
      x: Input `array`.

  Returns:
      Activated `array`.
  """

def gelu(x: array) -> array:
  """Apply exact Gaussian Error Linear Unit activation elementwise.

  Args:
      x: Input `array`.

  Returns:
      Activated `array`.
  """

def gelu_approx(x: array) -> array:
  """Apply tanh-approximated GELU activation elementwise.

  Args:
      x: Input `array`.

  Returns:
      Activated `array`.
  """

def value_and_grad(
  model: Module | array,
  fn: Callable[_P, array],
) -> Callable[_P, tuple[array, array]]:
  """Transform `fn` into a callable returning `(value, gradients)` wrt `model`.

  Args:
      model: Target `Module` or parameter container.
      fn: Scalar loss function to differentiate.

  Returns:
      Callable returning `(loss_value, gradients)`.
  """

__all__ = [
  "GELU",
  "LSTM",
  "BatchNorm",
  "Conv2d",
  "Dropout",
  "Embedding",
  "GroupNorm",
  "LayerNorm",
  "Linear",
  "MaxPool2d",
  "Module",
  "MultiHeadAttention",
  "Sequential",
  "gelu",
  "gelu_approx",
  "losses",
  "relu",
  "value_and_grad",
]
