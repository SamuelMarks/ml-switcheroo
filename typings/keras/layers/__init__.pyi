"""Strict type stubs for `keras.layers`."""

from collections.abc import Sequence

from keras import KerasTensor

class Layer:
  """Base class for Keras neural network layers.

  Attributes:
      kernel: Primary learnable weight `KerasTensor` of the layer.
      bias: Optional learnable bias `KerasTensor` of the layer.
  """

  kernel: KerasTensor
  bias: KerasTensor

  def __init__(self) -> None:
    """Initialize base `Layer`."""

  def __call__(
    self,
    inputs: KerasTensor,
    *args: KerasTensor,
    training: bool | None = ...,
    key: KerasTensor | None = ...,
    attention_mask: KerasTensor | None = ...,
  ) -> KerasTensor:
    """Apply the layer to `inputs`.

    Args:
        inputs: Primary input `KerasTensor`.
        *args: Additional positional `KerasTensor` operands.
        training: Optional training-mode boolean flag.
        key: Optional attention key `KerasTensor`.
        attention_mask: Optional attention mask `KerasTensor`.

    Returns:
        Output `KerasTensor`.
    """

def Input(*, shape: Sequence[int | None], dtype: str | None = ...) -> KerasTensor:
  """Create a symbolic Keras `Input` tensor.

  Args:
      shape: Unbatched shape tuple.
      dtype: Optional element dtype string.

  Returns:
      Symbolic `KerasTensor`.
  """

class Activation(Layer):
  """Elementwise activation wrapper layer."""

  def __init__(self, activation: str) -> None:
    """Initialize `Activation` layer.

    Args:
        activation: Canonical activation function name.
    """

class ReLU(Layer):
  """Rectified Linear Unit activation layer."""

  def __init__(self, max_value: float | None = ..., negative_slope: float = ..., threshold: float = ...) -> None:
    """Initialize `ReLU` layer.

    Args:
        max_value: Optional maximum activation saturation ceiling.
        negative_slope: Slope coefficient for negative inputs.
        threshold: Threshold value below which outputs are damped.
    """

class BatchNormalization(Layer):
  """Batch normalization layer."""

  def __init__(self, axis: int = ..., momentum: float = ..., epsilon: float = ...) -> None:
    """Initialize `BatchNormalization` layer.

    Args:
        axis: Feature axis index.
        momentum: Moving average momentum.
        epsilon: Small float added to variance for stability.
    """

class Conv1D(Layer):
  """1D convolution layer."""

  def __init__(
    self,
    filters: int,
    kernel_size: int | tuple[int],
    strides: int | tuple[int] = ...,
    padding: str = ...,
    activation: str | None = ...,
  ) -> None:
    """Initialize `Conv1D` layer.

    Args:
        filters: Number of output filters.
        kernel_size: 1D convolution window length.
        strides: Convolution stride length.
        padding: Padding mode (`'valid'` or `'same'`).
        activation: Optional activation identifier.
    """

class Conv2D(Layer):
  """2D spatial convolution layer."""

  def __init__(
    self,
    filters: int,
    kernel_size: int | tuple[int, int],
    strides: int | tuple[int, int] = ...,
    padding: str = ...,
    activation: str | None = ...,
    input_shape: Sequence[int | None] | None = ...,
  ) -> None:
    """Initialize `Conv2D` layer.

    Args:
        filters: Number of output filters.
        kernel_size: Spatial convolution window dimensions.
        strides: Spatial convolution strides.
        padding: Padding mode (`'valid'` or `'same'`).
        activation: Optional activation identifier.
        input_shape: Optional unbatched input shape specification.
    """

class Conv3D(Layer):
  """3D volumetric convolution layer."""

  def __init__(
    self,
    filters: int,
    kernel_size: int | tuple[int, int, int],
    strides: int | tuple[int, int, int] = ...,
    padding: str = ...,
    activation: str | None = ...,
  ) -> None:
    """Initialize `Conv3D` layer.

    Args:
        filters: Number of output filters.
        kernel_size: Volumetric convolution window dimensions.
        strides: Volumetric convolution strides.
        padding: Padding mode (`'valid'` or `'same'`).
        activation: Optional activation identifier.
    """

class Conv2DTranspose(Layer):
  """2D transposed convolution layer."""

  def __init__(
    self,
    filters: int,
    kernel_size: int | tuple[int, int],
    strides: int | tuple[int, int] = ...,
    padding: str = ...,
    activation: str | None = ...,
  ) -> None:
    """Initialize `Conv2DTranspose` layer.

    Args:
        filters: Number of output filters.
        kernel_size: Spatial kernel dimensions.
        strides: Spatial upsampling strides.
        padding: Padding mode (`'valid'` or `'same'`).
        activation: Optional activation identifier.
    """

class Dense(Layer):
  """Fully connected linear projection layer."""

  def __init__(
    self,
    units: int,
    activation: str | None = ...,
    use_bias: bool = ...,
    input_dim: int | None = ...,
    input_shape: Sequence[int | None] | None = ...,
  ) -> None:
    """Initialize `Dense` layer.

    Args:
        units: Number of output neurons.
        activation: Optional activation function name.
        use_bias: Whether the layer uses a bias vector.
        input_dim: Optional scalar input feature dimension.
        input_shape: Optional input tensor shape tuple.
    """

class Dropout(Layer):
  """Dropout regularization layer."""

  def __init__(self, rate: float) -> None:
    """Initialize `Dropout` layer.

    Args:
        rate: Fraction of input units to drop in `[0, 1)`.
    """

class Embedding(Layer):
  """Integer index embedding lookup layer."""

  def __init__(self, input_dim: int, output_dim: int) -> None:
    """Initialize `Embedding` layer.

    Args:
        input_dim: Vocabulary size.
        output_dim: Dense embedding dimension.
    """

class Flatten(Layer):
  """Spatial flattening layer preserving batch dimension."""

  def __init__(self, data_format: str | None = ...) -> None:
    """Initialize `Flatten` layer.

    Args:
        data_format: Optional channel layout string.
    """

class GroupNormalization(Layer):
  """Group normalization layer."""

  def __init__(self, groups: int = ..., axis: int = ..., epsilon: float = ...) -> None:
    """Initialize `GroupNormalization` layer.

    Args:
        groups: Number of groups for Group Normalization.
        axis: Channel axis index.
        epsilon: Variance stability epsilon.
    """

class LSTM(Layer):
  """Long Short-Term Memory recurrent layer."""

  def __init__(
    self,
    units: int,
    return_sequences: bool = ...,
    return_state: bool = ...,
  ) -> None:
    """Initialize `LSTM` layer.

    Args:
        units: Dimensionality of the hidden state space.
        return_sequences: Whether to return the full output sequence.
        return_state: Whether to return final hidden and cell states.
    """

class LayerNormalization(Layer):
  """Layer normalization layer."""

  def __init__(self, axis: int = ..., epsilon: float = ...) -> None:
    """Initialize `LayerNormalization` layer.

    Args:
        axis: Feature axis or axes to normalize.
        epsilon: Small constant added to variance.
    """

class MaxPooling2D(Layer):
  """2D spatial max pooling layer."""

  def __init__(
    self,
    pool_size: int | tuple[int, int] = ...,
    strides: int | tuple[int, int] | None = ...,
    padding: str = ...,
  ) -> None:
    """Initialize `MaxPooling2D` layer.

    Args:
        pool_size: Factors by which to downscale `(height, width)`.
        strides: Pooling stride values.
        padding: Padding mode (`'valid'` or `'same'`).
    """

class MultiHeadAttention(Layer):
  """Multi-head dot-product attention layer."""

  def __init__(
    self,
    num_heads: int,
    key_dim: int,
    value_dim: int | None = ...,
    dropout: float = ...,
  ) -> None:
    """Initialize `MultiHeadAttention` layer.

    Args:
        num_heads: Number of attention heads.
        key_dim: Size of each attention head for query and key.
        value_dim: Optional size of each attention head for value.
        dropout: Dropout probability applied to attention scores.
    """

__all__ = [
  "LSTM",
  "Activation",
  "BatchNormalization",
  "Conv1D",
  "Conv2D",
  "Conv2DTranspose",
  "Conv3D",
  "Dense",
  "Dropout",
  "Embedding",
  "Flatten",
  "GroupNormalization",
  "Input",
  "Layer",
  "LayerNormalization",
  "MaxPooling2D",
  "MultiHeadAttention",
  "ReLU",
]
