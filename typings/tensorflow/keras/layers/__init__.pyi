"""Strict type stubs for `tensorflow.keras.layers`."""

from collections.abc import Sequence

from tensorflow import Tensor

class Layer:
  """Base class for `tf.keras.layers.Layer`."""

  def __init__(self) -> None:
    """Initialize base `Layer`."""

  def __call__(
    self,
    inputs: Tensor,
    *args: Tensor,
    training: bool | None = ...,
    key: Tensor | None = ...,
    attention_mask: Tensor | None = ...,
  ) -> Tensor:
    """Apply layer transformation to `inputs`.

    Args:
        inputs: Primary input `Tensor`.
        *args: Additional positional `Tensor` operands.
        training: Optional training-mode boolean flag.
        key: Optional attention key `Tensor`.
        attention_mask: Optional attention mask `Tensor`.

    Returns:
        Transformed `Tensor`.
    """

class InputLayer(Layer):
  """Entry-point input specification layer for sequential models."""

  def __init__(self, input_shape: Sequence[int | None]) -> None:
    """Initialize `InputLayer`.

    Args:
        input_shape: Unbatched input tensor shape tuple.
    """

class BatchNormalization(Layer):
  """Batch normalization layer."""

  def __init__(self, axis: int = ..., momentum: float = ..., epsilon: float = ...) -> None:
    """Initialize `BatchNormalization` layer.

    Args:
        axis: Feature axis index.
        momentum: Moving average momentum.
        epsilon: Variance numerical stability epsilon.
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
        activation: Optional activation function name.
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
        kernel_size: Spatial kernel dimensions.
        strides: Spatial convolution strides.
        padding: Padding mode (`'valid'` or `'same'`).
        activation: Optional activation function name.
        input_shape: Optional unbatched input shape tuple.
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
        kernel_size: Volumetric kernel dimensions.
        strides: Volumetric convolution strides.
        padding: Padding mode (`'valid'` or `'same'`).
        activation: Optional activation function name.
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
        activation: Optional activation function name.
    """

class Dense(Layer):
  """Densely connected linear projection layer."""

  def __init__(
    self,
    units: int,
    activation: str | None = ...,
    use_bias: bool = ...,
    input_shape: Sequence[int | None] | None = ...,
  ) -> None:
    """Initialize `Dense` layer.

    Args:
        units: Number of output units.
        activation: Optional activation identifier.
        use_bias: Whether to learn an additive bias vector.
        input_shape: Optional unbatched input shape tuple.
    """

class Dropout(Layer):
  """Stochastic dropout regularization layer."""

  def __init__(self, rate: float) -> None:
    """Initialize `Dropout` layer.

    Args:
        rate: Fraction of input units to drop.
    """

class Embedding(Layer):
  """Token embedding lookup layer."""

  def __init__(self, input_dim: int, output_dim: int) -> None:
    """Initialize `Embedding` layer.

    Args:
        input_dim: Size of the vocabulary.
        output_dim: Dimension of dense embedding vectors.
    """

class Flatten(Layer):
  """Spatial dimension flattening layer."""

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
        groups: Number of channel groups.
        axis: Feature axis index.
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
        units: Dimensionality of hidden state space.
        return_sequences: Whether to return the full output sequence.
        return_state: Whether to return final hidden and cell states.
    """

class LayerNormalization(Layer):
  """Layer normalization layer."""

  def __init__(self, axis: int = ..., epsilon: float = ...) -> None:
    """Initialize `LayerNormalization` layer.

    Args:
        axis: Feature axis or axes to normalize.
        epsilon: Variance stability epsilon.
    """

class MaxPooling2D(Layer):
  """2D spatial max-pooling layer."""

  def __init__(
    self,
    pool_size: int | tuple[int, int] = ...,
    strides: int | tuple[int, int] | None = ...,
    padding: str = ...,
  ) -> None:
    """Initialize `MaxPooling2D` layer.

    Args:
        pool_size: Spatial pooling window dimensions.
        strides: Spatial pooling strides.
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
        key_dim: Attention head projection size for query and key.
        value_dim: Optional head projection size for value.
        dropout: Dropout rate applied to attention weights.
    """

class ReLU(Layer):
  """Rectified Linear Unit activation layer."""

  def __init__(self, max_value: float | None = ..., negative_slope: float = ..., threshold: float = ...) -> None:
    """Initialize `ReLU` layer.

    Args:
        max_value: Optional upper activation bound.
        negative_slope: Negative region slope factor.
        threshold: Activation threshold offset.
    """

__all__ = [
  "LSTM",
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
  "InputLayer",
  "Layer",
  "LayerNormalization",
  "MaxPooling2D",
  "MultiHeadAttention",
  "ReLU",
]
