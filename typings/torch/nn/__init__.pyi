"""Strict type stubs for `torch.nn`."""

from collections.abc import Iterator, Sequence

from torch import Tensor
from torch.nn import functional as functional
from torch.nn import utils as utils

class Parameter(Tensor):
  """Learnable `Tensor` subclass registered as a `Module` parameter."""

class Module:
  """Base class for all PyTorch neural network modules."""

  def __init__(self) -> None:
    """Initialize internal `Module` state."""

  def parameters(self, recurse: bool = ...) -> Iterator[Parameter]:
    """Return an iterator over module `Parameter` tensors.

    Args:
        recurse: Whether to yield parameters of submodules recursively.

    Returns:
        Iterator of `Parameter` instances.
    """

  def train(self, mode: bool = ...) -> Module:
    """Set the module in training mode.

    Args:
        mode: True for training mode, False for evaluation mode.

    Returns:
        Self `Module` instance.
    """

  def eval(self) -> Module:
    """Set the module in evaluation mode.

    Returns:
        Self `Module` instance.
    """

  def __call__(self, *args: Tensor | None, **kwargs: Tensor | bool | None) -> Tensor:
    """Invoke the module's forward hooks and `forward` computation.

    Args:
        *args: Positional input `Tensor` arguments.
        **kwargs: Keyword `Tensor` or flag arguments.

    Returns:
        Output `Tensor`.
    """

class Linear(Module):
  """Affine linear transformation `y = x A^T + b`."""

  def __init__(self, in_features: int, out_features: int, bias: bool = ...) -> None:
    """Initialize `Linear` layer.

    Args:
        in_features: Size of each input sample.
        out_features: Size of each output sample.
        bias: Whether the layer learns an additive bias.
    """

class Conv1d(Module):
  """1D convolution layer over temporal or sequence signals."""

  def __init__(
    self,
    in_channels: int,
    out_channels: int,
    kernel_size: int | tuple[int],
    stride: int | tuple[int] = ...,
    padding: int | str | tuple[int] = ...,
    dilation: int | tuple[int] = ...,
    groups: int = ...,
    bias: bool = ...,
  ) -> None:
    """Initialize `Conv1d` layer.

    Args:
        in_channels: Number of channels in the input signal.
        out_channels: Number of channels produced by the convolution.
        kernel_size: Size of the convolving kernel.
        stride: Stride of the convolution.
        padding: Padding added to both sides of the input.
        dilation: Spacing between kernel elements.
        groups: Number of blocked connections from input to output channels.
        bias: Whether to add a learnable bias to the output.
    """

class Conv2d(Module):
  """2D spatial convolution layer over image-like inputs."""

  def __init__(
    self,
    in_channels: int,
    out_channels: int,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] = ...,
    padding: int | str | tuple[int, int] = ...,
    dilation: int | tuple[int, int] = ...,
    groups: int = ...,
    bias: bool = ...,
  ) -> None:
    """Initialize `Conv2d` layer.

    Args:
        in_channels: Number of channels in the input image.
        out_channels: Number of channels produced by the convolution.
        kernel_size: Size of the 2D convolving kernel.
        stride: Stride of the convolution.
        padding: Padding added to all four sides of the input.
        dilation: Spacing between kernel elements.
        groups: Number of blocked connections from input to output channels.
        bias: Whether to add a learnable bias to the output.
    """

class Conv3d(Module):
  """3D volumetric convolution layer."""

  def __init__(
    self,
    in_channels: int,
    out_channels: int,
    kernel_size: int | tuple[int, int, int],
    stride: int | tuple[int, int, int] = ...,
    padding: int | str | tuple[int, int, int] = ...,
    dilation: int | tuple[int, int, int] = ...,
    groups: int = ...,
    bias: bool = ...,
  ) -> None:
    """Initialize `Conv3d` layer.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Size of the 3D convolving kernel.
        stride: Stride of the convolution.
        padding: Volumetric padding specification.
        dilation: Spacing between kernel elements.
        groups: Channel group count.
        bias: Whether to add a learnable bias to the output.
    """

class ConvTranspose2d(Module):
  """2D transposed convolution operator."""

  def __init__(
    self,
    in_channels: int,
    out_channels: int,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] = ...,
    padding: int | tuple[int, int] = ...,
    output_padding: int | tuple[int, int] = ...,
    groups: int = ...,
    bias: bool = ...,
  ) -> None:
    """Initialize `ConvTranspose2d` layer.

    Args:
        in_channels: Number of channels in the input image.
        out_channels: Number of channels produced by the convolution.
        kernel_size: Size of the convolving kernel.
        stride: Stride of the convolution.
        padding: Zero-padding parameter.
        output_padding: Additional size added to one side of each output dimension.
        groups: Number of blocked channel connections.
        bias: Whether to add a learnable bias to the output.
    """

class BatchNorm2d(Module):
  """2D batch normalization over a 4D `(N, C, H, W)` input."""

  def __init__(self, num_features: int, eps: float = ..., momentum: float = ...) -> None:
    """Initialize `BatchNorm2d` layer.

    Args:
        num_features: Channel count `C` from an expected input of size `(N, C, H, W)`.
        eps: Value added to the denominator for numerical stability.
        momentum: Value used for the `running_mean` and `running_var` computation.
    """

class GroupNorm(Module):
  """Group normalization over a mini-batch of inputs."""

  def __init__(self, num_groups: int, num_channels: int, eps: float = ..., affine: bool = ...) -> None:
    """Initialize `GroupNorm` layer.

    Args:
        num_groups: Number of groups to separate the channels into.
        num_channels: Number of channels expected in input.
        eps: Value added to the denominator for numerical stability.
        affine: Whether this module has learnable per-channel affine parameters.
    """

class LayerNorm(Module):
  """Layer normalization over the trailing dimensions of the input."""

  def __init__(self, normalized_shape: int | Sequence[int], eps: float = ...) -> None:
    """Initialize `LayerNorm` layer.

    Args:
        normalized_shape: Input shape from an expected input of trailing size.
        eps: Value added to the denominator for numerical stability.
    """

class Dropout(Module):
  """Stochastic elementwise zeroing regularization layer."""

  def __init__(self, p: float = ..., inplace: bool = ...) -> None:
    """Initialize `Dropout` layer.

    Args:
        p: Probability of an element to be zeroed.
        inplace: Whether to perform this operation in-place.
    """

class Embedding(Module):
  """Lookup table storing embeddings of a fixed dictionary and size."""

  def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
    """Initialize `Embedding` table.

    Args:
        num_embeddings: Size of the dictionary of embeddings.
        embedding_dim: Size of each embedding vector.
    """

class Flatten(Module):
  """Contiguous range of dims flattened into a tensor."""

  def __init__(self, start_dim: int = ..., end_dim: int = ...) -> None:
    """Initialize `Flatten` module.

    Args:
        start_dim: First dim to flatten.
        end_dim: Last dim to flatten.
    """

class MaxPool2d(Module):
  """2D spatial max pooling over an input signal."""

  def __init__(
    self,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = ...,
  ) -> None:
    """Initialize `MaxPool2d` layer.

    Args:
        kernel_size: Size of the window to take a max over.
        stride: Stride of the window (defaults to `kernel_size`).
    """

class ReLU(Module):
  """Rectified Linear Unit activation module."""

  def __init__(self, inplace: bool = ...) -> None:
    """Initialize `ReLU` module.

    Args:
        inplace: Whether to compute activation in-place.
    """

class GELU(Module):
  """Gaussian Error Linear Unit activation module."""

  def __init__(self, approximate: str = ...) -> None:
    """Initialize `GELU` module.

    Args:
        approximate: GELU approximation algorithm (`'none'` or `'tanh'`).
    """

class CrossEntropyLoss(Module):
  """Cross-entropy criterion combining `LogSoftmax` and `NLLLoss`."""

  def __init__(self) -> None:
    """Initialize `CrossEntropyLoss` criterion."""

class Sequential(Module):
  """Sequential container of `Module` layers."""

  def __init__(self, *args: Module) -> None:
    """Initialize `Sequential` module container.

    Args:
        *args: Ordered `Module` instances to chain.
    """

class MultiheadAttention(Module):
  """Multi-head scaled dot-product attention module."""

  def __init__(
    self,
    embed_dim: int,
    num_heads: int,
    dropout: float = ...,
    bias: bool = ...,
    batch_first: bool = ...,
  ) -> None:
    """Initialize `MultiheadAttention` module.

    Args:
        embed_dim: Total dimension of the model.
        num_heads: Number of parallel attention heads.
        dropout: Dropout probability on `attn_output_weights`.
        bias: Whether to add bias to input/output projection layers.
        batch_first: Whether input and output tensors are `(batch, seq, feature)`.
    """

class LSTM(Module):
  """Multi-layer Long Short-Term Memory (LSTM) RNN module."""

  def __init__(
    self,
    input_size: int,
    hidden_size: int,
    num_layers: int = ...,
    batch_first: bool = ...,
  ) -> None:
    """Initialize `LSTM` module.

    Args:
        input_size: Number of expected features in the input `x`.
        hidden_size: Number of features in the hidden state `h`.
        num_layers: Number of recurrent layers.
        batch_first: Whether input and output tensors are `(batch, seq, feature)`.
    """

__all__ = [
  "GELU",
  "LSTM",
  "BatchNorm2d",
  "Conv1d",
  "Conv2d",
  "Conv3d",
  "ConvTranspose2d",
  "CrossEntropyLoss",
  "Dropout",
  "Embedding",
  "Flatten",
  "GroupNorm",
  "LayerNorm",
  "Linear",
  "MaxPool2d",
  "Module",
  "MultiheadAttention",
  "Parameter",
  "ReLU",
  "Sequential",
  "functional",
  "utils",
]
