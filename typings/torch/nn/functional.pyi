"""Strict type stubs for `torch.nn.functional`."""

from torch import Tensor

def relu(input: Tensor, inplace: bool = ...) -> Tensor:
  """Apply the rectified linear unit function elementwise.

  Args:
      input: Input `Tensor`.
      inplace: Whether to execute the operation in-place.

  Returns:
      Activated `Tensor`.
  """

def gelu(input: Tensor, approximate: str = ...) -> Tensor:
  """Apply the Gaussian Error Linear Units function elementwise.

  Args:
      input: Input `Tensor`.
      approximate: Approximation mode (`'none'` or `'tanh'`).

  Returns:
      Activated `Tensor`.
  """

def max_pool2d(
  input: Tensor,
  kernel_size: int | tuple[int, int],
  stride: int | tuple[int, int] | None = ...,
) -> Tensor:
  """Apply a 2D max pooling over an input signal.

  Args:
      input: Input `Tensor` `(N, C, H, W)`.
      kernel_size: Size of the pooling region.
      stride: Stride of the pooling operation.

  Returns:
      Max-pooled `Tensor`.
  """

def log_softmax(input: Tensor, dim: int | None = ...) -> Tensor:
  """Apply a softmax followed by a logarithm along `dim`.

  Args:
      input: Input `Tensor`.
      dim: Dimension along which `log_softmax` will be computed.

  Returns:
      Log-probability `Tensor`.
  """

__all__ = [
  "gelu",
  "log_softmax",
  "max_pool2d",
  "relu",
]
