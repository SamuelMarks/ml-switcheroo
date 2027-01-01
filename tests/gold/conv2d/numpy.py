"""Test suite for the Numpy module."""

import numpy as np
import numpy.typing


class ConvModel:
  """Sentinel `ConvModel` fixture class used in numpy tests."""

  def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
    """Initializes the ConvModel instance.

    Args:
        in_channels: Number of input convolution channels.
        out_channels: Number of output convolution channels.
        kernel_size: Convolution or pooling spatial kernel size.
    """
    self.weight = np.random.randn(kernel_size, kernel_size, in_channels, out_channels) / np.sqrt(
      in_channels * kernel_size * kernel_size
    )
    self.bias = np.zeros(out_channels)

  def __call__(self, x: np.typing.NDArray[np.float64]) -> np.typing.NDArray[np.float64]:
    """Executes the callable instance.

    Args:
        x: Primary input tensor or array operand.

    Returns:
        Output tensor or value computed by the forward pass.
    """
    (batch_size, height, width, _) = x.shape
    (kernel_h, kernel_w, _, out_c) = self.weight.shape
    out_h = height - kernel_h + 1
    out_w = width - kernel_w + 1
    out = np.zeros((batch_size, out_h, out_w, out_c))
    for i in range(out_h):
      for j in range(out_w):
        region = x[:, i : i + kernel_h, j : j + kernel_w, :]
        out[:, i, j, :] = np.tensordot(region, self.weight, axes=([1, 2, 3], [0, 1, 2])) + self.bias
    return out
