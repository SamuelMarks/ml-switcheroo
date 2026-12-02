"""Strict type stubs for `tensorflow.nn`."""

from tensorflow import Tensor

def relu(features: Tensor) -> Tensor:
  """Compute Rectified Linear Unit activation `max(features, 0)`.

  Args:
      features: Input `Tensor`.

  Returns:
      Activated `Tensor`.
  """

def gelu(features: Tensor, approximate: bool = ...) -> Tensor:
  """Compute Gaussian Error Linear Unit activation.

  Args:
      features: Input `Tensor`.
      approximate: Whether to compute tanh-based approximation.

  Returns:
      Activated `Tensor`.
  """

__all__ = [
  "gelu",
  "relu",
]
