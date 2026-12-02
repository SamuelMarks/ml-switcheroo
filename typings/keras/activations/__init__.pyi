"""Strict type stubs for `keras.activations`."""

from keras import KerasTensor

def relu(x: KerasTensor) -> KerasTensor:
  """Apply Rectified Linear Unit activation to `x`.

  Args:
      x: Input `KerasTensor`.

  Returns:
      Activated `KerasTensor`.
  """

def gelu(x: KerasTensor, approximate: bool = ...) -> KerasTensor:
  """Apply Gaussian Error Linear Unit activation to `x`.

  Args:
      x: Input `KerasTensor`.
      approximate: Whether to enable tanh approximation.

  Returns:
      Activated `KerasTensor`.
  """

__all__ = [
  "gelu",
  "relu",
]
