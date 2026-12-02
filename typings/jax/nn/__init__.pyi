"""Strict type stubs for `jax.nn`."""

from jax import Array

def relu(x: Array) -> Array:
  """Compute the Rectified Linear Unit activation elementwise.

  Args:
      x: Input `Array`.

  Returns:
      Activated `Array`.
  """

def gelu(x: Array, approximate: bool = ...) -> Array:
  """Compute the Gaussian Error Linear Unit activation function.

  Args:
      x: Input `Array`.
      approximate: Whether to use the tanh approximation.

  Returns:
      Activated `Array`.
  """

def log_softmax(x: Array, axis: int = ...) -> Array:
  """Compute log-softmax along `axis`.

  Args:
      x: Input `Array`.
      axis: Axis along which log-softmax is computed.

  Returns:
      Normalized log-probability `Array`.
  """

__all__ = [
  "gelu",
  "log_softmax",
  "relu",
]
