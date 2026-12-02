"""Strict type stubs for `keras.optimizers`."""

from collections.abc import Iterable

from keras import KerasTensor

class Optimizer(KerasTensor):
  """Base class for Keras optimizers."""

  def __init__(self, learning_rate: float = ...) -> None:
    """Initialize base `Optimizer`.

    Args:
        learning_rate: Scalar step size.
    """

  def apply_gradients(
    self,
    grads_and_vars: Iterable[tuple[KerasTensor, KerasTensor]],
  ) -> None:
    """Apply `(gradient, variable)` pairs to trainable model parameters.

    Args:
        grads_and_vars: Iterable of `(gradient, variable)` pairs.
    """

class Adam(Optimizer):
  """Adam optimizer for Keras models."""

  def __init__(
    self,
    learning_rate: float = ...,
    beta_1: float = ...,
    beta_2: float = ...,
    epsilon: float = ...,
  ) -> None:
    """Initialize `Adam` optimizer.

    Args:
        learning_rate: Scalar learning rate.
        beta_1: Exponential decay rate for first moment estimates.
        beta_2: Exponential decay rate for second moment estimates.
        epsilon: Small constant for numerical stability.
    """

__all__ = [
  "Adam",
  "Optimizer",
]
