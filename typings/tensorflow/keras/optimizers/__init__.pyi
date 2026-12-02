"""Strict type stubs for `tensorflow.keras.optimizers`."""

from collections.abc import Iterable

from tensorflow import Tensor

class Optimizer(Tensor):
  """Base class for `tf.keras.optimizers.Optimizer`."""

  def __init__(
    self,
    learning_rate: float = ...,
    global_clipnorm: float | None = ...,
  ) -> None:
    """Initialize base `Optimizer`.

    Args:
        learning_rate: Step size scalar learning rate.
        global_clipnorm: Optional global L2 norm clipping threshold.
    """

  def apply_gradients(
    self,
    grads_and_vars: Iterable[tuple[Tensor, Tensor]],
  ) -> None:
    """Apply `(gradient, variable)` updates to trainable parameters.

    Args:
        grads_and_vars: Iterable of `(gradient, variable)` pairs.
    """

class Adam(Optimizer):
  """Adam optimizer for `tf.keras` models."""

  def __init__(
    self,
    learning_rate: float = ...,
    beta_1: float = ...,
    beta_2: float = ...,
    epsilon: float = ...,
    global_clipnorm: float | None = ...,
  ) -> None:
    """Initialize `Adam` optimizer.

    Args:
        learning_rate: Step size scalar learning rate.
        beta_1: Exponential decay rate for first moment estimates.
        beta_2: Exponential decay rate for second moment estimates.
        epsilon: Small constant for numerical stability.
        global_clipnorm: Optional global L2 norm clipping threshold.
    """

__all__ = [
  "Adam",
  "Optimizer",
]
