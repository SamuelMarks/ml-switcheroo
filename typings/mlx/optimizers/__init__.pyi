"""Strict type stubs for `mlx.optimizers`."""

from typing import TypeVar

import typing_extensions
from mlx.core import array

_GradTreeT = TypeVar("_GradTreeT")

class Optimizer(array):
  """Base class for MLX optimizers.

  Attributes:
      state: Optimizer state dictionary.
  """

  state: dict[str, array]

  def __init__(self) -> None:
    """Initialize base `Optimizer`."""

  @typing_extensions.override
  def update(self, model: array, gradients: array) -> None:
    """Apply `gradients` to `model` parameters.

    Args:
        model: Target model handle.
        gradients: Computed parameter gradients.
    """

class Adam(Optimizer):
  """Adam optimizer for MLX models."""

  def __init__(
    self,
    learning_rate: float = ...,
    betas: tuple[float, float] = ...,
    eps: float = ...,
  ) -> None:
    """Initialize `Adam` optimizer.

    Args:
        learning_rate: Step size learning rate.
        betas: Exponential decay rates for first and second moments.
        eps: Numerical stability epsilon.
    """

def clip_grad_norm(
  grads: _GradTreeT,
  max_norm: float,
) -> tuple[_GradTreeT, array]:
  """Clip global L2 norm of gradient tree `grads` to `max_norm`.

  Args:
      grads: Gradient dictionary or PyTree structure.
      max_norm: Maximum global norm threshold.

  Returns:
      Tuple `(clipped_grads, total_norm)`.
  """

__all__ = [
  "Adam",
  "Optimizer",
  "clip_grad_norm",
]
