"""Strict type stubs for `torch.optim`."""

from collections.abc import Iterable

from torch import Tensor
from torch.nn import Parameter

class Optimizer:
  """Base class for all PyTorch optimizers."""

  def zero_grad(self, set_to_none: bool = ...) -> None:
    """Reset the gradients of all optimized `Tensor` parameters.

    Args:
        set_to_none: Instead of setting to zero, set the grads to `None`.
    """

  def step(self) -> float | None:
    """Perform a single optimization parameter update step.

    Returns:
        Optional loss float when evaluated with a closure.
    """

class Adam(Optimizer, Tensor):
  """Adam optimization algorithm implementation."""

  def __init__(self, params: Iterable[Parameter], lr: float = ...) -> None:
    """Initialize `Adam` optimizer.

    Args:
        params: Iterable of `Parameter` tensors to optimize.
        lr: Learning rate scalar.
    """

__all__ = [
  "Adam",
  "Optimizer",
]
