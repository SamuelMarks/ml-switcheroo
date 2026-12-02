"""Strict type stubs for `torch.nn.utils`."""

from collections.abc import Iterable
from typing import TypeVar

from torch import Tensor
from torch.nn import Module

_M = TypeVar("_M", bound=Module)

def clip_grad_norm_(parameters: Iterable[Tensor] | Tensor, max_norm: float) -> Tensor:
  """Clip the gradient norm of an iterable of parameters in-place.

  Args:
      parameters: Iterable of `Tensor` parameters or a single `Tensor`.
      max_norm: Maximum norm of the gradients.

  Returns:
      Total norm of the parameter gradients (viewed as a single vector).
  """

def weight_norm(module: _M, name: str = ..., dim: int = ...) -> _M:
  """Apply weight normalization reparameterization to a parameter in `module`.

  Args:
      module: Containing `Module`.
      name: Name of weight parameter to normalize.
      dim: Dimension over which to compute the norm.

  Returns:
      Reparameterized `module` with weight norm hook installed.
  """

__all__ = [
  "clip_grad_norm_",
  "weight_norm",
]
