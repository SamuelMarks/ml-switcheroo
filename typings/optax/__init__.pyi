"""Strict type stubs for `optax`."""

from typing import TypeVar

import typing_extensions
from jax import Array

_ParamsT = TypeVar("_ParamsT")

class OptState(Array):
  """Typed stub for Optax optimizer transformation state."""

class GradientTransformation(Array):
  """Typed stub for `optax.GradientTransformation`."""

  def init(self, params: _ParamsT) -> OptState:
    """Initialize optimizer state from `params`.

    Args:
        params: Parameter array or PyTree structure.

    Returns:
        Initialized `OptState`.
    """

  @typing_extensions.override
  def update(
    self,
    updates: _ParamsT,
    state: Array | None = ...,
    params: _ParamsT | None = ...,
  ) -> tuple[_ParamsT, OptState]:
    """Transform gradient `updates` and advance optimizer `state`.

    Args:
        updates: Gradient array or PyTree matching `params`.
        state: Current optimizer state.
        params: Optional current parameter PyTree.

    Returns:
        Tuple `(transformed_updates, new_state)`.
    """

def adam(
  learning_rate: float,
  b1: float = ...,
  b2: float = ...,
  eps: float = ...,
) -> GradientTransformation:
  """Construct an Adam `GradientTransformation`.

  Args:
      learning_rate: Step size scalar learning rate.
      b1: Exponential decay rate for first moment estimates.
      b2: Exponential decay rate for second moment estimates.
      eps: Numerical stability constant added to denominator.

  Returns:
      Configured Adam `GradientTransformation`.
  """

def clip_by_global_norm(max_norm: float) -> GradientTransformation:
  """Construct a global-norm gradient clipping transformation.

  Args:
      max_norm: Maximum global L2 norm threshold.

  Returns:
      Configured clipping `GradientTransformation`.
  """

def chain(*args: GradientTransformation) -> GradientTransformation:
  """Compose a sequence of `GradientTransformation` stages sequentially.

  Args:
      *args: Ordered `GradientTransformation` stages to apply.

  Returns:
      Chained `GradientTransformation`.
  """

def softmax_cross_entropy_with_integer_labels(
  logits: Array,
  labels: Array,
) -> Array:
  """Compute per-example softmax cross-entropy loss for integer class `labels`.

  Args:
      logits: Unnormalized log-probability `Array`.
      labels: Integer ground-truth target `Array`.

  Returns:
      Elementwise cross-entropy loss `Array`.
  """

__all__ = [
  "GradientTransformation",
  "OptState",
  "adam",
  "chain",
  "clip_by_global_norm",
  "softmax_cross_entropy_with_integer_labels",
]
