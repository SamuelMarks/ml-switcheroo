"""Strict type stubs for `praxis.optimizers`."""

import jax.numpy as jnp

class _AdamHParams:
  """Callable HParams factory for `praxis.optimizers.Adam`."""

  def __call__(self, *, learning_rate: float = ...) -> jnp.ndarray:
    """Create an Adam optimizer hyperparameter template.

    Args:
        learning_rate: Scalar learning rate step size.

    Returns:
        Configured optimizer template handle.
    """

class Adam:
  """Typed stub for `praxis.optimizers.Adam`.

  Attributes:
      HParams: Hyperparameter factory for `Adam`.
  """

  HParams: _AdamHParams

__all__ = [
  "Adam",
]
