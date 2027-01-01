"""Test suite for the Flax Nnx module."""

import jax.numpy as jnp
from flax import nnx


class FlattenModel(nnx.Module):
  """Minimal `nnx.Module` test double used in flax NNX tests."""

  def __init__(self, start_dim: int = 1) -> None:
    """Initializes the FlattenModel instance.

    Args:
        start_dim: Input `start_dim` parameter value (`int`).
    """
    self.start_dim = start_dim

  def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
    """Executes the callable instance.

    Args:
        x: Primary input tensor or array operand.

    Returns:
        Output tensor or value computed by the forward pass.
    """
    batch_shape = x.shape[: self.start_dim]
    return x.reshape((*batch_shape, -1))
