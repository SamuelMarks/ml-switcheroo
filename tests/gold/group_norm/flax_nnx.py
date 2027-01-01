"""Test suite for the Flax Nnx module."""

import jax.numpy as jnp
from flax import nnx


class GNModel(nnx.Module):
  """Minimal `nnx.Module` test double used in flax NNX tests."""

  def __init__(self, num_groups: int, num_channels: int, rngs: jnp.ndarray) -> None:
    """Initializes the GNModel instance.

    Args:
        num_groups: Input `num_groups` parameter value (`int`).
        num_channels: Input `num_channels` parameter value (`int`).
        rngs: Flax NNX Rngs container for stochastic parameter initialization.
    """
    self.gn = nnx.GroupNorm(num_groups=num_groups, rngs=rngs)

  def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
    """Executes the callable instance.

    Args:
        x: Primary input tensor or array operand.

    Returns:
        Output tensor or value computed by the forward pass.
    """
    return self.gn(x)
