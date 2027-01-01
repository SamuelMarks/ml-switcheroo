"""Test suite for the Flax Nnx module."""

import jax.numpy as jnp
from flax import nnx


class BNModel(nnx.Module):
  """Minimal `nnx.Module` test double used in flax NNX tests."""

  def __init__(self, num_features: int, rngs: nnx.Rngs) -> None:
    """Initializes the BNModel instance.

    Args:
        num_features: Input `num_features` parameter value (`int`).
        rngs: Flax NNX Rngs container for stochastic parameter initialization.
    """
    self.bn = nnx.BatchNorm(num_features, rngs=rngs)

  def __call__(self, x: jnp.ndarray, use_running_average: bool = False) -> jnp.ndarray:
    """Executes the callable instance.

    Args:
        x: Primary input tensor or array operand.
        use_running_average: Input `use_running_average` parameter value (`bool`).

    Returns:
        Output tensor or value computed by the forward pass.
    """
    return self.bn(x, use_running_average=use_running_average)
