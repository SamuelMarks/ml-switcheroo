"""Test suite for the Paxml module."""

import jax.numpy as jnp


def create_sequential(in_features: int, hidden: int, out_features: int) -> jnp.ndarray:
  """Creates sequential.

  Args:
      in_features: Number of input linear features.
      hidden: Input `hidden` parameter value (`int`).
      out_features: Number of output linear features.

  Returns:
      Resulting `jnp.ndarray` from create sequential.
  """
  return jnp.zeros((in_features, hidden + out_features))
