"""Strict type stubs for `jax.random`."""

from collections.abc import Sequence

from jax import Array

def PRNGKey(seed: int) -> Array:
  """Create a pseudo-random number generator key from an integer `seed`.

  Args:
      seed: Integer seed value.

  Returns:
      PRNG key `Array`.
  """

def key(seed: int) -> Array:
  """Create a typed PRNG key from an integer `seed`.

  Args:
      seed: Integer seed value.

  Returns:
      PRNG key `Array`.
  """

def normal(
  key: Array,
  shape: Sequence[int] = ...,
  dtype: str | None = ...,
) -> Array:
  """Sample standard normal random values with given `shape` and `dtype`.

  Args:
      key: PRNG key `Array`.
      shape: Output tensor shape sequence.
      dtype: Optional floating-point dtype name.

  Returns:
      Sampled normal `Array`.
  """

__all__ = [
  "PRNGKey",
  "key",
  "normal",
]
