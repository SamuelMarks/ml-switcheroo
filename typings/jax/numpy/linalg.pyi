"""Strict type stubs for `jax.numpy.linalg`."""

from collections.abc import Sequence

from jax import Array

def norm(
  x: Array,
  ord: int | float | str | None = ...,
  axis: int | tuple[int, ...] | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> Array:
  """Compute matrix or vector norm along `axis`.

  Args:
      x: Input JAX `Array`.
      ord: Optional norm order (`2`, `'fro'`, `'nuc'`, `inf`, etc.).
      axis: Optional axis or tuple of axes along which to compute the norm.
      keepdims: Whether reduced axes are retained with dimension 1.

  Returns:
      Norm `Array`.
  """

__all__ = ["norm"]
