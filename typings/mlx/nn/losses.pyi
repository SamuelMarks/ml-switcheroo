"""Strict type stubs for `mlx.nn.losses`."""

from mlx.core import array

def cross_entropy(
  logits: array,
  targets: array,
  reduction: str = ...,
) -> array:
  """Compute cross-entropy loss between `logits` and `targets`.

  Args:
      logits: Unnormalized predicted class score `array`.
      targets: Ground-truth target index or probability `array`.
      reduction: Reduction mode (`'none'`, `'mean'`, `'sum'`).

  Returns:
      Cross-entropy loss `array`.
  """

__all__ = [
  "cross_entropy",
]
