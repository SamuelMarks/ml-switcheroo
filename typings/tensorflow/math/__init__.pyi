"""Strict type stubs for `tensorflow.math`."""

from collections.abc import Sequence

from tensorflow import Tensor

def reduce_mean(
  input_tensor: Tensor,
  axis: int | Sequence[int] | None = ...,
  keepdims: bool = ...,
) -> Tensor:
  """Compute mean of elements across dimensions of `input_tensor`.

  Args:
      input_tensor: Input `Tensor` to reduce.
      axis: Optional axis or sequence of axes.
      keepdims: Whether reduced dimensions are retained with length 1.

  Returns:
      Reduced mean `Tensor`.
  """

__all__ = [
  "reduce_mean",
]
