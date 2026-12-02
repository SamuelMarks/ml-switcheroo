"""Test suite for the Mlx module."""

import mlx.core as mx


class FlattenModel:
  """Sentinel `FlattenModel` fixture class used in MLX tests.

  Attributes:
      start_dim: Starting axis index to flatten from.
  """

  def __init__(self, start_dim: int = 1) -> None:
    """Initializes the FlattenModel instance.

    Args:
        start_dim: Input `start_dim` parameter value (`int`).
    """
    super().__init__()
    self.start_dim = start_dim

  def __call__(self, x: mx.array) -> mx.array:
    """Executes the callable instance.

    Args:
        x: Primary input tensor or array operand.

    Returns:
        Output tensor or value computed by the forward pass.
    """
    return mx.flatten(x, start_axis=self.start_dim)
