"""Test suite for the Numpy module."""

import numpy as np
import numpy.typing


class DropoutModel:
  """Sentinel `DropoutModel` fixture class used in numpy tests."""

  def __init__(self, p: float = 0.5) -> None:
    """Initializes the DropoutModel instance.

    Args:
        p: Input `p` parameter value (`float`).
    """
    self.p: float = p

  def __call__(self, x: np.typing.NDArray[np.float64], training: bool = True) -> np.typing.NDArray[np.float64]:
    """Executes the callable instance.

    Args:
        x: Primary input tensor or array operand.
        training: Input `training` parameter value (`bool`).

    Returns:
        Output tensor or value computed by the forward pass.
    """
    if training:
      mask = np.random.binomial(1, 1 - self.p, size=x.shape)
      return np.asarray(x * mask / (1 - self.p), dtype=np.float64)
    return x
