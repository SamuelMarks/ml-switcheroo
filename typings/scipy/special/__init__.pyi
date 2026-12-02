"""Strict type stubs for `scipy.special`."""

import numpy as np
import numpy.typing as npt

def erf(x: npt.NDArray[np.float64] | float) -> npt.NDArray[np.float64]:
  """Compute the Gauss error function elementwise.

  Args:
      x: Input floating-point scalar or NumPy array.

  Returns:
      Elementwise error function values as a NumPy `float64` array.
  """

__all__ = ["erf"]
