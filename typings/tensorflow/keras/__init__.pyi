"""Strict type stubs for `tensorflow.keras`."""

from collections.abc import Sequence

from tensorflow import Tensor
from tensorflow.keras import layers as layers
from tensorflow.keras import losses as losses
from tensorflow.keras import optimizers as optimizers

class Model:
  """Base class for `tf.keras.Model`.

  Attributes:
      trainable_variables: List of trainable `Tensor` variables.
  """

  trainable_variables: list[Tensor]

  def __init__(
    self,
    inputs: Tensor | None = ...,
    outputs: Tensor | None = ...,
  ) -> None:
    """Initialize `Model`.

    Args:
        inputs: Optional functional input `Tensor`.
        outputs: Optional functional output `Tensor`.
    """

  def __call__(
    self,
    inputs: Tensor,
    *,
    training: bool | None = ...,
  ) -> Tensor:
    """Invoke model forward pass on `inputs`.

    Args:
        inputs: Input `Tensor`.
        training: Optional training-mode flag.

    Returns:
        Output `Tensor`.
    """

class Sequential(Model):
  """Sequential stack of `tf.keras` layers."""

  def __init__(self, layers_list: Sequence[layers.Layer] = ...) -> None:
    """Initialize `Sequential` model from `layers_list`.

    Args:
        layers_list: Ordered sequence of `Layer` instances.
    """

__all__ = [
  "Model",
  "Sequential",
  "layers",
  "losses",
  "optimizers",
]
