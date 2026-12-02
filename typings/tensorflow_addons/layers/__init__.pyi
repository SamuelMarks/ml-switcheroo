"""Strict type stubs for `tensorflow_addons.layers`."""

from tensorflow.keras.layers import Layer

class WeightNormalization(Layer):
  """Weight normalization wrapper layer for `tf.keras.layers.Layer`."""

  def __init__(self, layer: Layer, data_init: bool = ...) -> None:
    """Initialize `WeightNormalization` wrapper around `layer`.

    Args:
        layer: Wrapped `tf.keras.layers.Layer` instance.
        data_init: Whether to perform data-dependent initialization.
    """

__all__ = [
  "WeightNormalization",
]
