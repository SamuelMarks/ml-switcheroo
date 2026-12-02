"""Strict type stubs for `praxis.layers.convolutions`."""

from collections.abc import Sequence

from praxis.base_layer import BaseLayer, LayerHParams

class _Conv2DHParamsFactory:
  """Hyperparameter factory for `praxis.layers.convolutions.Conv2D`."""

  def __call__(
    self,
    *,
    filter_shape: Sequence[int],
    filter_stride: Sequence[int] = ...,
    padding: str = ...,
  ) -> LayerHParams:
    """Construct `Conv2D` layer hyperparameters.

    Args:
        filter_shape: 4-tuple `(height, width, in_channels, out_channels)`.
        filter_stride: Spatial convolution strides `(stride_h, stride_w)`.
        padding: Padding algorithm (`'SAME'` or `'VALID'`).

    Returns:
        Configured `LayerHParams` instance.
    """

class Conv2D(BaseLayer):
  """2D spatial convolution layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `Conv2D`.
  """

  HParams: _Conv2DHParamsFactory

__all__ = [
  "Conv2D",
]
