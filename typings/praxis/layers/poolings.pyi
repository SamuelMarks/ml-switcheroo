"""Strict type stubs for `praxis.layers.poolings`."""

from collections.abc import Sequence

from praxis.base_layer import BaseLayer, LayerHParams

class _PoolingHParamsFactory:
  """Hyperparameter factory for `praxis.layers.poolings.Pooling`."""

  def __call__(
    self,
    *,
    window_shape: Sequence[int],
    window_stride: Sequence[int],
    pooling_type: str = ...,
    padding: str = ...,
  ) -> LayerHParams:
    """Construct `Pooling` layer hyperparameters.

    Args:
        window_shape: Spatial window dimensions `(height, width)`.
        window_stride: Spatial window strides `(stride_h, stride_w)`.
        pooling_type: Pooling reduction mode (`'MAX'` or `'AVG'`).
        padding: Spatial padding algorithm (`'SAME'` or `'VALID'`).

    Returns:
        Configured `LayerHParams` instance.
    """

class Pooling(BaseLayer):
  """Spatial max or average pooling layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `Pooling`.
  """

  HParams: _PoolingHParamsFactory

__all__ = [
  "Pooling",
]
