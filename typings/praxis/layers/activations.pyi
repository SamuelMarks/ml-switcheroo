"""Strict type stubs for `praxis.layers.activations`."""

from praxis.base_layer import BaseLayer, LayerHParams

class _ReLUHParamsFactory:
  """Hyperparameter factory for `praxis.layers.activations.ReLU`."""

  def __call__(self) -> LayerHParams:
    """Construct `ReLU` layer hyperparameters.

    Returns:
        Configured `LayerHParams` instance.
    """

class ReLU(BaseLayer):
  """Rectified Linear Unit activation layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `ReLU`.
  """

  HParams: _ReLUHParamsFactory

class _GELUHParamsFactory:
  """Hyperparameter factory for `praxis.layers.activations.GELU`."""

  def __call__(self, *, approximate: bool = ...) -> LayerHParams:
    """Construct `GELU` layer hyperparameters.

    Args:
        approximate: Whether to use the tanh approximation.

    Returns:
        Configured `LayerHParams` instance.
    """

class GELU(BaseLayer):
  """Gaussian Error Linear Unit activation layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `GELU`.
  """

  HParams: _GELUHParamsFactory

__all__ = [
  "GELU",
  "ReLU",
]
