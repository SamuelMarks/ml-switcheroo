"""Strict type stubs for `praxis.layers.stochastic`."""

from praxis.base_layer import BaseLayer, LayerHParams

class _DropoutHParamsFactory:
  """Hyperparameter factory for `praxis.layers.stochastic.Dropout`."""

  def __call__(self, *, keep_prob: float) -> LayerHParams:
    """Construct `Dropout` layer hyperparameters.

    Args:
        keep_prob: Probability of retaining each element in `(0, 1]`.

    Returns:
        Configured `LayerHParams` instance.
    """

class Dropout(BaseLayer):
  """Stochastic dropout layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `Dropout`.
  """

  HParams: _DropoutHParamsFactory

__all__ = [
  "Dropout",
]
