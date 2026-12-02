"""Strict type stubs for `praxis.layers.linears`."""

from praxis.base_layer import BaseLayer, LayerHParams

class _LinearHParamsFactory:
  """Hyperparameter factory for `praxis.layers.linears.Linear`."""

  def __call__(
    self,
    *,
    input_dims: int = ...,
    output_dims: int = ...,
    bias: bool = ...,
  ) -> LayerHParams:
    """Construct `Linear` layer hyperparameters.

    Args:
        input_dims: Input feature dimension.
        output_dims: Output feature dimension.
        bias: Whether to include an additive bias parameter.

    Returns:
        Configured `LayerHParams` instance.
    """

class Linear(BaseLayer):
  """Linear projection layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `Linear`.
  """

  HParams: _LinearHParamsFactory

__all__ = [
  "Linear",
]
