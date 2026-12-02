"""Strict type stubs for `praxis.layers.rnn_cell`."""

from praxis.base_layer import BaseLayer, LayerHParams

class _LSTMCellSimpleHParamsFactory:
  """Hyperparameter factory for `praxis.layers.rnn_cell.LSTMCellSimple`."""

  def __call__(
    self,
    *,
    num_input_nodes: int,
    num_hidden_nodes: int,
  ) -> LayerHParams:
    """Construct `LSTMCellSimple` layer hyperparameters.

    Args:
        num_input_nodes: Input feature dimensionality.
        num_hidden_nodes: Hidden state dimensionality.

    Returns:
        Configured `LayerHParams` instance.
    """

class LSTMCellSimple(BaseLayer):
  """Simple LSTM recurrent cell layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `LSTMCellSimple`.
  """

  HParams: _LSTMCellSimpleHParamsFactory

__all__ = [
  "LSTMCellSimple",
]
