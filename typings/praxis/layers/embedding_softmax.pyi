"""Strict type stubs for `praxis.layers.embedding_softmax`."""

from praxis.base_layer import BaseLayer, LayerHParams

class _EmbeddingHParamsFactory:
  """Hyperparameter factory for `praxis.layers.embedding_softmax.Embedding`."""

  def __call__(
    self,
    *,
    vocab_size: int,
    embedding_dims: int,
  ) -> LayerHParams:
    """Construct `Embedding` layer hyperparameters.

    Args:
        vocab_size: Number of discrete vocabulary tokens.
        embedding_dims: Dimensionality of embedding vectors.

    Returns:
        Configured `LayerHParams` instance.
    """

class Embedding(BaseLayer):
  """Token embedding lookup layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `Embedding`.
  """

  HParams: _EmbeddingHParamsFactory

__all__ = [
  "Embedding",
]
