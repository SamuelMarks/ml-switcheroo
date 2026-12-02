"""Strict type stubs for `praxis.layers.attentions`."""

from praxis.base_layer import BaseLayer, LayerHParams

class _DotProductAttentionHParamsFactory:
  """Hyperparameter factory for `praxis.layers.attentions.DotProductAttention`."""

  def __call__(
    self,
    *,
    num_heads: int = ...,
    dim_per_head: int | None = ...,
    input_dim: int = ...,
    hidden_dim: int = ...,
  ) -> LayerHParams:
    """Construct `DotProductAttention` layer hyperparameters.

    Args:
        num_heads: Number of attention heads.
        dim_per_head: Per-head projection dimension.
        input_dim: Input embedding dimension.
        hidden_dim: Total attention hidden dimension.

    Returns:
        Configured `LayerHParams` instance.
    """

class DotProductAttention(BaseLayer):
  """Multi-head dot-product attention layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `DotProductAttention`.
  """

  HParams: _DotProductAttentionHParamsFactory

__all__ = [
  "DotProductAttention",
]
