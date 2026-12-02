"""Strict type stubs for `praxis.layers.normalizations`."""

from praxis.base_layer import BaseLayer, LayerHParams

class _DimNormHParamsFactory:
  """Hyperparameter factory for single-dimension Praxis normalization layers."""

  def __call__(self, *, dim: int, epsilon: float = ...) -> LayerHParams:
    """Construct normalization layer hyperparameters.

    Args:
        dim: Feature dimension to normalize.
        epsilon: Small constant added to variance for numerical stability.

    Returns:
        Configured `LayerHParams` instance.
    """

class BatchNorm(BaseLayer):
  """Batch normalization layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `BatchNorm`.
  """

  HParams: _DimNormHParamsFactory

class LayerNorm(BaseLayer):
  """Layer normalization layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `LayerNorm`.
  """

  HParams: _DimNormHParamsFactory

class _GroupNormHParamsFactory:
  """Hyperparameter factory for `praxis.layers.normalizations.GroupNorm`."""

  def __call__(
    self,
    *,
    num_groups: int,
    dim: int,
    epsilon: float = ...,
  ) -> LayerHParams:
    """Construct `GroupNorm` layer hyperparameters.

    Args:
        num_groups: Number of normalization channel groups.
        dim: Total channel dimension.
        epsilon: Variance numerical stability epsilon.

    Returns:
        Configured `LayerHParams` instance.
    """

class GroupNorm(BaseLayer):
  """Group normalization layer in Praxis.

  Attributes:
      HParams: Hyperparameter factory for `GroupNorm`.
  """

  HParams: _GroupNormHParamsFactory

__all__ = [
  "BatchNorm",
  "GroupNorm",
  "LayerNorm",
]
