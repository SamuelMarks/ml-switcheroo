"""Strict type stubs for `tensorflow.keras.losses`."""

from tensorflow import Tensor

class SparseCategoricalCrossentropy:
  """Cross-entropy loss between integer class indices and predicted scores."""

  def __init__(self, from_logits: bool = ..., reduction: str = ...) -> None:
    """Initialize `SparseCategoricalCrossentropy` loss.

    Args:
        from_logits: Whether predictions are unnormalized logits.
        reduction: Reduction mode across batch elements.
    """

  def __call__(self, y_true: Tensor, y_pred: Tensor) -> Tensor:
    """Compute cross-entropy loss between `y_true` and `y_pred`.

    Args:
        y_true: Ground-truth integer class `Tensor`.
        y_pred: Predicted logits or probabilities `Tensor`.

    Returns:
        Scalar or reduced loss `Tensor`.
    """

__all__ = [
  "SparseCategoricalCrossentropy",
]
