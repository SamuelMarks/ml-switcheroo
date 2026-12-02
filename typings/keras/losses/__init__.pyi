"""Strict type stubs for `keras.losses`."""

from keras import KerasTensor

class SparseCategoricalCrossentropy:
  """Cross-entropy loss between integer class indices and predictions."""

  def __init__(
    self,
    from_logits: bool = ...,
    ignore_class: int | None = ...,
    reduction: str = ...,
  ) -> None:
    """Initialize `SparseCategoricalCrossentropy` loss.

    Args:
        from_logits: Whether `y_pred` represents unnormalized logits.
        ignore_class: Optional target class ID ignored in loss computation.
        reduction: Loss reduction mode.
    """

  def __call__(self, y_true: KerasTensor, y_pred: KerasTensor) -> KerasTensor:
    """Evaluate loss between `y_true` and `y_pred`.

    Args:
        y_true: Ground-truth integer class `KerasTensor`.
        y_pred: Predicted logits or probabilities `KerasTensor`.

    Returns:
        Reduced loss `KerasTensor`.
    """

__all__ = [
  "SparseCategoricalCrossentropy",
]
