"""Strict type stubs for `ml_switcheroo_compiler.core.tensor`."""

from collections.abc import Sequence

NestedFloatOrInt = float | int | Sequence["NestedFloatOrInt"]

class TensorConfig:
  """Configuration record for `ml_switcheroo_compiler.core.tensor.Tensor`."""

  shape: tuple[int, ...] | None
  dtype: str | None
  requires_grad: bool

  def __init__(
    self,
    shape: Sequence[int] | None = ...,
    dtype: str | None = ...,
    device: str | None = ...,
    requires_grad: bool = ...,
  ) -> None: ...

class Tensor:
  """Eager multi-dimensional tensor primitive for `ml_switcheroo_compiler`."""

  shape: tuple[int, ...]
  dtype: str

  def __init__(
    self,
    data: NestedFloatOrInt,
    config: TensorConfig | None = ...,
  ) -> None: ...
  def tolist(self) -> NestedFloatOrInt: ...

__all__ = ["NestedFloatOrInt", "Tensor", "TensorConfig"]
