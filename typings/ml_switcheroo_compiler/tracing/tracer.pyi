"""Strict type stubs for `ml_switcheroo_compiler.tracing.tracer`."""

from collections.abc import Sequence

class ProxyTensor:
  """Proxy tensor intercepting mathematical operations to record `LogicalNode`s."""

  id: str
  shape: tuple[int | str, ...]
  dtype: str

  def __init__(
    self,
    id: str,
    shape: Sequence[int | str],
    dtype: str = ...,
    sparsity: dict[str, str | int | float | bool] | None = ...,
  ) -> None: ...

__all__ = ["ProxyTensor"]
