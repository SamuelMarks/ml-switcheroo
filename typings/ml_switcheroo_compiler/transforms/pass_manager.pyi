"""Strict type stubs for `ml_switcheroo_compiler.transforms.pass_manager`."""

from collections.abc import Callable

from ml_switcheroo_ir import LogicalGraph

class PassManager:
  """Multi-pass iterative graph optimization manager."""

  def __init__(self) -> None: ...
  def add_pass(self, fn: Callable[[LogicalGraph], LogicalGraph | None], name: str | None = ...) -> None: ...
  def run_until_converged(self, graph: LogicalGraph, max_iterations: int = ...) -> LogicalGraph: ...

__all__ = ["PassManager"]
