"""Strict type stubs for `ml_switcheroo_compiler.tracing.state`."""

from ml_switcheroo_ir import LogicalGraph, LogicalNode

class TracingState:
  """Thread-local tracing state accumulating `LogicalNode` instances."""

  is_tracing: bool
  active_graph: LogicalGraph | None

  def start_tracing(self) -> None: ...
  def stop_tracing(self) -> LogicalGraph: ...
  def add_node(self, node: LogicalNode) -> None: ...

global_tracing_state: TracingState

__all__ = ["TracingState", "global_tracing_state"]
