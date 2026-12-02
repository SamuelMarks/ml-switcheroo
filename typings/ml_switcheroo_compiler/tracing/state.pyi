"""Strict type stubs for `ml_switcheroo_compiler.tracing.state` (v0.0.4)."""

import weakref
from collections.abc import Iterator, Sequence

from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import LogicalGraph, LogicalNode

def register_live_tensor(tensor: Tensor) -> None:
  """Register `tensor` in the active weakref live-tensor scope.

  Args:
      tensor: Live `Tensor` instance to track.
  """

def get_live_tensors() -> list[Tensor]:
  """Return currently reachable live `Tensor` instances in the active scope.

  Returns:
      List of live `Tensor` objects.
  """

def live_tensor_scope(
  initial: Sequence[Tensor] = ...,
) -> Iterator[dict[int, weakref.ref[Tensor]]]:
  """Context/generator isolating live `Tensor` tracking within a scope.

  Args:
      initial: Optional initial `Tensor` sequence to register on entry.

  Returns:
      Iterator yielding scoped mapping from object identity to `weakref.ref[Tensor]`.
  """

class TracingState:
  """Thread-local tracing state accumulating `LogicalNode` instances.

  Attributes:
      is_tracing: Whether proxy tracing is currently active.
      active_graph: Currently active `LogicalGraph` or `None`.
      graph_stack: Stack of nested `LogicalGraph` scopes.
      constant_cache: Deduplication cache for lifted scalar/tensor constants.
  """

  is_tracing: bool
  active_graph: LogicalGraph | None
  graph_stack: list[LogicalGraph]
  constant_cache: dict[int, str]

  def __init__(self) -> None:
    """Initialize a fresh `TracingState`."""

  def start_tracing(self, name: str = ...) -> LogicalGraph:
    """Begin recording nodes into a fresh `LogicalGraph` named `name`.

    Args:
        name: Name assigned to the newly opened `LogicalGraph`.

    Returns:
        Newly activated `LogicalGraph`.
    """

  def stop_tracing(self) -> LogicalGraph:
    """Pop and return the active `LogicalGraph` from the tracing stack.

    Returns:
        Completed `LogicalGraph`.
    """

  def add_node(self, node: LogicalNode) -> None:
    """Append `node` to the currently active `LogicalGraph`.

    Args:
        node: `LogicalNode` recorded during proxy execution.
    """

global_tracing_state: TracingState

__all__ = [
  "TracingState",
  "get_live_tensors",
  "global_tracing_state",
  "live_tensor_scope",
  "register_live_tensor",
]
