"""Strict type stubs for `ml_switcheroo_compiler.diagnostics.shape_debugger` (v0.0.4)."""

from collections.abc import Callable

from ml_switcheroo_compiler.backends.typeclasses import HostOperand
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import LogicalGraph

def debug_shapes(
  graph_or_func: LogicalGraph | Callable[[Tensor], HostOperand] | None = ...,
  input_shape: tuple[int, ...] = ...,
) -> str:
  """Format a node-by-node shape and dtype diagnostic report for `graph_or_func`.

  Args:
      graph_or_func: Optional `LogicalGraph` or traceable model function.
      input_shape: Optional sample input shape tuple when tracing a callable.

  Returns:
      Formatted diagnostic report string.
  """

def to_graphviz(graph: LogicalGraph) -> str:
  """Render `graph` into a Graphviz DOT topology string.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      DOT source string.
  """

def to_html(graph: LogicalGraph) -> str:
  """Render `graph` into a standalone HTML shape summary document.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      HTML document string.
  """

__all__ = [
  "debug_shapes",
  "to_graphviz",
  "to_html",
]
