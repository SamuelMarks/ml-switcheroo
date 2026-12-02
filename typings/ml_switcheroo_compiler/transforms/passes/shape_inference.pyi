"""Strict type stubs for `ml_switcheroo_compiler.transforms.passes.shape_inference` (v0.0.4)."""

from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import LogicalGraph

def shape_inference_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Propagate static and symbolic dimension metadata across `graph`.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def record_runtime_observation(
  graph: LogicalGraph,
  node_id: str,
  observed_shape: Sequence[int],
  observed_dtype: str = ...,
) -> None:
  """Record a concrete runtime shape observation onto `node_id` inside `graph`.

  Args:
      graph: Target `LogicalGraph`.
      node_id: Node identifier whose runtime shape was observed.
      observed_shape: Concrete integer dimension sizes.
      observed_dtype: Observed scalar dtype string.
  """

def annotate_learned_shapes(
  graph: LogicalGraph,
  observed_shapes: Mapping[str, Sequence[int | str]] | None,
) -> bool:
  """Apply observed shape annotations from `observed_shapes` onto `graph` nodes.

  Args:
      graph: Target `LogicalGraph`.
      observed_shapes: Optional mapping from node IDs to observed dimension sequences.

  Returns:
      True when at least one node's shape metadata was updated.
  """

__all__ = [
  "annotate_learned_shapes",
  "record_runtime_observation",
  "shape_inference_pass",
]
