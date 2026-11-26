"""Strict type stubs for `ml_switcheroo_compiler.transforms.passes.shape_inference`."""

from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import LogicalGraph

def shape_inference_pass(graph: LogicalGraph) -> LogicalGraph | None: ...
def annotate_learned_shapes(
  graph: LogicalGraph,
  observed_shapes: Mapping[str, Sequence[int | str]],
) -> None: ...

__all__ = ["annotate_learned_shapes", "shape_inference_pass"]
