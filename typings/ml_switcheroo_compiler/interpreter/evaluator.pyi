"""Strict type stubs for `ml_switcheroo_compiler.interpreter.evaluator`."""

from collections.abc import Mapping

from ml_switcheroo_ir import LogicalGraph

from ml_switcheroo_compiler.core.tensor import Tensor

def evaluate_graph(
  graph: LogicalGraph,
  inputs: Mapping[str, Tensor],
) -> dict[str, Tensor]: ...

__all__ = ["evaluate_graph"]
