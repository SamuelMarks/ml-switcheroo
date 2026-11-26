"""Strict type stubs for `ml_switcheroo_compiler.interpreter.typeclass_evaluator`."""

from collections.abc import Mapping

from ml_switcheroo_ir import LogicalGraph, Result

from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass, TensorT

def evaluate_graph_with_typeclass(
  graph: LogicalGraph,
  inputs: Mapping[str, TensorT],
  eager_dict: CoreEagerTypeclass[TensorT],
) -> Result[str, dict[str, TensorT]]: ...

__all__ = ["evaluate_graph_with_typeclass"]
