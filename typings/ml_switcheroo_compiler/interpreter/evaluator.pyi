"""Strict type stubs for `ml_switcheroo_compiler.interpreter.evaluator` (v0.0.4)."""

from collections.abc import Mapping

from ml_switcheroo_compiler.backends.typeclasses import HostOperand
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import EvalEnv
from ml_switcheroo_ir import AcyclicSortedPhase, LogicalGraph, ProvenGraph

def evaluate_graph(
  graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
  inputs: Mapping[str, Tensor],
  reader_env: EvalEnv[HostOperand] | None = ...,
) -> dict[str, Tensor]:
  """Evaluate `graph` eagerly over `inputs` at an imperative boundary.

  Args:
      graph: Raw `LogicalGraph` or `ProvenGraph[AcyclicSortedPhase]`.
      inputs: Mapping from input node IDs to `Tensor` values.
      reader_env: Optional explicit `EvalEnv` dictionary environment.

  Returns:
      Mapping from graph output node IDs to evaluated `Tensor`s.
  """

__all__ = ["evaluate_graph"]
