"""Strict type stubs for `ml_switcheroo_compiler.interpreter.typeclass_evaluator` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_compiler.backends.base_generator import BaseGenerator
from ml_switcheroo_compiler.backends.typeclasses import (
  CoreEagerDictionary,
  CoreEagerTypeclass,
  HostOperand,
  TensorT,
)
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import AcyclicSortedPhase, LogicalGraph, LogicalNode, ProvenGraph, Result

TYPECLASS_CORE_OPS: frozenset[str]

@dataclasses.dataclass(frozen=True)
class EvalEnv(typing.Generic[TensorT]):
  """Explicit immutable Reader environment for typeclass-dispatched graph evaluation.

  Attributes:
      eager_dict: `CoreEagerTypeclass[TensorT]` dictionary providing eager tensor ops.
      inputs: Mapping from input node identifiers to `TensorT` values.
  """

  eager_dict: CoreEagerTypeclass[TensorT]
  inputs: Mapping[str, TensorT]

def eval_core_node_with_env(
  node: LogicalNode,
  resolved_args: Sequence[TensorT],
  reader_env: EvalEnv[TensorT],
) -> Result[CompilerDomainError, TensorT]:
  """Evaluate a single core IR `node` against `reader_env` over `resolved_args`.

  Args:
      node: `LogicalNode` to evaluate.
      resolved_args: Evaluated operand `TensorT` sequence.
      reader_env: Reader environment carrying `eager_dict` and `inputs`.

  Returns:
      `Ok(TensorT)` or `Err(CompilerDomainError)`.
  """

def evaluate_graph_with_env(
  graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
  reader_env: EvalEnv[TensorT],
) -> Result[CompilerDomainError, dict[str, TensorT]]:
  """Evaluate `graph` purely in Reader style using `reader_env`.

  Args:
      graph: Raw `LogicalGraph` or covariant `ProvenGraph[AcyclicSortedPhase]` (including `FullyVerifiedPhase`).
      reader_env: Explicit `EvalEnv[TensorT]` Reader environment.

  Returns:
      `Ok(dict[str, TensorT])` output tensor mapping or `Err(CompilerDomainError)`.
  """

def evaluate_graph_with_typeclass(
  graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
  inputs: Mapping[str, TensorT],
  eager_dict: CoreEagerTypeclass[TensorT],
) -> Result[CompilerDomainError, dict[str, TensorT]]:
  """Evaluate `graph` purely via explicit `CoreEagerTypeclass[TensorT]` dictionary passing.

  Args:
      graph: Raw `LogicalGraph` or covariant `ProvenGraph[AcyclicSortedPhase]` (including `FullyVerifiedPhase`).
      inputs: Mapping from input node identifiers to `TensorT` values.
      eager_dict: Explicit `CoreEagerTypeclass[TensorT]` witness dictionary.

  Returns:
      `Ok(dict[str, TensorT])` output tensor mapping or `Err(CompilerDomainError)`.
  """

def build_tensor_core_eager_dictionary() -> CoreEagerDictionary[Tensor]:
  """Lift the active backend's `CoreEagerTypeclass` into `CoreEagerDictionary[Tensor]`.

  Returns:
      Frozen `CoreEagerDictionary[Tensor]` over compiler `Tensor` values.
  """

def evaluate_tensor_graph(
  graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
  inputs: Mapping[str, Tensor],
) -> Result[CompilerDomainError, dict[str, Tensor]]:
  """Evaluate `graph` purely over `Tensor` values via `CoreEagerDictionary[Tensor]`.

  Args:
      graph: Raw `LogicalGraph` or `ProvenGraph[AcyclicSortedPhase]`.
      inputs: Mapping from input node identifiers to `Tensor` values.

  Returns:
      `Ok(dict[str, Tensor])` output tensor mapping or `Err(CompilerDomainError)`.
  """

def resolve_backend_core_eager_dict(
  backend: type[BaseGenerator] | BaseGenerator | HostOperand,
) -> CoreEagerTypeclass[HostOperand] | None:
  """Extract a verified `CoreEagerTypeclass` dictionary from `backend` if available.

  Args:
      backend: Candidate `BaseGenerator` class, instance, or backend value.

  Returns:
      Verified `CoreEagerTypeclass[HostOperand]` witness or `None`.
  """

__all__ = [
  "TYPECLASS_CORE_OPS",
  "EvalEnv",
  "build_tensor_core_eager_dictionary",
  "eval_core_node_with_env",
  "evaluate_graph_with_env",
  "evaluate_graph_with_typeclass",
  "evaluate_tensor_graph",
  "resolve_backend_core_eager_dict",
]
