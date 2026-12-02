"""Strict type stubs for `ml_switcheroo_compiler.transforms.typeclasses` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Callable

from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import (
  LOGICAL_GRAPH_EQ as LOGICAL_GRAPH_EQ,
)
from ml_switcheroo_ir import (
  LOGICAL_GRAPH_PRETTY as LOGICAL_GRAPH_PRETTY,
)
from ml_switcheroo_ir import (
  LOGICAL_NODE_EQ as LOGICAL_NODE_EQ,
)
from ml_switcheroo_ir import (
  LOGICAL_NODE_REWRITE as LOGICAL_NODE_REWRITE,
)
from ml_switcheroo_ir import (
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  AcyclicSortedPhase,
  Endo,
  Eq,
  FullyVerifiedPhase,
  IRGraph,
  LogicalGraph,
  ProvenGraph,
  Result,
)
from ml_switcheroo_ir import (
  fold_logical_graph as fold_logical_graph,
)
from ml_switcheroo_ir import (
  rewrite_logical_graph_bottom_up as rewrite_logical_graph_bottom_up,
)
from ml_switcheroo_ir.validation.grounding import SnapshotManifestType

_M = typing.TypeVar("_M")
_P1 = typing.TypeVar("_P1")
_P2 = typing.TypeVar("_P2")
_P3 = typing.TypeVar("_P3")

GroundingManifestArg: typing.TypeAlias = SnapshotManifestType | str | None

def fixpoint_endo_pass(
  endo_pass: Endo[_M],
  eq_witness: Eq[_M],
  max_iterations: int = ...,
) -> Endo[_M]:
  """Iterate pure endomorphism `endo_pass` until convergence under `eq_witness` or `max_iterations`.

  Args:
      endo_pass: Pure state transformation `Endo[_M]`.
      eq_witness: Equivalence witness `Eq[_M]` used to detect fixed-point convergence.
      max_iterations: Maximum iteration count before returning latest value.

  Returns:
      Convergent `Endo[_M]` endomorphism.
  """

@dataclasses.dataclass(frozen=True)
class TypedCompilerPass(typing.Generic[_P1, _P2]):
  """Phase-indexed Kleisli compiler pass `ProvenGraph[_P1] -> Result[CompilerDomainError, ProvenGraph[_P2]]`.

  Attributes:
      name: Deterministic compiler pass identifier.
      run_pass: Pure Kleisli arrow transforming `ProvenGraph[_P1]` into `Result[CompilerDomainError, ProvenGraph[_P2]]`.
  """

  name: str
  run_pass: Callable[[ProvenGraph[_P1]], Result[CompilerDomainError, ProvenGraph[_P2]]]

def compose_typed_passes(
  first: TypedCompilerPass[_P1, _P2],
  second: TypedCompilerPass[_P2, _P3],
) -> TypedCompilerPass[_P1, _P3]:
  """Compose two phase-indexed compiler passes sequentially in the `Result` Kleisli category.

  Args:
      first: First pass mapping phase `_P1` to `_P2`.
      second: Second pass mapping phase `_P2` to `_P3`.

  Returns:
      Composed `TypedCompilerPass[_P1, _P3]` short-circuiting on `Err`.
  """

def lift_endo_to_acyclic_pass(
  name: str,
  endo_fn: Endo[LogicalGraph],
) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
  """Lift a pure `Endo[LogicalGraph]` rewrite into an acyclicity-reproving `TypedCompilerPass`.

  Args:
      name: Identifier for the lifted pass.
      endo_fn: Pure `LogicalGraph` endomorphism.

  Returns:
      `TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]` re-establishing `AcyclicSortedPhase`.
  """

def lift_callable_to_typed_pass(
  name: str,
  pass_fn: Callable[[IRGraph], bool | IRGraph | None],
) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
  """Lift a legacy graph pass callable into a pure `TypedCompilerPass` over `AcyclicSortedPhase`.

  Args:
      name: Identifier for the lifted pass.
      pass_fn: Graph rewrite function returning an updated graph, modification flag, or `None`.

  Returns:
      `TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]` returning `Err` on cycle or pass failure.
  """

def typed_pass_to_proven_endo(
  typed_pass: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase],
) -> Endo[ProvenGraph[AcyclicSortedPhase]]:
  """Project an acyclic `TypedCompilerPass` into an `Endo[ProvenGraph[AcyclicSortedPhase]]` at boundary.

  Args:
      typed_pass: Kleisli pass preserving `AcyclicSortedPhase`.

  Returns:
      Pure `Endo[ProvenGraph[AcyclicSortedPhase]]` unwrapping via `raise_compiler_boundary`.
  """

SCHEMA_PROOF_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicAndSchemaPhase]
SHARDING_PROOF_PASS: TypedCompilerPass[AcyclicAndSchemaPhase, AcyclicSchemaShardingPhase]

def build_grounding_proof_pass(
  snapshots_path: GroundingManifestArg = ...,
) -> TypedCompilerPass[AcyclicSchemaShardingPhase, FullyVerifiedPhase]:
  """Construct a cumulative grounding proof pass upgrading `AcyclicSchemaShardingPhase` to `FullyVerifiedPhase`.

  Args:
      snapshots_path: Optional snapshot manifest mapping, filesystem path, or `None`.

  Returns:
      `TypedCompilerPass[AcyclicSchemaShardingPhase, FullyVerifiedPhase]`.
  """

def prove_full_graph_pipeline(
  graph: LogicalGraph,
  snapshots_path: GroundingManifestArg = ...,
) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
  """Prove acyclicity, schema validity, sharding consistency, and snapshot grounding cumulatively.

  Args:
      graph: Raw `LogicalGraph` to verify.
      snapshots_path: Optional snapshot manifest mapping, filesystem path, or `None`.

  Returns:
      `Ok(ProvenGraph[FullyVerifiedPhase])` or `Err(CompilerDomainError)`.
  """

__all__ = [
  "LOGICAL_GRAPH_EQ",
  "LOGICAL_GRAPH_PRETTY",
  "LOGICAL_NODE_EQ",
  "LOGICAL_NODE_REWRITE",
  "SCHEMA_PROOF_PASS",
  "SHARDING_PROOF_PASS",
  "GroundingManifestArg",
  "TypedCompilerPass",
  "build_grounding_proof_pass",
  "compose_typed_passes",
  "fixpoint_endo_pass",
  "fold_logical_graph",
  "lift_callable_to_typed_pass",
  "lift_endo_to_acyclic_pass",
  "prove_full_graph_pipeline",
  "rewrite_logical_graph_bottom_up",
  "typed_pass_to_proven_endo",
]
