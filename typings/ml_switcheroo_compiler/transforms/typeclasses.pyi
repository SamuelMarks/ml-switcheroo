"""Strict type stubs for `ml_switcheroo_compiler.transforms.typeclasses`."""

import dataclasses
import typing
from collections.abc import Callable

from ml_switcheroo_ir import (
  AcyclicSortedPhase,
  Endo,
  EndoRewrite,
  Eq,
  GroundedPhase,
  LogicalGraph,
  LogicalNode,
  Monoid,
  Pretty,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  ShardingValidPhase,
)
from ml_switcheroo_ir.validation.grounding import SnapshotManifestType

_M = typing.TypeVar("_M")
_P1 = typing.TypeVar("_P1")
_P2 = typing.TypeVar("_P2")
_P3 = typing.TypeVar("_P3")

GroundingManifestArg: typing.TypeAlias = SnapshotManifestType

LOGICAL_NODE_EQ: Eq[LogicalNode]
LOGICAL_GRAPH_EQ: Eq[LogicalGraph]
LOGICAL_GRAPH_PRETTY: Pretty[LogicalGraph]
LOGICAL_NODE_REWRITE: EndoRewrite[LogicalNode]

def rewrite_graph_recursive(
  graph: LogicalGraph,
  node_fn: Callable[[LogicalNode], LogicalNode],
) -> LogicalGraph: ...
def fold_graph_monoid(
  graph: LogicalGraph,
  monoid: Monoid[_M],
  node_fn: Callable[[LogicalNode, LogicalGraph], _M],
) -> _M: ...
def fixpoint_endo_pass(
  step: Endo[LogicalGraph],
  eq_witness: Eq[LogicalGraph] = ...,
  max_iterations: int = ...,
) -> Endo[LogicalGraph]: ...

@dataclasses.dataclass(frozen=True)
class TypedCompilerPass(typing.Generic[_P1, _P2]):
  """Phase-indexed Kleisli compiler pass `ProvenGraph[_P1] -> Result[str, ProvenGraph[_P2]]`."""

  name: str
  run_pass: Callable[[ProvenGraph[_P1]], Result[str, ProvenGraph[_P2]]]

def compose_typed_passes(
  first: TypedCompilerPass[_P1, _P2],
  second: TypedCompilerPass[_P2, _P3],
) -> TypedCompilerPass[_P1, _P3]: ...

SCHEMA_PROOF_PASS: TypedCompilerPass[AcyclicSortedPhase, SchemaValidPhase]
SHARDING_PROOF_PASS: TypedCompilerPass[SchemaValidPhase, ShardingValidPhase]

def build_grounding_proof_pass(
  snapshots_path: GroundingManifestArg = ...,
) -> TypedCompilerPass[ShardingValidPhase, GroundedPhase]: ...
def prove_full_graph_pipeline(
  graph: LogicalGraph,
  snapshots_path: GroundingManifestArg = ...,
) -> Result[str, ProvenGraph[GroundedPhase]]: ...

__all__ = [
  "GroundingManifestArg",
  "LOGICAL_GRAPH_EQ",
  "LOGICAL_GRAPH_PRETTY",
  "LOGICAL_NODE_EQ",
  "LOGICAL_NODE_REWRITE",
  "SCHEMA_PROOF_PASS",
  "SHARDING_PROOF_PASS",
  "TypedCompilerPass",
  "build_grounding_proof_pass",
  "compose_typed_passes",
  "fixpoint_endo_pass",
  "fold_graph_monoid",
  "prove_full_graph_pipeline",
  "rewrite_graph_recursive",
]
