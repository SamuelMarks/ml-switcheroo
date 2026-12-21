"""Cumulative Covariant Phantom Proof Pipeline (`ProvenGraph[Phase]`) for `ml_switcheroo_ir` v0.0.11.

Provides pure `Result[IrDomainError, ...]` and applicative `Validation[NonEmpty[...], ...]`
combinators upgrading computation graphs through the cumulative phase hierarchy:
`LogicalGraph` -> `ProvenGraph[AcyclicSortedPhase]` -> `ProvenGraph[AcyclicAndSchemaPhase]`
-> `ProvenGraph[AcyclicSchemaShardingPhase]` -> `ProvenGraph[FullyVerifiedPhase]`
with zero `MLSwitcherooError` exception inheritance inside pure proof steps.
"""

from __future__ import annotations

import typing

from ml_ecosystem_snapshots.grounding import ground_proven_graph
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot
from ml_switcheroo_ir import (
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  AcyclicSortedPhase,
  Err,
  FullyVerifiedPhase,
  GraphCycleDiagnosticError,
  GroundedPhase,
  GroundingAuditBatchError,
  GroundingDiagnostic,
  Invalid,
  IrDomainError,
  LogicalGraph,
  NodeId,
  NonEmpty,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidationBatchError,
  SchemaValidPhase,
  ShardingValidationBatchError,
  ShardingValidPhase,
  Valid,
  Validation,
  prove_acyclic_sorted,
  prove_fully_verified,
  prove_schema_valid,
  prove_sharding_valid,
  upgrade_to_fully_verified,
  upgrade_to_schema_valid,
  upgrade_to_sharding_valid,
)
from ml_switcheroo_ir.schema import CUSTOM_OPS_REGISTRY, ONNX_REGISTRY
from ml_switcheroo_ir.schema.base import OpSchema
from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel
from ml_switcheroo_ir.validation.grounding import SnapshotManifestType
from ml_switcheroo_ir.validation.schema_validator import Validator

from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

GroundingSnapshotSource: typing.TypeAlias = ProvenSnapshot[EnvelopeAndHydratedPhase] | SnapshotManifestType


def _collect_graph_ops(graph: LogicalGraph, onnx_reg: dict[str, OpSchema], custom_reg: dict[str, OpSchema]) -> None:
  """Recursively register permissive `OpSchema` stubs for custom op names in `graph` and nested subgraphs.

  Args:
      graph: `LogicalGraph` scope to scan.
      onnx_reg: Mutable copy of `ONNX_REGISTRY`.
      custom_reg: Mutable copy of `CUSTOM_OPS_REGISTRY`.
  """
  for node in graph.nodes.values():
    if node.domain == "ai.onnx" and node.op_type not in onnx_reg:
      onnx_reg[node.op_type] = OpSchema(name=node.op_type, domain=node.domain)
    elif node.domain == "ml.switcheroo.custom" and node.op_type not in custom_reg:
      custom_reg[node.op_type] = OpSchema(name=node.op_type, domain=node.domain)
    for sub in (s for s in node.subgraphs.values() if isinstance(s, LogicalGraph)):
      _collect_graph_ops(sub, onnx_reg, custom_reg)


def _build_permissive_validator(graph: LogicalGraph, *, strict_unknown_ops: bool) -> Validator:
  """Construct a `Validator` registering permissive schemas for custom ops when `strict_unknown_ops` is `False`.

  Args:
      graph: Canonical `LogicalGraph` whose node `(domain, op_type)` pairs are inspected.
      strict_unknown_ops: When `True`, preserves strict operator registry membership checks.

  Returns:
      Configured `Validator` instance with `ValidationLevel.WARNING`.
  """
  if strict_unknown_ops:
    return Validator(level=ValidationLevel.WARNING)
  onnx_reg = dict(ONNX_REGISTRY)
  custom_reg = dict(CUSTOM_OPS_REGISTRY)
  _collect_graph_ops(graph, onnx_reg, custom_reg)
  return Validator(
    registry=onnx_reg,
    custom_registry=custom_reg,
    level=ValidationLevel.WARNING,
  )


def prove_graph_acyclic(
  graph: LogicalGraph,
) -> Result[GraphCycleDiagnosticError, ProvenGraph[AcyclicSortedPhase]]:
  """Prove `graph` is an acyclic DAG and capture deterministic topological ordering.

  Args:
      graph: Raw `LogicalGraph` to canonicalize, topologically sort, and freeze.

  Returns:
      `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(GraphCycleDiagnosticError)`.
  """
  isolated = canonicalize_compiler_graph(graph)
  outcome = prove_acyclic_sorted(isolated)
  if isinstance(outcome, Ok):
    return outcome
  cycle_ids = tuple(NodeId(nid) for nid in isolated.nodes)
  return Err(GraphCycleDiagnosticError(cycle_nodes=cycle_ids, message=str(outcome.error)))


def validate_graph_schema(
  proven: ProvenGraph[AcyclicSortedPhase],
  validator: Validator | None = None,
  *,
  strict_unknown_ops: bool = False,
) -> Validation[NonEmpty[ValidationError], ProvenGraph[AcyclicAndSchemaPhase]]:
  """Upgrade `ProvenGraph[AcyclicSortedPhase]` to `ProvenGraph[AcyclicAndSchemaPhase]` via applicative schema validation.

  Args:
      proven: Acyclic proven graph witness.
      validator: Optional explicit `Validator` instance; overrides `strict_unknown_ops` when provided.
      strict_unknown_ops: When `True` and `validator` is `None`, unknown ops fail schema validation.

  Returns:
      `Valid(ProvenGraph[AcyclicAndSchemaPhase])` or `Invalid(NonEmpty[ValidationError])`.
  """
  resolved_validator = (
    validator
    if validator is not None
    else _build_permissive_validator(proven.thaw(), strict_unknown_ops=strict_unknown_ops)
  )
  return upgrade_to_schema_valid(proven, validator=resolved_validator)


def validate_graph_sharding(
  proven: ProvenGraph[AcyclicAndSchemaPhase],
  level: ValidationLevel = ValidationLevel.STRICT,
) -> Validation[NonEmpty[ValidationError], ProvenGraph[AcyclicSchemaShardingPhase]]:
  """Upgrade `ProvenGraph[AcyclicAndSchemaPhase]` to `ProvenGraph[AcyclicSchemaShardingPhase]` via SPMD sharding checks.

  Args:
      proven: Acyclic and schema-valid proven graph witness.
      level: Distributed sharding validation strictness (`ValidationLevel.STRICT` by default).

  Returns:
      `Valid(ProvenGraph[AcyclicSchemaShardingPhase])` or `Invalid(NonEmpty[ValidationError])`.
  """
  return upgrade_to_sharding_valid(proven, level=level)


def _check_semantics_grounding(
  proven: ProvenGraph[AcyclicSchemaShardingPhase],
  semantics: SemanticsManager,
  target_framework: str,
) -> list[GroundingDiagnostic | ValidationError]:
  """Collect grounding diagnostics against `semantics` for `target_framework`.

  Args:
      proven: Sharding-verified proven graph witness.
      semantics: `SemanticsManager` catalog used for operation lookup.
      target_framework: Target framework identifier whose variant support is checked.

  Returns:
      List of `GroundingDiagnostic` items for ungrounded non-structural nodes.
  """
  structural_ops = {"input", "output", "constant", "param", "parameter", "getattr", "call"}
  errors: list[GroundingDiagnostic | ValidationError] = []
  projection = semantics.data_projection
  for node in proven.ordered_nodes:
    if node.op_type.lower() in structural_ops or node.op_type.startswith(("asm.", "rdna.", "sass.")):
      continue
    op_lower = node.op_type.lower()
    has_variant = any(
      target_framework in variants
      for key, entry in projection.items()
      if key.lower() == op_lower
      for variants in (entry.get("variants"),)
      if isinstance(variants, dict)
    )
    if not has_variant:
      errors.append(
        GroundingDiagnostic(
          field=f"{target_framework}.{node.op_type}",
          node_id=node.id,
          message=f"Operation '{node.op_type}' on node '{node.id}' is not grounded for framework '{target_framework}'.",
        )
      )
  return errors


def validate_graph_grounding(
  proven: ProvenGraph[AcyclicSchemaShardingPhase],
  snapshots: GroundingSnapshotSource = None,
  *,
  semantics: SemanticsManager | None = None,
  target_framework: str | None = None,
) -> Validation[NonEmpty[GroundingDiagnostic | ValidationError], ProvenGraph[FullyVerifiedPhase]]:
  """Upgrade `ProvenGraph[AcyclicSchemaShardingPhase]` to `ProvenGraph[FullyVerifiedPhase]`.

  Supports both certified `ProvenSnapshot[EnvelopeAndHydratedPhase]` witnesses (via
  `ml_ecosystem_snapshots.grounding.ground_proven_graph`) and raw `SnapshotManifestType`
  manifests (via `ml_switcheroo_ir.upgrade_to_fully_verified`), plus optional semantic
  variant grounding against `SemanticsManager`.

  Args:
      proven: Cumulative acyclic, schema-valid, and sharding-valid graph witness.
      snapshots: Certified `ProvenSnapshot[EnvelopeAndHydratedPhase]` or `SnapshotManifestType`.
      semantics: Optional `SemanticsManager` for target variant verification.
      target_framework: Optional target framework identifier paired with `semantics`.

  Returns:
      `Valid(ProvenGraph[FullyVerifiedPhase])` or `Invalid(NonEmpty[GroundingDiagnostic | ValidationError])`.
  """
  accumulated: list[GroundingDiagnostic | ValidationError] = []

  if isinstance(snapshots, ProvenSnapshot):
    snap_outcome = ground_proven_graph(proven, snapshots)
    if isinstance(snap_outcome, Invalid):
      accumulated.extend(snap_outcome.errors.to_tuple())
  else:
    ir_outcome = upgrade_to_fully_verified(proven, snapshots_path=snapshots)
    if isinstance(ir_outcome, Invalid):
      accumulated.extend(ir_outcome.errors.to_tuple())

  if semantics is not None and target_framework is not None:
    accumulated.extend(_check_semantics_grounding(proven, semantics, target_framework))

  non_empty = NonEmpty.from_sequence(accumulated)
  if non_empty is not None:
    return Invalid(errors=non_empty)
  return Valid(
    value=ProvenGraph(
      frozen_graph=proven.frozen_graph,
      ordered_node_ids=proven.ordered_node_ids,
    )
  )


def prove_complete_pipeline(
  graph: LogicalGraph,
  validator: Validator | None = None,
  level: ValidationLevel = ValidationLevel.STRICT,
  snapshots: GroundingSnapshotSource = None,
  *,
  strict_unknown_ops: bool = False,
  semantics: SemanticsManager | None = None,
  target_framework: str | None = None,
) -> Result[IrDomainError, ProvenGraph[FullyVerifiedPhase]]:
  """Execute all 4 cumulative verification phases on `graph` returning `Result[IrDomainError, ProvenGraph[FullyVerifiedPhase]]`.

  Delegates directly to `ml_switcheroo_ir.prove_fully_verified` when `snapshots` is a
  `SnapshotManifestType` and no extra `semantics` check is requested, or composes the
  4 cumulative proof stages when `ProvenSnapshot` or `SemanticsManager` grounding is active.

  Args:
      graph: Raw `LogicalGraph` to verify.
      validator: Optional explicit `Validator` instance.
      level: Distributed sharding validation strictness (`ValidationLevel.STRICT` by default).
      snapshots: Optional `ProvenSnapshot[EnvelopeAndHydratedPhase]` or `SnapshotManifestType`.
      strict_unknown_ops: When `True` and `validator` is `None`, unknown ops fail schema validation.
      semantics: Optional `SemanticsManager` for target variant grounding.
      target_framework: Optional target framework identifier paired with `semantics`.

  Returns:
      `Ok(ProvenGraph[FullyVerifiedPhase])` or `Err(IrDomainError)`.
  """
  isolated = canonicalize_compiler_graph(graph)
  resolved_validator = (
    validator if validator is not None else _build_permissive_validator(isolated, strict_unknown_ops=strict_unknown_ops)
  )

  if not isinstance(snapshots, ProvenSnapshot) and (semantics is None or target_framework is None):
    return prove_fully_verified(
      isolated,
      validator=resolved_validator,
      level=level,
      snapshots_path=snapshots,
    )

  acyclic_res = prove_graph_acyclic(isolated)
  if isinstance(acyclic_res, Err):
    return acyclic_res

  schema_res = validate_graph_schema(acyclic_res.value, validator=resolved_validator)
  if isinstance(schema_res, Invalid):
    return Err(SchemaValidationBatchError(diagnostics=schema_res.errors))

  sharding_res = validate_graph_sharding(schema_res.value, level=level)
  if isinstance(sharding_res, Invalid):
    return Err(ShardingValidationBatchError(diagnostics=sharding_res.errors))

  grounding_res = validate_graph_grounding(
    sharding_res.value,
    snapshots=snapshots,
    semantics=semantics,
    target_framework=target_framework,
  )
  if isinstance(grounding_res, Invalid):
    return Err(GroundingAuditBatchError(diagnostics=grounding_res.errors))

  return Ok(grounding_res.value)


def lift_schema_valid(
  graph: LogicalGraph,
  *,
  strict_unknown_ops: bool = False,
) -> Result[SchemaValidationBatchError, ProvenGraph[SchemaValidPhase]]:
  """Validate structural schema invariants of `graph` and mint `ProvenGraph[SchemaValidPhase]`.

  Args:
      graph: Candidate `LogicalGraph` to canonicalize and validate.
      strict_unknown_ops: When `True`, operations absent from `Validator` fail validation.

  Returns:
      `Ok(ProvenGraph[SchemaValidPhase])` or `Err(SchemaValidationBatchError)`.
  """
  isolated = canonicalize_compiler_graph(graph)
  validator = _build_permissive_validator(isolated, strict_unknown_ops=strict_unknown_ops)
  outcome = prove_schema_valid(isolated, validator=validator)
  if isinstance(outcome, Valid):
    return Ok(outcome.value)
  return Err(SchemaValidationBatchError(diagnostics=outcome.errors))


def lift_acyclic_sorted(
  graph: ProvenGraph[SchemaValidPhase] | LogicalGraph,
) -> Result[GraphCycleDiagnosticError, ProvenGraph[AcyclicSortedPhase]]:
  """Prove acyclicity and topological node ordering from a `ProvenGraph[SchemaValidPhase]` or `LogicalGraph`.

  Args:
      graph: `ProvenGraph[SchemaValidPhase]` or raw `LogicalGraph`.

  Returns:
      `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(GraphCycleDiagnosticError)`.
  """
  raw = graph.thaw() if isinstance(graph, ProvenGraph) else graph
  return prove_graph_acyclic(raw)


def lift_sharding_valid(
  graph: ProvenGraph[AcyclicSortedPhase],
  *,
  level: ValidationLevel = ValidationLevel.STRICT,
) -> Result[ShardingValidationBatchError, ProvenGraph[ShardingValidPhase]]:
  """Validate SPMD sharding invariants on `graph` returning `Result[ShardingValidationBatchError, ...]`.

  Args:
      graph: Acyclic proven graph witness.
      level: Distributed validation strictness (`ValidationLevel.STRICT` by default).

  Returns:
      `Ok(ProvenGraph[ShardingValidPhase])` or `Err(ShardingValidationBatchError)`.
  """
  outcome = prove_sharding_valid(graph.thaw(), level=level)
  if isinstance(outcome, Valid):
    return Ok(
      ProvenGraph(
        frozen_graph=outcome.value.frozen_graph,
        ordered_node_ids=graph.ordered_node_ids,
      )
    )
  return Err(ShardingValidationBatchError(diagnostics=outcome.errors))


def lift_grounded(
  graph: ProvenGraph[AcyclicSchemaShardingPhase],
  *,
  snapshots: GroundingSnapshotSource = None,
  semantics: SemanticsManager | None = None,
  target_framework: str | None = None,
) -> Result[GroundingAuditBatchError, ProvenGraph[GroundedPhase]]:
  """Validate snapshot/semantic grounding on `graph` returning `Result[GroundingAuditBatchError, ...]`.

  Args:
      graph: Cumulative sharding-verified graph witness.
      snapshots: Certified `ProvenSnapshot[EnvelopeAndHydratedPhase]` or `SnapshotManifestType`.
      semantics: Optional `SemanticsManager` for target variant grounding.
      target_framework: Optional target framework identifier paired with `semantics`.

  Returns:
      `Ok(ProvenGraph[GroundedPhase])` or `Err(GroundingAuditBatchError)`.
  """
  outcome = validate_graph_grounding(
    graph,
    snapshots=snapshots,
    semantics=semantics,
    target_framework=target_framework,
  )
  if isinstance(outcome, Valid):
    return Ok(outcome.value)
  return Err(GroundingAuditBatchError(diagnostics=outcome.errors))


__all__ = [
  "AcyclicAndSchemaPhase",
  "AcyclicSchemaShardingPhase",
  "AcyclicSortedPhase",
  "FullyVerifiedPhase",
  "GraphCycleDiagnosticError",
  "GroundedPhase",
  "GroundingAuditBatchError",
  "GroundingSnapshotSource",
  "ProvenGraph",
  "SchemaValidPhase",
  "SchemaValidationBatchError",
  "ShardingValidPhase",
  "ShardingValidationBatchError",
  "lift_acyclic_sorted",
  "lift_grounded",
  "lift_schema_valid",
  "lift_sharding_valid",
  "prove_complete_pipeline",
  "prove_graph_acyclic",
  "validate_graph_grounding",
  "validate_graph_schema",
  "validate_graph_sharding",
]
