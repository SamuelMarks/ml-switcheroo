"""Phantom-Typed Proof-Carrying Graph Pipeline (`ProvenGraph[Phase]`).

Wraps `ml_switcheroo_ir` v0.0.8 phantom phase witnesses (`SchemaValidPhase`,
`AcyclicSortedPhase`, `ShardingValidPhase`, `GroundedPhase`) into explicit
`Result[DomainError, ProvenGraph[Phase]]` lifting combinators so compiler
frontends, optimization passes, and backends statically enforce DAG invariants.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import (
  AcyclicSortedPhase,
  Err,
  GroundedPhase,
  GroundingDiagnostic,
  Invalid,
  LogicalGraph,
  LogicalNode,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  ShardingValidPhase,
  Valid,
  prove_acyclic_sorted,
  prove_grounded,
  prove_schema_valid,
  prove_sharding_valid,
)
from ml_switcheroo_ir.schema.base import OpSchema
from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel
from ml_switcheroo_ir.validation.grounding import SnapshotManifestType
from ml_switcheroo_ir.validation.schema_validator import Validator

from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph
from ml_switcheroo.exceptions import (
  MLSwitcherooError,
  TopologicalSortError,
)
from ml_switcheroo.exceptions import (
  SnapshotGroundingError as _BaseSnapshotGroundingError,
)

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


class SchemaValidationError(MLSwitcherooError):
  """Domain error raised or returned when a ``LogicalGraph`` fails schema validation.

  Attributes:
      diagnostics: Tuple of fatal ``ValidationError`` items emitted by ``Validator``.
      message: Human-readable validation failure summary.
  """

  def __init__(self, diagnostics: tuple[ValidationError, ...], message: str = "") -> None:
    """Initialize ``SchemaValidationError`` from fatal schema diagnostics.

    Args:
        diagnostics: Tuple of fatal ``ValidationError`` records.
        message: Optional custom summary string.
    """
    summary = message or "; ".join(str(d) for d in diagnostics) or "Graph schema validation failed."
    super().__init__(summary)
    self.diagnostics: tuple[ValidationError, ...] = diagnostics
    self.message: str = summary


class ShardingError(MLSwitcherooError):
  """Domain error returned when SPMD sharding or pipeline stage validation fails.

  Attributes:
      diagnostics: Tuple of fatal sharding/pipeline ``ValidationError`` records.
      message: Human-readable sharding validation failure summary.
  """

  def __init__(self, diagnostics: tuple[ValidationError, ...], message: str = "") -> None:
    """Initialize ``ShardingError`` from fatal distributed validation diagnostics.

    Args:
        diagnostics: Tuple of fatal ``ValidationError`` records.
        message: Optional custom summary string.
    """
    summary = message or "; ".join(str(d) for d in diagnostics) or "Graph sharding validation failed."
    super().__init__(summary)
    self.diagnostics: tuple[ValidationError, ...] = diagnostics
    self.message: str = summary


class SnapshotGroundingError(_BaseSnapshotGroundingError):
  """Domain error returned when a ``LogicalGraph`` fails snapshot or catalog grounding.

  Attributes:
      diagnostics: Tuple of ``GroundingDiagnostic`` or ``ValidationError`` items.
      ungrounded_ops: Tuple of op names absent from ``SemanticsManager`` when checked.
      message: Human-readable grounding failure summary.
  """

  def __init__(
    self,
    diagnostics: tuple[GroundingDiagnostic | ValidationError, ...] = (),
    *,
    ungrounded_ops: tuple[str, ...] = (),
    message: str = "",
  ) -> None:
    """Initialize ``SnapshotGroundingError`` from grounding diagnostics or ungrounded op names.

    Args:
        diagnostics: Tuple of grounding or validation diagnostic records.
        ungrounded_ops: Tuple of ungrounded abstract/dialect op names.
        message: Optional custom summary string.
    """
    if message:
      summary = message
    elif ungrounded_ops:
      summary = f"Ungrounded operations in graph: {', '.join(ungrounded_ops)}"
    elif diagnostics:
      summary = "; ".join(str(d) for d in diagnostics)
    else:
      summary = "Snapshot grounding verification failed."
    super().__init__(summary)
    self.diagnostics: tuple[GroundingDiagnostic | ValidationError, ...] = diagnostics
    self.ungrounded_ops: tuple[str, ...] = ungrounded_ops
    self.message: str = summary


_BOUNDARY_OP_TYPES: frozenset[str] = frozenset({"Input", "Output", "Constant", "Parameter", "Identity"})


def build_permissive_schema_validator(graph: LogicalGraph) -> Validator:
  """Construct a ``Validator`` pre-populated with permissive arity schemas for custom dialect ops in ``graph``.

  Args:
      graph: Candidate ``LogicalGraph`` whose structural integrity (DAG edges, duplicate IDs) is checked.

  Returns:
      Configured ``Validator`` instance.
  """
  custom_ops: dict[str, OpSchema] = {}
  pending: list[LogicalGraph] = [graph]
  while pending:
    current = pending.pop()
    for node in current.nodes.values():
      if node.op_type not in custom_ops:
        custom_ops[node.op_type] = OpSchema(
          name=node.op_type,
          domain=node.domain,
        )
      pending.extend(sub for sub in node.subgraphs.values() if isinstance(sub, LogicalGraph))
  return Validator(registry=custom_ops)


def lift_schema_valid(
  graph: LogicalGraph,
  *,
  strict_unknown_ops: bool = False,
) -> Result[SchemaValidationError, ProvenGraph[SchemaValidPhase]]:
  """Verify structural schema invariants on ``graph`` and mint ``ProvenGraph[SchemaValidPhase]``.

  Args:
      graph: Candidate ``LogicalGraph`` to validate.
      strict_unknown_ops: When ``True``, uses default ONNX/ODL ``Validator`` without custom op registration.

  Returns:
      ``Ok(ProvenGraph[SchemaValidPhase])`` on valid schema, or ``Err(SchemaValidationError)``.
  """
  isolated = canonicalize_compiler_graph(graph)
  validator = Validator() if strict_unknown_ops else build_permissive_schema_validator(isolated)
  outcome = prove_schema_valid(isolated, validator=validator)
  if isinstance(outcome, Valid):
    return Ok(outcome.value)
  return Err(SchemaValidationError(outcome.errors))


def lift_acyclic_sorted(
  graph: ProvenGraph[SchemaValidPhase],
) -> Result[TopologicalSortError, ProvenGraph[AcyclicSortedPhase]]:
  """Verify strict DAG acyclicity on ``graph`` and mint ``ProvenGraph[AcyclicSortedPhase]``.

  Args:
      graph: Schema-validated ``ProvenGraph[SchemaValidPhase]``.

  Returns:
      ``Ok(ProvenGraph[AcyclicSortedPhase])`` with topologically sorted nodes, or ``Err(TopologicalSortError)``.
  """
  isolated = canonicalize_compiler_graph(graph.graph)
  res = prove_acyclic_sorted(isolated)
  if isinstance(res, Ok):
    return Ok(res.value)
  return Err(TopologicalSortError(str(res.error)))


def lift_sharding_valid(
  graph: ProvenGraph[AcyclicSortedPhase],
  *,
  level: ValidationLevel = ValidationLevel.STRICT,
) -> Result[ShardingError, ProvenGraph[ShardingValidPhase]]:
  """Verify SPMD sharding and pipeline stage invariants and mint ``ProvenGraph[ShardingValidPhase]``.

  Args:
      graph: Acyclic topologically sorted ``ProvenGraph[AcyclicSortedPhase]``.
      level: Distributed validation strictness level (defaults to ``ValidationLevel.STRICT``).

  Returns:
      ``Ok(ProvenGraph[ShardingValidPhase])`` or ``Err(ShardingError)``.
  """
  outcome = prove_sharding_valid(canonicalize_compiler_graph(graph.graph), level=level)
  if isinstance(outcome, Valid):
    return Ok(ProvenGraph(graph=outcome.value.graph, ordered_nodes=graph.ordered_nodes))
  return Err(ShardingError(outcome.errors))


def lift_snapshot_grounded(
  graph: ProvenGraph[AcyclicSortedPhase],
  semantics: SemanticsManager | None = None,
  *,
  snapshots_path: SnapshotManifestType = None,
  require_catalog_membership: bool = False,
) -> Result[SnapshotGroundingError, ProvenGraph[GroundedPhase]]:
  """Audit ``graph`` against ecosystem snapshots and optional ``SemanticsManager`` catalog.

  Args:
      graph: Acyclic topologically sorted ``ProvenGraph[AcyclicSortedPhase]``.
      semantics: Optional ``SemanticsManager`` used to verify catalog membership when requested.
      snapshots_path: Optional snapshot directory, manifest path, or in-memory snapshot mapping.
      require_catalog_membership: When ``True`` and ``semantics`` is provided, requires every
          non-boundary ``op_type`` to resolve via ``semantics.get_operation``.

  Returns:
      ``Ok(ProvenGraph[GroundedPhase])`` when grounded, or ``Err(SnapshotGroundingError)``.
  """
  if require_catalog_membership and semantics is not None:
    missing = [
      node.op_type
      for node in graph.ordered_nodes
      if node.op_type not in _BOUNDARY_OP_TYPES and semantics.get_operation(node.op_type) is None
    ]
    if missing:
      return Err(SnapshotGroundingError(ungrounded_ops=tuple(dict.fromkeys(missing))))

  cloned = canonicalize_compiler_graph(graph.graph)
  compute_nodes = {
    nid: LogicalNode(
      id=n.id,
      op_type=n.op_type,
      domain=n.domain,
      version=n.version,
      attributes=dict(n.attributes),
      inputs=[src for src in n.inputs if src in cloned.nodes and cloned.nodes[src].op_type not in _BOUNDARY_OP_TYPES],
      outputs=list(n.outputs),
    )
    for nid, n in cloned.nodes.items()
    if n.op_type not in _BOUNDARY_OP_TYPES
  }
  scratch_graph = LogicalGraph(name=cloned.name, nodes=compute_nodes)
  outcome = prove_grounded(scratch_graph, snapshots_path=snapshots_path)
  if isinstance(outcome, Invalid):
    return Err(SnapshotGroundingError(diagnostics=outcome.errors))
  return Ok(ProvenGraph(graph=cloned, ordered_nodes=graph.ordered_nodes))


__all__ = [
  "SchemaValidationError",
  "ShardingError",
  "SnapshotGroundingError",
  "TopologicalSortError",
  "build_permissive_schema_validator",
  "lift_acyclic_sorted",
  "lift_schema_valid",
  "lift_sharding_valid",
  "lift_snapshot_grounded",
]
