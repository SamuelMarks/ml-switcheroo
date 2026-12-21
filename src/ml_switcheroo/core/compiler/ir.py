"""Canonical re-exports and typed v0.0.11 projection helpers for ``ml_switcheroo_ir``."""

from __future__ import annotations

import copy
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
  ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE as ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
)
from ml_switcheroo_ir import (
  CANONICAL_OPTIMIZE_PIPELINE as CANONICAL_OPTIMIZE_PIPELINE,
)
from ml_switcheroo_ir import CSE_PASS as CSE_PASS
from ml_switcheroo_ir import DCE_PASS as DCE_PASS
from ml_switcheroo_ir import FROZEN_LOGICAL_GRAPH_EQ as FROZEN_LOGICAL_GRAPH_EQ
from ml_switcheroo_ir import FROZEN_LOGICAL_GRAPH_HASH as FROZEN_LOGICAL_GRAPH_HASH
from ml_switcheroo_ir import IR_DOMAIN_ERROR_EQ as IR_DOMAIN_ERROR_EQ
from ml_switcheroo_ir import IR_DOMAIN_ERROR_PRETTY as IR_DOMAIN_ERROR_PRETTY
from ml_switcheroo_ir import SHAPE_CONSTANT_PROP_PASS as SHAPE_CONSTANT_PROP_PASS
from ml_switcheroo_ir import AcyclicAndSchemaPhase as AcyclicAndSchemaPhase
from ml_switcheroo_ir import AcyclicSchemaShardingPhase as AcyclicSchemaShardingPhase
from ml_switcheroo_ir import AcyclicSortedPhase as AcyclicSortedPhase
from ml_switcheroo_ir import AttributeValue as AttributeValue
from ml_switcheroo_ir import AttrTerm as AttrTerm
from ml_switcheroo_ir import BaseFrontend as BaseFrontend
from ml_switcheroo_ir import Codec as Codec
from ml_switcheroo_ir import CodecError as CodecError
from ml_switcheroo_ir import CompilerBackend as IrCompilerBackend
from ml_switcheroo_ir import CyclicGraphError as CyclicGraphError
from ml_switcheroo_ir import DeviceLikeProtocol as DeviceLikeProtocol
from ml_switcheroo_ir import DimensionType as DimensionType
from ml_switcheroo_ir import DType as DType
from ml_switcheroo_ir import DTypeLikeProtocol as DTypeLikeProtocol
from ml_switcheroo_ir import EdgeList as EdgeList
from ml_switcheroo_ir import Endo as Endo
from ml_switcheroo_ir import EndoRewrite as EndoRewrite
from ml_switcheroo_ir import Eq as Eq
from ml_switcheroo_ir import Err as Err
from ml_switcheroo_ir import FrozenLogicalEdge as FrozenLogicalEdge
from ml_switcheroo_ir import FrozenLogicalGraph as FrozenLogicalGraph
from ml_switcheroo_ir import FrozenLogicalNode as FrozenLogicalNode
from ml_switcheroo_ir import FullyVerifiedPhase as FullyVerifiedPhase
from ml_switcheroo_ir import GraphCycleDiagnosticError as GraphCycleDiagnosticError
from ml_switcheroo_ir import GraphFrontend as GraphFrontend
from ml_switcheroo_ir import GraphTransformPass as GraphTransformPass
from ml_switcheroo_ir import GroundedPhase as GroundedPhase
from ml_switcheroo_ir import GroundingAuditBatchError as GroundingAuditBatchError
from ml_switcheroo_ir import HashableWitness as HashableWitness
from ml_switcheroo_ir import IdentifierParseError as IdentifierParseError
from ml_switcheroo_ir import Invalid as Invalid
from ml_switcheroo_ir import IrCodecDecodeError as IrCodecDecodeError
from ml_switcheroo_ir import IrDomainError as IrDomainError
from ml_switcheroo_ir import LogicalAxis as LogicalAxis
from ml_switcheroo_ir import LogicalEdge as LogicalEdge
from ml_switcheroo_ir import LogicalGraph as LogicalGraph
from ml_switcheroo_ir import LogicalMesh as LogicalMesh
from ml_switcheroo_ir import LogicalNode as LogicalNode
from ml_switcheroo_ir import LoopOptionsProtocol as LoopOptionsProtocol
from ml_switcheroo_ir import MeshLikeProtocol as MeshLikeProtocol
from ml_switcheroo_ir import Monoid as Monoid
from ml_switcheroo_ir import NodeDict as NodeDict
from ml_switcheroo_ir import NodeId as NodeId
from ml_switcheroo_ir import NonEmpty as NonEmpty
from ml_switcheroo_ir import Ok as Ok
from ml_switcheroo_ir import OpName as OpName
from ml_switcheroo_ir import Ord as Ord
from ml_switcheroo_ir import Ordering as Ordering
from ml_switcheroo_ir import PartitionSpec as PartitionSpec
from ml_switcheroo_ir import Polynomial as Polynomial
from ml_switcheroo_ir import PortRef as PortRef
from ml_switcheroo_ir import Pretty as Pretty
from ml_switcheroo_ir import ProvenGraph as ProvenGraph
from ml_switcheroo_ir import Result as Result
from ml_switcheroo_ir import SchemaValidationBatchError as SchemaValidationBatchError
from ml_switcheroo_ir import SchemaValidPhase as SchemaValidPhase
from ml_switcheroo_ir import Semigroup as Semigroup
from ml_switcheroo_ir import ShapeUnificationError as ShapeUnificationError
from ml_switcheroo_ir import ShardingValidationBatchError as ShardingValidationBatchError
from ml_switcheroo_ir import ShardingValidPhase as ShardingValidPhase
from ml_switcheroo_ir import SymBinaryOp as SymBinaryOp
from ml_switcheroo_ir import SymbolicConstraintTracker as SymbolicConstraintTracker
from ml_switcheroo_ir import SymbolicDimProtocol as SymbolicDimProtocol
from ml_switcheroo_ir import SymbolicIntWrapperProtocol as SymbolicIntWrapperProtocol
from ml_switcheroo_ir import SymbolicNodeProtocol as SymbolicNodeProtocol
from ml_switcheroo_ir import SymbolicSolver as SymbolicSolver
from ml_switcheroo_ir import SymCondition as SymCondition
from ml_switcheroo_ir import SymConst as SymConst
from ml_switcheroo_ir import SymExpr as SymExpr
from ml_switcheroo_ir import SymInt as SymInt
from ml_switcheroo_ir import SymNode as SymNode
from ml_switcheroo_ir import SymPiecewise as SymPiecewise
from ml_switcheroo_ir import SymUnaryOp as SymUnaryOp
from ml_switcheroo_ir import SymVar as SymVar
from ml_switcheroo_ir import TensorShape as TensorShape
from ml_switcheroo_ir import TensorSpec as TensorSpec
from ml_switcheroo_ir import TranslationIsoError as TranslationIsoError
from ml_switcheroo_ir import Valid as Valid
from ml_switcheroo_ir import Validation as Validation
from ml_switcheroo_ir import compose_passes as compose_passes
from ml_switcheroo_ir import fixpoint_graph_pass as fixpoint_graph_pass
from ml_switcheroo_ir import format_ir_domain_error as format_ir_domain_error
from ml_switcheroo_ir import freeze_graph as freeze_graph
from ml_switcheroo_ir import is_non_bool_int as is_non_bool_int
from ml_switcheroo_ir import project_attribute_value as project_attribute_value
from ml_switcheroo_ir import prove_acyclic_sorted as prove_acyclic_sorted
from ml_switcheroo_ir import prove_fully_verified as prove_fully_verified
from ml_switcheroo_ir import prove_grounded as prove_grounded
from ml_switcheroo_ir import prove_schema_valid as prove_schema_valid
from ml_switcheroo_ir import prove_sharding_valid as prove_sharding_valid
from ml_switcheroo_ir import thaw_graph as thaw_graph
from ml_switcheroo_ir import topological_sort as _ir_topological_sort
from ml_switcheroo_ir import upgrade_to_fully_verified as upgrade_to_fully_verified
from ml_switcheroo_ir import upgrade_to_schema_valid as upgrade_to_schema_valid
from ml_switcheroo_ir import upgrade_to_sharding_valid as upgrade_to_sharding_valid
from ml_switcheroo_ir.shapes import POLYNOMIAL_RING as POLYNOMIAL_RING
from ml_switcheroo_ir.shapes import POLYNOMIAL_SEMIRING as POLYNOMIAL_SEMIRING
from ml_switcheroo_ir.typeclasses import endo_monoid as endo_monoid
from ml_switcheroo_ir.types import (
  AttrBool,
  AttrBytes,
  AttrDomainTerm,
  AttrDType,
  AttrFloat,
  AttrInt,
  AttrModel,
  AttrNone,
  AttrProtocolLeaf,
  AttrScalarTerm,
  AttrSeq,
  AttrShape,
  AttrStr,
  AttrSymInt,
  AttrSymNode,
  AttrTensorSpec,
)
from ml_switcheroo_ir.types import embed_attribute_value as embed_attribute_value
from ml_switcheroo_ir.types import normalize_dtype as normalize_dtype
from ml_switcheroo_ir.validation import ValidationError as ValidationError
from pydantic import JsonValue

from ml_switcheroo.errors import IrDomainFault
from ml_switcheroo.exceptions import MLSwitcherooError, to_switcheroo_exception


def topological_sort(graph: LogicalGraph) -> list[LogicalNode]:
  """Topologically sort nodes in ``graph``, raising ``TopologicalSortError`` on cycles.

  Args:
      graph: ``LogicalGraph`` instance to sort.

  Returns:
      Topologically ordered list of ``LogicalNode`` instances.

  Raises:
      TopologicalSortError: If ``graph`` contains a dependency cycle or invalid topology.
  """
  try:
    return _ir_topological_sort(graph)
  except (CyclicGraphError, ValueError) as exc:
    cycle_ids = tuple(NodeId(nid) for nid in graph.nodes)
    fault = IrDomainFault(GraphCycleDiagnosticError(cycle_nodes=cycle_ids, message=str(exc)))
    raise to_switcheroo_exception(fault) from exc


@typing.runtime_checkable
class _SizedMeshProtocol(typing.Protocol):
  """Structural protocol for runtime mesh objects exposing both ``axis_names`` and ``shape``."""

  @property
  def axis_names(self) -> Sequence[str]:
    """Return ordered mesh dimension axis names.

    Returns:
        Ordered sequence of mesh axis names.
    """
    ...

  @property
  def shape(self) -> Sequence[int]:
    """Return ordered mesh dimension sizes.

    Returns:
        Ordered sequence of integer axis sizes.
    """
    ...


def extract_mesh_shape(
  mesh: LogicalMesh | MeshLikeProtocol | AttributeValue,
) -> dict[str, int] | None:
  """Extract a normalized axis-name-to-size mapping from a graph ``mesh`` value.

  Supports both ``LogicalMesh`` models and runtime ``MeshLikeProtocol`` instances
  introduced in ``ml_switcheroo_ir`` v0.0.8.

  Args:
      mesh: Candidate mesh value attached to ``LogicalGraph.mesh``.

  Returns:
      Dictionary mapping axis names to integer extents, or ``None`` if ``mesh``
      does not carry mesh dimensions.
  """
  if isinstance(mesh, LogicalMesh):
    return {str(k): int(v) for k, v in mesh.shape.items()}
  if isinstance(mesh, _SizedMeshProtocol):
    return {str(ax): int(dim) for ax, dim in zip(mesh.axis_names, mesh.shape, strict=False)}
  if isinstance(mesh, MeshLikeProtocol):
    return {str(ax): 1 for ax in mesh.axis_names}
  return None


def extract_partition_spec(
  sharding: PartitionSpec | str | dict[str, AttributeValue] | None,
) -> PartitionSpec | None:
  """Normalize a widened ``LogicalNode.sharding`` field into a ``PartitionSpec``.

  Args:
      sharding: Node sharding value (``PartitionSpec``, axis string, raw dict, or ``None``).

  Returns:
      Normalized ``PartitionSpec`` instance, or ``None`` if unsharded or unrecognized.
  """
  if isinstance(sharding, PartitionSpec):
    return sharding
  if isinstance(sharding, str):
    return PartitionSpec(axes=(sharding,))
  if isinstance(sharding, dict):
    raw_axes = sharding.get("axes")
    if isinstance(raw_axes, (list, tuple)):
      parsed_axes: list[str | tuple[str, ...] | None] = [
        tuple(str(item) for item in ax) if isinstance(ax, (list, tuple)) else (str(ax) if isinstance(ax, str) else None)
        for ax in raw_axes
      ]
      return PartitionSpec(axes=tuple(parsed_axes))
  return None


def format_symbolic_dimension(dim: DimensionType | float | None) -> int | str | None:
  """Project a ``DimensionType`` (including v0.0.8 symbolic protocols) to ``int | str | None``.

  Args:
      dim: Static integer, symbolic dimension node/wrapper, string, float, or ``None``.

  Returns:
      Non-boolean ``int`` for static dimensions, symbolic expression string for dynamic
      dimensions, or ``None`` when ``dim`` is ``None``.
  """
  if dim is None:
    return None
  if is_non_bool_int(dim):
    return dim
  if isinstance(dim, SymbolicIntWrapperProtocol):
    return str(dim.node)
  if isinstance(dim, SymbolicNodeProtocol):
    return str(dim)
  return str(dim)


def _scalar_attr_term_to_json(term: AttrScalarTerm) -> JsonValue:
  """Convert a closed ``AttrScalarTerm`` variant into a JSON-compatible scalar.

  Args:
      term: Closed scalar attribute term.

  Returns:
      JSON-compatible scalar value.
  """
  if isinstance(term, AttrNone):
    return None
  if isinstance(term, AttrBool):
    return term.value
  if isinstance(term, AttrInt):
    return term.value
  if isinstance(term, AttrFloat):
    return term.value
  if isinstance(term, AttrStr):
    return term.value
  return term.value.decode("utf-8", errors="replace")


def _domain_attr_term_to_json(term: AttrDomainTerm) -> JsonValue:
  """Convert a closed ``AttrDomainTerm`` variant into a JSON-compatible representation.

  Args:
      term: Closed IR domain attribute term.

  Returns:
      JSON-compatible representation of the domain value.
  """
  if isinstance(term, AttrDType):
    return term.value.value
  if isinstance(term, AttrShape):
    dims_json: list[JsonValue] = [d if is_non_bool_int(d) else str(format_symbolic_dimension(d)) for d in term.value.dims]
    return dims_json
  if isinstance(term, AttrTensorSpec):
    spec_dump: JsonValue = term.value.model_dump(mode="json")
    return spec_dump
  if isinstance(term, AttrSymNode):
    return str(term.value)
  if isinstance(term, AttrSymInt):
    return str(term.value.node)
  if isinstance(term, AttrModel):
    model_dump: JsonValue = term.value.model_dump(mode="json")
    return model_dump
  return str(term.value)


def attr_term_to_json_value(term: AttrTerm) -> JsonValue:
  """Exhaustively fold an ``ml_switcheroo_ir`` closed ``AttrTerm`` into ``JsonValue``.

  Args:
      term: Closed normal-form ``AttrTerm`` produced by ``project_attribute_value``.

  Returns:
      Strict ``pydantic.JsonValue`` representation.
  """
  if isinstance(term, (AttrNone, AttrBool, AttrInt, AttrFloat, AttrStr, AttrBytes)):
    return _scalar_attr_term_to_json(term)
  if isinstance(
    term,
    (AttrDType, AttrShape, AttrTensorSpec, AttrSymNode, AttrSymInt, AttrModel, AttrProtocolLeaf),
  ):
    return _domain_attr_term_to_json(term)
  if isinstance(term, AttrSeq):
    return [attr_term_to_json_value(item) for item in term.items]
  return {key: attr_term_to_json_value(sub) for key, sub in term.entries}


def project_json_attributes(
  attrs: Mapping[str, AttributeValue] | None,
  exclude_keys: frozenset[str] | set[str] = frozenset(),
) -> dict[str, JsonValue]:
  """Project an IR ``AttributeValue`` mapping into a deterministic ``JsonValue`` dictionary.

  Args:
      attrs: Optional mapping of attribute names to ``AttributeValue`` payloads.
      exclude_keys: Set of internal attribute keys to omit from the result.

  Returns:
      Sorted dictionary of ``JsonValue`` entries.
  """
  if not attrs:
    return {}
  return {
    str(key): attr_term_to_json_value(project_attribute_value(val))
    for key, val in sorted(attrs.items())
    if key not in exclude_keys
  }


@typing.runtime_checkable
class ToListProtocol(typing.Protocol):
  """Structural protocol for array or tensor leaves providing `.tolist()`."""

  def tolist(self) -> AttributeValue:
    """Project array or tensor elements into nested Python lists or scalars.

    Returns:
        Nested Python list or scalar `AttributeValue`.
    """


def _transform_attribute_value(
  val: AttributeValue | ToListProtocol,
  graph_fn: typing.Callable[[LogicalGraph], LogicalGraph],
) -> AttributeValue:
  """Recursively clone or canonicalize ``val``, delegating nested ``LogicalGraph`` values to ``graph_fn``.

  Args:
      val: Candidate ``AttributeValue`` or ``ToListProtocol`` payload.
      graph_fn: Recursive ``LogicalGraph`` transformation function.

  Returns:
      Isolated ``AttributeValue`` free of raw ``ToListProtocol`` wrappers.
  """
  if isinstance(val, LogicalGraph):
    return graph_fn(val)
  if isinstance(val, (bytes, bytearray)):
    return copy.deepcopy(val)
  if isinstance(val, ToListProtocol):
    return str(val) if type(val).__module__ == "unittest.mock" else _transform_attribute_value(val.tolist(), graph_fn)
  if isinstance(val, dict):
    return {str(k): _transform_attribute_value(v, graph_fn) for k, v in val.items()}
  if isinstance(val, list):
    return [_transform_attribute_value(item, graph_fn) for item in val]
  if isinstance(val, tuple):
    return tuple(_transform_attribute_value(item, graph_fn) for item in val)
  return copy.deepcopy(val)


def _clone_attribute_value(val: AttributeValue | ToListProtocol) -> AttributeValue:
  """Deep-clone an ``AttributeValue``, delegating nested ``LogicalGraph`` values to ``clone_logical_graph``.

  Args:
      val: Candidate ``AttributeValue`` or ``ToListProtocol`` payload.

  Returns:
      Isolated deep copy of ``val`` safe for nested ``NodeDict`` structures.
  """
  return _transform_attribute_value(val, clone_logical_graph)


def canonicalize_attribute_value(val: AttributeValue | ToListProtocol) -> AttributeValue:
  """Canonicalize an ``AttributeValue`` into JSON- and ``Eq``-safe normal form.

  Projects array/tensor leaves (``.tolist()``) into pure Python nested lists or scalars
  and recursively normalizes nested ``LogicalGraph`` instances.

  Args:
      val: Candidate ``AttributeValue`` or ``ToListProtocol`` from ``ml-switcheroo-compiler`` or IR passes.

  Returns:
      Canonicalized ``AttributeValue`` free of raw ``ndarray`` or ``Tensor`` wrappers.
  """
  return _transform_attribute_value(val, canonicalize_compiler_graph)


_PhaseT = typing.TypeVar("_PhaseT")


class PassExecutionError(MLSwitcherooError):
  """Domain error returned when a ``GraphTransformPass`` fails or breaks graph invariants.

  Attributes:
      message: Human-readable pass execution failure description.
  """

  def __init__(self, message: str) -> None:
    """Initialize ``PassExecutionError`` with ``message``.

    Args:
        message: Diagnostic failure string.
    """
    super().__init__(message)
    self.message: str = message


def _clone_logical_node(node: LogicalNode) -> LogicalNode:
  """Construct a pure deep clone of ``node``, recursively cloning nested ``LogicalGraph`` values.

  Args:
      node: Source ``LogicalNode`` instance.

  Returns:
      Freshly constructed ``LogicalNode`` with isolated attributes, specs, and subgraphs.
  """
  cloned_subgraphs = {
    str(k): clone_logical_graph(sg) if isinstance(sg, LogicalGraph) else copy.deepcopy(sg)
    for k, sg in node.subgraphs.items()
  }
  return LogicalNode(
    id=node.id,
    op_type=node.op_type,
    domain=node.domain,
    version=node.version,
    attributes={str(k): _clone_attribute_value(v) for k, v in node.attributes.items()},
    inputs=list(node.inputs),
    outputs=list(node.outputs),
    shape_metadata=tuple(node.shape_metadata) if node.shape_metadata is not None else None,
    source_ast_ref=node.source_ast_ref,
    sharding=copy.deepcopy(node.sharding) if node.sharding is not None else None,
    dtype=node.dtype,
    output_specs=[copy.deepcopy(s) for s in node.output_specs],
    subgraphs=cloned_subgraphs,
    device=copy.deepcopy(node.device) if node.device is not None else None,
    stream=node.stream,
    strides=node.strides,
  )


def _extract_node_subgraphs_and_attrs(
  node: LogicalNode,
) -> tuple[dict[str, LogicalGraph], dict[str, AttributeValue]]:
  """Split ``node`` subgraphs and attributes into canonicalized ``(subgraphs, clean_attrs)`` maps.

  Args:
      node: Source ``LogicalNode`` instance.

  Returns:
      Tuple of ``(merged_subgraphs, clean_attrs)``.
  """
  merged_subgraphs: dict[str, LogicalGraph] = {
    str(k): canonicalize_compiler_graph(sg) for k, sg in node.subgraphs.items() if isinstance(sg, LogicalGraph)
  }
  clean_attrs: dict[str, AttributeValue] = {}
  for raw_key, raw_val in node.attributes.items():
    key = str(raw_key)
    if isinstance(raw_val, LogicalGraph):
      merged_subgraphs[key] = canonicalize_compiler_graph(raw_val)
    else:
      clean_attrs[key] = canonicalize_attribute_value(raw_val)
  return merged_subgraphs, clean_attrs


def _canonicalize_logical_node(node: LogicalNode) -> LogicalNode:
  """Canonicalize ``node`` by lifting ``LogicalGraph`` attributes into ``node.subgraphs``.

  Args:
      node: Source ``LogicalNode`` potentially carrying compiler branch subgraphs or ndarrays in ``attributes``.

  Returns:
      Normal-form ``LogicalNode`` safe for ``ml_switcheroo_ir`` proof constructors and ``Eq``.
  """
  merged_subgraphs, clean_attrs = _extract_node_subgraphs_and_attrs(node)
  return LogicalNode(
    id=node.id,
    op_type=node.op_type,
    domain=node.domain,
    version=node.version,
    attributes=clean_attrs,
    inputs=list(node.inputs),
    outputs=list(node.outputs),
    shape_metadata=tuple(node.shape_metadata) if node.shape_metadata is not None else None,
    source_ast_ref=node.source_ast_ref,
    sharding=copy.deepcopy(node.sharding) if node.sharding is not None else None,
    dtype=node.dtype,
    output_specs=[copy.deepcopy(s) for s in node.output_specs],
    subgraphs=merged_subgraphs,
    device=copy.deepcopy(node.device) if node.device is not None else None,
    stream=node.stream,
    strides=node.strides,
  )


def clone_logical_graph(graph: LogicalGraph) -> LogicalGraph:
  """Create an isolated deep clone of ``graph`` purely without mutating ``graph``.

  Args:
      graph: Source ``LogicalGraph`` instance to clone.

  Returns:
      Deep-cloned ``LogicalGraph`` with independent nodes, edges, and nested subgraphs.
  """
  cloned_nodes = {nid: _clone_logical_node(node) for nid, node in graph.nodes.items()}
  cloned_sorted = (
    [cloned_nodes[n.id] if n.id in cloned_nodes else _clone_logical_node(n) for n in graph.sorted_nodes]
    if graph.sorted_nodes is not None
    else None
  )
  cloned_metadata = {
    str(k): copy.deepcopy(v) if isinstance(v, LoopOptionsProtocol) else _clone_attribute_value(v)
    for k, v in graph.metadata.items()
  }
  cloned = LogicalGraph(
    name=graph.name,
    nodes=cloned_nodes,
    inputs=list(graph.inputs),
    input_specs={str(k): copy.deepcopy(v) for k, v in graph.input_specs.items()},
    outputs=list(graph.outputs),
    mesh=copy.deepcopy(graph.mesh) if graph.mesh is not None else None,
    initializers=copy.deepcopy(graph.initializers),
    pipeline_topology=copy.deepcopy(graph.pipeline_topology) if graph.pipeline_topology is not None else None,
    attributes={str(k): _clone_attribute_value(v) for k, v in graph.attributes.items()},
    annotations={str(k): _clone_attribute_value(v) for k, v in graph.annotations.items()},
    metadata=cloned_metadata,
    sorted_nodes=cloned_sorted,
    loop_options=copy.deepcopy(graph.loop_options) if graph.loop_options is not None else None,
  )
  cloned._edge_value_names = dict(graph._edge_value_names)
  return cloned


def canonicalize_compiler_graph(graph: LogicalGraph) -> LogicalGraph:
  """Project a compiler ``LogicalGraph`` into pure ``ml_switcheroo_ir`` v0.0.8 normal form.

  Lifts nested ``LogicalGraph`` branch attributes (e.g., ``true_branch``, ``body_subgraph``)
  into ``node.subgraphs`` and converts tensor/ndarray leaves into canonical Python lists/scalars.

  Args:
      graph: Source ``LogicalGraph`` to canonicalize without mutating ``graph``.

  Returns:
      Normal-form ``LogicalGraph`` satisfying ``Eq``, JSON serialization, and ``ProvenGraph`` proofs.
  """
  canon_nodes = {nid: _canonicalize_logical_node(node) for nid, node in graph.nodes.items()}
  canon_sorted = (
    [canon_nodes[n.id] if n.id in canon_nodes else _canonicalize_logical_node(n) for n in graph.sorted_nodes]
    if graph.sorted_nodes is not None
    else None
  )
  canon_metadata = {
    str(k): copy.deepcopy(v) if isinstance(v, LoopOptionsProtocol) else canonicalize_attribute_value(v)
    for k, v in graph.metadata.items()
  }
  canon = LogicalGraph(
    name=graph.name,
    nodes=canon_nodes,
    inputs=list(graph.inputs),
    input_specs={str(k): copy.deepcopy(v) for k, v in graph.input_specs.items()},
    outputs=list(graph.outputs),
    mesh=copy.deepcopy(graph.mesh) if graph.mesh is not None else None,
    initializers=copy.deepcopy(graph.initializers),
    pipeline_topology=copy.deepcopy(graph.pipeline_topology) if graph.pipeline_topology is not None else None,
    attributes={str(k): canonicalize_attribute_value(v) for k, v in graph.attributes.items()},
    annotations={str(k): canonicalize_attribute_value(v) for k, v in graph.annotations.items()},
    metadata=canon_metadata,
    sorted_nodes=canon_sorted,
    loop_options=copy.deepcopy(graph.loop_options) if graph.loop_options is not None else None,
  )
  canon._edge_value_names = dict(graph._edge_value_names)
  return canon


def rehydrate_compiler_subgraphs(graph: LogicalGraph) -> LogicalGraph:
  """Mirror ``node.subgraphs`` back into ``node.attributes`` on an isolated clone for ``ml-switcheroo-compiler``.

  ``ml-switcheroo-compiler`` v0.0.3 visitors, autodiff rules, and evaluators inspect
  control-flow branch subgraphs via ``node.attributes[key]``. This pure endomorphism
  restores those entries without mutating the normal-form input ``graph``.

  Args:
      graph: Normal-form or raw ``LogicalGraph`` to prepare for ``ml-switcheroo-compiler``.

  Returns:
      Isolated ``LogicalGraph`` clone with ``node.subgraphs`` mirrored into ``node.attributes``.
  """
  rehydrated = canonicalize_compiler_graph(graph)
  for orig_id, rehydrated_node in rehydrated.nodes.items():
    sub_map, _ = _extract_node_subgraphs_and_attrs(graph.nodes[orig_id])
    for sg_key, sg_val in sub_map.items():
      mirrored_sg = rehydrate_compiler_subgraphs(sg_val)
      rehydrated_node.subgraphs[sg_key] = mirrored_sg
      rehydrated_node.attributes[sg_key] = mirrored_sg
  return rehydrated


COMPILER_TO_IR_NORMAL_FORM_ENDO: Endo[LogicalGraph] = Endo(app=canonicalize_compiler_graph)
IR_TO_COMPILER_SUBGRAPH_ENDO: Endo[LogicalGraph] = Endo(app=rehydrate_compiler_subgraphs)
COMPILER_GRAPH_BOUNDARY_CODEC: Codec[LogicalGraph, LogicalGraph] = Codec(
  encode=rehydrate_compiler_subgraphs,
  decode=lambda raw: Ok(canonicalize_compiler_graph(raw)),
)


def freeze_canonical_graph(graph: LogicalGraph | FrozenLogicalGraph) -> FrozenLogicalGraph:
  """Canonicalize and freeze ``graph`` into a hashable, ``Eq``-comparable ``FrozenLogicalGraph``.

  Args:
      graph: Mutable ``LogicalGraph`` or already-frozen ``FrozenLogicalGraph``.

  Returns:
      Deeply immutable ``FrozenLogicalGraph`` snapshot.
  """
  if isinstance(graph, FrozenLogicalGraph):
    return graph
  return freeze_graph(canonicalize_compiler_graph(graph))


def frozen_graphs_equal(
  lhs: LogicalGraph | FrozenLogicalGraph,
  rhs: LogicalGraph | FrozenLogicalGraph,
) -> bool:
  """Compare two mutable or frozen graphs using ``FROZEN_LOGICAL_GRAPH_EQ``.

  Args:
      lhs: Left mutable or frozen graph.
      rhs: Right mutable or frozen graph.

  Returns:
      ``True`` when canonical ``FrozenLogicalGraph`` snapshots are equal.
  """
  return FROZEN_LOGICAL_GRAPH_EQ.eq(freeze_canonical_graph(lhs), freeze_canonical_graph(rhs))


def run_proven_graph_pass(
  graph: ProvenGraph[_PhaseT],
  pass_fn: GraphTransformPass,
) -> Result[PassExecutionError, ProvenGraph[_PhaseT]]:
  """Execute a pure ``GraphTransformPass`` over a ``ProvenGraph[_PhaseT]`` without in-place mutation.

  Args:
      graph: Immutable ``ProvenGraph[_PhaseT]`` input witness.
      pass_fn: Pure ``GraphTransformPass`` endomorphism from ``ml_switcheroo_ir``.

  Returns:
      ``Ok(ProvenGraph[_PhaseT])`` preserving cumulative phase witness and topological ordering,
      or ``Err(PassExecutionError)``.
  """
  try:
    isolated_in = canonicalize_compiler_graph(graph.thaw())
    transformed = pass_fn(isolated_in)
    isolated_out = canonicalize_compiler_graph(transformed)
    ordered = tuple(_ir_topological_sort(isolated_out, strict=True))
    return Ok(ProvenGraph.mint(isolated_out, ordered_nodes=ordered))
  except (CyclicGraphError, ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as exc:
    return Err(PassExecutionError(f"Graph pass execution failed: {exc}"))


__all__ = [
  "ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE",
  "CANONICAL_OPTIMIZE_PIPELINE",
  "COMPILER_GRAPH_BOUNDARY_CODEC",
  "COMPILER_TO_IR_NORMAL_FORM_ENDO",
  "CSE_PASS",
  "DCE_PASS",
  "FROZEN_LOGICAL_GRAPH_EQ",
  "FROZEN_LOGICAL_GRAPH_HASH",
  "IR_DOMAIN_ERROR_EQ",
  "IR_DOMAIN_ERROR_PRETTY",
  "IR_TO_COMPILER_SUBGRAPH_ENDO",
  "POLYNOMIAL_RING",
  "POLYNOMIAL_SEMIRING",
  "SHAPE_CONSTANT_PROP_PASS",
  "AcyclicAndSchemaPhase",
  "AcyclicSchemaShardingPhase",
  "AcyclicSortedPhase",
  "AttrTerm",
  "AttributeValue",
  "BaseFrontend",
  "Codec",
  "CodecError",
  "CyclicGraphError",
  "DType",
  "DTypeLikeProtocol",
  "DeviceLikeProtocol",
  "DimensionType",
  "EdgeList",
  "Endo",
  "EndoRewrite",
  "Eq",
  "Err",
  "FrozenLogicalEdge",
  "FrozenLogicalGraph",
  "FrozenLogicalNode",
  "FullyVerifiedPhase",
  "GraphCycleDiagnosticError",
  "GraphFrontend",
  "GraphTransformPass",
  "GroundedPhase",
  "GroundingAuditBatchError",
  "HashableWitness",
  "IdentifierParseError",
  "Invalid",
  "IrCodecDecodeError",
  "IrCompilerBackend",
  "IrDomainError",
  "LogicalAxis",
  "LogicalEdge",
  "LogicalGraph",
  "LogicalMesh",
  "LogicalNode",
  "LoopOptionsProtocol",
  "MeshLikeProtocol",
  "Monoid",
  "NodeDict",
  "NodeId",
  "NonEmpty",
  "Ok",
  "OpName",
  "Ord",
  "Ordering",
  "PartitionSpec",
  "PassExecutionError",
  "Polynomial",
  "PortRef",
  "Pretty",
  "ProvenGraph",
  "Result",
  "SchemaValidPhase",
  "SchemaValidationBatchError",
  "Semigroup",
  "ShapeUnificationError",
  "ShardingValidPhase",
  "ShardingValidationBatchError",
  "SymBinaryOp",
  "SymCondition",
  "SymConst",
  "SymExpr",
  "SymInt",
  "SymNode",
  "SymPiecewise",
  "SymUnaryOp",
  "SymVar",
  "SymbolicConstraintTracker",
  "SymbolicDimProtocol",
  "SymbolicIntWrapperProtocol",
  "SymbolicNodeProtocol",
  "SymbolicSolver",
  "TensorShape",
  "TensorSpec",
  "ToListProtocol",
  "TranslationIsoError",
  "Valid",
  "Validation",
  "ValidationError",
  "attr_term_to_json_value",
  "canonicalize_attribute_value",
  "canonicalize_compiler_graph",
  "clone_logical_graph",
  "compose_passes",
  "embed_attribute_value",
  "endo_monoid",
  "extract_mesh_shape",
  "extract_partition_spec",
  "fixpoint_graph_pass",
  "format_ir_domain_error",
  "format_symbolic_dimension",
  "freeze_canonical_graph",
  "freeze_graph",
  "frozen_graphs_equal",
  "is_non_bool_int",
  "normalize_dtype",
  "project_attribute_value",
  "project_json_attributes",
  "prove_acyclic_sorted",
  "prove_fully_verified",
  "prove_grounded",
  "prove_schema_valid",
  "prove_sharding_valid",
  "rehydrate_compiler_subgraphs",
  "run_proven_graph_pass",
  "thaw_graph",
  "topological_sort",
  "upgrade_to_fully_verified",
  "upgrade_to_schema_valid",
  "upgrade_to_sharding_valid",
]
