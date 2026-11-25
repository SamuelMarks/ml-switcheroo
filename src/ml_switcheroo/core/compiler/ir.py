"""Canonical re-exports and typed v0.0.8 projection helpers for ``ml_switcheroo_ir``."""

from __future__ import annotations

import copy
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
  CANONICAL_OPTIMIZE_PIPELINE as CANONICAL_OPTIMIZE_PIPELINE,
)
from ml_switcheroo_ir import CSE_PASS as CSE_PASS
from ml_switcheroo_ir import DCE_PASS as DCE_PASS
from ml_switcheroo_ir import SHAPE_CONSTANT_PROP_PASS as SHAPE_CONSTANT_PROP_PASS
from ml_switcheroo_ir import AcyclicSortedPhase as AcyclicSortedPhase
from ml_switcheroo_ir import AttributeValue as AttributeValue
from ml_switcheroo_ir import AttrTerm as AttrTerm
from ml_switcheroo_ir import BaseFrontend as BaseFrontend
from ml_switcheroo_ir import CompilerBackend as IrCompilerBackend
from ml_switcheroo_ir import CyclicGraphError as CyclicGraphError
from ml_switcheroo_ir import DeviceLikeProtocol as DeviceLikeProtocol
from ml_switcheroo_ir import DimensionType as DimensionType
from ml_switcheroo_ir import DType as DType
from ml_switcheroo_ir import DTypeLikeProtocol as DTypeLikeProtocol
from ml_switcheroo_ir import EdgeList as EdgeList
from ml_switcheroo_ir import Endo as Endo
from ml_switcheroo_ir import Eq as Eq
from ml_switcheroo_ir import Err as Err
from ml_switcheroo_ir import GraphFrontend as GraphFrontend
from ml_switcheroo_ir import GraphTransformPass as GraphTransformPass
from ml_switcheroo_ir import GroundedPhase as GroundedPhase
from ml_switcheroo_ir import HashableWitness as HashableWitness
from ml_switcheroo_ir import Invalid as Invalid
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
from ml_switcheroo_ir import Ok as Ok
from ml_switcheroo_ir import OpName as OpName
from ml_switcheroo_ir import Ord as Ord
from ml_switcheroo_ir import Ordering as Ordering
from ml_switcheroo_ir import PartitionSpec as PartitionSpec
from ml_switcheroo_ir import PortRef as PortRef
from ml_switcheroo_ir import Pretty as Pretty
from ml_switcheroo_ir import ProvenGraph as ProvenGraph
from ml_switcheroo_ir import Result as Result
from ml_switcheroo_ir import SchemaValidPhase as SchemaValidPhase
from ml_switcheroo_ir import Semigroup as Semigroup
from ml_switcheroo_ir import ShardingValidPhase as ShardingValidPhase
from ml_switcheroo_ir import SymbolicDimProtocol as SymbolicDimProtocol
from ml_switcheroo_ir import SymbolicIntWrapperProtocol as SymbolicIntWrapperProtocol
from ml_switcheroo_ir import SymbolicNodeProtocol as SymbolicNodeProtocol
from ml_switcheroo_ir import SymInt as SymInt
from ml_switcheroo_ir import SymNode as SymNode
from ml_switcheroo_ir import TensorShape as TensorShape
from ml_switcheroo_ir import TensorSpec as TensorSpec
from ml_switcheroo_ir import Valid as Valid
from ml_switcheroo_ir import Validation as Validation
from ml_switcheroo_ir import compose_passes as compose_passes
from ml_switcheroo_ir import fixpoint_graph_pass as fixpoint_graph_pass
from ml_switcheroo_ir import is_non_bool_int as is_non_bool_int
from ml_switcheroo_ir import project_attribute_value as project_attribute_value
from ml_switcheroo_ir import prove_acyclic_sorted as prove_acyclic_sorted
from ml_switcheroo_ir import prove_grounded as prove_grounded
from ml_switcheroo_ir import prove_schema_valid as prove_schema_valid
from ml_switcheroo_ir import prove_sharding_valid as prove_sharding_valid
from ml_switcheroo_ir import topological_sort as _ir_topological_sort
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

from ml_switcheroo.exceptions import MLSwitcherooError, TopologicalSortError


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
  except ValueError as exc:
    raise TopologicalSortError(str(exc)) from exc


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


def _clone_attribute_value(val: AttributeValue) -> AttributeValue:
  """Deep-clone an ``AttributeValue``, delegating nested ``LogicalGraph`` values to ``clone_logical_graph``.

  Args:
      val: Candidate ``AttributeValue`` payload.

  Returns:
      Isolated deep copy of ``val`` safe for nested ``NodeDict`` structures.
  """
  if isinstance(val, LogicalGraph):
    return clone_logical_graph(val)
  if isinstance(val, dict):
    return {str(k): _clone_attribute_value(v) for k, v in val.items()}
  if isinstance(val, list):
    return [_clone_attribute_value(item) for item in val]
  if isinstance(val, tuple):
    return tuple(_clone_attribute_value(item) for item in val)
  return copy.deepcopy(val)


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


def run_proven_graph_pass(
  graph: ProvenGraph[_PhaseT],
  pass_fn: GraphTransformPass,
) -> Result[PassExecutionError, ProvenGraph[_PhaseT]]:
  """Execute a pure ``GraphTransformPass`` over a ``ProvenGraph[_PhaseT]`` without in-place mutation.

  Args:
      graph: Immutable ``ProvenGraph[_PhaseT]`` input witness.
      pass_fn: Pure ``GraphTransformPass`` endomorphism from ``ml_switcheroo_ir``.

  Returns:
      ``Ok(ProvenGraph[_PhaseT])`` preserving topological node ordering, or ``Err(PassExecutionError)``.
  """
  try:
    isolated_in = clone_logical_graph(graph.graph)
    transformed = pass_fn(isolated_in)
    isolated_out = clone_logical_graph(transformed)
    ordered = tuple(_ir_topological_sort(isolated_out, strict=True))
    return Ok(ProvenGraph(graph=isolated_out, ordered_nodes=ordered))
  except (CyclicGraphError, ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as exc:
    return Err(PassExecutionError(f"Graph pass execution failed: {exc}"))


__all__ = [
  "CANONICAL_OPTIMIZE_PIPELINE",
  "CSE_PASS",
  "DCE_PASS",
  "SHAPE_CONSTANT_PROP_PASS",
  "AcyclicSortedPhase",
  "AttrTerm",
  "AttributeValue",
  "BaseFrontend",
  "CyclicGraphError",
  "DType",
  "DTypeLikeProtocol",
  "DeviceLikeProtocol",
  "DimensionType",
  "EdgeList",
  "Endo",
  "Eq",
  "Err",
  "GraphFrontend",
  "GraphTransformPass",
  "GroundedPhase",
  "HashableWitness",
  "Invalid",
  "IrCompilerBackend",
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
  "Ok",
  "OpName",
  "Ord",
  "Ordering",
  "PartitionSpec",
  "PassExecutionError",
  "PortRef",
  "Pretty",
  "ProvenGraph",
  "Result",
  "SchemaValidPhase",
  "Semigroup",
  "ShardingValidPhase",
  "SymInt",
  "SymNode",
  "SymbolicDimProtocol",
  "SymbolicIntWrapperProtocol",
  "SymbolicNodeProtocol",
  "TensorShape",
  "TensorSpec",
  "Valid",
  "Validation",
  "ValidationError",
  "attr_term_to_json_value",
  "clone_logical_graph",
  "compose_passes",
  "embed_attribute_value",
  "extract_mesh_shape",
  "extract_partition_spec",
  "fixpoint_graph_pass",
  "format_symbolic_dimension",
  "is_non_bool_int",
  "normalize_dtype",
  "project_attribute_value",
  "project_json_attributes",
  "prove_acyclic_sorted",
  "prove_grounded",
  "prove_schema_valid",
  "prove_sharding_valid",
  "run_proven_graph_pass",
  "topological_sort",
]
