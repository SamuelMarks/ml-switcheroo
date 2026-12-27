"""Intermediate Representation (IR) Compiler Backend.

This module serializes LogicalGraph instances into canonical JSON format or
executable Python code conforming to the `ml_switcheroo_ir` specification.
"""

import json
import typing

from ml_switcheroo_compiler.contracts.iso import CheckedIso
from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerDomainError, FrontendLiftFault
from ml_switcheroo_ir import AttributeValue, Err, Ok, Result
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend, coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.backends.python_strategies.init import _INTERNAL_TRIVIA_KEYS
from ml_switcheroo.core.compiler.ir import (
  AcyclicSortedPhase,
  LogicalEdge,
  LogicalGraph,
  ProvenGraph,
  extract_mesh_shape,
  extract_partition_spec,
)

if typing.TYPE_CHECKING:
  from ml_ecosystem_snapshots.grounding.models import GroundingReport

  from ml_switcheroo.semantics.manager import SemanticsManager


@typing.runtime_checkable
class _PendingEdgesProtocol(typing.Protocol):
  """Protocol for LogicalGraph instances exposing `_pending_edges`."""

  _pending_edges: list[LogicalEdge]


class IrBackend(CompilerBackend):
  """Compiler backend emitting Intermediate Representation (IR) artifacts.

  Serializes the input LogicalGraph into either a canonical JSON schema
  or programmatic Python CST statements using `ml_switcheroo_ir`.

  Attributes:
      semantics: Optional semantics manager for operator and attribute resolution.
      format: Target output format, either 'json' or 'python'.
  """

  def __init__(
    self,
    semantics: "SemanticsManager | None" = None,
    format: str = "json",
  ) -> None:
    """Initialize the IR backend with semantics and format settings.

    Args:
        semantics: Optional semantics manager or configuration.
        format: Serialization format ('json' or 'python'). Defaults to 'json'.
    """
    self.semantics = semantics
    self.format = format

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Serialize a ``ProvenGraph[AcyclicSortedPhase]`` into canonical IR JSON or Python code.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Serialized JSON or Python source string.
    """
    self._validate_graph(proven.graph)
    if self.format == "python":
      return self.compile_proven_to_python(proven)
    return self.compile_proven_to_json(proven)

  @override
  def compile(self, graph: LogicalGraph) -> str:
    """Validate and compile a ``LogicalGraph`` into IR text via ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        graph: Intermediate representation graph to serialize.

    Returns:
        str: Serialized JSON or Python code representing the computation graph.
    """
    self._validate_graph(graph)
    proven = coerce_to_acyclic_proven(graph)
    return self.compile_proven(proven)

  def _validate_graph(self, graph: LogicalGraph) -> None:
    """Validate graph topology and structure before compilation.

    Args:
        graph: The LogicalGraph to validate.

    Raises:
        ValueError: If a dangling edge or node collision is detected.
    """
    if not isinstance(graph, LogicalGraph):
      raise ValueError("Input graph must be an instance of LogicalGraph.")

    node_ids = set(graph.nodes.keys())
    all_edges = list(graph.edges)
    if isinstance(graph, _PendingEdgesProtocol) and isinstance(graph._pending_edges, list):
      all_edges.extend(graph._pending_edges)

    for edge in all_edges:
      if edge.source not in node_ids:
        raise ValueError(f"Dangling edge source '{edge.source}' not found in graph nodes.")
      if edge.target not in node_ids:
        raise ValueError(f"Dangling edge target '{edge.target}' not found in graph nodes.")

  def compile_to_json(self, graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase]) -> str:
    """Serialize a ``LogicalGraph`` or ``ProvenGraph[AcyclicSortedPhase]`` into canonical JSON.

    Args:
        graph: ``LogicalGraph`` or ``ProvenGraph[AcyclicSortedPhase]`` to serialize.

    Returns:
        str: Indented and sorted JSON string.
    """
    proven = coerce_to_acyclic_proven(graph, allow_cycle_fallback=True)
    return self.compile_proven_to_json(proven)

  @classmethod
  def _serialize_attr_json(cls, value: AttributeValue) -> JsonValue:
    """Convert an ``AttributeValue`` into a lossless JSON-compatible ``JsonValue``.

    Args:
        value: Attribute value from ``LogicalNode.attributes``.

    Returns:
        JSON-compatible scalar, list, or dictionary value.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
      return value
    if isinstance(value, (list, tuple)):
      return [cls._serialize_attr_json(item) for item in value]
    if isinstance(value, dict):
      return {str(k): cls._serialize_attr_json(v) for k, v in sorted(value.items())}
    return str(value)

  def compile_proven_to_json(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Serialize a ``ProvenGraph[AcyclicSortedPhase]`` into canonical, deterministic JSON.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        str: Indented and sorted JSON string.
    """
    graph = proven.graph
    sorted_nodes = list(proven.ordered_nodes)

    # Build node-level inputs map from edges preserving exact positional (target_idx, order)
    incoming_by_target: dict[str, list[tuple[int, int, str]]] = {n.id: [] for n in sorted_nodes}
    for edge_idx, edge in enumerate(graph.edges):
      incoming_by_target.setdefault(edge.target, []).append((edge.target_idx, edge_idx, edge.source))
    inputs_map: dict[str, list[str]] = {
      target_id: [src for _, _, src in sorted(entries)] for target_id, entries in incoming_by_target.items()
    }

    nodes_payload: list[dict[str, JsonValue]] = []
    for node in sorted_nodes:
      op_type = str(node.op_type)
      node_attrs = node.attributes
      sorted_attrs: dict[str, JsonValue] = {
        str(k): self._serialize_attr_json(v) for k, v in sorted(node_attrs.items()) if k not in _INTERNAL_TRIVIA_KEYS
      }
      edge_inputs = list(inputs_map.get(node.id, []))
      ordered_node_inputs: list[JsonValue] = [
        str(inp)
        for inp in (
          list(node.inputs)
          if node.inputs and len(node.inputs) == len(edge_inputs) and set(node.inputs) == set(edge_inputs)
          else edge_inputs
        )
      ]
      node_dict: dict[str, JsonValue] = {
        "id": node.id,
        "kind": op_type,
        "op_type": op_type,
        "domain": str(node.domain),
        "version": int(node.version),
        "metadata": sorted_attrs,
        "attributes": sorted_attrs,
        "inputs": ordered_node_inputs,
      }
      sharding_spec = extract_partition_spec(node.sharding)
      if sharding_spec is not None:
        sharding_dump: dict[str, JsonValue] = sharding_spec.model_dump(mode="json")
        node_dict["sharding"] = {
          "axes": sharding_dump.get("axes", []),
        }
      nodes_payload.append(node_dict)

    edges_payload: list[JsonValue] = [
      (
        {"source": edge.source, "target": edge.target, "target_idx": edge.target_idx}
        if edge.target_idx != 0
        else {"source": edge.source, "target": edge.target}
      )
      for _, edge in sorted(
        enumerate(graph.edges),
        key=lambda pair: (pair[1].target, pair[1].target_idx, pair[0], pair[1].source),
      )
    ]

    payload: dict[str, JsonValue] = {
      "name": graph.name,
      "nodes": list(nodes_payload),
      "edges": edges_payload,
      "inputs": [str(inp) for inp in graph.inputs],
      "outputs": [str(out) for out in graph.outputs],
    }

    mesh_shape_dict = extract_mesh_shape(graph.mesh)
    if mesh_shape_dict is not None:
      mesh_shape: dict[str, JsonValue] = {str(k): int(v) for k, v in sorted(mesh_shape_dict.items())}
      payload["mesh"] = {
        "shape": mesh_shape,
      }

    return json.dumps(payload, indent=2, sort_keys=True)

  def compile_to_python(self, graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase]) -> str:
    """Emit Python code constructing ``graph`` via ``ml_switcheroo_ir``.

    Args:
        graph: ``LogicalGraph`` or ``ProvenGraph[AcyclicSortedPhase]`` to compile.

    Returns:
        str: Valid Python source code building the graph.
    """
    proven = coerce_to_acyclic_proven(graph, allow_cycle_fallback=True)
    return self.compile_proven_to_python(proven)

  def compile_proven_to_python(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Emit Python code constructing ``proven.graph`` in proven topological order.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        str: Valid Python source code building the graph.
    """
    graph = proven.graph
    lines: list[str] = [
      '"""Auto-generated LogicalGraph definition."""',
      "",
      "import ml_switcheroo_ir as sw_ir",
      "",
      "def build_graph() -> sw_ir.LogicalGraph:",
      '    """Construct and return the LogicalGraph."""',
    ]

    mesh_shape_dict = extract_mesh_shape(graph.mesh)
    if mesh_shape_dict is not None:
      mesh_repr = repr(dict(sorted(mesh_shape_dict.items())))
      lines.append(f"    mesh = sw_ir.LogicalMesh(shape={mesh_repr})")
    else:
      lines.append("    mesh = None")

    lines.append("    nodes = {")
    for node in proven.ordered_nodes:
      op_type = node.op_type
      node_attrs = node.attributes
      clean_attrs = {k: v for k, v in sorted(node_attrs.items()) if k not in _INTERNAL_TRIVIA_KEYS}
      meta_str = repr(clean_attrs)
      sharding_str = "None"
      sharding_spec = extract_partition_spec(node.sharding)
      if sharding_spec is not None:
        sharding_str = f"sw_ir.PartitionSpec(axes={sharding_spec.axes!r})"

      lines.append(f"        {node.id!r}: sw_ir.LogicalNode(")
      lines.append(f"            id={node.id!r},")
      lines.append(f"            op_type={op_type!r},")
      lines.append(f"            domain={node.domain!r},")
      lines.append(f"            version={node.version},")
      lines.append(f"            attributes={meta_str},")
      lines.append(f"            sharding={sharding_str},")
      lines.append("        ),")
    lines.append("    }")

    lines.append("    edges = [")
    lines.extend(
      (
        f"        sw_ir.LogicalEdge(source={edge.source!r}, target={edge.target!r}, target_idx={edge.target_idx}),"
        if edge.target_idx != 0
        else f"        sw_ir.LogicalEdge(source={edge.source!r}, target={edge.target!r}),"
      )
      for _, edge in sorted(
        enumerate(graph.edges),
        key=lambda pair: (pair[1].target, pair[1].target_idx, pair[0], pair[1].source),
      )
    )
    lines.append("    ]")

    lines.append("    return sw_ir.LogicalGraph(")
    lines.append(f"        name={graph.name!r},")
    lines.append("        nodes=nodes,")
    lines.append("        edges=edges,")
    lines.append(f"        inputs={list(graph.inputs)!r},")
    lines.append(f"        outputs={list(graph.outputs)!r},")
    lines.append("        mesh=mesh,")
    lines.append("    )")
    lines.append("")

    return "\n".join(lines)

  def validate_op(
    self,
    op_name: str,
    inputs_count: int | None = None,
    attributes: list[str] | None = None,
  ) -> "GroundingReport | None":
    """Validate an ONNX operator specification against standard schema.

    Args:
        op_name: ONNX operator name (e.g. 'MatMul', 'Conv', 'Relu').
        inputs_count: Optional number of expected inputs.
        attributes: Optional list of attribute names to validate.

    Returns:
        Optional[GroundingReport]: A GroundingReport if ml_ecosystem_snapshots is available, or None.
    """
    from ml_ecosystem_snapshots.grounding.compiler import validate_onnx_op

    try:
      report: "GroundingReport" = validate_onnx_op(
        op_name=op_name,
        inputs_count=inputs_count,
        attributes=attributes,
      )
      return report
    except (OSError, SyntaxError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
      return None


def build_proven_graph_ir_iso(ir_format: str = "python") -> CheckedIso[ProvenGraph[AcyclicSortedPhase], str]:
  """Construct a ``CheckedIso[ProvenGraph[AcyclicSortedPhase], str]`` for Python or JSON IR roundtrips.

  Args:
      ir_format: ``'python'`` or ``'json'`` serialization format.

  Returns:
      ``CheckedIso[ProvenGraph[AcyclicSortedPhase], str]`` witness.
  """
  from ml_switcheroo.core.compiler.frontends.ir import IrFrontend
  from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph
  from ml_switcheroo.core.compiler.proven_pipeline import prove_graph_acyclic
  from ml_switcheroo.exceptions import MLSwitcherooError

  def _to_ir(proven: ProvenGraph[AcyclicSortedPhase]) -> Result[CompilerDomainError, str]:
    """Emit Python or JSON IR string from ``proven``.

    Args:
        proven: ``ProvenGraph[AcyclicSortedPhase]`` witness.

    Returns:
        ``Ok(ir_text)`` or ``Err(BackendEmitFault)``.
    """
    try:
      return Ok(IrBackend(format=ir_format).compile_proven(proven))
    except (ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(BackendEmitFault(backend=f"ir_{ir_format}", node_id=None, op_type=None, reason=str(exc)))

  def _from_ir(ir_text: str) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Parse Python or JSON IR text back into ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        ir_text: Serialized IR text.

    Returns:
        ``Ok(ProvenGraph[AcyclicSortedPhase])`` or ``Err(FrontendLiftFault)``.
    """
    if not ir_text or not ir_text.strip():
      return Err(FrontendLiftFault(source_span=None, node_type=f"ir_{ir_format}", reason="Empty IR text."))
    try:
      graph = canonicalize_compiler_graph(IrFrontend(ir_text).parse_to_graph())
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendLiftFault(source_span=None, node_type=f"ir_{ir_format}", reason=str(exc)))
    acyc = prove_graph_acyclic(graph)
    if isinstance(acyc, Err):
      return Err(FrontendLiftFault(source_span=None, node_type=f"ir_{ir_format}", reason=str(acyc.error)))
    return acyc

  return CheckedIso(to_target=_to_ir, from_target=_from_ir)


PROVEN_GRAPH_PYTHON_IR_ISO: CheckedIso[ProvenGraph[AcyclicSortedPhase], str] = build_proven_graph_ir_iso("python")
PROVEN_GRAPH_JSON_IR_ISO: CheckedIso[ProvenGraph[AcyclicSortedPhase], str] = build_proven_graph_ir_iso("json")
