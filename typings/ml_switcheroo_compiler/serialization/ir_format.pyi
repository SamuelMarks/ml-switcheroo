"""Strict type stubs for `ml_switcheroo_compiler.serialization.ir_format`."""

from ml_switcheroo_ir import AcyclicSortedPhase, Codec, CodecError, LogicalGraph, ProvenGraph, Result

def graph_to_json(graph: LogicalGraph) -> str: ...
def json_to_graph(json_str: str) -> LogicalGraph: ...
def json_to_graph_result(json_str: str) -> Result[CodecError, LogicalGraph]: ...
def graph_to_yaml(graph: LogicalGraph) -> str: ...
def yaml_to_graph(yaml_str: str) -> LogicalGraph: ...
def yaml_to_graph_result(yaml_str: str) -> Result[CodecError, LogicalGraph]: ...

COMPILER_IR_STR_CODEC: Codec[str, LogicalGraph]
COMPILER_IR_YAML_CODEC: Codec[str, LogicalGraph]
COMPILER_IR_BYTES_CODEC: Codec[bytes, LogicalGraph]
COMPILER_PROVEN_ACYCLIC_JSON_CODEC: Codec[str, ProvenGraph[AcyclicSortedPhase]]

__all__ = [
  "COMPILER_IR_BYTES_CODEC",
  "COMPILER_IR_STR_CODEC",
  "COMPILER_IR_YAML_CODEC",
  "COMPILER_PROVEN_ACYCLIC_JSON_CODEC",
  "graph_to_json",
  "graph_to_yaml",
  "json_to_graph",
  "json_to_graph_result",
  "yaml_to_graph",
  "yaml_to_graph_result",
]
