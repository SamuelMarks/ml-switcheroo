"""Strict type stubs for `ml_switcheroo_compiler.serialization.ir_format` (v0.0.4)."""

from ml_switcheroo_ir import AcyclicSortedPhase, Codec, CodecError, LogicalGraph, ProvenGraph, Result

def graph_to_json(graph: LogicalGraph) -> str:
  """Serialize `graph` to deterministic canonical JSON text.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      Serialized JSON string.
  """

def graph_to_json_result(graph: LogicalGraph) -> Result[CodecError, str]:
  """Serialize `graph` to JSON returning `Result[CodecError, str]`.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      `Ok(json_str)` or `Err(CodecError)`.
  """

def json_to_graph(json_str: str) -> LogicalGraph:
  """Deserialize `json_str` into a `LogicalGraph` at an imperative boundary.

  Args:
      json_str: Serialized JSON graph text.

  Returns:
      Decoded `LogicalGraph`.
  """

def json_to_graph_result(json_str: str) -> Result[CodecError, LogicalGraph]:
  """Deserialize `json_str` purely into `Result[CodecError, LogicalGraph]`.

  Args:
      json_str: Serialized JSON graph text.

  Returns:
      `Ok(LogicalGraph)` or `Err(CodecError)`.
  """

def graph_to_yaml(graph: LogicalGraph) -> str:
  """Serialize `graph` to canonical YAML text.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      Serialized YAML string.
  """

def yaml_to_graph(yaml_str: str) -> LogicalGraph:
  """Deserialize `yaml_str` into a `LogicalGraph` at an imperative boundary.

  Args:
      yaml_str: Serialized YAML graph text.

  Returns:
      Decoded `LogicalGraph`.
  """

def yaml_to_graph_result(yaml_str: str) -> Result[CodecError, LogicalGraph]:
  """Deserialize `yaml_str` purely into `Result[CodecError, LogicalGraph]`.

  Args:
      yaml_str: Serialized YAML graph text.

  Returns:
      `Ok(LogicalGraph)` or `Err(CodecError)`.
  """

def graph_to_protobuf(graph: LogicalGraph) -> bytes:
  """Encode `graph` into binary Protobuf wire bytes.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      Encoded Protobuf bytes.
  """

def graph_to_flatbuffers(graph: LogicalGraph) -> bytes:
  """Encode `graph` into binary FlatBuffers wire bytes.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      Encoded FlatBuffers bytes.
  """

COMPILER_IR_STR_CODEC: Codec[str, LogicalGraph]
COMPILER_IR_YAML_CODEC: Codec[str, LogicalGraph]
COMPILER_IR_BYTES_CODEC: Codec[bytes, LogicalGraph]
COMPILER_PROVEN_ACYCLIC_JSON_CODEC: Codec[str, ProvenGraph[AcyclicSortedPhase]]

__all__ = [
  "COMPILER_IR_BYTES_CODEC",
  "COMPILER_IR_STR_CODEC",
  "COMPILER_IR_YAML_CODEC",
  "COMPILER_PROVEN_ACYCLIC_JSON_CODEC",
  "graph_to_flatbuffers",
  "graph_to_json",
  "graph_to_json_result",
  "graph_to_protobuf",
  "graph_to_yaml",
  "json_to_graph",
  "json_to_graph_result",
  "yaml_to_graph",
  "yaml_to_graph_result",
]
