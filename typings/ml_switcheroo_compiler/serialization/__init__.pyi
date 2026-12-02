"""Strict type stubs for `ml_switcheroo_compiler.serialization` (v0.0.4)."""

from ml_switcheroo_compiler.serialization.codecs import (
  FROZEN_TENSOR_ARCHIVE_CODEC as FROZEN_TENSOR_ARCHIVE_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FROZEN_TENSOR_ARCHIVE_EQ as FROZEN_TENSOR_ARCHIVE_EQ,
)
from ml_switcheroo_compiler.serialization.codecs import (
  TENSOR_MAP_BYTES_CODEC as TENSOR_MAP_BYTES_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  TENSOR_MAP_JSON_CODEC as TENSOR_MAP_JSON_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  UTF8_BYTES_STR_CODEC as UTF8_BYTES_STR_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FrozenTensorArchive as FrozenTensorArchive,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_IR_BYTES_CODEC as COMPILER_IR_BYTES_CODEC,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_IR_STR_CODEC as COMPILER_IR_STR_CODEC,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_IR_YAML_CODEC as COMPILER_IR_YAML_CODEC,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_PROVEN_ACYCLIC_JSON_CODEC as COMPILER_PROVEN_ACYCLIC_JSON_CODEC,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  graph_to_json as graph_to_json,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  graph_to_json_result as graph_to_json_result,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  graph_to_yaml as graph_to_yaml,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  json_to_graph as json_to_graph,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  json_to_graph_result as json_to_graph_result,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  yaml_to_graph as yaml_to_graph,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  yaml_to_graph_result as yaml_to_graph_result,
)

__all__ = [
  "COMPILER_IR_BYTES_CODEC",
  "COMPILER_IR_STR_CODEC",
  "COMPILER_IR_YAML_CODEC",
  "COMPILER_PROVEN_ACYCLIC_JSON_CODEC",
  "FROZEN_TENSOR_ARCHIVE_CODEC",
  "FROZEN_TENSOR_ARCHIVE_EQ",
  "TENSOR_MAP_BYTES_CODEC",
  "TENSOR_MAP_JSON_CODEC",
  "UTF8_BYTES_STR_CODEC",
  "FrozenTensorArchive",
  "graph_to_json",
  "graph_to_json_result",
  "graph_to_yaml",
  "json_to_graph",
  "json_to_graph_result",
  "yaml_to_graph",
  "yaml_to_graph_result",
]
