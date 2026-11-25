"""Unit tests for the Intermediate Representation (`IrAdapter` and `IrPythonAdapter`)."""

import json

from ml_switcheroo_ir import Err, LogicalGraph
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks import available_frameworks, get_adapter
from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  FrameworkSnapshot,
  ImportConfig,
  get_checkpointable,
  get_serialization_capable,
  require_checkpointable,
)
from ml_switcheroo.frameworks.ir import IrAdapter, IrPythonAdapter


def test_ir_adapter_registration() -> None:
  """Verify that the IR adapter is registered under both `ir` and `ml_switcheroo_ir`."""
  frameworks = available_frameworks()
  assert "ir" in frameworks
  assert "ml_switcheroo_ir" in frameworks

  adapter_ir = get_adapter("ir")
  adapter_sw = get_adapter("ml_switcheroo_ir")
  assert isinstance(adapter_ir, IrAdapter)
  assert isinstance(adapter_sw, IrPythonAdapter)


def test_ir_adapter_basic_properties_and_capabilities() -> None:
  """Verify metadata properties and `DialectCapabilities` on `IrAdapter` and `IrPythonAdapter`."""
  adapter = IrAdapter()
  assert adapter.display_name == "ML-Switcheroo IR (JSON)"
  assert adapter.inherits_from is None
  assert adapter.ui_priority == 85
  assert adapter._mode.value == "live"
  assert adapter._snapshot_data == FrameworkSnapshot()
  assert adapter.capabilities == DialectCapabilities(
    python_imports=adapter,
    rng=adapter,
    device=adapter,
    serialization=adapter,
    harness=adapter,
  )
  assert get_checkpointable("ir") is None
  assert get_serialization_capable("ir") is not None
  assert isinstance(require_checkpointable("ir"), Err)

  py_adapter = IrPythonAdapter()
  assert py_adapter.display_name == "ML-Switcheroo IR (Python)"
  assert py_adapter.inherits_from is None
  assert py_adapter.ui_priority == 86
  assert py_adapter._mode.value == "live"


def test_ir_adapter_import_configs() -> None:
  """Verify import alias and namespace configurations."""
  adapter = IrAdapter()
  pkg, alias = adapter.import_alias
  assert pkg == "ml_switcheroo_ir"
  assert alias == "sw_ir"

  namespaces = adapter.import_namespaces
  assert "ml_switcheroo_ir" in namespaces
  cfg1 = namespaces["ml_switcheroo_ir"]
  assert isinstance(cfg1, ImportConfig)
  assert cfg1.tier == SemanticTier.ARRAY_API
  assert cfg1.recommended_alias == "sw_ir"

  assert "ml_switcheroo_ir.schema" in namespaces
  cfg2 = namespaces["ml_switcheroo_ir.schema"]
  assert isinstance(cfg2, ImportConfig)
  assert cfg2.tier == SemanticTier.NEURAL
  assert cfg2.recommended_alias == "sw_schema"

  assert "ml_switcheroo_ir.types" in namespaces
  cfg3 = namespaces["ml_switcheroo_ir.types"]
  assert isinstance(cfg3, ImportConfig)
  assert cfg3.tier == SemanticTier.EXTRAS
  assert cfg3.recommended_alias == "sw_types"


def test_ir_adapter_test_config_and_harness() -> None:
  """Verify test harness configurations and code generation."""
  adapter = IrAdapter()
  config = adapter.test_config
  assert "import" in config
  assert "convert_input" in config
  assert "to_numpy" in config

  imports = adapter.harness_imports
  assert any("ml_switcheroo_ir" in imp for imp in imports)

  init_code = adapter.get_harness_init_code()
  assert "Validator" in init_code

  to_numpy = adapter.get_to_numpy_code()
  assert "np.asarray" in to_numpy


def test_ir_adapter_traits_and_specs() -> None:
  """Verify traits, supported tiers, and operation specifications."""
  adapter = IrAdapter()
  tiers = adapter.supported_tiers
  assert SemanticTier.ARRAY_API in tiers
  assert SemanticTier.NEURAL in tiers
  assert SemanticTier.EXTRAS in tiers

  assert adapter.declared_magic_args == []
  assert adapter.rng_seed_methods == []
  assert adapter.specifications == {}

  structural = adapter.structural_traits
  assert structural.module_base == "ml_switcheroo_ir.LogicalGraph"
  assert structural.forward_method == "build"
  assert not structural.requires_super_init

  plugin = adapter.plugin_traits
  assert plugin.supports_dynamic_shapes is True


def test_ir_adapter_device_rng_serialization_and_doc_url() -> None:
  """Verify device, RNG, JSON serialization syntax, and documentation URL lookup."""
  adapter = IrAdapter()
  assert adapter.get_device_syntax("cuda") == "mesh_axis='cuda'"
  assert adapter.get_device_syntax("cuda", "0") == "mesh_axis='cuda:0'"
  assert adapter.get_device_check_syntax() == "True"
  assert adapter.get_rng_split_syntax("rng_in", "key_out") == "key_out = sw_ir.split_prng(rng_in)"

  assert "import json" in adapter.get_serialization_imports()
  assert "write_text" in adapter.get_serialization_syntax("save", "'model.json'", "graph")
  assert "from_json" in adapter.get_serialization_syntax("load", "'model.json'")

  doc_url = adapter.get_doc_url("LogicalGraph")
  assert doc_url is not None
  assert "LogicalGraph.md" in doc_url


def test_ir_adapter_convert() -> None:
  """Verify `convert` method with valid JSON, invalid string, and raw objects."""
  adapter = IrAdapter()

  graph_dict = {
    "name": "LinearNet",
    "nodes": {
      "in1": {"id": "in1", "op_type": "Input"},
      "out1": {"id": "out1", "op_type": "Output", "inputs": ["in1"]},
    },
    "outputs": ["out1"],
  }
  json_str = json.dumps(graph_dict)

  converted = adapter.convert(json_str)
  assert isinstance(converted, LogicalGraph)
  assert converted.name == "LinearNet"

  invalid_str = "not a valid json {{"
  assert adapter.convert(invalid_str) == invalid_str

  raw_dict = {"key": 123}
  assert adapter.convert(raw_dict) == raw_dict


def test_ir_adapter_examples_and_definitions() -> None:
  """Verify example code generation and loaded definitions for JSON and Python IR adapters."""
  adapter = IrAdapter()
  example = adapter.get_example_code()
  assert "SampleModel" in example
  assert "nodes" in example
  assert "edges" in example

  tiered = adapter.get_tiered_examples()
  assert tiered["tier1_math"] == example
  assert adapter.definitions == {}

  py_adapter = IrPythonAdapter()
  py_example = py_adapter.get_example_code()
  assert "SampleModel" in py_example
  assert "LogicalGraph" in py_example
  assert "import ml_switcheroo_ir as sw_ir" in py_example
  assert py_adapter.get_tiered_examples()["tier1_math"] == py_example
