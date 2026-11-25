"""Test suite for `MlirAdapter` and its minimal `DialectIdentity` + `SemanticSpecProvider` witnesses."""

from ml_switcheroo_ir import Err
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  InitMode,
  get_checkpointable,
  get_harness_executable,
  require_checkpointable,
)
from ml_switcheroo.frameworks.mlir import MlirAdapter
from ml_switcheroo.semantics.schema import PluginTraits


def test_mlir_adapter_init() -> None:
  """Verify `MlirAdapter` identity metadata and GHOST initialization mode."""
  adapter = MlirAdapter()
  assert adapter.display_name == "MLIR (Intermediate)"
  assert adapter.ui_priority == 90
  assert adapter.inherits_from is None
  assert adapter._mode == InitMode.GHOST


def test_mlir_properties_and_capabilities() -> None:
  """Verify `MlirAdapter` semantic metadata, examples, and empty runtime capabilities."""
  adapter = MlirAdapter()
  assert adapter.capabilities == DialectCapabilities()
  assert get_checkpointable("mlir") is None
  assert get_harness_executable("mlir") is None
  assert isinstance(require_checkpointable("mlir"), Err)

  assert SemanticTier.ARRAY_API in adapter.supported_tiers
  assert SemanticTier.NEURAL in adapter.supported_tiers
  assert adapter.structural_traits.module_base is None
  assert isinstance(adapter.plugin_traits, PluginTraits)
  assert isinstance(adapter.definitions, dict)
  assert adapter.specifications == {}
  assert adapter.get_doc_url("anything") is None

  examples = adapter.get_tiered_examples()
  assert "tier1_math" in examples
  assert "sw.module" in examples["tier1_math"]
  assert "sw.module" in adapter.get_example_code()
