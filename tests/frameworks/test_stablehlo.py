"""Test suite for `StableHloAdapter` and its `HarnessExecutable` capability witness."""

from ml_switcheroo_ir import Err
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  InitMode,
  get_checkpointable,
  get_harness_executable,
  require_checkpointable,
)
from ml_switcheroo.frameworks.stablehlo import StableHloAdapter
from ml_switcheroo.semantics.schema import PluginTraits


def test_stablehlo_adapter_init() -> None:
  """Verify `StableHloAdapter` identity metadata and LIVE initialization mode."""
  adapter = StableHloAdapter()
  assert adapter.display_name == "StableHLO (MLIR)"
  assert adapter.ui_priority == 95
  assert adapter.inherits_from is None
  assert adapter._mode == InitMode.LIVE


def test_stablehlo_properties_and_harness_capability() -> None:
  """Verify `StableHloAdapter` PJRT harness capability and absence of checkpointing stubs."""
  adapter = StableHloAdapter()
  assert adapter.capabilities == DialectCapabilities(harness=adapter)
  assert get_checkpointable("stablehlo") is None
  assert get_harness_executable("stablehlo") is not None
  assert isinstance(require_checkpointable("stablehlo"), Err)

  assert SemanticTier.ARRAY_API in adapter.supported_tiers
  assert adapter.structural_traits.module_base is None
  assert isinstance(adapter.plugin_traits, PluginTraits)
  assert "import" in adapter.test_config
  assert adapter.harness_imports == []
  assert "jax.extend.backend" in adapter.get_harness_init_code()
  assert "xla_bridge" not in adapter.get_harness_init_code()
  assert "np.asarray(obj)" in adapter.get_to_numpy_code()
  assert adapter.convert(456) == "456"

  assert isinstance(adapter.definitions, dict)
  assert adapter.specifications == {}
  assert adapter.get_doc_url("stablehlo.abs") == "https://github.com/openxla/stablehlo/blob/main/docs/spec.md#abs"
  assert adapter.get_doc_url("other") is None

  examples = adapter.get_tiered_examples()
  assert "tier1_math" in examples
  assert "tier2_neural" in examples
  assert "tier3_extras" in examples
  assert "stablehlo.abs" in examples["tier1_math"]
