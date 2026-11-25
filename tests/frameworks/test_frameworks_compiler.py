"""Tests for MLIR and StableHLO framework adapters and capability witnesses."""

from unittest.mock import MagicMock, patch

from ml_switcheroo.frameworks.base import DialectCapabilities
from ml_switcheroo.frameworks.mlir import MlirAdapter
from ml_switcheroo.frameworks.stablehlo import StableHloAdapter


def test_mlir_adapter_properties() -> None:
  """Verify `MlirAdapter` semantic metadata, definitions, and empty runtime capabilities."""
  adapter = MlirAdapter()
  assert adapter.capabilities == DialectCapabilities()
  assert isinstance(adapter.supported_tiers, list)
  assert adapter.structural_traits is not None
  assert adapter.plugin_traits is not None

  with patch("ml_switcheroo.frameworks.mlir.load_definitions", return_value={"test": MagicMock()}):
    assert "test" in adapter.definitions

  assert adapter.specifications == {}
  assert adapter.get_doc_url("mlir.Module") is None
  assert isinstance(adapter.get_example_code(), str)
  assert isinstance(adapter.get_tiered_examples(), dict)


def test_stablehlo_adapter_properties() -> None:
  """Verify `StableHloAdapter` semantic metadata, PJRT `HarnessExecutable` capability, and doc URL."""
  adapter = StableHloAdapter()
  assert adapter.capabilities == DialectCapabilities(harness=adapter)
  assert isinstance(adapter.supported_tiers, list)
  assert adapter.structural_traits is not None
  assert adapter.plugin_traits is not None

  assert isinstance(adapter.test_config, dict)
  assert isinstance(adapter.harness_imports, list)
  assert isinstance(adapter.get_harness_init_code(), str)
  assert isinstance(adapter.get_to_numpy_code(), str)
  assert adapter.convert([1, 2]) == "[1, 2]"

  with patch("ml_switcheroo.frameworks.stablehlo.load_definitions", return_value={"test": MagicMock()}):
    assert "test" in adapter.definitions

  assert adapter.specifications == {}
  assert adapter.get_doc_url("stablehlo.Module") == "https://github.com/openxla/stablehlo/blob/main/docs/spec.md#Module"
  assert adapter.get_doc_url("test") is None
  assert isinstance(adapter.get_tiered_examples(), dict)
