"""Test suite for the Registry Loader Extra module."""

from typing import ClassVar
from unittest.mock import MagicMock

import pytest
from pydantic import JsonValue

import ml_switcheroo.semantics.registry_loader as registry_loader
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.registry_loader import RegistryLoader


def test_registry_loader_exceptions(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
  """Verify `RegistryLoader` handles registry loader exceptions as expected.

  Args:
      monkeypatch (pytest.MonkeyPatch): Pytest fixture.
      caplog (pytest.LogCaptureFixture): Pytest fixture.
  """

  class BadTraitsAdapter:
    """Sentinel `BadTraitsAdapter` fixture class used in registry loader tests."""

    class FakeTraits:
      """Test double `FakeTraits` implementing `model_dump` for registry loader tests."""

      def model_dump(self, **kwargs: JsonValue) -> dict[str, JsonValue]:
        """Mock implementation of model dump.

        Args:
            **kwargs: Keyword arguments.

        Raises:
            ValueError: Exception.

        Returns:
            Resulting `dict[str, JsonValue]` from model dump.
        """
        raise ValueError("bad traits")

    structural_traits = FakeTraits()
    plugin_traits = FakeTraits()

  class BadWiringAdapter:
    """Test double `BadWiringAdapter` implementing `apply_wiring` for registry loader tests."""

    def apply_wiring(self, snap: dict[str, JsonValue]) -> None:
      """Applies wiring.

      Args:
          snap: Snapshot argument.

      Raises:
          ValueError: Exception.
      """
      raise ValueError("bad wiring")

  def mock_get(fw: str) -> BadTraitsAdapter | BadWiringAdapter | None:
    """Provides a mock get for testing.

    Args:
        fw (str): Framework string.

    Returns:
        Adapter or None.
    """
    if fw == "dummy":
      return None
    if fw == "dummy_traits":
      return BadTraitsAdapter()
    if fw == "dummy_wiring":
      return BadWiringAdapter()
    return None

  monkeypatch.setattr(registry_loader, "get_adapter", mock_get)
  monkeypatch.setattr(registry_loader, "available_frameworks", lambda: ["dummy", "dummy_traits", "dummy_wiring"])
  manager = MagicMock()
  manager.framework_configs = {"dummy_traits": {}, "dummy_wiring": {}}
  loader = RegistryLoader(manager)
  loader._hydrate_adapters()
  assert "Failed to load structural traits for dummy_traits" in caplog.text
  assert "Failed to apply wiring for dummy_wiring" in caplog.text


def test_registry_loader_prelabel_and_plugin_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verifies the pre-labeling of lowercase keys and plugin metadata loading.

  Args:
      monkeypatch (pytest.MonkeyPatch): Pytest fixture.
  """
  # test pre-label
  manager = MagicMock()
  manager.data = {}
  manager.test_templates = {}
  manager._key_origins = {}
  loader = RegistryLoader(manager)

  class MockDef:
    """Mock def."""

    def model_dump(self, **kwargs: JsonValue) -> dict[str, JsonValue]:
      """Model dump.

      Args:
          **kwargs: Keyword arguments.

      Returns:
          dict: Empty dictionary.
      """
      return {}

  # For pre-labeling to happen in _hydrate_adapters, we need a valid adapter with definitions
  class ValidAdapter:
    """Valid adapter."""

    @property
    def definitions(self) -> dict[str, MockDef]:
      """Definitions.

      Returns:
          dict: Dictionary of definitions.
      """
      return {"lower_case_op": MockDef(), "UpperCaseOp": MockDef()}

  monkeypatch.setattr(registry_loader, "get_adapter", lambda _: ValidAdapter())
  monkeypatch.setattr(registry_loader, "available_frameworks", lambda: ["valid"])
  manager.framework_configs = {"valid": {}}

  loader._hydrate_adapters()

  # Check line 157
  assert manager._key_origins.get("lower_case_op") == "array"
  assert manager._key_origins.get("UpperCaseOp") == "neural"

  # Check lines 247-248
  # mock hooks.get_all_hook_metadata
  class MockSpec:
    """Mock spec.

    Attributes:
        ops: Configured `ClassVar[dict[str, RuntimeTensorOrValue]]` attribute on `MockSpec`.
    """

    ops: ClassVar[dict[str, RuntimeTensorOrValue]] = {"plugin_op": {"frameworks": {"jax": {}}}}

  monkeypatch.setattr(registry_loader.hooks, "get_all_hook_metadata", lambda: {"my_plugin": MockSpec()})
  manager.data = {}
  loader._hydrate_plugins()

  # verify merge_tier_data was called by inspecting the mocked merge or side effect
  # since we use MagicMock, we just check that manager._key_origins got the new origin
  assert manager._key_origins.get("plugin_op") == "extras"


def test_index_variants_edge_cases() -> None:
  """Test index_variants when _variant_cache is missing, variants is not dict, or variant is None."""
  # Case 1: no _variant_cache
  mgr = MagicMock()
  del mgr._variant_cache
  loader = RegistryLoader(mgr)
  loader.index_variants()

  # Case 2: variants is not dict, variant is None
  mgr2 = MagicMock()
  mgr2._variant_cache = {}
  mgr2.data = {
    "op1": {"variants": "not_a_dict"},
    "op2": {"variants": {"jax": None, "torch": {"api": "torch.op2"}}},
    "op3": "not_a_dict_details",
  }
  loader2 = RegistryLoader(mgr2)
  loader2.index_variants()
  assert ("op2", "torch") in mgr2._variant_cache
  assert ("op2", "jax") not in mgr2._variant_cache


def test_registry_loader_remaining_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Test remaining branches in registry loader.

  Args:
      monkeypatch (pytest.MonkeyPatch): Pytest monkeypatch fixture.
  """
  manager = MagicMock()
  manager.framework_configs = {"test_fw": {}}
  manager._key_origins = {}
  manager._providers = {}
  manager._source_registry = {}
  manager.data = {}

  class MockSpec:
    """Mock spec."""

    def model_dump(self, **kwargs: JsonValue) -> dict[str, JsonValue]:
      """Model dump.

      Args:
          **kwargs: Keyword arguments.

      Returns:
          dict: Empty dictionary.
      """
      return {}

  class TestAdapter:
    """Adapter with None traits, lowercase spec, and non-ImportConfig namespace.

    Attributes:
        specifications: Configured `ClassVar[dict[str, MockSpec]]` attribute on `TestAdapter`.
        import_namespaces: Configured `ClassVar[dict[str, str]]` attribute on `TestAdapter`.
    """

    structural_traits = None
    plugin_traits = None
    specifications: ClassVar[dict[str, MockSpec]] = {"lower_spec": MockSpec()}
    import_namespaces: ClassVar[dict[str, str]] = {"path.to.module": "not_an_import_config"}

  monkeypatch.setattr(registry_loader, "get_adapter", lambda _: TestAdapter())
  monkeypatch.setattr(registry_loader, "available_frameworks", lambda: ["test_fw"])

  loader = RegistryLoader(manager)
  loader._hydrate_adapters()
  assert "traits" not in manager.framework_configs["test_fw"]
