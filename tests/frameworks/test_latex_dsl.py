"""Test suite for `LatexDSLAdapter` and its `PythonImportable` + `CustomSyntaxDialect` capabilities."""

from unittest.mock import MagicMock, patch

from ml_switcheroo_ir import Err
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  InitMode,
  StandardMap,
  get_checkpointable,
  get_custom_syntax_dialect,
  get_python_importable,
  require_checkpointable,
)
from ml_switcheroo.frameworks.latex_dsl import LatexDSLAdapter
from ml_switcheroo.semantics.schema import PluginTraits


def test_latex_dsl_init_and_capabilities() -> None:
  """Verify `LatexDSLAdapter` identity metadata, GHOST mode, and exact capability witnesses."""
  adapter = LatexDSLAdapter()
  assert adapter.display_name == "LaTeX DSL (MIDL)"
  assert adapter.ui_priority == 98
  assert adapter.inherits_from is None
  assert adapter._mode == InitMode.GHOST
  assert adapter.capabilities == DialectCapabilities(python_imports=adapter, custom_syntax=adapter)
  assert get_python_importable("latex_dsl") is not None
  assert get_custom_syntax_dialect("latex_dsl") is not None
  assert get_checkpointable("latex_dsl") is None
  assert isinstance(require_checkpointable("latex_dsl"), Err)


def test_latex_dsl_create_parser_and_properties() -> None:
  """Verify `LatexDSLAdapter` parser creation, MIDL imports, traits, specs, and examples."""
  adapter = LatexDSLAdapter()
  parser = adapter.create_parser("y = |x|")
  assert parser.source == "y = |x|"

  assert adapter.import_alias == ("midl", "midl")
  assert "midl" in adapter.import_namespaces
  assert adapter.declared_magic_args == []
  assert SemanticTier.NEURAL in adapter.supported_tiers
  assert adapter.structural_traits.module_base == "midl.Module"
  assert isinstance(adapter.plugin_traits, PluginTraits)
  assert "Module" in adapter.definitions
  assert "Conv2d" in adapter.specifications
  assert adapter.get_doc_url("anything") is None

  examples = adapter.get_tiered_examples()
  assert "tier1_math" in examples
  assert "tier2_neural" in examples
  assert "tier3_extras" in examples

  elem_specs = adapter.get_element_specs()
  assert len(elem_specs) >= 110
  adapter._snapshot_data = None
  assert adapter.get_element_specs() == {}


def test_latex_dsl_definitions_branches() -> None:
  """Verify `LatexDSLAdapter.definitions` both when pre-populated and when empty."""

  def _impl(mock_load: MagicMock) -> None:
    """Verify `LatexDSLAdapter.definitions` both when pre-populated and when empty.

    Args:
        mock_load: Mocked `load_definitions` callable.
    """
    mock_load.return_value = {
      "Module": StandardMap(api="existing.Module"),
      "Conv2d": StandardMap(api="existing.Conv2d"),
      "Linear": StandardMap(api="existing.Linear"),
    }
    adapter = LatexDSLAdapter()
    assert adapter.definitions["Module"].api == "existing.Module"

    mock_load.return_value = {}
    fallback_defs = adapter.definitions
    assert {"Module", "Conv2d", "Linear"} <= set(fallback_defs.keys())

  (patch("ml_switcheroo.frameworks.latex_dsl.load_definitions"))(_impl)()
