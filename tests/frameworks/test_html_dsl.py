"""Unit tests for `HtmlDSLAdapter` (`ml_switcheroo.frameworks.html_dsl`)."""

from unittest.mock import patch

from ml_switcheroo_ir import Err
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  ImportConfig,
  StandardMap,
  get_checkpointable,
  get_custom_syntax_dialect,
  require_checkpointable,
)
from ml_switcheroo.frameworks.html_dsl import HtmlDSLAdapter
from ml_switcheroo.semantics.schema import PluginTraits


def test_html_dsl_adapter_properties_traits_and_definitions() -> None:
  """Verify `HtmlDSLAdapter` metadata, parser creation, capabilities, traits, and definitions."""
  adapter = HtmlDSLAdapter()
  assert adapter.display_name == "HTML Grid DSL"
  assert adapter.ui_priority == 980
  assert adapter.inherits_from is None
  assert adapter.capabilities == DialectCapabilities(python_imports=adapter, custom_syntax=adapter)
  assert get_custom_syntax_dialect("html") is not None
  assert get_checkpointable("html") is None
  assert isinstance(require_checkpointable("html"), Err)

  assert adapter.import_alias == ("html_dsl", "dsl")
  assert adapter.declared_magic_args == []
  assert SemanticTier.NEURAL in adapter.supported_tiers

  mod = adapter.create_parser("<h3>Model: M</h3>").parse()
  assert "class M" in mod.code

  assert adapter.structural_traits.module_base == "html_dsl.Module"
  assert adapter.structural_traits.forward_method == "forward"
  assert isinstance(adapter.plugin_traits, PluginTraits)
  ns_html = adapter.import_namespaces["html_dsl"]
  assert isinstance(ns_html, ImportConfig)
  assert ns_html.tier == SemanticTier.NEURAL

  with patch("ml_switcheroo.frameworks.html_dsl.load_definitions", return_value={}):
    empty_defs = HtmlDSLAdapter().definitions
    assert "Module" in empty_defs
    assert empty_defs["Conv2d"].api == "html_dsl.Conv2d"

  defs = adapter.definitions
  assert "Module" in defs
  assert defs["Conv2d"].api == "html_dsl.Conv2d"
  assert adapter.specifications == {}
  assert adapter.get_doc_url("html_dsl.Module") is None
  assert "conv: Conv2d" in adapter.get_tiered_examples()["tier2_neural"]

  custom_defs = {
    "Module": StandardMap(api="custom.Module"),
    "Conv2d": StandardMap(api="custom.Conv2d"),
  }
  with patch("ml_switcheroo.frameworks.html_dsl.load_definitions", return_value=custom_defs):
    pre_defs = HtmlDSLAdapter().definitions
    assert pre_defs["Module"].api == "custom.Module"
    assert pre_defs["Conv2d"].api == "custom.Conv2d"

  elem_specs = adapter.get_element_specs()
  assert len(elem_specs) >= 48
  adapter._snapshot_data = None
  assert adapter.get_element_specs() == {}
