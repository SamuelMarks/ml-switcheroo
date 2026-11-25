"""Tests for visual DSL framework adapters (`HtmlDSLAdapter`, `LatexDSLAdapter`, `TikzAdapter`)."""

from unittest.mock import MagicMock, patch

from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import DialectCapabilities, InitMode
from ml_switcheroo.frameworks.html_dsl import HtmlDSLAdapter
from ml_switcheroo.frameworks.latex_dsl import LatexDSLAdapter
from ml_switcheroo.frameworks.tikz import TikzAdapter


def test_html_dsl_adapter() -> None:
  """Verify `HtmlDSLAdapter` metadata, parser, `DialectCapabilities`, and definitions."""
  adapter = HtmlDSLAdapter()
  assert adapter._mode == InitMode.GHOST
  assert adapter.import_alias == ("html_dsl", "dsl")
  assert "html_dsl" in adapter.import_namespaces
  assert SemanticTier.NEURAL in adapter.supported_tiers
  assert adapter.capabilities == DialectCapabilities(python_imports=adapter, custom_syntax=adapter)

  st = adapter.structural_traits
  assert st.module_base == "html_dsl.Module"
  assert st.forward_method == "forward"
  assert st.init_method_name == "__init__"
  assert st.requires_super_init is True
  assert adapter.plugin_traits.requires_functional_state is False
  assert adapter.declared_magic_args == []
  assert isinstance(adapter.specifications, dict)

  with patch("ml_switcheroo.frameworks.html_dsl.load_definitions", return_value={"test": MagicMock()}):
    assert "test" in adapter.definitions

  assert adapter.get_doc_url("html_dsl.Module") is None
  assert "tier2_neural" in adapter.get_tiered_examples()
  assert adapter.create_parser("<html>") is not None


def test_latex_dsl_adapter() -> None:
  """Verify `LatexDSLAdapter` metadata, parser, `DialectCapabilities`, and definitions."""
  adapter = LatexDSLAdapter()
  assert adapter._mode == InitMode.GHOST
  assert adapter.import_alias == ("midl", "midl")
  assert "midl" in adapter.import_namespaces
  assert SemanticTier.NEURAL in adapter.supported_tiers
  assert adapter.capabilities == DialectCapabilities(python_imports=adapter, custom_syntax=adapter)

  st = adapter.structural_traits
  assert st.module_base == "midl.Module"
  assert st.requires_super_init is True
  assert adapter.declared_magic_args == []
  assert "Conv2d" in adapter.specifications

  with patch("ml_switcheroo.frameworks.latex_dsl.load_definitions", return_value={"test": MagicMock()}):
    assert "test" in adapter.definitions

  assert adapter.get_doc_url("latex_dsl.Module") is None
  assert "tier2_neural" in adapter.get_tiered_examples()
  assert adapter.create_parser("code") is not None


def test_tikz_adapter() -> None:
  """Verify `TikzAdapter` metadata, empty runtime `DialectCapabilities`, and tiered examples."""
  adapter = TikzAdapter()
  assert adapter._mode == InitMode.GHOST
  assert SemanticTier.NEURAL in adapter.supported_tiers
  assert adapter.capabilities == DialectCapabilities()
  assert adapter.structural_traits.module_base is None
  assert adapter.plugin_traits is not None
  assert adapter.specifications == {}

  with patch("ml_switcheroo.frameworks.tikz.load_definitions", return_value={"test": MagicMock()}):
    assert "test" in adapter.definitions

  assert adapter.get_doc_url("tikz.Module") is None
  assert "tier2_neural" in adapter.get_tiered_examples()
