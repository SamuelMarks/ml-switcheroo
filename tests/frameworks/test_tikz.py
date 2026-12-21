"""Test suite for `TikzAdapter` and its minimal `DialectIdentity` + `SemanticSpecProvider` witnesses."""

from ml_switcheroo_ir import Err
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  InitMode,
  get_checkpointable,
  get_harness_executable,
  require_checkpointable,
)
from ml_switcheroo.frameworks.tikz import TikzAdapter


def test_tikz_adapter_init() -> None:
  """Verify `TikzAdapter` identity attributes and GHOST initialization mode."""
  adapter = TikzAdapter()
  assert adapter.display_name == "TikZ (LaTeX)"
  assert adapter.ui_priority == 1000
  assert adapter.inherits_from is None
  assert adapter._mode == InitMode.GHOST


def test_tikz_properties_and_capabilities() -> None:
  """Verify `TikzAdapter` semantic properties and absence of fake runtime capabilities."""
  adapter = TikzAdapter()
  assert adapter.capabilities == DialectCapabilities()
  assert get_checkpointable("tikz") is None
  assert get_harness_executable("tikz") is None
  assert isinstance(require_checkpointable("tikz"), Err)

  assert SemanticTier.NEURAL in adapter.supported_tiers
  assert adapter.structural_traits.module_base is None
  assert adapter.plugin_traits is not None
  assert isinstance(adapter.definitions, dict)
  assert adapter.specifications == {}
  assert adapter.get_doc_url("anything") is None

  examples = adapter.get_tiered_examples()
  assert "tier2_neural" in examples
  assert r"\begin{tikzpicture}" in examples["tier2_neural"]

  elem_specs = adapter.get_element_specs()
  assert len(elem_specs) >= 24
  adapter._snapshot_data = None
  assert adapter.get_element_specs() == {}
