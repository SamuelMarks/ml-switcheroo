"""Unit tests for `RdnaAdapter` (`ml_switcheroo.frameworks.rdna`)."""

from ml_switcheroo_ir import Err
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  InitMode,
  get_checkpointable,
  get_harness_executable,
  require_checkpointable,
)
from ml_switcheroo.frameworks.rdna import RdnaAdapter
from ml_switcheroo.semantics.schema import PluginTraits


def test_rdna_adapter_properties_and_capabilities() -> None:
  """Verify `RdnaAdapter` metadata, traits, empty runtime `DialectCapabilities`, and doc URL."""
  adapter = RdnaAdapter()
  assert adapter.display_name == "AMD RDNA"
  assert adapter.ui_priority == 151
  assert adapter.inherits_from is None
  assert adapter._mode == InitMode.GHOST
  assert adapter.target_arch == "gfx1030"
  assert adapter.capabilities == DialectCapabilities()
  assert get_checkpointable("rdna") is None
  assert get_harness_executable("rdna") is None
  assert isinstance(require_checkpointable("rdna"), Err)

  assert SemanticTier.ARRAY_API in adapter.supported_tiers
  assert adapter.structural_traits.module_base is None
  assert isinstance(adapter.plugin_traits, PluginTraits)
  assert isinstance(adapter.definitions, dict)
  assert adapter.specifications == {}
  assert adapter.get_doc_url("v_add_f32") == "https://gpuopen.com/learn/rdna-performance-guide/?q=v_add_f32"

  ex = adapter.get_tiered_examples()
  assert {"tier1_math", "tier2_neural_simple", "tier3_extras"} <= set(ex.keys())
  assert "v_add_f32" in ex["tier1_math"]


def test_rdna_parse_rdna_to_graph_loops_labels_and_linear() -> None:
  """Verify `parse_rdna_to_graph` across empty comments, consecutive labels, loop CFGs, and loop-free MACs."""
  nl = chr(10)
  adapter = RdnaAdapter()
  assert len(adapter.parse_rdna_to_graph("; just a comment").nodes) == 0
  assert len(adapter.parse_rdna_to_graph(f"   {nl}// comment{nl}s_branch").nodes) == 0

  label_graph = adapter.parse_rdna_to_graph(
    """L_123:
BB0_1:
v_mac_f32 v0, v1, v2
"""
  )
  label_nodes = list(label_graph.nodes.values())
  assert len(label_nodes) == 1
  assert label_nodes[0].op_type == "Linear"

  loop_code = """
  ; comment
  entry:
  s_mov_b32 s0, s0
  L_LOOP:
  s_cmp_eq_u32 s1, 0
  s_cbranch_vccnz L_BODY
  L_BODY:
  v_mac_f32 v1, v2, v3
  s_branch L_LOOP
  """
  loop_graph = adapter.parse_rdna_to_graph(loop_code)
  assert loop_graph.name == "Model"
  assert {n.op_type for n in loop_graph.nodes.values()} == {"LoopControl", "Conv2d"}
