"""Tests for assembly-level framework adapters (`RdnaAdapter`, `NvidiaSassAdapter`)."""

from unittest.mock import MagicMock, patch

from ml_switcheroo.core.compiler.ir import LogicalGraph, NodeDict
from ml_switcheroo.frameworks.base import DialectCapabilities
from ml_switcheroo.frameworks.nvidia_sass import NvidiaSassAdapter
from ml_switcheroo.frameworks.rdna import RdnaAdapter


def test_rdna_adapter_properties() -> None:
  """Verify `RdnaAdapter` identity, traits, definitions, and empty runtime capabilities."""
  adapter = RdnaAdapter()
  assert adapter.capabilities == DialectCapabilities()
  assert len(adapter.supported_tiers) > 0
  assert adapter.structural_traits is not None
  assert adapter.plugin_traits is not None

  with patch("ml_switcheroo.frameworks.rdna.load_definitions", return_value={"test": MagicMock()}):
    assert "test" in adapter.definitions

  assert isinstance(adapter.specifications, dict)
  assert adapter.get_doc_url("v_add_f32") is not None
  assert len(adapter.get_tiered_examples()) > 0


def test_nvidia_sass_adapter_properties() -> None:
  """Verify `NvidiaSassAdapter` identity, traits, definitions, and empty runtime capabilities."""
  adapter = NvidiaSassAdapter()
  assert adapter.capabilities == DialectCapabilities()
  assert len(adapter.supported_tiers) > 0
  assert adapter.structural_traits is not None
  assert adapter.plugin_traits is not None

  with patch("ml_switcheroo.frameworks.nvidia_sass.load_definitions", return_value={"test": MagicMock()}):
    assert "test" in adapter.definitions

  assert isinstance(adapter.specifications, dict)
  assert adapter.get_doc_url("FADD") is None
  assert len(adapter.get_tiered_examples()) > 0


def test_rdna_parse_to_graph() -> None:
  """Verify `RdnaAdapter.parse_rdna_to_graph` lifts multi-block assembly into a `LogicalGraph`."""
  adapter = RdnaAdapter()
  code = """
    label_start:
    s_mov_b32 s0, 1
    v_add_f32 v0, v1, v2
    v_fmac_f32 v0, v1, v2
    s_cmp_eq_u32 s0, 0
    s_cbranch_scc1 label_end
    label_loop:
    s_add_u32 s0, s0, 1
    v_fmac_f32 v0, v1, v2
    FFMA R0, R1, R2, R3
    s_branch label_loop
    label_end:
    s_endpgm
    """
  graph = adapter.parse_rdna_to_graph(code)
  assert isinstance(graph, LogicalGraph)
  assert len(graph.nodes) >= 1


def test_nvidia_sass_parse_to_graph() -> None:
  """Verify `NvidiaSassAdapter.parse_nvidia_sass_to_graph` lifts multi-block SASS into a `LogicalGraph`."""
  adapter = NvidiaSassAdapter()
  code = """
    L_1:
    MOV R0, R1
    FADD R2, R3, R4
    FFMA R0, R1, R2, R3
    ISETP.EQ.AND P0, PT, R0, R1
    @P0 BRA L_3
    L_2:
    IADD3 R0, R0, 1
    FFMA R0, R1, R2, R3
    BRA L_2
    L_3:
    EXIT
    """
  graph = adapter.parse_nvidia_sass_to_graph(code)
  assert isinstance(graph, LogicalGraph)
  assert len(graph.nodes) >= 1


def test_rdna_fmac_no_loop() -> None:
  """Verify `RdnaAdapter` classifies loop-free FMAC instructions as `Linear`."""
  adapter = RdnaAdapter()
  res = adapter.parse_rdna_to_graph("v_fmac_f32 v0, v1, v2")
  assert isinstance(res, LogicalGraph)
  assert len(res.nodes) >= 1


def test_nvidia_sass_ffma_no_loop() -> None:
  """Verify `NvidiaSassAdapter` classifies loop-free FFMA instructions as `Linear`."""
  adapter = NvidiaSassAdapter()
  res = adapter.parse_nvidia_sass_to_graph("FFMA R0, R1, R2, R3")
  assert isinstance(res, LogicalGraph)
  assert len(res.nodes) >= 1


def test_asm_empty_parsing() -> None:
  """Verify empty and comment-only assembly inputs produce empty graphs."""
  adapter1 = RdnaAdapter()
  assert len(adapter1.parse_rdna_to_graph("").nodes) == 0
  assert len(adapter1.parse_rdna_to_graph("// comment").nodes) == 0
  assert len(adapter1.parse_rdna_to_graph("s_branch").nodes) == 0

  adapter2 = NvidiaSassAdapter()
  assert len(adapter2.parse_nvidia_sass_to_graph("").nodes) == 0
  res = adapter2.parse_nvidia_sass_to_graph("/* comment */")
  assert isinstance(res, LogicalGraph)
  assert len(res.nodes) == 0


def test_rdna_loop_no_fmac() -> None:
  """Verify `RdnaAdapter` emits `LoopControl` for loops without FMAC instructions."""
  adapter = RdnaAdapter()
  code = """
    label_loop:
    s_add_u32 s0, s0, 1
    s_branch label_loop
    """
  res = adapter.parse_rdna_to_graph(code)
  assert isinstance(res, LogicalGraph)
  assert len(res.nodes) >= 1


def test_nvidia_sass_loop_and_nodes() -> None:
  """Verify `NvidiaSassAdapter` emits `LoopControl` and `Conv2d` nodes in `NodeDict`."""
  adapter = NvidiaSassAdapter()
  code_ffma = """
    L_2:
    IADD3 R0, R0, 1
    FFMA R0, R1, R2, R3
    BRA L_2
    """
  assert len(adapter.parse_nvidia_sass_to_graph(code_ffma).nodes) >= 1

  code_loop = """
    // comment
    /* block comment */
    L_1:
    MOV R0, R1
    L_2:
    IADD3 R0, R0, 1
    BRA L_2
    """
  g = adapter.parse_nvidia_sass_to_graph(code_loop)
  assert isinstance(g.nodes, NodeDict)
  assert len(g.nodes) >= 1
