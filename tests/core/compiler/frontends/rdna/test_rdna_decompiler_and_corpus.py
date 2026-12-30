"""Comprehensive unit and corpus round-trip tests for RDNA CST, parser, decompiler, lifter, and adapter."""

from __future__ import annotations

import pytest
from ml_switcheroo_ir import Err, LogicalEdge, LogicalGraph, LogicalNode, Ok, prove_acyclic_sorted

from ml_switcheroo.core.compiler.backends.rdna.backend import RdnaBackend
from ml_switcheroo.core.compiler.frontends.rdna import (
  RdnaAGPR,
  RdnaComment,
  RdnaDualInstruction,
  RdnaFrontend,
  RdnaInstruction,
  RdnaLabel,
  RdnaLifter,
  RdnaMemory,
  RdnaMetadataBlock,
  RdnaModifier,
  RdnaModule,
  RdnaParser,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaTransformer,
  RdnaVGPR,
  c_AGPR,
  c_SGPR,
  c_VGPR,
  decompile_hsaco_bytes,
  decompile_raw_rdna_nodes,
  has_rdna_semantic_comments,
  is_hardware_rdna_kernel,
  strip_rdna_abi_envelope,
)
from ml_switcheroo.core.compiler.isa import RDNA_ISA_GRAPH_ISO, load_amd_rdna_isa_catalog
from ml_switcheroo.core.cst.base import Trivia
from ml_switcheroo.exceptions import MLSwitcherooError, SyntaxParseError
from ml_switcheroo.frameworks.rdna import RdnaAdapter


def test_rdna_cst_nodes_and_parser_extensions() -> None:
  """Verify all new `cst.py` classes (`RdnaAGPR`, `RdnaSpecialReg`, `RdnaDualInstruction`, `RdnaMetadataBlock`)."""
  assert c_AGPR(2).to_text() == "a2"
  assert RdnaAGPR(index=0, count=4, negated=True, absolute=True).to_text() == "-|a[0:3]|"
  assert c_SGPR(4).to_text() == "s4"
  assert RdnaSGPR(index=4, count=2, negated=True).to_text() == "-s[4:5]"
  assert c_VGPR(8).to_text() == "v8"
  assert RdnaVGPR(index=8, count=2, absolute=True).to_text() == "|v[8:9]|"
  assert RdnaSpecialReg("vcc_lo", negated=True, absolute=True).to_text() == "-|vcc_lo|"
  assert RdnaMemory(base=c_VGPR(0), offset=16).to_text() == "v0 offset:16"
  assert RdnaDualInstruction().to_text() == "v_dual_mov_b32 :: v_dual_mov_b32"
  assert ".amdhsa_kernel" in RdnaMetadataBlock().to_text()
  assert (
    RdnaInstruction("s_waitcnt", modifiers=[RdnaModifier("vmcnt(0)", leading_trivia=[Trivia(" ")])]).to_text()
    == "s_waitcnt vmcnt(0)"
  )
  assert len(RdnaParser("v_add_f32 v4, -custom_sym, v5\n").parse().statements) == 1
  with pytest.raises(SyntaxParseError):
    RdnaTransformer().register(["ttmp_bad"])

  sample_src = """\
/* multi-line
   block comment */
test_elf.hsaco: file format elf64-amdgpu
Disassembly of section .text:
0000000000002000 <my_kernel>:
  .amdgcn_target "amdgcn-amd-amdhsa--gfx1100"
  .size my_kernel, .Lfunc_end0-my_kernel
  .section .rodata,#alloc
  // slash comment
  s_load_b64 s[4:5], s[0:1], 0x10
  s_waitcnt lgkmcnt(0) & vmcnt(0)
  global_load_b32 v4, [v0 + 16], s[4:5] offset:16 glc
  global_load_b32 v5, [v0 - 8], off
  global_load_b32 v6, [v0], off
  v_fma_f32 v7, -v4, |v5|, -|s4| clamp
  v_mov_b32 a[0:3], ttmp[0:3]
  v_add_f32 v8, +1.5, +0x10
  v_add_f32 v9, -1.5, -0x10
  v_dual_mov_b32 v4, v6 :: v_dual_fmac_f32 v5, v7, v9
.Lfunc_end0:
  s_endpgm
.amdhsa_kernel my_kernel
  .amdhsa_next_free_vgpr 16
.end_amdhsa_kernel
.amdgpu_metadata
---
amdhsa.version: [ 1, 2 ]
...
.end_amdgpu_metadata
"""
  mod = RdnaParser(sample_src).parse()
  assert isinstance(mod, RdnaModule)
  assert any(isinstance(s, RdnaDualInstruction) for s in mod.statements)
  assert sum(1 for s in mod.statements if isinstance(s, RdnaMetadataBlock)) == 2
  assert any(isinstance(s, RdnaLabel) and s.name == "my_kernel" for s in mod.statements)
  assert any(isinstance(s, RdnaLabel) and s.name == ".Lfunc_end0" for s in mod.statements)
  assert any(isinstance(s, RdnaComment) and s.prefix == "//" for s in mod.statements)

  assert len(RdnaParser("   \n  ").parse().statements) == 0
  assert len(RdnaParser("0000000000002000 <k>:").parse().statements) == 1
  assert len(RdnaParser("Disassembly of section .text:").parse().statements) == 1
  assert len(RdnaParser(".amdhsa_kernel k\n.end_amdhsa_kernel").parse().statements) == 1
  with pytest.raises(SyntaxParseError):
    RdnaParser(".amdhsa_kernel unclosed\n  .amdhsa_next_free_vgpr 8\n").parse()


def test_annotated_and_binary_hsaco_corpus_roundtrips() -> None:
  """Verify lossless annotated round-trips AND raw `.hsaco` binary decompilation across neural models."""
  corpus: list[tuple[str, list[LogicalNode], list[LogicalEdge], str]] = [
    (
      "pointwise_relu",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("a", "Abs"),
        LogicalNode("n", "Neg"),
        LogicalNode("r", "ReLU"),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "a"), LogicalEdge("a", "n"), LogicalEdge("n", "r"), LogicalEdge("r", "out")],
      "ReLU",
    ),
    (
      "gelu_layernorm",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("ln", "LayerNorm"),
        LogicalNode("g", "GELU"),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "ln"), LogicalEdge("ln", "g"), LogicalEdge("g", "out")],
      "GELU",
    ),
    (
      "rmsnorm_silu_softmax",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("rn", "RMSNorm"),
        LogicalNode("si", "SiLU"),
        LogicalNode("sm", "Softmax"),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "rn"), LogicalEdge("rn", "si"), LogicalEdge("si", "sm"), LogicalEdge("sm", "out")],
      "Softmax",
    ),
    (
      "tanh_sigmoid_leaky",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("th", "Tanh"),
        LogicalNode("sg", "Sigmoid"),
        LogicalNode("lk", "LeakyReLU"),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "th"), LogicalEdge("th", "sg"), LogicalEdge("sg", "lk"), LogicalEdge("lk", "out")],
      "LeakyReLU",
    ),
    (
      "linear_bias",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("w", "Input", attributes={"name": "w"}),
        LogicalNode("b", "Input", attributes={"name": "b"}),
        LogicalNode("fc", "Linear", attributes={"in_features": 16, "bias": True}),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "fc"), LogicalEdge("w", "fc"), LogicalEdge("b", "fc"), LogicalEdge("fc", "out")],
      "Linear",
    ),
    (
      "wmma_gemm",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("w", "Input", attributes={"name": "w"}),
        LogicalNode("fc", "Linear", attributes={"in_features": 32, "wmma": True}),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "fc"), LogicalEdge("w", "fc"), LogicalEdge("fc", "out")],
      "Linear",
    ),
    (
      "conv2d_maxpool",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("w", "Input", attributes={"name": "w"}),
        LogicalNode("cv", "Conv2d", attributes={"k": 3}),
        LogicalNode("mp", "MaxPool2d", attributes={"k": 2}),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "cv"), LogicalEdge("w", "cv"), LogicalEdge("cv", "mp"), LogicalEdge("mp", "out")],
      "MaxPool2d",
    ),
    (
      "conv3d_avgpool",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("w", "Input", attributes={"name": "w"}),
        LogicalNode("cv3", "Conv3d", attributes={"k": 2}),
        LogicalNode("ap", "AvgPool2d", attributes={"k": 2}),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "cv3"), LogicalEdge("w", "cv3"), LogicalEdge("cv3", "ap"), LogicalEdge("ap", "out")],
      "AvgPool2d",
    ),
    (
      "conv1d_mean",
      [
        LogicalNode("x", "Input", attributes={"name": "x"}),
        LogicalNode("w", "Input", attributes={"name": "w"}),
        LogicalNode("c1", "Conv1d", attributes={"k": 3}),
        LogicalNode("mn", "Mean", attributes={"num_elements": 16}),
        LogicalNode("out", "Output"),
      ],
      [LogicalEdge("x", "c1"), LogicalEdge("w", "c1"), LogicalEdge("c1", "mn"), LogicalEdge("mn", "out")],
      "Mean",
    ),
  ]

  backend = RdnaBackend(target_arch="gfx1100", apply_vopd=True)
  for name, nodes, edges, expected_op in corpus:
    graph = LogicalGraph(name=name, nodes=nodes, edges=edges)
    proven = prove_acyclic_sorted(graph)
    assert isinstance(proven, Ok)

    # 1. Annotated AMDHSA assembly -> RdnaFrontend -> LogicalGraph
    asm_text = backend.compile_proven(proven.value)
    lifted_annot = RdnaFrontend(asm_text).parse_to_graph()
    annot_ops = {n.op_type for n in lifted_annot.nodes.values()}
    assert expected_op in annot_ops

    # 2. Binary .hsaco (zero semantic comments!) -> RdnaFrontend (bytes, hex, latin-1) -> LogicalGraph
    hs_res = backend.compile_hsaco(proven.value)
    assert isinstance(hs_res, Ok)
    lifted_bin = RdnaFrontend(hs_res.value).parse_to_graph()
    bin_ops = {n.op_type for n in lifted_bin.nodes.values()}
    assert expected_op in bin_ops, f"Missing {expected_op} in binary .hsaco lift of {name}: {bin_ops}"

    proven_lift = RdnaFrontend(hs_res.value.hex()).lift_to_proven_graph()
    assert isinstance(proven_lift, Ok)

  # Test latin-1 string .hsaco detection & error paths on RdnaFrontend
  min_g = prove_acyclic_sorted(
    LogicalGraph(
      nodes=[LogicalNode("x", "Input"), LogicalNode("r", "ReLU"), LogicalNode("o", "Output")],
      edges=[LogicalEdge("x", "r"), LogicalEdge("r", "o")],
    )
  )
  assert isinstance(min_g, Ok)
  hs_ok = backend.compile_hsaco(min_g.value)
  assert isinstance(hs_ok, Ok)
  latin_str = hs_ok.value.decode("latin-1")
  assert "ReLU" in {n.op_type for n in RdnaFrontend(latin_str).parse_to_graph().nodes.values()}

  with pytest.raises(MLSwitcherooError):
    RdnaFrontend(b"\x7fELFcorrupt").parse_to_graph()
  assert isinstance(RdnaFrontend(b"\x7fELFcorrupt").lift_to_proven_graph(), Err)
  assert isinstance(RdnaFrontend("7f454c46zzzz").lift_to_proven_graph(), Err)
  assert isinstance(RdnaFrontend(".amdhsa_kernel unclosed").lift_to_proven_graph(), Err)
  assert isinstance(decompile_hsaco_bytes(b"bad"), Err)


def test_raw_decompiler_edge_cases_isa_catalog_and_rdna_adapter() -> None:
  """Verify raw decompiler VOP3/DPP/YAML fallbacks, `RDNA_ISA_GRAPH_ISO`, and `RdnaAdapter` methods."""
  raw_yaml_kernel = """\
  .amdgcn_target "amdgcn-amd-amdhsa--gfx1100"
  .globl raw_kern
raw_kern:
  s_load_b64 s[4:5], s[0:1], 0x10
  s_load_b64 s[6:7], s[0:1], 0x18
  s_waitcnt lgkmcnt(0)
  global_load_b32 v4, v2, s[4:5]
  s_waitcnt vmcnt(0)
  v_mov_b32 v5, |v4|
  v_mov_b32 v6, -v5
  v_max_f32 v7, v5, v6
  v_min_f32 v8, v7, v6
  v_add_f32_dpp v8, v8, v8 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
  global_store_b32 v2, v8, s[6:7]
  s_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .name: x_in
        .offset: 16
        .value_kind: global_buffer
      - .name: out_buf
        .offset: 24
        .value_kind: global_buffer
...
.end_amdgpu_metadata
"""
  parsed = RdnaParser(raw_yaml_kernel).parse()
  assert not has_rdna_semantic_comments(parsed.statements)
  assert is_hardware_rdna_kernel(parsed.statements)
  stripped = strip_rdna_abi_envelope(parsed.statements)
  assert all(not isinstance(n, RdnaMetadataBlock) for n in stripped)

  raw_g = decompile_raw_rdna_nodes(parsed.statements)
  raw_ops = {n.op_type for n in raw_g.nodes.values()}
  assert "Abs" in raw_ops
  assert "Neg" in raw_ops
  assert "Maximum" in raw_ops
  assert "Minimum" in raw_ops
  assert "Sum" in raw_ops
  assert "Output" in raw_ops

  # Orphan lifting when not a hardware kernel
  orphan_stmts = RdnaParser("v_custom_op v4, v5 offset:8\n").parse().statements
  assert not is_hardware_rdna_kernel(orphan_stmts)
  orphan_g = RdnaLifter().lift(orphan_stmts)
  assert any(n.op_type == "rdna.v_custom_op" for n in orphan_g.nodes.values())

  # ISA catalog & CheckedIso
  cat = load_amd_rdna_isa_catalog()
  assert "v_fmac_f32" in cat
  assert "v_abs_f32" not in cat
  g_simple = LogicalGraph(
    nodes=[LogicalNode("x", "Input"), LogicalNode("r", "ReLU"), LogicalNode("o", "Output")],
    edges=[LogicalEdge("x", "r"), LogicalEdge("r", "o")],
  )
  mod_res = RDNA_ISA_GRAPH_ISO.from_target(g_simple)
  assert isinstance(mod_res, Ok)
  back_res = RDNA_ISA_GRAPH_ISO.to_target(mod_res.value)
  assert isinstance(back_res, Ok)

  # RdnaAdapter methods & bare block fragment lifting
  adapter = RdnaAdapter(target_arch="gfx1100")
  assert adapter.capabilities.harness is None
  assert len(adapter.supported_tiers) == 1
  assert adapter.structural_traits is not None
  assert adapter.plugin_traits is not None
  assert adapter.specifications == {}
  assert adapter.definitions["Abs"].api == "Macro.Abs"
  assert adapter.definitions["Neg"].api == "Macro.Neg"
  assert "v_wmma_f32_16x16x16_f16" in adapter.get_instruction_specs()
  assert "gpuopen.com" in (adapter.get_doc_url("v_fmac_f32") or "")

  assert len(adapter.parse_rdna_to_graph("   ").nodes) == 0
  assert len(adapter.parse_rdna_to_graph(".amdhsa_kernel unclosed").nodes) == 0
  assert "ReLU" in {n.op_type for n in adapter.parse_rdna_to_graph(mod_res.value.to_text()).nodes.values()}
  assert "Abs" in {n.op_type for n in adapter.parse_rdna_to_graph(raw_yaml_kernel).nodes.values()}

  bare_loop = """\
L_TOP:
  v_fmac_f32 v4, v5, v6
  s_cbranch_scc1 L_TOP
L_TAIL:
  v_fmac_f32 v7, v8, v9
"""
  bare_g = adapter.parse_rdna_to_graph(bare_loop)
  bare_ops = {n.op_type for n in bare_g.nodes.values()}
  assert "Conv2d" in bare_ops
  assert "Linear" in bare_ops

  loop_ctrl_only = "L_SPIN:\n  s_add_i32 s6, s6, 1\n  s_cbranch_scc1 L_SPIN\n"
  assert "LoopControl" in {n.op_type for n in adapter.parse_rdna_to_graph(loop_ctrl_only).nodes.values()}
  assert "Linear" in {
    n.op_type for n in adapter.parse_rdna_to_graph("v_fmac_f32 v4, v5, v6\ns_cbranch_scc1 0\n").nodes.values()
  }
  assert len(adapter.parse_rdna_to_graph("L_HEAD:\n  s_mov_b32 s6, 0\n").nodes) == 0
  assert len(adapter.parse_rdna_to_graph("; comment only\n").nodes) == 0

  # Exercise remaining raw decompiler edge cases (bare instruction kernel check, YAML without '...',
  # loop without s_cmp_lt, DPP windows hitting label/v_exp_f32/butterfly tail, binary constant ALU, 64-bit vptr load)
  assert is_hardware_rdna_kernel(RdnaParser("s_load_b64 s[4:5], s[0:1], 0x0\n").parse().statements)
  edge_decompile_src = """\
  s_load_b64 s[4:5], s[0:1], 0x0
  global_load_b32 v4, v1, s[4:5]
  global_load_b32 v5, [v4], off
  v_mul_f32 v6, 2.0, v5
  v_mul_f32 v7, v5, v6
  v_rcp_f32 v8, v99
  v_add_f32_dpp v8, v8, v8 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_permlane16_b32 v9, v8, 0, 0
  v_add_f32 v8, v8, v9
L_AFTER_DPP:
  v_add_f32_dpp v10, v8, v8 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_exp_f32 v10, v10
L_NO_CMP_LOOP:
  v_add_f32 v10, v10, v8
  s_cbranch_scc1 L_NO_CMP_LOOP
L_POST_LOOP:
  v_add_f32_dpp v11, v10, v10 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v11, v11, v11 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v11, v11, v11 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v11, v11, v11 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_rsq_f32 v11, v11
L_AFTER_RSQ:
  v_add_f32_dpp v12, v11, v11 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v12, v12, v12 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v12, v12, v12 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_add_f32_dpp v12, v12, v12 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1
  v_rsq_f32 v12, v12
  v_rcp_f32 v12, v12
  v_add_f32_dpp v13, v12, v12 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1
L_END_DPP:
  global_store_b32 v1, v13, s[6:7]
  global_store_b32 v1, v13, s[6:7]
  s_endpgm
.amdgpu_metadata
---
amdhsa.kernels:
  - .args:
      - .name: in_a
        .offset: 0
        .value_kind: global_buffer
.end_amdgpu_metadata
"""
  edge_g = decompile_raw_rdna_nodes(RdnaParser(edge_decompile_src).parse().statements)
  edge_ops = {n.op_type for n in edge_g.nodes.values()}
  assert "Constant" in edge_ops
  assert "Mul" in edge_ops
  assert "RMSNorm" in edge_ops
  assert "Sum" in edge_ops

  # Additional CFG/decompiler branch corner cases (unmatched objdump PC branch, bad YAML offset,
  # unconditional s_branch + numeric s_branch, register s_cmp_lt, WMMA/AvgPool2d/spin loops at EOF,
  # no-Input graph, non-VGPR activation dest, SGPR/1-arg binary ALU, unknown global_load base)
  extra_cases = [
    "v_rcp_f32 v4, v5\ns_cbranch_scc1 999 // 000000002000: BF8503E7\n",
    "s_branch L_J\nL_SKIP:\nv_rcp_f32 v4, v5\nL_J:\ns_branch 0\n",
    "L_S0:\ns_add_i32 s6, s6, 1\ns_cbranch_scc1 L_S0\n",
    "L_S:\ns_add_i32 s6, s6, 1\ns_cmp_lt_i32 s6, s7\ns_cbranch_scc1 L_S\ns_endpgm\n",
    "v_mul_f32 v4, -1.442695, v5\nv_exp_f32 v4, v4\nv_add_f32 v4, 1.0, v4\nv_rcp_f32 v4, v4\ns_endpgm\n",
    "L_W1:\nv_wmma_f32_16x16x16_f16 v[8:15], v[16:23], v[24:31], v[8:15]\ns_cbranch_scc1 L_W1\n",
    "L_W2:\nv_wmma_f32_16x16x16_f16 v[8:15], v[16:23], v[24:31], v[8:15]\ns_cbranch_scc1 L_W2\ns_endpgm\n",
    "L_P1:\nL_P2:\nv_add_f32 v4, v4, v5\ns_cbranch_scc1 L_P2\ns_cbranch_scc1 L_P1\n",
    "L_Q1:\nL_Q2:\nv_add_f32 v4, v4, v5\ns_cbranch_scc1 L_Q2\ns_cbranch_scc1 L_Q1\ns_endpgm\n",
    (
      "v_add_f32_dpp v4, v4, v4 row_shr:1\n"
      "v_add_f32_dpp v4, v4, v4 row_shr:2\n"
      "v_add_f32_dpp v4, v4, v4 row_shr:4\n"
      "v_add_f32_dpp v4, v4, v4 row_shr:8\n"
      "v_rsq_f32 v4, v4\n"
    ),
    "v_add_f32_dpp v4, v4, v4 row_shr:1\ns_delay_alu instid0(VALU_DEP_1)\n",
    "v_add_f32_dpp v4, v4, v4 row_shr:1\n",
    ("v_mul_f32 v4, s4, v5\nv_exp_f32 v4, v4\nv_add_f32 v4, 1.0, v4\nv_rcp_f32 s8, v4\nv_mul_f32 v9, v10, v11\n"),
    "global_load_b32 v4, v1, s[10:11]\nglobal_load_b32 v5, v99, off\nv_add_f32 v6, s4, v4\nv_add_f32 v7, v6\n",
    (
      "s_endpgm\n.amdgpu_metadata\n---\namdhsa.kernels:\n  - .args:\n"
      "      - .name: bad_off\n        .offset: not_a_num\n...\n.end_amdgpu_metadata\n"
    ),
  ]
  for snippet in extra_cases:
    _ = decompile_raw_rdna_nodes(RdnaParser(snippet).parse().statements)


def test_hermetic_objdump_disassembly_lifting_without_external_llvm() -> None:
  """Verify `RdnaFrontend` lifts raw `llvm-objdump -d` disassembly text hermetically without host LLVM tools."""
  objdump_disasm = """\
  s_load_dwordx2 s[4:5], s[0:1], 0x0 // non-pc header comment
  s_load_dwordx2 s[6:7], s[0:1], 0x8 // 000000002000: C0060182
  v_add_co_u32_e64 v0, vcc_lo, s4, v0 // 000000002004: D7006A00
  v_add_co_u32_e64 v2, vcc_lo, s10, v0 // 000000002008: D7006A02
  global_load_b32 v5, v0, s[4:5] // 00000000200C: DC508000
  v_fmac_f32_e32 v4, v5, v6 // 000000002010: 2B080D05
  s_add_i32 s8, s8, 1 // 000000002014: 81088108
  s_cmp_lt_i32 s8, 16 // 000000002018: BF029008
  s_cbranch_scc1 -4 // 00000000201C: BF85FFFC
  global_store_b32 v2, v4, s[6:7] // 000000002020: DC708000
  s_endpgm // 000000002024: BF810000
"""
  lifted = RdnaFrontend(objdump_disasm).parse_to_graph()
  linear_nodes = [n for n in lifted.nodes.values() if n.op_type == "Linear"]
  assert len(linear_nodes) == 1
  assert linear_nodes[0].attributes == {"in_features": 16}
  assert "arg_0" in lifted.nodes
  assert lifted.nodes["arg_0"].op_type == "Input"
  assert "output" in lifted.nodes
