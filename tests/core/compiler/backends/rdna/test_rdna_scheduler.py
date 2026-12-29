"""Comprehensive unit tests for `backends/rdna/scheduler.py` across `gfx1030` - `gfx1200`."""

from __future__ import annotations

from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.core.compiler.backends.rdna.scheduler import (
  _expand_operand_regs,
  schedule_rdna_nodes,
  verify_rdna_schedule_hazard_free,
)
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaAGPR,
  RdnaComment,
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaModifier,
  RdnaNode,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)


def test_expand_operand_regs_and_special_rw_coverage() -> None:
  """Verify `_expand_operand_regs` across VGPR/SGPR/AGPR/special/memory/immediate operands."""
  assert _expand_operand_regs(RdnaVGPR(index=4, count=2)) == ("v4", "v5")
  assert _expand_operand_regs(RdnaSGPR(index=6, count=2)) == ("s6", "s7")
  assert _expand_operand_regs(RdnaAGPR(index=0, count=4)) == ("a0", "a1", "a2", "a3")
  assert _expand_operand_regs(RdnaSpecialReg(name="null")) == ()
  assert _expand_operand_regs(RdnaSpecialReg(name="vcc")) == ("vcc_lo", "vcc_hi")
  assert _expand_operand_regs(RdnaSpecialReg(name="exec")) == ("exec_lo", "exec_hi")
  assert _expand_operand_regs(RdnaSpecialReg(name="scc")) == ("scc",)
  assert _expand_operand_regs(RdnaMemory(base=RdnaVGPR(index=2, count=2), offset=16)) == ("v2", "v3")
  assert _expand_operand_regs(RdnaImmediate(value=4)) == ()


def test_scheduler_fifo_waitcnt_loop_backedge_and_gfx12_split_counters() -> None:
  """Verify exact FIFO `vmcnt(1)`, cross-block loop back-edges, barriers, and GFX12 split waits."""
  # Two independent global loads: consuming older load first emits vmcnt(1), then vmcnt(0)
  two_loads: list[RdnaNode] = [
    RdnaComment(text="two loads"),
    RdnaInstruction(opcode="s_load_b64", operands=[RdnaSGPR(6, 2), RdnaSGPR(0, 2), RdnaImmediate(0, is_hex=True)]),
    RdnaInstruction(opcode="global_load_b32", operands=[RdnaVGPR(4), RdnaVGPR(1), RdnaSGPR(6, 2)]),
    RdnaInstruction(opcode="global_load_b32", operands=[RdnaVGPR(5), RdnaVGPR(1), RdnaSGPR(6, 2)]),
    RdnaInstruction(opcode="v_exp_f32", operands=[RdnaVGPR(6), RdnaVGPR(4)]),
    RdnaInstruction(opcode="v_rcp_f32", operands=[RdnaVGPR(6), RdnaVGPR(6)]),
    RdnaInstruction(opcode="v_add_f32", operands=[RdnaVGPR(7), RdnaVGPR(6), RdnaVGPR(5)]),
    RdnaInstruction(opcode="ds_store_b32", operands=[RdnaVGPR(0), RdnaVGPR(7)]),
    RdnaInstruction(opcode="s_barrier"),
    RdnaInstruction(opcode="ds_load_b32", operands=[RdnaVGPR(8), RdnaVGPR(0)]),
    RdnaInstruction(opcode="v_cmp_gt_f32", operands=[RdnaVGPR(8), RdnaImmediate(0)]),
    RdnaInstruction(opcode="s_cbranch_vccnz", operands=[RdnaLabelRef(".L_done")]),
    RdnaInstruction(opcode="global_store_b32", operands=[RdnaVGPR(1), RdnaVGPR(8), RdnaSGPR(6, 2)]),
    RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(8), RdnaImmediate(0)]),
    RdnaLabel(name=".L_done"),
    RdnaInstruction(opcode="s_endpgm"),
  ]

  sched_11 = schedule_rdna_nodes(two_loads, gfx_arch="gfx1100")
  assert verify_rdna_schedule_hazard_free(sched_11, gfx_arch="gfx1100") == Ok(None)
  text_11 = "\n".join(n.to_text() for n in sched_11)
  assert "vmcnt(1)" in text_11
  assert "s_delay_alu instid0(TRANS32_DEP_1)" in text_11
  assert "s_waitcnt_depctr 0xffe3" in text_11
  assert "s_waitcnt_vscnt null, 0x0" in text_11

  # GFX12 split wait counters + split barrier
  gfx12_stream: list[RdnaNode] = [
    RdnaInstruction(opcode="s_load_b64", operands=[RdnaSGPR(6, 2), RdnaSGPR(0, 2), RdnaImmediate(0, is_hex=True)]),
    RdnaInstruction(opcode="global_load_b32", operands=[RdnaVGPR(4), RdnaVGPR(1), RdnaSGPR(6, 2)]),
    RdnaInstruction(opcode="ds_store_b32", operands=[RdnaVGPR(0), RdnaVGPR(4)]),
    RdnaInstruction(opcode="s_barrier_signal", operands=[RdnaImmediate(-1)]),
    RdnaInstruction(opcode="s_barrier_wait", operands=[RdnaImmediate(-1)]),
    RdnaInstruction(opcode="ds_load_b32", operands=[RdnaVGPR(5), RdnaVGPR(0)]),
    RdnaInstruction(opcode="global_store_b32", operands=[RdnaVGPR(1), RdnaVGPR(5), RdnaSGPR(6, 2)]),
    RdnaInstruction(opcode="s_endpgm"),
  ]
  sched_12 = schedule_rdna_nodes(gfx12_stream, gfx_arch="gfx1200")
  assert verify_rdna_schedule_hazard_free(sched_12, gfx_arch="gfx1200") == Ok(None)
  ops_12 = [n.opcode for n in sched_12 if isinstance(n, RdnaInstruction)]
  assert {"s_wait_kmcnt", "s_wait_loadcnt", "s_wait_dscnt", "s_wait_storecnt"} <= set(ops_12)

  # Loop back-edge hazard: load issued at bottom of loop, consumed at top of next iteration!
  backedge_loop: list[RdnaNode] = [
    RdnaInstruction(opcode="s_mov_b32", operands=[RdnaSGPR(8), RdnaImmediate(0)]),
    RdnaLabel(name="L_TOP"),
    RdnaInstruction(opcode="v_add_f32", operands=[RdnaVGPR(10), RdnaVGPR(10), RdnaVGPR(4)]),
    RdnaInstruction(opcode="global_load_dword", operands=[RdnaVGPR(4), RdnaVGPR(6, 2), RdnaModifier("off")]),
    RdnaInstruction(opcode="s_add_i32", operands=[RdnaSGPR(8), RdnaSGPR(8), RdnaImmediate(1)]),
    RdnaInstruction(opcode="s_cmp_lt_i32", operands=[RdnaSGPR(8), RdnaImmediate(4)]),
    RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef("L_TOP")]),
    RdnaInstruction(opcode="s_branch", operands=[RdnaLabelRef("L_EXIT")]),
    RdnaLabel(name="L_EXIT"),
    RdnaInstruction(opcode="s_endpgm"),
  ]
  # Unscheduled loop has an unawaited back-edge VMCNT hazard on v4!
  assert isinstance(verify_rdna_schedule_hazard_free(backedge_loop, gfx_arch="gfx1030"), Err)
  sched_loop = schedule_rdna_nodes(backedge_loop, gfx_arch="gfx1030")
  assert verify_rdna_schedule_hazard_free(sched_loop, gfx_arch="gfx1030") == Ok(None)


def test_scheduler_vopd_packing_and_verifier_negative_paths() -> None:
  """Verify VOPD dual-issue packing (`apply_vopd=True`) and all hazard verifier failure branches."""
  vopd_stream: list[RdnaNode] = [
    # Ineligible: modifier present
    RdnaInstruction(
      opcode="v_add_f32", operands=[RdnaVGPR(4), RdnaVGPR(6), RdnaVGPR(8)], modifiers=[RdnaModifier("clamp")]
    ),
    # Ineligible: negated operand
    RdnaInstruction(opcode="v_add_f32", operands=[RdnaVGPR(4), RdnaVGPR(6, negated=True), RdnaVGPR(8)]),
    # Ineligible: multi-register slice
    RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(4, count=2), RdnaImmediate(0)]),
    # Ineligible: label ref operand
    RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(4), RdnaLabelRef("bad")]),
    # Eligible independent even/odd pair -> packs into RdnaDualInstruction!
    RdnaInstruction(opcode="v_fmac_f32", operands=[RdnaVGPR(4), RdnaVGPR(6), RdnaVGPR(8)]),
    RdnaInstruction(opcode="v_fmac_f32", operands=[RdnaVGPR(5), RdnaVGPR(7), RdnaVGPR(9)]),
    # Dependent pair -> must NOT pack!
    RdnaInstruction(opcode="v_add_f32", operands=[RdnaVGPR(10), RdnaVGPR(6), RdnaVGPR(8)]),
    RdnaInstruction(opcode="v_mul_f32", operands=[RdnaVGPR(11), RdnaVGPR(10), RdnaVGPR(9)]),
    RdnaInstruction(opcode="s_endpgm"),
  ]

  packed_11 = schedule_rdna_nodes(vopd_stream, gfx_arch="gfx1100", apply_vopd=True)
  assert any(isinstance(n, RdnaDualInstruction) for n in packed_11)
  unpacked_10 = schedule_rdna_nodes(vopd_stream, gfx_arch="gfx1030", apply_vopd=True)
  assert not any(isinstance(n, RdnaDualInstruction) for n in unpacked_10)

  # Unknown arch fallback in schedule_rdna_nodes and error in verify_rdna_schedule_hazard_free
  _ = schedule_rdna_nodes([RdnaInstruction(opcode="v_custom_op", operands=[RdnaVGPR(4)])], gfx_arch="gfx_unknown")
  assert isinstance(verify_rdna_schedule_hazard_free([], gfx_arch="gfx_unknown"), Err)
  assert verify_rdna_schedule_hazard_free([RdnaComment(text="empty")], gfx_arch="gfx1030") == Ok(None)

  # Bare s_waitcnt (0 tokens), lgkmcnt(1) partial trim, vscnt(0) modifier, string int operands
  manual_waits: list[RdnaNode] = [
    RdnaInstruction(opcode="s_load_dword", operands=[RdnaSGPR(4), RdnaSGPR(0, 2), RdnaImmediate(0)]),
    RdnaInstruction(opcode="ds_read_b32", operands=[RdnaVGPR(5), RdnaVGPR(0)]),
    RdnaInstruction(opcode="s_waitcnt", modifiers=[RdnaModifier("lgkmcnt(1)")]),
    RdnaInstruction(opcode="s_waitcnt", modifiers=[RdnaModifier("vscnt(0)")]),
    RdnaInstruction(opcode="s_waitcnt"),
    RdnaInstruction(opcode="s_waitcnt_vscnt", operands=[RdnaSpecialReg("null"), RdnaLabelRef("0x0")]),
    RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(6), RdnaSGPR(4)]),
    RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(7), RdnaVGPR(5)]),
  ]
  assert verify_rdna_schedule_hazard_free(manual_waits, gfx_arch="gfx1030") == Ok(None)

  gfx12_str_wait: list[RdnaNode] = [
    RdnaInstruction(opcode="global_load_b32", operands=[RdnaVGPR(4), RdnaVGPR(1), RdnaSGPR(6, 2)]),
    RdnaInstruction(opcode="s_wait_loadcnt", operands=[RdnaLabelRef("0")]),
    RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(5), RdnaVGPR(4)]),
  ]
  assert verify_rdna_schedule_hazard_free(gfx12_str_wait, gfx_arch="gfx1200") == Ok(None)

  # Missing operand on wait -> hazard remains and fails cleanly
  bad_missing_wait: list[RdnaNode] = [
    RdnaInstruction(opcode="global_load_b32", operands=[RdnaVGPR(4), RdnaVGPR(1), RdnaSGPR(6, 2)]),
    RdnaInstruction(opcode="s_wait_loadcnt"),
    RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(5), RdnaVGPR(4)]),
  ]
  assert isinstance(verify_rdna_schedule_hazard_free(bad_missing_wait, gfx_arch="gfx1200"), Err)

  # Wrong-arch wait instruction
  wrong_wait: list[RdnaNode] = [RdnaInstruction(opcode="s_wait_loadcnt", operands=[RdnaImmediate(0)])]
  assert isinstance(verify_rdna_schedule_hazard_free(wrong_wait, gfx_arch="gfx1030"), Err)

  # Illegal VOPD & intra-VOPD RAW hazard
  bad_dual_arch = [
    RdnaDualInstruction(
      op_x=RdnaInstruction(opcode="v_dual_mov_b32", operands=[RdnaVGPR(4), RdnaImmediate(0)]),
      op_y=RdnaInstruction(opcode="v_dual_mov_b32", operands=[RdnaVGPR(5), RdnaImmediate(0)]),
    )
  ]
  assert isinstance(verify_rdna_schedule_hazard_free(bad_dual_arch, gfx_arch="gfx1030"), Err)

  raw_dual_hazard = [
    RdnaDualInstruction(
      op_x=RdnaInstruction(opcode="v_dual_mov_b32", operands=[RdnaVGPR(4), RdnaImmediate(1)]),
      op_y=RdnaInstruction(opcode="v_dual_add_f32", operands=[RdnaVGPR(5), RdnaVGPR(4), RdnaVGPR(6)]),
    )
  ]
  assert isinstance(verify_rdna_schedule_hazard_free(raw_dual_hazard, gfx_arch="gfx1100"), Err)

  # Exercise numeric s_branch, s_nop between VALU ops, and missing s_waitcnt_vscnt operand
  extra_sched = schedule_rdna_nodes(
    [
      RdnaInstruction(opcode="v_mov_b32", operands=[RdnaVGPR(4), RdnaImmediate(1)]),
      RdnaInstruction(opcode="s_nop", operands=[RdnaImmediate(0)]),
      RdnaInstruction(opcode="v_add_f32", operands=[RdnaVGPR(5), RdnaVGPR(4), RdnaVGPR(4)]),
      RdnaInstruction(opcode="s_branch", operands=[RdnaImmediate(0)]),
    ],
    gfx_arch="gfx1100",
  )
  assert any(isinstance(n, RdnaInstruction) and n.opcode == "s_delay_alu" for n in extra_sched)
  assert verify_rdna_schedule_hazard_free(
    [RdnaInstruction(opcode="s_waitcnt_vscnt", operands=[RdnaSpecialReg("null")])],
    gfx_arch="gfx1100",
  ) == Ok(None)
