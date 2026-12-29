"""Comprehensive unit tests for `encoder.py`, `hsaco.py`, `backend.py`, `printer.py`, and RDNA macro modules."""

from __future__ import annotations

import struct
from unittest.mock import patch

from ml_switcheroo_ir import (
  Err,
  LogicalEdge,
  LogicalGraph,
  LogicalNode,
  Ok,
  prove_acyclic_sorted,
)

from ml_switcheroo.core.compiler.backends.rdna._encoder_tables import (
  gfx_to_gen_key,
  m0_sreg_code,
  null_sreg_code,
)
from ml_switcheroo.core.compiler.backends.rdna.abi import (
  MsgPackList,
  MsgPackMap,
  MsgPackStr,
  encode_msgpack,
  plan_rdna_kernel_abi,
)
from ml_switcheroo.core.compiler.backends.rdna.activation import expand_relu
from ml_switcheroo.core.compiler.backends.rdna.allocator import RdnaMultiBankAllocator
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import GFX_ARCH_PROFILES
from ml_switcheroo.core.compiler.backends.rdna.backend import RdnaBackend
from ml_switcheroo.core.compiler.backends.rdna.encoder import (
  build_rdna_instruction_iso,
  decode_rdna_instruction,
  decode_rdna_program,
  encode_rdna_instruction,
  encode_rdna_program,
)
from ml_switcheroo.core.compiler.backends.rdna.hsaco import (
  ELF_MAGIC,
  ELFABIVERSION_AMDGPU_HSA_V5,
  ELFCLASS64,
  ELFDATA2LSB,
  ELFOSABI_AMDGPU_HSA,
  EM_AMDGPU,
  ET_DYN,
  EV_CURRENT,
  NT_AMDGPU_METADATA,
  SHT_NOTE,
  SHT_PROGBITS,
  SHT_STRTAB,
  SHT_SYMTAB,
  STB_GLOBAL,
  STT_FUNC,
  HsacoBuildRequest,
  decode_hsaco,
  encode_hsaco,
)
from ml_switcheroo.core.compiler.backends.rdna.printer import RdnaPrinter
from ml_switcheroo.core.compiler.backends.rdna.reduction import expand_layernorm
from ml_switcheroo.core.compiler.backends.rdna.wmma import expand_wmma_rdna3_gemm
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaMetadataBlock,
  RdnaModifier,
  RdnaNode,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.errors import IsaBinaryCodecFault


def _roundtrip_inst(inst: RdnaNode, gfx_arch: str = "gfx1100") -> RdnaNode:
  """Encode `inst` via `CheckedIso` and decode back into a CST node, asserting round-trip success.

  Args:
      inst: Source `RdnaInstruction` or `RdnaDualInstruction`.
      gfx_arch: Target GFX architecture identifier.

  Returns:
      Decoded `RdnaNode`.
  """
  iso = build_rdna_instruction_iso(gfx_arch)
  enc_res = iso.to_target(inst)
  assert isinstance(enc_res, Ok), f"Failed to encode {inst.to_text()} on {gfx_arch}: {enc_res}"
  dec_res = iso.from_target(enc_res.value)
  assert isinstance(dec_res, Ok), f"Failed to decode {inst.to_text()} on {gfx_arch}: {dec_res}"
  return dec_res.value


def test_encoder_tables_and_salu_sopp_roundtrips() -> None:
  """Verify `_encoder_tables.py` generation keys and SALU (`SOP1`/`SOP2`/`SOPK`/`SOPC`/`SOPP`) codecs."""
  assert gfx_to_gen_key("gfx1030") == "gfx10"
  assert gfx_to_gen_key("gfx1100") == "gfx11"
  assert gfx_to_gen_key("gfx1150") == "gfx11"
  assert gfx_to_gen_key("gfx1200") == "gfx12"
  assert null_sreg_code("gfx10") == 0x7D
  assert null_sreg_code("gfx12") == 0x7C
  assert m0_sreg_code("gfx10") == 0x7C
  assert m0_sreg_code("gfx11") == 0x7D

  salu_samples: list[RdnaInstruction] = [
    RdnaInstruction("s_mov_b32", [RdnaSGPR(4), RdnaImmediate(0)]),
    RdnaInstruction("s_mov_b32", [RdnaSGPR(4), RdnaImmediate(-5)]),
    RdnaInstruction("s_mov_b32", [RdnaSGPR(4), RdnaImmediate(0x12345678, is_hex=True)]),
    RdnaInstruction("s_mov_b32", [RdnaSpecialReg("vcc_lo"), RdnaSpecialReg("exec_lo")]),
    RdnaInstruction("s_mov_b32", [RdnaSpecialReg("vcc_hi"), RdnaSpecialReg("exec_hi")]),
    RdnaInstruction("s_mov_b32", [RdnaSpecialReg("m0"), RdnaSpecialReg("null")]),
    RdnaInstruction("s_mov_b64", [RdnaSpecialReg("vcc"), RdnaSpecialReg("exec")]),
    RdnaInstruction("s_and_saveexec_b32", [RdnaSGPR(6), RdnaSpecialReg("vcc_lo")]),
    RdnaInstruction("s_add_i32", [RdnaSGPR(6), RdnaSGPR(6), RdnaImmediate(1)]),
    RdnaInstruction("s_lshl_b32", [RdnaSGPR(7), RdnaSGPR(6), RdnaImmediate(2)]),
    RdnaInstruction("s_and_b64", [RdnaSGPR(6, count=2), RdnaSGPR(4, count=2), RdnaImmediate(0x10000, is_hex=True)]),
    RdnaInstruction("s_cmp_lt_i32", [RdnaSGPR(6), RdnaImmediate(512)]),
    RdnaInstruction("s_movk_i32", [RdnaSGPR(5), RdnaImmediate(-8)]),
    RdnaInstruction("s_waitcnt_vscnt", [RdnaSpecialReg("null"), RdnaImmediate(0, is_hex=True)]),
    RdnaInstruction("s_waitcnt_depctr", [RdnaImmediate(0x0FFE, is_hex=True)]),
    RdnaInstruction("s_endpgm"),
    RdnaInstruction("s_nop", [RdnaImmediate(0, is_hex=True)]),
  ]
  for inst in salu_samples:
    dec_node = _roundtrip_inst(inst, "gfx1100")
    assert isinstance(dec_node, RdnaInstruction)

  # Generation-specific SOPP waits, delays, and barriers
  w10 = _roundtrip_inst(
    RdnaInstruction(
      "s_waitcnt", modifiers=[RdnaModifier("vmcnt(2)"), RdnaModifier("lgkmcnt(1)"), RdnaModifier("expcnt(0)")]
    ),
    "gfx1030",
  )
  assert isinstance(w10, RdnaInstruction)
  assert len(w10.modifiers) == 3

  w10_empty = _roundtrip_inst(RdnaInstruction("s_waitcnt"), "gfx1030")
  assert isinstance(w10_empty, RdnaInstruction)
  w11_all_max = _roundtrip_inst(
    RdnaInstruction(
      "s_waitcnt", modifiers=[RdnaModifier("vmcnt(63)"), RdnaModifier("lgkmcnt(63)"), RdnaModifier("expcnt(7)")]
    ),
    "gfx1100",
  )
  assert isinstance(w11_all_max, RdnaInstruction)
  assert w11_all_max.modifiers[0].name == "vmcnt(0)"

  d11 = _roundtrip_inst(RdnaInstruction("s_delay_alu", modifiers=[RdnaModifier("instid0(VALU_DEP_1)")]), "gfx1100")
  assert isinstance(d11, RdnaInstruction)
  b10 = _roundtrip_inst(RdnaInstruction("s_barrier"), "gfx1030")
  assert isinstance(b10, RdnaInstruction)
  bs12 = _roundtrip_inst(RdnaInstruction("s_barrier_signal", [RdnaImmediate(-1)]), "gfx1200")
  bw12 = _roundtrip_inst(RdnaInstruction("s_barrier_wait", [RdnaImmediate(-1)]), "gfx1200")
  wload12 = _roundtrip_inst(RdnaInstruction("s_wait_loadcnt", [RdnaImmediate(0, is_hex=True)]), "gfx1200")
  assert isinstance(bs12, RdnaInstruction)
  assert isinstance(bw12, RdnaInstruction)
  assert isinstance(wload12, RdnaInstruction)

  # Direct numeric SOPP branch immediate & addr_to_label decode + extra modifier/operand edge cases
  br_imm = _roundtrip_inst(RdnaInstruction("s_cbranch_scc1", [RdnaImmediate(-3)]), "gfx1100")
  assert isinstance(br_imm, RdnaInstruction)
  br_lbl_dec = decode_rdna_instruction(
    struct.pack("<I", 0xBF820000),
    gfx_arch="gfx1030",
    pc=0,
    addr_to_label={4: "L_DIRECT"},
  )
  assert isinstance(br_lbl_dec, Ok)
  assert isinstance(
    encode_rdna_instruction(
      RdnaInstruction("s_waitcnt", modifiers=[RdnaModifier("vmcnt(0)"), RdnaModifier("glc")]),
      gfx_arch="gfx1100",
    ),
    Ok,
  )
  assert isinstance(
    encode_rdna_instruction(RdnaInstruction("s_branch", [RdnaVGPR(0)]), gfx_arch="gfx1100"),
    Ok,
  )


def test_encoder_memory_valu_dpp_vop3_wmma_and_vopd_roundtrips() -> None:
  """Verify `SMEM`, `DS`, `GLOBAL`, 96-bit `VGLOBAL`, `VOP1`/`2`/`C`/`DPP`/`VOP3`/`WMMA`, and `VOPD`."""
  # SMEM, DS, and GLOBAL on gfx1030, gfx1100, and 96-bit VGLOBAL on gfx1200
  for arch, s_op, g_ld, g_st, ds_ld, ds_st in (
    ("gfx1030", "s_load_dwordx2", "global_load_dword", "global_store_dword", "ds_read_b32", "ds_write_b32"),
    ("gfx1100", "s_load_b64", "global_load_b32", "global_store_b32", "ds_load_b128", "ds_store_b128"),
    ("gfx1200", "s_load_b64", "global_load_b32", "global_store_b32", "ds_load_b128", "ds_store_b128"),
  ):
    _roundtrip_inst(
      RdnaInstruction(s_op, [RdnaSGPR(4, count=2), RdnaSGPR(0, count=2), RdnaImmediate(0x10, is_hex=True)]), arch
    )
    _roundtrip_inst(
      RdnaInstruction(
        g_ld, [RdnaVGPR(4), RdnaMemory(base=RdnaVGPR(0)), RdnaSGPR(4, count=2)], modifiers=[RdnaModifier("offset:0x10")]
      ),
      arch,
    )
    _roundtrip_inst(
      RdnaInstruction(
        g_ld, [RdnaVGPR(4), RdnaVGPR(8, count=2), RdnaModifier("off")], modifiers=[RdnaModifier("offset:-16")]
      ),
      arch,
    )
    _roundtrip_inst(RdnaInstruction(g_st, [RdnaVGPR(2), RdnaVGPR(8), RdnaSGPR(6, count=2)]), arch)
    w_ds = 1 if "b32" in ds_ld else 4
    _roundtrip_inst(
      RdnaInstruction(ds_ld, [RdnaVGPR(16, count=w_ds), RdnaVGPR(0)], modifiers=[RdnaModifier("offset:256")]), arch
    )
    _roundtrip_inst(
      RdnaInstruction(ds_st, [RdnaVGPR(0), RdnaVGPR(16, count=w_ds)], modifiers=[RdnaModifier("offset:512")]), arch
    )

  # VALU: VOP1, VOP2 (+ inline floats, 32-bit float literals, carry ops, cndmask), VOPC, DPP, VOP3, WMMA, VOPD
  valu_samples: list[RdnaNode] = [
    RdnaInstruction("v_mov_b32", [RdnaVGPR(4), RdnaImmediate(0.0)]),
    RdnaInstruction("v_mov_b32", [RdnaVGPR(4), RdnaImmediate(0.5)]),
    RdnaInstruction("v_mul_f32", [RdnaVGPR(4), RdnaImmediate(2), RdnaVGPR(5)]),
    RdnaInstruction("v_mul_f32", [RdnaVGPR(4), RdnaImmediate(-1.442695), RdnaVGPR(5)]),
    RdnaInstruction("v_readfirstlane_b32", [RdnaSGPR(6), RdnaVGPR(4)]),
    RdnaInstruction("v_and_b32", [RdnaVGPR(4), RdnaImmediate(0x7FFFFFFF, is_hex=True), RdnaVGPR(5)]),
    RdnaInstruction(
      "v_add_co_ci_u32", [RdnaVGPR(9), RdnaSpecialReg("vcc_lo"), RdnaImmediate(0), RdnaVGPR(9), RdnaSpecialReg("vcc_lo")]
    ),
    RdnaInstruction("v_cndmask_b32", [RdnaVGPR(4), RdnaVGPR(5), RdnaVGPR(6), RdnaSpecialReg("vcc_lo")]),
    RdnaInstruction("v_cmp_gt_f32", [RdnaSpecialReg("vcc_lo"), RdnaVGPR(4), RdnaVGPR(5)]),
    RdnaInstruction("v_cmp_gt_f32", [RdnaSpecialReg("vcc_lo"), RdnaImmediate(0.25), RdnaVGPR(5)]),
    # VOP3 / VOP3SD & VOP3-promoted VOP1/VOP2/VOPC
    RdnaInstruction("v_add_co_u32", [RdnaVGPR(8), RdnaSpecialReg("vcc_lo"), RdnaSGPR(6), RdnaVGPR(1)]),
    RdnaInstruction(
      "v_fma_f32",
      [RdnaVGPR(4), RdnaVGPR(5, negated=True), RdnaVGPR(6, absolute=True), RdnaVGPR(7)],
      modifiers=[RdnaModifier("clamp")],
    ),
    RdnaInstruction("v_mul_lo_u32", [RdnaVGPR(2), RdnaVGPR(0), RdnaImmediate(4)]),
    RdnaInstruction("v_permlane16_b32", [RdnaVGPR(6), RdnaVGPR(4), RdnaImmediate(0), RdnaImmediate(0)]),
    RdnaInstruction(
      "v_exp_f32_e64", [RdnaVGPR(4), RdnaVGPR(5, negated=True, absolute=True)], modifiers=[RdnaModifier("clamp")]
    ),
    RdnaInstruction(
      "v_add_f32", [RdnaVGPR(4), RdnaVGPR(5, negated=True), RdnaVGPR(6)], modifiers=[RdnaModifier("clamp")]
    ),
    RdnaInstruction("v_readfirstlane_b32_e64", [RdnaSGPR(8), RdnaVGPR(4)]),
    RdnaInstruction("v_cmp_gt_f32_e64", [RdnaSGPR(8), RdnaVGPR(4, absolute=True), RdnaImmediate(0)]),
    # VOP1_DPP and VOP2_DPP
    RdnaInstruction(
      "v_mov_b32_dpp",
      [RdnaVGPR(5), RdnaVGPR(4)],
      modifiers=[
        RdnaModifier("row_shr:2"),
        RdnaModifier("row_mask:0xf"),
        RdnaModifier("bank_mask:0xf"),
        RdnaModifier("bound_ctrl:1"),
        RdnaModifier("fi:1"),
      ],
    ),
    RdnaInstruction(
      "v_add_f32_dpp",
      [RdnaVGPR(4), RdnaVGPR(4), RdnaVGPR(4)],
      modifiers=[
        RdnaModifier("row_shr:8"),
        RdnaModifier("row_mask:0xf"),
        RdnaModifier("bank_mask:0xf"),
        RdnaModifier("bound_ctrl:0"),
      ],
    ),
    # WMMA v1
    RdnaInstruction(
      "v_wmma_f32_16x16x16_f16",
      [RdnaVGPR(8, count=8), RdnaVGPR(16, count=8), RdnaVGPR(24, count=8), RdnaVGPR(8, count=8)],
    ),
    # VOPD 64-bit and 96-bit with 32-bit literal
    RdnaDualInstruction(
      op_x=RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4), RdnaVGPR(6)]),
      op_y=RdnaInstruction("v_dual_fmac_f32", [RdnaVGPR(5), RdnaVGPR(7), RdnaVGPR(9)]),
    ),
    RdnaDualInstruction(
      op_x=RdnaInstruction("v_dual_mul_f32", [RdnaVGPR(4), RdnaImmediate(0.125), RdnaVGPR(6)]),
      op_y=RdnaInstruction("v_dual_add_f32", [RdnaVGPR(5), RdnaVGPR(7), RdnaVGPR(9)]),
    ),
  ]
  for sample in valu_samples:
    _roundtrip_inst(sample, "gfx1100")

  # RDNA4 WMMA v2 (4-VGPR A/B and 4-VGPR FP16 C/D)
  _roundtrip_inst(
    RdnaInstruction(
      "v_wmma_f16_16x16x16_f16",
      [RdnaVGPR(8, count=4), RdnaVGPR(16, count=4), RdnaVGPR(20, count=4), RdnaVGPR(8, count=4)],
    ),
    "gfx1200",
  )

  # Full 2-pass program branch label resolution (both mid-program and tail label)
  prog: list[RdnaNode] = [
    RdnaInstruction("s_mov_b32", [RdnaSGPR(6), RdnaImmediate(0)]),
    RdnaLabel("L_LOOP"),
    RdnaInstruction("s_add_i32", [RdnaSGPR(6), RdnaSGPR(6), RdnaImmediate(1)]),
    RdnaInstruction("s_cmp_lt_i32", [RdnaSGPR(6), RdnaImmediate(4)]),
    RdnaInstruction("s_cbranch_scc1", [RdnaLabelRef("L_LOOP")]),
    RdnaInstruction("s_cbranch_execz", [RdnaLabelRef("L_TAIL")]),
    RdnaInstruction("s_cbranch_vccnz", [RdnaImmediate(500)]),
    RdnaInstruction("s_endpgm"),
    RdnaLabel("L_TAIL"),
  ]
  p_bytes = encode_rdna_program(prog, gfx_arch="gfx1100")
  assert isinstance(p_bytes, Ok)
  p_dec = decode_rdna_program(p_bytes.value, gfx_arch="gfx1100")
  assert isinstance(p_dec, Ok)
  assert any(isinstance(n, RdnaLabel) for n in p_dec.value)


def test_encoder_and_decoder_error_branches() -> None:
  """Verify exhaustive `IsaBinaryCodecFault` / `ArchiveCodecFault` error branches in `encoder.py`."""
  assert isinstance(encode_rdna_instruction(RdnaInstruction("s_endpgm"), gfx_arch="gfx999"), Err)
  assert isinstance(encode_rdna_instruction(RdnaComment("not_inst"), gfx_arch="gfx1100"), Err)
  assert isinstance(encode_rdna_instruction(RdnaInstruction("v_unknown_op"), gfx_arch="gfx1100"), Err)
  assert isinstance(
    encode_rdna_instruction(RdnaInstruction("s_cbranch_scc1", [RdnaLabelRef("MISSING")]), gfx_arch="gfx1100"), Err
  )

  # SALU / Memory / VALU / VOPD invalid operand combinations
  bad_insts: list[tuple[RdnaNode, str]] = [
    (RdnaInstruction("s_barrier_signal", [RdnaVGPR(0)]), "gfx1200"),
    (RdnaInstruction("s_mov_b32", [RdnaSGPR(4)]), "gfx1100"),
    (RdnaInstruction("s_mov_b32", [RdnaVGPR(0), RdnaImmediate(0)]), "gfx1100"),
    (RdnaInstruction("s_add_i32", [RdnaSGPR(4), RdnaSGPR(5)]), "gfx1100"),
    (
      RdnaInstruction(
        "s_add_i32", [RdnaSGPR(4), RdnaImmediate(0x12345, is_hex=True), RdnaImmediate(0x67890, is_hex=True)]
      ),
      "gfx1100",
    ),
    (RdnaInstruction("s_cmp_lt_i32", [RdnaSGPR(4)]), "gfx1100"),
    (RdnaInstruction("s_cmp_lt_i32", [RdnaVGPR(0), RdnaImmediate(1)]), "gfx1100"),
    (RdnaInstruction("s_movk_i32", [RdnaSGPR(4)]), "gfx1100"),
    (RdnaInstruction("s_movk_i32", [RdnaVGPR(0), RdnaImmediate(1)]), "gfx1100"),
    (RdnaInstruction("s_load_b64", [RdnaVGPR(0), RdnaSGPR(0, count=2), RdnaImmediate(0)]), "gfx1100"),
    (RdnaInstruction("ds_load_b32", [RdnaVGPR(4)]), "gfx1100"),
    (RdnaInstruction("global_load_b32", [RdnaVGPR(4), RdnaVGPR(0)]), "gfx1100"),
    (RdnaInstruction("global_load_b32", [RdnaVGPR(4), RdnaSGPR(0), RdnaModifier("off")]), "gfx1100"),
    (RdnaInstruction("global_load_b32", [RdnaSGPR(4), RdnaVGPR(0), RdnaModifier("off")]), "gfx1100"),
    (RdnaInstruction("global_load_b32", [RdnaVGPR(4), RdnaVGPR(0), RdnaVGPR(2)]), "gfx1100"),
    (RdnaInstruction("v_fma_f32", []), "gfx1100"),
    (RdnaInstruction("v_fma_f32", [RdnaImmediate(0), RdnaVGPR(1), RdnaVGPR(2), RdnaVGPR(3)]), "gfx1100"),
    (RdnaInstruction("v_fma_f32", [RdnaVGPR(0), RdnaImmediate(0.123), RdnaVGPR(2), RdnaVGPR(3)]), "gfx1100"),
    (RdnaInstruction("v_mov_b32_dpp", [RdnaVGPR(0)]), "gfx1100"),
    (RdnaInstruction("v_add_f32_dpp", [RdnaVGPR(0), RdnaVGPR(1)]), "gfx1100"),
    (RdnaInstruction("v_fma_f32_dpp", [RdnaVGPR(0), RdnaVGPR(1), RdnaVGPR(2), RdnaVGPR(3)]), "gfx1100"),
    (RdnaInstruction("v_mov_b32", [RdnaVGPR(0)]), "gfx1100"),
    (RdnaInstruction("v_mov_b32", [RdnaSGPR(0), RdnaVGPR(1)]), "gfx1100"),
    (RdnaInstruction("v_add_co_ci_u32", [RdnaVGPR(0), RdnaVGPR(1)]), "gfx1100"),
    (
      RdnaInstruction(
        "v_add_co_ci_u32",
        [RdnaVGPR(0), RdnaSpecialReg("vcc_lo"), RdnaMemory(RdnaVGPR(1)), RdnaVGPR(2), RdnaSpecialReg("vcc_lo")],
      ),
      "gfx1100",
    ),
    (RdnaInstruction("v_add_f32", [RdnaVGPR(0), RdnaVGPR(1)]), "gfx1100"),
    (RdnaInstruction("v_add_f32", [RdnaVGPR(0), RdnaMemory(RdnaVGPR(1)), RdnaVGPR(2)]), "gfx1100"),
    (RdnaInstruction("v_wmma_f32_16x16x16_f16", [RdnaVGPR(0, count=8)]), "gfx1100"),
    (RdnaInstruction("v_add_co_u32", [RdnaVGPR(0), RdnaSpecialReg("vcc_lo")]), "gfx1100"),
    (RdnaInstruction("v_add_co_u32", [RdnaVGPR(0), RdnaVGPR(1), RdnaVGPR(2), RdnaVGPR(3)]), "gfx1100"),
    (RdnaInstruction("v_cmp_gt_f32", []), "gfx1100"),
    (RdnaInstruction("v_cmp_gt_f32", [RdnaMemory(RdnaVGPR(0)), RdnaVGPR(1)]), "gfx1100"),
    (RdnaInstruction("s_mov_b32", [RdnaLabelRef("NOT_SREG"), RdnaImmediate(0)]), "gfx1100"),
    (RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4), RdnaVGPR(6)]), "gfx1100"),
    # VOPD error branches
    (
      RdnaDualInstruction(
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4), RdnaVGPR(6)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaVGPR(7)]),
      ),
      "gfx1030",
    ),
    (
      RdnaDualInstruction(
        RdnaInstruction("v_add_f32", [RdnaVGPR(4), RdnaVGPR(6), RdnaVGPR(8)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaVGPR(7)]),
      ),
      "gfx1100",
    ),
    (
      RdnaDualInstruction(
        RdnaInstruction("v_dual_mov_b32", [RdnaSGPR(4), RdnaVGPR(6)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaVGPR(7)]),
      ),
      "gfx1100",
    ),
    (
      RdnaDualInstruction(
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4), RdnaVGPR(6)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(6), RdnaVGPR(7)]),
      ),
      "gfx1100",
    ),
    (
      RdnaDualInstruction(
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaVGPR(7)]),
      ),
      "gfx1100",
    ),
    (
      RdnaDualInstruction(
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4), RdnaImmediate(0.123)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaImmediate(0.456)]),
      ),
      "gfx1100",
    ),
    (
      RdnaDualInstruction(
        RdnaInstruction("v_dual_add_f32", [RdnaVGPR(4), RdnaVGPR(6), RdnaImmediate(1)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaVGPR(7)]),
      ),
      "gfx1100",
    ),
  ]
  for bad_node, arch in bad_insts:
    assert isinstance(encode_rdna_instruction(bad_node, gfx_arch=arch), Err)

  # Program & CheckedIso error branches
  assert isinstance(encode_rdna_program([], gfx_arch="gfx999"), Err)
  assert isinstance(encode_rdna_program([RdnaInstruction("v_bad_op")], gfx_arch="gfx1100"), Err)
  assert isinstance(encode_rdna_program([RdnaInstruction("s_branch", [RdnaLabelRef("UNDEF")])], gfx_arch="gfx1100"), Err)
  assert isinstance(decode_rdna_program(b"", gfx_arch="gfx999"), Err)
  assert isinstance(decode_rdna_program(b"\x01\x02", gfx_arch="gfx1100"), Err)

  iso = build_rdna_instruction_iso("gfx1100")
  assert isinstance(iso.to_target(RdnaInstruction("v_bad_op")), Err)
  assert isinstance(iso.from_target(b"\x00"), Err)
  endpgm_res = iso.to_target(RdnaInstruction("s_endpgm"))
  assert isinstance(endpgm_res, Ok)
  assert isinstance(iso.from_target(endpgm_res.value + b"\x00\x00\x00\x00"), Err)

  # Truncated / unknown decode words across instruction families
  assert isinstance(decode_rdna_instruction(b"\x00\x00\x00\x00", gfx_arch="gfx999"), Err)
  bad_words: list[tuple[bytes, str]] = [
    (struct.pack("<I", 0xBF800000 | (0x7E << 16)), "gfx1100"),  # unknown SOPP
    (struct.pack("<I", 0xBF000000 | (0x7E << 16)), "gfx1100"),  # unknown SOPC
    (struct.pack("<I", 0xBF0600FF), "gfx1100"),  # truncated SOPC literal
    (struct.pack("<I", 0xBE80FF00), "gfx1100"),  # unknown SOP1
    (struct.pack("<I", 0xBE8000FF), "gfx1100"),  # truncated SOP1 literal
    (struct.pack("<I", 0xB0000000 | (0x13 << 23)), "gfx1100"),  # unknown SOPK
    (struct.pack("<I", 0x80000000 | (0x5E << 23)), "gfx1100"),  # unknown SOP2
    (struct.pack("<I", 0x800000FF), "gfx1100"),  # truncated SOP2 literal
    (struct.pack("<I", 0xEE000000), "gfx1200"),  # truncated 96-bit VGLOBAL
    (struct.pack("<III", 0xEE000000 | (0xFE << 14), 0, 0), "gfx1200"),  # unknown VGLOBAL
    (struct.pack("<I", 0xF4000000), "gfx1100"),  # truncated SMEM
    (struct.pack("<II", 0xF4000000 | (0x1F << 18), 0), "gfx1100"),  # unknown SMEM
    (struct.pack("<I", 0xD8000000), "gfx1100"),  # truncated DS
    (struct.pack("<II", 0xD8000000 | (0xFE << 18), 0), "gfx1100"),  # unknown DS
    (struct.pack("<I", 0xDC020000), "gfx1100"),  # truncated GLOBAL
    (struct.pack("<II", 0xDC020000 | (0x7E << 18), 0), "gfx1100"),  # unknown GLOBAL
    (struct.pack("<I", 0xCC000000), "gfx1100"),  # truncated WMMA
    (struct.pack("<II", 0xCC000000 | (0x7E << 16), 0), "gfx1100"),  # unknown WMMA
    (struct.pack("<I", 0xC8000000), "gfx1100"),  # truncated VOPD
    (struct.pack("<II", 0xC8000000 | (0xF << 22), 0), "gfx1100"),  # unknown VOPD
    (struct.pack("<II", 0xC80000FF | (0x8 << 22) | (0x8 << 17), 0x05000080), "gfx1100"),  # truncated 96-bit VOPD
    (struct.pack("<I", 0xD4000000), "gfx1100"),  # truncated VOP3
    (struct.pack("<II", 0xD4000000 | (0x3FE << 16), 0), "gfx1100"),  # unknown VOP3
    (struct.pack("<I", 0x7E000000 | (0xFE << 9)), "gfx1100"),  # unknown VOP1
    (struct.pack("<I", 0x7E0002FA), "gfx1100"),  # truncated VOP1_DPP
    (struct.pack("<I", 0x7E0002FF), "gfx1100"),  # truncated VOP1 literal
    (struct.pack("<I", 0x7C000000 | (0xFE << 17)), "gfx1100"),  # unknown VOPC
    (struct.pack("<I", 0x7C8800FF), "gfx1100"),  # truncated VOPC literal
    (struct.pack("<I", 0x3B << 25), "gfx1100"),  # unknown VOP2
    (struct.pack("<I", (0x03 << 25) | 0xFF), "gfx1100"),  # truncated VOP2 literal
    (struct.pack("<I", 0xFA000000), "gfx1100"),  # unrecognized prefix
  ]
  for raw_word, arch in bad_words:
    assert isinstance(decode_rdna_instruction(raw_word, gfx_arch=arch), Err)


def test_hsaco_builder_decoder_and_corrupt_elf_errors() -> None:
  """Verify `encode_hsaco` / `decode_hsaco` across GFX targets and corrupt ELF64 `.hsaco` error paths."""
  prof = GFX_ARCH_PROFILES["gfx1030"]
  plan = plan_rdna_kernel_abi("empty_k", [], {}, prof)
  assert isinstance(encode_hsaco(HsacoBuildRequest(abi_plan=plan, nodes=())), Err)
  assert isinstance(encode_hsaco(HsacoBuildRequest(abi_plan=plan, nodes=(RdnaInstruction("v_bad_op"),))), Err)

  valid_req = HsacoBuildRequest(
    abi_plan=plan,
    nodes=(RdnaInstruction("s_endpgm"),),
    used_vgprs=12,
    used_sgprs=16,
    lds_bytes=128,
  )
  hs_res = encode_hsaco(valid_req)
  assert isinstance(hs_res, Ok)
  blob = hs_res.value
  assert blob[:4] == ELF_MAGIC
  dec_res = decode_hsaco(blob)
  assert isinstance(dec_res, Ok)
  assert dec_res.value.kernel_name == "empty_k"
  assert dec_res.value.lds_bytes == 128

  # Corrupt ELF64 tests
  assert isinstance(decode_hsaco(b"bad"), Err)

  bad_machine = bytearray(blob)
  struct.pack_into("<H", bad_machine, 18, 62)  # EM_X86_64 instead of EM_AMDGPU
  assert isinstance(decode_hsaco(bytes(bad_machine)), Err)

  bad_flags = bytearray(blob)
  struct.pack_into("<I", bad_flags, 48, 0xFF)
  assert isinstance(decode_hsaco(bytes(bad_flags)), Err)

  bad_shnum = bytearray(blob)
  struct.pack_into("<H", bad_shnum, 60, 0)
  assert isinstance(decode_hsaco(bytes(bad_shnum)), Err)

  bad_shstrndx = bytearray(blob)
  struct.pack_into("<H", bad_shstrndx, 62, 99)
  assert isinstance(decode_hsaco(bytes(bad_shstrndx)), Err)

  # Truncate a section payload
  e_shoff = struct.unpack_from("<Q", blob, 40)[0]
  bad_sec = bytearray(blob)
  struct.pack_into("<Q", bad_sec, e_shoff + 64 + 32, len(blob) + 100)
  assert isinstance(decode_hsaco(bytes(bad_sec)), Err)

  # Out-of-bounds sh_name offset -> _read_cstr returns "" and .text is missing
  bad_shname = bytearray(blob)
  for s_i in range(7):
    struct.pack_into("<I", bad_shname, e_shoff + s_i * 64, 99999)
  assert isinstance(decode_hsaco(bytes(bad_shname)), Err)

  # Synthetic minimal ELF64 AMDGPU containers exercising note, symtab, rodata, and bad-.text branches
  def _build_custom_elf(sections: list[tuple[str, int, bytes, int]]) -> bytes:
    """Build a minimal 64-bit EM_AMDGPU ELF container with arbitrary sections for decoder branch tests.

    Args:
        sections: List of `(name, sh_type, payload, sh_link)` tuples.

    Returns:
        Serialized ELF64 binary bytes.
    """
    shstr = bytearray(b"\x00.shstrtab\x00")
    nm_offs: list[int] = []
    for nm, _, _, _ in sections:
      nm_offs.append(len(shstr))
      shstr.extend(nm.encode("utf-8") + b"\x00")

    body = bytearray(64)
    sh_off_shstr = len(body)
    body.extend(shstr)
    sec_meta: list[tuple[int, int, int, int, int]] = []
    for idx_s, (_, stype, pay, slink) in enumerate(sections):
      off_p = len(body)
      body.extend(pay)
      sec_meta.append((nm_offs[idx_s], stype, off_p, len(pay), slink))

    while len(body) % 8 != 0:
      body.append(0)
    sh_table_off = len(body)
    body.extend(struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    body.extend(struct.pack("<IIQQQQIIQQ", 1, SHT_STRTAB, 0, 0, sh_off_shstr, len(shstr), 0, 0, 1, 0))
    for n_o, st_t, o_p, l_p, s_l in sec_meta:
      body.extend(struct.pack("<IIQQQQIIQQ", n_o, st_t, 0, 0, o_p, l_p, s_l, 0, 1, 0))

    ident = (
      ELF_MAGIC
      + bytes((ELFCLASS64, ELFDATA2LSB, EV_CURRENT, ELFOSABI_AMDGPU_HSA, ELFABIVERSION_AMDGPU_HSA_V5))
      + bytes(7)
    )
    eh = struct.pack(
      "<16sHHIQQQIHHHHHH",
      ident,
      ET_DYN,
      EM_AMDGPU,
      EV_CURRENT,
      0,
      0,
      sh_table_off,
      0x41,
      64,
      56,
      0,
      64,
      2 + len(sec_meta),
      1,
    )
    body[0:64] = eh
    return bytes(body)

  trunc_note = struct.pack("<III", 4, 999, NT_AMDGPU_METADATA) + b"AMD\x00"
  assert isinstance(
    decode_hsaco(
      _build_custom_elf([(".text", SHT_PROGBITS, b"\x00\x00\x81\xbf", 0), (".note", SHT_NOTE, trunc_note, 0)])
    ),
    Err,
  )

  other_note = struct.pack("<III", 4, 4, 1) + b"GNU\x00\x00\x00\x00\x00"
  assert isinstance(
    decode_hsaco(
      _build_custom_elf([(".text", SHT_PROGBITS, b"\x00\x00\x81\xbf", 0), (".note", SHT_NOTE, other_note, 0)])
    ),
    Err,
  )

  bad_mp_note = struct.pack("<III", 7, 1, NT_AMDGPU_METADATA) + b"AMDGPU\x00\x00\xc1"
  assert isinstance(
    decode_hsaco(
      _build_custom_elf([(".text", SHT_PROGBITS, b"\x00\x00\x81\xbf", 0), (".note", SHT_NOTE, bad_mp_note, 0)])
    ),
    Err,
  )

  assert isinstance(decode_hsaco(_build_custom_elf([(".text", SHT_PROGBITS, b"\x00\x00\x00\xfa", 0)])), Err)

  empty_strtab = b"\x00"
  empty_func_sym = struct.pack("<IBBHQQ", 0, (STB_GLOBAL << 4) | STT_FUNC, 0, 2, 0, 4)
  unnamed_mp = encode_msgpack(MsgPackMap((("amdhsa.kernels", MsgPackList((MsgPackMap(((".name", MsgPackStr("")),)),))),)))
  unnamed_note = struct.pack("<III", 7, len(unnamed_mp), NT_AMDGPU_METADATA) + b"AMDGPU\x00\x00" + unnamed_mp
  ok_unnamed = decode_hsaco(
    _build_custom_elf(
      [
        (".strtab", SHT_STRTAB, empty_strtab, 0),
        (".symtab", SHT_SYMTAB, empty_func_sym, 2),
        (".text", SHT_PROGBITS, b"\x00\x00\xb0\xbf", 0),
        (".note", SHT_NOTE, unnamed_note, 0),
      ]
    )
  )
  assert isinstance(ok_unnamed, Ok)
  assert ok_unnamed.value.kernel_name == "switcheroo_kernel"


def test_rdna_backend_printer_synthesizer_and_all_macros() -> None:
  """Exercise `RdnaBackend` (`compile_proven`, `compile_hsaco`), `RdnaPrinter`, and every RDNA macro."""
  ops_matrix: list[tuple[str, dict[str, str | int | float | bool], int]] = [
    ("LeakyReLU", {"negative_slope": 0.02}, 1),
    ("Sigmoid", {}, 1),
    ("SiLU", {}, 1),
    ("Tanh", {}, 1),
    ("GELU", {}, 1),
    ("Softmax", {}, 1),
    ("LayerNorm", {"eps": 1e-5}, 1),
    ("RMSNorm", {"eps": 1e-6}, 1),
    ("BatchNorm2d", {}, 5),
    ("Mean", {"num_elements": 32}, 1),
    ("Sum", {"num_elements": 32}, 1),
    ("Conv1d", {"k": 3}, 2),
    ("DepthwiseConv2d", {"k": 3}, 2),
    ("AvgPool2d", {"k": 2}, 1),
    ("MaxPool2d", {"k": 2}, 1),
    ("Linear", {"in_features": 16, "bias": True}, 3),
    ("Linear", {"in_features": 32, "wmma": True, "dtype": "bf16"}, 3),
    ("Flatten", {}, 1),
    ("Reshape", {}, 1),
    ("Abs", {}, 1),
    ("Neg", {}, 1),
  ]

  for arch in ("gfx1030", "gfx1100", "gfx1200"):
    backend = RdnaBackend(target_arch=arch, apply_vopd=(arch != "gfx1030"))
    backend.configure_emission(emit_trivia_comments=True)

    # Empty graph path
    empty_p = prove_acyclic_sorted(LogicalGraph())
    assert isinstance(empty_p, Ok)
    assert "RDNA Code Generation Initialized" in backend.compile_proven(empty_p.value)

    for op_name, attrs, arity in ops_matrix:
      nodes = [LogicalNode(f"in{i}", "Input", attributes={"name": f"in{i}"}) for i in range(arity)]
      nodes.append(LogicalNode("op0", op_name, attributes=attrs))
      nodes.append(LogicalNode("out", "Output"))
      edges = [LogicalEdge(f"in{i}", "op0") for i in range(arity)] + [LogicalEdge("op0", "out")]
      proven = prove_acyclic_sorted(LogicalGraph(name=f"net_{op_name.lower()}", nodes=nodes, edges=edges))
      assert isinstance(proven, Ok)
      asm_text = backend.compile_proven(proven.value)
      assert ".amdhsa_kernel" in asm_text
      hs_res = backend.compile_hsaco(proven.value)
      assert isinstance(hs_res, Ok), f"compile_hsaco failed for {op_name} on {arch}: {hs_res}"
      assert hs_res.value[:4] == ELF_MAGIC

    assert backend.validate_instruction("v_fmac_f32", gfx_arch=arch, operands=["v4", "v5", "v6"]) is not None
    assert backend.validate_instruction("v_fmac_f32", gfx_arch=arch) is not None

  # Invalid target_arch fallback on compile_proven vs Err on compile_hsaco
  bad_be = RdnaBackend(target_arch="gfx9999")
  g_min = prove_acyclic_sorted(
    LogicalGraph(
      nodes=[LogicalNode("x", "Input"), LogicalNode("r", "ReLU"), LogicalNode("y", "Output")],
      edges=[LogicalEdge("x", "r"), LogicalEdge("r", "y")],
    )
  )
  assert isinstance(g_min, Ok)
  assert "gfx1030" in bad_be.compile_proven(g_min.value)
  assert isinstance(bad_be.compile_hsaco(g_min.value), Err)

  # RdnaPrinter formatting on dual instructions, modifiers, and metadata blocks
  printer = RdnaPrinter()
  printed = printer.emit(
    [
      RdnaInstruction("s_waitcnt", modifiers=[RdnaModifier("vmcnt(0)")]),
      RdnaDualInstruction(
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4), RdnaVGPR(6)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaVGPR(7)]),
      ),
      RdnaMetadataBlock("amdhsa_kernel", ".amdhsa_kernel k", ["  .amdhsa_next_free_vgpr 8"], ".end_amdhsa_kernel"),
    ]
  )
  assert "::" in printed
  assert ".amdhsa_kernel k" in printed

  # RdnaSynthesizer orphan rehydration, legacy ALU canonicalization, and to_python unpacking
  synth = RdnaBackend(target_arch="gfx1200").synthesizer
  orphan_g = prove_acyclic_sorted(
    LogicalGraph(
      nodes=[
        LogicalNode("a", "Input"),
        LogicalNode("b", "Input"),
        LogicalNode("mx", "Maximum"),
        LogicalNode("ex", "Exp2"),
        LogicalNode("i0", "rdna.v_add_f32", attributes={"arg_0": "v4", "arg_1": "v5", "arg_2": "v6"}),
        LogicalNode("i1", "rdna.v_add_u32", attributes={}),
        LogicalNode("i2", "rdna.v_mac_f32", attributes={}),
        LogicalNode("i3", "rdna.s_barrier", attributes={}),
        LogicalNode("i4", "rdna.v_abs_f32", attributes={"arg_0": "v4", "arg_1": "v5"}),
        LogicalNode("i5", "rdna.v_add_f32", attributes={"arg_0": "[bad_syntax"}),
        LogicalNode("i6", "rdna.s_endpgm", attributes={}),
      ],
      edges=[LogicalEdge("a", "mx"), LogicalEdge("b", "mx"), LogicalEdge("mx", "ex")],
    )
  )
  assert isinstance(orphan_g, Ok)
  synth_nodes = synth.from_proven_graph(orphan_g.value)
  assert synth._try_restore_orphan_operands("v_add_f32", {}) is None
  assert synth._try_restore_orphan_operands("v_add_f32", {"arg_0": "v4", "arg_1": "v5", "arg_2": "v6"}) is not None
  assert synth._try_restore_orphan_operands("v_add_f32", {"arg_0": "v4", "arg_1": "v5", "arg_2": "0"}) is None
  assert synth._try_restore_orphan_operands("s_branch", {"arg_0": "L_JMP"}) is not None
  assert synth._try_restore_orphan_operands("v_add_f32", {"arg_0": "R8", "arg_1": ", RZ", "arg_2": ", |R4|"}) is None
  assert synth._try_restore_orphan_operands("v_custom_op", {"arg_0": "v4", "arg_1": "v5"}) is not None
  assert synth._try_restore_orphan_operands("", {"arg_0": "; comment_only"}) is None
  assert synth._legalize_rdna_alu("v_max_f32", "m_id", [RdnaVGPR(4), RdnaVGPR(5)]) is not None
  assert synth._legalize_rdna_alu("v_add_f32", "a_id", [RdnaVGPR(4), RdnaVGPR(5)]) is None
  assert synth._legalize_rdna_alu("v_exp_f32", "e_id", [RdnaVGPR(4)]) is None
  assert synth._handle_custom_opcode("; Macro.ReLU", "r_m", {}, [RdnaVGPR(4)]) is not None
  assert synth._handle_custom_opcode("Macro.NoSuchMacro", "u_m", {}, []) is not None
  assert synth._handle_custom_opcode("; unmapped_comment", "c_m", {}, []) is not None

  py_mod = synth.to_python(
    [
      *synth_nodes,
      RdnaDualInstruction(
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(4), RdnaVGPR(6)]),
        RdnaInstruction("v_dual_mov_b32", [RdnaVGPR(5), RdnaVGPR(7)]),
      ),
      RdnaMetadataBlock(),
    ]
  )
  assert "v_dual_mov_b32" in py_mod.code

  alloc = RdnaMultiBankAllocator()
  _ = expand_relu(alloc, "r_s", None, [RdnaSGPR(4)])
  _ = expand_layernorm(alloc, "ln_ptr", None, [RdnaVGPR(8, count=2)])
  _ = expand_layernorm(alloc, "ln_s", None, [RdnaSGPR(4)])
  with patch(
    "ml_switcheroo.core.compiler.backends.rdna.reduction.allocate_scalar_or_vgpr_temp",
    return_value=RdnaVGPR(9),
  ):
    _ = expand_layernorm(alloc, "ln_nos", None, [RdnaVGPR(4)])
  _ = expand_wmma_rdna3_gemm(alloc, "wm3", {"gfx_arch": "gfx1200"}, [])

  be11 = RdnaBackend(target_arch="gfx1100")
  assert be11.validate_instruction("v_bad_op", gfx_arch="gfx1100", operands=["v4"]) is not None
  in_map, ret_v = be11._extract_io_vgprs(
    orphan_g.value,
    [RdnaComment("Input a -> s0"), RdnaComment("Return: none")],
  )
  assert in_map == {}
  assert ret_v is None

  lazy_proven = prove_acyclic_sorted(
    LogicalGraph(
      nodes=[LogicalNode("x", "Input"), LogicalNode("lz", "LazyConv2d")],
      edges=[LogicalEdge("x", "lz")],
    )
  )
  assert isinstance(lazy_proven, Ok)
  ptr_ids: frozenset[str] = be11._find_pointer_input_ids(lazy_proven.value)
  assert "x" in ptr_ids

  out_only_p = prove_acyclic_sorted(LogicalGraph(nodes=[LogicalNode("o", "Output")]))
  assert isinstance(out_only_p, Ok)
  assert ".L_amdhsa_exit:" in be11.compile_proven(out_only_p.value)
  endpgm_only_p = prove_acyclic_sorted(LogicalGraph(nodes=[LogicalNode("ep", "rdna.s_endpgm")]))
  assert isinstance(endpgm_only_p, Ok)
  assert ".L_amdhsa_exit:" in be11.compile_proven(endpgm_only_p.value)

  bad_node_p = prove_acyclic_sorted(
    LogicalGraph(nodes=[LogicalNode("b", "rdna.v_not_an_inst", attributes={"arg_0": "v4"})])
  )
  assert isinstance(bad_node_p, Ok)
  assert isinstance(be11.compile_hsaco(bad_node_p.value), Err)

  with patch(
    "ml_switcheroo.core.compiler.backends.rdna.backend.verify_rdna_schedule_hazard_free",
    return_value=Err(IsaBinaryCodecFault("rdna", "gfx1100", "sched", None, "forced")),
  ):
    assert isinstance(be11.compile_hsaco(g_min.value), Err)
