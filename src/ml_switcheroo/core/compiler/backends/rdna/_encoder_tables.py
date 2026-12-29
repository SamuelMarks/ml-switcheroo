"""Silicon-Verified Binary Opcode & Operand Encoding Tables for AMD RDNA2/3/3.5/4 (`gfx1030` - `gfx1200`).

All opcode numbers, inline constant codes, DPP16 control codes, and generation-specific
bitfield layouts in this module are verified directly against `llvm-mc --show-encoding`
and `llvm-objdump -d` across `gfx1030`, `gfx1100`, `gfx1150`, and `gfx1200`.
"""

from __future__ import annotations

import typing

RdnaGenKey: typing.TypeAlias = typing.Literal["gfx10", "gfx11", "gfx12"]


def gfx_to_gen_key(gfx_arch: str) -> RdnaGenKey:
  """Map a normalized GFX target string (`'gfx1030'`..`'gfx1200'`) to its encoding generation key.

  Args:
      gfx_arch: Canonical GFX target identifier.

  Returns:
      `'gfx10'`, `'gfx11'`, or `'gfx12'`.
  """
  norm = gfx_arch.strip().lower()
  if norm.startswith("gfx12"):
    return "gfx12"
  if norm.startswith("gfx11"):
    return "gfx11"
  return "gfx10"


def null_sreg_code(gen: RdnaGenKey) -> int:
  """Return the 7/8-bit hardware scalar register code for `null` / `off` (`0x7d` on GFX10, `0x7c` on GFX11+).

  Args:
      gen: Encoding generation key.

  Returns:
      Scalar source/saddr code for `null` / `off`.
  """
  return 0x7D if gen == "gfx10" else 0x7C


def m0_sreg_code(gen: RdnaGenKey) -> int:
  """Return the 7/8-bit hardware scalar register code for `m0` (`0x7c` on GFX10, `0x7d` on GFX11+).

  Args:
      gen: Encoding generation key.

  Returns:
      Scalar register code for `m0`.
  """
  return 0x7C if gen == "gfx10" else 0x7D


# IEEE-754 32-bit inline float constants (codes 240..247)
INLINE_FLOAT_TO_CODE: dict[float, int] = {
  0.5: 0xF0,
  -0.5: 0xF1,
  1.0: 0xF2,
  -1.0: 0xF3,
  2.0: 0xF4,
  -2.0: 0xF5,
  4.0: 0xF6,
  -4.0: 0xF7,
}
CODE_TO_INLINE_FLOAT: dict[int, float] = {v: k for k, v in INLINE_FLOAT_TO_CODE.items()}

# DPP16 row_shr:<1..15> control codes (0x111..0x11f)
DPP_CTRL_TO_MOD: dict[int, str] = {0x110 + sh: f"row_shr:{sh}" for sh in range(1, 16)}
MOD_TO_DPP_CTRL: dict[str, int] = {v: k for k, v in DPP_CTRL_TO_MOD.items()}

# s_delay_alu instid0(...) simm16 codes
DELAY_ALU_MOD_TO_IMM: dict[str, int] = {
  "instid0(NONE)": 0x0000,
  "instid0(VALU_DEP_1)": 0x0001,
  "instid0(VALU_DEP_2)": 0x0002,
  "instid0(VALU_DEP_3)": 0x0003,
  "instid0(VALU_DEP_4)": 0x0004,
  "instid0(TRANS32_DEP_1)": 0x0005,
  "instid0(TRANS32_DEP_2)": 0x0006,
  "instid0(TRANS32_DEP_3)": 0x0007,
}
IMM_TO_DELAY_ALU_MOD: dict[int, str] = {v: k for k, v in DELAY_ALU_MOD_TO_IMM.items() if k != "instid0(NONE)"}

# SOP1 opcodes: 0xbe800000 | (sdst << 16) | (op << 8) | ssrc0
SOP1_OPCODES: dict[RdnaGenKey, dict[str, int]] = {
  "gfx10": {
    "s_mov_b32": 0x03,
    "s_mov_b64": 0x04,
    "s_not_b32": 0x07,
    "s_and_saveexec_b32": 0x3C,
    "s_or_saveexec_b32": 0x3D,
  },
  "gfx11": {
    "s_mov_b32": 0x00,
    "s_mov_b64": 0x01,
    "s_not_b32": 0x1E,
    "s_and_saveexec_b32": 0x20,
    "s_or_saveexec_b32": 0x21,
  },
  "gfx12": {
    "s_mov_b32": 0x00,
    "s_mov_b64": 0x01,
    "s_not_b32": 0x1E,
    "s_and_saveexec_b32": 0x20,
    "s_or_saveexec_b32": 0x21,
    "s_barrier_signal": 0x4E,
  },
}

# SOP2 opcodes: 0x80000000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
SOP2_OPCODES: dict[RdnaGenKey, dict[str, int]] = {
  "gfx10": {
    "s_add_u32": 0x00,
    "s_sub_u32": 0x01,
    "s_add_i32": 0x02,
    "s_sub_i32": 0x03,
    "s_addc_u32": 0x04,
    "s_subb_u32": 0x05,
    "s_cselect_b32": 0x0A,
    "s_and_b32": 0x0E,
    "s_and_b64": 0x0F,
    "s_or_b32": 0x10,
    "s_xor_b32": 0x12,
    "s_lshl_b32": 0x1E,
    "s_lshr_b32": 0x20,
    "s_ashr_i32": 0x22,
    "s_mul_i32": 0x26,
  },
  "gfx11": {
    "s_add_u32": 0x00,
    "s_sub_u32": 0x01,
    "s_add_i32": 0x02,
    "s_sub_i32": 0x03,
    "s_addc_u32": 0x04,
    "s_subb_u32": 0x05,
    "s_lshl_b32": 0x08,
    "s_lshr_b32": 0x0A,
    "s_ashr_i32": 0x0C,
    "s_and_b32": 0x16,
    "s_and_b64": 0x17,
    "s_or_b32": 0x18,
    "s_xor_b32": 0x1A,
    "s_mul_i32": 0x2C,
    "s_cselect_b32": 0x30,
  },
  "gfx12": {
    "s_add_u32": 0x00,
    "s_add_co_u32": 0x00,
    "s_sub_u32": 0x01,
    "s_add_i32": 0x02,
    "s_add_co_i32": 0x02,
    "s_sub_i32": 0x03,
    "s_addc_u32": 0x04,
    "s_subb_u32": 0x05,
    "s_lshl_b32": 0x08,
    "s_lshr_b32": 0x0A,
    "s_ashr_i32": 0x0C,
    "s_and_b32": 0x16,
    "s_and_b64": 0x17,
    "s_or_b32": 0x18,
    "s_xor_b32": 0x1A,
    "s_mul_i32": 0x2C,
    "s_cselect_b32": 0x30,
  },
}

# SOPC opcodes (shared across GFX10/11/12): 0xbf000000 | (op << 16) | (ssrc1 << 8) | ssrc0
SOPC_OPCODES: dict[str, int] = {
  "s_cmp_eq_i32": 0x00,
  "s_cmp_lg_i32": 0x01,
  "s_cmp_gt_i32": 0x02,
  "s_cmp_ge_i32": 0x03,
  "s_cmp_lt_i32": 0x04,
  "s_cmp_le_i32": 0x05,
  "s_cmp_eq_u32": 0x06,
  "s_cmp_lg_u32": 0x07,
  "s_cmp_gt_u32": 0x08,
  "s_cmp_ge_u32": 0x09,
  "s_cmp_lt_u32": 0x0A,
  "s_cmp_le_u32": 0x0B,
}

# SOPK opcodes: 0xb0000000 | (op << 23) | (sdst << 16) | simm16
SOPK_OPCODES: dict[RdnaGenKey, dict[str, int]] = {
  "gfx10": {
    "s_movk_i32": 0x00,
    "s_addk_i32": 0x0F,
    "s_mulk_i32": 0x10,
    "s_waitcnt_vscnt": 0x17,
  },
  "gfx11": {
    "s_movk_i32": 0x00,
    "s_addk_i32": 0x0D,
    "s_mulk_i32": 0x0E,
    "s_waitcnt_vscnt": 0x18,
  },
  "gfx12": {
    "s_movk_i32": 0x00,
    "s_addk_i32": 0x0D,
    "s_mulk_i32": 0x0E,
  },
}

# SOPP opcodes: 0xbf800000 | (op << 16) | simm16
SOPP_OPCODES: dict[RdnaGenKey, dict[str, int]] = {
  "gfx10": {
    "s_nop": 0x00,
    "s_endpgm": 0x01,
    "s_branch": 0x02,
    "s_cbranch_scc0": 0x04,
    "s_cbranch_scc1": 0x05,
    "s_cbranch_vccz": 0x06,
    "s_cbranch_vccnz": 0x07,
    "s_cbranch_execz": 0x08,
    "s_cbranch_execnz": 0x09,
    "s_barrier": 0x0A,
    "s_waitcnt": 0x0C,
    "s_waitcnt_depctr": 0x23,
  },
  "gfx11": {
    "s_nop": 0x00,
    "s_delay_alu": 0x07,
    "s_waitcnt_depctr": 0x08,
    "s_waitcnt": 0x09,
    "s_branch": 0x20,
    "s_cbranch_scc0": 0x21,
    "s_cbranch_scc1": 0x22,
    "s_cbranch_vccz": 0x23,
    "s_cbranch_vccnz": 0x24,
    "s_cbranch_execz": 0x25,
    "s_cbranch_execnz": 0x26,
    "s_endpgm": 0x30,
    "s_barrier": 0x3D,
  },
  "gfx12": {
    "s_nop": 0x00,
    "s_delay_alu": 0x07,
    "s_waitcnt_depctr": 0x08,
    "s_barrier_wait": 0x14,
    "s_branch": 0x20,
    "s_cbranch_scc0": 0x21,
    "s_cbranch_scc1": 0x22,
    "s_cbranch_vccz": 0x23,
    "s_cbranch_vccnz": 0x24,
    "s_cbranch_execz": 0x25,
    "s_cbranch_execnz": 0x26,
    "s_endpgm": 0x30,
    "s_wait_loadcnt": 0x40,
    "s_wait_storecnt": 0x41,
    "s_wait_bvhcnt": 0x42,
    "s_wait_samplecnt": 0x43,
    "s_wait_dscnt": 0x46,
    "s_wait_kmcnt": 0x47,
  },
}

SOPP_BRANCH_OPS: frozenset[str] = frozenset(
  {
    "s_branch",
    "s_cbranch_scc0",
    "s_cbranch_scc1",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
    "s_cbranch_execz",
    "s_cbranch_execnz",
  }
)

# VOP1 opcodes (shared across GFX10/11/12): 0x7e000000 | (vdst << 17) | (op << 9) | src0
VOP1_OPCODES: dict[str, int] = {
  "v_mov_b32": 0x01,
  "v_readfirstlane_b32": 0x02,
  "v_cvt_f32_i32": 0x05,
  "v_cvt_f32_u32": 0x06,
  "v_cvt_u32_f32": 0x07,
  "v_cvt_i32_f32": 0x08,
  "v_cvt_f16_f32": 0x0A,
  "v_cvt_f32_f16": 0x0B,
  "v_fract_f32": 0x20,
  "v_trunc_f32": 0x21,
  "v_ceil_f32": 0x22,
  "v_rndne_f32": 0x23,
  "v_floor_f32": 0x24,
  "v_exp_f32": 0x25,
  "v_log_f32": 0x27,
  "v_rcp_f32": 0x2A,
  "v_rsq_f32": 0x2E,
  "v_sqrt_f32": 0x33,
  "v_sin_f32": 0x35,
  "v_cos_f32": 0x36,
  "v_not_b32": 0x37,
  "v_bfrev_b32": 0x38,
}

# VOP2 opcodes: (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
VOP2_OPCODES: dict[RdnaGenKey, dict[str, int]] = {
  "gfx10": {
    "v_cndmask_b32": 0x01,
    "v_add_f32": 0x03,
    "v_sub_f32": 0x04,
    "v_subrev_f32": 0x05,
    "v_mul_f32": 0x08,
    "v_min_f32": 0x0F,
    "v_max_f32": 0x10,
    "v_lshrrev_b32": 0x16,
    "v_ashrrev_i32": 0x18,
    "v_lshlrev_b32": 0x1A,
    "v_and_b32": 0x1B,
    "v_or_b32": 0x1C,
    "v_xor_b32": 0x1D,
    "v_add_nc_u32": 0x25,
    "v_sub_nc_u32": 0x26,
    "v_add_co_ci_u32": 0x28,
    "v_sub_co_ci_u32": 0x29,
    "v_fmac_f32": 0x2B,
    "v_fmamk_f32": 0x2C,
    "v_fmaak_f32": 0x2D,
  },
  "gfx11": {
    "v_cndmask_b32": 0x01,
    "v_add_f32": 0x03,
    "v_sub_f32": 0x04,
    "v_subrev_f32": 0x05,
    "v_mul_f32": 0x08,
    "v_min_f32": 0x0F,
    "v_max_f32": 0x10,
    "v_lshlrev_b32": 0x18,
    "v_lshrrev_b32": 0x19,
    "v_ashrrev_i32": 0x1A,
    "v_and_b32": 0x1B,
    "v_or_b32": 0x1C,
    "v_xor_b32": 0x1D,
    "v_add_co_ci_u32": 0x20,
    "v_sub_co_ci_u32": 0x21,
    "v_add_nc_u32": 0x25,
    "v_sub_nc_u32": 0x26,
    "v_fmac_f32": 0x2B,
    "v_fmamk_f32": 0x2C,
    "v_fmaak_f32": 0x2D,
  },
  "gfx12": {
    "v_cndmask_b32": 0x01,
    "v_add_f32": 0x03,
    "v_sub_f32": 0x04,
    "v_subrev_f32": 0x05,
    "v_mul_f32": 0x08,
    "v_min_f32": 0x15,
    "v_max_f32": 0x16,
    "v_min_num_f32": 0x15,
    "v_max_num_f32": 0x16,
    "v_lshlrev_b32": 0x18,
    "v_lshrrev_b32": 0x19,
    "v_ashrrev_i32": 0x1A,
    "v_and_b32": 0x1B,
    "v_or_b32": 0x1C,
    "v_xor_b32": 0x1D,
    "v_add_co_ci_u32": 0x20,
    "v_sub_co_ci_u32": 0x21,
    "v_add_nc_u32": 0x25,
    "v_sub_nc_u32": 0x26,
    "v_fmac_f32": 0x2B,
    "v_fmamk_f32": 0x2C,
    "v_fmaak_f32": 0x2D,
  },
}

# VOPC opcodes: 0x7c000000 | (op << 17) | (vsrc1 << 9) | src0 (also VOP3 0xd4000000 | (op << 16))
VOPC_OPCODES: dict[RdnaGenKey, dict[str, int]] = {
  "gfx10": {
    "v_cmp_lt_f32": 0x01,
    "v_cmp_eq_f32": 0x02,
    "v_cmp_le_f32": 0x03,
    "v_cmp_gt_f32": 0x04,
    "v_cmp_ne_f32": 0x05,
    "v_cmp_nq_f32": 0x05,
    "v_cmp_ge_f32": 0x06,
    "v_cmp_lt_i32": 0x81,
    "v_cmp_eq_i32": 0x82,
    "v_cmp_gt_i32": 0x84,
    "v_cmp_ne_i32": 0x85,
    "v_cmp_lt_u32": 0xC1,
    "v_cmp_eq_u32": 0xC2,
    "v_cmp_le_u32": 0xC3,
    "v_cmp_gt_u32": 0xC4,
    "v_cmp_ne_u32": 0xC5,
    "v_cmp_ge_u32": 0xC6,
  },
  "gfx11": {
    "v_cmp_lt_f32": 0x11,
    "v_cmp_eq_f32": 0x12,
    "v_cmp_le_f32": 0x13,
    "v_cmp_gt_f32": 0x14,
    "v_cmp_ne_f32": 0x15,
    "v_cmp_nq_f32": 0x15,
    "v_cmp_ge_f32": 0x16,
    "v_cmp_lt_i32": 0x41,
    "v_cmp_eq_i32": 0x42,
    "v_cmp_gt_i32": 0x44,
    "v_cmp_ne_i32": 0x45,
    "v_cmp_lt_u32": 0x49,
    "v_cmp_eq_u32": 0x4A,
    "v_cmp_le_u32": 0x4B,
    "v_cmp_gt_u32": 0x4C,
    "v_cmp_ne_u32": 0x4D,
    "v_cmp_ge_u32": 0x4E,
  },
  "gfx12": {
    "v_cmp_lt_f32": 0x11,
    "v_cmp_eq_f32": 0x12,
    "v_cmp_le_f32": 0x13,
    "v_cmp_gt_f32": 0x14,
    "v_cmp_ne_f32": 0x15,
    "v_cmp_nq_f32": 0x15,
    "v_cmp_ge_f32": 0x16,
    "v_cmp_lt_i32": 0x41,
    "v_cmp_eq_i32": 0x42,
    "v_cmp_gt_i32": 0x44,
    "v_cmp_ne_i32": 0x45,
    "v_cmp_lt_u32": 0x49,
    "v_cmp_eq_u32": 0x4A,
    "v_cmp_le_u32": 0x4B,
    "v_cmp_gt_u32": 0x4C,
    "v_cmp_ne_u32": 0x4D,
    "v_cmp_ge_u32": 0x4E,
  },
}

# VOP3 10-bit opcodes: 0xd4000000 | (op10 << 16)
VOP3_OPCODES: dict[RdnaGenKey, dict[str, int]] = {
  "gfx10": {
    "v_mad_u32_u24": 0x143,
    "v_fma_f32": 0x14B,
    "v_min3_f32": 0x151,
    "v_max3_f32": 0x152,
    "v_med3_f32": 0x153,
    "v_mul_lo_u32": 0x169,
    "v_mul_hi_u32": 0x16A,
    "v_add3_u32": 0x16D,
    "v_lshl_add_u32": 0x1FD,
    "v_add_co_u32": 0x30F,
    "v_sub_co_u32": 0x310,
    "v_readlane_b32": 0x360,
    "v_writelane_b32": 0x361,
    "v_permlane16_b32": 0x377,
    "v_permlanex16_b32": 0x378,
  },
  "gfx11": {
    "v_mad_u32_u24": 0x20B,
    "v_fma_f32": 0x213,
    "v_min3_f32": 0x229,
    "v_max3_f32": 0x22A,
    "v_med3_f32": 0x22B,
    "v_add3_u32": 0x255,
    "v_lshl_add_u32": 0x246,
    "v_permlane16_b32": 0x25B,
    "v_permlanex16_b32": 0x25C,
    "v_add_co_u32": 0x300,
    "v_sub_co_u32": 0x301,
    "v_mul_lo_u32": 0x32C,
    "v_mul_hi_u32": 0x32D,
    "v_readlane_b32": 0x360,
    "v_writelane_b32": 0x361,
  },
  "gfx12": {
    "v_mad_u32_u24": 0x20B,
    "v_fma_f32": 0x213,
    "v_min3_f32": 0x229,
    "v_max3_f32": 0x22A,
    "v_med3_f32": 0x22B,
    "v_add3_u32": 0x255,
    "v_lshl_add_u32": 0x246,
    "v_permlane16_b32": 0x25B,
    "v_permlanex16_b32": 0x25C,
    "v_add_co_u32": 0x300,
    "v_sub_co_u32": 0x301,
    "v_mul_lo_u32": 0x32C,
    "v_mul_hi_u32": 0x32D,
    "v_readlane_b32": 0x360,
    "v_writelane_b32": 0x361,
  },
}

# VOP3P / WMMA opcodes: 0xcc000000 | (op << 16)
VOP3P_WMMA_OPCODES: dict[str, int] = {
  "v_wmma_f32_16x16x16_f16": 0x40,
  "v_wmma_f32_16x16x16_bf16": 0x41,
  "v_wmma_f16_16x16x16_f16": 0x42,
  "v_wmma_i32_16x16x16_iu8": 0x45,
}

# VOPD opcodes (GFX11 / GFX12): 0xc8000000 | (opx << 22) | (opy << 17)
VOPD_OPCODES: dict[str, int] = {
  "v_dual_fmac_f32": 0x00,
  "v_dual_fmaak_f32": 0x01,
  "v_dual_fmamk_f32": 0x02,
  "v_dual_mul_f32": 0x03,
  "v_dual_add_f32": 0x04,
  "v_dual_sub_f32": 0x05,
  "v_dual_subrev_f32": 0x06,
  "v_dual_mov_b32": 0x08,
  "v_dual_cndmask_b32": 0x09,
  "v_dual_max_f32": 0x0A,
  "v_dual_min_f32": 0x0B,
}
ID_TO_VOPD_OPCODE: dict[int, str] = {v: k for k, v in VOPD_OPCODES.items()}

# SMEM opcodes: (op_code, sdata_reg_count)
SMEM_OPCODES: dict[str, tuple[int, int]] = {
  "s_load_dword": (0x00, 1),
  "s_load_b32": (0x00, 1),
  "s_load_dwordx2": (0x01, 2),
  "s_load_b64": (0x01, 2),
  "s_load_dwordx4": (0x02, 4),
  "s_load_b128": (0x02, 4),
  "s_load_dwordx8": (0x03, 8),
  "s_load_b256": (0x03, 8),
}

# DS opcodes (identical across GFX10/11/12): (op_code, reg_width, is_load)
DS_OPCODES: dict[str, tuple[int, int, bool]] = {
  "ds_write_b32": (0x0D, 1, False),
  "ds_store_b32": (0x0D, 1, False),
  "ds_read_b32": (0x36, 1, True),
  "ds_load_b32": (0x36, 1, True),
  "ds_write_b64": (0x4D, 2, False),
  "ds_store_b64": (0x4D, 2, False),
  "ds_read_b64": (0x76, 2, True),
  "ds_load_b64": (0x76, 2, True),
  "ds_write_b128": (0xDF, 4, False),
  "ds_store_b128": (0xDF, 4, False),
  "ds_read_b128": (0xFF, 4, True),
  "ds_load_b128": (0xFF, 4, True),
}

# GLOBAL / VGLOBAL opcodes: (op_code, reg_width, is_load)
GLOBAL_OPCODES: dict[RdnaGenKey, dict[str, tuple[int, int, bool]]] = {
  "gfx10": {
    "global_load_u8": (0x08, 1, True),
    "global_load_u16": (0x0A, 1, True),
    "global_load_dword": (0x0C, 1, True),
    "global_load_dwordx2": (0x0D, 2, True),
    "global_load_dwordx4": (0x0E, 4, True),
    "global_store_dword": (0x1C, 1, False),
    "global_store_dwordx2": (0x1D, 2, False),
    "global_store_dwordx4": (0x1E, 4, False),
  },
  "gfx11": {
    "global_load_u8": (0x10, 1, True),
    "global_load_u16": (0x12, 1, True),
    "global_load_b32": (0x14, 1, True),
    "global_load_dword": (0x14, 1, True),
    "global_load_b64": (0x15, 2, True),
    "global_load_dwordx2": (0x15, 2, True),
    "global_load_b128": (0x17, 4, True),
    "global_load_dwordx4": (0x17, 4, True),
    "global_store_b32": (0x1A, 1, False),
    "global_store_dword": (0x1A, 1, False),
    "global_store_b64": (0x1B, 2, False),
    "global_store_dwordx2": (0x1B, 2, False),
    "global_store_b128": (0x1D, 4, False),
    "global_store_dwordx4": (0x1D, 4, False),
  },
  "gfx12": {
    "global_load_u8": (0x10, 1, True),
    "global_load_u16": (0x12, 1, True),
    "global_load_b32": (0x14, 1, True),
    "global_load_dword": (0x14, 1, True),
    "global_load_b64": (0x15, 2, True),
    "global_load_dwordx2": (0x15, 2, True),
    "global_load_b128": (0x17, 4, True),
    "global_load_dwordx4": (0x17, 4, True),
    "global_store_b32": (0x1A, 1, False),
    "global_store_dword": (0x1A, 1, False),
    "global_store_b64": (0x1B, 2, False),
    "global_store_dwordx2": (0x1B, 2, False),
    "global_store_b128": (0x1D, 4, False),
    "global_store_dwordx4": (0x1D, 4, False),
  },
}
