"""Wave32 DPP + `v_permlane16_b32` Reduction & Normalization Macros for AMD RDNA (`gfx1030` - `gfx1200`).

Implements zero-LDS Wave32 cross-lane butterfly reductions (`emit_wave32_butterfly_sum`,
`emit_wave32_butterfly_max`) using 4 intra-row DPP shifts (`row_shr:1/2/4/8`) followed by
`v_permlane16_b32` half-wave exchange and `v_readfirstlane_b32` broadcast, powering
`Softmax`, `LayerNorm`, `RMSNorm`, `BatchNorm`, `Mean`, and `Sum`.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.rdna.allocator import (
  allocate_64bit_vgpr_pair,
  allocate_scalar_or_vgpr_temp,
  emit_64bit_vptr_advance,
  emit_64bit_vptr_from_sgpr_base,
  emit_64bit_vptr_init,
)
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  GfxArchProfileSpec,
  resolve_gfx_profile_from_metadata,
)
from ml_switcheroo.core.compiler.backends.rdna.misc import build_rdna_escape_hatch
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaModifier,
  RdnaNode,
  RdnaReg,
  RdnaSGPR,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol

_LOG2_E: float = 1.442695
_INV_WAVE32: float = 0.03125
_DPP_SHIFTS: tuple[int, ...] = (1, 2, 4, 8)


def _resolve_profile(metadata: typing.Mapping[str, AttributeValue] | None) -> GfxArchProfileSpec:
  """Resolve `GfxArchProfileSpec` from macro `metadata`, defaulting to `gfx1030`.

  Args:
      metadata: Optional attribute dictionary carrying `'gfx_arch'`.

  Returns:
      Target `GfxArchProfileSpec`.
  """
  return resolve_gfx_profile_from_metadata(metadata)


def _as_vgpr(reg: RdnaReg) -> RdnaVGPR:
  """Normalize `reg` into a single-dword `RdnaVGPR`.

  Args:
      reg: Candidate `RdnaReg` operand.

  Returns:
      Single-dword `RdnaVGPR`.
  """
  if isinstance(reg, RdnaVGPR):
    return RdnaVGPR(index=reg.index, count=1)
  return RdnaVGPR(index=4, count=1)


def _as_sgpr(reg: RdnaReg, fallback_index: int = 6) -> RdnaSGPR:
  """Normalize `reg` into a single-dword `RdnaSGPR`.

  Args:
      reg: Candidate `RdnaReg` operand.
      fallback_index: Fallback SGPR index if `reg` is not an `RdnaSGPR`.

  Returns:
      Single-dword `RdnaSGPR`.
  """
  if isinstance(reg, RdnaSGPR):
    return RdnaSGPR(index=reg.index, count=1)
  return RdnaSGPR(index=fallback_index, count=1)


def _dpp_row_shr_mods(shift: int) -> list[RdnaModifier]:
  """Build canonical AMDGPU DPP16 `row_shr:<shift>` trailing modifiers.

  Args:
      shift: Intra-row right shift distance (`1`, `2`, `4`, or `8`).

  Returns:
      List of four `RdnaModifier` nodes (`row_shr`, `row_mask`, `bank_mask`, `bound_ctrl`).
  """
  return [
    RdnaModifier(name=f"row_shr:{shift}"),
    RdnaModifier(name="row_mask:0xf"),
    RdnaModifier(name="bank_mask:0xf"),
    RdnaModifier(name="bound_ctrl:1"),
  ]


def emit_wave32_butterfly_sum(
  v_acc: RdnaVGPR,
  v_peer: RdnaVGPR,
  s_bcast: RdnaSGPR,
) -> list[RdnaNode]:
  """Emit a complete Wave32 float32 sum reduction broadcasting the 32-lane total to `v_acc`.

  Executes 4 DPP `row_shr` steps (`1, 2, 4, 8`) so lane 15 and lane 31 hold the two 16-lane
  half-wave sums, swaps half-waves via `v_permlane16_b32`, sums in lane 0/15, and broadcasts
  across all active Wave32 lanes via `v_readfirstlane_b32` + `v_mov_b32`.

  Args:
      v_acc: Source/destination `RdnaVGPR` holding per-lane input and receiving the Wave32 sum.
      v_peer: Scratch `RdnaVGPR` for `v_permlane16_b32` exchange.
      s_bcast: Scratch `RdnaSGPR` for `v_readfirstlane_b32` uniform broadcast.

  Returns:
      Wave32 DPP + `v_permlane16_b32` sum-reduction `RdnaNode` list.
  """
  nodes: list[RdnaNode] = [
    RdnaInstruction(
      opcode="v_add_f32_dpp",
      operands=[v_acc, v_acc, v_acc],
      modifiers=_dpp_row_shr_mods(sh),
    )
    for sh in _DPP_SHIFTS
  ]
  nodes.extend(
    [
      RdnaInstruction(
        opcode="v_permlane16_b32",
        operands=[v_peer, v_acc, RdnaImmediate(value=0), RdnaImmediate(value=0)],
      ),
      RdnaInstruction(opcode="v_add_f32", operands=[v_acc, v_acc, v_peer]),
      RdnaInstruction(opcode="v_readfirstlane_b32", operands=[s_bcast, v_acc]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, s_bcast]),
    ]
  )
  return nodes


def emit_wave32_butterfly_max(
  v_max: RdnaVGPR,
  v_peer: RdnaVGPR,
  s_bcast: RdnaSGPR,
  profile: GfxArchProfileSpec,
) -> list[RdnaNode]:
  """Emit a complete Wave32 float32 max reduction broadcasting the 32-lane maximum to `v_max`.

  Args:
      v_max: Source/destination `RdnaVGPR` holding per-lane input and receiving the Wave32 max.
      v_peer: Scratch `RdnaVGPR` for `v_permlane16_b32` exchange.
      s_bcast: Scratch `RdnaSGPR` for `v_readfirstlane_b32` uniform broadcast.
      profile: Target `GfxArchProfileSpec` selecting `v_max_f32_dpp` vs `v_max_num_f32_dpp`.

  Returns:
      Wave32 DPP + `v_permlane16_b32` max-reduction `RdnaNode` list.
  """
  dpp_max_op = "v_max_num_f32_dpp" if profile.gfx_arch == "gfx1200" else "v_max_f32_dpp"
  nodes: list[RdnaNode] = [
    RdnaInstruction(
      opcode=dpp_max_op,
      operands=[v_max, v_max, v_max],
      modifiers=_dpp_row_shr_mods(sh),
    )
    for sh in _DPP_SHIFTS
  ]
  nodes.extend(
    [
      RdnaInstruction(
        opcode="v_permlane16_b32",
        operands=[v_peer, v_max, RdnaImmediate(value=0), RdnaImmediate(value=0)],
      ),
      RdnaInstruction(opcode=profile.v_max_f32_op, operands=[v_max, v_max, v_peer]),
      RdnaInstruction(opcode="v_readfirstlane_b32", operands=[s_bcast, v_max]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_max, s_bcast]),
    ]
  )
  return nodes


def expand_softmax(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize numerically stable Wave32 `Softmax` via two DPP reductions (max and sum-exp).

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing Wave32 `Softmax`.
  """
  prof = _resolve_profile(metadata)
  v_dst = _as_vgpr(allocator.get_register(node_id))
  v_x = _as_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  v_max = _as_vgpr(allocator.allocate_temp())
  v_sum = _as_vgpr(allocator.allocate_temp())
  v_peer = _as_vgpr(allocator.allocate_temp())
  s_bcast = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator))

  nodes: list[RdnaNode] = [
    RdnaComment(text=f"BEGIN Softmax ({node_id})"),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_max, v_x]),
  ]
  nodes.extend(emit_wave32_butterfly_max(v_max, v_peer, s_bcast, prof))
  nodes.extend(
    [
      RdnaInstruction(opcode="v_sub_f32", operands=[v_dst, v_x, v_max]),
      RdnaInstruction(opcode="v_mul_f32", operands=[v_dst, RdnaImmediate(value=_LOG2_E), v_dst]),
      RdnaInstruction(opcode="v_exp_f32", operands=[v_dst, v_dst]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_sum, v_dst]),
    ]
  )
  nodes.extend(emit_wave32_butterfly_sum(v_sum, v_peer, s_bcast))
  nodes.extend(
    [
      RdnaInstruction(opcode="v_rcp_f32", operands=[v_sum, v_sum]),
      RdnaInstruction(opcode="v_mul_f32", operands=[v_dst, v_dst, v_sum]),
      RdnaComment(text=f"END Softmax ({node_id})"),
    ]
  )
  return nodes


def _emit_lane_value_from_input(
  v_out: RdnaVGPR,
  input_regs: typing.Sequence[RdnaReg],
  allocator: RegisterAllocatorProtocol[RdnaReg],
  profile: GfxArchProfileSpec,
) -> list[RdnaNode]:
  """Load or copy a float32 element into `v_out` from either a 64-bit pointer pair or scalar `RdnaVGPR`.

  Args:
      v_out: Destination 32-bit `RdnaVGPR`.
      input_regs: Incoming operand registers.
      allocator: Register allocator.
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Instruction sequence populating `v_out`.
  """
  if input_regs and isinstance(input_regs[0], RdnaVGPR) and input_regs[0].count >= 2:
    v_ptr = allocate_64bit_vgpr_pair(allocator)
    seq = emit_64bit_vptr_init(v_ptr, input_regs[0])
    seq.append(RdnaInstruction(opcode=profile.global_load_b32_op, operands=[v_out, v_ptr, RdnaModifier(name="off")]))
    return seq
  v_src = _as_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  return [RdnaInstruction(opcode="v_mov_b32", operands=[v_out, v_src])]


def expand_layernorm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `LayerNorm` (`(x - mean) * rsqrt(var + eps)`) via two DPP sum reductions.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`eps`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing Wave32 `LayerNorm`.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_eps = meta.get("eps", meta.get("epsilon", 1e-5))
  eps = float(raw_eps) if isinstance(raw_eps, (int, float, str)) else 1e-5

  v_dst = _as_vgpr(allocator.get_register(node_id))
  v_x = _as_vgpr(allocator.allocate_temp())
  v_mean = _as_vgpr(allocator.allocate_temp())
  v_var = _as_vgpr(allocator.allocate_temp())
  v_peer = _as_vgpr(allocator.allocate_temp())
  s_bcast = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator))

  nodes: list[RdnaNode] = [RdnaComment(text=f"BEGIN LayerNorm ({node_id})")]
  nodes.extend(_emit_lane_value_from_input(v_x, input_regs, allocator, prof))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_mean, v_x]))
  nodes.extend(emit_wave32_butterfly_sum(v_mean, v_peer, s_bcast))
  nodes.extend(
    [
      RdnaInstruction(opcode="v_mul_f32", operands=[v_mean, RdnaImmediate(value=_INV_WAVE32), v_mean]),
      RdnaInstruction(opcode="v_sub_f32", operands=[v_dst, v_x, v_mean]),
      RdnaInstruction(opcode="v_mul_f32", operands=[v_var, v_dst, v_dst]),
    ]
  )
  nodes.extend(emit_wave32_butterfly_sum(v_var, v_peer, s_bcast))
  nodes.extend(
    [
      RdnaInstruction(opcode="v_mul_f32", operands=[v_var, RdnaImmediate(value=_INV_WAVE32), v_var]),
      RdnaInstruction(opcode="v_add_f32", operands=[v_var, RdnaImmediate(value=eps), v_var]),
      RdnaInstruction(opcode="v_rsq_f32", operands=[v_var, v_var]),
      RdnaInstruction(opcode="v_mul_f32", operands=[v_dst, v_dst, v_var]),
      RdnaComment(text=f"END LayerNorm ({node_id})"),
    ]
  )
  return nodes


def expand_rmsnorm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `RMSNorm` (`x * rsqrt(mean(x^2) + eps)`) via DPP butterfly sum and `v_rsq_f32`.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`eps`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing Wave32 `RMSNorm`.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_eps = meta.get("eps", meta.get("epsilon", 1e-6))
  eps = float(raw_eps) if isinstance(raw_eps, (int, float, str)) else 1e-6

  v_dst = _as_vgpr(allocator.get_register(node_id))
  v_x = _as_vgpr(allocator.allocate_temp())
  v_ms = _as_vgpr(allocator.allocate_temp())
  v_peer = _as_vgpr(allocator.allocate_temp())
  s_bcast = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator))

  nodes: list[RdnaNode] = [RdnaComment(text=f"BEGIN RMSNorm ({node_id})")]
  nodes.extend(_emit_lane_value_from_input(v_x, input_regs, allocator, prof))
  nodes.append(RdnaInstruction(opcode="v_mul_f32", operands=[v_ms, v_x, v_x]))
  nodes.extend(emit_wave32_butterfly_sum(v_ms, v_peer, s_bcast))
  nodes.extend(
    [
      RdnaInstruction(opcode="v_mul_f32", operands=[v_ms, RdnaImmediate(value=_INV_WAVE32), v_ms]),
      RdnaInstruction(opcode="v_add_f32", operands=[v_ms, RdnaImmediate(value=eps), v_ms]),
      RdnaInstruction(opcode="v_rsq_f32", operands=[v_ms, v_ms]),
      RdnaInstruction(opcode="v_mul_f32", operands=[v_dst, v_x, v_ms]),
      RdnaComment(text=f"END RMSNorm ({node_id})"),
    ]
  )
  return nodes


def expand_batchnorm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize inference `BatchNorm` (`(x - mean) * (gamma * rsqrt(var + eps)) + beta`).

  Loads `mean`, `var`, `gamma`, and `beta` from incoming registers when wired as graph edges,
  or from auxiliary `s[0:1]` kernarg buffer pointers otherwise.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`eps`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `BatchNorm`.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_eps = meta.get("eps", meta.get("epsilon", 1e-5))
  eps = float(raw_eps) if isinstance(raw_eps, (int, float, str)) else 1e-5

  v_dst = _as_vgpr(allocator.get_register(node_id))
  v_x = _as_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  v_mean = _as_vgpr(input_regs[1] if len(input_regs) > 1 else allocator.allocate_temp())
  v_var = _as_vgpr(input_regs[2] if len(input_regs) > 2 else allocator.allocate_temp())
  v_gamma = _as_vgpr(input_regs[3] if len(input_regs) > 3 else allocator.allocate_temp())
  v_beta = _as_vgpr(input_regs[4] if len(input_regs) > 4 else allocator.allocate_temp())
  v_tmp = _as_vgpr(allocator.allocate_temp())

  nodes: list[RdnaNode] = [RdnaComment(text=f"BEGIN BatchNorm ({node_id})")]
  if len(input_regs) <= 1:
    s_kern = RdnaSGPR(index=0, count=2)
    s_stat = RdnaSGPR(index=12, count=2)
    v_off = RdnaVGPR(index=1, count=1)
    for slot_idx, target_v in enumerate((v_mean, v_var, v_gamma, v_beta), start=1):
      nodes.append(
        RdnaInstruction(
          opcode=prof.s_load_b64_op,
          operands=[s_stat, s_kern, RdnaImmediate(value=0x20 + slot_idx * 8, is_hex=True)],
        )
      )
      nodes.append(RdnaInstruction(opcode=prof.global_load_b32_op, operands=[target_v, v_off, s_stat]))

  nodes.extend(
    [
      RdnaInstruction(opcode="v_add_f32", operands=[v_tmp, RdnaImmediate(value=eps), v_var]),
      RdnaInstruction(opcode="v_rsq_f32", operands=[v_tmp, v_tmp]),
      RdnaInstruction(opcode="v_mul_f32", operands=[v_tmp, v_gamma, v_tmp]),
      RdnaInstruction(opcode="v_sub_f32", operands=[v_dst, v_x, v_mean]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_beta, v_beta]),
      RdnaInstruction(opcode="v_fmac_f32", operands=[v_beta, v_dst, v_tmp]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_dst, v_beta]),
      RdnaComment(text=f"END BatchNorm ({node_id})"),
    ]
  )
  return nodes


def _emit_64bit_reduction_loop(
  kind: str,
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None,
  input_regs: typing.Sequence[RdnaReg],
  scale_by_count: bool,
) -> list[RdnaNode]:
  """Synthesize a 64-bit carry-propagating element loop + Wave32 DPP butterfly sum (`Sum` or `Mean`).

  Args:
      kind: Macro label (`'Sum'` or `'Mean'`).
      allocator: Register allocator managing VGPRs, 64-bit pairs, and SGPRs.
      node_id: Unique identifier for the reduction node.
      metadata: Optional metadata dictionary (`num_elements`, `in_features`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.
      scale_by_count: Whether to divide by `limit * 32` (`True` for `Mean`, `False` for `Sum`).

  Returns:
      List of RDNA CST nodes implementing the reduction kernel.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_lim = meta.get("num_elements", meta.get("in_features", 128))
  limit = max(1, int(raw_lim)) if isinstance(raw_lim, (int, float, str)) else 128

  v_acc = _as_vgpr(allocator.get_register(node_id))
  v_elem = _as_vgpr(allocator.allocate_temp())
  v_peer = _as_vgpr(allocator.allocate_temp())
  v_ptr = allocate_64bit_vgpr_pair(allocator)
  s_idx = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), fallback_index=6)
  s_bcast = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), fallback_index=7)

  clean_id = node_id.replace("-", "_")
  loop_lbl = RdnaLabel(name=f"L_{kind.upper()}_{clean_id}")

  nodes: list[RdnaNode] = [
    RdnaComment(text=f"BEGIN {kind} ({node_id})"),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]),
    RdnaInstruction(opcode="s_mov_b32", operands=[s_idx, RdnaImmediate(value=0)]),
  ]
  if input_regs:
    nodes.extend(emit_64bit_vptr_init(v_ptr, input_regs[0]))
  else:
    s_base = RdnaSGPR(index=6, count=2)
    nodes.append(
      RdnaInstruction(
        opcode=prof.s_load_b64_op,
        operands=[s_base, RdnaSGPR(index=0, count=2), RdnaImmediate(value=0x0, is_hex=True)],
      )
    )
    nodes.extend(emit_64bit_vptr_from_sgpr_base(v_ptr, s_base, RdnaVGPR(index=1)))

  nodes.append(loop_lbl)
  nodes.append(RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_elem, v_ptr, RdnaModifier(name="off")]))
  if not prof.use_split_waitcnt:
    nodes.append(RdnaInstruction(opcode="s_waitcnt", modifiers=[RdnaModifier(name="vmcnt(0)")]))
  else:
    nodes.append(RdnaInstruction(opcode="s_wait_loadcnt", operands=[RdnaImmediate(value=0, is_hex=True)]))
  nodes.append(RdnaInstruction(opcode="v_add_f32", operands=[v_acc, v_acc, v_elem]))
  nodes.extend(emit_64bit_vptr_advance(v_ptr, 4))
  nodes.extend(
    [
      RdnaInstruction(opcode="s_add_i32", operands=[s_idx, s_idx, RdnaImmediate(value=1)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_idx, RdnaImmediate(value=limit)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=loop_lbl.name)]),
    ]
  )
  nodes.extend(emit_wave32_butterfly_sum(v_acc, v_peer, s_bcast))
  if scale_by_count:
    inv_total = 1.0 / float(limit * prof.wave_size)
    nodes.append(RdnaInstruction(opcode="v_mul_f32", operands=[v_acc, RdnaImmediate(value=inv_total), v_acc]))
  nodes.append(RdnaComment(text=f"END {kind} ({node_id})"))
  return nodes


def expand_mean(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `Mean` via 64-bit carry-propagating element accumulation + DPP butterfly sum.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`num_elements`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `Mean`.
  """
  return _emit_64bit_reduction_loop("Mean", allocator, node_id, metadata, input_regs, scale_by_count=True)


def expand_sum(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `Sum` via 64-bit carry-propagating element accumulation + DPP butterfly sum.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`num_elements`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `Sum`.
  """
  return _emit_64bit_reduction_loop("Sum", allocator, node_id, metadata, input_regs, scale_by_count=False)


def expand_generic_norm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for generic multi-group Normalization blocks on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "Norm",
    node_id,
    reason="Group/Instance normalization requires workgroup-wide LDS mean/variance reductions across channels.",
    hint="Stage partial sums into LDS (ds_write_b32 + s_barrier) and normalize with v_rsq_f32.",
  )


def expand_generic_reduction(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for arbitrary multi-axis reductions on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "Reduction",
    node_id,
    reason="Arbitrary N-D axis reduction requires multi-wave LDS reduction trees and host axis stride descriptors.",
    hint="Use row_shr DPP modifiers for Wave32 reduction or lower known 1D reductions via Mean / Sum.",
  )
