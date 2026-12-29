"""Hardware-Legal Linear GEMM & WMMA Matrix Core Dispatch Macros for AMD RDNA (`gfx1030` - `gfx1200`).

Synthesizes full 64-bit carry-propagating vector GEMM loops (`v_add_co_u32` + `v_add_co_ci_u32`
+ `v_fmac_f32`) with `s[0:1]` kernarg weight/bias pointer initialization and generation-dispatched
RDNA3/RDNA4 `v_wmma_f32_16x16x16_f16` Matrix Core tiles.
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
from ml_switcheroo.core.compiler.backends.rdna.wmma import expand_wmma_gemm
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


def _resolve_profile(metadata: typing.Mapping[str, AttributeValue] | None) -> GfxArchProfileSpec:
  """Resolve `GfxArchProfileSpec` from macro `metadata`, defaulting to `gfx1030`.

  Args:
      metadata: Optional attribute dictionary carrying `'gfx_arch'`.

  Returns:
      Target `GfxArchProfileSpec`.
  """
  return resolve_gfx_profile_from_metadata(metadata)


def _emit_vmcnt_zero(profile: GfxArchProfileSpec) -> RdnaInstruction:
  """Emit `s_waitcnt vmcnt(0)` on RDNA2/3 or `s_wait_loadcnt 0x0` on RDNA4.

  Args:
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Generation-legal VMEM load wait instruction.
  """
  if profile.use_split_waitcnt:
    return RdnaInstruction(opcode="s_wait_loadcnt", operands=[RdnaImmediate(value=0, is_hex=True)])
  return RdnaInstruction(opcode="s_waitcnt", modifiers=[RdnaModifier(name="vmcnt(0)")])


def _emit_kernarg_vptr_init(
  v_ptr: RdnaVGPR,
  s_pair_idx: int,
  kernarg_offset: int,
  profile: GfxArchProfileSpec,
) -> list[RdnaNode]:
  """Load a 64-bit device pointer from `s[0:1] + kernarg_offset` and initialize `v_ptr`.

  Args:
      v_ptr: Destination 64-bit `RdnaVGPR(count=2)` pair.
      s_pair_idx: Even SGPR base index (`s[s_pair_idx:s_pair_idx+1]`).
      kernarg_offset: Byte offset in `s[0:1]` kernarg segment.
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Instruction sequence loading and materializing the 64-bit vector pointer.
  """
  s_pair = RdnaSGPR(index=s_pair_idx, count=2)
  seq: list[RdnaNode] = [
    RdnaInstruction(
      opcode=profile.s_load_b64_op,
      operands=[s_pair, RdnaSGPR(index=0, count=2), RdnaImmediate(value=kernarg_offset, is_hex=True)],
    )
  ]
  seq.extend(emit_64bit_vptr_from_sgpr_base(v_ptr, s_pair, None))
  return seq


def expand_linear(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize an RDNA `Linear` GEMM loop with full 64-bit carry math or WMMA Matrix Core tiles.

  Dispatches to `expand_wmma_gemm` on `gfx1100`+ when `metadata['wmma']` or `metadata['tensor_core']`
  is enabled; otherwise emits a 64-bit carry-propagating `global_load_*` + `v_fmac_f32` loop.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the linear operation node.
      metadata: Configuration details (`in_features`, `out_features`, `bias`, `wmma`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes representing the compiled linear layer loop.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  if prof.wmma_generation > 0 and bool(meta.get("wmma") or meta.get("tensor_core")):
    return expand_wmma_gemm(allocator, node_id, meta, input_regs)

  v_acc_raw = allocator.get_register(node_id)
  v_acc = RdnaVGPR(index=v_acc_raw.index, count=1) if isinstance(v_acc_raw, RdnaVGPR) else RdnaVGPR(index=4, count=1)
  s_idx_raw = allocate_scalar_or_vgpr_temp(allocator)
  s_idx = RdnaSGPR(index=s_idx_raw.index, count=1) if isinstance(s_idx_raw, RdnaSGPR) else RdnaSGPR(index=6, count=1)
  v_i_raw = allocator.allocate_temp()
  v_val_i = RdnaVGPR(index=v_i_raw.index, count=1) if isinstance(v_i_raw, RdnaVGPR) else RdnaVGPR(index=5, count=1)
  v_w_raw = allocator.allocate_temp()
  v_val_w = RdnaVGPR(index=v_w_raw.index, count=1) if isinstance(v_w_raw, RdnaVGPR) else RdnaVGPR(index=6, count=1)
  v_ptr_i = allocate_64bit_vgpr_pair(allocator)
  v_ptr_w = allocate_64bit_vgpr_pair(allocator)

  clean_id = node_id.replace("-", "_")
  l_gemm = RdnaLabel(name=f"L_GEMM_{clean_id}")
  raw_limit = meta.get("in_features", meta.get("input_dims", 128))
  limit = max(1, int(raw_limit)) if isinstance(raw_limit, (int, float, str)) else 128
  raw_out = meta.get("out_features", 0)
  out_features = int(raw_out) if isinstance(raw_out, (int, float, str)) else 0

  nodes: list[RdnaNode] = [RdnaComment(text=f"BEGIN Linear ({node_id})")]
  if ("in_features" in meta or "input_dims" in meta) and ("runtime_comment" in meta or "num_elements" in meta):
    nodes.append(RdnaComment(text=f"[on-device shape] in_features={limit}, out_features={out_features}"))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]))

  if input_regs:
    nodes.extend(emit_64bit_vptr_init(v_ptr_i, input_regs[0]))
  else:
    nodes.extend(_emit_kernarg_vptr_init(v_ptr_i, 8, 0x0, prof))

  if len(input_regs) > 1:
    nodes.extend(emit_64bit_vptr_init(v_ptr_w, input_regs[1]))
  else:
    nodes.extend(_emit_kernarg_vptr_init(v_ptr_w, 10, 0x8, prof))

  nodes.append(RdnaInstruction(opcode="s_mov_b32", operands=[s_idx, RdnaImmediate(value=0)]))
  nodes.append(l_gemm)
  nodes.append(RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_i, v_ptr_i, RdnaModifier(name="off")]))
  nodes.append(RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_w, v_ptr_w, RdnaModifier(name="off")]))
  nodes.append(_emit_vmcnt_zero(prof))
  nodes.append(RdnaInstruction(opcode="v_fmac_f32", operands=[v_acc, v_val_i, v_val_w]))
  nodes.extend(emit_64bit_vptr_advance(v_ptr_i, 4))
  nodes.extend(emit_64bit_vptr_advance(v_ptr_w, 4))
  nodes.extend(
    [
      RdnaInstruction(opcode="s_add_i32", operands=[s_idx, s_idx, RdnaImmediate(value=1)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_idx, RdnaImmediate(value=limit)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_gemm.name)]),
    ]
  )

  if meta.get("bias"):
    nodes.append(RdnaComment(text="Add Bias"))
    v_bias_ptr = allocate_64bit_vgpr_pair(allocator)
    v_b_raw = allocator.allocate_temp()
    v_bias = RdnaVGPR(index=v_b_raw.index, count=1) if isinstance(v_b_raw, RdnaVGPR) else RdnaVGPR(index=7, count=1)
    if len(input_regs) > 2:
      nodes.extend(emit_64bit_vptr_init(v_bias_ptr, input_regs[2]))
    else:
      nodes.extend(_emit_kernarg_vptr_init(v_bias_ptr, 12, 0x10, prof))
    nodes.append(RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_bias, v_bias_ptr, RdnaModifier(name="off")]))
    nodes.append(_emit_vmcnt_zero(prof))
    nodes.append(RdnaInstruction(opcode="v_add_f32", operands=[v_acc, v_acc, v_bias]))

  nodes.append(RdnaComment(text=f"END Linear ({node_id})"))
  return nodes


def expand_generic_linalg(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for general linear-algebra decompositions on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata containing configuration details.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "LinAlg",
    node_id,
    reason="Dense linear-algebra decompositions (Cholesky/SVD/Solve) require rocSOLVER/rocBLAS multi-kernel calls.",
    hint="Dispatch through rocSOLVER or lower small fixed-size matrices into unrolled WMMA/v_fmac_f32 steps.",
  )
