"""Wave32 Matrix Core (`WMMA` v1 & v2) GEMM Tile Synthesis for AMD RDNA3 (`gfx1100`/`gfx1150`) & RDNA4 (`gfx1200`).

Synthesizes LDS-staged (`global_load_b128` -> `ds_store_b128` -> barrier -> `ds_load_b128`)
16x16x16 FP16->FP32 matrix multiply-accumulate loops matching hardware generation rules:

- RDNA3 / RDNA3.5 (`gfx1100`, `gfx1150`, WMMA v1): 8-VGPR `A`/`B` slices (`v[a:a+7]`, `v[b:b+7]`)
  and 8-VGPR `C`/`D` accumulators (`v[acc:acc+7]`), synchronized with `s_barrier`.
- RDNA4 (`gfx1200`, WMMA v2): packed 4-VGPR `A`/`B` slices (`v[a:a+3]`, `v[b:b+3]`) and 8-VGPR
  `C`/`D` accumulators (`v[acc:acc+7]`), synchronized with `s_barrier_signal -1` + `s_barrier_wait -1`.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import AttributeValue, Ok

from ml_switcheroo.core.compiler.backends.rdna.allocator import (
  RdnaMultiBankAllocator,
  allocate_64bit_vgpr_pair,
  allocate_aligned_vgpr_slice,
  allocate_scalar_or_vgpr_temp,
  emit_64bit_vptr_advance,
  emit_64bit_vptr_from_sgpr_base,
  emit_64bit_vptr_init,
)
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  GFX_ARCH_PROFILES,
  GfxArchProfileSpec,
  get_gfx_arch_profile,
)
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


def _emit_lds_barrier(profile: GfxArchProfileSpec) -> list[RdnaNode]:
  """Emit the generation-legal workgroup barrier (`s_barrier` on RDNA2/3, split barrier on RDNA4).

  Args:
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Workgroup synchronization `RdnaInstruction` sequence.
  """
  if profile.gfx_arch == "gfx1200":
    return [
      RdnaInstruction(opcode="s_barrier_signal", operands=[RdnaImmediate(value=-1)]),
      RdnaInstruction(opcode="s_barrier_wait", operands=[RdnaImmediate(value=-1)]),
    ]
  return [RdnaInstruction(opcode="s_barrier")]


def _emit_wmma_tiled_loop(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None,
  input_regs: typing.Sequence[RdnaReg],
  profile: GfxArchProfileSpec,
  ab_width: int,
) -> list[RdnaNode]:
  """Emit an LDS-staged `v_wmma_f32_16x16x16_f16` K-dimension loop with `ab_width`-VGPR `A`/`B` slices.

  Args:
      allocator: Register allocator managing aligned VGPR blocks, SGPRs, and LDS bytes.
      node_id: Unique identifier for the linear/GEMM node.
      metadata: Optional configuration dictionary (`in_features`, `k_dim`, `bias`).
      input_regs: Resolved incoming source register operands.
      profile: Target `GfxArchProfileSpec` (`gfx1100`, `gfx1150`, or `gfx1200`).
      ab_width: `A`/`B` operand VGPR slice width (`8` on RDNA3/3.5, `4` on RDNA4).

  Returns:
      List of RDNA CST nodes implementing the WMMA Matrix Core GEMM loop.
  """
  meta = metadata or {}
  raw_k = meta.get("in_features", meta.get("input_dims", meta.get("k_dim", 128)))
  k_limit = max(16, int(raw_k)) if isinstance(raw_k, (int, float, str)) else 128

  if isinstance(allocator, RdnaMultiBankAllocator):
    lds_a_off = allocator.allocate_lds_bytes(512, align=16)
    lds_b_off = allocator.allocate_lds_bytes(512, align=16)
  else:
    lds_a_off = 0
    lds_b_off = 512

  v_dst_raw = allocator.get_register(node_id)
  v_dst = RdnaVGPR(index=v_dst_raw.index, count=1) if isinstance(v_dst_raw, RdnaVGPR) else RdnaVGPR(index=4, count=1)
  v_acc = allocate_aligned_vgpr_slice(allocator, width=8)
  v_frag_a = allocate_aligned_vgpr_slice(allocator, width=ab_width)
  v_frag_b = allocate_aligned_vgpr_slice(allocator, width=ab_width)
  v_ptr_a = allocate_64bit_vgpr_pair(allocator)
  v_ptr_b = allocate_64bit_vgpr_pair(allocator)
  v_lds_raw = allocator.allocate_temp()
  v_lds_addr = RdnaVGPR(index=v_lds_raw.index, count=1) if isinstance(v_lds_raw, RdnaVGPR) else RdnaVGPR(index=6, count=1)
  s_k_raw = allocate_scalar_or_vgpr_temp(allocator)
  s_k = RdnaSGPR(index=s_k_raw.index, count=1) if isinstance(s_k_raw, RdnaSGPR) else RdnaSGPR(index=6, count=1)

  clean_id = node_id.replace("-", "_")
  lbl_wmma = RdnaLabel(name=f"L_WMMA_{clean_id}")
  a_lo4 = RdnaVGPR(index=v_frag_a.index, count=4)
  b_lo4 = RdnaVGPR(index=v_frag_b.index, count=4)

  nodes: list[RdnaNode] = [
    RdnaComment(text=f"BEGIN Linear ({node_id})"),
    RdnaComment(text=f"WMMA 16x16x16 f16->f32 Matrix Core Tile ({profile.gfx_arch}, AB={ab_width} VGPRs)"),
    *(
      RdnaInstruction(
        opcode="v_mov_b32",
        operands=[RdnaVGPR(index=v_acc.index + lane_off, count=1), RdnaImmediate(value=0)],
      )
      for lane_off in range(8)
    ),
  ]

  if input_regs:
    nodes.extend(emit_64bit_vptr_init(v_ptr_a, input_regs[0]))
  else:
    s_a = RdnaSGPR(index=6, count=2)
    nodes.append(
      RdnaInstruction(
        opcode=profile.s_load_b64_op,
        operands=[s_a, RdnaSGPR(index=0, count=2), RdnaImmediate(value=0x0, is_hex=True)],
      )
    )
    nodes.extend(emit_64bit_vptr_from_sgpr_base(v_ptr_a, s_a, RdnaVGPR(index=1)))

  if len(input_regs) > 1:
    nodes.extend(emit_64bit_vptr_init(v_ptr_b, input_regs[1]))
  else:
    s_b = RdnaSGPR(index=8, count=2)
    nodes.append(
      RdnaInstruction(
        opcode=profile.s_load_b64_op,
        operands=[s_b, RdnaSGPR(index=0, count=2), RdnaImmediate(value=0x8, is_hex=True)],
      )
    )
    nodes.extend(emit_64bit_vptr_from_sgpr_base(v_ptr_b, s_b, RdnaVGPR(index=1)))

  nodes.extend(
    [
      RdnaInstruction(opcode="v_lshlrev_b32", operands=[v_lds_addr, RdnaImmediate(value=4), RdnaVGPR(index=0)]),
      RdnaInstruction(opcode="s_mov_b32", operands=[s_k, RdnaImmediate(value=0)]),
      lbl_wmma,
      RdnaInstruction(opcode=profile.global_load_b128_op, operands=[a_lo4, v_ptr_a, RdnaModifier(name="off")]),
      RdnaInstruction(opcode=profile.global_load_b128_op, operands=[b_lo4, v_ptr_b, RdnaModifier(name="off")]),
      RdnaInstruction(
        opcode=profile.ds_store_b128_op,
        operands=[v_lds_addr, a_lo4],
        modifiers=[RdnaModifier(name=f"offset:{lds_a_off}")] if lds_a_off else [],
      ),
      RdnaInstruction(
        opcode=profile.ds_store_b128_op,
        operands=[v_lds_addr, b_lo4],
        modifiers=[RdnaModifier(name=f"offset:{lds_b_off}")] if lds_b_off else [],
      ),
    ]
  )
  nodes.extend(_emit_lds_barrier(profile))
  nodes.extend(
    [
      RdnaInstruction(
        opcode=profile.ds_load_b128_op,
        operands=[a_lo4, v_lds_addr],
        modifiers=[RdnaModifier(name=f"offset:{lds_a_off}")] if lds_a_off else [],
      ),
      RdnaInstruction(
        opcode=profile.ds_load_b128_op,
        operands=[b_lo4, v_lds_addr],
        modifiers=[RdnaModifier(name=f"offset:{lds_b_off}")] if lds_b_off else [],
      ),
    ]
  )
  if ab_width == 8:
    a_hi4 = RdnaVGPR(index=v_frag_a.index + 4, count=4)
    b_hi4 = RdnaVGPR(index=v_frag_b.index + 4, count=4)
    nodes.extend(
      [
        RdnaInstruction(
          opcode=profile.ds_load_b128_op,
          operands=[a_hi4, v_lds_addr],
          modifiers=[RdnaModifier(name=f"offset:{lds_a_off + 256}")],
        ),
        RdnaInstruction(
          opcode=profile.ds_load_b128_op,
          operands=[b_hi4, v_lds_addr],
          modifiers=[RdnaModifier(name=f"offset:{lds_b_off + 256}")],
        ),
      ]
    )

  nodes.append(
    RdnaInstruction(
      opcode="v_wmma_f32_16x16x16_f16",
      operands=[v_acc, v_frag_a, v_frag_b, v_acc],
    )
  )
  nodes.extend(_emit_lds_barrier(profile))
  nodes.extend(emit_64bit_vptr_advance(v_ptr_a, 32))
  nodes.extend(emit_64bit_vptr_advance(v_ptr_b, 32))
  nodes.extend(
    [
      RdnaInstruction(opcode="s_add_i32", operands=[s_k, s_k, RdnaImmediate(value=16)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_k, RdnaImmediate(value=k_limit)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=lbl_wmma.name)]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_dst, RdnaVGPR(index=v_acc.index, count=1)]),
      RdnaComment(text=f"END Linear ({node_id})"),
    ]
  )
  return nodes


def expand_wmma_rdna3_gemm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize an RDNA3 / RDNA3.5 (`gfx1100`, `gfx1150`) 8-VGPR `A`/`B` `v_wmma_f32_16x16x16_f16` GEMM loop.

  Args:
      allocator: Register allocator managing aligned VGPR slices, SGPRs, and LDS bytes.
      node_id: Unique identifier for the GEMM node.
      metadata: Optional configuration dictionary (`gfx_arch`, `in_features`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA3 CST nodes implementing the WMMA v1 Matrix Core loop.
  """
  prof = GFX_ARCH_PROFILES["gfx1100"]
  if metadata is not None and isinstance(metadata.get("gfx_arch"), str):
    res = get_gfx_arch_profile(str(metadata["gfx_arch"]))
    if isinstance(res, Ok) and res.value.wmma_generation == 1:
      prof = res.value
  return _emit_wmma_tiled_loop(allocator, node_id, metadata, input_regs, prof, ab_width=8)


def expand_wmma_rdna4_gemm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize an RDNA4 (`gfx1200`) packed 4-VGPR `A`/`B` `v_wmma_f32_16x16x16_f16` WMMA v2 GEMM loop.

  Args:
      allocator: Register allocator managing aligned VGPR slices, SGPRs, and LDS bytes.
      node_id: Unique identifier for the GEMM node.
      metadata: Optional configuration dictionary (`in_features`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA4 CST nodes implementing the WMMA v2 Matrix Core loop.
  """
  return _emit_wmma_tiled_loop(allocator, node_id, metadata, input_regs, GFX_ARCH_PROFILES["gfx1200"], ab_width=4)


def expand_wmma_gemm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Dispatch WMMA GEMM synthesis to RDNA4 WMMA v2 (`gfx1200`) or RDNA3 WMMA v1 (`gfx1100`/`gfx1150`).

  Args:
      allocator: Register allocator managing aligned VGPR slices, SGPRs, and LDS bytes.
      node_id: Unique identifier for the GEMM node.
      metadata: Optional configuration dictionary (`gfx_arch`, `in_features`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing the generation-matched WMMA loop.
  """
  if metadata is not None and str(metadata.get("gfx_arch", "")).strip().lower() == "gfx1200":
    return expand_wmma_rdna4_gemm(allocator, node_id, metadata, input_regs)
  return expand_wmma_rdna3_gemm(allocator, node_id, metadata, input_regs)
