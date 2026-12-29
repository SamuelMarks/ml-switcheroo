"""Multi-Architecture Tensor Core & TMA/TMEM GEMM Synthesis (`sm_80`, `sm_89`, `sm_90`, `sm_100`).

Synthesizes hardware-specific Tensor Core matrix-multiplication tiles:
- Ampere / Ada (`sm_80`, `sm_89`): Async `LDGSTS.E.BYPASS.128` + `DEPBAR.LE` + `LDSM.16.M88.4` + `HMMA.16816.F32`.
- Hopper (`sm_90`): `UTMALDG.2D` TMA descriptor DMA + `MBARRIER` + `WARPGROUP.ARRIVE` + `WGMMA.MMA_ASYNC` + `UTMASTG.2D`.
- Blackwell (`sm_100`): `UTMALDG.2D` + 5th-gen `UTCMMA` into Tensor Memory (`TMEM0`) + `LDTM.32DP32BIT` + `FENCE.VIEW.ASYNC.T`.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import (
  allocate_64bit_gpr_pair,
  as_addr64_reg,
  emit_64bit_ptr_advance,
  emit_64bit_ptr_init,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol


def _int_meta(metadata: typing.Mapping[str, AttributeValue], key: str, default: int) -> int:
  """Extract an integer attribute from `metadata` with fallback `default`.

  Args:
      metadata: Layer attribute mapping.
      key: Attribute key name.
      default: Fallback integer value.

  Returns:
      Parsed integer value.
  """
  val = metadata.get(key, default)
  return int(val) if isinstance(val, (int, float, str)) else default


def expand_hmma_gemm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Synthesize an Ampere / Ada (`sm_80` / `sm_89`) `HMMA.16816.F32` tiled Tensor Core GEMM loop.

  Uses async global-to-shared `LDGSTS.E.BYPASS.128`, `DEPBAR.LE`, `BAR.SYNC`, warp matrix load
  `LDSM.16.M88.4`, and `HMMA.16816.F32` Tensor Core accumulation over `K` in steps of `16`.

  Args:
      allocator: Active register allocator.
      node_id: Logical operation node identifier.
      metadata: Layer metadata (`in_features`, `out_features`).
      input_regs: Optional incoming source registers `(a_ptr, b_ptr)`.

  Returns:
      Synthesized `NvidiaSassNode` sequence for the `HMMA.16816.F32` GEMM tile.
  """
  r_acc = allocator.get_register(node_id)
  r_k = allocator.allocate_temp()
  r_smem_a = allocator.allocate_temp()
  r_smem_b = allocator.allocate_temp()
  r_frag_a = allocator.allocate_temp()
  r_frag_b = allocator.allocate_temp()
  r_ptr_a_lo, r_ptr_a_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_b_lo, r_ptr_b_hi = allocate_64bit_gpr_pair(allocator)

  base_a = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  base_b = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")

  k_dim = _int_meta(metadata, "in_features", _int_meta(metadata, "input_dims", 128))
  k_tiles = max(1, (k_dim + 15) // 16)
  loop_name = f"L_HMMA_{node_id}"
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")
  pt = NvidiaSassRegister(name="PT")

  nodes: list[NvidiaSassNode] = [
    NvidiaSassComment(text=f"BEGIN Linear ({node_id})"),
    NvidiaSassComment(text=f"[tensor-core sm_80] HMMA.16816.F32 k_dim={k_dim}, k_tiles={k_tiles}"),
    NvidiaSassInstruction(opcode="MOV", operands=[r_acc, rz]),
    NvidiaSassInstruction(opcode="MOV", operands=[r_k, rz]),
    NvidiaSassInstruction(opcode="MOV", operands=[r_smem_a, NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(opcode="MOV", operands=[r_smem_b, NvidiaSassImmediate(value=0x200, is_hex=True)]),
  ]
  nodes.extend(emit_64bit_ptr_init(r_ptr_a_lo, r_ptr_a_hi, base_a))
  nodes.extend(emit_64bit_ptr_init(r_ptr_b_lo, r_ptr_b_hi, base_b))

  nodes.append(NvidiaSassLabel(name=loop_name))
  nodes.append(
    NvidiaSassInstruction(
      opcode="LDGSTS.E.BYPASS.128",
      operands=[NvidiaSassMemory(base=r_smem_a), NvidiaSassMemory(base=as_addr64_reg(r_ptr_a_lo))],
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="LDGSTS.E.BYPASS.128",
      operands=[NvidiaSassMemory(base=r_smem_b), NvidiaSassMemory(base=as_addr64_reg(r_ptr_b_lo))],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="DEPBAR.LE", operands=[NvidiaSassImmediate(value=0x0, is_hex=True)]))
  nodes.append(NvidiaSassInstruction(opcode="BAR.SYNC", operands=[NvidiaSassImmediate(value=0x0, is_hex=True)]))
  nodes.append(NvidiaSassInstruction(opcode="LDSM.16.M88.4", operands=[r_frag_a, NvidiaSassMemory(base=r_smem_a)]))
  nodes.append(NvidiaSassInstruction(opcode="LDSM.16.M88.4", operands=[r_frag_b, NvidiaSassMemory(base=r_smem_b)]))
  nodes.append(NvidiaSassInstruction(opcode="HMMA.16816.F32", operands=[r_acc, r_frag_a, r_frag_b, r_acc]))
  nodes.append(NvidiaSassInstruction(opcode="BAR.SYNC", operands=[NvidiaSassImmediate(value=0x0, is_hex=True)]))
  nodes.extend(emit_64bit_ptr_advance(r_ptr_a_lo, r_ptr_a_hi, 32))
  nodes.extend(emit_64bit_ptr_advance(r_ptr_b_lo, r_ptr_b_hi, 32))
  nodes.append(NvidiaSassInstruction(opcode="IADD3", operands=[r_k, r_k, NvidiaSassImmediate(value=16), rz]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[p_dest, pt, r_k, NvidiaSassImmediate(value=k_dim), pt],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=loop_name)], predicate=p_guard))
  nodes.append(NvidiaSassComment(text=f"END Linear ({node_id})"))
  return nodes


def expand_wgmma_gemm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Synthesize a Hopper (`sm_90`) `UTMALDG.2D` + `WGMMA.MMA_ASYNC` warpgroup Tensor Core GEMM loop.

  Loads TMA descriptors via `ULDC.64` from `c[0x0][0x210+]`, transfers tiles asynchronously into
  shared memory via `UTMALDG.2D` synchronized by `MBARRIER`, issues `WGMMA.MMA_ASYNC`, waits via
  `WARPGROUP.DEPBAR.LE`, and commits shared-memory fences via `FENCE.VIEW.ASYNC.S`.

  Args:
      allocator: Active register allocator.
      node_id: Logical operation node identifier.
      metadata: Layer metadata (`in_features`, `out_features`).
      input_regs: Optional incoming source registers.

  Returns:
      Synthesized `NvidiaSassNode` sequence for Hopper `WGMMA` + `TMA`.
  """
  _ = input_regs
  r_acc = allocator.get_register(node_id)
  r_k = allocator.allocate_temp()
  r_mbar = allocator.allocate_temp()
  ur_desc_a = NvidiaSassRegister(name="UR4")
  ur_desc_b = NvidiaSassRegister(name="UR6")
  ur_smem_a = NvidiaSassRegister(name="UR8")
  ur_smem_b = NvidiaSassRegister(name="UR10")
  ur_coord_k = NvidiaSassRegister(name="UR12")
  ur_coord_m = NvidiaSassRegister(name="UR13")

  k_dim = _int_meta(metadata, "in_features", _int_meta(metadata, "input_dims", 128))
  loop_name = f"L_WGMMA_{node_id}"
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  p_scale = NvidiaSassPredicate(name="PT", is_guard=False)
  rz = NvidiaSassRegister(name="RZ")
  pt = NvidiaSassRegister(name="PT")

  return [
    NvidiaSassComment(text=f"BEGIN Linear ({node_id})"),
    NvidiaSassComment(text=f"[tensor-core sm_90] UTMALDG.2D + WGMMA.MMA_ASYNC k_dim={k_dim}"),
    NvidiaSassInstruction(opcode="MOV", operands=[r_acc, rz]),
    NvidiaSassInstruction(opcode="MOV", operands=[r_k, rz]),
    NvidiaSassInstruction(opcode="MOV", operands=[r_mbar, NvidiaSassImmediate(value=0x800, is_hex=True)]),
    NvidiaSassInstruction(opcode="ULDC.64", operands=[ur_desc_a, NvidiaSassMemory(base="c[0x0]", offset=0x210)]),
    NvidiaSassInstruction(opcode="ULDC.64", operands=[ur_desc_b, NvidiaSassMemory(base="c[0x0]", offset=0x218)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_smem_a, NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_smem_b, NvidiaSassImmediate(value=0x400, is_hex=True)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_coord_k, NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_coord_m, NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(
      opcode="MBARRIER.INIT",
      operands=[NvidiaSassMemory(base=r_mbar), NvidiaSassImmediate(value=128)],
    ),
    NvidiaSassLabel(name=loop_name),
    NvidiaSassInstruction(
      opcode="UTMALDG.2D",
      operands=[NvidiaSassMemory(base=ur_smem_a), NvidiaSassMemory(base=ur_desc_a), ur_coord_k, ur_coord_m],
    ),
    NvidiaSassInstruction(
      opcode="UTMALDG.2D",
      operands=[NvidiaSassMemory(base=ur_smem_b), NvidiaSassMemory(base=ur_desc_b), ur_coord_k, ur_coord_m],
    ),
    NvidiaSassInstruction(opcode="MBARRIER.ARRIVE_DROP", operands=[NvidiaSassMemory(base=r_mbar)]),
    NvidiaSassInstruction(opcode="MBARRIER.TEST_WAIT", operands=[p_dest, NvidiaSassMemory(base=r_mbar)]),
    NvidiaSassInstruction(opcode="FENCE.VIEW.ASYNC.S", operands=[]),
    NvidiaSassInstruction(opcode="WARPGROUP.ARRIVE", operands=[]),
    NvidiaSassInstruction(
      opcode="WGMMA.MMA_ASYNC.SYNC.ALIGN.M64N64K16.F32.F16.F16",
      operands=[r_acc, ur_smem_a, ur_smem_b, p_scale],
    ),
    NvidiaSassInstruction(opcode="WARPGROUP.DEPBAR.LE", operands=[NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(opcode="IADD3", operands=[r_k, r_k, NvidiaSassImmediate(value=16), rz]),
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[p_dest, pt, r_k, NvidiaSassImmediate(value=k_dim), pt],
    ),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=loop_name)], predicate=p_guard),
    NvidiaSassComment(text=f"END Linear ({node_id})"),
  ]


def expand_utcmma_gemm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Synthesize a Blackwell (`sm_100`) `UTMALDG.2D` + `UTCMMA` + Tensor Memory (`TMEM`) `LDTM` GEMM loop.

  Issues 5th-generation uniform Tensor Core `UTCMMA` asynchronously into dedicated Tensor Memory
  column `TMEM0` (eliminating accumulator GPR pressure inside the K-loop) and materializes the
  epilogue tile into thread GPRs via `LDTM.32DP32BIT`.

  Args:
      allocator: Active register allocator.
      node_id: Logical operation node identifier.
      metadata: Layer metadata (`in_features`, `out_features`).
      input_regs: Optional incoming source registers.

  Returns:
      Synthesized `NvidiaSassNode` sequence for Blackwell `UTCMMA` + `TMEM`.
  """
  _ = input_regs
  r_acc = allocator.get_register(node_id)
  r_k = allocator.allocate_temp()
  r_mbar = allocator.allocate_temp()
  tmem_col = NvidiaSassRegister(name="TMEM0")
  ur_desc_a = NvidiaSassRegister(name="UR4")
  ur_desc_b = NvidiaSassRegister(name="UR6")
  ur_smem_a = NvidiaSassRegister(name="UR8")
  ur_smem_b = NvidiaSassRegister(name="UR10")
  ur_coord_k = NvidiaSassRegister(name="UR12")
  ur_coord_m = NvidiaSassRegister(name="UR13")

  k_dim = _int_meta(metadata, "in_features", _int_meta(metadata, "input_dims", 128))
  loop_name = f"L_UTCMMA_{node_id}"
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  p_acc = NvidiaSassPredicate(name="PT", is_guard=False)
  rz = NvidiaSassRegister(name="RZ")
  pt = NvidiaSassRegister(name="PT")

  return [
    NvidiaSassComment(text=f"BEGIN Linear ({node_id})"),
    NvidiaSassComment(text=f"[tensor-core sm_100] UTMALDG.2D + UTCMMA + TMEM LDTM k_dim={k_dim}"),
    NvidiaSassInstruction(opcode="MOV", operands=[r_k, rz]),
    NvidiaSassInstruction(opcode="MOV", operands=[r_mbar, NvidiaSassImmediate(value=0x800, is_hex=True)]),
    NvidiaSassInstruction(opcode="ULDC.64", operands=[ur_desc_a, NvidiaSassMemory(base="c[0x0]", offset=0x380)]),
    NvidiaSassInstruction(opcode="ULDC.64", operands=[ur_desc_b, NvidiaSassMemory(base="c[0x0]", offset=0x388)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_smem_a, NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_smem_b, NvidiaSassImmediate(value=0x400, is_hex=True)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_coord_k, NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(opcode="UMOV", operands=[ur_coord_m, NvidiaSassImmediate(value=0x0, is_hex=True)]),
    NvidiaSassInstruction(
      opcode="MBARRIER.INIT",
      operands=[NvidiaSassMemory(base=r_mbar), NvidiaSassImmediate(value=128)],
    ),
    NvidiaSassLabel(name=loop_name),
    NvidiaSassInstruction(
      opcode="UTMALDG.2D",
      operands=[NvidiaSassMemory(base=ur_smem_a), NvidiaSassMemory(base=ur_desc_a), ur_coord_k, ur_coord_m],
    ),
    NvidiaSassInstruction(
      opcode="UTMALDG.2D",
      operands=[NvidiaSassMemory(base=ur_smem_b), NvidiaSassMemory(base=ur_desc_b), ur_coord_k, ur_coord_m],
    ),
    NvidiaSassInstruction(opcode="MBARRIER.ARRIVE_DROP", operands=[NvidiaSassMemory(base=r_mbar)]),
    NvidiaSassInstruction(opcode="MBARRIER.TEST_WAIT", operands=[p_dest, NvidiaSassMemory(base=r_mbar)]),
    NvidiaSassInstruction(
      opcode="UTCMMA.M64N128K16.F32.F16",
      operands=[tmem_col, ur_smem_a, ur_smem_b, p_acc],
    ),
    NvidiaSassInstruction(opcode="IADD3", operands=[r_k, r_k, NvidiaSassImmediate(value=16), rz]),
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[p_dest, pt, r_k, NvidiaSassImmediate(value=k_dim), pt],
    ),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=loop_name)], predicate=p_guard),
    NvidiaSassInstruction(opcode="FENCE.VIEW.ASYNC.T", operands=[]),
    NvidiaSassInstruction(opcode="LDTM.32DP32BIT", operands=[r_acc, NvidiaSassMemory(base=tmem_col)]),
    NvidiaSassComment(text=f"END Linear ({node_id})"),
  ]
