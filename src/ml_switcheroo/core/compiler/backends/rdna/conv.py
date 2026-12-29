"""Hardware-Legal 1D/2D/3D Spatial Convolution & Pooling Macros for AMD RDNA (`gfx1030` - `gfx1200`).

Synthesizes `Conv1d`, `Conv2d`, `Conv3d`, `DepthwiseConv2d`, `AvgPool2d`, and `MaxPool2d`
using full 64-bit `vcc_lo` carry-propagating effective-address calculations (`v_add_co_u32`
+ `v_add_co_ci_u32`) and generation-matched `global_load_dword` / `global_load_b32` accesses.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.rdna.allocator import (
  allocate_64bit_vgpr_pair,
  allocate_scalar_or_vgpr_temp,
  emit_64bit_base_plus_voffset,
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

# IEEE-754 float32 -infinity bit pattern
_NEG_INF_F32_HEX: int = 0xFF800000


def _resolve_profile(metadata: typing.Mapping[str, AttributeValue] | None) -> GfxArchProfileSpec:
  """Resolve `GfxArchProfileSpec` from macro `metadata`, defaulting to `gfx1030`.

  Args:
      metadata: Optional attribute dictionary carrying `'gfx_arch'`.

  Returns:
      Target `GfxArchProfileSpec`.
  """
  return resolve_gfx_profile_from_metadata(metadata)


def _as_vgpr(reg: RdnaReg, fallback: int = 4) -> RdnaVGPR:
  """Project `reg` onto a single-dword `RdnaVGPR`.

  Args:
      reg: Candidate `RdnaReg`.
      fallback: Fallback VGPR index when `reg` is non-VGPR.

  Returns:
      Single-dword `RdnaVGPR`.
  """
  return RdnaVGPR(index=reg.index, count=1) if isinstance(reg, RdnaVGPR) else RdnaVGPR(index=fallback, count=1)


def _as_sgpr(reg: RdnaReg, fallback: int = 6) -> RdnaSGPR:
  """Project `reg` onto a single-dword `RdnaSGPR`.

  Args:
      reg: Candidate `RdnaReg`.
      fallback: Fallback SGPR index when `reg` is non-SGPR.

  Returns:
      Single-dword `RdnaSGPR`.
  """
  return RdnaSGPR(index=reg.index, count=1) if isinstance(reg, RdnaSGPR) else RdnaSGPR(index=fallback, count=1)


def _emit_vmcnt_zero(profile: GfxArchProfileSpec) -> RdnaInstruction:
  """Emit generation-legal `s_waitcnt vmcnt(0)` or `s_wait_loadcnt 0x0`.

  Args:
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Wait instruction draining VMEM loads.
  """
  if profile.use_split_waitcnt:
    return RdnaInstruction(opcode="s_wait_loadcnt", operands=[RdnaImmediate(value=0, is_hex=True)])
  return RdnaInstruction(opcode="s_waitcnt", modifiers=[RdnaModifier(name="vmcnt(0)")])


def _init_img_and_wgt_bases(
  v_base_img: RdnaVGPR,
  v_base_wgt: RdnaVGPR | None,
  input_regs: typing.Sequence[RdnaReg],
  profile: GfxArchProfileSpec,
) -> list[RdnaNode]:
  """Initialize 64-bit `v_base_img` (and optional `v_base_wgt`) from `input_regs` or `s[0:1]` kernargs.

  Args:
      v_base_img: 64-bit image base `RdnaVGPR(count=2)`.
      v_base_wgt: Optional 64-bit weight base `RdnaVGPR(count=2)`.
      input_regs: Incoming source operand registers.
      profile: Target `GfxArchProfileSpec`.

  Returns:
      64-bit base-pointer initialization instructions.
  """
  nodes: list[RdnaNode] = []
  if input_regs:
    nodes.extend(emit_64bit_vptr_init(v_base_img, input_regs[0]))
  else:
    s_img = RdnaSGPR(index=8, count=2)
    nodes.append(
      RdnaInstruction(
        opcode=profile.s_load_b64_op,
        operands=[s_img, RdnaSGPR(index=0, count=2), RdnaImmediate(value=0x0, is_hex=True)],
      )
    )
    nodes.extend(emit_64bit_vptr_from_sgpr_base(v_base_img, s_img, RdnaVGPR(index=1)))

  if v_base_wgt is not None:
    if len(input_regs) > 1:
      nodes.extend(emit_64bit_vptr_init(v_base_wgt, input_regs[1]))
    else:
      s_wgt = RdnaSGPR(index=10, count=2)
      nodes.append(
        RdnaInstruction(
          opcode=profile.s_load_b64_op,
          operands=[s_wgt, RdnaSGPR(index=0, count=2), RdnaImmediate(value=0x8, is_hex=True)],
        )
      )
      nodes.extend(emit_64bit_vptr_from_sgpr_base(v_base_wgt, s_wgt, None))
  return nodes


def expand_conv1d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize a 1D Convolution loop (`Conv1d`) with 64-bit carry-propagating pointers.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Layer configuration (`k` / `kernel_size`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `Conv1d`.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_k = meta.get("k", meta.get("kernel_size", 3))
  kernel_size = max(1, int(raw_k)) if isinstance(raw_k, (int, float, str)) else 3

  v_acc = _as_vgpr(allocator.get_register(node_id))
  v_val_i = _as_vgpr(allocator.allocate_temp(), 5)
  v_val_w = _as_vgpr(allocator.allocate_temp(), 6)
  v_ptr_i = allocate_64bit_vgpr_pair(allocator)
  v_ptr_w = allocate_64bit_vgpr_pair(allocator)
  s_kx = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 6)
  clean_id = node_id.replace("-", "_")
  l_kx = RdnaLabel(name=f"L_CONV1D_{clean_id}")

  nodes: list[RdnaNode] = [
    RdnaComment(text=f"BEGIN Conv1d ({node_id})"),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]),
  ]
  nodes.extend(_init_img_and_wgt_bases(v_ptr_i, v_ptr_w, input_regs, prof))
  nodes.extend(
    [
      RdnaInstruction(opcode="s_mov_b32", operands=[s_kx, RdnaImmediate(value=0)]),
      l_kx,
      RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_i, v_ptr_i, RdnaModifier(name="off")]),
      RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_w, v_ptr_w, RdnaModifier(name="off")]),
      _emit_vmcnt_zero(prof),
      RdnaInstruction(opcode="v_fmac_f32", operands=[v_acc, v_val_i, v_val_w]),
    ]
  )
  nodes.extend(emit_64bit_vptr_advance(v_ptr_i, 4))
  nodes.extend(emit_64bit_vptr_advance(v_ptr_w, 4))
  nodes.extend(
    [
      RdnaInstruction(opcode="s_add_i32", operands=[s_kx, s_kx, RdnaImmediate(value=1)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_kx, RdnaImmediate(value=kernel_size)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_kx.name)]),
      RdnaComment(text=f"END Conv1d ({node_id})"),
    ]
  )
  return nodes


def _emit_spatial_2d_conv(
  kind: str,
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None,
  input_regs: typing.Sequence[RdnaReg],
) -> list[RdnaNode]:
  """Synthesize a 2D spatial convolution (`Conv2d` or `DepthwiseConv2d`) with 64-bit carry math.

  Args:
      kind: Macro block name (`'Conv2d'` or `'DepthwiseConv2d'`).
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the convolution node.
      metadata: Layer configuration (`k` / `kernel_size`, `row_stride_bytes`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing the 2D convolution loop.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_k = meta.get("k", meta.get("kernel_size", 3))
  kernel_size = max(1, int(raw_k)) if isinstance(raw_k, (int, float, str)) else 3
  raw_row_stride = meta.get("row_stride_bytes", 32)
  row_stride_bytes = int(raw_row_stride) if isinstance(raw_row_stride, (int, float, str)) else 32
  wgt_row_bytes = kernel_size * 4

  v_acc = _as_vgpr(allocator.get_register(node_id))
  s_ky = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 6)
  s_kx = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 7)
  s_row_off = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 12)
  s_col_off = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 13)
  s_byte_off = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 14)
  v_off = _as_vgpr(allocator.allocate_temp(), 5)
  v_val_i = _as_vgpr(allocator.allocate_temp(), 6)
  v_val_w = _as_vgpr(allocator.allocate_temp(), 7)

  v_base_img = allocate_64bit_vgpr_pair(allocator)
  v_base_wgt = allocate_64bit_vgpr_pair(allocator)
  v_addr_img = allocate_64bit_vgpr_pair(allocator)
  v_addr_wgt = allocate_64bit_vgpr_pair(allocator)

  clean_id = node_id.replace("-", "_")
  l_ky_start = RdnaLabel(name=f"L_KY_{clean_id}")
  l_kx_start = RdnaLabel(name=f"L_KX_{clean_id}")

  nodes: list[RdnaNode] = [RdnaComment(text=f"BEGIN {kind} ({node_id})")]
  if "row_stride_bytes" in meta:
    nodes.append(RdnaComment(text=f"[on-device stride] row_stride_bytes={row_stride_bytes}"))
  nodes.append(RdnaComment(text="Zero Accumulator"))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]))
  nodes.extend(_init_img_and_wgt_bases(v_base_img, v_base_wgt, input_regs, prof))

  nodes.extend(
    [
      RdnaInstruction(opcode="s_mov_b32", operands=[s_ky, RdnaImmediate(value=0)]),
      l_ky_start,
      RdnaInstruction(opcode="s_mov_b32", operands=[s_kx, RdnaImmediate(value=0)]),
      l_kx_start,
      RdnaComment(text="Calc Address & Load Image"),
      RdnaInstruction(opcode="s_mul_i32", operands=[s_row_off, s_ky, RdnaImmediate(value=row_stride_bytes)]),
      RdnaInstruction(opcode="s_lshl_b32", operands=[s_col_off, s_kx, RdnaImmediate(value=2)]),
      RdnaInstruction(opcode="s_add_u32", operands=[s_byte_off, s_row_off, s_col_off]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_off, s_byte_off]),
    ]
  )
  nodes.extend(emit_64bit_base_plus_voffset(v_addr_img, v_base_img, v_off))
  nodes.append(RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_i, v_addr_img, RdnaModifier(name="off")]))

  nodes.extend(
    [
      RdnaComment(text="Load Weight"),
      RdnaInstruction(opcode="s_mul_i32", operands=[s_row_off, s_ky, RdnaImmediate(value=wgt_row_bytes)]),
      RdnaInstruction(opcode="s_add_u32", operands=[s_byte_off, s_row_off, s_col_off]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_off, s_byte_off]),
    ]
  )
  nodes.extend(emit_64bit_base_plus_voffset(v_addr_wgt, v_base_wgt, v_off))
  nodes.extend(
    [
      RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_w, v_addr_wgt, RdnaModifier(name="off")]),
      _emit_vmcnt_zero(prof),
      RdnaInstruction(opcode="v_fmac_f32", operands=[v_acc, v_val_i, v_val_w]),
      RdnaInstruction(opcode="s_add_i32", operands=[s_kx, s_kx, RdnaImmediate(value=1)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_kx, RdnaImmediate(value=kernel_size)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_kx_start.name)]),
      RdnaInstruction(opcode="s_add_i32", operands=[s_ky, s_ky, RdnaImmediate(value=1)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_ky, RdnaImmediate(value=kernel_size)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_ky_start.name)]),
      RdnaComment(text=f"END {kind} ({node_id})"),
    ]
  )
  return nodes


def expand_conv2d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Generate the RDNA assembly kernel for a 2D Convolution loop with 64-bit pointer carry math.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the convolution operation node.
      metadata: Layer configuration (`k` or `kernel_size`, `row_stride_bytes`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing the 2D convolution loop.
  """
  return _emit_spatial_2d_conv("Conv2d", allocator, node_id, metadata, input_regs)


def expand_depthwiseconv2d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Generate the RDNA assembly kernel for a `DepthwiseConv2d` loop with 64-bit pointer carry math.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the depthwise convolution node.
      metadata: Layer configuration (`k` or `kernel_size`, `row_stride_bytes`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `DepthwiseConv2d`.
  """
  return _emit_spatial_2d_conv("DepthwiseConv2d", allocator, node_id, metadata, input_regs)


def expand_conv3d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Generate a bounded 3D Convolution RDNA kernel (`Conv3d`) with 64-bit pointer carry math.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Metadata containing `k` / `kernel_size` and byte strides.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing bounded 3D convolution.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_k = meta.get("k", meta.get("kernel_size", 3))
  kernel_size = max(1, int(raw_k)) if isinstance(raw_k, (int, float, str)) else 3
  raw_row = meta.get("row_stride_bytes", 32)
  row_stride_bytes = int(raw_row) if isinstance(raw_row, (int, float, str)) else 32
  raw_slice = meta.get("slice_stride_bytes", 64)
  slice_stride_bytes = int(raw_slice) if isinstance(raw_slice, (int, float, str)) else 64

  v_acc = _as_vgpr(allocator.get_register(node_id))
  s_kz = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 6)
  s_ky = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 7)
  s_kx = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 12)
  s_off_z = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 13)
  s_off_y = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 14)
  s_off_x = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 15)
  v_off = _as_vgpr(allocator.allocate_temp(), 5)
  v_val_i = _as_vgpr(allocator.allocate_temp(), 6)
  v_val_w = _as_vgpr(allocator.allocate_temp(), 7)

  v_base_img = allocate_64bit_vgpr_pair(allocator)
  v_base_wgt = allocate_64bit_vgpr_pair(allocator)
  v_addr_img = allocate_64bit_vgpr_pair(allocator)
  v_addr_wgt = allocate_64bit_vgpr_pair(allocator)

  clean_id = node_id.replace("-", "_")
  l_kz = RdnaLabel(name=f"L_KZ_{clean_id}")
  l_ky = RdnaLabel(name=f"L_KY_{clean_id}")
  l_kx = RdnaLabel(name=f"L_KX_{clean_id}")

  nodes: list[RdnaNode] = [
    RdnaComment(text=f"BEGIN Conv3d ({node_id})"),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]),
  ]
  nodes.extend(_init_img_and_wgt_bases(v_base_img, v_base_wgt, input_regs, prof))
  nodes.extend(
    [
      RdnaInstruction(opcode="s_mov_b32", operands=[s_kz, RdnaImmediate(value=0)]),
      l_kz,
      RdnaInstruction(opcode="s_mov_b32", operands=[s_ky, RdnaImmediate(value=0)]),
      l_ky,
      RdnaInstruction(opcode="s_mov_b32", operands=[s_kx, RdnaImmediate(value=0)]),
      l_kx,
      RdnaInstruction(opcode="s_mul_i32", operands=[s_off_z, s_kz, RdnaImmediate(value=slice_stride_bytes)]),
      RdnaInstruction(opcode="s_mul_i32", operands=[s_off_y, s_ky, RdnaImmediate(value=row_stride_bytes)]),
      RdnaInstruction(opcode="s_lshl_b32", operands=[s_off_x, s_kx, RdnaImmediate(value=2)]),
      RdnaInstruction(opcode="s_add_u32", operands=[s_off_y, s_off_z, s_off_y]),
      RdnaInstruction(opcode="s_add_u32", operands=[s_off_x, s_off_y, s_off_x]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_off, s_off_x]),
    ]
  )
  nodes.extend(emit_64bit_base_plus_voffset(v_addr_img, v_base_img, v_off))
  nodes.extend(emit_64bit_base_plus_voffset(v_addr_wgt, v_base_wgt, v_off))
  nodes.extend(
    [
      RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_i, v_addr_img, RdnaModifier(name="off")]),
      RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val_w, v_addr_wgt, RdnaModifier(name="off")]),
      _emit_vmcnt_zero(prof),
      RdnaInstruction(opcode="v_fmac_f32", operands=[v_acc, v_val_i, v_val_w]),
    ]
  )
  for counter_reg, label in ((s_kx, l_kx), (s_ky, l_ky), (s_kz, l_kz)):
    nodes.extend(
      [
        RdnaInstruction(opcode="s_add_i32", operands=[counter_reg, counter_reg, RdnaImmediate(value=1)]),
        RdnaInstruction(opcode="s_cmp_lt_i32", operands=[counter_reg, RdnaImmediate(value=kernel_size)]),
        RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=label.name)]),
      ]
    )
  nodes.append(RdnaComment(text=f"END Conv3d ({node_id})"))
  return nodes


def _emit_pool2d_loop(
  kind: str,
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None,
  input_regs: typing.Sequence[RdnaReg],
  is_max_pool: bool,
) -> list[RdnaNode]:
  """Synthesize a 2D spatial window pooling loop (`MaxPool2d` or `AvgPool2d`).

  Args:
      kind: Block tag (`'MaxPool2d'` or `'AvgPool2d'`).
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the pooling node.
      metadata: Window configuration (`k` / `kernel_size`, `row_stride_bytes`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.
      is_max_pool: `True` for IEEE `-inf` + `v_max_f32`, `False` for `0.0` + `v_add_f32` + `1/k^2`.

  Returns:
      List of RDNA CST nodes implementing the 2D pooling loop.
  """
  meta = metadata or {}
  prof = _resolve_profile(meta)
  raw_k = meta.get("k", meta.get("kernel_size", 2))
  k_sz = max(1, int(raw_k)) if isinstance(raw_k, (int, float, str)) else 2
  raw_row = meta.get("row_stride_bytes", 32)
  row_stride_bytes = int(raw_row) if isinstance(raw_row, (int, float, str)) else 32

  v_acc = _as_vgpr(allocator.get_register(node_id))
  s_py = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 6)
  s_px = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 7)
  s_row_off = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 12)
  s_col_off = _as_sgpr(allocate_scalar_or_vgpr_temp(allocator), 13)
  v_off = _as_vgpr(allocator.allocate_temp(), 5)
  v_val = _as_vgpr(allocator.allocate_temp(), 6)
  v_base = allocate_64bit_vgpr_pair(allocator)
  v_addr = allocate_64bit_vgpr_pair(allocator)

  clean_id = node_id.replace("-", "_")
  l_py = RdnaLabel(name=f"L_PY_{clean_id}")
  l_px = RdnaLabel(name=f"L_PX_{clean_id}")
  init_imm = RdnaImmediate(value=_NEG_INF_F32_HEX, is_hex=True) if is_max_pool else RdnaImmediate(value=0)
  reduce_op = prof.v_max_f32_op if is_max_pool else "v_add_f32"

  nodes: list[RdnaNode] = [
    RdnaComment(text=f"BEGIN {kind} ({node_id})"),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, init_imm]),
  ]
  nodes.extend(_init_img_and_wgt_bases(v_base, None, input_regs, prof))
  nodes.extend(
    [
      RdnaInstruction(opcode="s_mov_b32", operands=[s_py, RdnaImmediate(value=0)]),
      l_py,
      RdnaInstruction(opcode="s_mov_b32", operands=[s_px, RdnaImmediate(value=0)]),
      l_px,
      RdnaInstruction(opcode="s_mul_i32", operands=[s_row_off, s_py, RdnaImmediate(value=row_stride_bytes)]),
      RdnaInstruction(opcode="s_lshl_b32", operands=[s_col_off, s_px, RdnaImmediate(value=2)]),
      RdnaInstruction(opcode="s_add_u32", operands=[s_row_off, s_row_off, s_col_off]),
      RdnaInstruction(opcode="v_mov_b32", operands=[v_off, s_row_off]),
    ]
  )
  nodes.extend(emit_64bit_base_plus_voffset(v_addr, v_base, v_off))
  nodes.extend(
    [
      RdnaInstruction(opcode=prof.global_load_b32_op, operands=[v_val, v_addr, RdnaModifier(name="off")]),
      _emit_vmcnt_zero(prof),
      RdnaInstruction(opcode=reduce_op, operands=[v_acc, v_acc, v_val]),
      RdnaInstruction(opcode="s_add_i32", operands=[s_px, s_px, RdnaImmediate(value=1)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_px, RdnaImmediate(value=k_sz)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_px.name)]),
      RdnaInstruction(opcode="s_add_i32", operands=[s_py, s_py, RdnaImmediate(value=1)]),
      RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_py, RdnaImmediate(value=k_sz)]),
      RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_py.name)]),
    ]
  )
  if not is_max_pool:
    inv_area = 1.0 / float(k_sz * k_sz)
    nodes.append(RdnaInstruction(opcode="v_mul_f32", operands=[v_acc, RdnaImmediate(value=inv_area), v_acc]))
  nodes.append(RdnaComment(text=f"END {kind} ({node_id})"))
  return nodes


def expand_maxpool2d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize a 2D Max-Pooling loop (`MaxPool2d`) initialized with IEEE-754 `-inf` (`0xff800000`).

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the pooling node.
      metadata: Window configuration (`k` / `kernel_size`, `row_stride_bytes`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `MaxPool2d`.
  """
  return _emit_pool2d_loop("MaxPool2d", allocator, node_id, metadata, input_regs, is_max_pool=True)


def expand_avgpool2d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize a 2D Average-Pooling loop (`AvgPool2d`) scaling the window sum by `1 / (k * k)`.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the pooling node.
      metadata: Window configuration (`k` / `kernel_size`, `row_stride_bytes`, `gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `AvgPool2d`.
  """
  return _emit_pool2d_loop("AvgPool2d", allocator, node_id, metadata, input_regs, is_max_pool=False)


def expand_conv_general_dilated(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for XLA ``conv_general_dilated`` on RDNA.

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
    "conv_general_dilated",
    node_id,
    reason="General dilated convolution with arbitrary dimension_numbers and group counts cannot be auto-synthesized.",
    hint="Specialize dilation, padding, and dimension_numbers into an explicit RDNA global_load_dword + v_fmac_f32 loop.",
  )
