"""RDNA Macros for 2D/3D spatial convolutions with integer byte-offset arithmetic and escape hatches."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.rdna.misc import build_rdna_escape_hatch
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaModifier,
  RdnaNode,
  RdnaReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol


@typing.runtime_checkable
class _ScalarRegisterAllocatorProtocol(typing.Protocol):
  """Protocol for register allocators providing ``allocate_scalar_temp``."""

  def allocate_scalar_temp(self) -> RdnaReg:
    """Allocate a scalar temporary register.

    Returns:
        Allocated scalar register.
    """
    ...


@typing.runtime_checkable
class _AddrPairAllocatorProtocol(typing.Protocol):
  """Protocol for RDNA allocators providing even-aligned 64-bit ``allocate_addr_pair``."""

  def allocate_addr_pair(self) -> RdnaVGPR:
    """Allocate an even-aligned 64-bit VGPR pair ``v[2k:2k+1]``.

    Returns:
        Allocated 2-register ``RdnaVGPR``.
    """
    ...


def _alloc_ptr_reg(allocator: RegisterAllocatorProtocol[RdnaReg]) -> RdnaReg:
  """Allocate an even-aligned 64-bit VGPR pair when supported, else fall back to ``allocate_temp``.

  Args:
      allocator: Active RDNA register allocator.

  Returns:
      Allocated 64-bit ``RdnaVGPR`` pair or single temporary register.
  """
  if isinstance(allocator, _AddrPairAllocatorProtocol):
    return allocator.allocate_addr_pair()
  return allocator.allocate_temp()


def _low_vgpr(reg: RdnaReg) -> RdnaReg:
  """Return the low 32-bit lane register of a 64-bit ``RdnaVGPR`` pair (or ``reg`` if single-lane).

  Args:
      reg: Candidate 64-bit or 32-bit RDNA register.

  Returns:
      32-bit low register operand suitable for VALU ``v_add_u32`` byte-offset addition.
  """
  if isinstance(reg, RdnaVGPR) and reg.count > 1:
    return RdnaVGPR(index=reg.index, count=1)
  return reg


def _high_vgpr(reg: RdnaReg) -> RdnaVGPR | None:
  """Return the high 32-bit lane register of a 64-bit ``RdnaVGPR`` pair, or ``None`` if single-lane.

  Args:
      reg: Candidate 64-bit or 32-bit RDNA register.

  Returns:
      High 32-bit ``RdnaVGPR`` or ``None``.
  """
  if isinstance(reg, RdnaVGPR) and reg.count > 1:
    return RdnaVGPR(index=reg.index + 1, count=1)
  return None


def expand_conv2d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Generate the RDNA assembly kernel for a 2D Convolution loop with integer byte offsets.

  Computes ``byte_offset = s_ky * row_stride_bytes + s_kx * 4`` in SALU integer registers
  and adds it to 64-bit ``v[2k:2k+1]`` global memory base pointers.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the convolution operation node.
      metadata: Layer configuration (``k`` or ``kernel_size``, ``row_stride_bytes``).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing the 2D convolution loop.
  """
  nodes: list[RdnaNode] = []

  v_acc = allocator.get_register(node_id)
  alloc_scalar = (
    allocator.allocate_scalar_temp if isinstance(allocator, _ScalarRegisterAllocatorProtocol) else allocator.allocate_temp
  )
  s_ky = alloc_scalar()
  s_kx = alloc_scalar()
  s_row_off = alloc_scalar()
  s_col_off = alloc_scalar()
  s_byte_off = alloc_scalar()
  v_off = allocator.allocate_temp()
  v_val_i = allocator.allocate_temp()
  v_val_w = allocator.allocate_temp()

  v_base_img = _alloc_ptr_reg(allocator)
  v_base_wgt = _alloc_ptr_reg(allocator)
  v_addr_img = _alloc_ptr_reg(allocator)
  v_addr_wgt = _alloc_ptr_reg(allocator)

  l_ky_start = RdnaLabel(name=f"L_KY_{node_id}")
  l_kx_start = RdnaLabel(name=f"L_KX_{node_id}")

  raw_k = metadata.get("k", metadata.get("kernel_size", 3))
  kernel_size = int(raw_k) if isinstance(raw_k, (int, float, str)) else 3
  raw_row_stride = metadata.get("row_stride_bytes", 32)
  row_stride_bytes = int(raw_row_stride) if isinstance(raw_row_stride, (int, float, str)) else 32
  wgt_row_bytes = kernel_size * 4

  nodes.append(RdnaComment(text=f"BEGIN Conv2d ({node_id})"))
  if "row_stride_bytes" in metadata:
    nodes.append(RdnaComment(text=f"[on-device stride] row_stride_bytes={row_stride_bytes}"))
  nodes.append(RdnaComment(text="Zero Accumulator"))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]))
  if input_regs:
    nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[_low_vgpr(v_base_img), _low_vgpr(input_regs[0])]))
  img_hi = _high_vgpr(v_addr_img)
  base_img_hi = _high_vgpr(v_base_img)
  if img_hi is not None and base_img_hi is not None:
    nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[img_hi, base_img_hi]))
  wgt_hi = _high_vgpr(v_addr_wgt)
  base_wgt_hi = _high_vgpr(v_base_wgt)
  if wgt_hi is not None and base_wgt_hi is not None:
    nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[wgt_hi, base_wgt_hi]))

  nodes.append(RdnaInstruction(opcode="s_mov_b32", operands=[s_ky, RdnaImmediate(value=0)]))
  nodes.append(l_ky_start)
  nodes.append(RdnaInstruction(opcode="s_mov_b32", operands=[s_kx, RdnaImmediate(value=0)]))
  nodes.append(l_kx_start)

  # Image byte offset: s_ky * row_stride_bytes + (s_kx << 2)
  nodes.append(RdnaComment(text="Calc Address & Load Image"))
  nodes.append(RdnaInstruction(opcode="s_mul_i32", operands=[s_row_off, s_ky, RdnaImmediate(value=row_stride_bytes)]))
  nodes.append(RdnaInstruction(opcode="s_lshl_b32", operands=[s_col_off, s_kx, RdnaImmediate(value=2)]))
  nodes.append(RdnaInstruction(opcode="s_add_u32", operands=[s_byte_off, s_row_off, s_col_off]))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_off, s_byte_off]))
  nodes.append(RdnaInstruction(opcode="v_add_u32", operands=[_low_vgpr(v_addr_img), _low_vgpr(v_base_img), v_off]))
  nodes.append(
    RdnaInstruction(opcode="global_load_dword", operands=[v_val_i, RdnaMemory(base=v_addr_img), RdnaModifier(name="off")])
  )

  # Weight byte offset: s_ky * (kernel_size * 4) + (s_kx << 2)
  nodes.append(RdnaComment(text="Load Weight"))
  nodes.append(RdnaInstruction(opcode="s_mul_i32", operands=[s_row_off, s_ky, RdnaImmediate(value=wgt_row_bytes)]))
  nodes.append(RdnaInstruction(opcode="s_add_u32", operands=[s_byte_off, s_row_off, s_col_off]))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_off, s_byte_off]))
  nodes.append(RdnaInstruction(opcode="v_add_u32", operands=[_low_vgpr(v_addr_wgt), _low_vgpr(v_base_wgt), v_off]))
  nodes.append(
    RdnaInstruction(opcode="global_load_dword", operands=[v_val_w, RdnaMemory(base=v_addr_wgt), RdnaModifier(name="off")])
  )

  nodes.append(RdnaInstruction(opcode="s_waitcnt", operands=[RdnaModifier(name="vmcnt(0)")]))
  nodes.append(RdnaInstruction(opcode="v_fmac_f32", operands=[v_acc, v_val_i, v_val_w]))

  nodes.append(RdnaInstruction(opcode="s_add_i32", operands=[s_kx, s_kx, RdnaImmediate(value=1)]))
  nodes.append(RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_kx, RdnaImmediate(value=kernel_size)]))
  nodes.append(RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_kx_start.name)]))

  nodes.append(RdnaInstruction(opcode="s_add_i32", operands=[s_ky, s_ky, RdnaImmediate(value=1)]))
  nodes.append(RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_ky, RdnaImmediate(value=kernel_size)]))
  nodes.append(RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_ky_start.name)]))

  nodes.append(RdnaComment(text=f"END Conv2d ({node_id})"))
  return nodes


def expand_conv3d(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Generate a bounded 3D Convolution RDNA kernel with explicit ``s_cmp_lt_i32`` loop bounds.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Metadata containing ``k`` / ``kernel_size`` and byte strides.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing bounded 3D convolution.
  """
  meta = metadata or {}
  nodes: list[RdnaNode] = []

  v_acc = allocator.get_register(node_id)
  alloc_scalar = (
    allocator.allocate_scalar_temp if isinstance(allocator, _ScalarRegisterAllocatorProtocol) else allocator.allocate_temp
  )
  s_kz = alloc_scalar()
  s_ky = alloc_scalar()
  s_kx = alloc_scalar()
  s_off_z = alloc_scalar()
  s_off_y = alloc_scalar()
  s_off_x = alloc_scalar()
  v_off = allocator.allocate_temp()
  v_val_i = allocator.allocate_temp()
  v_val_w = allocator.allocate_temp()

  v_base_img = _alloc_ptr_reg(allocator)
  v_base_wgt = _alloc_ptr_reg(allocator)
  v_addr_img = _alloc_ptr_reg(allocator)
  v_addr_wgt = _alloc_ptr_reg(allocator)

  raw_k = meta.get("k", meta.get("kernel_size", 3))
  kernel_size = int(raw_k) if isinstance(raw_k, (int, float, str)) else 3
  raw_row = meta.get("row_stride_bytes", 32)
  row_stride_bytes = int(raw_row) if isinstance(raw_row, (int, float, str)) else 32
  raw_slice = meta.get("slice_stride_bytes", 64)
  slice_stride_bytes = int(raw_slice) if isinstance(raw_slice, (int, float, str)) else 64

  clean_id = node_id.replace("-", "_")
  l_kz = RdnaLabel(name=f"L_KZ_{clean_id}")
  l_ky = RdnaLabel(name=f"L_KY_{clean_id}")
  l_kx = RdnaLabel(name=f"L_KX_{clean_id}")

  nodes.append(RdnaComment(text=f"BEGIN Conv3d ({node_id})"))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]))
  if input_regs:
    nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[_low_vgpr(v_base_img), _low_vgpr(input_regs[0])]))

  nodes.append(RdnaInstruction(opcode="s_mov_b32", operands=[s_kz, RdnaImmediate(value=0)]))
  nodes.append(l_kz)
  nodes.append(RdnaInstruction(opcode="s_mov_b32", operands=[s_ky, RdnaImmediate(value=0)]))
  nodes.append(l_ky)
  nodes.append(RdnaInstruction(opcode="s_mov_b32", operands=[s_kx, RdnaImmediate(value=0)]))
  nodes.append(l_kx)

  nodes.append(RdnaInstruction(opcode="s_mul_i32", operands=[s_off_z, s_kz, RdnaImmediate(value=slice_stride_bytes)]))
  nodes.append(RdnaInstruction(opcode="s_mul_i32", operands=[s_off_y, s_ky, RdnaImmediate(value=row_stride_bytes)]))
  nodes.append(RdnaInstruction(opcode="s_lshl_b32", operands=[s_off_x, s_kx, RdnaImmediate(value=2)]))
  nodes.append(RdnaInstruction(opcode="s_add_u32", operands=[s_off_y, s_off_z, s_off_y]))
  nodes.append(RdnaInstruction(opcode="s_add_u32", operands=[s_off_x, s_off_y, s_off_x]))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_off, s_off_x]))
  nodes.append(RdnaInstruction(opcode="v_add_u32", operands=[_low_vgpr(v_addr_img), _low_vgpr(v_base_img), v_off]))
  nodes.append(RdnaInstruction(opcode="v_add_u32", operands=[_low_vgpr(v_addr_wgt), _low_vgpr(v_base_wgt), v_off]))

  nodes.append(
    RdnaInstruction(opcode="global_load_dword", operands=[v_val_i, RdnaMemory(base=v_addr_img), RdnaModifier(name="off")])
  )
  nodes.append(
    RdnaInstruction(opcode="global_load_dword", operands=[v_val_w, RdnaMemory(base=v_addr_wgt), RdnaModifier(name="off")])
  )
  nodes.append(RdnaInstruction(opcode="s_waitcnt", operands=[RdnaModifier(name="vmcnt(0)")]))
  nodes.append(RdnaInstruction(opcode="v_fmac_f32", operands=[v_acc, v_val_i, v_val_w]))

  for counter_reg, label in ((s_kx, l_kx), (s_ky, l_ky), (s_kz, l_kz)):
    nodes.append(RdnaInstruction(opcode="s_add_i32", operands=[counter_reg, counter_reg, RdnaImmediate(value=1)]))
    nodes.append(RdnaInstruction(opcode="s_cmp_lt_i32", operands=[counter_reg, RdnaImmediate(value=kernel_size)]))
    nodes.append(RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=label.name)]))

  nodes.append(RdnaComment(text=f"END Conv3d ({node_id})"))
  return nodes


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
