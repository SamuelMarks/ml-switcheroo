"""NVIDIA SASS Macros for spatial convolutions and pooling with aligned 64-bit pointer pairs."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import (
  allocate_64bit_gpr_pair,
  as_addr64_reg,
  emit_64bit_base_plus_offset,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.misc import _int_attr, build_sass_escape_hatch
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


def expand_conv2d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for 2D Convolution with even-aligned 64-bit global pointers.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration (``k``, ``kernel_size``, ``row_stride_bytes``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of labels and instructions implementing 2D convolution.
  """
  nodes: list[NvidiaSassNode] = []

  r_acc = allocator.get_register(node_id)
  r_ky = allocator.allocate_temp()
  r_kx = allocator.allocate_temp()
  r_val_i = allocator.allocate_temp()
  r_val_w = allocator.allocate_temp()
  r_off = allocator.allocate_temp()
  r_addr_lo, r_addr_hi = allocate_64bit_gpr_pair(allocator)

  r_base_img = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  r_base_wgt = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")

  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")

  ky_name = f"L_KY_{node_id}"
  kx_name = f"L_KX_{node_id}"
  l_ky_decl = NvidiaSassLabel(name=ky_name)
  l_kx_decl = NvidiaSassLabel(name=kx_name)
  l_ky_ref = NvidiaSassLabelRef(name=ky_name)
  l_kx_ref = NvidiaSassLabelRef(name=kx_name)

  kernel_size = _int_attr(metadata, "k", _int_attr(metadata, "kernel_size", 3))
  row_stride_bytes = _int_attr(metadata, "row_stride_bytes", 32)
  wgt_row_bytes = kernel_size * 4

  nodes.append(NvidiaSassComment(text=f"BEGIN Conv2d ({node_id})"))
  if "in_channels" in metadata or "out_channels" in metadata:
    ic = _int_attr(metadata, "in_channels", 1)
    oc = _int_attr(metadata, "out_channels", 1)
    nodes.append(
      NvidiaSassComment(
        text=f"[on-device stride] row_stride_bytes={row_stride_bytes}, in_channels={ic}, out_channels={oc}"
      )
    )
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ky, rz]))

  nodes.append(l_ky_decl)
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_kx, rz]))

  nodes.append(l_kx_decl)
  nodes.append(NvidiaSassComment(text="Calc Address & Load Image Pixel"))
  nodes.append(
    NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_ky, NvidiaSassImmediate(value=row_stride_bytes), rz])
  )
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kx, NvidiaSassImmediate(value=4), r_off]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_img, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_i, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))

  nodes.append(NvidiaSassComment(text="Calc Address & Load Weight"))
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_ky, NvidiaSassImmediate(value=wgt_row_bytes), rz]))
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kx, NvidiaSassImmediate(value=4), r_off]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_wgt, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_w, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))

  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_acc, r_val_i, r_val_w, r_acc]))

  for counter_reg, target_ref in ((r_kx, l_kx_ref), (r_ky, l_ky_ref)):
    nodes.append(
      NvidiaSassInstruction(opcode="IADD3", operands=[counter_reg, counter_reg, NvidiaSassImmediate(value=1), rz])
    )
    nodes.append(
      NvidiaSassInstruction(
        opcode="ISETP.LT.AND",
        operands=[
          p_dest,
          NvidiaSassRegister(name="PT"),
          counter_reg,
          NvidiaSassImmediate(value=kernel_size),
          NvidiaSassRegister(name="PT"),
        ],
      )
    )
    nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[target_ref], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END Conv2d ({node_id})"))
  return nodes


def expand_conv3d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for 3D Convolution with even-aligned 64-bit global pointers.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer metadata (``k`` or ``kernel_size``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of labels and instructions implementing 3D Convolution.
  """
  nodes: list[NvidiaSassNode] = []
  r_acc = allocator.get_register(node_id)
  r_kz = allocator.allocate_temp()
  r_ky = allocator.allocate_temp()
  r_kx = allocator.allocate_temp()
  r_val_i = allocator.allocate_temp()
  r_val_w = allocator.allocate_temp()
  r_off = allocator.allocate_temp()
  r_addr_lo, r_addr_hi = allocate_64bit_gpr_pair(allocator)

  r_base_img = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  r_base_wgt = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")

  kz_name = f"L_KZ_{node_id}"
  ky_name = f"L_KY_{node_id}"
  kx_name = f"L_KX_{node_id}"
  l_kz_decl = NvidiaSassLabel(name=kz_name)
  l_ky_decl = NvidiaSassLabel(name=ky_name)
  l_kx_decl = NvidiaSassLabel(name=kx_name)
  l_kz_ref = NvidiaSassLabelRef(name=kz_name)
  l_ky_ref = NvidiaSassLabelRef(name=ky_name)
  l_kx_ref = NvidiaSassLabelRef(name=kx_name)

  kernel_size = _int_attr(metadata, "k", _int_attr(metadata, "kernel_size", 3))
  row_stride_bytes = _int_attr(metadata, "row_stride_bytes", 32)
  slice_stride_bytes = _int_attr(metadata, "slice_stride_bytes", 64)
  wgt_row_bytes = kernel_size * 4
  wgt_slice_bytes = kernel_size * kernel_size * 4

  nodes.append(NvidiaSassComment(text=f"BEGIN Conv3d ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_kz, rz]))

  nodes.append(l_kz_decl)
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ky, rz]))

  nodes.append(l_ky_decl)
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_kx, rz]))

  nodes.append(l_kx_decl)
  nodes.append(NvidiaSassComment(text="Calc Address & Load Image Pixel"))
  nodes.append(
    NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kz, NvidiaSassImmediate(value=slice_stride_bytes), rz])
  )
  nodes.append(
    NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_ky, NvidiaSassImmediate(value=row_stride_bytes), r_off])
  )
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kx, NvidiaSassImmediate(value=4), r_off]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_img, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_i, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))

  nodes.append(NvidiaSassComment(text="Calc Address & Load Weight"))
  nodes.append(
    NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kz, NvidiaSassImmediate(value=wgt_slice_bytes), rz])
  )
  nodes.append(
    NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_ky, NvidiaSassImmediate(value=wgt_row_bytes), r_off])
  )
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kx, NvidiaSassImmediate(value=4), r_off]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_wgt, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_w, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))

  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_acc, r_val_i, r_val_w, r_acc]))

  for counter_reg, target_ref in ((r_kx, l_kx_ref), (r_ky, l_ky_ref), (r_kz, l_kz_ref)):
    nodes.append(
      NvidiaSassInstruction(opcode="IADD3", operands=[counter_reg, counter_reg, NvidiaSassImmediate(value=1), rz])
    )
    nodes.append(
      NvidiaSassInstruction(
        opcode="ISETP.LT.AND",
        operands=[
          p_dest,
          NvidiaSassRegister(name="PT"),
          counter_reg,
          NvidiaSassImmediate(value=kernel_size),
          NvidiaSassRegister(name="PT"),
        ],
      )
    )
    nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[target_ref], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END Conv3d ({node_id})"))
  return nodes


def expand_avgpool2d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for AvgPool2d with even-aligned 64-bit global pointers.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration (``kernel_size``, ``row_stride_bytes``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of labels and instructions implementing AvgPool2d.
  """
  nodes: list[NvidiaSassNode] = []

  r_acc = allocator.get_register(node_id)
  r_ky = allocator.allocate_temp()
  r_kx = allocator.allocate_temp()
  r_val = allocator.allocate_temp()
  r_off = allocator.allocate_temp()
  r_addr_lo, r_addr_hi = allocate_64bit_gpr_pair(allocator)

  r_base_img = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")

  ky_name = f"L_KY_{node_id}"
  kx_name = f"L_KX_{node_id}"
  l_ky_decl = NvidiaSassLabel(name=ky_name)
  l_kx_decl = NvidiaSassLabel(name=kx_name)
  l_ky_ref = NvidiaSassLabelRef(name=ky_name)
  l_kx_ref = NvidiaSassLabelRef(name=kx_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN AvgPool2d ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ky, rz]))

  nodes.append(l_ky_decl)
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_kx, rz]))

  row_stride_bytes = _int_attr(metadata, "row_stride_bytes", 32)
  nodes.append(l_kx_decl)
  nodes.append(NvidiaSassComment(text="Calc Address & Load Image Pixel"))
  nodes.append(
    NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_ky, NvidiaSassImmediate(value=row_stride_bytes), rz])
  )
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kx, NvidiaSassImmediate(value=4), r_off]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_img, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_acc, r_acc, r_val]))

  kernel_size = _int_attr(metadata, "kernel_size", _int_attr(metadata, "k", 3))
  for counter_reg, target_ref in ((r_kx, l_kx_ref), (r_ky, l_ky_ref)):
    nodes.append(
      NvidiaSassInstruction(opcode="IADD3", operands=[counter_reg, counter_reg, NvidiaSassImmediate(value=1), rz])
    )
    nodes.append(
      NvidiaSassInstruction(
        opcode="ISETP.LT.AND",
        operands=[
          p_dest,
          NvidiaSassRegister(name="PT"),
          counter_reg,
          NvidiaSassImmediate(value=kernel_size),
          NvidiaSassRegister(name="PT"),
        ],
      )
    )
    nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[target_ref], predicate=p_guard))

  inv_count = 1.0 / (kernel_size * kernel_size) if kernel_size > 0 else 0.0
  r_inv = allocator.allocate_temp()
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_inv, NvidiaSassImmediate(value=inv_count)]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_acc, r_acc, r_inv]))

  nodes.append(NvidiaSassComment(text=f"END AvgPool2d ({node_id})"))
  return nodes


def expand_maxpool2d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for MaxPool2d via ``FMNMX`` and 64-bit aligned pointers.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration (``kernel_size``, ``row_stride_bytes``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of labels and instructions implementing MaxPool2d.
  """
  nodes: list[NvidiaSassNode] = []

  r_acc = allocator.get_register(node_id)
  r_ky = allocator.allocate_temp()
  r_kx = allocator.allocate_temp()
  r_val = allocator.allocate_temp()
  r_off = allocator.allocate_temp()
  r_addr_lo, r_addr_hi = allocate_64bit_gpr_pair(allocator)

  r_base_img = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  not_pt = NvidiaSassPredicate(name="PT", negated=True, is_guard=False)
  rz = NvidiaSassRegister(name="RZ")

  ky_name = f"L_KY_{node_id}"
  kx_name = f"L_KX_{node_id}"
  l_ky_decl = NvidiaSassLabel(name=ky_name)
  l_kx_decl = NvidiaSassLabel(name=kx_name)
  l_ky_ref = NvidiaSassLabelRef(name=ky_name)
  l_kx_ref = NvidiaSassLabelRef(name=kx_name)

  # IEEE-754 float32 -infinity = 0xff800000
  nodes.append(NvidiaSassComment(text=f"BEGIN MaxPool2d ({node_id})"))
  nodes.append(
    NvidiaSassInstruction(opcode="MOV32I", operands=[r_acc, NvidiaSassImmediate(value=0xFF800000, is_hex=True)])
  )
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ky, rz]))

  nodes.append(l_ky_decl)
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_kx, rz]))

  row_stride_bytes = _int_attr(metadata, "row_stride_bytes", 32)
  nodes.append(l_kx_decl)
  nodes.append(NvidiaSassComment(text="Calc Address & Load Image Pixel"))
  nodes.append(
    NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_ky, NvidiaSassImmediate(value=row_stride_bytes), rz])
  )
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kx, NvidiaSassImmediate(value=4), r_off]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_img, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="FMNMX", operands=[r_acc, r_acc, r_val, not_pt]))

  kernel_size = _int_attr(metadata, "kernel_size", _int_attr(metadata, "k", 3))
  for counter_reg, target_ref in ((r_kx, l_kx_ref), (r_ky, l_ky_ref)):
    nodes.append(
      NvidiaSassInstruction(opcode="IADD3", operands=[counter_reg, counter_reg, NvidiaSassImmediate(value=1), rz])
    )
    nodes.append(
      NvidiaSassInstruction(
        opcode="ISETP.LT.AND",
        operands=[
          p_dest,
          NvidiaSassRegister(name="PT"),
          counter_reg,
          NvidiaSassImmediate(value=kernel_size),
          NvidiaSassRegister(name="PT"),
        ],
      )
    )
    nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[target_ref], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END MaxPool2d ({node_id})"))
  return nodes


def expand_conv1d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for 1D Convolution with even-aligned 64-bit global pointers.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration (``k`` or ``kernel_size``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing 1D convolution.
  """
  nodes: list[NvidiaSassNode] = []
  r_acc = allocator.get_register(node_id)
  r_kx = allocator.allocate_temp()
  r_off = allocator.allocate_temp()
  r_val_i = allocator.allocate_temp()
  r_val_w = allocator.allocate_temp()
  r_addr_lo, r_addr_hi = allocate_64bit_gpr_pair(allocator)

  r_base_img = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  r_base_wgt = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")
  kernel_size = _int_attr(metadata, "k", _int_attr(metadata, "kernel_size", 3))
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")
  loop_name = f"L_KX_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN Conv1d ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_kx, rz]))

  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassInstruction(opcode="IMAD", operands=[r_off, r_kx, NvidiaSassImmediate(value=4), rz]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_img, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_i, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))
  nodes.extend(emit_64bit_base_plus_offset(r_addr_lo, r_addr_hi, r_base_wgt, r_off))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_w, NvidiaSassMemory(base=as_addr64_reg(r_addr_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_acc, r_val_i, r_val_w, r_acc]))

  nodes.append(NvidiaSassInstruction(opcode="IADD3", operands=[r_kx, r_kx, NvidiaSassImmediate(value=1), rz]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[
        p_dest,
        NvidiaSassRegister(name="PT"),
        r_kx,
        NvidiaSassImmediate(value=kernel_size),
        NvidiaSassRegister(name="PT"),
      ],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[l_loop_ref], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END Conv1d ({node_id})"))
  return nodes


def expand_depthwiseconv2d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for DepthwiseConv2d with 64-bit aligned 2D loads.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration (``k`` or ``kernel_size``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing per-channel 2D depthwise convolution.
  """
  nodes = expand_conv2d(allocator, node_id, metadata, input_regs)
  out: list[NvidiaSassNode] = []
  for n in nodes:
    if isinstance(n, NvidiaSassComment) and n.text == f"BEGIN Conv2d ({node_id})":
      out.append(NvidiaSassComment(text=f"BEGIN DepthwiseConv2d ({node_id})"))
    elif isinstance(n, NvidiaSassComment) and n.text == f"END Conv2d ({node_id})":
      out.append(NvidiaSassComment(text=f"END DepthwiseConv2d ({node_id})"))
    else:
      out.append(n)
  return out


def expand_convtranspose(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for transposed convolution in SASS.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "ConvTranspose",
    node_id,
    reason="Transposed convolution requires fractional-stride scatter or col2im gather index modulo guards.",
    hint="Lower ConvTranspose via explicit output-pixel (oh - ky) % stride == 0 gather loops in CUDA/SASS.",
  )


def expand_pool1d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for generic Pool1d in SASS.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "Pool1d",
    node_id,
    reason="Pool1d macro lacks disambiguated reduction mode (Avg vs Max) and boundary padding bounds.",
    hint="Emit a 1D window loop accumulating with FMNMX (MaxPool1d) or FADD + FMUL 1/K (AvgPool1d).",
  )


def expand_pool3d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for generic Pool3d in SASS.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "Pool3d",
    node_id,
    reason="3D volumetric pooling requires runtime D/H/W stride descriptors and reduction-mode specialization.",
    hint="Emit a 3-nested (kd, kh, kw) SASS loop with 64-bit offsets and FMNMX or FADD accumulation.",
  )


def expand_adaptivepool(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for AdaptivePool in SASS.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "AdaptivePool",
    node_id,
    reason="Adaptive pooling computes dynamic per-output window bounds floor(i*H_in/H_out)..ceil((i+1)*H_in/H_out).",
    hint="Pass concrete input/output spatial dimensions to compute dynamic start/end window bounds per thread.",
  )


def expand_conv_general_dilated(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for XLA ``conv_general_dilated`` in SASS.

  Args:
      allocator: The register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "conv_general_dilated",
    node_id,
    reason="General dilated convolution with arbitrary dimension_numbers and feature_group_count is not auto-lowered.",
    hint="Specialize dimension_numbers, lhs_dilation, rhs_dilation, and feature_group_count into a tiled SASS loop.",
  )
