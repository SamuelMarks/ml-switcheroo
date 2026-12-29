"""NVIDIA SASS Macros for 64-bit pointer normalization and `SHFL.SYNC.BFLY` warp reductions."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import (
  allocate_64bit_gpr_pair,
  as_addr64_reg,
  emit_64bit_ptr_advance,
  emit_64bit_ptr_init,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.misc import _float_attr, _int_attr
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

_WARP_BUTTERFLY_OFFSETS: tuple[int, ...] = (16, 8, 4, 2, 1)


def emit_warp_butterfly_sum(
  r_acc: NvidiaSassRegister,
  r_peer: NvidiaSassRegister,
) -> list[NvidiaSassNode]:
  """Emit a 32-lane warp butterfly sum reduction via ``SHFL.SYNC.BFLY`` and ``FADD``.

  Args:
      r_acc: Accumulator GPR reduced across all 32 warp lanes.
      r_peer: Scratch GPR receiving the shuffled peer value at each butterfly stage.

  Returns:
      Ten-instruction `SHFL.SYNC.BFLY` + `FADD` reduction tree.
  """
  nodes: list[NvidiaSassNode] = []
  pt = NvidiaSassRegister(name="PT")
  clamp = NvidiaSassImmediate(value=0x1F, is_hex=True)
  for delta in _WARP_BUTTERFLY_OFFSETS:
    nodes.append(
      NvidiaSassInstruction(
        opcode="SHFL.SYNC.BFLY",
        operands=[pt, r_peer, r_acc, NvidiaSassImmediate(value=delta, is_hex=True), clamp],
      )
    )
    nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_acc, r_acc, r_peer]))
  return nodes


def emit_warp_butterfly_max(
  r_max: NvidiaSassRegister,
  r_peer: NvidiaSassRegister,
) -> list[NvidiaSassNode]:
  """Emit a 32-lane warp butterfly max reduction via ``SHFL.SYNC.BFLY`` and ``FMNMX``.

  Args:
      r_max: Maximum accumulator GPR reduced across all 32 warp lanes.
      r_peer: Scratch GPR receiving the shuffled peer value.

  Returns:
      Ten-instruction `SHFL.SYNC.BFLY` + `FMNMX` reduction tree.
  """
  nodes: list[NvidiaSassNode] = []
  pt = NvidiaSassRegister(name="PT")
  not_pt = NvidiaSassPredicate(name="PT", negated=True, is_guard=False)
  clamp = NvidiaSassImmediate(value=0x1F, is_hex=True)
  for delta in _WARP_BUTTERFLY_OFFSETS:
    nodes.append(
      NvidiaSassInstruction(
        opcode="SHFL.SYNC.BFLY",
        operands=[pt, r_peer, r_max, NvidiaSassImmediate(value=delta, is_hex=True), clamp],
      )
    )
    nodes.append(NvidiaSassInstruction(opcode="FMNMX", operands=[r_max, r_max, r_peer, not_pt]))
  return nodes


def expand_mean(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for Mean reduction with 64-bit pointers and `SHFL.SYNC.BFLY`.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Operation metadata (expects ``"elements"`` key).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions for the mean reduction kernel.
  """
  nodes: list[NvidiaSassNode] = []
  r_acc = allocator.get_register(node_id)
  r_counter = allocator.allocate_temp()
  r_val = allocator.allocate_temp()
  r_ptr_lo, r_ptr_hi = allocate_64bit_gpr_pair(allocator)
  base_ptr = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_MEAN_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)
  limit = _int_attr(metadata, "elements", 128)

  nodes.append(NvidiaSassComment(text=f"BEGIN Mean ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_counter, NvidiaSassRegister(name="RZ")]))
  nodes.extend(emit_64bit_ptr_init(r_ptr_lo, r_ptr_hi, base_ptr))

  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=as_addr64_reg(r_ptr_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_acc, r_acc, r_val]))
  nodes.extend(emit_64bit_ptr_advance(r_ptr_lo, r_ptr_hi, 4))
  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_counter, r_counter, NvidiaSassImmediate(value=1), NvidiaSassRegister(name="RZ")]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[
        p_dest,
        NvidiaSassRegister(name="PT"),
        r_counter,
        NvidiaSassImmediate(value=limit),
        NvidiaSassRegister(name="PT"),
      ],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[l_loop_ref], predicate=p_guard))

  nodes.extend(emit_warp_butterfly_sum(r_acc, r_val))
  inv_count = 1.0 / limit if limit > 0 else 0.0
  r_inv = allocator.allocate_temp()
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_inv, NvidiaSassImmediate(value=inv_count)]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_acc, r_acc, r_inv]))
  nodes.append(NvidiaSassComment(text=f"END Mean ({node_id})"))
  return nodes


def expand_batchnorm2d(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for BatchNorm2d with aligned 64-bit pointers and ``MUFU.RSQ``.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration (``eps``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing inference BatchNorm2d.
  """
  nodes: list[NvidiaSassNode] = []

  r_dst = allocator.get_register(node_id)
  r_val = allocator.allocate_temp()
  r_mean = allocator.allocate_temp()
  r_var = allocator.allocate_temp()
  r_gamma = allocator.allocate_temp()
  r_beta = allocator.allocate_temp()
  r_inv_std = allocator.allocate_temp()

  r_base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  r_ptr_x_lo, r_ptr_x_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_m_lo, _ = allocate_64bit_gpr_pair(allocator)
  r_ptr_v_lo, _ = allocate_64bit_gpr_pair(allocator)
  r_ptr_g_lo, _ = allocate_64bit_gpr_pair(allocator)
  r_ptr_b_lo, _ = allocate_64bit_gpr_pair(allocator)

  eps = _float_attr(metadata, "eps", 1e-5)

  nodes.append(NvidiaSassComment(text=f"BEGIN BatchNorm2d ({node_id})"))
  nodes.extend(emit_64bit_ptr_init(r_ptr_x_lo, r_ptr_x_hi, r_base_x))
  nodes.append(
    NvidiaSassInstruction(
      opcode="ULDC.64", operands=[NvidiaSassRegister(name="UR4"), NvidiaSassMemory(base="c[0x0]", offset=0x168)]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IMAD.WIDE",
      operands=[
        r_ptr_m_lo,
        NvidiaSassRegister(name="R0"),
        NvidiaSassImmediate(value=4, is_hex=True),
        NvidiaSassRegister(name="UR4"),
      ],
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="ULDC.64", operands=[NvidiaSassRegister(name="UR6"), NvidiaSassMemory(base="c[0x0]", offset=0x170)]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IMAD.WIDE",
      operands=[
        r_ptr_v_lo,
        NvidiaSassRegister(name="R0"),
        NvidiaSassImmediate(value=4, is_hex=True),
        NvidiaSassRegister(name="UR6"),
      ],
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="ULDC.64", operands=[NvidiaSassRegister(name="UR8"), NvidiaSassMemory(base="c[0x0]", offset=0x178)]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IMAD.WIDE",
      operands=[
        r_ptr_g_lo,
        NvidiaSassRegister(name="R0"),
        NvidiaSassImmediate(value=4, is_hex=True),
        NvidiaSassRegister(name="UR8"),
      ],
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="ULDC.64", operands=[NvidiaSassRegister(name="UR10"), NvidiaSassMemory(base="c[0x0]", offset=0x180)]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IMAD.WIDE",
      operands=[
        r_ptr_b_lo,
        NvidiaSassRegister(name="R0"),
        NvidiaSassImmediate(value=4, is_hex=True),
        NvidiaSassRegister(name="UR10"),
      ],
    )
  )

  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=as_addr64_reg(r_ptr_x_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_mean, NvidiaSassMemory(base=as_addr64_reg(r_ptr_m_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_var, NvidiaSassMemory(base=as_addr64_reg(r_ptr_v_lo))]))
  nodes.append(
    NvidiaSassInstruction(opcode="LDG.E", operands=[r_gamma, NvidiaSassMemory(base=as_addr64_reg(r_ptr_g_lo))])
  )
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_beta, NvidiaSassMemory(base=as_addr64_reg(r_ptr_b_lo))]))

  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_var, r_var, NvidiaSassImmediate(value=eps)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RSQ", operands=[r_inv_std, r_var]))

  r_temp1 = allocator.allocate_temp()
  nodes.append(
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[r_temp1, r_val, NvidiaSassRegister(name=r_mean.name, negated=True)],
    )
  )

  r_scale = allocator.allocate_temp()
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_scale, r_gamma, r_inv_std]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_dst, r_temp1, r_scale, r_beta]))

  nodes.append(NvidiaSassComment(text=f"END BatchNorm2d ({node_id})"))
  return nodes


def expand_layernorm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate a warp-cooperative LayerNorm SASS kernel (`SHFL.SYNC.BFLY` mean/variance + `MUFU.RSQ`).

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration (`eps`, `normalized_shape`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of SASS instructions implementing warp-reduced LayerNorm.
  """
  r_dst = allocator.get_register(node_id)
  r_x = allocator.allocate_temp()
  r_mean = allocator.allocate_temp()
  r_var = allocator.allocate_temp()
  r_peer = allocator.allocate_temp()
  r_ptr_lo, r_ptr_hi = allocate_64bit_gpr_pair(allocator)
  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  eps = _float_attr(metadata, "eps", 1e-5)
  inv_lanes = 1.0 / 32.0

  nodes: list[NvidiaSassNode] = [NvidiaSassComment(text=f"BEGIN LayerNorm ({node_id})")]
  nodes.extend(emit_64bit_ptr_init(r_ptr_lo, r_ptr_hi, base_x))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=as_addr64_reg(r_ptr_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_mean, r_x]))
  nodes.extend(emit_warp_butterfly_sum(r_mean, r_peer))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_mean, r_mean, NvidiaSassImmediate(value=inv_lanes)]))
  nodes.append(
    NvidiaSassInstruction(opcode="FADD", operands=[r_dst, r_x, NvidiaSassRegister(name=r_mean.name, negated=True)])
  )
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_var, r_dst, r_dst]))
  nodes.extend(emit_warp_butterfly_sum(r_var, r_peer))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_var, r_var, NvidiaSassImmediate(value=inv_lanes)]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_var, r_var, NvidiaSassImmediate(value=eps)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RSQ", operands=[r_var, r_var]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_dst, r_var]))
  nodes.append(NvidiaSassComment(text=f"END LayerNorm ({node_id})"))
  return nodes


def expand_rmsnorm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate a warp-cooperative RMSNorm SASS kernel (`SHFL.SYNC.BFLY` sum-of-squares + `MUFU.RSQ`).

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration (`eps`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of SASS instructions implementing warp-reduced RMSNorm.
  """
  r_dst = allocator.get_register(node_id)
  r_x = allocator.allocate_temp()
  r_ms = allocator.allocate_temp()
  r_peer = allocator.allocate_temp()
  r_ptr_lo, r_ptr_hi = allocate_64bit_gpr_pair(allocator)
  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  eps = _float_attr(metadata, "eps", 1e-6)

  nodes: list[NvidiaSassNode] = [NvidiaSassComment(text=f"BEGIN RMSNorm ({node_id})")]
  nodes.extend(emit_64bit_ptr_init(r_ptr_lo, r_ptr_hi, base_x))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=as_addr64_reg(r_ptr_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_ms, r_x, r_x]))
  nodes.extend(emit_warp_butterfly_sum(r_ms, r_peer))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_ms, r_ms, NvidiaSassImmediate(value=1.0 / 32.0)]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_ms, r_ms, NvidiaSassImmediate(value=eps)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RSQ", operands=[r_ms, r_ms]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_x, r_ms]))
  nodes.append(NvidiaSassComment(text=f"END RMSNorm ({node_id})"))
  return nodes


def expand_softmax(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate an online numerically-stable warp Softmax kernel (`FMNMX` max + `MUFU.EX2` + `SHFL.SYNC.BFLY`).

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of SASS instructions implementing warp-cooperative Softmax.
  """
  _ = metadata
  r_dst = allocator.get_register(node_id)
  r_x = allocator.allocate_temp()
  r_max = allocator.allocate_temp()
  r_sum = allocator.allocate_temp()
  r_peer = allocator.allocate_temp()
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")

  nodes: list[NvidiaSassNode] = [
    NvidiaSassComment(text=f"BEGIN Softmax ({node_id})"),
    NvidiaSassInstruction(opcode="MOV", operands=[r_x, in_reg]),
    NvidiaSassInstruction(opcode="MOV", operands=[r_max, r_x]),
  ]
  nodes.extend(emit_warp_butterfly_max(r_max, r_peer))
  nodes.append(
    NvidiaSassInstruction(opcode="FADD", operands=[r_dst, r_x, NvidiaSassRegister(name=r_max.name, negated=True)])
  )
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_dst, NvidiaSassImmediate(value=1.442695)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.EX2", operands=[r_dst, r_dst]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_sum, r_dst]))
  nodes.extend(emit_warp_butterfly_sum(r_sum, r_peer))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RCP", operands=[r_sum, r_sum]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_dst, r_sum]))
  nodes.append(NvidiaSassComment(text=f"END Softmax ({node_id})"))
  return nodes
