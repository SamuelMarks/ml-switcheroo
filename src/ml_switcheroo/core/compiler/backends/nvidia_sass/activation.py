"""NVIDIA SASS Macros for pointwise activation functions (`FMNMX` and `MUFU.<subop>`)."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol


def expand_relu(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for ReLU via hardware-legal ``FMNMX Rd, Ra, RZ, !PT;``.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer metadata.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing ReLU (`max(x, 0.0)`).
  """
  _ = metadata
  nodes: list[NvidiaSassNode] = []
  r_dst = allocator.get_register(node_id)
  r_src = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  not_pt = NvidiaSassPredicate(name="PT", negated=True, is_guard=False)
  nodes.append(NvidiaSassComment(text=f"BEGIN ReLU ({node_id})"))
  nodes.append(
    NvidiaSassInstruction(
      opcode="FMNMX",
      operands=[r_dst, r_src, NvidiaSassRegister(name="RZ"), not_pt],
    )
  )
  nodes.append(NvidiaSassComment(text=f"END ReLU ({node_id})"))
  return nodes


def expand_leakyrelu(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for LeakyReLU via ``FSETP.LT.AND`` and predicated ``FMUL``.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration (`negative_slope`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing `x if x >= 0 else negative_slope * x`.
  """
  raw_slope = metadata.get("negative_slope", 0.01)
  slope = float(raw_slope) if isinstance(raw_slope, (int, float, str)) else 0.01

  r_dst = allocator.get_register(node_id)
  r_src = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  p_neg = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  pt = NvidiaSassRegister(name="PT")
  rz = NvidiaSassRegister(name="RZ")

  return [
    NvidiaSassComment(text=f"BEGIN LeakyReLU ({node_id})"),
    NvidiaSassInstruction(opcode="MOV", operands=[r_dst, r_src]),
    NvidiaSassInstruction(opcode="FSETP.LT.AND", operands=[p_neg, pt, r_src, rz, pt]),
    NvidiaSassInstruction(
      opcode="FMUL",
      operands=[r_dst, r_src, NvidiaSassImmediate(value=slope)],
      predicate=p_guard,
    ),
    NvidiaSassComment(text=f"END LeakyReLU ({node_id})"),
  ]


def expand_sigmoid(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for Sigmoid via ``MUFU.EX2`` and ``MUFU.RCP``.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing ``1 / (1 + exp2(-x * log2(e)))``.
  """
  _ = metadata
  nodes: list[NvidiaSassNode] = []
  r_dst = allocator.get_register(node_id)
  r_src = allocator.allocate_temp()
  r_tmp = allocator.allocate_temp()
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")

  nodes.append(NvidiaSassComment(text=f"BEGIN Sigmoid ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_src, in_reg]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_tmp, r_src, NvidiaSassImmediate(value=-1.442695)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.EX2", operands=[r_tmp, r_tmp]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_tmp, r_tmp, NvidiaSassImmediate(value=1.0)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RCP", operands=[r_dst, r_tmp]))
  nodes.append(NvidiaSassComment(text=f"END Sigmoid ({node_id})"))
  return nodes


def expand_silu(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for SiLU / Swish (`x * sigmoid(x)`).

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing ``x / (1 + exp2(-x * log2(e)))``.
  """
  _ = metadata
  r_dst = allocator.get_register(node_id)
  r_src = allocator.allocate_temp()
  r_tmp = allocator.allocate_temp()
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")

  return [
    NvidiaSassComment(text=f"BEGIN SiLU ({node_id})"),
    NvidiaSassInstruction(opcode="MOV", operands=[r_src, in_reg]),
    NvidiaSassInstruction(opcode="FMUL", operands=[r_tmp, r_src, NvidiaSassImmediate(value=-1.442695)]),
    NvidiaSassInstruction(opcode="MUFU.EX2", operands=[r_tmp, r_tmp]),
    NvidiaSassInstruction(opcode="FADD", operands=[r_tmp, r_tmp, NvidiaSassImmediate(value=1.0)]),
    NvidiaSassInstruction(opcode="MUFU.RCP", operands=[r_tmp, r_tmp]),
    NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_src, r_tmp]),
    NvidiaSassComment(text=f"END SiLU ({node_id})"),
  ]


def expand_tanh(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for Tanh via ``MUFU.TANH``.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing ``MUFU.TANH``.
  """
  _ = metadata
  nodes: list[NvidiaSassNode] = []
  r_dst = allocator.get_register(node_id)
  r_src = allocator.allocate_temp()
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")

  nodes.append(NvidiaSassComment(text=f"BEGIN Tanh ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_src, in_reg]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_dst, r_src]))
  nodes.append(NvidiaSassComment(text=f"END Tanh ({node_id})"))
  return nodes


def expand_gelu(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for GELU via ``x * sigmoid(1.702 * x)`` (`MUFU.EX2`/`MUFU.RCP`).

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing fast GELU approximation.
  """
  _ = metadata
  nodes: list[NvidiaSassNode] = []
  r_dst = allocator.get_register(node_id)
  r_src = allocator.allocate_temp()
  r_tmp = allocator.allocate_temp()
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")

  nodes.append(NvidiaSassComment(text=f"BEGIN GELU ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_src, in_reg]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_tmp, r_src, NvidiaSassImmediate(value=1.702)]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_tmp, r_tmp, NvidiaSassImmediate(value=-1.442695)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.EX2", operands=[r_tmp, r_tmp]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_tmp, r_tmp, NvidiaSassImmediate(value=1.0)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RCP", operands=[r_tmp, r_tmp]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_src, r_tmp]))
  nodes.append(NvidiaSassComment(text=f"END GELU ({node_id})"))
  return nodes
