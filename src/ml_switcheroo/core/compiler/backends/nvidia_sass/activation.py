"""NVIDIA SASS Macros for pointwise activation functions with explicit ``MUFU.<subop>`` modifiers."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassNode,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol


def expand_relu(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for ReLU using ``FMAX(x, RZ)``.

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node (used for output reg).
      metadata: Layer metadata.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing ReLU.
  """
  _ = metadata
  nodes: list[NvidiaSassNode] = []
  r_dst = allocator.get_register(node_id)
  r_src = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  nodes.append(NvidiaSassComment(text=f"BEGIN ReLU ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="FMAX", operands=[r_dst, r_src, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassComment(text=f"END ReLU ({node_id})"))
  return nodes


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
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")

  nodes.append(NvidiaSassComment(text=f"BEGIN Sigmoid ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_src, in_reg]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_tmp, r_src, NvidiaSassImmediate(value=-1.442695)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.EX2", operands=[r_tmp, r_tmp]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_tmp, r_tmp, NvidiaSassImmediate(value=1.0)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RCP", operands=[r_dst, r_tmp]))
  nodes.append(NvidiaSassComment(text=f"END Sigmoid ({node_id})"))
  return nodes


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
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")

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
  in_reg = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")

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
