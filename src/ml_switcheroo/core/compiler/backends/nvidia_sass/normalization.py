"""NVIDIA SASS Macros for normalization and mean reduction."""

import typing

from ml_switcheroo_ir import AttributeValue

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


def expand_mean(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for a Mean reduction loop.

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
  r_ptr = allocator.allocate_temp()
  base_ptr = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_MEAN_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)
  limit = _int_attr(metadata, "elements", 128)

  nodes.append(NvidiaSassComment(text=f"BEGIN Mean ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_counter, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr, base_ptr]))
  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=r_ptr)]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_acc, r_acc, r_val]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr, r_ptr, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
    )
  )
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
  """Generate the NVIDIA_SASS assembly kernel for BatchNorm2d with ``MUFU.RSQ`` and ``val - mean``.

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

  r_base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  r_base_mean = NvidiaSassRegister(name="R4")
  r_base_var = NvidiaSassRegister(name="R5")
  r_base_gamma = NvidiaSassRegister(name="R6")
  r_base_beta = NvidiaSassRegister(name="R7")

  eps = _float_attr(metadata, "eps", 1e-5)

  nodes.append(NvidiaSassComment(text=f"BEGIN BatchNorm2d ({node_id})"))

  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=r_base_x)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_mean, NvidiaSassMemory(base=r_base_mean)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_var, NvidiaSassMemory(base=r_base_var)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_gamma, NvidiaSassMemory(base=r_base_gamma)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_beta, NvidiaSassMemory(base=r_base_beta)]))

  # inv_std = 1.0 / sqrt(var + eps) via MUFU.RSQ
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_var, r_var, NvidiaSassImmediate(value=eps)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.RSQ", operands=[r_inv_std, r_var]))

  # val_centered = val - mean (negated mean register operand)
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
