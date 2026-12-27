"""RDNA Macros for ReLU VALU execution and transcendental activation escape hatches."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.rdna.misc import build_rdna_escape_hatch
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaImmediate,
  RdnaInstruction,
  RdnaNode,
  RdnaReg,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol


def expand_relu(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Generate the RDNA assembly kernel for ReLU via ``v_max_f32(x, 0)``.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing ReLU.
  """
  _ = metadata
  nodes: list[RdnaNode] = []
  r_dst = allocator.get_register(node_id)
  r_src = input_regs[0] if input_regs else allocator.allocate_temp()
  nodes.append(RdnaComment(text=f"BEGIN ReLU ({node_id})"))
  nodes.append(RdnaInstruction(opcode="v_max_f32", operands=[r_dst, r_src, RdnaImmediate(value=0)]))
  nodes.append(RdnaComment(text=f"END ReLU ({node_id})"))
  return nodes


def expand_gelu(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for GELU on RDNA instead of a ``0.5 * x`` stub.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "GELU",
    node_id,
    reason="GELU transcendental erf/tanh polynomial lowering is not auto-emitted as a single RDNA macro.",
    hint="Lower fast GELU via v_mul_f32 (-1.702 * log2(e)), v_exp_f32, v_add_f32 1.0, v_rcp_f32, and v_mul_f32.",
  )


def expand_silu(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for SiLU on RDNA instead of a ``0.5 * x`` stub.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "SiLU",
    node_id,
    reason="SiLU (x * sigmoid(x)) transcendental VALU sequence is not auto-emitted in RDNA macro synthesis.",
    hint="Compute v_mul_f32 tmp, x, -1.442695; v_exp_f32 tmp, tmp; v_add_f32 tmp, 1.0, tmp; v_rcp_f32 tmp, tmp; v_mul_f32 dst, x, tmp.",
  )


def expand_sigmoid(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for Sigmoid on RDNA instead of an identity ``v_mov_b32`` stub.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "Sigmoid",
    node_id,
    reason="Sigmoid requires base-2 exponentiation scaling (-log2(e)) + v_exp_f32 + v_rcp_f32 sequence.",
    hint="Emit v_mul_f32 tmp, src, -1.442695; v_exp_f32 tmp, tmp; v_add_f32 tmp, 1.0, tmp; v_rcp_f32 dst, tmp.",
  )


def expand_tanh(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for Tanh on RDNA instead of an identity ``v_mov_b32`` stub.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "Tanh",
    node_id,
    reason="RDNA lacks a single-instruction hardware v_tanh_f32 opcode (unlike NVIDIA MUFU.TANH).",
    hint="Compute tanh(x) = 1 - 2 / (exp2(2 * x * log2(e)) + 1) using v_exp_f32 and v_rcp_f32.",
  )


def expand_softmax(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for Softmax on RDNA instead of an identity ``v_mov_b32`` stub.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "Softmax",
    node_id,
    reason="Numerically stable Softmax requires two cross-lane wave32/wave64 reductions (max and sum-exp).",
    hint="Implement DPP wave_shr / ds_permute_b32 max-reduction, v_exp_f32(x - max), sum-reduction, and v_rcp_f32.",
  )
