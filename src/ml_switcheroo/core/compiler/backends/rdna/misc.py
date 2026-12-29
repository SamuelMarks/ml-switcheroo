"""RDNA Macros for structural/stateful operations emitting honest ``EscapeHatch`` diagnostics."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaInstruction,
  RdnaNode,
  RdnaReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol
from ml_switcheroo.core.escape_hatch import EscapeHatch, EscapeHatchNotice, LineCommentSyntax


def build_rdna_escape_hatch(
  kind: str,
  node_id: str,
  reason: str,
  hint: str,
) -> list[RdnaNode]:
  """Build a ``BEGIN``/``END``-wrapped ``; <SWITCHEROO_FAILED_TO_TRANS>`` block for unsupported RDNA ops.

  Args:
      kind: Canonical operation or macro kind name.
      node_id: Logical node identifier.
      reason: Deterministic explanation of why single-lane RDNA synthesis cannot lower ``kind``.
      hint: Actionable completion hint for an RDNA/ROCm developer or LLM.

  Returns:
      List of ``RdnaComment`` nodes carrying provenance markers and the escape-hatch block.
  """
  notice = EscapeHatchNotice(
    source_construct=f"{kind} ({node_id})",
    target_dialect="rdna",
    reason=reason,
    hint=hint,
  )
  rendered = EscapeHatch.render_dialect_block(notice, LineCommentSyntax(";"))
  nodes: list[RdnaNode] = [RdnaComment(text=f"BEGIN {kind} ({node_id})")]
  for raw_line in rendered.splitlines():
    stripped = raw_line[2:] if raw_line.startswith("; ") else raw_line.lstrip("; ").strip()
    nodes.append(RdnaComment(text=stripped))
  nodes.append(RdnaComment(text=f"END {kind} ({node_id})"))
  return nodes


def expand_flatten(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Lower contiguous logical tensor ``Flatten`` to a zero-cost Wave32 ``v_mov_b32`` register alias.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      ``BEGIN``/``END``-wrapped ``v_mov_b32`` RDNA CST nodes.
  """
  _ = metadata
  raw_dst = allocator.get_register(node_id)
  v_dst = RdnaVGPR(index=raw_dst.index, count=1) if isinstance(raw_dst, RdnaVGPR) else RdnaVGPR(index=4, count=1)
  raw_src = input_regs[0] if input_regs else allocator.allocate_temp()
  v_src = RdnaVGPR(index=raw_src.index, count=1) if isinstance(raw_src, RdnaVGPR) else RdnaVGPR(index=4, count=1)
  return [
    RdnaComment(text=f"BEGIN Flatten ({node_id})"),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_dst, v_src]),
    RdnaComment(text=f"END Flatten ({node_id})"),
  ]


def expand_reshape(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Lower contiguous logical tensor ``Reshape`` to a zero-cost Wave32 ``v_mov_b32`` register alias.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      ``BEGIN``/``END``-wrapped ``v_mov_b32`` RDNA CST nodes.
  """
  _ = metadata
  raw_dst = allocator.get_register(node_id)
  v_dst = RdnaVGPR(index=raw_dst.index, count=1) if isinstance(raw_dst, RdnaVGPR) else RdnaVGPR(index=4, count=1)
  raw_src = input_regs[0] if input_regs else allocator.allocate_temp()
  v_src = RdnaVGPR(index=raw_src.index, count=1) if isinstance(raw_src, RdnaVGPR) else RdnaVGPR(index=4, count=1)
  return [
    RdnaComment(text=f"BEGIN Reshape ({node_id})"),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_dst, v_src]),
    RdnaComment(text=f"END Reshape ({node_id})"),
  ]


def expand_dropout(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for stochastic ``Dropout`` on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "Dropout",
    node_id,
    reason="Stochastic Dropout requires a Philox/Xoroshiro PRNG state buffer not bound in the RDNA kernel ABI.",
    hint="Pass a uniform random mask buffer in kernarg s[0:1] and mask via v_cmp_ge_f32 + v_cndmask_b32.",
  )


def expand_variable(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for host-allocated ``Variable`` state on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "Variable",
    node_id,
    reason="Persistent parameter Variable allocation is managed by the HIP/HSA host runtime.",
    hint="Load the 64-bit buffer pointer from kernarg segment s[0:1] via s_load_dwordx2.",
  )


def expand_transpose(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for strided ``transpose`` on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "transpose",
    node_id,
    reason="2D/N-D matrix transpose requires LDS (ds_write_b32 / ds_read_b32 + s_barrier) tile swizzling.",
    hint="Tile through Local Data Share (LDS) with +1 bank-conflict padding and s_waitcnt lgkmcnt(0).",
  )


def expand_adam(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for stateful ``adam`` optimizer steps on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "adam",
    node_id,
    reason="Adam optimizer step mutates persistent exp_avg and exp_avg_sq device buffers across steps.",
    hint="Implement a HIP/RDNA elementwise update kernel reading param, grad, m, and v 64-bit pointers.",
  )


def expand_l(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for unresolved ``l`` placeholder nodes on RDNA.

  Args:
      allocator: Register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``RdnaComment`` nodes carrying the escape-hatch block.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_rdna_escape_hatch(
    "l",
    node_id,
    reason="Unqualified layer placeholder 'l' lacks concrete RDNA ISA lowering semantics.",
    hint="Resolve the concrete operation type before RDNA synthesis.",
  )
