"""RDNA Macros for reductions and normalizations emitting honest ``EscapeHatch`` diagnostics."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.rdna.misc import build_rdna_escape_hatch
from ml_switcheroo.core.compiler.frontends.rdna.cst import RdnaNode, RdnaReg
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol


def expand_layernorm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for LayerNorm on RDNA instead of a ``v_mov_b32`` stub.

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
    "LayerNorm",
    node_id,
    reason="LayerNorm requires cross-lane wavefront mean/variance DPP reductions and gamma/beta buffer loads.",
    hint="Reduce sum(x) and sum(x^2) across wave32 lanes via v_add_f32 DPP + ds_swizzle_b32, then apply v_rsq_f32.",
  )


def expand_rmsnorm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for RMSNorm on RDNA instead of a ``v_mov_b32`` stub.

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
    "RMSNorm",
    node_id,
    reason="RMSNorm requires cross-lane mean-square wave32 reduction and weight vector pointer bindings.",
    hint="Accumulate v_fmac_f32(x, x), reduce across wavefront lanes via DPP, add eps, and scale via v_rsq_f32.",
  )


def expand_batchnorm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for BatchNorm on RDNA instead of a ``v_mov_b32`` stub.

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
    "BatchNorm",
    node_id,
    reason="BatchNorm requires 4 per-channel parameter pointers (running_mean, running_var, gamma, beta) in kernargs.",
    hint="Load channel stats from 64-bit kernarg pointers and compute (x - mean) * v_rsq_f32(var + eps) * gamma + beta.",
  )


def expand_generic_norm(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for generic Normalization blocks on RDNA.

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
    "Norm",
    node_id,
    reason="Group/Instance normalization requires workgroup-wide LDS mean/variance reductions across channels.",
    hint="Stage partial sums into LDS (ds_write_b32 + s_barrier) and normalize with v_rsq_f32.",
  )


def expand_generic_reduction(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for wavefront reductions on RDNA.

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
    "Reduction",
    node_id,
    reason="Parallel axis reduction requires wave32 DPP butterfly reductions and LDS cross-wave aggregation.",
    hint="Use row_shr / wave_shr DPP modifiers followed by LDS reduction and s_waitcnt lgkmcnt(0).",
  )
