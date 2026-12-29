"""Hardware-Legal Wave32 VALU Activation Macros for AMD RDNA (`gfx1030` - `gfx1200`).

Implements pointwise nonlinear activations (`ReLU`, `LeakyReLU`, `Sigmoid`, `SiLU`,
`Tanh`, `GELU`) using `llvm-mc`-verified Wave32 VALU and transcendental sequences
where scalar/immediate literals occupy `src0` and VGPRs occupy `vsrc1`.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  GfxArchProfileSpec,
  resolve_gfx_profile_from_metadata,
)
from ml_switcheroo.core.compiler.backends.rdna.reduction import expand_softmax as expand_softmax
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaImmediate,
  RdnaInstruction,
  RdnaNode,
  RdnaReg,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol

# -log2(e) = -1.4426950408889634
_NEG_LOG2_E: float = -1.442695
# -2 * log2(e) = -2.8853900817779268
_NEG_TWO_LOG2_E: float = -2.88539
# -1.702 * log2(e) = -2.455466959593016
_NEG_GELU_LOG2_E: float = -2.455467


def _resolve_profile_from_meta(metadata: typing.Mapping[str, AttributeValue] | None) -> GfxArchProfileSpec:
  """Extract the active `GfxArchProfileSpec` from macro `metadata`, defaulting to `gfx1030`.

  Args:
      metadata: Optional node attribute mapping carrying `'gfx_arch'`.

  Returns:
      Resolved `GfxArchProfileSpec`.
  """
  return resolve_gfx_profile_from_metadata(metadata)


def _as_single_vgpr(reg: RdnaReg) -> RdnaVGPR:
  """Project `reg` onto a 32-bit `RdnaVGPR` operand suitable for VALU `vsrc1`.

  Args:
      reg: Candidate `RdnaReg` operand.

  Returns:
      Single-dword `RdnaVGPR`.
  """
  if isinstance(reg, RdnaVGPR):
    return RdnaVGPR(index=reg.index, count=1)
  return RdnaVGPR(index=4, count=1)


def expand_relu(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `ReLU` via `v_max_f32` / `v_max_num_f32 v_dst, 0, v_src` (`0` in `src0`).

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`gfx_arch`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `ReLU`.
  """
  prof = _resolve_profile_from_meta(metadata)
  v_dst = _as_single_vgpr(allocator.get_register(node_id))
  v_src = _as_single_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  return [
    RdnaComment(text=f"BEGIN ReLU ({node_id})"),
    RdnaInstruction(opcode=prof.v_max_f32_op, operands=[v_dst, RdnaImmediate(value=0), v_src]),
    RdnaComment(text=f"END ReLU ({node_id})"),
  ]


def expand_leakyrelu(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `LeakyReLU` via `v_mul_f32`, `v_cmp_gt_f32`, and `v_cndmask_b32`.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary (`negative_slope` / `alpha`).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `LeakyReLU`.
  """
  meta = metadata or {}
  raw_slope = meta.get("negative_slope", meta.get("alpha", 0.01))
  slope = float(raw_slope) if isinstance(raw_slope, (int, float, str)) else 0.01

  v_dst = _as_single_vgpr(allocator.get_register(node_id))
  v_src = _as_single_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  v_scaled = _as_single_vgpr(allocator.allocate_temp())
  vcc_lo = RdnaSpecialReg(name="vcc_lo")
  return [
    RdnaComment(text=f"BEGIN LeakyReLU ({node_id})"),
    RdnaInstruction(opcode="v_mul_f32", operands=[v_scaled, RdnaImmediate(value=slope), v_src]),
    RdnaInstruction(opcode="v_cmp_gt_f32", operands=[vcc_lo, v_src, RdnaImmediate(value=0)]),
    RdnaInstruction(opcode="v_cndmask_b32", operands=[v_dst, v_scaled, v_src, vcc_lo]),
    RdnaComment(text=f"END LeakyReLU ({node_id})"),
  ]


def expand_sigmoid(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `Sigmoid` (`1 / (1 + exp2(-x * log2(e)))`) via `v_exp_f32` and `v_rcp_f32`.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `Sigmoid`.
  """
  _ = metadata
  v_dst = _as_single_vgpr(allocator.get_register(node_id))
  v_src = _as_single_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  v_tmp = _as_single_vgpr(allocator.allocate_temp())
  return [
    RdnaComment(text=f"BEGIN Sigmoid ({node_id})"),
    RdnaInstruction(opcode="v_mul_f32", operands=[v_tmp, RdnaImmediate(value=_NEG_LOG2_E), v_src]),
    RdnaInstruction(opcode="v_exp_f32", operands=[v_tmp, v_tmp]),
    RdnaInstruction(opcode="v_add_f32", operands=[v_tmp, RdnaImmediate(value=1.0), v_tmp]),
    RdnaInstruction(opcode="v_rcp_f32", operands=[v_dst, v_tmp]),
    RdnaComment(text=f"END Sigmoid ({node_id})"),
  ]


def expand_silu(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `SiLU` / `Swish` (`x * sigmoid(x)`) via `v_exp_f32`, `v_rcp_f32`, and `v_mul_f32`.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `SiLU`.
  """
  _ = metadata
  v_dst = _as_single_vgpr(allocator.get_register(node_id))
  v_src = _as_single_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  v_tmp = _as_single_vgpr(allocator.allocate_temp())
  return [
    RdnaComment(text=f"BEGIN SiLU ({node_id})"),
    RdnaInstruction(opcode="v_mul_f32", operands=[v_tmp, RdnaImmediate(value=_NEG_LOG2_E), v_src]),
    RdnaInstruction(opcode="v_exp_f32", operands=[v_tmp, v_tmp]),
    RdnaInstruction(opcode="v_add_f32", operands=[v_tmp, RdnaImmediate(value=1.0), v_tmp]),
    RdnaInstruction(opcode="v_rcp_f32", operands=[v_tmp, v_tmp]),
    RdnaInstruction(opcode="v_mul_f32", operands=[v_dst, v_src, v_tmp]),
    RdnaComment(text=f"END SiLU ({node_id})"),
  ]


def expand_tanh(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 `Tanh` (`2 * sigmoid(2x) - 1`) via `v_exp_f32`, `v_rcp_f32`, and `v_fmac_f32`.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `Tanh`.
  """
  _ = metadata
  v_dst = _as_single_vgpr(allocator.get_register(node_id))
  v_src = _as_single_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  v_tmp = _as_single_vgpr(allocator.allocate_temp())
  return [
    RdnaComment(text=f"BEGIN Tanh ({node_id})"),
    RdnaInstruction(opcode="v_mul_f32", operands=[v_tmp, RdnaImmediate(value=_NEG_TWO_LOG2_E), v_src]),
    RdnaInstruction(opcode="v_exp_f32", operands=[v_tmp, v_tmp]),
    RdnaInstruction(opcode="v_add_f32", operands=[v_tmp, RdnaImmediate(value=1.0), v_tmp]),
    RdnaInstruction(opcode="v_rcp_f32", operands=[v_tmp, v_tmp]),
    RdnaInstruction(opcode="v_mov_b32", operands=[v_dst, RdnaImmediate(value=-1.0)]),
    RdnaInstruction(opcode="v_fmac_f32", operands=[v_dst, RdnaImmediate(value=2.0), v_tmp]),
    RdnaComment(text=f"END Tanh ({node_id})"),
  ]


def expand_gelu(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Synthesize Wave32 fast `GELU` (`x * sigmoid(1.702 * x)`) via `v_exp_f32` and `v_rcp_f32`.

  Args:
      allocator: Register allocator managing VGPRs and SGPRs.
      node_id: Unique identifier for the operation node.
      metadata: Optional metadata dictionary.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes implementing `GELU`.
  """
  _ = metadata
  v_dst = _as_single_vgpr(allocator.get_register(node_id))
  v_src = _as_single_vgpr(input_regs[0] if input_regs else allocator.allocate_temp())
  v_tmp = _as_single_vgpr(allocator.allocate_temp())
  return [
    RdnaComment(text=f"BEGIN GELU ({node_id})"),
    RdnaInstruction(opcode="v_mul_f32", operands=[v_tmp, RdnaImmediate(value=_NEG_GELU_LOG2_E), v_src]),
    RdnaInstruction(opcode="v_exp_f32", operands=[v_tmp, v_tmp]),
    RdnaInstruction(opcode="v_add_f32", operands=[v_tmp, RdnaImmediate(value=1.0), v_tmp]),
    RdnaInstruction(opcode="v_rcp_f32", operands=[v_tmp, v_tmp]),
    RdnaInstruction(opcode="v_mul_f32", operands=[v_dst, v_src, v_tmp]),
    RdnaComment(text=f"END GELU ({node_id})"),
  ]
