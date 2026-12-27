"""RDNA Macros for Linear GEMM loops and linear-algebra escape hatches."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.rdna.conv import (
  _alloc_ptr_reg,
  _low_vgpr,
  _ScalarRegisterAllocatorProtocol,
)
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
)
from ml_switcheroo.core.compiler.isa.allocator import RegisterAllocatorProtocol


def expand_linear(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Generate the RDNA assembly kernel for a Linear Layer with 64-bit pointer pairs and bias load.

  Args:
      allocator: Register allocator managing VGPRs, 64-bit VGPR pairs, and SGPRs.
      node_id: Unique identifier for the linear operation node.
      metadata: Configuration details (``in_features``, ``out_features``, ``bias``).
      input_regs: Resolved incoming source register operands.

  Returns:
      List of RDNA CST nodes representing the compiled linear layer loop.
  """
  nodes: list[RdnaNode] = []

  v_acc = allocator.get_register(node_id)
  alloc_scalar = (
    allocator.allocate_scalar_temp if isinstance(allocator, _ScalarRegisterAllocatorProtocol) else allocator.allocate_temp
  )
  s_idx = alloc_scalar()
  v_val_i = allocator.allocate_temp()
  v_val_w = allocator.allocate_temp()
  v_ptr_i = _alloc_ptr_reg(allocator)
  v_ptr_w = _alloc_ptr_reg(allocator)

  l_gemm = RdnaLabel(name=f"L_GEMM_{node_id}")
  raw_limit = metadata.get("in_features", metadata.get("input_dims", 128))
  limit = int(raw_limit) if isinstance(raw_limit, (int, float, str)) else 128
  raw_out = metadata.get("out_features", 0)
  out_features = int(raw_out) if isinstance(raw_out, (int, float, str)) else 0

  nodes.append(RdnaComment(text=f"BEGIN Linear ({node_id})"))
  if ("in_features" in metadata or "input_dims" in metadata) and (
    "runtime_comment" in metadata or "num_elements" in metadata
  ):
    nodes.append(RdnaComment(text=f"[on-device shape] in_features={limit}, out_features={out_features}"))
  nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[v_acc, RdnaImmediate(value=0)]))
  if input_regs:
    nodes.append(RdnaInstruction(opcode="v_mov_b32", operands=[_low_vgpr(v_ptr_i), _low_vgpr(input_regs[0])]))
  nodes.append(RdnaInstruction(opcode="s_mov_b32", operands=[s_idx, RdnaImmediate(value=0)]))

  nodes.append(l_gemm)
  nodes.append(
    RdnaInstruction(opcode="global_load_dword", operands=[v_val_i, RdnaMemory(base=v_ptr_i), RdnaModifier(name="off")])
  )
  nodes.append(
    RdnaInstruction(opcode="global_load_dword", operands=[v_val_w, RdnaMemory(base=v_ptr_w), RdnaModifier(name="off")])
  )

  nodes.append(RdnaInstruction(opcode="s_waitcnt", operands=[RdnaModifier(name="vmcnt(0)")]))
  nodes.append(RdnaInstruction(opcode="v_fmac_f32", operands=[v_acc, v_val_i, v_val_w]))

  nodes.append(
    RdnaInstruction(opcode="v_add_u32", operands=[_low_vgpr(v_ptr_i), _low_vgpr(v_ptr_i), RdnaImmediate(value=4)])
  )
  nodes.append(
    RdnaInstruction(opcode="v_add_u32", operands=[_low_vgpr(v_ptr_w), _low_vgpr(v_ptr_w), RdnaImmediate(value=4)])
  )

  nodes.append(RdnaInstruction(opcode="s_add_i32", operands=[s_idx, s_idx, RdnaImmediate(value=1)]))
  nodes.append(RdnaInstruction(opcode="s_cmp_lt_i32", operands=[s_idx, RdnaImmediate(value=limit)]))
  nodes.append(RdnaInstruction(opcode="s_cbranch_scc1", operands=[RdnaLabelRef(name=l_gemm.name)]))

  if metadata.get("bias"):
    nodes.append(RdnaComment(text="Add Bias"))
    v_bias_ptr = _alloc_ptr_reg(allocator)
    v_bias = allocator.allocate_temp()
    nodes.append(
      RdnaInstruction(
        opcode="global_load_dword",
        operands=[v_bias, RdnaMemory(base=v_bias_ptr), RdnaModifier(name="off")],
      )
    )
    nodes.append(RdnaInstruction(opcode="s_waitcnt", operands=[RdnaModifier(name="vmcnt(0)")]))
    nodes.append(RdnaInstruction(opcode="v_add_f32", operands=[v_acc, v_acc, v_bias]))

  nodes.append(RdnaComment(text=f"END Linear ({node_id})"))
  return nodes


def expand_generic_linalg(
  allocator: RegisterAllocatorProtocol[RdnaReg],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue] | None = None,
  input_regs: typing.Sequence[RdnaReg] = (),
) -> list[RdnaNode]:
  """Emit an honest ``EscapeHatch`` block for general linear-algebra decompositions on RDNA.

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
    "LinAlg",
    node_id,
    reason="Dense linear-algebra decompositions (Cholesky/SVD/Solve) require rocSOLVER/rocBLAS multi-kernel calls.",
    hint="Dispatch through rocSOLVER or lower small fixed-size matrices into unrolled WMMA/v_fmac_f32 steps.",
  )
