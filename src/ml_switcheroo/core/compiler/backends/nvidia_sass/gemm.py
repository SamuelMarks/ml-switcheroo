"""NVIDIA SASS Macros for 64-bit pointer GEMM, Tensor Core dispatch, and attention escape hatches."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import (
  allocate_64bit_gpr_pair,
  as_addr64_reg,
  emit_64bit_ptr_advance,
  emit_64bit_ptr_init,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.misc import _int_attr, build_sass_escape_hatch
from ml_switcheroo.core.compiler.backends.nvidia_sass.tensor_core import (
  expand_hmma_gemm,
  expand_utcmma_gemm,
  expand_wgmma_gemm,
)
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


def _select_tensor_core_gemm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister],
) -> list[NvidiaSassNode] | None:
  """Dispatch `Linear` / `MatMul` to `HMMA`, `WGMMA`, or `UTCMMA` when Tensor Core lowering is requested.

  Args:
      allocator: Active register allocator.
      node_id: Logical node identifier.
      metadata: Node attributes (`tensor_core`, `sm_arch`).
      input_regs: Incoming source registers.

  Returns:
      Tensor Core instruction sequence if enabled in `metadata`, else `None`.
  """
  raw_tc = metadata.get("tensor_core", metadata.get("use_tensor_cores", ""))
  tc_mode = str(raw_tc).strip().lower()
  if not tc_mode or tc_mode in ("false", "0", "none", "off"):
    return None
  sm_arch = str(metadata.get("sm_arch", "sm_80")).strip().lower().rstrip("a")
  if tc_mode == "utcmma" or (tc_mode in ("true", "1", "auto") and sm_arch == "sm_100"):
    return expand_utcmma_gemm(allocator, node_id, metadata, input_regs)
  if tc_mode == "wgmma" or (tc_mode in ("true", "1", "auto") and sm_arch == "sm_90"):
    return expand_wgmma_gemm(allocator, node_id, metadata, input_regs)
  return expand_hmma_gemm(allocator, node_id, metadata, input_regs)


def expand_linear(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for a Linear Layer with aligned 64-bit pointers (or Tensor Cores).

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Attributes (``in_features``, ``out_features``, ``bias``, ``tensor_core``, ``sm_arch``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of SASS instructions and labels.
  """
  tc_nodes = _select_tensor_core_gemm(allocator, node_id, metadata, input_regs)
  if tc_nodes is not None:
    return tc_nodes

  nodes: list[NvidiaSassNode] = []

  r_acc = allocator.get_register(node_id)
  r_counter = allocator.allocate_temp()
  r_val_i = allocator.allocate_temp()
  r_val_w = allocator.allocate_temp()
  r_ptr_i_lo, r_ptr_i_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_w_lo, r_ptr_w_hi = allocate_64bit_gpr_pair(allocator)

  base_i = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  base_w = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")

  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_GEMM_{node_id}"
  l_gemm_decl = NvidiaSassLabel(name=loop_name)
  l_gemm_ref = NvidiaSassLabelRef(name=loop_name)

  limit = _int_attr(metadata, "in_features", _int_attr(metadata, "input_dims", 128))
  out_features = _int_attr(metadata, "out_features", 0)

  nodes.append(NvidiaSassComment(text=f"BEGIN Linear ({node_id})"))
  if ("in_features" in metadata or "input_dims" in metadata) and (
    "runtime_comment" in metadata or "num_elements" in metadata
  ):
    nodes.append(NvidiaSassComment(text=f"[on-device shape] in_features={limit}, out_features={out_features}"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_counter, NvidiaSassRegister(name="RZ")]))
  nodes.extend(emit_64bit_ptr_init(r_ptr_i_lo, r_ptr_i_hi, base_i))
  if len(input_regs) <= 1:
    nodes.append(
      NvidiaSassInstruction(
        opcode="ULDC.64",
        operands=[NvidiaSassRegister(name="UR6"), NvidiaSassMemory(base="c[0x0]", offset=0x168)],
      )
    )
    nodes.append(
      NvidiaSassInstruction(
        opcode="IMAD.WIDE",
        operands=[
          r_ptr_w_lo,
          NvidiaSassRegister(name="R0"),
          NvidiaSassImmediate(value=limit * 4, is_hex=True),
          NvidiaSassRegister(name="UR6"),
        ],
      )
    )
  else:
    nodes.extend(emit_64bit_ptr_init(r_ptr_w_lo, r_ptr_w_hi, base_w))

  nodes.append(l_gemm_decl)
  nodes.append(
    NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_i, NvidiaSassMemory(base=as_addr64_reg(r_ptr_i_lo))])
  )
  nodes.append(
    NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_w, NvidiaSassMemory(base=as_addr64_reg(r_ptr_w_lo))])
  )
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_acc, r_val_i, r_val_w, r_acc]))

  nodes.extend(emit_64bit_ptr_advance(r_ptr_i_lo, r_ptr_i_hi, 4))
  nodes.extend(emit_64bit_ptr_advance(r_ptr_w_lo, r_ptr_w_hi, 4))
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
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[l_gemm_ref], predicate=p_guard))

  if metadata.get("bias"):
    nodes.append(NvidiaSassComment(text="Add Bias"))
    r_bias_val = allocator.allocate_temp()
    r_bias_lo, _ = allocate_64bit_gpr_pair(allocator)
    nodes.append(
      NvidiaSassInstruction(
        opcode="ULDC.64",
        operands=[NvidiaSassRegister(name="UR8"), NvidiaSassMemory(base="c[0x0]", offset=0x170)],
      )
    )
    nodes.append(
      NvidiaSassInstruction(
        opcode="IMAD.WIDE",
        operands=[
          r_bias_lo,
          NvidiaSassRegister(name="R0"),
          NvidiaSassImmediate(value=4, is_hex=True),
          NvidiaSassRegister(name="UR8"),
        ],
      )
    )
    nodes.append(
      NvidiaSassInstruction(opcode="LDG.E", operands=[r_bias_val, NvidiaSassMemory(base=as_addr64_reg(r_bias_lo))])
    )
    nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_acc, r_acc, r_bias_val]))

  nodes.append(NvidiaSassComment(text=f"END Linear ({node_id})"))
  return nodes


def expand_multiheadattention(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for MultiheadAttention in SASS.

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
    "MultiheadAttention",
    node_id,
    reason="MultiheadAttention requires Q/K/V GEMM projections, online warp-softmax reduction, and shared-memory tiling.",
    hint="Lower to FlashAttention-style tiled HMMA/WGMMA + SHFL.SYNC + MUFU.EX2/RCP warp reductions.",
  )


def expand_transformer(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for a composite Transformer block in SASS.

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
    "Transformer",
    node_id,
    reason="Composite Transformer block spans multiple fused kernels (LayerNorm, MHA, MLP, residual barriers).",
    hint="Decompose Transformer into constituent Linear, LayerNorm, Attention, and GELU kernels before SASS emission.",
  )


def expand_transformerencoder(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for TransformerEncoder in SASS.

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
    "TransformerEncoder",
    node_id,
    reason="TransformerEncoder stack requires multi-kernel launch orchestration not expressible as a single SASS block.",
    hint="Unroll encoder layers into explicit GEMM, LayerNorm, and FlashAttention kernels.",
  )


def expand_transformerdecoder(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an honest ``EscapeHatch`` block for TransformerDecoder in SASS.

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
    "TransformerDecoder",
    node_id,
    reason="TransformerDecoder stack with causal/cross-attention KV-cache cannot be emitted as a single SASS macro.",
    hint="Unroll causal self-attention, cross-attention, and FFN sublayers into separate kernels.",
  )
