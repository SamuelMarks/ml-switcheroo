"""NVIDIA SASS Macros for GEMM and attention escape hatches."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.nvidia_sass.misc import _int_attr, build_sass_escape_hatch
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


def expand_linear(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for a Linear Layer (Matrix-Vector Dot Product).

  Args:
      allocator: The register manager.
      node_id: Unique ID of the operation node.
      metadata: Attributes (``in_features``, ``out_features``, ``bias``).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of SASS instructions and labels.
  """
  nodes: list[NvidiaSassNode] = []

  r_acc = allocator.get_register(node_id)
  r_counter = allocator.allocate_temp()
  r_val_i = allocator.allocate_temp()
  r_val_w = allocator.allocate_temp()
  r_ptr_i = allocator.allocate_temp()
  r_ptr_w = allocator.allocate_temp()

  base_i = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  base_w = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R4")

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
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_i, base_i]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_w, base_w]))

  nodes.append(l_gemm_decl)
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_i, NvidiaSassMemory(base=r_ptr_i)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val_w, NvidiaSassMemory(base=r_ptr_w)]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_acc, r_val_i, r_val_w, r_acc]))

  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_i, r_ptr_i, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_w, r_ptr_w, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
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
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[l_gemm_ref], predicate=p_guard))

  if metadata.get("bias"):
    nodes.append(NvidiaSassComment(text="Add Bias"))
    r_bias_val = allocator.allocate_temp()
    r_bias_ptr = NvidiaSassRegister(name="R5")
    nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_bias_val, NvidiaSassMemory(base=r_bias_ptr)]))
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
    hint="Lower to FlashAttention-style tiled HMMA/FFMA + SHFL.SYNC + MUFU.EX2/RCP warp reductions.",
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
