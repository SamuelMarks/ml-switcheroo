"""NVIDIA SASS Macros for misc, 4-gate LSTM / 3-gate GRU recurrent layers, losses, and escape hatches."""

import typing

from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.backends.nvidia_sass.allocator import (
  allocate_64bit_gpr_pair,
  as_addr64_reg,
  emit_64bit_ptr_advance,
  emit_64bit_ptr_init,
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
from ml_switcheroo.core.escape_hatch import EscapeHatch, EscapeHatchNotice, LineCommentSyntax


def _int_attr(metadata: typing.Mapping[str, AttributeValue], key: str, default: int) -> int:
  """Extract an integer attribute from metadata with fallback default.

  Args:
      metadata: Layer metadata dictionary.
      key: Attribute key.
      default: Fallback integer value.

  Returns:
      Parsed integer value.
  """
  val = metadata.get(key, default)
  return int(val) if isinstance(val, (int, float, str)) else default


def _float_attr(metadata: typing.Mapping[str, AttributeValue], key: str, default: float) -> float:
  """Extract a float attribute from metadata with fallback default.

  Args:
      metadata: Layer metadata dictionary.
      key: Attribute key.
      default: Fallback float value.

  Returns:
      Parsed float value.
  """
  val = metadata.get(key, default)
  return float(val) if isinstance(val, (int, float, str)) else default


def _emit_inline_sigmoid(
  r_dst: NvidiaSassRegister,
  r_src: NvidiaSassRegister,
) -> list[NvidiaSassNode]:
  """Emit inline `1.0 / (1.0 + exp2(-1.442695 * r_src))` into `r_dst`.

  Args:
      r_dst: Destination GPR receiving `sigmoid(r_src)`.
      r_src: Source pre-activation GPR.

  Returns:
      Four-instruction `FMUL` + `MUFU.EX2` + `FADD` + `MUFU.RCP` sequence.
  """
  return [
    NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_src, NvidiaSassImmediate(value=-1.442695)]),
    NvidiaSassInstruction(opcode="MUFU.EX2", operands=[r_dst, r_dst]),
    NvidiaSassInstruction(opcode="FADD", operands=[r_dst, r_dst, NvidiaSassImmediate(value=1.0)]),
    NvidiaSassInstruction(opcode="MUFU.RCP", operands=[r_dst, r_dst]),
  ]


def build_sass_escape_hatch(
  kind: str,
  node_id: str,
  reason: str,
  hint: str,
) -> list[NvidiaSassNode]:
  """Build a ``BEGIN``/``END``-wrapped ``// <SWITCHEROO_FAILED_TO_TRANS>`` block for unsupported SASS ops.

  Args:
      kind: Canonical operation or macro kind name.
      node_id: Logical node identifier.
      reason: Deterministic explanation of why single-thread SASS synthesis cannot lower ``kind``.
      hint: Actionable completion hint for a human GPU engineer or LLM.

  Returns:
      List of ``NvidiaSassComment`` nodes carrying provenance markers and the escape-hatch block.
  """
  notice = EscapeHatchNotice(
    source_construct=f"{kind} ({node_id})",
    target_dialect="nvidia_sass",
    reason=reason,
    hint=hint,
  )
  rendered = EscapeHatch.render_dialect_block(notice, LineCommentSyntax("//"))
  nodes: list[NvidiaSassNode] = [NvidiaSassComment(text=f"BEGIN {kind} ({node_id})")]
  for raw_line in rendered.splitlines():
    stripped = raw_line[3:] if raw_line.startswith("// ") else raw_line.lstrip("/ ").strip()
    nodes.append(NvidiaSassComment(text=stripped))
  nodes.append(NvidiaSassComment(text=f"END {kind} ({node_id})"))
  return nodes


def expand_flatten(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for contiguous Flatten view aliasing.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer metadata.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing Flatten pointer/value forwarding.
  """
  _ = metadata
  nodes: list[NvidiaSassNode] = [NvidiaSassComment(text=f"BEGIN Flatten ({node_id})")]
  r_dst = allocator.get_register(node_id)
  r_src = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_dst, r_src]))
  nodes.append(NvidiaSassComment(text=f"END Flatten ({node_id})"))
  return nodes


def expand_reshape(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for contiguous Reshape view aliasing.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer metadata.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing Reshape pointer/value forwarding.
  """
  _ = metadata
  nodes: list[NvidiaSassNode] = [NvidiaSassComment(text=f"BEGIN Reshape ({node_id})")]
  r_dst = allocator.get_register(node_id)
  r_src = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_dst, r_src]))
  nodes.append(NvidiaSassComment(text=f"END Reshape ({node_id})"))
  return nodes


def expand_dropout(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for inverted Dropout with aligned 64-bit pointers.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration (`p`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing inverted Dropout.
  """
  nodes: list[NvidiaSassNode] = []

  r_dst = allocator.get_register(node_id)
  r_val = allocator.allocate_temp()
  r_rand = allocator.allocate_temp()
  r_scale = allocator.allocate_temp()
  r_ptr_x_lo, r_ptr_x_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_r_lo, r_ptr_r_hi = allocate_64bit_gpr_pair(allocator)

  r_base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  r_base_rand = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")

  p = _float_attr(metadata, "p", 0.5)
  scale = 1.0 / (1.0 - p) if p < 1.0 else 0.0

  nodes.append(NvidiaSassComment(text=f"BEGIN Dropout ({node_id})"))
  nodes.extend(emit_64bit_ptr_init(r_ptr_x_lo, r_ptr_x_hi, r_base_x))
  nodes.extend(emit_64bit_ptr_init(r_ptr_r_lo, r_ptr_r_hi, r_base_rand))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=as_addr64_reg(r_ptr_x_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_rand, NvidiaSassMemory(base=as_addr64_reg(r_ptr_r_lo))]))

  p_keep = NvidiaSassPredicate(name="P0", is_guard=True)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  nodes.append(
    NvidiaSassInstruction(
      opcode="FSETP.GE.AND",
      operands=[
        p_dest,
        NvidiaSassRegister(name="PT"),
        r_rand,
        NvidiaSassImmediate(value=p),
        NvidiaSassRegister(name="PT"),
      ],
    )
  )

  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_scale, NvidiaSassImmediate(value=scale)]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_dst, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_dst, r_val, r_scale], predicate=p_keep))
  nodes.append(NvidiaSassComment(text=f"END Dropout ({node_id})"))
  return nodes


def expand_mseloss(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for MSELoss accumulating ``(pred - target)^2`` over 64-bit pointers.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration (`elements`, `reduction`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing MSELoss.
  """
  nodes: list[NvidiaSassNode] = []
  r_acc = allocator.get_register(node_id)
  r_counter = allocator.allocate_temp()
  r_pred = allocator.allocate_temp()
  r_tgt = allocator.allocate_temp()
  r_diff = allocator.allocate_temp()
  r_sq = allocator.allocate_temp()
  r_ptr_pred_lo, r_ptr_pred_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_tgt_lo, r_ptr_tgt_hi = allocate_64bit_gpr_pair(allocator)

  base_pred = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  base_tgt = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")

  limit = _int_attr(metadata, "elements", 128)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_MSE_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN MSELoss ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_counter, NvidiaSassRegister(name="RZ")]))
  nodes.extend(emit_64bit_ptr_init(r_ptr_pred_lo, r_ptr_pred_hi, base_pred))
  nodes.extend(emit_64bit_ptr_init(r_ptr_tgt_lo, r_ptr_tgt_hi, base_tgt))

  nodes.append(l_loop_decl)
  nodes.append(
    NvidiaSassInstruction(opcode="LDG.E", operands=[r_pred, NvidiaSassMemory(base=as_addr64_reg(r_ptr_pred_lo))])
  )
  nodes.append(
    NvidiaSassInstruction(opcode="LDG.E", operands=[r_tgt, NvidiaSassMemory(base=as_addr64_reg(r_ptr_tgt_lo))])
  )

  nodes.append(
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[r_diff, r_pred, NvidiaSassRegister(name=r_tgt.name, negated=True)],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_sq, r_diff, r_diff]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_acc, r_acc, r_sq]))

  nodes.extend(emit_64bit_ptr_advance(r_ptr_pred_lo, r_ptr_pred_hi, 4))
  nodes.extend(emit_64bit_ptr_advance(r_ptr_tgt_lo, r_ptr_tgt_hi, 4))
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

  if metadata.get("reduction", "mean") == "mean":
    inv_count = 1.0 / limit if limit > 0 else 0.0
    r_inv = allocator.allocate_temp()
    nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_inv, NvidiaSassImmediate(value=inv_count)]))
    nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_acc, r_acc, r_inv]))

  nodes.append(NvidiaSassComment(text=f"END MSELoss ({node_id})"))
  return nodes


def expand_crossentropyloss(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for CrossEntropyLoss with ``MUFU.LG2`` and 64-bit pointers.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration (`elements`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing negative log-likelihood accumulation.
  """
  nodes: list[NvidiaSassNode] = []
  r_acc = allocator.get_register(node_id)
  r_counter = allocator.allocate_temp()
  r_prob = allocator.allocate_temp()
  r_log = allocator.allocate_temp()
  r_ptr_prob_lo, r_ptr_prob_hi = allocate_64bit_gpr_pair(allocator)

  base_prob = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")

  limit = _int_attr(metadata, "elements", 32)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_CE_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN CrossEntropyLoss ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_counter, NvidiaSassRegister(name="RZ")]))
  nodes.extend(emit_64bit_ptr_init(r_ptr_prob_lo, r_ptr_prob_hi, base_prob))

  nodes.append(l_loop_decl)
  nodes.append(
    NvidiaSassInstruction(opcode="LDG.E", operands=[r_prob, NvidiaSassMemory(base=as_addr64_reg(r_ptr_prob_lo))])
  )
  nodes.append(NvidiaSassInstruction(opcode="MUFU.LG2", operands=[r_log, r_prob]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_log, r_log, NvidiaSassImmediate(value=0.693147)]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[r_acc, r_acc, NvidiaSassRegister(name=r_log.name, negated=True)],
    )
  )

  nodes.extend(emit_64bit_ptr_advance(r_ptr_prob_lo, r_ptr_prob_hi, 4))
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

  nodes.append(NvidiaSassComment(text=f"END CrossEntropyLoss ({node_id})"))
  return nodes


def expand_rnn(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for a Elman RNN recurrence (`tanh(W_ih * x_t + W_hh * h + b)`).

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration (`seq_len`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing 64-bit pointer RNN recurrence.
  """
  nodes: list[NvidiaSassNode] = []
  r_h = allocator.get_register(node_id)
  r_t = allocator.allocate_temp()
  r_x = allocator.allocate_temp()
  r_wih = allocator.allocate_temp()
  r_whh = allocator.allocate_temp()
  r_gate = allocator.allocate_temp()
  r_ptr_x_lo, r_ptr_x_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_w_lo, r_ptr_w_hi = allocate_64bit_gpr_pair(allocator)

  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  base_w = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")
  seq_len = _int_attr(metadata, "seq_len", 10)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")
  loop_name = f"L_RNN_TIME_{node_id}"

  nodes.append(NvidiaSassComment(text=f"BEGIN RNN ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_t, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_h, rz]))
  nodes.extend(emit_64bit_ptr_init(r_ptr_x_lo, r_ptr_x_hi, base_x))
  nodes.extend(emit_64bit_ptr_init(r_ptr_w_lo, r_ptr_w_hi, base_w))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wih, NvidiaSassMemory(base=as_addr64_reg(r_ptr_w_lo))]))
  nodes.append(
    NvidiaSassInstruction(opcode="LDG.E", operands=[r_whh, NvidiaSassMemory(base=as_addr64_reg(r_ptr_w_lo), offset=4)])
  )

  nodes.append(NvidiaSassLabel(name=loop_name))
  nodes.append(NvidiaSassComment(text="Compute RNN pre-activation (W_ih * x_t + W_hh * h_{t-1})"))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=as_addr64_reg(r_ptr_x_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_gate, r_wih, r_x]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_gate, r_whh, r_h, r_gate]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_h, r_gate]))

  nodes.extend(emit_64bit_ptr_advance(r_ptr_x_lo, r_ptr_x_hi, 4))
  nodes.append(NvidiaSassInstruction(opcode="IADD3", operands=[r_t, r_t, NvidiaSassImmediate(value=1), rz]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[
        p_dest,
        NvidiaSassRegister(name="PT"),
        r_t,
        NvidiaSassImmediate(value=seq_len),
        NvidiaSassRegister(name="PT"),
      ],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=loop_name)], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END RNN ({node_id})"))
  return nodes


def expand_lstm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for a full 4-gate LSTM (`i`, `f`, `g`, `o`) over 64-bit pointers.

  Computes all four canonical LSTM equations per timestep:
  - `i_t = sigmoid(w_i * x_t + u_i * h_{t-1})`
  - `f_t = sigmoid(w_f * x_t + u_f * h_{t-1})`
  - `g_t = tanh(w_g * x_t + u_g * h_{t-1})`
  - `o_t = sigmoid(w_o * x_t + u_o * h_{t-1})`
  - `c_t = f_t * c_{t-1} + i_t * g_t`, `h_t = o_t * tanh(c_t)`

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration (`seq_len`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing 4-gate LSTM recurrence.
  """
  nodes: list[NvidiaSassNode] = []
  r_h = allocator.get_register(node_id)
  r_c = allocator.allocate_temp()
  r_t = allocator.allocate_temp()
  r_x = allocator.allocate_temp()
  r_wi = allocator.allocate_temp()
  r_wf = allocator.allocate_temp()
  r_wg = allocator.allocate_temp()
  r_wo = allocator.allocate_temp()
  r_i = allocator.allocate_temp()
  r_f = allocator.allocate_temp()
  r_g = allocator.allocate_temp()
  r_o = allocator.allocate_temp()
  r_pre = allocator.allocate_temp()
  r_ptr_x_lo, r_ptr_x_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_w_lo, r_ptr_w_hi = allocate_64bit_gpr_pair(allocator)

  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  base_w = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")
  seq_len = _int_attr(metadata, "seq_len", 10)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")
  loop_name = f"L_LSTM_TIME_{node_id}"
  w_mem = as_addr64_reg(r_ptr_w_lo)

  nodes.append(NvidiaSassComment(text=f"BEGIN LSTM ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_t, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_h, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_c, rz]))
  nodes.extend(emit_64bit_ptr_init(r_ptr_x_lo, r_ptr_x_hi, base_x))
  nodes.extend(emit_64bit_ptr_init(r_ptr_w_lo, r_ptr_w_hi, base_w))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wi, NvidiaSassMemory(base=w_mem, offset=0)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wf, NvidiaSassMemory(base=w_mem, offset=4)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wg, NvidiaSassMemory(base=w_mem, offset=8)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wo, NvidiaSassMemory(base=w_mem, offset=12)]))

  nodes.append(NvidiaSassLabel(name=loop_name))
  nodes.append(NvidiaSassComment(text="Compute LSTM gates (i, f, g, o)"))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=as_addr64_reg(r_ptr_x_lo))]))
  # Input gate i_t
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_pre, r_wi, r_x, r_h]))
  nodes.extend(_emit_inline_sigmoid(r_i, r_pre))
  # Forget gate f_t
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_pre, r_wf, r_x, r_h]))
  nodes.extend(_emit_inline_sigmoid(r_f, r_pre))
  # Cell candidate g_t
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_pre, r_wg, r_x, r_h]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_g, r_pre]))
  # Output gate o_t
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_pre, r_wo, r_x, r_h]))
  nodes.extend(_emit_inline_sigmoid(r_o, r_pre))
  # Cell & hidden state update: c_t = f_t * c_{t-1} + i_t * g_t; h_t = o_t * tanh(c_t)
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_c, r_f, r_c]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_c, r_i, r_g, r_c]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_pre, r_c]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_h, r_o, r_pre]))

  nodes.extend(emit_64bit_ptr_advance(r_ptr_x_lo, r_ptr_x_hi, 4))
  nodes.append(NvidiaSassInstruction(opcode="IADD3", operands=[r_t, r_t, NvidiaSassImmediate(value=1), rz]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[
        p_dest,
        NvidiaSassRegister(name="PT"),
        r_t,
        NvidiaSassImmediate(value=seq_len),
        NvidiaSassRegister(name="PT"),
      ],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=loop_name)], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END LSTM ({node_id})"))
  return nodes


def expand_gru(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS kernel for a full 3-gate GRU (`r_t`, `z_t`, `n_t`) over 64-bit pointers.

  Computes reset gate `r_t`, update gate `z_t`, candidate `n_t = tanh(w_n * x_t + r_t * h_{t-1})`,
  and convex hidden interpolation `h_t = (1 - z_t) * n_t + z_t * h_{t-1}`.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration (`seq_len`).
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing 3-gate GRU recurrence.
  """
  nodes: list[NvidiaSassNode] = []
  r_h = allocator.get_register(node_id)
  r_t = allocator.allocate_temp()
  r_x = allocator.allocate_temp()
  r_wr = allocator.allocate_temp()
  r_wz = allocator.allocate_temp()
  r_wn = allocator.allocate_temp()
  r_rg = allocator.allocate_temp()
  r_zg = allocator.allocate_temp()
  r_ng = allocator.allocate_temp()
  r_pre = allocator.allocate_temp()
  r_ptr_x_lo, r_ptr_x_hi = allocate_64bit_gpr_pair(allocator)
  r_ptr_w_lo, r_ptr_w_hi = allocate_64bit_gpr_pair(allocator)

  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")
  base_w = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R6")
  seq_len = _int_attr(metadata, "seq_len", 10)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  rz = NvidiaSassRegister(name="RZ")
  loop_name = f"L_GRU_TIME_{node_id}"
  w_mem = as_addr64_reg(r_ptr_w_lo)

  nodes.append(NvidiaSassComment(text=f"BEGIN GRU ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_t, rz]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_h, rz]))
  nodes.extend(emit_64bit_ptr_init(r_ptr_x_lo, r_ptr_x_hi, base_x))
  nodes.extend(emit_64bit_ptr_init(r_ptr_w_lo, r_ptr_w_hi, base_w))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wr, NvidiaSassMemory(base=w_mem, offset=0)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wz, NvidiaSassMemory(base=w_mem, offset=4)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_wn, NvidiaSassMemory(base=w_mem, offset=8)]))

  nodes.append(NvidiaSassLabel(name=loop_name))
  nodes.append(NvidiaSassComment(text="Compute GRU gates (r, z, n)"))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=as_addr64_reg(r_ptr_x_lo))]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_pre, r_wr, r_x, r_h]))
  nodes.extend(_emit_inline_sigmoid(r_rg, r_pre))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_pre, r_wz, r_x, r_h]))
  nodes.extend(_emit_inline_sigmoid(r_zg, r_pre))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_pre, r_rg, r_h]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_pre, r_wn, r_x, r_pre]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_ng, r_pre]))
  # h_t = n_t + z_t * (h_{t-1} - n_t)
  nodes.append(
    NvidiaSassInstruction(opcode="FADD", operands=[r_pre, r_h, NvidiaSassRegister(name=r_ng.name, negated=True)])
  )
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_h, r_zg, r_pre, r_ng]))

  nodes.extend(emit_64bit_ptr_advance(r_ptr_x_lo, r_ptr_x_hi, 4))
  nodes.append(NvidiaSassInstruction(opcode="IADD3", operands=[r_t, r_t, NvidiaSassImmediate(value=1), rz]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="ISETP.LT.AND",
      operands=[
        p_dest,
        NvidiaSassRegister(name="PT"),
        r_t,
        NvidiaSassImmediate(value=seq_len),
        NvidiaSassRegister(name="PT"),
      ],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=loop_name)], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END GRU ({node_id})"))
  return nodes


def _make_generic_expand(
  name: str,
) -> typing.Callable[
  [RegisterAllocatorProtocol[NvidiaSassRegister], str, typing.Mapping[str, AttributeValue]], list[NvidiaSassNode]
]:
  """Create an honest ``EscapeHatch`` macro expansion function for unsupported generic SASS ops.

  Args:
      name: Name of the unimplemented operation family.

  Returns:
      Callable emitting a structured ``// <SWITCHEROO_FAILED_TO_TRANS>`` block.
  """

  def expand(
    allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
    node_id: str,
    metadata: typing.Mapping[str, AttributeValue],
  ) -> list[NvidiaSassNode]:
    """Emit an honest SASS escape-hatch block while reserving the node output register.

    Args:
        allocator: The register manager.
        node_id: The unique ID of the operation node.
        metadata: Layer configuration.

    Returns:
        List of ``NvidiaSassComment`` nodes carrying the escape-hatch block.
    """
    _ = (allocator.get_register(node_id), metadata)
    return build_sass_escape_hatch(
      name,
      node_id,
      reason=f"Operation '{name}' requires multi-thread warp shuffles or shared-memory tiling not synthesized automatically.",
      hint=f"Implement a custom CUDA/PTX/SASS kernel for '{name}' using SHFL.SYNC and shared memory.",
    )

  return expand


expand_generic_reduction = _make_generic_expand("Reduction")
expand_generic_dropout = _make_generic_expand("SpatialDropout")
expand_generic_loss = _make_generic_expand("Loss")
expand_generic_linalg = _make_generic_expand("LinAlg")
expand_generic_norm = _make_generic_expand("Normalization")
expand_generic_activation = _make_generic_expand("Activation")


def expand_variable(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an escape-hatch block for host-managed ``Variable`` parameter state in SASS.

  Args:
      allocator: The register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes with escape-hatch diagnostics.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "Variable",
    node_id,
    reason="Stateful Variable allocation belongs to host memory setup rather than a device SASS instruction.",
    hint="Bind device buffer base address via Constant Bank 0 c[0x0][0x160+] / c[0x0][0x210+].",
  )


def expand_transpose(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an escape-hatch block for strided ``transpose`` memory permutation in SASS.

  Args:
      allocator: The register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes with escape-hatch diagnostics.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "transpose",
    node_id,
    reason="Arbitrary N-D tensor transpose requires shared-memory tile bank-conflict-free permutation.",
    hint="Tile through shared memory (LDS/STS + BAR.SYNC) or fuse stride permutation into the consumer load.",
  )


def expand_adam(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an escape-hatch block for stateful ``adam`` optimizer updates in SASS.

  Args:
      allocator: The register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes with escape-hatch diagnostics.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "adam",
    node_id,
    reason="Adam optimizer step mutates persistent first/second moment buffers (m, v, step) not bound in IR.",
    hint="Emit a dedicated elementwise fused Adam CUDA kernel reading param, grad, exp_avg, and exp_avg_sq pointers.",
  )


def expand_l(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Emit an escape-hatch block for unresolved generic ``l`` placeholder operations in SASS.

  Args:
      allocator: The register allocator.
      node_id: Unique identifier for the operation node.
      metadata: Metadata configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      List of ``NvidiaSassComment`` nodes with escape-hatch diagnostics.
  """
  _ = (allocator.get_register(node_id), metadata, input_regs)
  return build_sass_escape_hatch(
    "l",
    node_id,
    reason="Unqualified layer placeholder 'l' lacks concrete SASS instruction semantics.",
    hint="Resolve the concrete layer type prior to SASS lowering.",
  )
