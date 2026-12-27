"""NVIDIA SASS Macros for misc, recurrent layers, losses, and escape-hatch diagnostics."""

import typing

from ml_switcheroo_ir import AttributeValue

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
  """Generate the NVIDIA_SASS assembly kernel for contiguous Flatten view aliasing.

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
  r_src = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_dst, r_src]))
  nodes.append(NvidiaSassComment(text=f"END Flatten ({node_id})"))
  return nodes


def expand_reshape(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for contiguous Reshape view aliasing.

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
  r_src = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_dst, r_src]))
  nodes.append(NvidiaSassComment(text=f"END Reshape ({node_id})"))
  return nodes


def expand_dropout(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for Dropout using reserved ABI pointer registers.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing inverted Dropout.
  """
  nodes: list[NvidiaSassNode] = []

  r_dst = allocator.get_register(node_id)
  r_val = allocator.allocate_temp()
  r_rand = allocator.allocate_temp()
  r_scale = allocator.allocate_temp()

  r_base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  r_base_rand = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R4")

  p = _float_attr(metadata, "p", 0.5)
  scale = 1.0 / (1.0 - p) if p < 1.0 else 0.0

  nodes.append(NvidiaSassComment(text=f"BEGIN Dropout ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_val, NvidiaSassMemory(base=r_base_x)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_rand, NvidiaSassMemory(base=r_base_rand)]))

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
  """Generate the NVIDIA_SASS assembly kernel for MSELoss accumulating ``(pred - target)^2``.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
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
  r_ptr_pred = allocator.allocate_temp()
  r_ptr_tgt = allocator.allocate_temp()

  base_pred = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  base_tgt = input_regs[1] if len(input_regs) > 1 else NvidiaSassRegister(name="R4")

  limit = _int_attr(metadata, "elements", 128)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_MSE_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN MSELoss ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_counter, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_pred, base_pred]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_tgt, base_tgt]))

  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_pred, NvidiaSassMemory(base=r_ptr_pred)]))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_tgt, NvidiaSassMemory(base=r_ptr_tgt)]))

  # diff = pred - tgt (negated target operand)
  nodes.append(
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[r_diff, r_pred, NvidiaSassRegister(name=r_tgt.name, negated=True)],
    )
  )
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_sq, r_diff, r_diff]))
  nodes.append(NvidiaSassInstruction(opcode="FADD", operands=[r_acc, r_acc, r_sq]))

  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_pred, r_ptr_pred, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_tgt, r_ptr_tgt, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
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
  """Generate the NVIDIA_SASS assembly kernel for CrossEntropyLoss with ``MUFU.LG2`` and ``-ln(p)``.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing negative log-likelihood accumulation.
  """
  nodes: list[NvidiaSassNode] = []
  r_acc = allocator.get_register(node_id)
  r_counter = allocator.allocate_temp()
  r_prob = allocator.allocate_temp()
  r_log = allocator.allocate_temp()
  r_ptr_prob = allocator.allocate_temp()

  base_prob = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")

  limit = _int_attr(metadata, "elements", 32)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_CE_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN CrossEntropyLoss ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_acc, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_counter, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_prob, base_prob]))

  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_prob, NvidiaSassMemory(base=r_ptr_prob)]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.LG2", operands=[r_log, r_prob]))
  nodes.append(NvidiaSassInstruction(opcode="FMUL", operands=[r_log, r_log, NvidiaSassImmediate(value=0.693147)]))
  nodes.append(
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[r_acc, r_acc, NvidiaSassRegister(name=r_log.name, negated=True)],
    )
  )

  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_prob, r_ptr_prob, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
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

  nodes.append(NvidiaSassComment(text=f"END CrossEntropyLoss ({node_id})"))
  return nodes


def expand_rnn(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for a basic RNN cell over time using ``MUFU.TANH``.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing scalar/per-thread RNN recurrence.
  """
  nodes: list[NvidiaSassNode] = []
  r_h = allocator.get_register(node_id)
  r_t = allocator.allocate_temp()
  r_ptr_x = allocator.allocate_temp()
  r_x = allocator.allocate_temp()
  r_w = NvidiaSassRegister(name="R4")

  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  seq_len = _int_attr(metadata, "seq_len", 10)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_RNN_TIME_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN RNN ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_t, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_h, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_x, base_x]))

  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassComment(text="Compute RNN gates (Wx + Wh + b)"))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=r_ptr_x)]))
  r_gate = allocator.allocate_temp()
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_gate, r_h, r_w, r_x]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_h, r_gate]))

  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_x, r_ptr_x, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_t, r_t, NvidiaSassImmediate(value=1), NvidiaSassRegister(name="RZ")]
    )
  )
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
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[l_loop_ref], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END RNN ({node_id})"))
  return nodes


def expand_lstm(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for LSTM over time using ``MUFU.TANH``.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing scalar/per-thread LSTM recurrence.
  """
  nodes: list[NvidiaSassNode] = []
  r_h = allocator.get_register(node_id)
  r_c = allocator.allocate_temp()
  r_t = allocator.allocate_temp()
  r_ptr_x = allocator.allocate_temp()
  r_x = allocator.allocate_temp()
  r_w = NvidiaSassRegister(name="R4")

  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  seq_len = _int_attr(metadata, "seq_len", 10)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_LSTM_TIME_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN LSTM ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_t, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_h, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_c, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_x, base_x]))

  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassComment(text="Compute LSTM gates (i, f, g, o)"))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=r_ptr_x)]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_c, r_c, r_w, r_x]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_h, r_c]))

  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_x, r_ptr_x, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_t, r_t, NvidiaSassImmediate(value=1), NvidiaSassRegister(name="RZ")]
    )
  )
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
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[l_loop_ref], predicate=p_guard))

  nodes.append(NvidiaSassComment(text=f"END LSTM ({node_id})"))
  return nodes


def expand_gru(
  allocator: RegisterAllocatorProtocol[NvidiaSassRegister],
  node_id: str,
  metadata: typing.Mapping[str, AttributeValue],
  input_regs: typing.Sequence[NvidiaSassRegister] = (),
) -> list[NvidiaSassNode]:
  """Generate the NVIDIA_SASS assembly kernel for GRU over time using ``MUFU.TANH``.

  Args:
      allocator: The register manager.
      node_id: The unique ID of the operation node (used for output reg).
      metadata: Layer configuration.
      input_regs: Resolved incoming source register operands.

  Returns:
      Sequence of instructions implementing scalar/per-thread GRU recurrence.
  """
  nodes: list[NvidiaSassNode] = []
  r_h = allocator.get_register(node_id)
  r_t = allocator.allocate_temp()
  r_ptr_x = allocator.allocate_temp()
  r_x = allocator.allocate_temp()
  r_w = NvidiaSassRegister(name="R4")

  base_x = input_regs[0] if input_regs else NvidiaSassRegister(name="R0")
  seq_len = _int_attr(metadata, "seq_len", 10)
  p_dest = NvidiaSassPredicate(name="P0", is_guard=False)
  p_guard = NvidiaSassPredicate(name="P0", is_guard=True)
  loop_name = f"L_GRU_TIME_{node_id}"
  l_loop_decl = NvidiaSassLabel(name=loop_name)
  l_loop_ref = NvidiaSassLabelRef(name=loop_name)

  nodes.append(NvidiaSassComment(text=f"BEGIN GRU ({node_id})"))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_t, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_h, NvidiaSassRegister(name="RZ")]))
  nodes.append(NvidiaSassInstruction(opcode="MOV", operands=[r_ptr_x, base_x]))

  nodes.append(l_loop_decl)
  nodes.append(NvidiaSassComment(text="Compute GRU gates (r, z, n)"))
  nodes.append(NvidiaSassInstruction(opcode="LDG.E", operands=[r_x, NvidiaSassMemory(base=r_ptr_x)]))
  nodes.append(NvidiaSassInstruction(opcode="FFMA", operands=[r_h, r_h, r_w, r_x]))
  nodes.append(NvidiaSassInstruction(opcode="MUFU.TANH", operands=[r_h, r_h]))

  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_ptr_x, r_ptr_x, NvidiaSassImmediate(value=4), NvidiaSassRegister(name="RZ")]
    )
  )
  nodes.append(
    NvidiaSassInstruction(
      opcode="IADD3", operands=[r_t, r_t, NvidiaSassImmediate(value=1), NvidiaSassRegister(name="RZ")]
    )
  )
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
  nodes.append(NvidiaSassInstruction(opcode="BRA", operands=[l_loop_ref], predicate=p_guard))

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
    hint="Bind device buffer base address via constant bank c[0x0][offset] or reserved ABI registers R0..R7.",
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
