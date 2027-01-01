"""Raw `nvdisasm` & Binary `.cubin` Decompiler for NVIDIA SASS (`sm_80` - `sm_100`).

Lifts unannotated hardware NVIDIA SASS assembly and decoded ELF64 `.cubin` kernels into
high-level `LogicalGraph` representations by:

1. Stripping `.headerflags`/`.section`/`.global` directives and SIMT thread-indexing prologues
   (`MOV R1, c[0x0][0x28]`, `S2R`/`S2UR` `SR_TID.*`, blockDim `IMAD`, bounds `ISETP.GE` + `@P0 EXIT`).
2. Recovering `Input` nodes from Constant Bank 0 (`c[0x0][0x160+ / 0x210+ / 0x380+]`) parameter loads
   and `.nv.info.<kernel>` `EIATTR_KPARAM_INFO` descriptors.
3. Reconstructing `ControlFlowGraph` + dominator back-edges to lift Tensor Core (`HMMA`, `WGMMA`,
   `UTCMMA` + `LDTM`), `Conv2d`/`Conv3d`, `Linear`, `MaxPool2d`, and `Mean` loops.
4. Recognizing warp-cooperative `SHFL.SYNC.BFLY` reductions (`Softmax`, `LayerNorm`, `RMSNorm`, `Mean`)
   and canonical pointwise idioms (`FMNMX !PT` -> `ReLU`, `FADD |Ra|` -> `Abs`, `MUFU` chains).
5. Wiring global DRAM `STG.E` / `UTMASTG` stores to `Output` graph nodes.
"""

from __future__ import annotations

import dataclasses
import typing

from ml_switcheroo_ir import AttributeValue, Err, LogicalGraph, LogicalNode, Ok, Result

if typing.TYPE_CHECKING:
  from ml_switcheroo.analysis.cfg import ControlFlowGraph
  from ml_switcheroo.core.compiler.backends.nvidia_sass.abi import SassKernelParamSpec
  from ml_switcheroo.core.compiler.backends.nvidia_sass.cubin import DecodedCubinKernel

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassDirective,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.semantic_parser import SemanticCommentParser
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.errors import SwitcherooDomainError

_ABI_OPEN_MARKERS: tuple[str, ...] = (
  "ABI Prologue",
  "BEGIN ABI Inputs",
  "BEGIN ABI Epilogue",
)
_ABI_CLOSE_MARKERS: frozenset[str] = frozenset(
  {
    "END ABI Prologue",
    "END ABI Inputs",
    "END ABI Epilogue",
  }
)
_SPECIAL_THREAD_PREFIXES: tuple[str, ...] = ("SR_TID", "SR_CTAID", "SR_NTID", "SR_LANEID", "SR_WARPID")
_HARDWARE_ROOT_MNEMONICS: frozenset[str] = frozenset(
  {
    "S2R",
    "S2UR",
    "ULDC",
    "STG",
    "UTMASTG",
    "HMMA",
    "WGMMA",
    "UTCMMA",
    "LDTM",
    "SHFL",
    "LDGSTS",
    "UTMALDG",
  }
)
_SYNC_INFRA_ROOTS: frozenset[str] = frozenset(
  {"EXIT", "RET", "NOP", "BAR", "DEPBAR", "FENCE", "MEMBAR", "WARPGROUP", "MBARRIER"}
)
_MUFU_POINTWISE_MAP: dict[str, str] = {
  "MUFU.TANH": "Tanh",
  "MUFU.EX2": "Exp2",
  "MUFU.RCP": "Reciprocal",
  "MUFU.RSQ": "Rsqrt",
}
_BINARY_ALU_OPS: frozenset[str] = frozenset({"Add", "Sub", "Mul", "Maximum", "Minimum"})
_SEMANTIC_PARSER = SemanticCommentParser()


def strip_sass_abi_envelope(nodes: typing.Sequence[NvidiaSassNode]) -> list[NvidiaSassNode]:
  """Remove ELF directives, `.global` kernel entry labels, and `ABI Prologue/Inputs/Epilogue` blocks.

  Preserves every middle-end semantic marker (`// Input`, `// BEGIN`, `// Return`) and body
  instruction so `LogicalGraph -> NvidiaSassBackend -> NvidiaSassLifter -> LogicalGraph` is lossless.

  Args:
      nodes: Parsed `NvidiaSassNode` statement sequence.

  Returns:
      Filtered `NvidiaSassNode` sequence ready for semantic or raw lifting.
  """
  global_symbols = {
    stmt.params[0].strip()
    for stmt in nodes
    if isinstance(stmt, NvidiaSassDirective) and stmt.name in ("global", "globl") and stmt.params
  }

  filtered: list[NvidiaSassNode] = []
  in_abi_envelope = False
  for stmt in nodes:
    if isinstance(stmt, NvidiaSassComment):
      txt = stmt.text.strip()
      if txt.startswith(_ABI_OPEN_MARKERS):
        in_abi_envelope = True
        continue
      if txt in _ABI_CLOSE_MARKERS:
        in_abi_envelope = False
        continue
    if in_abi_envelope or isinstance(stmt, NvidiaSassDirective):
      continue
    if isinstance(stmt, NvidiaSassLabel) and stmt.name in global_symbols:
      continue
    filtered.append(stmt)
  return filtered


def has_semantic_provenance_comments(nodes: typing.Sequence[NvidiaSassNode]) -> bool:
  """Check whether `nodes` carries `// BEGIN`, `// Input`, `// Return`, or `// Unmapped Op` comments.

  Args:
      nodes: Sequence of `NvidiaSassNode` statements.

  Returns:
      `True` when at least one semantic roundtrip marker comment is present.
  """
  return any(isinstance(stmt, NvidiaSassComment) and _SEMANTIC_PARSER.parse(stmt.text) is not None for stmt in nodes)


def _extract_cbank0_offset(op: IsaNode) -> int | None:
  """Return `offset` if `op` is a `c[0x0][offset]` Constant Bank 0 memory reference, else `None`.

  Args:
      op: Candidate instruction operand.

  Returns:
      Byte offset integer in `c[0x0]` or `None`.
  """
  if isinstance(op, NvidiaSassMemory) and isinstance(op.base, str):
    clean_base = op.base.replace(" ", "").lower()
    if clean_base in ("c[0x0]", "c[0]", "cx[0x0]") and op.offset is not None:
      return op.offset
  return None


def is_hardware_sass_kernel(nodes: typing.Sequence[NvidiaSassNode]) -> bool:
  """Determine whether unannotated `nodes` represent a hardware `nvdisasm` / `.cubin` SASS kernel.

  Args:
      nodes: Sequence of `NvidiaSassNode` statements.

  Returns:
      `True` if `nodes` should be lifted via `decompile_raw_sass_nodes`.
  """
  for stmt in nodes:
    if isinstance(stmt, NvidiaSassDirective):
      return True
    if isinstance(stmt, NvidiaSassInstruction):
      if stmt.opcode.split(".")[0].upper() in _HARDWARE_ROOT_MNEMONICS:
        return True
      if any(_extract_cbank0_offset(op) is not None for op in stmt.operands):
        return True
  return False


@dataclasses.dataclass(frozen=True, slots=True)
class _NaturalLoopSpan:
  """Inclusive instruction index interval `[start_idx, end_idx]` for a natural loop.

  Attributes:
      start_idx: Index of the loop header label or first loop statement.
      end_idx: Index of the backward `BRA` latch statement.
      nested_back_edges: Count of backward branches enclosed inside `[start_idx, end_idx]`.
  """

  start_idx: int
  end_idx: int
  nested_back_edges: int


def _build_decompiler_cfg(
  stmts: typing.Sequence[NvidiaSassNode],
) -> tuple[ControlFlowGraph, dict[str, int], dict[str, int], dict[str, int]]:
  """Construct a `ControlFlowGraph` and statement index maps over `stmts`.

  Args:
      stmts: Flat `NvidiaSassNode` sequence.

  Returns:
      Quadruple `(cfg, label_idx, block_start, block_end)`.
  """
  from ml_switcheroo.analysis.cfg import ControlFlowGraph

  cfg = ControlFlowGraph()
  block = cfg.get_or_create_block("entry")
  block_start: dict[str, int] = {"entry": 0}
  block_end: dict[str, int] = {}
  label_idx: dict[str, int] = {}

  for idx, stmt in enumerate(stmts):
    if isinstance(stmt, NvidiaSassLabel):
      label_idx[stmt.name] = idx
      next_blk = cfg.get_or_create_block(stmt.name)
      block_start.setdefault(stmt.name, idx)
      prev = block.instructions[-1] if block.instructions else None
      prev_uncond = (
        isinstance(prev, NvidiaSassInstruction)
        and prev.predicate is None
        and prev.opcode.split(".")[0].upper() in ("BRA", "EXIT", "RET")
      )
      if not prev_uncond:
        block.add_successor(next_blk)
      block_end.setdefault(block.id, max(0, idx - 1))
      block = next_blk
    elif isinstance(stmt, NvidiaSassInstruction):
      block.add_instruction(stmt)
      block_end[block.id] = idx
      if stmt.opcode.split(".")[0].upper() == "BRA":
        for op in stmt.operands:
          if isinstance(op, NvidiaSassLabelRef):
            block.add_successor(cfg.get_or_create_block(op.name))
        if stmt.predicate is not None:
          fall = cfg.get_or_create_block(f"__fall_{idx}")
          block_start[fall.id] = idx + 1
          block.add_successor(fall)
          block = fall
  return cfg, label_idx, block_start, block_end


def _detect_natural_loops(stmts: typing.Sequence[NvidiaSassNode]) -> list[_NaturalLoopSpan]:
  """Build a `ControlFlowGraph` + dominator tree over `stmts` and return outermost natural loop spans.

  Args:
      stmts: Flat `NvidiaSassNode` sequence (labels and instructions).

  Returns:
      Sorted non-overlapping outermost `_NaturalLoopSpan` intervals.
  """
  from ml_switcheroo.analysis.dominators import build_dominator_sets, find_back_edges

  cfg, label_idx, block_start, block_end = _build_decompiler_cfg(stmts)
  doms = build_dominator_sets(cfg)
  back_edges = find_back_edges(cfg, doms)

  raw_intervals = [
    (label_idx.get(header_id, block_start.get(header_id, 0)), block_end.get(latch_id, 0))
    for latch_id, header_id in back_edges
  ]
  if not raw_intervals:
    return []

  raw_intervals.sort(key=lambda pair: (pair[0], -pair[1]))
  merged: list[_NaturalLoopSpan] = []
  for s_i, e_i in raw_intervals:
    if merged and s_i <= merged[-1].end_idx:
      prev = merged[-1]
      merged[-1] = _NaturalLoopSpan(
        start_idx=prev.start_idx,
        end_idx=max(prev.end_idx, e_i),
        nested_back_edges=prev.nested_back_edges + 1,
      )
    else:
      merged.append(_NaturalLoopSpan(start_idx=s_i, end_idx=e_i, nested_back_edges=1))
  return merged


def _scan_output_and_bounds_cbank_offsets(stmts: typing.Sequence[NvidiaSassNode]) -> tuple[set[int], set[int]]:
  """Identify `c[0x0]` offsets used for `n_elements` bounds checks and `STG.E` output pointers.

  Args:
      stmts: Filtered `NvidiaSassNode` sequence.

  Returns:
      Pair `(bounds_offsets, output_ptr_offsets)`.
  """
  bounds_offsets: set[int] = set()
  reg_to_cbank: dict[str, int] = {}
  output_offsets: set[int] = set()

  for stmt in stmts:
    if not isinstance(stmt, NvidiaSassInstruction):
      continue
    up = stmt.opcode.upper()
    root = up.split(".")[0]
    if root == "ISETP" and ".GE" in up:
      for op in stmt.operands:
        off = _extract_cbank0_offset(op)
        if off is not None:
          bounds_offsets.add(off)
    elif root in ("ULDC", "LDC", "MOV") and len(stmt.operands) >= 2:
      dst0 = stmt.operands[0]
      off0 = _extract_cbank0_offset(stmt.operands[1])
      if isinstance(dst0, NvidiaSassRegister) and off0 is not None:
        reg_to_cbank[dst0.name] = off0
    elif root == "IMAD" and len(stmt.operands) >= 4 and isinstance(stmt.operands[0], NvidiaSassRegister):
      dst_r = stmt.operands[0].name
      for src_op in stmt.operands[1:]:
        if isinstance(src_op, NvidiaSassRegister) and src_op.name in reg_to_cbank:
          reg_to_cbank[dst_r] = reg_to_cbank[src_op.name]
    elif root in ("STG", "UTMASTG") and stmt.operands:
      mem0 = stmt.operands[0]
      if (
        isinstance(mem0, NvidiaSassMemory)
        and isinstance(mem0.base, NvidiaSassRegister)
        and mem0.base.name in reg_to_cbank
      ):
        output_offsets.add(reg_to_cbank[mem0.base.name])

  return bounds_offsets, output_offsets


def _is_simt_thread_prologue_inst(inst: NvidiaSassInstruction) -> bool:
  """Return `True` if `inst` belongs to stack-pointer setup, `SR_TID` indexing, or bounds `ISETP.GE`.

  Args:
      inst: Instruction under inspection.

  Returns:
      `True` if `inst` is SIMT thread/bounds boilerplate.
  """
  up = inst.opcode.upper()
  root = up.split(".")[0]
  ops = inst.operands
  if root in _SYNC_INFRA_ROOTS:
    return True
  if root == "MOV" and len(ops) >= 2 and _extract_cbank0_offset(ops[1]) == 0x28:
    return True
  if (
    root in ("S2R", "S2UR")
    and len(ops) >= 2
    and isinstance(ops[1], NvidiaSassRegister)
    and ops[1].name.upper().startswith(_SPECIAL_THREAD_PREFIXES)
  ):
    return True
  if root == "IMAD" and ".WIDE" not in up and len(ops) >= 4:
    cb_off = _extract_cbank0_offset(ops[2])
    if cb_off is not None and cb_off < 0x40:
      return True
  return root == "ISETP" and ".GE" in up and len(ops) >= 4 and any(_extract_cbank0_offset(op) is not None for op in ops)


def _is_output_addr_setup_inst(
  inst: NvidiaSassInstruction,
  output_offsets: set[int],
  output_addr_regs: set[str],
) -> bool:
  """Return `True` (and track registers) if `inst` computes an output DRAM pointer for `STG.E`.

  Args:
      inst: Instruction under inspection.
      output_offsets: Set of `c[0x0]` offsets identified as output buffer pointers.
      output_addr_regs: Mutable set of UR/GPR registers computing output DRAM addresses.

  Returns:
      `True` if `inst` is output address calculation boilerplate.
  """
  up = inst.opcode.upper()
  root = up.split(".")[0]
  ops = inst.operands
  if root in ("ULDC", "LDC", "MOV") and len(ops) >= 2:
    off = _extract_cbank0_offset(ops[1])
    if off is not None and off in output_offsets and isinstance(ops[0], NvidiaSassRegister):
      output_addr_regs.add(ops[0].name)
      if up.endswith(".64") and ops[0].name.startswith("UR") and ops[0].name[2:].isdigit():
        output_addr_regs.add(f"UR{int(ops[0].name[2:]) + 1}")
      return True
  if (
    root == "IMAD"
    and ".WIDE" in up
    and len(ops) >= 4
    and isinstance(ops[0], NvidiaSassRegister)
    and any(isinstance(op, NvidiaSassRegister) and op.name in output_addr_regs for op in ops[1:])
  ):
    output_addr_regs.add(ops[0].name)
    return True
  return False


def _extract_loop_trip_bound(loop_insts: typing.Sequence[NvidiaSassInstruction]) -> int | None:
  """Recover the integer trip-count bound from an `ISETP.LT*` instruction inside `loop_insts`.

  Args:
      loop_insts: Instructions belonging to a natural loop body.

  Returns:
      Recovered positive integer trip bound, or `None`.
  """
  for inst in reversed(loop_insts):
    if inst.opcode.upper().startswith("ISETP.LT") and len(inst.operands) >= 4:
      bound_op = inst.operands[3]
      if isinstance(bound_op, NvidiaSassImmediate) and isinstance(bound_op.value, int) and bound_op.value > 0:
        return bound_op.value
  return None


def _first_dest_for_roots(
  insts: typing.Sequence[NvidiaSassInstruction],
  roots: tuple[str, ...],
) -> str | None:
  """Return the destination GPR name of the first instruction whose root mnemonic is in `roots`.

  Args:
      insts: Sequence of instructions to inspect.
      roots: Target uppercase root mnemonics.

  Returns:
      Destination GPR name (`'R8'`, etc.) or `None`.
  """
  for inst in insts:
    if inst.opcode.split(".")[0].upper() in roots and inst.operands:
      op0 = inst.operands[0]
      if isinstance(op0, NvidiaSassRegister) and op0.name != "RZ":
        return op0.name
  return None


def _classify_loop_operation(
  loop_insts: typing.Sequence[NvidiaSassInstruction],
  nested_back_edges: int,
) -> tuple[str, dict[str, AttributeValue], str | None]:
  """Classify a natural backward loop into `(op_type, attributes, result_reg_name)`.

  Args:
      loop_insts: Instructions enclosed by the loop span.
      nested_back_edges: Count of backward branches in the span (`1` = 1D, `2` = 2D, `>=3` = 3D).

  Returns:
      Triple `(op_type, attributes, accumulator_reg_name)`.
  """
  root_set = {inst.opcode.split(".")[0].upper() for inst in loop_insts}
  trip = _extract_loop_trip_bound(loop_insts)
  attrs: dict[str, AttributeValue] = {}

  if "UTCMMA" in root_set:
    if trip is not None:
      attrs["in_features"] = trip
    attrs["tensor_core"] = "utcmma"
    return "Linear", attrs, None

  if "WGMMA" in root_set or "HMMA" in root_set:
    if trip is not None:
      attrs["in_features"] = trip
    attrs["tensor_core"] = "wgmma" if "WGMMA" in root_set else "hmma"
    return "Linear", attrs, _first_dest_for_roots(loop_insts, ("WGMMA", "HMMA"))

  if "FFMA" in root_set:
    acc_reg = _first_dest_for_roots(loop_insts, ("FFMA",))
    if nested_back_edges >= 2:
      if trip is not None:
        attrs["kernel_size"] = trip
      return ("Conv3d" if nested_back_edges >= 3 else "Conv2d"), attrs, acc_reg
    if trip is not None:
      attrs["in_features"] = trip
    return "Linear", attrs, acc_reg

  if "FMNMX" in root_set:
    if trip is not None:
      attrs["kernel_size"] = trip
    return "MaxPool2d", attrs, _first_dest_for_roots(loop_insts, ("FMNMX",))

  if trip is not None:
    attrs["elements"] = trip
  return "Sum", attrs, _first_dest_for_roots(loop_insts, ("FADD",))


def _collect_external_loop_sources(
  stmts: typing.Sequence[NvidiaSassNode],
  start_idx: int,
  end_idx: int,
  reg_defs: typing.Mapping[str, str],
) -> list[str]:
  """Find upstream `LogicalNode` IDs feeding registers read before being written in `[max(0, start-6), end]`.

  Args:
      stmts: Filtered `NvidiaSassNode` sequence.
      start_idx: Loop header index.
      end_idx: Loop latch index.
      reg_defs: Current mapping from physical register name to defining `LogicalNode` ID.

  Returns:
      Deduplicated ordered list of upstream `LogicalNode` IDs.
  """
  sources: list[str] = []
  written_local: set[str] = set()
  for idx in range(max(0, start_idx - 6), end_idx + 1):
    stmt = stmts[idx]
    if not isinstance(stmt, NvidiaSassInstruction):
      continue
    root = stmt.opcode.split(".")[0].upper()
    read_ops = stmt.operands if root in ("STG", "LDGSTS", "UTMALDG", "BRA") else stmt.operands[1:]
    for op in read_ops:
      r_name = (
        op.name
        if isinstance(op, NvidiaSassRegister)
        else (op.base.name if isinstance(op, NvidiaSassMemory) and isinstance(op.base, NvidiaSassRegister) else None)
      )
      if r_name and r_name not in written_local and r_name in reg_defs and reg_defs[r_name] not in sources:
        sources.append(reg_defs[r_name])
    if idx >= start_idx and stmt.operands and isinstance(stmt.operands[0], NvidiaSassRegister):
      written_local.add(stmt.operands[0].name)
  return sources


def _record_shfl_window_io(
  node: NvidiaSassInstruction,
  root: str,
  local_defs: set[str],
  read_regs: list[str],
) -> str | None:
  """Track external reads and local register definitions inside a `SHFL.SYNC.BFLY` window.

  Args:
      node: Current instruction inside the warp reduction window.
      root: Uppercase root mnemonic.
      local_defs: Mutable set of registers written inside the window.
      read_regs: Mutable list of external register names read by the window.

  Returns:
      Updated destination register name if written, else `None`.
  """
  read_regs.extend(
    op.name
    for op in node.operands[1:]
    if isinstance(op, NvidiaSassRegister) and op.name not in local_defs and op.name != "RZ"
  )
  if root == "SHFL" and len(node.operands) >= 2 and isinstance(node.operands[1], NvidiaSassRegister):
    shfl_dst = node.operands[1].name
    if (
      len(node.operands) >= 3
      and isinstance(node.operands[2], NvidiaSassRegister)
      and node.operands[2].name not in local_defs
    ):
      read_regs.append(node.operands[2].name)
    local_defs.add(shfl_dst)
    return shfl_dst
  if node.operands and isinstance(node.operands[0], NvidiaSassRegister) and root != "SHFL":
    alu_dst = node.operands[0].name
    local_defs.add(alu_dst)
    return alu_dst
  return None


def _try_match_warp_reduction_window(
  stmts: typing.Sequence[NvidiaSassNode],
  start_idx: int,
  stop_idx: int,
) -> tuple[str, int, str | None, list[str]] | None:
  """Detect a contiguous `SHFL.SYNC.BFLY` warp-cooperative reduction/normalization block.

  Args:
      stmts: Filtered `NvidiaSassNode` sequence.
      start_idx: Current statement cursor (pointing at a `SHFL.SYNC*` instruction).
      stop_idx: Exclusive upper bound (start of next loop or end of stream).

  Returns:
      Tuple `(op_type, last_consumed_idx, final_dst_reg, read_reg_names)` or `None`.
  """
  stmt0 = stmts[start_idx]
  if not isinstance(stmt0, NvidiaSassInstruction) or not stmt0.opcode.upper().startswith("SHFL"):
    return None

  end_cursor = start_idx
  shfl_count = 0
  seen_ops: set[str] = set()
  last_dst: str | None = None
  read_regs: list[str] = []
  local_defs: set[str] = set()

  for idx in range(start_idx, stop_idx):
    node = stmts[idx]
    if isinstance(node, NvidiaSassLabel):
      break
    if not isinstance(node, NvidiaSassInstruction):
      continue
    up = node.opcode.upper()
    root = up.split(".")[0]
    if root not in ("SHFL", "FADD", "FMUL", "FFMA", "FMNMX", "MUFU", "MOV"):
      break
    cand_dst = _record_shfl_window_io(node, root, local_defs, read_regs)
    if cand_dst is not None:
      last_dst = cand_dst
    if root == "SHFL":
      shfl_count += 1
    seen_ops.add(up if root == "MUFU" else root)
    end_cursor = idx

  if "MUFU.EX2" in seen_ops and "MUFU.RCP" in seen_ops:
    op_kind = "Softmax"
  elif "MUFU.RSQ" in seen_ops:
    op_kind = "LayerNorm" if shfl_count >= 6 else "RMSNorm"
  else:
    op_kind = "Mean" if "FMUL" in seen_ops else "Sum"
  return op_kind, end_cursor, last_dst, read_regs


def _classify_fadd_idiom(dst: str, ops: typing.Sequence[IsaNode]) -> tuple[str | None, str | None, list[str]]:
  """Classify `FADD` modifier idioms (`Abs`, `Neg`, `Sub`, register copy alias, or `Add`).

  Args:
      dst: Destination GPR name.
      ops: Instruction operand list (`len >= 3`).

  Returns:
      Triple `(op_type, dst, src_reg_names)`.
  """
  a, b = ops[1], ops[2]
  if isinstance(a, NvidiaSassRegister) and a.name == "RZ" and isinstance(b, NvidiaSassRegister):
    if b.absolute and not b.negated:
      return "Abs", dst, [b.name]
    if b.negated and not b.absolute:
      return "Neg", dst, [b.name]
  if isinstance(a, NvidiaSassRegister) and isinstance(b, NvidiaSassRegister):
    if b.name == "RZ" and not a.negated and not a.absolute:
      return "__alias__", dst, [a.name]
    if b.negated and b.name != "RZ":
      return "Sub", dst, [a.name, b.name]
    return "Add", dst, [r.name for r in (a, b) if r.name != "RZ"]
  if isinstance(a, NvidiaSassRegister) and a.name != "RZ":
    return "Add", dst, [a.name]
  return None, dst, []


def _classify_pointwise_inst(
  inst: NvidiaSassInstruction,
) -> tuple[str | None, str | None, list[str]]:
  """Classify a single non-loop ALU/MUFU instruction into `(op_type_or_alias, dst_reg, src_regs)`.

  Args:
      inst: Hardware `NvidiaSassInstruction`.

  Returns:
      Triple `(op_type_or_none, dst_reg_name, src_reg_names)`.
  """
  up = inst.opcode.upper()
  root = up.split(".")[0]
  ops = inst.operands
  if not ops or not isinstance(ops[0], NvidiaSassRegister) or ops[0].name == "RZ":
    return None, None, []
  dst = ops[0].name

  if root in ("MOV", "UMOV") and len(ops) >= 2:
    if isinstance(ops[1], NvidiaSassRegister) and ops[1].name not in ("RZ", "URZ"):
      return "__alias__", dst, [ops[1].name]
    return None, dst, []

  if root == "FMNMX" and len(ops) >= 4:
    ra = ops[1] if isinstance(ops[1], NvidiaSassRegister) else None
    rb = ops[2] if isinstance(ops[2], NvidiaSassRegister) else None
    is_max = isinstance(ops[3], NvidiaSassPredicate) and ops[3].negated
    if is_max and ra is not None and rb is not None and rb.name == "RZ":
      return "ReLU", dst, [ra.name]
    srcs = [r.name for r in (ra, rb) if r is not None and r.name != "RZ"]
    return ("Maximum" if is_max else "Minimum"), dst, srcs

  if root == "FADD" and len(ops) >= 3:
    return _classify_fadd_idiom(dst, ops)

  if root == "FMUL" and len(ops) >= 3:
    return "Mul", dst, [op.name for op in ops[1:3] if isinstance(op, NvidiaSassRegister) and op.name != "RZ"]

  if up in _MUFU_POINTWISE_MAP and len(ops) >= 2 and isinstance(ops[1], NvidiaSassRegister):
    return _MUFU_POINTWISE_MAP[up], dst, [ops[1].name]

  srcs_gen = [op.name for op in ops[1:] if isinstance(op, NvidiaSassRegister) and op.name not in ("RZ", "PT")]
  if srcs_gen and root in ("FFMA", "IADD3"):
    return ("FusedMultiplyAdd" if root == "FFMA" else "Add"), dst, srcs_gen
  return None, dst, []


@dataclasses.dataclass
class _RawDecompileContext:
  """Mutable state container for `decompile_raw_sass_nodes`.

  Attributes:
      graph: Target `LogicalGraph` under construction.
      reg_defs: Mapping from physical register name (`'R4'`, `'UR4'`) to defining `LogicalNode` ID.
      cbank_inputs: Mapping from `c[0x0]` byte offset to created `Input` `LogicalNode` ID.
      param_by_offset: Mapping from `.nv.info` `cbank_offset` to `SassKernelParamSpec`.
      node_seq: Monotonic counter for generated operation node IDs.
  """

  graph: LogicalGraph
  reg_defs: dict[str, str] = dataclasses.field(default_factory=dict)
  cbank_inputs: dict[int, str] = dataclasses.field(default_factory=dict)
  param_by_offset: dict[int, SassKernelParamSpec] = dataclasses.field(default_factory=dict)
  node_seq: int = 0

  def add_const_node(self, value: int | float) -> str:
    """Append a scalar `Constant` `LogicalNode` to `self.graph` and return its ID.

    Args:
        value: Literal integer or floating-point constant.

    Returns:
        Created `Constant` node identifier.
    """
    cid = f"const_{self.node_seq}"
    self.node_seq += 1
    self.graph.nodes[cid] = LogicalNode(id=cid, op_type="Constant", attributes={"value": value})
    return cid

  def add_op_node(
    self,
    op_type: str,
    sources: typing.Sequence[str],
    attrs: typing.Mapping[str, AttributeValue] | None = None,
  ) -> str:
    """Append a `LogicalNode` and positional incoming `LogicalEdge`s to `self.graph`.

    Preserves duplicate positional operands for binary ALU operations (`x * x`) and
    deduplicates multi-read loop/warp dependencies for composite block operations.

    Args:
        op_type: Canonical operation name (`'Linear'`, `'ReLU'`, `'Softmax'`, etc.).
        sources: Ordered upstream `LogicalNode` IDs.
        attrs: Optional node attribute dictionary.

    Returns:
        Created `LogicalNode` identifier.
    """
    nid = f"{op_type.lower()}_{self.node_seq}"
    self.node_seq += 1
    self.graph.nodes[nid] = LogicalNode(id=nid, op_type=op_type, attributes=dict(attrs or {}))
    valid_srcs = [src for src in sources if src in self.graph.nodes]
    if op_type in _BINARY_ALU_OPS:
      for t_idx, src in enumerate(valid_srcs):
        self.graph.add_edge(src, nid, target_idx=t_idx)
      return nid
    for src in dict.fromkeys(valid_srcs):
      self.graph.add_edge(src, nid)
    return nid

  def ensure_cbank_input(self, offset: int) -> str:
    """Get or create an `Input` `LogicalNode` for Constant Bank `c[0x0][offset]`.

    Args:
        offset: Constant Bank 0 byte offset.

    Returns:
        `Input` `LogicalNode` identifier.
    """
    if offset in self.cbank_inputs:
      return self.cbank_inputs[offset]
    spec = self.param_by_offset.get(offset)
    base_name = spec.name if (spec is not None and not spec.is_output) else f"in_{len(self.cbank_inputs)}"
    in_id = base_name if base_name not in self.graph.nodes else f"{base_name}_{offset:x}"
    self.graph.nodes[in_id] = LogicalNode(id=in_id, op_type="Input", attributes={"name": in_id})
    self.cbank_inputs[offset] = in_id
    return in_id


def _handle_input_or_store_inst(
  inst: NvidiaSassInstruction,
  ctx: _RawDecompileContext,
  bounds_offsets: set[int],
  output_offsets: set[int],
) -> bool:
  """Process `c[0x0]` input parameter marshaling (`ULDC`/`IMAD.WIDE`/`LDG`) and `STG` outputs.

  Args:
      inst: Instruction under inspection.
      ctx: Active `_RawDecompileContext`.
      bounds_offsets: `c[0x0]` offsets reserved for bounds checking.
      output_offsets: `c[0x0]` offsets reserved for output pointers.

  Returns:
      `True` if `inst` was consumed as input marshaling or output store.
  """
  up = inst.opcode.upper()
  root = up.split(".")[0]
  ops = inst.operands

  if root in ("ULDC", "LDC", "MOV") and len(ops) >= 2 and isinstance(ops[0], NvidiaSassRegister):
    off = _extract_cbank0_offset(ops[1])
    if off is not None and off >= 0x140 and off not in bounds_offsets and off not in output_offsets:
      ctx.reg_defs[ops[0].name] = ctx.ensure_cbank_input(off)
      return True

  if root == "IMAD" and ".WIDE" in up and len(ops) >= 4 and isinstance(ops[0], NvidiaSassRegister):
    for src_op in ops[1:]:
      if isinstance(src_op, NvidiaSassRegister) and src_op.name in ctx.reg_defs:
        src_node_id = ctx.reg_defs[src_op.name]
        if ctx.graph.nodes[src_node_id].op_type == "Input":
          ctx.reg_defs[ops[0].name] = src_node_id
          return True

  if root == "LDG" and len(ops) >= 2 and isinstance(ops[0], NvidiaSassRegister):
    mem = ops[1]
    if isinstance(mem, NvidiaSassMemory) and isinstance(mem.base, NvidiaSassRegister):
      b_name = mem.base.name
      if b_name in ctx.reg_defs and ctx.graph.nodes[ctx.reg_defs[b_name]].op_type == "Input":
        ctx.reg_defs[ops[0].name] = ctx.reg_defs[b_name]
        return True

  if root in ("STG", "UTMASTG") and len(ops) >= 2:
    val_op = ops[1]
    if isinstance(val_op, NvidiaSassRegister) and val_op.name in ctx.reg_defs:
      src_id = ctx.reg_defs[val_op.name]
      out_id = "output" if "output" not in ctx.graph.nodes else f"output_{ctx.node_seq}"
      ctx.graph.nodes[out_id] = LogicalNode(id=out_id, op_type="Output")
      ctx.graph.add_edge(src_id, out_id)
    return True

  return False


def _consume_loop_span(
  stmts: typing.Sequence[NvidiaSassNode],
  span: _NaturalLoopSpan,
  ctx: _RawDecompileContext,
) -> int:
  """Lift one `_NaturalLoopSpan` (plus any trailing Blackwell `LDTM`) and return the next cursor index.

  Args:
      stmts: Filtered `NvidiaSassNode` sequence.
      span: Natural loop span starting at current cursor.
      ctx: Active `_RawDecompileContext`.

  Returns:
      Next statement index after the consumed loop.
  """
  loop_insts = [s for s in stmts[span.start_idx : span.end_idx + 1] if isinstance(s, NvidiaSassInstruction)]
  op_kind, attrs, acc_reg = _classify_loop_operation(loop_insts, span.nested_back_edges)
  srcs = _collect_external_loop_sources(stmts, span.start_idx, span.end_idx, ctx.reg_defs)
  nid = ctx.add_op_node(op_kind, srcs, attrs)
  next_idx = span.end_idx + 1
  if acc_reg is None:
    probe = next_idx
    while probe < len(stmts):
      post = stmts[probe]
      if isinstance(post, NvidiaSassInstruction):
        p_root = post.opcode.split(".")[0].upper()
        if p_root in _SYNC_INFRA_ROOTS:
          probe += 1
          continue
        if p_root == "LDTM" and post.operands and isinstance(post.operands[0], NvidiaSassRegister):
          acc_reg = post.operands[0].name
          next_idx = probe + 1
      break
  if acc_reg is not None:
    ctx.reg_defs[acc_reg] = nid
  return next_idx


def _seed_param_inputs_if_needed(
  stmts: typing.Sequence[NvidiaSassNode],
  params: typing.Sequence[SassKernelParamSpec],
  bounds_offsets: set[int],
  output_offsets: set[int],
  ctx: _RawDecompileContext,
) -> None:
  """Bind `.nv.info` pointer parameters to `R4`, `R6`, ... when explicit `c[0x0]` loads are absent.

  Args:
      stmts: Filtered `NvidiaSassNode` sequence.
      params: `.nv.info` parameter descriptors.
      bounds_offsets: `c[0x0]` offsets reserved for bounds checks.
      output_offsets: `c[0x0]` offsets reserved for output pointers.
      ctx: Active `_RawDecompileContext`.
  """
  has_cbank_inputs = any(
    isinstance(s, NvidiaSassInstruction)
    and any(
      (off := _extract_cbank0_offset(op)) is not None
      and off >= 0x140
      and off not in bounds_offsets
      and off not in output_offsets
      for op in s.operands
    )
    for s in stmts
  )
  if not has_cbank_inputs:
    for p in params:
      if p.is_pointer and not p.is_output:
        ctx.reg_defs[f"R{4 + 2 * p.ordinal}"] = ctx.ensure_cbank_input(p.cbank_offset)


def _emit_pointwise_step(stmt: NvidiaSassInstruction, ctx: _RawDecompileContext) -> None:
  """Lower a single non-loop instruction into `ctx` (materializing `Constant` nodes for binary immediates).

  Args:
      stmt: Hardware `NvidiaSassInstruction`.
      ctx: Active `_RawDecompileContext`.
  """
  root = stmt.opcode.split(".")[0].upper()
  if (
    root in ("MOV", "UMOV")
    and len(stmt.operands) >= 2
    and isinstance(stmt.operands[0], NvidiaSassRegister)
    and stmt.operands[0].name != "RZ"
    and isinstance(stmt.operands[1], NvidiaSassImmediate)
  ):
    ctx.reg_defs[stmt.operands[0].name] = ctx.add_const_node(stmt.operands[1].value)
    return

  pw_op, dst_reg, src_regs = _classify_pointwise_inst(stmt)
  if pw_op == "__alias__" and dst_reg is not None and src_regs and src_regs[0] in ctx.reg_defs:
    ctx.reg_defs[dst_reg] = ctx.reg_defs[src_regs[0]]
    return
  if pw_op is None or pw_op == "__alias__" or dst_reg is None:
    return

  resolved = [ctx.reg_defs[r] for r in src_regs if r in ctx.reg_defs]
  if pw_op in _BINARY_ALU_OPS and len(resolved) < 2:
    imm_vals = [op.value for op in stmt.operands[1:] if isinstance(op, NvidiaSassImmediate)]
    while len(resolved) < 2:
      c_val = imm_vals.pop(0) if imm_vals else 0.0
      resolved.append(ctx.add_const_node(c_val))
  ctx.reg_defs[dst_reg] = ctx.add_op_node(pw_op, resolved)


def decompile_raw_sass_nodes(
  nodes: typing.Sequence[NvidiaSassNode],
  *,
  params: typing.Sequence[SassKernelParamSpec] = (),
  kernel_name: str = "DecompiledModel",
) -> LogicalGraph:
  """Decompile unannotated `nvdisasm` or decoded `.cubin` SASS statements into a `LogicalGraph`.

  Args:
      nodes: Raw `NvidiaSassNode` sequence.
      params: Optional `.nv.info.<kernel>` parameter descriptors from `decode_cubin`.
      kernel_name: Target `LogicalGraph.name`.

  Returns:
      Reconstructed high-level `LogicalGraph`.
  """
  stmts = strip_sass_abi_envelope(nodes)
  bounds_offsets, output_offsets = _scan_output_and_bounds_cbank_offsets(stmts)
  for p in params:
    (output_offsets if p.is_output else bounds_offsets).update(
      () if (p.is_pointer and not p.is_output) else (p.cbank_offset,)
    )

  ctx = _RawDecompileContext(
    graph=LogicalGraph(name=kernel_name or "DecompiledModel"),
    param_by_offset={p.cbank_offset: p for p in params},
  )
  _seed_param_inputs_if_needed(stmts, params, bounds_offsets, output_offsets, ctx)

  loops = _detect_natural_loops(stmts)
  loop_by_start: dict[int, _NaturalLoopSpan] = {lp.start_idx: lp for lp in loops}
  output_addr_regs: set[str] = set()

  idx = 0
  n_stmts = len(stmts)
  while idx < n_stmts:
    if idx in loop_by_start:
      idx = _consume_loop_span(stmts, loop_by_start[idx], ctx)
      continue

    stmt = stmts[idx]
    if (
      not isinstance(stmt, NvidiaSassInstruction)
      or _is_simt_thread_prologue_inst(stmt)
      or _is_output_addr_setup_inst(stmt, output_offsets, output_addr_regs)
      or _handle_input_or_store_inst(stmt, ctx, bounds_offsets, output_offsets)
    ):
      idx += 1
      continue

    next_loop_start = min((lp.start_idx for lp in loops if lp.start_idx > idx), default=n_stmts)
    shfl_match = _try_match_warp_reduction_window(stmts, idx, next_loop_start)
    if shfl_match is not None:
      shfl_op, last_i, shfl_dst, shfl_reads = shfl_match
      shfl_srcs = list(dict.fromkeys(ctx.reg_defs[r] for r in shfl_reads if r in ctx.reg_defs))
      if shfl_op == "Mean" and len(shfl_srcs) == 1 and ctx.graph.nodes[shfl_srcs[0]].op_type == "Sum":
        ctx.graph.nodes[shfl_srcs[0]].op_type = "Mean"
        target_nid = shfl_srcs[0]
      else:
        target_nid = ctx.add_op_node(shfl_op, shfl_srcs)
      if shfl_dst is not None:
        ctx.reg_defs[shfl_dst] = target_nid
      idx = last_i + 1
      continue

    _emit_pointwise_step(stmt, ctx)
    idx += 1

  return ctx.graph


def decompile_decoded_cubin(decoded: DecodedCubinKernel) -> LogicalGraph:
  """Decompile an already-unpacked `DecodedCubinKernel` into a `LogicalGraph`.

  Args:
      decoded: Unpacked `DecodedCubinKernel` produced by `decode_cubin`.

  Returns:
      Reconstructed `LogicalGraph`.
  """
  return decompile_raw_sass_nodes(
    decoded.module.statements,
    params=decoded.params,
    kernel_name=decoded.kernel_name,
  )


def decompile_cubin_bytes(cubin_bytes: bytes) -> Result[SwitcherooDomainError, LogicalGraph]:
  r"""Decode a binary 64-bit CUDA ELF `.cubin` image and lift its SASS `.text` into a `LogicalGraph`.

  Args:
      cubin_bytes: Raw `.cubin` binary payload (`b'\x7fELF...'`).

  Returns:
      `Ok(LogicalGraph)` or `Err(IsaBinaryCodecFault)`.
  """
  from ml_switcheroo.core.compiler.backends.nvidia_sass.cubin import decode_cubin

  dec_res = decode_cubin(cubin_bytes)
  if isinstance(dec_res, Err):
    return dec_res
  return Ok(decompile_decoded_cubin(dec_res.value))
