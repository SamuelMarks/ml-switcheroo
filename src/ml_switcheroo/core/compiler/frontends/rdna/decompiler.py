"""Raw `llvm-objdump -d` & Binary `.hsaco` Decompiler for AMD RDNA (`gfx1030` - `gfx1200`).

Lifts unannotated hardware AMD RDNA assembly and decoded AMDHSA Code Object v5 ELF64
`.hsaco` binaries into high-level `LogicalGraph` representations by:

1. Stripping AMDHSA directives, `.amdhsa_kernel` / `.amdgpu_metadata` blocks, Wave32
   thread-indexing prologues (`s_and_saveexec_b32` + `s_cbranch_execz`), and software
   wait/delay interlocks (`s_waitcnt`, `s_wait_*cnt`, `s_delay_alu`).
2. Recovering `Input` nodes from `s[0:1]` kernarg `s_load_dwordx2` / `s_load_b64` loads
   cross-referenced with `NT_AMDGPU_METADATA` or `.amdgpu_metadata` YAML `.args`.
3. Reconstructing a `ControlFlowGraph` and dominator back-edges (`build_dominator_sets`,
   `find_back_edges`) to lift WMMA Matrix Core (`v_wmma_*`), `Linear`, `Conv1d`/`Conv2d`/
   `Conv3d`, `MaxPool2d`, `AvgPool2d`, `Mean`, and `Sum` natural loops.
4. Recognizing Wave32 DPP (`_dpp` + `v_permlane16_b32`) reductions (`Softmax`, `LayerNorm`,
   `RMSNorm`, `Mean`, `Sum`) and canonical VALU / transcendental activation chains.
5. Wiring global VRAM `global_store_dword` / `global_store_b32` stores to `Output` nodes.
"""

from __future__ import annotations

import dataclasses
import re
import typing

from ml_switcheroo_ir import AttributeValue, Err, LogicalGraph, LogicalNode, Ok, Result

if typing.TYPE_CHECKING:
  from ml_switcheroo.analysis.cfg import ControlFlowGraph
  from ml_switcheroo.core.compiler.backends.rdna.abi import RdnaKernelParamSpec

from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaComment,
  RdnaDirective,
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaMetadataBlock,
  RdnaNode,
  RdnaSGPR,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.frontends.semantic_parser import SemanticCommentParser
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
_SCHED_INTERLOCK_OPS: frozenset[str] = frozenset(
  {
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_wait_loadcnt",
    "s_wait_storecnt",
    "s_wait_kmcnt",
    "s_wait_dscnt",
    "s_delay_alu",
    "s_waitcnt_depctr",
    "s_nop",
    "s_barrier",
    "s_barrier_signal",
    "s_barrier_wait",
  }
)
_HARDWARE_KERNEL_OPS: frozenset[str] = frozenset(
  {
    "s_load_dword",
    "s_load_dwordx2",
    "s_load_dwordx4",
    "s_load_b32",
    "s_load_b64",
    "s_load_b128",
    "global_load_dword",
    "global_load_dwordx2",
    "global_load_dwordx4",
    "global_load_b32",
    "global_load_b64",
    "global_load_b128",
    "global_store_dword",
    "global_store_b32",
    "s_and_saveexec_b32",
    "v_permlane16_b32",
    "v_add_f32_dpp",
    "v_max_f32_dpp",
    "v_max_num_f32_dpp",
    "v_wmma_f32_16x16x16_f16",
    "v_wmma_f32_16x16x16_bf16",
    "v_wmma_f16_16x16x16_f16",
    "v_wmma_i32_16x16x16_iu8",
  }
)
_BINARY_ALU_OPS: frozenset[str] = frozenset({"Add", "Sub", "Mul", "Maximum", "Minimum"})
_BUTTERFLY_TAIL_OPS: frozenset[str] = frozenset(
  {"v_permlane16_b32", "v_add_f32", "v_max_f32", "v_max_num_f32", "v_readfirstlane_b32", "v_mov_b32"}
)
_OBJDUMP_PC_RE = re.compile(r"^\s*([0-9a-fA-F]{6,16}):\s+[0-9a-fA-F]{8}\b")
_SEMANTIC_PARSER = SemanticCommentParser()


def _base_rdna_op(opcode: str) -> str:
  """Normalize an RDNA opcode by lowercasing and stripping `_e32` / `_e64` encoding suffixes.

  Args:
      opcode: Raw RDNA instruction mnemonic.

  Returns:
      Canonical lowercase mnemonic (preserving `_dpp`).
  """
  norm = opcode.strip().lower()
  if norm.endswith(("_e32", "_e64")):
    return norm[:-4]
  return norm


def has_rdna_semantic_comments(nodes: typing.Sequence[RdnaNode]) -> bool:
  """Check whether `nodes` contains `; BEGIN`, `; Input`, `; Return`, or `; Unmapped Op` markers.

  Args:
      nodes: Sequence of `RdnaNode` statements.

  Returns:
      `True` when at least one semantic provenance comment is present.
  """
  return any(isinstance(stmt, RdnaComment) and _SEMANTIC_PARSER.parse(stmt.text) is not None for stmt in nodes)


def is_hardware_rdna_kernel(nodes: typing.Sequence[RdnaNode]) -> bool:
  """Determine whether unannotated `nodes` represent a hardware AMDHSA / `llvm-objdump` RDNA kernel.

  Args:
      nodes: Sequence of `RdnaNode` statements.

  Returns:
      `True` when `nodes` should be lifted via `decompile_raw_rdna_nodes`.
  """
  for stmt in nodes:
    if isinstance(stmt, (RdnaDirective, RdnaMetadataBlock, RdnaDualInstruction)):
      return True
    if isinstance(stmt, RdnaInstruction):
      base = _base_rdna_op(stmt.opcode)
      if base in _HARDWARE_KERNEL_OPS or base.startswith("v_dual_"):
        return True
  return False


def _discover_envelope_globals(nodes: typing.Sequence[RdnaNode]) -> tuple[set[str], bool]:
  """Discover global entry/exit label names and whether `nodes` carries an AMDHSA ABI envelope.

  Args:
      nodes: Parsed `RdnaNode` sequence.

  Returns:
      Pair `(global_label_names, has_abi_envelope)`.
  """
  global_syms: set[str] = {".L_amdhsa_exit"}
  has_envelope = False
  for stmt in nodes:
    if isinstance(stmt, (RdnaDirective, RdnaMetadataBlock)):
      has_envelope = True
      if isinstance(stmt, RdnaDirective) and stmt.name in ("global", "globl") and stmt.params:
        global_syms.add(stmt.params[0].strip())
    elif isinstance(stmt, RdnaComment) and stmt.text.strip().startswith(
      (*_ABI_OPEN_MARKERS, "RDNA Code Generation Initialized")
    ):
      has_envelope = True
  return global_syms, has_envelope


def strip_rdna_abi_envelope(nodes: typing.Sequence[RdnaNode]) -> list[RdnaNode]:
  """Strip AMDHSA directives, metadata blocks, entry/exit labels, and ABI prologue/epilogue spans.

  Preserves all middle-end semantic markers (`; Input`, `; BEGIN`, `; Return`, `; Unmapped Op`)
  and strips scheduler-inserted top-level wait/delay interlocks when an ABI envelope was present
  so `LogicalGraph -> RdnaBackend -> RdnaLifter -> LogicalGraph` round-trips losslessly.

  Args:
      nodes: Parsed `RdnaNode` statement sequence.

  Returns:
      Filtered `RdnaNode` sequence ready for semantic or raw lifting.
  """
  global_syms, has_envelope = _discover_envelope_globals(nodes)
  filtered: list[RdnaNode] = []
  in_abi = False
  in_macro_block = False
  for stmt in nodes:
    if isinstance(stmt, RdnaComment):
      txt = stmt.text.strip()
      if txt.startswith(_ABI_OPEN_MARKERS):
        in_abi = True
        continue
      if txt in _ABI_CLOSE_MARKERS:
        in_abi = False
        continue
      if txt.startswith("RDNA Code Generation Initialized"):
        continue
      if txt.startswith(("BEGIN ", "END ")):
        in_macro_block = txt.startswith("BEGIN ")

    if in_abi or isinstance(stmt, (RdnaDirective, RdnaMetadataBlock)):
      continue
    if isinstance(stmt, RdnaLabel) and stmt.name in global_syms:
      continue
    if isinstance(stmt, RdnaDualInstruction):
      filtered.extend((stmt.op_x, stmt.op_y))
      continue
    if has_envelope and isinstance(stmt, RdnaInstruction):
      base_op = _base_rdna_op(stmt.opcode)
      if base_op == "s_endpgm" or (not in_macro_block and base_op in _SCHED_INTERLOCK_OPS):
        continue
    filtered.append(stmt)
  return filtered


@dataclasses.dataclass(frozen=True, slots=True)
class _LoopSpan:
  """Inclusive statement index interval `[start_idx, end_idx]` for an RDNA natural loop.

  Attributes:
      start_idx: Loop header label or first statement index.
      end_idx: Backward branch latch statement index.
      nested_back_edges: Count of backward branches enclosed in `[start_idx, end_idx]`.
  """

  start_idx: int
  end_idx: int
  nested_back_edges: int


def _flatten_executable_stmts(nodes: typing.Sequence[RdnaNode]) -> list[RdnaLabel | RdnaInstruction]:
  """Flatten `nodes` into `RdnaLabel` and `RdnaInstruction` items, linking `llvm-objdump -d` PC branches.

  Args:
      nodes: Raw `RdnaNode` sequence.

  Returns:
      Ordered list of labels and single instructions with PC-relative branches linked to labels.
  """
  staged: list[tuple[RdnaLabel | RdnaInstruction, int | None]] = []
  n_nodes = len(nodes)
  for idx, node in enumerate(nodes):
    pc: int | None = None
    if idx + 1 < n_nodes:
      nxt_cmt = nodes[idx + 1]
      if isinstance(nxt_cmt, RdnaComment):
        m_pc = _OBJDUMP_PC_RE.match(nxt_cmt.text)
        if m_pc is not None:
          pc = int(m_pc.group(1), 16)
    if isinstance(node, RdnaLabel):
      staged.append((node, None))
    elif isinstance(node, RdnaDualInstruction):
      staged.append((node.op_x, pc))
      staged.append((node.op_y, None))
    elif isinstance(node, RdnaInstruction):
      staged.append((node, pc))

  pc_to_label: dict[int, str] = {}
  branch_rewrites: dict[int, str] = {}
  known_pcs = {item_pc for _, item_pc in staged if item_pc is not None}
  for pos, (item, item_pc) in enumerate(staged):
    if item_pc is None or not isinstance(item, RdnaInstruction) or not item.operands:
      continue
    b_op = _base_rdna_op(item.opcode)
    if (b_op == "s_branch" or b_op.startswith("s_cbranch_")) and isinstance(item.operands[0], RdnaImmediate):
      raw16 = int(item.operands[0].value) & 0xFFFF
      signed16 = raw16 - 0x10000 if (raw16 & 0x8000) else raw16
      target_pc = item_pc + 4 + (signed16 << 2)
      if target_pc in known_pcs:
        lbl_name = pc_to_label.setdefault(target_pc, f"L_OBJ_{target_pc:x}")
        branch_rewrites[pos] = lbl_name

  flat: list[RdnaLabel | RdnaInstruction] = []
  for pos, (item, item_pc) in enumerate(staged):
    if item_pc is not None and item_pc in pc_to_label:
      flat.append(RdnaLabel(name=pc_to_label[item_pc]))
    if pos in branch_rewrites and isinstance(item, RdnaInstruction):
      flat.append(
        RdnaInstruction(
          opcode=item.opcode,
          operands=[RdnaLabelRef(name=branch_rewrites[pos]), *item.operands[1:]],
          modifiers=item.modifiers,
        )
      )
    else:
      flat.append(item)
  return flat


def _parse_yaml_metadata_args(nodes: typing.Sequence[RdnaNode]) -> dict[int, tuple[str, bool, bool]]:
  """Parse `.amdgpu_metadata` YAML `.args` entries into `offset -> (name, is_pointer, is_output)`.

  Args:
      nodes: Raw `RdnaNode` sequence potentially containing `RdnaMetadataBlock`.

  Returns:
      Dictionary mapping kernarg byte offset to `(param_name, is_global_buffer, is_output)`.
  """
  meta_args: dict[int, tuple[str, bool, bool]] = {}
  for node in nodes:
    if not isinstance(node, RdnaMetadataBlock) or node.directive_name != "amdgpu_metadata":
      continue
    cur_name = ""
    cur_off: int | None = None
    cur_vk = ""
    for raw_ln in node.body_lines:
      ln = raw_ln.strip()
      if ln.startswith("- ") or ln == "...":
        if cur_off is not None and cur_name:
          is_ptr = cur_vk == "global_buffer"
          meta_args[cur_off] = (cur_name, is_ptr, is_ptr and cur_name.startswith("out"))
        cur_name, cur_off, cur_vk = "", None, ""
        ln = ln[2:].strip() if ln.startswith("- ") else ""
      if ln.startswith(".name:"):
        cur_name = ln.split(":", 1)[1].strip()
      elif ln.startswith(".offset:"):
        val_s = ln.split(":", 1)[1].strip()
        if val_s.isdigit():
          cur_off = int(val_s)
      elif ln.startswith(".value_kind:"):
        cur_vk = ln.split(":", 1)[1].strip()
    if cur_off is not None and cur_name:
      is_ptr_last = cur_vk == "global_buffer"
      meta_args[cur_off] = (cur_name, is_ptr_last, is_ptr_last and cur_name.startswith("out"))
  return meta_args


def _build_decompiler_cfg(
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
) -> tuple[ControlFlowGraph, dict[str, int], dict[str, int], dict[str, int]]:
  """Build a `ControlFlowGraph` and statement index maps over `stmts`.

  Args:
      stmts: Flattened `RdnaLabel | RdnaInstruction` sequence.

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
    if isinstance(stmt, RdnaLabel):
      label_idx[stmt.name] = idx
      next_blk = cfg.get_or_create_block(stmt.name)
      block_start.setdefault(stmt.name, idx)
      prev = block.instructions[-1] if block.instructions else None
      prev_uncond = isinstance(prev, RdnaInstruction) and _base_rdna_op(prev.opcode) in (
        "s_branch",
        "s_endpgm",
      )
      if not prev_uncond:
        block.add_successor(next_blk)
      block_end.setdefault(block.id, max(0, idx - 1))
      block = next_blk
    else:
      block.add_instruction(stmt)
      block_end[block.id] = idx
      base_op = _base_rdna_op(stmt.opcode)
      if base_op == "s_branch" or base_op.startswith("s_cbranch_"):
        for op in stmt.operands:
          if isinstance(op, (RdnaLabelRef, RdnaLabel)) and op.name:
            block.add_successor(cfg.get_or_create_block(op.name))
        if base_op.startswith("s_cbranch_"):
          fall = cfg.get_or_create_block(f"__fall_{idx}")
          block_start[fall.id] = idx + 1
          block.add_successor(fall)
          block = fall
  return cfg, label_idx, block_start, block_end


def _detect_rdna_loops(stmts: typing.Sequence[RdnaLabel | RdnaInstruction]) -> list[_LoopSpan]:
  """Solve `ControlFlowGraph` dominators and merge back-edges into outermost `_LoopSpan` intervals.

  Args:
      stmts: Flattened `RdnaLabel | RdnaInstruction` sequence.

  Returns:
      Sorted non-overlapping outermost `_LoopSpan` list.
  """
  from ml_switcheroo.analysis.dominators import build_dominator_sets, find_back_edges

  cfg, label_idx, block_start, block_end = _build_decompiler_cfg(stmts)
  doms = build_dominator_sets(cfg)
  back_edges = find_back_edges(cfg, doms)

  raw_spans = [
    (label_idx.get(hdr, block_start.get(hdr, 0)), block_end.get(latch, 0))
    for latch, hdr in back_edges
    if label_idx.get(hdr, block_start.get(hdr, 0)) <= block_end.get(latch, 0)
  ]
  if not raw_spans:
    return []

  raw_spans.sort(key=lambda pair: (pair[0], -pair[1]))
  merged: list[_LoopSpan] = []
  for s_i, e_i in raw_spans:
    if merged and s_i <= merged[-1].end_idx:
      prev = merged[-1]
      merged[-1] = _LoopSpan(prev.start_idx, max(prev.end_idx, e_i), prev.nested_back_edges + 1)
    else:
      merged.append(_LoopSpan(s_i, e_i, 1))
  return merged


def _scan_output_kernarg_offsets(stmts: typing.Sequence[RdnaLabel | RdnaInstruction]) -> set[int]:
  """Identify `s[0:1]` byte offsets whose loaded 64-bit SGPR pairs feed `global_store_*` instructions.

  Args:
      stmts: Flattened executable statement list.

  Returns:
      Set of kernarg byte offsets backing VRAM output buffers.
  """
  sgpr_to_off: dict[int, int] = {}
  out_offs: set[int] = set()
  for stmt in stmts:
    if not isinstance(stmt, RdnaInstruction):
      continue
    base = _base_rdna_op(stmt.opcode)
    ops = stmt.operands
    if (
      base in ("s_load_dwordx2", "s_load_b64")
      and len(ops) == 3
      and isinstance(ops[0], RdnaSGPR)
      and isinstance(ops[1], RdnaSGPR)
      and ops[1].index == 0
      and isinstance(ops[2], RdnaImmediate)
    ):
      sgpr_to_off[ops[0].index] = int(ops[2].value)
    elif base.startswith("global_store_") and len(ops) == 3 and isinstance(ops[2], RdnaSGPR):
      off = sgpr_to_off.get(ops[2].index)
      if off is not None:
        out_offs.add(off)
  return out_offs


def _extract_loop_trip_bound(loop_stmts: typing.Sequence[RdnaLabel | RdnaInstruction]) -> int:
  """Extract the integer trip limit from `s_cmp_lt_i32` / `s_cmp_lt_u32` inside `loop_stmts`.

  Args:
      loop_stmts: Slice of statements inside a natural loop.

  Returns:
      Recovered loop limit (`> 0`), defaulting to `16`.
  """
  for st in reversed(loop_stmts):
    if isinstance(st, RdnaInstruction) and st.opcode.lower().startswith("s_cmp_lt_"):
      for op in reversed(st.operands):
        if isinstance(op, RdnaImmediate):
          return max(1, int(op.value))
  return 16


def _classify_1d_fmac_or_reduction_loop(
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
  limit: int,
  next_cur: int,
  acc_vgpr: int | None,
  *,
  has_fmac: bool,
) -> tuple[str, dict[str, AttributeValue], int, int | None]:
  """Classify a 1D natural loop into `Linear`, `Conv1d`, `Mean`, or `Sum`.

  Args:
      stmts: Full flattened statement sequence.
      limit: Extracted integer loop bound.
      next_cur: Statement index immediately following the loop latch.
      acc_vgpr: Optional accumulator VGPR index.
      has_fmac: Whether the loop body executes `v_fmac_f32` / `v_fma_f32`.

  Returns:
      Quadruple `(op_type, attributes, next_cursor, acc_vgpr)`.
  """
  if has_fmac:
    has_bias = False
    tail_slice = stmts[next_cur : min(len(stmts), next_cur + 6)]
    for offset_t, t_st in enumerate(tail_slice):
      if (
        isinstance(t_st, RdnaInstruction)
        and _base_rdna_op(t_st.opcode) == "v_add_f32"
        and t_st.operands
        and isinstance(t_st.operands[0], RdnaVGPR)
        and t_st.operands[0].index == acc_vgpr
      ):
        has_bias = True
        next_cur = next_cur + offset_t + 1
        break
    if limit < 8 and not has_bias:
      return ("Conv1d", {"k": limit, "kernel_size": limit}, next_cur, acc_vgpr)
    attrs: dict[str, AttributeValue] = {"in_features": limit}
    if has_bias:
      attrs["bias"] = True
    return ("Linear", attrs, next_cur, acc_vgpr)

  end_dpp = next_cur
  is_scaled = False
  while end_dpp < min(len(stmts), next_cur + 24):
    tail_node = stmts[end_dpp]
    if not isinstance(tail_node, RdnaInstruction):
      break
    b_tail = _base_rdna_op(tail_node.opcode)
    if (
      b_tail in _SCHED_INTERLOCK_OPS
      or b_tail.endswith("_dpp")
      or b_tail
      in (
        "v_permlane16_b32",
        "v_add_f32",
        "v_readfirstlane_b32",
        "v_mov_b32",
      )
    ):
      end_dpp += 1
      continue
    if b_tail == "v_mul_f32":
      is_scaled = True
      end_dpp += 1
    break
  return ("Mean" if is_scaled else "Sum", {"num_elements": limit}, end_dpp, acc_vgpr)


def _classify_loop_span(
  span: _LoopSpan,
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
) -> tuple[str, dict[str, AttributeValue], int, int | None]:
  """Classify an outermost `_LoopSpan` into `(op_type, attributes, next_cursor, dest_vgpr_idx)`.

  Args:
      span: Outermost natural loop interval.
      stmts: Full flattened statement sequence.

  Returns:
      Quadruple `(op_type, attributes, next_statement_cursor, accumulator_vgpr_index)`.
  """
  body = stmts[span.start_idx : span.end_idx + 1]
  insts = [s for s in body if isinstance(s, RdnaInstruction)]
  bases = [_base_rdna_op(i.opcode) for i in insts]
  limit = _extract_loop_trip_bound(body)
  next_cur = span.end_idx + 1
  acc_vgpr: int | None = None

  for inst, b_op in zip(insts, bases, strict=True):
    is_acc_op = b_op.startswith("v_wmma_") or b_op in (
      "v_fmac_f32",
      "v_fma_f32",
      "v_add_f32",
      "v_max_f32",
      "v_max_num_f32",
    )
    if is_acc_op and inst.operands and isinstance(inst.operands[0], RdnaVGPR):
      acc_vgpr = inst.operands[0].index
      break

  if any(b.startswith("v_wmma_") for b in bases):
    if next_cur < len(stmts):
      wm_tail = stmts[next_cur]
      if (
        isinstance(wm_tail, RdnaInstruction)
        and _base_rdna_op(wm_tail.opcode) == "v_mov_b32"
        and wm_tail.operands
        and isinstance(wm_tail.operands[0], RdnaVGPR)
      ):
        acc_vgpr = wm_tail.operands[0].index
        next_cur += 1
    return ("Linear", {"in_features": limit, "wmma": True}, next_cur, acc_vgpr)

  has_fmac = any(b in ("v_fmac_f32", "v_fma_f32", "v_mac_f32") for b in bases)
  if span.nested_back_edges >= 3 and has_fmac:
    return ("Conv3d", {"k": limit, "kernel_size": limit}, next_cur, acc_vgpr)

  if span.nested_back_edges == 2:
    if has_fmac:
      return ("Conv2d", {"k": limit, "kernel_size": limit}, next_cur, acc_vgpr)
    if any(b in ("v_max_f32", "v_max_num_f32") for b in bases):
      return ("MaxPool2d", {"k": limit, "kernel_size": limit}, next_cur, acc_vgpr)
    if next_cur < len(stmts):
      pool_tail = stmts[next_cur]
      if isinstance(pool_tail, RdnaInstruction) and _base_rdna_op(pool_tail.opcode) == "v_mul_f32":
        next_cur += 1
    return ("AvgPool2d", {"k": limit, "kernel_size": limit}, next_cur, acc_vgpr)

  return _classify_1d_fmac_or_reduction_loop(stmts, limit, next_cur, acc_vgpr, has_fmac=has_fmac)


def _consume_trailing_norm_scale(
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
  cur: int,
  window_end: int,
  fallback_dst: int,
) -> tuple[int, int]:
  """Consume an optional trailing `v_mul_f32` after a DPP reduction (`Softmax`/`LayerNorm`/`RMSNorm`).

  Args:
      stmts: Flattened statement sequence.
      cur: Index of `v_rcp_f32` or `v_rsq_f32`.
      window_end: Upper scan bound.
      fallback_dst: Fallback destination VGPR index.

  Returns:
      Pair `(next_cursor, dest_vgpr_index)`.
  """
  end_pos = cur + 1
  scan_lim = min(len(stmts), max(window_end, cur + 5))
  while end_pos < min(scan_lim, cur + 5):
    ni = stmts[end_pos]
    if not isinstance(ni, RdnaInstruction):
      break
    nb = _base_rdna_op(ni.opcode)
    if nb in _SCHED_INTERLOCK_OPS:
      end_pos += 1
      continue
    if nb == "v_mul_f32" and ni.operands and isinstance(ni.operands[0], RdnaVGPR):
      return (end_pos + 1, ni.operands[0].index)
    break
  return (end_pos, fallback_dst)


def _is_rmsnorm_square_preamble(
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
  idx: int,
) -> bool:
  """Check whether `stmts[idx]` is `v_mul_f32 v_ms, v_x, v_x` immediately preceding `v_add_f32_dpp`.

  Args:
      stmts: Flattened statement sequence.
      idx: Candidate `v_mul_f32` index.

  Returns:
      `True` if `stmts[idx]` is an `RMSNorm` squaring preamble before a DPP butterfly sum.
  """
  first = stmts[idx]
  if not isinstance(first, RdnaInstruction) or _base_rdna_op(first.opcode) != "v_mul_f32":
    return False
  ops = first.operands
  if len(ops) < 3 or not isinstance(ops[1], RdnaVGPR) or not isinstance(ops[2], RdnaVGPR):
    return False
  if ops[1].index != ops[2].index:
    return False
  nxt = _next_meaningful_insts(stmts, idx + 1, limit=1)
  return bool(nxt and nxt[0][2] == "v_add_f32_dpp")


def _try_match_dpp_window(
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
  idx: int,
  first: RdnaInstruction,
) -> tuple[str, int, int] | None:
  """Recognize Wave32 DPP reduction windows (`Softmax`, `LayerNorm`, `RMSNorm`, `Mean`, `Sum`).

  Args:
      stmts: Flattened statement sequence.
      idx: Starting statement index (pointing to a `*_dpp` or `RMSNorm` square preamble).
      first: Instruction at `stmts[idx]`.

  Returns:
      Triple `(op_type, next_cursor, dest_vgpr_index)` if matched, else `None`.
  """
  is_dpp_start = _base_rdna_op(first.opcode).endswith("_dpp")
  if not is_dpp_start and not _is_rmsnorm_square_preamble(stmts, idx):
    return None

  window_end = min(len(stmts), idx + 64)
  dpp_max_cnt = 0
  dpp_add_cnt = 0
  has_exp = False
  last_end = idx + 1
  dst_v = first.operands[0].index if (first.operands and isinstance(first.operands[0], RdnaVGPR)) else 4

  for cur in range(idx, window_end):
    st = stmts[cur]
    if isinstance(st, RdnaLabel):
      break
    b_op = _base_rdna_op(st.opcode)
    if b_op.startswith(("global_store_", "s_endpgm", "s_cbranch_", "s_branch")):
      break
    dpp_max_cnt += int(b_op in ("v_max_f32_dpp", "v_max_num_f32_dpp"))
    dpp_add_cnt += int(b_op == "v_add_f32_dpp")
    if b_op == "v_exp_f32":
      if dpp_max_cnt == 0:
        break
      has_exp = True
    elif b_op == "v_rcp_f32" and dpp_max_cnt >= 4 and dpp_add_cnt >= 4 and has_exp:
      nxt_c, out_v = _consume_trailing_norm_scale(stmts, cur, window_end, dst_v)
      return ("Softmax", nxt_c, out_v)
    elif b_op == "v_rsq_f32" and dpp_add_cnt >= 4:
      nxt_n, out_n = _consume_trailing_norm_scale(stmts, cur, window_end, dst_v)
      return ("LayerNorm" if dpp_add_cnt >= 8 else "RMSNorm", nxt_n, out_n)

    if b_op in ("v_permlane16_b32", "v_readfirstlane_b32") or b_op.endswith("_dpp"):
      last_end = cur + 1

  while last_end < len(stmts):
    tail_st = stmts[last_end]
    if not isinstance(tail_st, RdnaInstruction):
      break
    tail_b = _base_rdna_op(tail_st.opcode)
    if tail_b in _SCHED_INTERLOCK_OPS or tail_b in _BUTTERFLY_TAIL_OPS:
      if tail_b in _BUTTERFLY_TAIL_OPS and tail_st.operands and isinstance(tail_st.operands[0], RdnaVGPR):
        dst_v = tail_st.operands[0].index
      last_end += 1
      continue
    break

  return ("Sum", last_end, dst_v)


def _next_meaningful_insts(
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
  start: int,
  limit: int = 7,
) -> list[tuple[int, RdnaInstruction, str]]:
  """Collect up to `limit` non-wait/delay instructions starting at `start`.

  Args:
      stmts: Flattened statement sequence.
      start: Starting index.
      limit: Maximum instructions to collect.

  Returns:
      List of `(stmt_index, RdnaInstruction, base_mnemonic)` triples.
  """
  out: list[tuple[int, RdnaInstruction, str]] = []
  cur = start
  while cur < len(stmts) and len(out) < limit:
    st = stmts[cur]
    if isinstance(st, RdnaLabel):
      break
    b_op = _base_rdna_op(st.opcode)
    if b_op not in _SCHED_INTERLOCK_OPS:
      out.append((cur, st, b_op))
    cur += 1
  return out


def _first_vgpr_index(inst: RdnaInstruction, default: int = 4) -> int:
  """Extract the leading `RdnaVGPR` destination index from `inst`, or return `default`.

  Args:
      inst: RDNA instruction CST node.
      default: Fallback VGPR index when `inst.operands[0]` is not an `RdnaVGPR`.

  Returns:
      Destination VGPR index.
  """
  if inst.operands and isinstance(inst.operands[0], RdnaVGPR):
    return inst.operands[0].index
  return default


def _try_match_activation_chain(
  stmts: typing.Sequence[RdnaLabel | RdnaInstruction],
  idx: int,
) -> tuple[str, int, int, tuple[int, ...]] | None:
  """Recognize multi-instruction transcendental (`Sigmoid`/`SiLU`/`Tanh`/`GELU`) and `LeakyReLU` idioms.

  Args:
      stmts: Flattened statement sequence.
      idx: Starting statement index.

  Returns:
      Quadruple `(op_type, next_cursor, dst_vgpr, src_vgprs)` or `None`.
  """
  seq = _next_meaningful_insts(stmts, idx, limit=6)
  if len(seq) >= 3 and seq[0][2] == "v_mul_f32" and seq[1][2].startswith("v_cmp_gt_f32") and seq[2][2] == "v_cndmask_b32":
    src_v = [o.index for o in seq[0][1].operands[1:] if isinstance(o, RdnaVGPR)]
    return ("LeakyReLU", seq[2][0] + 1, _first_vgpr_index(seq[2][1]), tuple(src_v))

  if (
    len(seq) >= 4
    and seq[0][2] == "v_mul_f32"
    and seq[1][2] == "v_exp_f32"
    and seq[2][2] == "v_add_f32"
    and seq[3][2] == "v_rcp_f32"
  ):
    mul0 = seq[0][1]
    scale = 0.0
    src_vgprs: list[int] = []
    for op in mul0.operands[1:]:
      if isinstance(op, RdnaImmediate):
        scale = float(op.value)
      elif isinstance(op, RdnaVGPR):
        src_vgprs.append(op.index)

    if len(seq) >= 6 and seq[4][2] == "v_mov_b32" and seq[5][2] == "v_fmac_f32":
      return ("Tanh", seq[5][0] + 1, _first_vgpr_index(seq[5][1]), tuple(src_vgprs))

    if len(seq) >= 5 and seq[4][2] == "v_mul_f32":
      mul_tail = seq[4][1]
      tail_vgprs = [o.index for o in mul_tail.operands[1:] if isinstance(o, RdnaVGPR)]
      if any(v in src_vgprs for v in tail_vgprs):
        kind_g = "GELU" if abs(scale) > 2.0 else "SiLU"
        return (kind_g, seq[4][0] + 1, _first_vgpr_index(mul_tail), tuple(src_vgprs))

    return ("Sigmoid", seq[3][0] + 1, _first_vgpr_index(seq[3][1]), tuple(src_vgprs))

  return None


def _match_single_pointwise_inst(inst: RdnaInstruction, base: str) -> tuple[str, int, tuple[int, ...]] | None:
  """Map a single pointwise VALU instruction (`ReLU`, `Abs`, `Neg`, `Add`, `Mul`, ...) to an IR op.

  Args:
      inst: RDNA instruction CST node.
      base: Normalized lowercase base mnemonic.

  Returns:
      Triple `(op_type, dst_vgpr, src_vgprs)` or `None` for non-semantic infrastructure ops.
  """
  ops = inst.operands
  if not ops or not isinstance(ops[0], RdnaVGPR):
    return None
  dst_v = ops[0].index
  src_vs = tuple(o.index for o in ops[1:] if isinstance(o, RdnaVGPR))
  imm_vals = [o.value for o in ops[1:] if isinstance(o, RdnaImmediate)]

  if base in ("v_max_f32", "v_max_num_f32"):
    if any(v == 0 or v == 0.0 for v in imm_vals):
      return ("ReLU", dst_v, src_vs)
    return ("Maximum", dst_v, src_vs)
  if base in ("v_min_f32", "v_min_num_f32"):
    return ("Minimum", dst_v, src_vs)
  if base == "v_and_b32" and any(int(v) == 0x7FFFFFFF for v in imm_vals):
    return ("Abs", dst_v, src_vs)
  if base == "v_xor_b32" and any((int(v) & 0xFFFFFFFF) == 0x80000000 for v in imm_vals):
    return ("Neg", dst_v, src_vs)
  if base in ("v_mov_b32", "v_add_f32") and len(ops) >= 2:
    for s_op in ops[1:]:
      if isinstance(s_op, RdnaVGPR) and s_op.absolute and not s_op.negated:
        return ("Abs", dst_v, src_vs)
      if isinstance(s_op, RdnaVGPR) and s_op.negated and base == "v_mov_b32":
        return ("Neg", dst_v, src_vs)

  direct_map: dict[str, str] = {
    "v_add_f32": "Add",
    "v_sub_f32": "Sub",
    "v_mul_f32": "Mul",
    "v_exp_f32": "Exp2",
    "v_log_f32": "Log2",
    "v_rcp_f32": "Reciprocal",
    "v_rsq_f32": "Rsqrt",
    "v_sqrt_f32": "Sqrt",
  }
  mapped = direct_map.get(base)
  return (mapped, dst_v, src_vs) if mapped is not None else None


@dataclasses.dataclass(slots=True)
class _RawDecompileCtx:
  """Mutable register-dataflow and graph builder state during raw RDNA decompilation.

  Attributes:
      graph: Target `LogicalGraph` under construction.
      param_by_off: Kernarg offset to `(name, is_pointer, is_output)` dictionary.
      out_offs: Kernarg offsets feeding `global_store_*` outputs.
      vgpr_producer: Map from VGPR index to producing `LogicalNode` ID.
      sgpr_input_id: Map from SGPR base index to `Input` `LogicalNode` ID.
      off_to_input_id: Map from kernarg byte offset to `Input` `LogicalNode` ID.
      op_counter: Monotonic compute operation counter.
      last_compute_id: Most recently emitted compute `LogicalNode` ID.
  """

  graph: LogicalGraph
  param_by_off: dict[int, tuple[str, bool, bool]]
  out_offs: set[int]
  vgpr_producer: dict[int, str] = dataclasses.field(default_factory=dict)
  sgpr_input_id: dict[int, str] = dataclasses.field(default_factory=dict)
  off_to_input_id: dict[int, str] = dataclasses.field(default_factory=dict)
  op_counter: int = 0
  last_compute_id: str | None = None

  def add_const_node(self, value: int | float) -> str:
    """Append a scalar `Constant` `LogicalNode` to `self.graph` and return its ID.

    Args:
        value: Numeric immediate literal.

    Returns:
        Created `Constant` node ID.
    """
    cid = f"const_{self.op_counter}"
    self.op_counter += 1
    self.graph.nodes[cid] = LogicalNode(id=cid, op_type="Constant", attributes={"value": value})
    return cid

  def add_op_node(
    self,
    op_type: str,
    attrs: dict[str, AttributeValue],
    src_vgprs: typing.Sequence[int],
    dst_vgpr: int | None,
    *,
    explicit_sources: typing.Sequence[str] | None = None,
  ) -> str:
    """Append a compute `LogicalNode` to `self.graph`, wiring incoming register producer edges.

    Args:
        op_type: Canonical IR operation type (`'Linear'`, `'ReLU'`, `'LayerNorm'`, ...).
        attrs: Node attribute dictionary.
        src_vgprs: Source VGPR indices read by this operation.
        dst_vgpr: Optional destination VGPR index written by this operation.
        explicit_sources: Optional pre-resolved positional upstream node IDs (for binary ALU ops).

    Returns:
        Created node identifier.
    """
    nid = f"{op_type.lower()}_{self.op_counter}"
    self.op_counter += 1
    self.graph.nodes[nid] = LogicalNode(id=nid, op_type=op_type, attributes=attrs)
    if explicit_sources is not None and op_type in _BINARY_ALU_OPS:
      for t_idx, src_id in enumerate(explicit_sources):
        self.graph.add_edge(src_id, nid, target_idx=t_idx)
    else:
      wired_srcs: set[str] = set()
      for v_idx in src_vgprs:
        prod = self.vgpr_producer.get(v_idx)
        if prod is not None and prod not in wired_srcs:
          self.graph.add_edge(prod, nid)
          wired_srcs.add(prod)
      if not wired_srcs and self.last_compute_id is not None:
        self.graph.add_edge(self.last_compute_id, nid)
      elif not wired_srcs:
        first_in = next((n_id for n_id, n_obj in self.graph.nodes.items() if n_obj.op_type == "Input"), None)
        if first_in is not None:
          self.graph.add_edge(first_in, nid)
    if dst_vgpr is not None:
      self.vgpr_producer[dst_vgpr] = nid
    self.last_compute_id = nid
    return nid


def _try_handle_io_or_move_stmt(ctx: _RawDecompileCtx, stmt: RdnaInstruction, base: str) -> bool:
  """Handle kernarg pointer loads, SGPR-base global loads, register aliases, and VRAM output stores.

  Args:
      ctx: Active `_RawDecompileCtx`.
      stmt: Current `RdnaInstruction`.
      base: Normalized lowercase base mnemonic.

  Returns:
      `True` if `stmt` was handled as an ABI I/O or register-alias instruction.
  """
  ops = stmt.operands
  if (
    base in ("s_load_dwordx2", "s_load_b64")
    and len(ops) == 3
    and isinstance(ops[0], RdnaSGPR)
    and isinstance(ops[1], RdnaSGPR)
    and ops[1].index == 0
    and isinstance(ops[2], RdnaImmediate)
  ):
    k_off = int(ops[2].value)
    p_meta = ctx.param_by_off.get(k_off)
    if not (k_off in ctx.out_offs or (p_meta is not None and p_meta[2])):
      in_id = ctx.off_to_input_id.get(k_off) or (p_meta[0] if p_meta is not None else f"arg_{len(ctx.off_to_input_id)}")
      if in_id not in ctx.graph.nodes:
        ctx.graph.nodes[in_id] = LogicalNode(id=in_id, op_type="Input", attributes={"name": in_id})
      ctx.off_to_input_id[k_off] = in_id
      ctx.sgpr_input_id[ops[0].index] = in_id
    return True

  if base.startswith("global_load_") and len(ops) == 3 and isinstance(ops[0], RdnaVGPR) and isinstance(ops[2], RdnaSGPR):
    src_in = ctx.sgpr_input_id.get(ops[2].index)
    if src_in is not None:
      ctx.vgpr_producer[ops[0].index] = src_in
    return True

  if base == "v_add_co_u32" and len(ops) == 4 and isinstance(ops[0], RdnaVGPR) and isinstance(ops[2], RdnaSGPR):
    src_in_ptr = ctx.sgpr_input_id.get(ops[2].index)
    if src_in_ptr is not None:
      ctx.vgpr_producer[ops[0].index] = src_in_ptr
    return True

  if (
    base == "v_mov_b32"
    and len(ops) == 2
    and isinstance(ops[0], RdnaVGPR)
    and isinstance(ops[1], RdnaVGPR)
    and not ops[1].negated
    and not ops[1].absolute
    and ops[1].index in ctx.vgpr_producer
  ):
    ctx.vgpr_producer[ops[0].index] = ctx.vgpr_producer[ops[1].index]
    return True

  if base.startswith("global_store_") and len(ops) >= 2 and isinstance(ops[1], RdnaVGPR):
    out_src = ctx.vgpr_producer.get(ops[1].index, ctx.last_compute_id)
    if "output" not in ctx.graph.nodes:
      ctx.graph.nodes["output"] = LogicalNode(id="output", op_type="Output")
    if out_src is not None and not any(e.source == out_src and e.target == "output" for e in ctx.graph.edges):
      ctx.graph.add_edge(out_src, "output")
    return True

  return False


def _handle_fallback_pointwise_or_vptr_load(ctx: _RawDecompileCtx, stmt: RdnaInstruction, base: str) -> None:
  """Lift standalone pointwise VALU instructions or propagate 64-bit vector pointer loads.

  Args:
      ctx: Active `_RawDecompileCtx`.
      stmt: Current `RdnaInstruction`.
      base: Normalized lowercase base mnemonic.
  """
  ops = stmt.operands
  is_prologue_math = base in ("v_mad_u32_u24", "v_lshlrev_b32", "v_cmp_gt_u32", "v_add_co_ci_u32") and (
    bool(ops) and isinstance(ops[0], RdnaVGPR) and ops[0].index <= 3
  )
  if is_prologue_math or base in _SCHED_INTERLOCK_OPS:
    return
  pw = _match_single_pointwise_inst(stmt, base)
  if pw is not None:
    bin_srcs: list[str] | None = None
    if pw[0] in _BINARY_ALU_OPS:
      fallback_in = ctx.last_compute_id or next(
        (n_id for n_id, n_obj in ctx.graph.nodes.items() if n_obj.op_type == "Input"),
        None,
      )
      bin_srcs = []
      for s_op in ops[1:3]:
        if isinstance(s_op, RdnaVGPR):
          bin_srcs.append(ctx.vgpr_producer.get(s_op.index) or fallback_in or ctx.add_const_node(0.0))
        elif isinstance(s_op, RdnaImmediate):
          bin_srcs.append(ctx.add_const_node(s_op.value))
        else:
          bin_srcs.append(fallback_in or ctx.add_const_node(0.0))
      while len(bin_srcs) < 2:
        bin_srcs.append(fallback_in or ctx.add_const_node(0.0))
    ctx.add_op_node(pw[0], {}, pw[2], pw[1], explicit_sources=bin_srcs)
  elif base.startswith("global_load_") and len(ops) == 3 and isinstance(ops[0], RdnaVGPR):
    addr_op = ops[1].base if isinstance(ops[1], RdnaMemory) else ops[1]
    if isinstance(addr_op, RdnaVGPR) and addr_op.index in ctx.vgpr_producer:
      ctx.vgpr_producer[ops[0].index] = ctx.vgpr_producer[addr_op.index]


def decompile_raw_rdna_nodes(
  nodes: typing.Sequence[RdnaNode],
  *,
  kernel_name: str = "DecompiledRdnaKernel",
  kernel_params: typing.Sequence[RdnaKernelParamSpec] = (),
) -> LogicalGraph:
  """Decompile unannotated hardware RDNA CST statements into a structured `LogicalGraph`.

  Args:
      nodes: Raw `RdnaNode` statements (from `RdnaParser` or `decode_hsaco`).
      kernel_name: Logical graph name.
      kernel_params: Optional parameter descriptors recovered from `.hsaco` `NT_AMDGPU_METADATA`.

  Returns:
      Reconstructed `LogicalGraph`.
  """
  stmts = _flatten_executable_stmts(nodes)
  param_by_off: dict[int, tuple[str, bool, bool]] = dict(_parse_yaml_metadata_args(nodes))
  for kp in kernel_params:
    param_by_off[kp.kernarg_offset] = (kp.name, kp.is_pointer, kp.is_output)

  out_offs = _scan_output_kernarg_offsets(stmts)
  loops_by_start = {sp.start_idx: sp for sp in _detect_rdna_loops(stmts)}
  ctx = _RawDecompileCtx(graph=LogicalGraph(name=kernel_name), param_by_off=param_by_off, out_offs=out_offs)

  for off_k, (p_nm, is_ptr, is_out) in sorted(param_by_off.items()):
    if is_ptr and not is_out and off_k not in out_offs and p_nm not in ctx.graph.nodes:
      ctx.graph.nodes[p_nm] = LogicalNode(id=p_nm, op_type="Input", attributes={"name": p_nm})
      ctx.off_to_input_id[off_k] = p_nm

  idx = 0
  while idx < len(stmts):
    if idx in loops_by_start:
      span = loops_by_start[idx]
      op_t, attrs_l, next_i, acc_v = _classify_loop_span(span, stmts)
      loop_srcs = [
        o.index
        for st_l in stmts[span.start_idx : span.end_idx + 1]
        if isinstance(st_l, RdnaInstruction)
        for o in st_l.operands
        if isinstance(o, RdnaVGPR) and o.index in ctx.vgpr_producer
      ]
      ctx.add_op_node(op_t, attrs_l, loop_srcs, acc_v)
      idx = next_i
      continue

    stmt = stmts[idx]
    if not isinstance(stmt, RdnaInstruction):
      idx += 1
      continue

    base = _base_rdna_op(stmt.opcode)
    if _try_handle_io_or_move_stmt(ctx, stmt, base):
      idx += 1
      continue

    dpp_match = _try_match_dpp_window(stmts, idx, stmt)
    if dpp_match is not None:
      src_dpp = [stmt.operands[1].index] if (len(stmt.operands) > 1 and isinstance(stmt.operands[1], RdnaVGPR)) else []
      ctx.add_op_node(dpp_match[0], {}, src_dpp, dpp_match[2])
      idx = dpp_match[1]
      continue

    act_match = _try_match_activation_chain(stmts, idx)
    if act_match is not None:
      ctx.add_op_node(act_match[0], {}, act_match[3], act_match[2])
      idx = act_match[1]
      continue

    _handle_fallback_pointwise_or_vptr_load(ctx, stmt, base)
    idx += 1

  return ctx.graph


def decompile_hsaco_bytes(hsaco_bytes: bytes) -> Result[SwitcherooDomainError, LogicalGraph]:
  """Decode an AMDHSA Code Object v5 ELF64 `.hsaco` binary and lift it into a `LogicalGraph`.

  Args:
      hsaco_bytes: Raw `.hsaco` ELF64 binary bytes.

  Returns:
      `Ok(LogicalGraph)` or `Err(SwitcherooDomainError)`.
  """
  from ml_switcheroo.core.compiler.backends.rdna.hsaco import decode_hsaco

  dec_res = decode_hsaco(hsaco_bytes)
  if isinstance(dec_res, Err):
    return dec_res
  decoded = dec_res.value
  graph = decompile_raw_rdna_nodes(
    decoded.module.statements,
    kernel_name=decoded.kernel_name,
    kernel_params=decoded.params,
  )
  return Ok(graph)
