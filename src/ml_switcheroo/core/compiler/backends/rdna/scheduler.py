"""Static CFG `BoundedLattice` Waitcnt, `s_delay_alu`, and Wave32 VOPD Scheduler for AMD RDNA.

Because AMD RDNA GPUs (`gfx1030`, `gfx1100`, `gfx1150`, `gfx1200`) have no hardware memory
dependency scoreboard, this module statically solves software wait counters and ALU hazard
interlocks over a `ControlFlowGraph`:

1. Strips pre-existing placeholder `s_waitcnt` / `s_wait_*cnt` / `s_delay_alu` instructions.
2. Propagates in-flight `(RdnaCounterKind, reg_name)` queue bindings across branches and loop
   back-edges via `solve_forward_dataflow` (`BoundedLattice` may-analysis), tracking intra-block
   FIFO depths to emit minimal `s_waitcnt vmcnt(v) lgkmcnt(l)` (`gfx1030`-`gfx1150`) or split
   `s_wait_loadcnt` / `s_wait_kmcnt` / `s_wait_dscnt` / `s_wait_storecnt` (`gfx1200`) waits.
3. Inserts `s_delay_alu instid0(VALU_DEP_1)` / `instid0(TRANS32_DEP_1)` (``gfx1100+``) and
   `s_waitcnt_depctr 0xffe3` hazard guards.
4. Optionally packs independent Wave32 VALU pairs into `RdnaDualInstruction` (`v_dual_* :: v_dual_*`).
5. Proves zero unawaited RAW/WAW queue hazards or VOPD conflicts via `verify_rdna_schedule_hazard_free`.
"""

from __future__ import annotations

import re
import typing

from ml_switcheroo_ir import Err, Ok, Result

if typing.TYPE_CHECKING:
  from ml_switcheroo.analysis.cfg import BasicBlock, ControlFlowGraph

from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  GFX_ARCH_PROFILES,
  GfxArchProfileSpec,
  RdnaCounterKind,
  get_gfx_arch_profile,
  resolve_rdna_instruction_spec,
  verify_rdna_dual_instruction,
)
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaAGPR,
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaModifier,
  RdnaNode,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

QueueBinding: typing.TypeAlias = tuple[RdnaCounterKind, str]

_STRIPPED_WAIT_OPS: frozenset[str] = frozenset(
  {
    "s_waitcnt",
    "s_waitcnt_vscnt",
    "s_wait_loadcnt",
    "s_wait_storecnt",
    "s_wait_kmcnt",
    "s_wait_dscnt",
    "s_delay_alu",
    "s_waitcnt_depctr",
  }
)

_BARRIER_OR_EXIT_OPS: frozenset[str] = frozenset({"s_barrier", "s_barrier_signal", "s_barrier_wait", "s_endpgm"})

_VOPD_CANDIDATE_MAP: dict[str, str] = {
  "v_fmac_f32": "v_dual_fmac_f32",
  "v_add_f32": "v_dual_add_f32",
  "v_sub_f32": "v_dual_sub_f32",
  "v_mul_f32": "v_dual_mul_f32",
  "v_mov_b32": "v_dual_mov_b32",
}

_VMCNT_MOD_RE = re.compile(r"^vmcnt\((\d+)\)$", re.IGNORECASE)
_LGKMCNT_MOD_RE = re.compile(r"^lgkmcnt\((\d+)\)$", re.IGNORECASE)
_VSCNT_MOD_RE = re.compile(r"^vscnt\((\d+)\)$", re.IGNORECASE)


def _expand_operand_regs(op: IsaNode) -> tuple[str, ...]:
  """Expand a CST operand node into all physical 32-bit register identifiers it touches.

  Args:
      op: RDNA CST operand node.

  Returns:
      Tuple of canonical register names (`'v4'`, `'s6'`, `'vcc_lo'`, `'exec_lo'`, etc.).
  """
  if isinstance(op, RdnaVGPR):
    return tuple(f"v{op.index + k}" for k in range(max(1, op.count)))
  if isinstance(op, RdnaSGPR):
    return tuple(f"s{op.index + k}" for k in range(max(1, op.count)))
  if isinstance(op, RdnaAGPR):
    return tuple(f"a{op.index + k}" for k in range(max(1, op.count)))
  if isinstance(op, RdnaSpecialReg):
    low = op.name.lower()
    if low in ("null", "off"):
      return ()
    if low == "vcc":
      return ("vcc_lo", "vcc_hi")
    if low == "exec":
      return ("exec_lo", "exec_hi")
    return (low,)
  if isinstance(op, RdnaMemory):
    return _expand_operand_regs(op.base) if isinstance(op.base, IsaNode) else ()
  return ()


def _extract_special_ctrl_rw(
  base_mnem: str,
  ops: list[IsaNode],
) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
  """Extract `(writes, reads)` for SALU/VOPC comparison, branch, and `saveexec` instructions.

  Args:
      base_mnem: Normalized lowercase RDNA base mnemonic.
      ops: Instruction operand list.

  Returns:
      Pair `(written_regs, read_regs)` if handled, else `None`.
  """
  if base_mnem.startswith("s_cmp_"):
    reads_cmp = [r for op in ops for r in _expand_operand_regs(op)]
    return (("scc",), tuple(dict.fromkeys(reads_cmp)))

  if base_mnem.startswith("s_cbranch_"):
    flag = "scc" if "scc" in base_mnem else ("vcc_lo" if "vcc" in base_mnem else "exec_lo")
    return ((), (flag,))

  if base_mnem in ("s_and_saveexec_b32", "s_or_saveexec_b32"):
    writes_ex = [*(_expand_operand_regs(ops[0]) if ops else ()), "exec_lo"]
    reads_ex = ["exec_lo", *(r for op in ops[1:] for r in _expand_operand_regs(op))]
    return (tuple(dict.fromkeys(writes_ex)), tuple(dict.fromkeys(reads_ex)))

  if base_mnem.startswith("v_cmp_"):
    if len(ops) == 2:
      return (("vcc_lo",), tuple(dict.fromkeys(r for op in ops for r in _expand_operand_regs(op))))
    writes_vc = list(_expand_operand_regs(ops[0])) if ops else []
    reads_vc = [r for op in ops[1:] for r in _expand_operand_regs(op)]
    return (tuple(dict.fromkeys(writes_vc)), tuple(dict.fromkeys(reads_vc)))

  return None


def _extract_single_inst_rw(inst: RdnaInstruction) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Extract `(written_regs, read_regs)` for a single `RdnaInstruction`.

  Args:
      inst: RDNA instruction CST node.

  Returns:
      Pair `(written_regs, read_regs)` of canonical physical register identifiers.
  """
  spec, base_mnem, _ = resolve_rdna_instruction_spec(inst.opcode)
  ops = list(inst.operands)
  special = _extract_special_ctrl_rw(base_mnem, ops)
  if special is not None:
    return special

  dest_count = 0
  if base_mnem in ("v_add_co_u32", "v_sub_co_u32", "v_add_co_ci_u32", "v_sub_co_ci_u32") and len(ops) >= 2:
    dest_count = 2
  elif (spec is not None and spec.has_dest_operand and ops) or (
    spec is None and ops and not base_mnem.startswith(("global_store", "ds_write", "ds_store", "s_wait", "s_branch"))
  ):
    dest_count = 1

  writes: list[str] = []
  reads: list[str] = []
  for idx, op in enumerate(ops):
    (writes if idx < dest_count else reads).extend(_expand_operand_regs(op))

  if base_mnem in ("v_fmac_f32", "v_dual_fmac_f32") or base_mnem.startswith("v_wmma_"):
    reads.extend(w_reg for w_reg in writes if w_reg not in reads)

  return (tuple(dict.fromkeys(writes)), tuple(dict.fromkeys(reads)))


def _extract_node_rw(node: RdnaInstruction | RdnaDualInstruction) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Extract `(written_regs, read_regs)` for an `RdnaInstruction` or `RdnaDualInstruction`.

  Args:
      node: RDNA instruction or VOPD dual-instruction CST node.

  Returns:
      Pair `(written_regs, read_regs)`.
  """
  if isinstance(node, RdnaDualInstruction):
    wx, rx = _extract_single_inst_rw(node.op_x)
    wy, ry = _extract_single_inst_rw(node.op_y)
    return (tuple(dict.fromkeys((*wx, *wy))), tuple(dict.fromkeys((*rx, *ry))))
  return _extract_single_inst_rw(node)


def _build_rdna_cfg(
  nodes: typing.Sequence[RdnaNode],
) -> tuple[ControlFlowGraph, dict[int, int]]:
  """Build a `ControlFlowGraph` over `nodes`, mapping `id(inst_node)` to its index in `nodes`.

  Args:
      nodes: Sequence of `RdnaNode` statements.

  Returns:
      Pair `(cfg, node_obj_id_to_index)`.
  """
  from ml_switcheroo.analysis.cfg import ControlFlowGraph

  cfg = ControlFlowGraph()
  inst_to_idx: dict[int, int] = {}
  current: BasicBlock | None = None
  auto_id = 0

  for idx, node in enumerate(nodes):
    if isinstance(node, RdnaLabel):
      nxt = cfg.get_or_create_block(node.name)
      if current is not None:
        current.add_successor(nxt)
      current = nxt
    elif isinstance(node, (RdnaInstruction, RdnaDualInstruction)):
      if current is None:
        current = cfg.get_or_create_block(f"__bb_{auto_id}")
        auto_id += 1
      current.add_instruction(node)
      inst_to_idx[id(node)] = idx

      if isinstance(node, RdnaInstruction):
        _, base_op, _ = resolve_rdna_instruction_spec(node.opcode)
        if base_op == "s_branch" or base_op.startswith("s_cbranch_"):
          target_name: str | None = None
          for op in reversed(node.operands):
            if isinstance(op, (RdnaLabelRef, RdnaLabel)) and op.name:
              target_name = op.name
              break
          if target_name is not None:
            current.add_successor(cfg.get_or_create_block(target_name))
          if base_op.startswith("s_cbranch_"):
            fallthrough = cfg.get_or_create_block(f"__bb_{auto_id}")
            auto_id += 1
            current.add_successor(fallthrough)
            current = fallthrough
          else:
            current = None
        elif base_op == "s_endpgm":
          current = None

  return cfg, inst_to_idx


def _produced_queue_bindings(node: RdnaNode) -> tuple[RdnaCounterKind, frozenset[str]]:
  """Return `(counter_kind, protected_regs)` produced by an async memory/LDS instruction.

  Args:
      node: RDNA CST node.

  Returns:
      Pair `(counter_kind, protected_register_set)`.
  """
  if not isinstance(node, RdnaInstruction):
    return ("NONE", frozenset())
  spec, _, _ = resolve_rdna_instruction_spec(node.opcode)
  if spec is None or spec.counter_kind == "NONE":
    return ("NONE", frozenset())
  writes, reads = _extract_single_inst_rw(node)
  if spec.counter_kind == "VSCNT":
    val_regs = _expand_operand_regs(node.operands[1]) if len(node.operands) >= 2 else reads
    return ("VSCNT", frozenset(val_regs))
  if spec.counter_kind == "LGKMCNT_LDS" and not spec.has_dest_operand:
    val_ds = _expand_operand_regs(node.operands[1]) if len(node.operands) >= 2 else reads
    return ("LGKMCNT_LDS", frozenset(val_ds))
  return (spec.counter_kind, frozenset(writes))


def _emit_wait_nodes_for_thresholds(
  profile: GfxArchProfileSpec,
  thresholds: typing.Mapping[RdnaCounterKind, int],
) -> list[RdnaInstruction]:
  """Synthesize generation-legal `s_waitcnt` or split `s_wait_*cnt` instructions for `thresholds`.

  Args:
      profile: Target `GfxArchProfileSpec`.
      thresholds: Required maximum remaining FIFO depth per `RdnaCounterKind`.

  Returns:
      List of concrete wait `RdnaInstruction` nodes.
  """
  out: list[RdnaInstruction] = []
  if profile.use_split_waitcnt:
    split_ops: tuple[tuple[RdnaCounterKind, str], ...] = (
      ("VMCNT", "s_wait_loadcnt"),
      ("LGKMCNT_SMEM", "s_wait_kmcnt"),
      ("LGKMCNT_LDS", "s_wait_dscnt"),
      ("VSCNT", "s_wait_storecnt"),
    )
    for kind, op_name in split_ops:
      if kind in thresholds:
        out.append(RdnaInstruction(opcode=op_name, operands=[RdnaImmediate(value=thresholds[kind], is_hex=True)]))
    return out

  mods: list[RdnaModifier] = []
  if "VMCNT" in thresholds:
    mods.append(RdnaModifier(name=f"vmcnt({thresholds['VMCNT']})"))
  lgkm_vals = [thresholds[k] for k in ("LGKMCNT_SMEM", "LGKMCNT_LDS") if k in thresholds]
  if lgkm_vals:
    mods.append(RdnaModifier(name=f"lgkmcnt({min(lgkm_vals)})"))
  if mods:
    out.append(RdnaInstruction(opcode="s_waitcnt", modifiers=mods))
  if "VSCNT" in thresholds:
    out.append(
      RdnaInstruction(
        opcode="s_waitcnt_vscnt",
        operands=[RdnaSpecialReg(name="null"), RdnaImmediate(value=thresholds["VSCNT"], is_hex=True)],
      )
    )
  return out


def _compute_fifo_wait_threshold(
  fifo: list[frozenset[str]],
  conflicting_regs: set[str],
  has_cross_block_conflict: bool,
) -> int:
  """Compute exact minimal remaining FIFO count (`0..N-1`) retiring all `conflicting_regs`.

  Args:
      fifo: Ordered intra-block FIFO entries (oldest at index 0, newest at `len(fifo) - 1`).
      conflicting_regs: Touched registers requiring retirement.
      has_cross_block_conflict: Whether an incoming cross-block binding also matched.

  Returns:
      Maximum allowed remaining queue depth (`0` when newest or cross-block entry conflicts).
  """
  if has_cross_block_conflict or not fifo:
    return 0
  newest_conflict_pos = -1
  for pos, entry_regs in enumerate(fifo):
    if entry_regs & conflicting_regs:
      newest_conflict_pos = pos
  return max(0, len(fifo) - 1 - newest_conflict_pos)


def _step_dataflow_bindings(
  node: RdnaInstruction | RdnaDualInstruction,
  active: set[QueueBinding],
  use_split: bool,
) -> set[QueueBinding]:
  """Advance abstract cross-block `QueueBinding` set across `node` (retiring awaited queues).

  Args:
      node: Instruction node inside a basic block.
      active: Current abstract active `(counter_kind, reg_name)` set.
      use_split: Whether `LGKMCNT_SMEM` and `LGKMCNT_LDS` drain independently (`gfx1200`).

  Returns:
      Updated `QueueBinding` set after executing `node`.
  """
  nxt = set(active)
  if isinstance(node, RdnaInstruction):
    _, base_op, _ = resolve_rdna_instruction_spec(node.opcode)
    if base_op in _BARRIER_OR_EXIT_OPS:
      return set()

  writes, reads = _extract_node_rw(node)
  touched = set(writes) | set(reads)
  triggered_kinds: set[RdnaCounterKind] = set()
  for kind, reg_name in nxt:
    if reg_name in touched and (kind != "VSCNT" or reg_name in writes):
      triggered_kinds.add(kind)
  if not use_split and ({"LGKMCNT_SMEM", "LGKMCNT_LDS"} & triggered_kinds):
    triggered_kinds.update(("LGKMCNT_SMEM", "LGKMCNT_LDS"))
  if triggered_kinds:
    nxt = {(k, r) for k, r in nxt if k not in triggered_kinds}

  prod_kind, prod_regs = _produced_queue_bindings(node)
  if prod_kind != "NONE":
    nxt.update((prod_kind, r) for r in prod_regs)
  return nxt


def _solve_block_incoming_bindings(
  nodes: typing.Sequence[RdnaNode],
  cfg: ControlFlowGraph,
  use_split: bool,
) -> dict[str, frozenset[QueueBinding]]:
  """Solve forward-dataflow incoming `QueueBinding` sets at every CFG basic block entry.

  Args:
      nodes: Stripped `RdnaNode` sequence.
      cfg: Constructed `ControlFlowGraph`.
      use_split: Whether target uses split GFX12 wait counters.

  Returns:
      Mapping from `block_id` to incoming `frozenset[QueueBinding]`.
  """
  universe_set: set[QueueBinding] = set()
  for node in nodes:
    p_kind, p_regs = _produced_queue_bindings(node)
    if p_kind != "NONE":
      universe_set.update((p_kind, r) for r in p_regs)
  if not cfg.blocks or not universe_set:
    return {}

  from ml_switcheroo.analysis.cfg import make_frozenset_bounded_lattice, solve_forward_dataflow

  lattice = make_frozenset_bounded_lattice(frozenset(universe_set))

  def _transfer(block: BasicBlock, in_state: frozenset[QueueBinding]) -> frozenset[QueueBinding]:
    """Propagate in-flight memory/LDS queue bindings across `block`.

    Args:
        block: CFG `BasicBlock` under analysis.
        in_state: Incoming may-be-in-flight `QueueBinding` set.

    Returns:
        Outgoing `QueueBinding` set at end of `block`.
    """
    cur = set(in_state)
    for item in [i for i in block.instructions if isinstance(i, (RdnaInstruction, RdnaDualInstruction))]:
      cur = _step_dataflow_bindings(item, cur, use_split)
    return frozenset(cur)

  in_map, _ = solve_forward_dataflow(cfg, lattice, _transfer)
  return in_map


def _drain_barrier_or_exit_queues(
  base_op: str,
  profile: GfxArchProfileSpec,
  fifos: dict[RdnaCounterKind, list[frozenset[str]]],
  cross_in: dict[RdnaCounterKind, set[str]],
) -> dict[RdnaCounterKind, int]:
  """Drain active async queues at a workgroup barrier or `s_endpgm`, returning wait thresholds.

  Args:
      base_op: Barrier or exit mnemonic.
      profile: Target `GfxArchProfileSpec`.
      fifos: Mutable intra-block FIFO queues.
      cross_in: Mutable cross-block hazard sets.

  Returns:
      Dictionary of zeroed wait thresholds to emit.
  """
  thresholds: dict[RdnaCounterKind, int] = {}
  for k_drain in ("VMCNT", "LGKMCNT_SMEM", "LGKMCNT_LDS", "VSCNT"):
    if fifos[k_drain] or cross_in[k_drain]:
      if k_drain != "VSCNT" or base_op != "s_endpgm" or profile.use_split_waitcnt:
        thresholds[k_drain] = 0
      fifos[k_drain].clear()
      cross_in[k_drain].clear()
  return thresholds


def _schedule_block_waits(
  block: BasicBlock,
  in_bindings: frozenset[QueueBinding],
  inst_to_idx: typing.Mapping[int, int],
  profile: GfxArchProfileSpec,
) -> dict[int, list[RdnaInstruction]]:
  """Compute exact pre-instruction wait nodes for a single CFG `BasicBlock`.

  Args:
      block: CFG basic block.
      in_bindings: Incoming cross-block `QueueBinding` set from `solve_forward_dataflow`.
      inst_to_idx: Mapping from `id(node)` to statement index.
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Mapping from statement index to wait `RdnaInstruction` list to insert immediately before it.
  """
  waits_before: dict[int, list[RdnaInstruction]] = {}
  cross_in: dict[RdnaCounterKind, set[str]] = {
    "VMCNT": set(),
    "VSCNT": set(),
    "LGKMCNT_SMEM": set(),
    "LGKMCNT_LDS": set(),
  }
  for kind, reg_name in in_bindings:
    cross_in[kind].add(reg_name)

  fifos: dict[RdnaCounterKind, list[frozenset[str]]] = {
    "VMCNT": [],
    "VSCNT": [],
    "LGKMCNT_SMEM": [],
    "LGKMCNT_LDS": [],
  }

  for item in [i for i in block.instructions if isinstance(i, (RdnaInstruction, RdnaDualInstruction))]:
    s_idx = inst_to_idx[id(item)]
    base_op = resolve_rdna_instruction_spec(item.opcode)[1] if isinstance(item, RdnaInstruction) else ""

    if base_op in _BARRIER_OR_EXIT_OPS:
      thresholds = _drain_barrier_or_exit_queues(base_op, profile, fifos, cross_in)
    else:
      thresholds = {}
      writes, reads = _extract_node_rw(item)
      touched = set(writes) | set(reads)
      write_set = set(writes)
      for q_kind in ("VMCNT", "LGKMCNT_SMEM", "LGKMCNT_LDS", "VSCNT"):
        check_set = write_set if q_kind == "VSCNT" else touched
        cross_hit = bool(cross_in[q_kind] & check_set)
        if cross_hit or any(entry & check_set for entry in fifos[q_kind]):
          rem = _compute_fifo_wait_threshold(fifos[q_kind], check_set, cross_hit)
          thresholds[q_kind] = rem
          cross_in[q_kind].clear()
          fifos[q_kind] = fifos[q_kind][len(fifos[q_kind]) - rem :] if rem > 0 else []

      if not profile.use_split_waitcnt and ({"LGKMCNT_SMEM", "LGKMCNT_LDS"} & set(thresholds)):
        combined_rem = min(thresholds.get("LGKMCNT_SMEM", 0), thresholds.get("LGKMCNT_LDS", 0))
        for lk in ("LGKMCNT_SMEM", "LGKMCNT_LDS"):
          cross_in[lk].clear()
          fifos[lk] = fifos[lk][len(fifos[lk]) - combined_rem :] if combined_rem > 0 else []

    if thresholds:
      waits_before[s_idx] = _emit_wait_nodes_for_thresholds(profile, thresholds)

    p_kind, p_regs = _produced_queue_bindings(item)
    if p_kind in fifos and p_regs:
      fifos[p_kind].append(p_regs)

  return waits_before


def _insert_alu_delays_and_depctr(
  nodes: typing.Sequence[RdnaNode],
  profile: GfxArchProfileSpec,
) -> list[RdnaNode]:
  """Insert `s_delay_alu` (``gfx1100+``) and `s_waitcnt_depctr` VALU->SALU/SGPR hazard guards.

  Args:
      nodes: Waitcnt-scheduled `RdnaNode` sequence.
      profile: Target `GfxArchProfileSpec`.

  Returns:
      Hazard-interlocked `RdnaNode` list.
  """
  out: list[RdnaNode] = []
  prev_valu_writes: set[str] = set()
  prev_pipe: str = ""

  for node in nodes:
    if isinstance(node, RdnaLabel):
      prev_valu_writes = set()
      prev_pipe = ""
      out.append(node)
      continue

    if not isinstance(node, RdnaInstruction):
      out.append(node)
      continue

    spec, base_op, _ = resolve_rdna_instruction_spec(node.opcode)
    cur_pipe = spec.pipe if spec is not None else "VALU"
    writes, reads = _extract_single_inst_rw(node)
    read_set = set(reads)

    if prev_valu_writes & read_set:
      has_sgpr_or_vcc = any(r.startswith(("s", "vcc")) for r in (prev_valu_writes & read_set))
      if has_sgpr_or_vcc and cur_pipe in ("SALU", "BRANCH"):
        out.append(RdnaInstruction(opcode="s_waitcnt_depctr", operands=[RdnaImmediate(value=0xFFE3, is_hex=True)]))
      elif profile.supports_s_delay_alu and cur_pipe in ("VALU", "VALU_TRANS", "DPP", "VOPC"):
        dep_tok = "instid0(TRANS32_DEP_1)" if prev_pipe == "VALU_TRANS" else "instid0(VALU_DEP_1)"
        out.append(RdnaInstruction(opcode="s_delay_alu", modifiers=[RdnaModifier(name=dep_tok)]))

    out.append(node)

    if cur_pipe in ("VALU", "VALU_TRANS", "DPP", "VOPC"):
      prev_valu_writes = set(writes)
      prev_pipe = cur_pipe
    elif base_op not in ("s_delay_alu", "s_nop"):
      prev_valu_writes = set()
      prev_pipe = cur_pipe

  return out


def _try_convert_to_vopd_half(inst: RdnaInstruction) -> RdnaInstruction | None:
  """Convert a single-dword VALU instruction into its `v_dual_*` counterpart if eligible.

  Args:
      inst: Candidate `RdnaInstruction`.

  Returns:
      Converted `v_dual_*` `RdnaInstruction`, or `None` if ineligible for VOPD packing.
  """
  if inst.modifiers:
    return None
  dual_op = _VOPD_CANDIDATE_MAP.get(inst.opcode.strip().lower())
  if dual_op is None:
    return None
  for op in inst.operands:
    if isinstance(op, (RdnaVGPR, RdnaSGPR, RdnaAGPR, RdnaSpecialReg)):
      if op.negated or op.absolute:
        return None
      if isinstance(op, (RdnaVGPR, RdnaSGPR, RdnaAGPR)) and op.count != 1:
        return None
    elif not isinstance(op, RdnaImmediate):
      return None
  return RdnaInstruction(opcode=dual_op, operands=list(inst.operands))


def _pack_vopd_pairs(
  nodes: typing.Sequence[RdnaNode],
  profile: GfxArchProfileSpec,
) -> list[RdnaNode]:
  """Fuse adjacent independent Wave32 VALU instructions into `RdnaDualInstruction` VOPD pairs.

  Args:
      nodes: Scheduled `RdnaNode` sequence.
      profile: Target `GfxArchProfileSpec` (`supports_vopd == True`).

  Returns:
      VOPD-packed `RdnaNode` sequence.
  """
  if not profile.supports_vopd:
    return list(nodes)

  packed: list[RdnaNode] = []
  idx = 0
  n = len(nodes)
  while idx < n:
    cur = nodes[idx]
    if isinstance(cur, RdnaInstruction) and idx + 1 < n:
      nxt = nodes[idx + 1]
      if isinstance(nxt, RdnaInstruction):
        dx = _try_convert_to_vopd_half(cur)
        dy = _try_convert_to_vopd_half(nxt)
        if dx is not None and dy is not None:
          wx, rx = _extract_single_inst_rw(cur)
          wy, ry = _extract_single_inst_rw(nxt)
          # Zero RAW (wx & ry), WAR (rx & wy), or WAW (wx & wy) dependency
          has_hazard = bool((set(wx) & set(ry)) | (set(rx) & set(wy)) | (set(wx) & set(wy)))
          if not has_hazard:
            cand_dual = RdnaDualInstruction(op_x=dx, op_y=dy)
            if isinstance(verify_rdna_dual_instruction(cand_dual, gfx_arch=profile.gfx_arch), Ok):
              packed.append(cand_dual)
              idx += 2
              continue
    packed.append(cur)
    idx += 1
  return packed


def schedule_rdna_nodes(
  nodes: typing.Sequence[RdnaNode],
  *,
  gfx_arch: str = "gfx1030",
  apply_vopd: bool = False,
) -> list[RdnaNode]:
  """Schedule `s_waitcnt` / `s_wait_*cnt`, `s_delay_alu`, and optional VOPD pairs across `nodes`.

  Args:
      nodes: Unscheduled or macro-emitted `RdnaNode` sequence.
      gfx_arch: Target GFX microarchitecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
      apply_vopd: Whether to pack independent Wave32 VALU pairs into `RdnaDualInstruction` (``gfx1100+``).

  Returns:
      Scheduled `list[RdnaNode]` with hardware-accurate memory/LDS waits and ALU interlocks.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  profile = prof_res.value if isinstance(prof_res, Ok) else GFX_ARCH_PROFILES["gfx1030"]
  return _schedule_with_resolved_profile(nodes, profile, apply_vopd=apply_vopd)


def _schedule_with_resolved_profile(
  nodes: typing.Sequence[RdnaNode],
  profile: GfxArchProfileSpec,
  *,
  apply_vopd: bool,
) -> list[RdnaNode]:
  """Execute waitcnt, ALU delay, and optional VOPD scheduling under a resolved `GfxArchProfileSpec`.

  Args:
      nodes: Input `RdnaNode` stream.
      profile: Target `GfxArchProfileSpec`.
      apply_vopd: Whether to enable VOPD dual-issue packing.

  Returns:
      Scheduled `list[RdnaNode]`.
  """
  stripped: list[RdnaNode] = [
    n
    for n in nodes
    if not (isinstance(n, RdnaInstruction) and resolve_rdna_instruction_spec(n.opcode)[1] in _STRIPPED_WAIT_OPS)
  ]

  if apply_vopd:
    stripped = _pack_vopd_pairs(stripped, profile)

  cfg, inst_to_idx = _build_rdna_cfg(stripped)
  in_map = _solve_block_incoming_bindings(stripped, cfg, profile.use_split_waitcnt)

  waits_by_idx: dict[int, list[RdnaInstruction]] = {}
  for bid, block in cfg.blocks.items():
    b_waits = _schedule_block_waits(block, in_map.get(bid, frozenset()), inst_to_idx, profile)
    waits_by_idx.update(b_waits)

  wait_scheduled: list[RdnaNode] = []
  for idx, node in enumerate(stripped):
    wait_scheduled.extend(waits_by_idx.get(idx, ()))
    wait_scheduled.append(node)

  return _insert_alu_delays_and_depctr(wait_scheduled, profile)


def _parse_int_operand(inst: RdnaInstruction, op_pos: int = 0) -> int | None:
  """Extract an integer immediate value from `inst.operands[op_pos]`, or return `None`.

  Args:
      inst: RDNA instruction CST node.
      op_pos: Operand index to inspect.

  Returns:
      Parsed integer value or `None`.
  """
  if len(inst.operands) <= op_pos:
    return None
  op = inst.operands[op_pos]
  if isinstance(op, RdnaImmediate):
    return int(op.value)
  txt = op.to_text().strip()
  if txt.startswith(("0x", "0X")):
    return int(txt, 16)
  return int(txt) if txt.isdigit() else None


def _trim_sim_queue(
  q_key: str,
  rem: int,
  fifos: dict[str, list[frozenset[str]]],
  cross_in: dict[str, set[str]],
) -> None:
  """Trim simulated FIFO `q_key` to at most `rem` newest entries, clearing `cross_in` when `rem == 0`.

  Args:
      q_key: Queue identifier (`'VMCNT'`, `'VSCNT'`, `'KMCNT'`, `'DSCNT'`).
      rem: Maximum remaining entries allowed.
      fifos: Mutable simulated FIFO dictionary.
      cross_in: Mutable cross-block hazard set dictionary.
  """
  fifos[q_key] = fifos[q_key][len(fifos[q_key]) - rem :] if rem > 0 else []
  if rem == 0:
    cross_in[q_key].clear()


def _apply_unified_s_waitcnt(
  inst: RdnaInstruction,
  fifos: dict[str, list[frozenset[str]]],
  cross_in: dict[str, set[str]],
) -> None:
  """Apply a pre-GFX12 unified `s_waitcnt` instruction to simulated queues.

  Args:
      inst: `s_waitcnt` `RdnaInstruction`.
      fifos: Mutable simulated FIFO dictionary.
      cross_in: Mutable cross-block hazard set dictionary.
  """
  tokens = [m.name.strip() for m in inst.modifiers] + [o.to_text().strip() for o in inst.operands]
  if not tokens:
    for k in ("VMCNT", "KMCNT", "DSCNT"):
      _trim_sim_queue(k, 0, fifos, cross_in)
    return
  for tok in tokens:
    m_vm = _VMCNT_MOD_RE.match(tok)
    if m_vm is not None:
      _trim_sim_queue("VMCNT", int(m_vm.group(1)), fifos, cross_in)
    m_lg = _LGKMCNT_MOD_RE.match(tok)
    if m_lg is not None:
      rem_l = int(m_lg.group(1))
      if rem_l == 0:
        _trim_sim_queue("KMCNT", 0, fifos, cross_in)
        _trim_sim_queue("DSCNT", 0, fifos, cross_in)
      else:
        combined = fifos["KMCNT"] + fifos["DSCNT"]
        if rem_l < len(combined):
          fifos["KMCNT"].clear()
          fifos["DSCNT"] = combined[len(combined) - rem_l :]
    m_vs = _VSCNT_MOD_RE.match(tok)
    if m_vs is not None:
      _trim_sim_queue("VSCNT", int(m_vs.group(1)), fifos, cross_in)


def _apply_wait_to_sim_queues(
  inst: RdnaInstruction,
  base_op: str,
  fifos: dict[str, list[frozenset[str]]],
  cross_in: dict[str, set[str]],
) -> None:
  """Apply an explicit wait/barrier instruction to simulated hardware FIFO and cross-block queues.

  Args:
      inst: Wait or barrier `RdnaInstruction`.
      base_op: Normalized lowercase mnemonic.
      fifos: Mutable simulated intra-block FIFO queues (`'VMCNT'`, `'VSCNT'`, `'KMCNT'`, `'DSCNT'`).
      cross_in: Mutable incoming cross-block hazard sets.
  """
  if base_op in ("s_barrier", "s_barrier_wait"):
    for k in ("VMCNT", "VSCNT", "KMCNT", "DSCNT"):
      _trim_sim_queue(k, 0, fifos, cross_in)
  elif base_op == "s_waitcnt":
    _apply_unified_s_waitcnt(inst, fifos, cross_in)
  elif base_op == "s_waitcnt_vscnt":
    rem_vs = _parse_int_operand(inst, 1)
    if rem_vs is not None:
      _trim_sim_queue("VSCNT", rem_vs, fifos, cross_in)
  else:
    split_map = {
      "s_wait_loadcnt": "VMCNT",
      "s_wait_storecnt": "VSCNT",
      "s_wait_kmcnt": "KMCNT",
      "s_wait_dscnt": "DSCNT",
    }
    q_key = split_map.get(base_op)
    if q_key is not None:
      rem_s = _parse_int_operand(inst, 0)
      if rem_s is not None:
        _trim_sim_queue(q_key, rem_s, fifos, cross_in)


def _step_verified_cross_bindings(
  node: RdnaNode,
  active: set[tuple[str, str]],
) -> set[tuple[str, str]]:
  """Advance cross-block `(queue_key, reg_name)` state across explicit waits in an already-scheduled stream.

  Args:
      node: Scheduled `RdnaNode` inside a basic block.
      active: Active `(queue_key, reg_name)` bindings (`queue_key` in `'VMCNT'`, `'VSCNT'`, `'KMCNT'`, `'DSCNT'`).

  Returns:
      Updated active `(queue_key, reg_name)` set after `node`.
  """
  fifos: dict[str, list[frozenset[str]]] = {"VMCNT": [], "VSCNT": [], "KMCNT": [], "DSCNT": []}
  cross_in: dict[str, set[str]] = {"VMCNT": set(), "VSCNT": set(), "KMCNT": set(), "DSCNT": set()}
  for q_k, r_nm in active:
    cross_in[q_k].add(r_nm)

  if isinstance(node, RdnaInstruction):
    _, base_op, _ = resolve_rdna_instruction_spec(node.opcode)
    _apply_wait_to_sim_queues(node, base_op, fifos, cross_in)

  p_kind, p_regs = _produced_queue_bindings(node)
  kind_to_q = {"VMCNT": "VMCNT", "VSCNT": "VSCNT", "LGKMCNT_SMEM": "KMCNT", "LGKMCNT_LDS": "DSCNT"}
  q_prod = kind_to_q.get(p_kind)
  if q_prod is not None:
    cross_in[q_prod].update(p_regs)

  out: set[tuple[str, str]] = set()
  for q_k, r_set in cross_in.items():
    out.update((q_k, r) for r in r_set)
  return out


def _verify_single_block_hazards(
  block: BasicBlock,
  in_state: frozenset[tuple[str, str]],
  profile: GfxArchProfileSpec,
) -> Result[SwitcherooDomainError, None]:
  """Simulate hardware queues through `block` and return `Err` on any unawaited hazard or VOPD fault.

  Args:
      block: CFG `BasicBlock` under verification.
      in_state: Incoming may-be-in-flight `(queue_key, reg_name)` bindings at block entry.
      profile: Target `GfxArchProfileSpec`.

  Returns:
      `Ok(None)` when hazard-free, or `Err(IsaBinaryCodecFault)`.
  """
  fifos: dict[str, list[frozenset[str]]] = {"VMCNT": [], "VSCNT": [], "KMCNT": [], "DSCNT": []}
  cross_in: dict[str, set[str]] = {"VMCNT": set(), "VSCNT": set(), "KMCNT": set(), "DSCNT": set()}
  for q_k, r_nm in in_state:
    cross_in[q_k].add(r_nm)

  kind_to_q = {"VMCNT": "VMCNT", "VSCNT": "VSCNT", "LGKMCNT_SMEM": "KMCNT", "LGKMCNT_LDS": "DSCNT"}

  for item in [i for i in block.instructions if isinstance(i, (RdnaInstruction, RdnaDualInstruction))]:
    if isinstance(item, RdnaDualInstruction):
      vopd_res = verify_rdna_dual_instruction(item, gfx_arch=profile.gfx_arch)
      if isinstance(vopd_res, Err):
        return vopd_res
      wx, rx = _extract_single_inst_rw(item.op_x)
      wy, ry = _extract_single_inst_rw(item.op_y)
      if (set(wx) & set(ry)) | (set(rx) & set(wy)) | (set(wx) & set(wy)):
        return Err(
          IsaBinaryCodecFault(
            "rdna",
            profile.gfx_arch,
            "vopd",
            f"{item.op_x.opcode}::{item.op_y.opcode}",
            "Intra-VOPD RAW/WAR/WAW data dependency between OpX and OpY.",
          )
        )

    op_label = item.opcode if isinstance(item, RdnaInstruction) else f"{item.op_x.opcode}::{item.op_y.opcode}"
    if isinstance(item, RdnaInstruction):
      spec, base_op, _ = resolve_rdna_instruction_spec(item.opcode)
      if spec is not None and profile.gfx_arch not in spec.valid_archs:
        return Err(
          IsaBinaryCodecFault(
            "rdna",
            profile.gfx_arch,
            "waitcnt",
            item.opcode,
            f"Wait/instruction '{item.opcode}' is illegal on '{profile.gfx_arch}'.",
          )
        )
      _apply_wait_to_sim_queues(item, base_op, fifos, cross_in)

    writes, reads = _extract_node_rw(item)
    touched = set(writes) | set(reads)
    write_set = set(writes)

    for q_key in ("VMCNT", "KMCNT", "DSCNT", "VSCNT"):
      check_set = write_set if q_key == "VSCNT" else touched
      in_flight = set(cross_in[q_key])
      for entry in fifos[q_key]:
        in_flight.update(entry)
      conflict = check_set & in_flight
      if conflict:
        return Err(
          IsaBinaryCodecFault(
            "rdna",
            profile.gfx_arch,
            "waitcnt",
            op_label,
            f"Unawaited {q_key} memory/LDS hazard on {sorted(conflict)} at '{op_label}'.",
          )
        )

    p_kind, p_regs = _produced_queue_bindings(item)
    q_prod = kind_to_q.get(p_kind)
    if q_prod is not None and p_regs:
      fifos[q_prod].append(p_regs)

  return Ok(None)


def verify_rdna_schedule_hazard_free(
  nodes: typing.Sequence[RdnaNode],
  gfx_arch: str = "gfx1030",
) -> Result[SwitcherooDomainError, None]:
  """Simulate AMD RDNA async memory/LDS FIFO queues across `nodes` and prove zero unawaited hazards.

  Args:
      nodes: Scheduled `RdnaNode` sequence.
      gfx_arch: Target GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).

  Returns:
      `Ok(None)` when all VMEM/SMEM/LDS queues and VOPD pairs are hazard-free,
      or `Err(IsaBinaryCodecFault)` detailing the first detected violation.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  if isinstance(prof_res, Err):
    return prof_res
  profile = prof_res.value

  cfg, _ = _build_rdna_cfg(nodes)
  if not cfg.blocks:
    return Ok(None)

  kind_to_q = {"VMCNT": "VMCNT", "VSCNT": "VSCNT", "LGKMCNT_SMEM": "KMCNT", "LGKMCNT_LDS": "DSCNT"}
  universe_set: set[tuple[str, str]] = set()
  for n in nodes:
    pk, pr = _produced_queue_bindings(n)
    qk = kind_to_q.get(pk)
    if qk is not None:
      universe_set.update((qk, r) for r in pr)

  in_map: dict[str, frozenset[tuple[str, str]]] = {}
  if universe_set:
    from ml_switcheroo.analysis.cfg import make_frozenset_bounded_lattice, solve_forward_dataflow

    lattice = make_frozenset_bounded_lattice(frozenset(universe_set))

    def _sim_transfer(
      block: BasicBlock,
      in_state: frozenset[tuple[str, str]],
    ) -> frozenset[tuple[str, str]]:
      """Propagate unretired `(queue_key, reg)` pairs across `block`.

      Args:
          block: CFG basic block.
          in_state: Incoming `(queue_key, reg)` set.

      Returns:
          Outgoing `(queue_key, reg)` set after explicit waits in `block`.
      """
      cur = set(in_state)
      for item in [i for i in block.instructions if isinstance(i, (RdnaInstruction, RdnaDualInstruction))]:
        cur = _step_verified_cross_bindings(item, cur)
      return frozenset(cur)

    in_map, _ = solve_forward_dataflow(cfg, lattice, _sim_transfer)

  for bid, block in cfg.blocks.items():
    res = _verify_single_block_hazards(block, in_map.get(bid, frozenset()), profile)
    if isinstance(res, Err):
      return res

  return Ok(None)
