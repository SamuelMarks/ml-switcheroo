"""Static `SB0..SB5` Scoreboard Scheduler, Fixed-Pipe Stall Solver, and `.reuse` Pass for NVIDIA SASS.

Solves hardware warp-scheduler control words (`NvidiaSassControlCode`) over a `ControlFlowGraph`:

1. Allocates scoreboard dependency barriers (`SB0..SB5`) to variable-latency memory, MUFU, warp-shuffle,
   and Tensor Core instructions, propagating in-flight `(barrier_id, reg_name)` pairs across branches
   and loop back-edges via `solve_forward_dataflow` (`BoundedLattice` may-analysis).
2. Computes exact fixed-pipe `stall_count` (`1..15`) and `yield_flag` across ALU/FMA/branch dependencies.
3. Marks operand-collector `.reuse` flags (`reuse_mask`) on consecutive same-slot warp GPR reads.
4. Provides `verify_schedule_hazard_free` to prove zero unawaited variable-latency or fixed-pipe RAW hazards.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import Err, Ok, Result

if typing.TYPE_CHECKING:
  from ml_switcheroo.analysis.cfg import BasicBlock, ControlFlowGraph

from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import (
  CANONICAL_SASS_SPECS,
  SassInstructionSpecEntry,
  get_sm_arch_profile,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassControlCode,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

_IGNORED_CONST_REGS: frozenset[str] = frozenset({"RZ", "RZS", "URZ", "PT", "UPT"})
_NUM_SCOREBOARDS: int = 6

BarrierBinding: typing.TypeAlias = tuple[int, str]


def _expand_reg_footprint(reg_name: str, mode_suffix: str, opcode_upper: str) -> tuple[str, ...]:
  """Expand a base register identifier into all physical 32-bit registers touched by an access.

  Args:
      reg_name: Base register name (e.g. `'R4'`, `'UR4'`, `'P0'`).
      mode_suffix: Register mode suffix (`''`, `'.64'`, etc.).
      opcode_upper: Enclosing uppercase instruction opcode.

  Returns:
      Tuple of canonical register names touched (`()` for zero/constant registers).
  """
  if not reg_name or reg_name in _IGNORED_CONST_REGS or reg_name.startswith("SR_"):
    return ()

  width = 1
  if mode_suffix == ".64" or ".64" in opcode_upper:
    width = 2
  elif ".128" in opcode_upper:
    width = 4

  for prefix in ("UR", "R"):
    if reg_name.startswith(prefix) and reg_name[len(prefix) :].isdigit():
      base_idx = int(reg_name[len(prefix) :])
      return tuple(f"{prefix}{base_idx + k}" for k in range(width))
  return (reg_name,)


def _resolve_dest_count(up: str, ops: list[IsaNode], *, has_dest: bool) -> int:
  """Determine how many leading operands of an instruction are destination (write) slots.

  Args:
      up: Uppercase instruction opcode.
      ops: Instruction operand list.
      has_dest: Whether the base specification marks operand 0 as a destination.

  Returns:
      Number of leading write operands (`0`, `1`, or `2`).
  """
  is_dual_dest = (up.startswith(("ISETP", "FSETP", "USETP", "SHFL")) and len(ops) >= 2) or (
    up == "IADD3" and len(ops) >= 5 and isinstance(ops[1], (NvidiaSassPredicate, NvidiaSassLabelRef))
  )
  if is_dual_dest:
    return 2
  return 1 if (has_dest and ops) else 0


def _collect_single_operand_rw(
  op: IsaNode,
  *,
  is_write_slot: bool,
  up: str,
  writes: list[str],
  reads: list[str],
) -> None:
  """Append written or read physical register names touched by `op` into `writes` / `reads`.

  Args:
      op: Instruction operand node.
      is_write_slot: Whether `op` occupies a destination write slot.
      up: Uppercase instruction opcode.
      writes: Mutable destination register list.
      reads: Mutable source register list.
  """
  if isinstance(op, NvidiaSassRegister):
    val_op = up if (is_write_slot or up.startswith(("ST", "UTMASTG"))) else ""
    expanded = _expand_reg_footprint(op.name, op.mode_suffix, val_op)
    (writes if is_write_slot else reads).extend(expanded)
  elif isinstance(op, NvidiaSassPredicate):
    if op.name not in _IGNORED_CONST_REGS:
      (writes if is_write_slot else reads).append(op.name)
  elif isinstance(op, NvidiaSassLabelRef) and is_write_slot:
    if op.name not in _IGNORED_CONST_REGS:
      writes.append(op.name)
  elif isinstance(op, NvidiaSassMemory):
    if isinstance(op.base, NvidiaSassRegister):
      reads.extend(_expand_reg_footprint(op.base.name, op.base.mode_suffix, ""))
    if op.index_reg is not None:
      reads.extend(_expand_reg_footprint(op.index_reg.name, op.index_reg.mode_suffix, ""))


def _extract_inst_rw_sets(
  inst: NvidiaSassInstruction,
  spec: SassInstructionSpecEntry | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Extract `(written_regs, read_regs)` for `inst` including guard predicates and 64-bit pairs.

  Args:
      inst: Target `NvidiaSassInstruction`.
      spec: Optional `SassInstructionSpecEntry` for base mnemonic.

  Returns:
      Pair `(written_regs, read_regs)` of canonical physical register names.
  """
  up = inst.opcode.upper()
  writes: list[str] = []
  reads: list[str] = []

  if inst.predicate is not None and inst.predicate.name not in _IGNORED_CONST_REGS:
    reads.append(inst.predicate.name)

  ops = list(inst.operands)
  has_dest = spec.has_dest_operand if spec is not None else not up.startswith(("ST", "BRA", "EXIT", "BAR", "DEPBAR"))
  dest_count = _resolve_dest_count(up, ops, has_dest=has_dest)

  for idx, op in enumerate(ops):
    _collect_single_operand_rw(op, is_write_slot=(idx < dest_count), up=up, writes=writes, reads=reads)

  if up.startswith(("HMMA", "WGMMA")):
    for w_reg in writes:
      if w_reg not in reads:
        reads.append(w_reg)

  return (tuple(dict.fromkeys(writes)), tuple(dict.fromkeys(reads)))


def _is_full_barrier_drain(opcode_upper: str) -> bool:
  """Check whether `opcode_upper` drains all outstanding scoreboard barriers in hardware.

  Args:
      opcode_upper: Uppercase instruction opcode.

  Returns:
      `True` for `BAR.SYNC`, `DEPBAR.LE`, `WARPGROUP.DEPBAR.LE`, and `MEMBAR`.
  """
  return opcode_upper.startswith(("BAR.SYNC", "DEPBAR", "WARPGROUP.DEPBAR", "MEMBAR"))


def _build_instruction_cfg(
  nodes: typing.Sequence[NvidiaSassNode],
) -> tuple[ControlFlowGraph, dict[int, int]]:
  """Build a `ControlFlowGraph` over `nodes`, mapping `id(inst)` to its index in `nodes`.

  Args:
      nodes: Ordered sequence of `NvidiaSassNode` items.

  Returns:
      Pair `(cfg, inst_obj_to_node_index)`.
  """
  from ml_switcheroo.analysis.cfg import ControlFlowGraph

  cfg = ControlFlowGraph()
  inst_to_idx: dict[int, int] = {}
  current: BasicBlock | None = None
  auto_id = 0

  for idx, node in enumerate(nodes):
    if isinstance(node, NvidiaSassLabel):
      nxt = cfg.get_or_create_block(node.name)
      if current is not None:
        current.add_successor(nxt)
      current = nxt
    elif isinstance(node, NvidiaSassInstruction):
      if current is None:
        current = cfg.get_or_create_block(f"__bb_{auto_id}")
        auto_id += 1
      current.add_instruction(node)
      inst_to_idx[id(node)] = idx

      base_op = node.opcode.split(".")[0].upper()
      if base_op == "BRA":
        target_name: str | None = None
        for op in reversed(node.operands):
          if isinstance(op, NvidiaSassLabel) and op.name:
            target_name = op.name
            break
        if target_name is not None:
          current.add_successor(cfg.get_or_create_block(target_name))
        if node.predicate is not None:
          fallthrough = cfg.get_or_create_block(f"__bb_{auto_id}")
          auto_id += 1
          current.add_successor(fallthrough)
          current = fallthrough
        else:
          current = None
      elif base_op in ("EXIT", "RET"):
        current = None

  return cfg, inst_to_idx


def _assign_produced_barriers(
  nodes: typing.Sequence[NvidiaSassNode],
) -> tuple[dict[int, int], dict[int, int], dict[int, frozenset[BarrierBinding]], frozenset[BarrierBinding]]:
  """Assign round-robin `SB0..SB5` write/read barriers to variable-latency instructions.

  Args:
      nodes: Ordered `NvidiaSassNode` sequence.

  Returns:
      Tuple `(write_bars, read_bars, produced_bindings, all_bindings)`.
  """
  write_bars: dict[int, int] = {}
  read_bars: dict[int, int] = {}
  produced: dict[int, frozenset[BarrierBinding]] = {}
  all_bindings: set[BarrierBinding] = set()
  bar_cursor = 0

  for idx, node in enumerate(nodes):
    if not isinstance(node, NvidiaSassInstruction):
      continue
    spec = CANONICAL_SASS_SPECS.get(node.opcode.split(".")[0].upper())
    if spec is None or (not spec.uses_write_barrier and not spec.uses_read_barrier):
      continue

    writes, reads = _extract_inst_rw_sets(node, spec)
    inst_set: set[BarrierBinding] = set()
    if spec.uses_write_barrier:
      w_id = bar_cursor % _NUM_SCOREBOARDS
      bar_cursor += 1
      write_bars[idx] = w_id
      inst_set.update((w_id, r_name) for r_name in writes)
    if spec.uses_read_barrier:
      r_id = bar_cursor % _NUM_SCOREBOARDS
      bar_cursor += 1
      read_bars[idx] = r_id
      inst_set.update((r_id, r_name) for r_name in reads)

    frozen = frozenset(inst_set)
    produced[idx] = frozen
    all_bindings.update(frozen)

  return write_bars, read_bars, produced, frozenset(all_bindings)


def _step_barrier_state(
  inst: NvidiaSassInstruction,
  s_idx: int,
  active: set[BarrierBinding],
  produced: typing.Mapping[int, frozenset[BarrierBinding]],
) -> tuple[set[BarrierBinding], int]:
  """Advance active barrier bindings across `inst`, returning `(next_active, wait_mask)`.

  Args:
      inst: Instruction being issued.
      s_idx: Statement index of `inst`.
      active: Incoming active `(barrier_id, reg_name)` bindings.
      produced: Map from statement index to newly produced bindings.

  Returns:
      Pair `(updated_active_set, wait_barrier_bitmask)`.
  """
  up = inst.opcode.upper()
  if _is_full_barrier_drain(up):
    mask = 0
    for b_id, _ in active:
      mask |= 1 << b_id
    return set(), mask

  spec = CANONICAL_SASS_SPECS.get(up.split(".")[0])
  writes, reads = _extract_inst_rw_sets(inst, spec)
  touched = set(writes) | set(reads)
  waited_ids = {b_id for b_id, r_name in active if r_name in touched}
  mask = 0
  nxt = set(active)
  if waited_ids:
    for b_id in waited_ids:
      mask |= 1 << b_id
    nxt = {(b_id, r_name) for b_id, r_name in nxt if b_id not in waited_ids}
  nxt.update(produced.get(s_idx, frozenset()))
  return nxt, mask


def _solve_scoreboard_barriers(
  nodes: typing.Sequence[NvidiaSassNode],
  cfg: ControlFlowGraph,
  inst_to_idx: typing.Mapping[int, int],
) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
  """Assign `SB0..SB5` read/write barriers and solve `wait_barrier_mask` across `cfg`.

  Args:
      nodes: Original `NvidiaSassNode` sequence.
      cfg: Constructed `ControlFlowGraph`.
      inst_to_idx: Mapping from `id(inst)` to statement index in `nodes`.

  Returns:
      Triple `(write_barriers, read_barriers, wait_masks)` keyed by statement index in `nodes`.
  """
  write_bars, read_bars, produced, universe = _assign_produced_barriers(nodes)
  if not cfg.blocks or not universe:
    return write_bars, read_bars, {}

  from ml_switcheroo.analysis.cfg import make_frozenset_bounded_lattice, solve_forward_dataflow

  lattice = make_frozenset_bounded_lattice(universe)

  def _transfer(block: BasicBlock, in_state: frozenset[BarrierBinding]) -> frozenset[BarrierBinding]:
    """Propagate in-flight `(barrier_id, reg)` pairs through `block`.

    Args:
        block: BasicBlock under evaluation.
        in_state: Incoming active barrier bindings.

    Returns:
        Outgoing active barrier bindings at the end of `block`.
    """
    active = set(in_state)
    for item in [i for i in block.instructions if isinstance(i, NvidiaSassInstruction)]:
      active, _ = _step_barrier_state(item, inst_to_idx[id(item)], active, produced)
    return frozenset(active)

  in_map, _out_map = solve_forward_dataflow(cfg, lattice, _transfer)

  wait_masks: dict[int, int] = {}
  for bid, block in cfg.blocks.items():
    active = set(in_map.get(bid, frozenset()))
    for item in [i for i in block.instructions if isinstance(i, NvidiaSassInstruction)]:
      s_idx = inst_to_idx[id(item)]
      active, mask = _step_barrier_state(item, s_idx, active, produced)
      if mask:
        wait_masks[s_idx] = mask

  return write_bars, read_bars, wait_masks


def _compute_block_stalls_and_reuse(
  block: BasicBlock,
  inst_to_idx: typing.Mapping[int, int],
  *,
  apply_reuse: bool,
) -> tuple[dict[int, int], dict[int, int]]:
  """Compute fixed-pipe `stall_count` (`1..15`) and 4-bit `reuse_mask` within `block`.

  Args:
      block: BasicBlock containing `NvidiaSassInstruction` items.
      inst_to_idx: Mapping from `id(inst)` to statement index.
      apply_reuse: Whether to compute `.reuse` operand collector hints.

  Returns:
      Pair `(stalls_by_idx, reuse_masks_by_idx)`.
  """
  insts = [i for i in block.instructions if isinstance(i, NvidiaSassInstruction)]
  stalls: dict[int, int] = {}
  reuse_masks: dict[int, int] = {}
  ready_cycle: dict[str, int] = {}
  curr_cycle = 0
  prev_idx: int | None = None

  for pos, inst in enumerate(insts):
    s_idx = inst_to_idx[id(inst)]
    base = inst.opcode.split(".")[0].upper()
    spec = CANONICAL_SASS_SPECS.get(base)
    writes, reads = _extract_inst_rw_sets(inst, spec)

    req_cycle = max((ready_cycle.get(r, curr_cycle) for r in reads), default=curr_cycle)
    if req_cycle > curr_cycle and prev_idx is not None:
      delta = req_cycle - curr_cycle
      stalls[prev_idx] = min(15, stalls[prev_idx] + delta)
      curr_cycle = req_cycle

    default_stall = 5 if base in ("BRA", "EXIT", "RET") else (2 if base in ("MOV", "MOV32I", "UMOV") else 1)
    stalls[s_idx] = default_stall

    if spec is not None and not spec.uses_write_barrier:
      lat = 5 if base in ("ISETP", "FSETP", "USETP") else spec.fixed_latency
      for w_reg in writes:
        ready_cycle[w_reg] = curr_cycle + lat

    if apply_reuse and pos + 1 < len(insts):
      nxt = insts[pos + 1]
      nxt_spec = CANONICAL_SASS_SPECS.get(nxt.opcode.split(".")[0].upper())
      if spec is not None and nxt_spec is not None and spec.has_dest_operand and nxt_spec.has_dest_operand:
        mask = 0
        for slot in range(min(3, len(inst.operands) - 1, len(nxt.operands) - 1)):
          op_a = inst.operands[slot + 1]
          op_b = nxt.operands[slot + 1]
          if (
            isinstance(op_a, NvidiaSassRegister)
            and isinstance(op_b, NvidiaSassRegister)
            and op_a.name == op_b.name
            and op_a.name.startswith("R")
            and op_a.name not in _IGNORED_CONST_REGS
            and op_a.name not in writes
          ):
            mask |= 1 << slot
        if mask:
          reuse_masks[s_idx] = mask

    curr_cycle += stalls[s_idx]
    prev_idx = s_idx

  return stalls, reuse_masks


def schedule_sass_nodes(
  nodes: typing.Sequence[NvidiaSassNode],
  *,
  sm_arch: str = "sm_80",
  apply_reuse: bool = True,
) -> list[NvidiaSassNode]:
  """Attach static `SB0..SB5` scoreboard control codes and `.reuse` hints to `nodes`.

  Args:
      nodes: Sequence of unscheduled (or partially scheduled) `NvidiaSassNode` items.
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).
      apply_reuse: Whether to set `.reuse` flags on consecutive identical warp GPR source slots.

  Returns:
      New `list[NvidiaSassNode]` where every `NvidiaSassInstruction` carries a valid `NvidiaSassControlCode`.
  """
  _ = sm_arch
  cfg, inst_to_idx = _build_instruction_cfg(nodes)
  write_bars, read_bars, wait_masks = _solve_scoreboard_barriers(nodes, cfg, inst_to_idx)

  stalls: dict[int, int] = {}
  reuse_masks: dict[int, int] = {}
  for block in cfg.blocks.values():
    b_stalls, b_reuse = _compute_block_stalls_and_reuse(block, inst_to_idx, apply_reuse=apply_reuse)
    stalls.update(b_stalls)
    reuse_masks.update(b_reuse)

  scheduled: list[NvidiaSassNode] = []
  for idx, node in enumerate(nodes):
    if not isinstance(node, NvidiaSassInstruction):
      scheduled.append(node)
      continue

    stall = stalls.get(idx, 2)
    w_bar = write_bars.get(idx)
    r_bar = read_bars.get(idx)
    wait_mask = wait_masks.get(idx, 0)
    r_mask = reuse_masks.get(idx, 0)
    base_op = node.opcode.split(".")[0].upper()
    yield_flag = stall >= 4 and base_op not in ("EXIT", "RET", "BAR", "DEPBAR", "WARPGROUP")

    ctrl = NvidiaSassControlCode(
      stall_count=stall,
      yield_flag=yield_flag,
      write_barrier=w_bar,
      read_barrier=r_bar,
      wait_barrier_mask=wait_mask,
    ).model_copy(update={"reuse_mask": r_mask})

    new_ops = list(node.operands)
    if r_mask:
      for slot in range(3):
        if (r_mask & (1 << slot)) and (slot + 1 < len(new_ops)):
          cand = new_ops[slot + 1]
          if isinstance(cand, NvidiaSassRegister) and not cand.reuse:
            new_ops[slot + 1] = cand.model_copy(update={"reuse": True})

    scheduled.append(
      node.model_copy(
        update={
          "operands": new_ops,
          "control_code": ctrl,
        }
      )
    )
  return scheduled


def _record_inst_barriers_and_latencies(
  item: NvidiaSassInstruction,
  ctrl: NvidiaSassControlCode,
  spec: SassInstructionSpecEntry | None,
  base: str,
  clean_arch: str,
) -> Result[SwitcherooDomainError, tuple[tuple[int | None, int | None], int]]:
  """Validate required barrier assignments and compute fixed-pipe latency delta.

  Args:
      item: Instruction being verified.
      ctrl: Instruction control code.
      spec: Optional canonical opcode specification.
      base: Uppercase root mnemonic.
      clean_arch: Normalized SM architecture identifier.

  Returns:
      `Ok(((write_bar_to_update, read_bar_to_update), fixed_latency))` or `Err(IsaBinaryCodecFault)`.
  """
  if spec is None:
    return Ok(((None, None), 0))
  w_bar_upd: int | None = None
  r_bar_upd: int | None = None
  lat = 0
  if spec.uses_write_barrier:
    if ctrl.write_barrier is None:
      return Err(
        IsaBinaryCodecFault(
          "nvidia_sass", clean_arch, "scoreboard", item.opcode, f"'{item.opcode}' requires a write_barrier."
        )
      )
    w_bar_upd = ctrl.write_barrier
  else:
    lat = 5 if base in ("ISETP", "FSETP", "USETP") else spec.fixed_latency

  if spec.uses_read_barrier:
    if ctrl.read_barrier is None:
      return Err(
        IsaBinaryCodecFault(
          "nvidia_sass", clean_arch, "scoreboard", item.opcode, f"'{item.opcode}' requires a read_barrier."
        )
      )
    r_bar_upd = ctrl.read_barrier
  return Ok(((w_bar_upd, r_bar_upd), lat))


def _verify_inst_scoreboard_step(
  item: NvidiaSassInstruction,
  clean_arch: str,
  active_bars: dict[int, set[str]],
  fixed_ready: dict[str, int],
  clock: int,
) -> Result[SwitcherooDomainError, int]:
  """Verify one instruction against active `SB0..SB5` barriers and fixed-pipe timers, returning next clock.

  Args:
      item: Scheduled `NvidiaSassInstruction` to check.
      clean_arch: Normalized SM architecture identifier.
      active_bars: Mutable scoreboard barrier state (`SB0..SB5` -> protected register sets).
      fixed_ready: Mutable fixed-pipe register ready-cycle table.
      clock: Current basic-block cycle counter.

  Returns:
      `Ok(next_clock)` or `Err(IsaBinaryCodecFault)`.
  """
  ctrl = item.control_code
  if ctrl is None:
    return Err(
      IsaBinaryCodecFault(
        "nvidia_sass",
        clean_arch,
        "scoreboard",
        item.opcode,
        f"Instruction '{item.opcode}' is missing a scheduled NvidiaSassControlCode.",
      )
    )

  for b_id in range(_NUM_SCOREBOARDS):
    if ctrl.wait_barrier_mask & (1 << b_id):
      active_bars[b_id].clear()
  if _is_full_barrier_drain(item.opcode.upper()):
    for b_set in active_bars.values():
      b_set.clear()

  base = item.opcode.split(".")[0].upper()
  spec = CANONICAL_SASS_SPECS.get(base)
  writes, reads = _extract_inst_rw_sets(item, spec)
  touched = set(writes) | set(reads)

  for b_id, protected_regs in active_bars.items():
    conflict = touched & protected_regs
    if conflict:
      return Err(
        IsaBinaryCodecFault(
          "nvidia_sass",
          clean_arch,
          "scoreboard",
          item.opcode,
          f"Unawaited scoreboard barrier SB{b_id} hazard on {sorted(conflict)} at '{item.opcode}'.",
        )
      )

  for r_reg in reads:
    ready_at = fixed_ready.get(r_reg, 0)
    if clock < ready_at:
      return Err(
        IsaBinaryCodecFault(
          "nvidia_sass",
          clean_arch,
          "scoreboard",
          item.opcode,
          f"Fixed-pipe RAW stall hazard on '{r_reg}' at '{item.opcode}' (cycle {clock} < {ready_at}).",
        )
      )

  rec_res = _record_inst_barriers_and_latencies(item, ctrl, spec, base, clean_arch)
  if isinstance(rec_res, Err):
    return rec_res
  (w_bar_upd, r_bar_upd), lat = rec_res.value
  if w_bar_upd is not None:
    active_bars[w_bar_upd].update(writes)
  elif lat > 0:
    for w_reg in writes:
      fixed_ready[w_reg] = clock + lat
  if r_bar_upd is not None:
    active_bars[r_bar_upd].update(reads)

  return Ok(clock + ctrl.stall_count)


def verify_schedule_hazard_free(
  nodes: typing.Sequence[NvidiaSassNode],
  sm_arch: str = "sm_80",
) -> Result[SwitcherooDomainError, None]:
  """Simulate the hardware warp scoreboard over `nodes` and verify zero unawaited RAW/WAR/WAW hazards.

  Args:
      nodes: Scheduled `NvidiaSassNode` sequence.
      sm_arch: Target SM architecture identifier.

  Returns:
      `Ok(None)` when all variable-latency and fixed-latency hazards are properly interlocked,
      or `Err(IsaBinaryCodecFault)` detailing the first detected hazard.
  """
  prof_res = get_sm_arch_profile(sm_arch)
  if isinstance(prof_res, Err):
    return prof_res
  clean_arch = prof_res.value.sm_arch

  cfg, _inst_to_idx = _build_instruction_cfg(nodes)
  for block in cfg.blocks.values():
    active_bars: dict[int, set[str]] = {b: set() for b in range(_NUM_SCOREBOARDS)}
    fixed_ready: dict[str, int] = {}
    clock = 0
    for item in [i for i in block.instructions if isinstance(i, NvidiaSassInstruction)]:
      step_res = _verify_inst_scoreboard_step(item, clean_arch, active_bars, fixed_ready, clock)
      if isinstance(step_res, Err):
        return step_res
      clock = step_res.value

  return Ok(None)
