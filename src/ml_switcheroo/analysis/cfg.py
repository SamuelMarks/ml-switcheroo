"""Control Flow Graph (CFG) representation and generic `BoundedLattice` dataflow solvers.

Provides `BasicBlock`, `ControlFlowGraph`, `FrozenBasicBlock`, `FrozenCFG`,
`make_frozenset_bounded_lattice`, `BOOL_REACHABILITY_SEMIRING`, and generic
forward/backward iterative fixed-point dataflow engines parameterized over
`ml_switcheroo_ir.BoundedLattice[StateT]` + `Eq[StateT]`.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable

from ml_switcheroo_ir import BoundedLattice, Eq, Monoid, Semiring
from ml_switcheroo_ir.typeclasses import frozenset_union_monoid

from ml_switcheroo.core.compiler.isa.cst import IsaNode

_StateT = typing.TypeVar("_StateT")
_ElemT = typing.TypeVar("_ElemT")

_STR_SET_MONOID: Monoid[frozenset[str]] = frozenset_union_monoid()

BOOL_REACHABILITY_SEMIRING: Semiring[bool] = Semiring(
  zero=lambda: False,
  one=lambda: True,
  add=lambda a, b: a or b,
  mul=lambda a, b: a and b,
)


def make_frozenset_bounded_lattice(universe: frozenset[_ElemT]) -> BoundedLattice[frozenset[_ElemT]]:
  """Construct a subset `BoundedLattice[frozenset[_ElemT]]` over finite `universe`.

  Args:
      universe: Greatest element (`top`) frozenset of all domain items.

  Returns:
      Lawful `BoundedLattice[frozenset[_ElemT]]` with `bottom=frozenset()`, `top=universe`, `join=|`, `meet=&`.
  """
  return BoundedLattice(
    eq_witness=Eq(eq=lambda lhs, rhs: lhs == rhs),
    bottom=frozenset,
    top=lambda: universe,
    join=lambda lhs, rhs: lhs | rhs,
    meet=lambda lhs, rhs: lhs & rhs,
  )


class BasicBlock:
  """Represent a basic block in a Control Flow Graph.

  Attributes:
      id: Unique identifier for the block.
      instructions: Sequence of instructions contained in this block.
      successors: Outgoing blocks that execution can flow to after this block.
      predecessors: Incoming blocks that can flow into this block.
  """

  def __init__(self, block_id: str) -> None:
    """Initialize a new BasicBlock.

    Args:
        block_id: Unique identifier for this block.
    """
    self.id: str = block_id
    self.instructions: list[IsaNode | str] = []
    self.successors: list[BasicBlock] = []
    self.predecessors: list[BasicBlock] = []

  def add_instruction(self, instruction: IsaNode | str) -> None:
    """Append an instruction to the basic block.

    Args:
        instruction: Instruction object or string to append.
    """
    self.instructions.append(instruction)

  def add_successor(self, successor: BasicBlock) -> None:
    """Add a successor block to this block's outgoing edges idempotently.

    Args:
        successor: Basic block that can follow this one.
    """
    if successor not in self.successors:
      self.successors.append(successor)
    if self not in successor.predecessors:
      successor.predecessors.append(self)


class ControlFlowGraph:
  """Represent a Control Flow Graph (CFG) composed of basic blocks.

  Attributes:
      blocks: Dictionary mapping block IDs to `BasicBlock` instances.
      entry_block: Entry `BasicBlock` of the CFG, or `None` if empty.
  """

  def __init__(self) -> None:
    """Initialize an empty ControlFlowGraph."""
    self.blocks: dict[str, BasicBlock] = {}
    self.entry_block: BasicBlock | None = None

  def get_or_create_block(self, block_id: str) -> BasicBlock:
    """Retrieve an existing block or create a new one if absent.

    Args:
        block_id: Unique identifier of the block.

    Returns:
        Existing or newly created `BasicBlock`.
    """
    if block_id not in self.blocks:
      self.blocks[block_id] = BasicBlock(block_id)
      if self.entry_block is None:
        self.entry_block = self.blocks[block_id]
    return self.blocks[block_id]

  def set_entry_block(self, block_id: str) -> None:
    """Explicitly set the entry block of the CFG.

    Args:
        block_id: ID of the block to designate as entry point.

    Raises:
        ValueError: If `block_id` does not exist in `self.blocks`.
    """
    if block_id not in self.blocks:
      raise ValueError(f"Cannot set entry block: Block ID '{block_id}' not found in CFG.")
    self.entry_block = self.blocks[block_id]

  def traverse_dfs(self, start_block: BasicBlock | None = None) -> list[BasicBlock]:
    """Traverse the CFG in Depth-First Search order accumulating visited IDs via `Monoid`.

    Args:
        start_block: Optional block to begin traversal from (defaults to `self.entry_block`).

    Returns:
        Ordered list of reachable ``BasicBlock`` instances in DFS pre-order.

    Raises:
        ValueError: If no `start_block` is provided and `self.entry_block` is `None`.
    """
    start = start_block if start_block is not None else self.entry_block
    if start is None:
      raise ValueError("Cannot traverse CFG: No entry block defined.")

    visited: frozenset[str] = _STR_SET_MONOID.empty()
    ordered: tuple[BasicBlock, ...] = ()

    def dfs(block: BasicBlock) -> None:
      """Visit `block` and recurse on unvisited successors.

      Args:
          block: Current `BasicBlock` being visited.
      """
      nonlocal visited, ordered
      if block.id in visited:
        return
      visited = _STR_SET_MONOID.combine(visited, frozenset({block.id}))
      ordered = (*ordered, block)
      for succ in block.successors:
        dfs(succ)

    dfs(start)
    return list(ordered)


def solve_forward_dataflow(
  cfg: ControlFlowGraph,
  lattice: BoundedLattice[_StateT],
  transfer: Callable[[BasicBlock, _StateT], _StateT],
  *,
  entry_init: _StateT | None = None,
  combine_with_meet: bool = False,
) -> tuple[dict[str, _StateT], dict[str, _StateT]]:
  """Compute a forward fixed-point dataflow solution over `cfg` using `lattice` and `lattice.eq_witness`.

  When `combine_with_meet=False` (may-analysis), non-entry blocks initialize to `lattice.bottom()`
  and predecessor states merge via `lattice.join`. When `combine_with_meet=True` (must-analysis,
  e.g. dominators), non-entry blocks initialize to `lattice.top()` and non-empty predecessor states
  merge via `lattice.meet`.

  Args:
      cfg: Target `ControlFlowGraph`.
      lattice: `BoundedLattice[_StateT]` providing `bottom`, `top`, `join`, `meet`, and `eq_witness`.
      transfer: Pure block transfer function `(block, in_state) -> out_state`.
      entry_init: Optional initial `in_state` for `cfg.entry_block` (defaults to `lattice.bottom()`).
      combine_with_meet: If `True`, merges predecessors via `lattice.meet` starting from `lattice.top()`.

  Returns:
      Pair `(in_states, out_states)` mapping each block ID to its converged `_StateT`.
  """
  if cfg.entry_block is None:
    return {}, {}

  entry_id = cfg.entry_block.id
  seed_entry = entry_init if entry_init is not None else lattice.bottom()
  default_init = lattice.top if combine_with_meet else lattice.bottom
  merge_op = lattice.meet if combine_with_meet else lattice.join

  in_states: dict[str, _StateT] = {bid: (seed_entry if bid == entry_id else default_init()) for bid in cfg.blocks}
  out_states: dict[str, _StateT] = {
    bid: (transfer(cfg.blocks[entry_id], seed_entry) if bid == entry_id else default_init()) for bid in cfg.blocks
  }

  changed = True
  while changed:
    changed = False
    for bid, block in cfg.blocks.items():
      if bid == entry_id:
        in_val = seed_entry
      elif block.predecessors:
        in_val = out_states[block.predecessors[0].id]
        for pred in block.predecessors[1:]:
          in_val = merge_op(in_val, out_states[pred.id])
      else:
        in_val = lattice.bottom()

      out_val = transfer(block, in_val)
      if not lattice.eq_witness.eq(in_val, in_states[bid]) or not lattice.eq_witness.eq(out_val, out_states[bid]):
        in_states[bid] = in_val
        out_states[bid] = out_val
        changed = True

  return in_states, out_states


def solve_backward_dataflow(
  cfg: ControlFlowGraph,
  lattice: BoundedLattice[_StateT],
  transfer: Callable[[BasicBlock, _StateT], _StateT],
  *,
  exit_init: _StateT | None = None,
  combine_with_meet: bool = False,
) -> tuple[dict[str, _StateT], dict[str, _StateT]]:
  """Compute a backward fixed-point dataflow solution over `cfg` using `lattice` and `lattice.eq_witness`.

  Args:
      cfg: Target `ControlFlowGraph`.
      lattice: `BoundedLattice[_StateT]` providing `bottom`, `top`, `join`, `meet`, and `eq_witness`.
      transfer: Pure backward block transfer function `(block, out_state) -> in_state`.
      exit_init: Optional boundary `out_state` for exit blocks with no successors (defaults to `lattice.bottom()`).
      combine_with_meet: If `True`, merges successors via `lattice.meet` starting from `lattice.top()`.

  Returns:
      Pair `(in_states, out_states)` mapping each block ID to its converged `_StateT`.
  """
  if not cfg.blocks:
    return {}, {}

  seed_exit = exit_init if exit_init is not None else lattice.bottom()
  default_init = lattice.top if combine_with_meet else lattice.bottom
  merge_op = lattice.meet if combine_with_meet else lattice.join

  out_states: dict[str, _StateT] = {bid: default_init() for bid in cfg.blocks}
  in_states: dict[str, _StateT] = {bid: default_init() for bid in cfg.blocks}

  changed = True
  while changed:
    changed = False
    for bid, block in reversed(list(cfg.blocks.items())):
      if block.successors:
        out_val = in_states[block.successors[0].id]
        for succ in block.successors[1:]:
          out_val = merge_op(out_val, in_states[succ.id])
      else:
        out_val = seed_exit

      in_val = transfer(block, out_val)
      if not lattice.eq_witness.eq(out_val, out_states[bid]) or not lattice.eq_witness.eq(in_val, in_states[bid]):
        out_states[bid] = out_val
        in_states[bid] = in_val
        changed = True

  return in_states, out_states


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenBasicBlock:
  """Immutable snapshot of a `BasicBlock` in a `ControlFlowGraph`.

  Attributes:
      id: Unique block identifier.
      instructions: Immutable tuple of instructions in this block.
      successor_ids: Immutable tuple of outgoing block IDs.
      predecessor_ids: Immutable tuple of incoming block IDs.
  """

  id: str
  instructions: tuple[IsaNode | str, ...] = ()
  successor_ids: tuple[str, ...] = ()
  predecessor_ids: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenCFG:
  """Immutable Control Flow Graph snapshot.

  Attributes:
      entry_block_id: Identifier of the entry block, or `None` if empty.
      blocks: Immutable tuple of `FrozenBasicBlock` records in block registration order.
  """

  entry_block_id: str | None
  blocks: tuple[FrozenBasicBlock, ...] = ()


def freeze_cfg(cfg: ControlFlowGraph) -> FrozenCFG:
  """Project a mutable `ControlFlowGraph` into an immutable `FrozenCFG`.

  Args:
      cfg: Source `ControlFlowGraph`.

  Returns:
      Immutable `FrozenCFG` snapshot.
  """
  frozen_blocks = tuple(
    FrozenBasicBlock(
      id=blk.id,
      instructions=tuple(blk.instructions),
      successor_ids=tuple(s.id for s in blk.successors),
      predecessor_ids=tuple(p.id for p in blk.predecessors),
    )
    for blk in cfg.blocks.values()
  )
  entry_id = cfg.entry_block.id if cfg.entry_block is not None else None
  return FrozenCFG(entry_block_id=entry_id, blocks=frozen_blocks)


__all__ = [
  "BOOL_REACHABILITY_SEMIRING",
  "BasicBlock",
  "ControlFlowGraph",
  "FrozenBasicBlock",
  "FrozenCFG",
  "freeze_cfg",
  "make_frozenset_bounded_lattice",
  "solve_backward_dataflow",
  "solve_forward_dataflow",
]
