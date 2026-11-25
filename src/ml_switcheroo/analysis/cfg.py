"""Control Flow Graph (CFG) analysis framework for assembly lifting.

This module provides the core data structures necessary to build and analyze
Control Flow Graphs from low-level assembly streams, replacing simple string
heuristics with topological graph analysis.
"""

import dataclasses

from ml_switcheroo.core.compiler.isa.cst import IsaNode


class BasicBlock:
  """Represent a basic block in a Control Flow Graph.

  A basic block is a straight-line sequence of instructions with no branches
  in except to the entry, and no branches out except at the exit.

  Attributes:
      id: A unique identifier for the block (e.g., a label name or auto-incremented int).
      instructions: The sequence of instructions contained in this block.
      successors: A list of blocks that execution can flow to after this block.
      predecessors: A list of blocks that can flow into this block.
  """

  def __init__(self, block_id: str) -> None:
    """Initialize a new BasicBlock.

    Args:
        block_id: The unique identifier for this block.
    """
    self.id: str = block_id
    self.instructions: list[IsaNode | str] = []
    self.successors: list["BasicBlock"] = []
    self.predecessors: list["BasicBlock"] = []

  def add_instruction(self, instruction: IsaNode | str) -> None:
    """Append an instruction to the basic block.

    Args:
        instruction: The instruction object or string to append.
    """
    self.instructions.append(instruction)

  def add_successor(self, successor: "BasicBlock") -> None:
    """Add a successor block to this block's outgoing edges.

    Also updates the successor's predecessors list to maintain bidirectional linkage.

    Args:
        successor: The basic block that can follow this one.
    """
    if successor not in self.successors:
      self.successors.append(successor)
    if self not in successor.predecessors:
      successor.predecessors.append(self)


class ControlFlowGraph:
  """Represent a Control Flow Graph (CFG) composed of basic blocks.

  Attributes:
      blocks: A dictionary mapping block IDs to their BasicBlock instances.
      entry_block: The starting block of the graph, if defined.
  """

  def __init__(self) -> None:
    """Initialize an empty Control Flow Graph."""
    self.blocks: dict[str, BasicBlock] = {}
    self.entry_block: BasicBlock | None = None

  def get_or_create_block(self, block_id: str) -> BasicBlock:
    """Retrieve an existing block or creates a new one if it doesn't exist.

    Args:
        block_id: The unique identifier of the block.

    Returns:
        The existing or newly created BasicBlock.
    """
    if block_id not in self.blocks:
      self.blocks[block_id] = BasicBlock(block_id)
      # If this is the first block created, mark it as entry
      if self.entry_block is None:
        self.entry_block = self.blocks[block_id]
    return self.blocks[block_id]

  def set_entry_block(self, block_id: str) -> None:
    """Explicitly sets the entry block of the CFG.

    Args:
        block_id: The ID of the block to set as the entry point.

    Raises:
        ValueError: If the block_id does not exist in the graph.
    """
    if block_id not in self.blocks:
      raise ValueError(f"Cannot set entry block: Block ID '{block_id}' not found in CFG.")
    self.entry_block = self.blocks[block_id]

  def traverse_dfs(self, start_block: BasicBlock | None = None) -> list[BasicBlock]:
    """Travers the CFG in Depth-First Search order.

    Args:
        start_block: The block to begin traversal from. Defaults to the entry block.

    Returns:
        A list of basic blocks in DFS visitation order.

    Raises:
        ValueError: If no start block is provided and the CFG has no entry block.
    """
    start = start_block if start_block is not None else self.entry_block
    if start is None:
      raise ValueError("Cannot traverse CFG: No entry block defined.")

    visited: set[str] = set()
    result: list[BasicBlock] = []

    def dfs(block: BasicBlock) -> None:
      """Traverse recursively in depth-first order.

      Args:
          block: The current basic block.
      """
      if block.id in visited:
        return
      visited.add(block.id)
      result.append(block)
      for succ in block.successors:
        dfs(succ)

    dfs(start)
    return result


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
