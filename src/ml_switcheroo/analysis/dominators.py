"""Dominator Tree analysis for Control Flow Graphs via `BoundedLattice` dataflow.

Computes dominator sets via `solve_forward_dataflow` over a subset `BoundedLattice[frozenset[str]]`
(`combine_with_meet=True`), derives immediate dominators (`idoms`), and detects loop back-edges.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from ml_switcheroo_ir import Monoid
from ml_switcheroo_ir.typeclasses import tuple_monoid

from ml_switcheroo.analysis.cfg import (
  BasicBlock,
  ControlFlowGraph,
  make_frozenset_bounded_lattice,
  solve_forward_dataflow,
)

_BACK_EDGE_MONOID: Monoid[tuple[tuple[str, str], ...]] = tuple_monoid()


def _dominator_transfer(block: BasicBlock, in_doms: frozenset[str]) -> frozenset[str]:
  """Add `block.id` to the intersection of incoming predecessor dominator sets.

  Args:
      block: Current `BasicBlock`.
      in_doms: Meet of predecessor dominator sets.

  Returns:
      Updated dominator frozenset `in_doms | {block.id}`.
  """
  return in_doms | frozenset({block.id})


def build_dominator_frozensets(cfg: ControlFlowGraph) -> dict[str, frozenset[str]]:
  """Compute immutable `frozenset[str]` dominator sets via `BoundedLattice` fixed-point meet dataflow.

  Args:
      cfg: Input `ControlFlowGraph`.

  Returns:
      Mapping from block ID to `frozenset[str]` of dominating block IDs.
  """
  if cfg.entry_block is None:
    return {}
  universe = frozenset(cfg.blocks.keys())
  dom_lattice = make_frozenset_bounded_lattice(universe)
  _in_doms, out_doms = solve_forward_dataflow(
    cfg,
    dom_lattice,
    _dominator_transfer,
    entry_init=frozenset(),
    combine_with_meet=True,
  )
  return out_doms


def build_dominator_sets(cfg: ControlFlowGraph) -> dict[str, set[str]]:
  """Build dominator sets for all blocks in `cfg` delegating to `build_dominator_frozensets`.

  Args:
      cfg: Input `ControlFlowGraph`.

  Returns:
      Dictionary mapping block IDs to sets of dominating block IDs.
  """
  return {bid: set(fset) for bid, fset in build_dominator_frozensets(cfg).items()}


def find_immediate_dominators(
  cfg: ControlFlowGraph,
  doms: Mapping[str, set[str] | frozenset[str]],
) -> dict[str, str | None]:
  """Calculate the immediate dominator (`idom`) for each block in `cfg`.

  Args:
      cfg: Input `ControlFlowGraph`.
      doms: Dominator sets mapping block IDs to dominating block IDs.

  Returns:
      Dictionary mapping each block ID to its immediate dominator ID (or `None` for entry/unreachable).
  """
  idoms: dict[str, str | None] = {}

  for node_id in cfg.blocks:
    if cfg.entry_block and node_id == cfg.entry_block.id:
      idoms[node_id] = None
      continue

    strict_doms = sorted(doms[node_id] - {node_id})
    idom: str | None = None
    for candidate in strict_doms:
      if not any(candidate != other and candidate in doms[other] for other in strict_doms):
        idom = candidate
        break
    idoms[node_id] = idom

  return idoms


def find_back_edges(
  cfg: ControlFlowGraph,
  doms: Mapping[str, set[str] | frozenset[str]],
) -> list[tuple[str, str]]:
  """Identify loop back-edges `(source_id, target_id)` where `target_id` dominates `source_id`.

  Args:
      cfg: Input `ControlFlowGraph`.
      doms: Dominator sets mapping block IDs to dominating block IDs.

  Returns:
      Ordered list of `(source_id, target_id)` loop back-edge pairs.
  """
  accumulated = _BACK_EDGE_MONOID.empty()
  for source_id, block in cfg.blocks.items():
    source_doms = doms.get(source_id, frozenset())
    for target in block.successors:
      if target.id in source_doms:
        accumulated = _BACK_EDGE_MONOID.combine(accumulated, ((source_id, target.id),))
  return list(accumulated)


@dataclasses.dataclass(frozen=True, slots=True)
class DominatorReport:
  """Immutable dominator tree and loop back-edge report for a `ControlFlowGraph`.

  Attributes:
      dominators: Tuple of `(block_id, frozenset_of_dominators)` pairs.
      immediate_dominators: Tuple of `(block_id, idom_or_none)` pairs.
      back_edges: Tuple of `(source_id, target_id)` loop back-edges.
  """

  dominators: tuple[tuple[str, frozenset[str]], ...] = ()
  immediate_dominators: tuple[tuple[str, str | None], ...] = ()
  back_edges: tuple[tuple[str, str], ...] = ()


def analyze_dominators(cfg: ControlFlowGraph) -> DominatorReport:
  """Compute dominator sets, immediate dominators, and back-edges as a frozen `DominatorReport`.

  Args:
      cfg: Input `ControlFlowGraph`.

  Returns:
      Frozen `DominatorReport`.
  """
  fdoms = build_dominator_frozensets(cfg)
  idoms = find_immediate_dominators(cfg, fdoms)
  edges = find_back_edges(cfg, fdoms)
  return DominatorReport(
    dominators=tuple(sorted(fdoms.items())),
    immediate_dominators=tuple(sorted(idoms.items())),
    back_edges=tuple(edges),
  )


__all__ = [
  "DominatorReport",
  "analyze_dominators",
  "build_dominator_frozensets",
  "build_dominator_sets",
  "find_back_edges",
  "find_immediate_dominators",
]
