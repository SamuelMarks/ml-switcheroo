"""Topological Diff & Provenance Consumption Engine.

Produces ordered ``PatchAction`` plans either directly from ``GraphOptimizer``
emitted ``tuple[PatchAction, ...]`` provenance logs (zero string heuristics) or
from explicit ``"anchor"`` metadata on ``LogicalNode.attributes``.
"""

from __future__ import annotations

import typing
from collections.abc import Sequence

from ml_switcheroo.core.compiler.ir import (
  FROZEN_LOGICAL_GRAPH_EQ,
  FrozenLogicalGraph,
  LogicalGraph,
  LogicalNode,
  freeze_canonical_graph,
  thaw_graph,
)
from ml_switcheroo.core.graph_optimizer import is_stateful_op
from ml_switcheroo.core.rewriter.patcher import DeleteAction, PatchAction, ReplaceAction

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

__all__ = ["DeleteAction", "GraphDiffer", "PatchAction", "ReplaceAction", "_is_likely_stateful"]


class GraphDiffer:
  """Compute `PatchAction` plans from explicit optimizer provenance or explicit node anchor metadata.

  Attributes:
      semantics: Optional `SemanticsManager` used to determine `OpType.CLASS` statefulness.
  """

  def __init__(self, semantics: SemanticsManager | None = None) -> None:
    """Initialize the differ with an optional `SemanticsManager`.

    Args:
        semantics: Optional `SemanticsManager` for `OpType.CLASS` statefulness resolution.
    """
    self.semantics: SemanticsManager | None = semantics

  def diff(
    self,
    source: LogicalGraph | FrozenLogicalGraph,
    target: LogicalGraph | FrozenLogicalGraph,
    provenance_actions: Sequence[PatchAction] | None = None,
  ) -> list[PatchAction]:
    """Produce ordered `PatchAction` instructions migrating `source` to `target`.

    When `provenance_actions` is provided (emitted directly by
    `GraphOptimizer.optimize_with_provenance`), those typed actions are consumed
    directly without heuristic ID parsing, supplemented with ``DeleteAction`` entries for
    any additional source nodes pruned by downstream passes.

    Args:
        source: Original `LogicalGraph` or `FrozenLogicalGraph` before optimization.
        target: Optimized `LogicalGraph` or `FrozenLogicalGraph`.
        provenance_actions: Optional `PatchAction` sequence emitted by `GraphOptimizer`.

    Returns:
        Ordered list of `PatchAction` records (`ReplaceAction` and `DeleteAction`).
    """
    src_frozen = freeze_canonical_graph(source)
    tgt_frozen = freeze_canonical_graph(target)
    if provenance_actions is None and FROZEN_LOGICAL_GRAPH_EQ.eq(src_frozen, tgt_frozen):
      return []

    src_graph = thaw_graph(src_frozen) if isinstance(source, FrozenLogicalGraph) else source
    tgt_graph = thaw_graph(tgt_frozen) if isinstance(target, FrozenLogicalGraph) else target

    src_ids = set(src_graph.nodes.keys())
    tgt_ids = set(tgt_graph.nodes.keys())
    deleted_ids = src_ids - tgt_ids

    if provenance_actions is not None:
      actions = list(provenance_actions)
      covered_ids = {act.node_id for act in actions}
      actions.extend(DeleteAction(node_id=extra_del) for extra_del in sorted(deleted_ids - covered_ids))
      return actions

    actions = []
    new_nodes = [n for n in tgt_graph.nodes.values() if n.id not in src_ids]
    matched_anchors: set[str] = set()

    for new_node in new_nodes:
      raw_anchor = new_node.attributes.get("anchor")
      anchor = str(raw_anchor) if raw_anchor is not None else None

      if anchor is not None and anchor in deleted_ids:
        matched_anchors.add(anchor)
        in_vars = [e.source for e in tgt_graph.edges if e.target == new_node.id]
        out_var = new_node.id
        clean_attrs = {k: v for k, v in new_node.attributes.items() if k != "anchor"}
        clean_node = (
          LogicalNode(
            id=new_node.id,
            op_type=new_node.op_type,
            shape_metadata=new_node.shape_metadata,
            dtype=new_node.dtype,
            attributes=clean_attrs,
            sharding=new_node.sharding,
            inputs=list(new_node.inputs),
          )
          if "anchor" in new_node.attributes
          else new_node
        )
        stateful = _is_likely_stateful(clean_node, self.semantics)
        if stateful:
          actions.append(
            ReplaceAction(
              node_id=anchor,
              new_node=clean_node,
              input_vars=[],
              output_var="",
              is_init=True,
              is_stateful=True,
            )
          )
        actions.append(
          ReplaceAction(
            node_id=anchor,
            new_node=clean_node,
            input_vars=in_vars,
            output_var=out_var,
            is_init=False,
            is_stateful=stateful,
          )
        )

    for del_id in sorted(deleted_ids - matched_anchors):
      actions.append(DeleteAction(node_id=del_id))

    return actions


def _is_likely_stateful(
  node: LogicalNode,
  semantics: SemanticsManager | None = None,
) -> bool:
  """Determine whether `node` represents a stateful layer (`OpType.CLASS`) vs functional op.

  Args:
      node: `LogicalNode` to classify.
      semantics: Optional `SemanticsManager` providing `OperationDef.op_type` metadata.

  Returns:
      `True` if `node` is stateful, `False` otherwise.
  """
  return is_stateful_op(node.op_type, semantics)
