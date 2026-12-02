"""Pure Provenance-Emitting Graph-Level Rewriter for Pattern Fusion.

Implements ``GraphOptimizer``, performing subgraph pattern fusion over
``LogicalGraph`` / ``ProvenGraph[AcyclicSortedPhase]`` as a pure ``Writer`` over
typed ``PatchAction`` provenance records:

- Zero in-place ``LogicalNode`` mutation.
- Zero implicit ``"fused_"`` node ID prefix conventions.
- Explicit statefulness metadata resolved from ``OperationDef.op_type == OpType.CLASS``
  when a ``SemanticsManager`` catalog is provided.
"""

from __future__ import annotations

import re
import typing
from collections import defaultdict
from collections.abc import Sequence

from ml_switcheroo_ir import AcyclicSortedPhase, AttributeValue, ProvenGraph

from ml_switcheroo.core.compiler.ir import (
  LogicalEdge,
  LogicalGraph,
  LogicalNode,
  clone_logical_graph,
  topological_sort,
)
from ml_switcheroo.core.dsl import OpType, PatternDef
from ml_switcheroo.core.rewriter.patcher import DeleteAction, PatchAction, ReplaceAction

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

_PhaseT = typing.TypeVar("_PhaseT")


def is_stateful_op(op_type: str, semantics: SemanticsManager | None = None) -> bool:
  """Resolve whether `op_type` denotes a stateful layer (`OpType.CLASS`) rather than a pure function.

  Consults `semantics.operations[op_type].op_type == OpType.CLASS` first when `semantics`
  contains `op_type`, falling back to explicit namespace/identifier structure for synthetic
  fusion macro names not registered in the ODL catalog.

  Args:
      op_type: Operation or layer kind string.
      semantics: Optional `SemanticsManager` providing canonical `OperationDef` records.

  Returns:
      `True` if `op_type` is stateful (`OpType.CLASS`), `False` otherwise.
  """
  if op_type in ("Input", "Output", ""):
    return False
  if semantics is not None:
    op_def = semantics.operations.get(op_type)
    if op_def is not None:
      return op_def.op_type == OpType.CLASS
  if op_type.startswith("func_"):
    return False
  leaf = op_type.split(".")[-1]
  return bool(leaf and ("Fused" in op_type or leaf[0].isupper()))


def _make_pattern_node_id(pattern: PatternDef, anchor_id: str, reserved_ids: set[str]) -> str:
  """Synthesize a collision-free Python identifier for a fused pattern node without `'fused_'` prefixes.

  Args:
      pattern: Matched `PatternDef` specification.
      anchor_id: Identifier of the head anchor node in the matched chain.
      reserved_ids: Set of already-allocated node identifiers in the graph.

  Returns:
      Collision-free valid identifier string.
  """
  sanitized = re.sub(r"[^0-9a-zA-Z_]", "_", pattern.name).strip("_").lower()
  if not sanitized or sanitized == "fused" or sanitized.startswith("fused_"):
    sanitized = "macro"
  if sanitized[0].isdigit():
    sanitized = f"p_{sanitized}"
  base = f"{sanitized}_{anchor_id}"
  candidate = base
  suffix = 2
  while candidate in reserved_ids:
    candidate = f"{base}_{suffix}"
    suffix += 1
  return candidate


def _copy_node_without_inputs(node: LogicalNode) -> LogicalNode:
  """Construct a fresh `LogicalNode` copy with cleared `inputs` and copied `attributes`.

  Args:
      node: Source `LogicalNode`.

  Returns:
      Fresh `LogicalNode` instance with `inputs=[]`.
  """
  return LogicalNode(
    id=node.id,
    op_type=node.op_type,
    shape_metadata=node.shape_metadata,
    dtype=node.dtype,
    attributes=dict(node.attributes),
    sharding=node.sharding,
    inputs=[],
  )


class GraphOptimizer:
  """Optimize a `LogicalGraph` by fusing subgraphs while emitting `PatchAction` provenance.

  Attributes:
      patterns: Sequence of `PatternDef` rules defining subgraph sequences to fuse.
      semantics: Optional `SemanticsManager` for explicit `OpType.CLASS` statefulness lookup.
  """

  def __init__(
    self,
    patterns: Sequence[PatternDef],
    semantics: SemanticsManager | None = None,
  ) -> None:
    """Initialize with fusion patterns and optional semantics catalog.

    Args:
        patterns: Sequence of `PatternDef` objects defining sequences to fuse.
        semantics: Optional `SemanticsManager` for `OpType.CLASS` lookup.
    """
    self.patterns: list[PatternDef] = list(patterns)
    self.semantics: SemanticsManager | None = semantics

  def optimize(self, graph: LogicalGraph) -> LogicalGraph:
    """Run the fusion pass and return the optimized `LogicalGraph`.

    Args:
        graph: Input `LogicalGraph`.

    Returns:
        Optimized `LogicalGraph` (or `graph` unchanged when `self.patterns` is empty).
    """
    if not self.patterns:
      return graph
    proven_out, _actions = self.optimize_with_provenance(graph)
    return proven_out.graph

  @typing.overload
  def optimize_with_provenance(
    self,
    graph: ProvenGraph[_PhaseT],
  ) -> tuple[ProvenGraph[_PhaseT], tuple[PatchAction, ...]]: ...

  @typing.overload
  def optimize_with_provenance(
    self,
    graph: LogicalGraph,
  ) -> tuple[ProvenGraph[AcyclicSortedPhase], tuple[PatchAction, ...]]: ...

  def optimize_with_provenance(
    self,
    graph: ProvenGraph[_PhaseT] | LogicalGraph,
  ) -> tuple[ProvenGraph[_PhaseT] | ProvenGraph[AcyclicSortedPhase], tuple[PatchAction, ...]]:
    """Fuse matching subgraphs purely while preserving cumulative `ProvenGraph[_PhaseT]` witnesses.

    Args:
        graph: Input `ProvenGraph[_PhaseT]` (preserving `_PhaseT`) or raw `LogicalGraph`.

    Returns:
        Pair of `(proven_optimized_graph, emitted_patch_actions)`.
    """
    raw_graph = graph.thaw() if isinstance(graph, ProvenGraph) else graph
    cloned = clone_logical_graph(raw_graph)
    if not self.patterns:
      ordered = tuple(topological_sort(cloned))
      return ProvenGraph.mint(cloned, ordered_nodes=ordered), ()
    fused_acyclic, actions = self._apply_fusion_pass_with_provenance(cloned)
    return (
      ProvenGraph(
        frozen_graph=fused_acyclic.frozen_graph,
        ordered_node_ids=fused_acyclic.ordered_node_ids,
      ),
      actions,
    )

  @staticmethod
  def _reroute_fused_edges(
    edges: Sequence[LogicalEdge],
    node_to_fused_id: dict[str, str],
    fusion_map: dict[str, dict[str, str]],
  ) -> list[LogicalEdge]:
    """Rewrite `edges` around newly fused pattern head/tail endpoints.

    Args:
        edges: Original graph edges prior to fusion.
        node_to_fused_id: Mapping from absorbed node IDs to their fused node ID.
        fusion_map: Mapping from fused node ID to `{'head': id, 'tail': id}`.

    Returns:
        Rewritten list of external `LogicalEdge` connections.
    """
    final_edges: list[LogicalEdge] = []
    for e in edges:
      src_fused = node_to_fused_id.get(e.source)
      tgt_fused = node_to_fused_id.get(e.target)

      final_src = e.source if not src_fused else (src_fused if e.source == fusion_map[src_fused]["tail"] else None)
      final_tgt = e.target if not tgt_fused else (tgt_fused if e.target == fusion_map[tgt_fused]["head"] else None)

      if final_src and final_tgt and final_src != final_tgt:
        final_edges.append(LogicalEdge(source=final_src, target=final_tgt))
    return final_edges

  def _apply_fusion_pass_with_provenance(
    self,
    graph: LogicalGraph,
  ) -> tuple[ProvenGraph[AcyclicSortedPhase], tuple[PatchAction, ...]]:
    """Execute greedy topological pattern fusion while recording `PatchAction` provenance.

    Args:
        graph: Cloned `LogicalGraph` to inspect.

    Returns:
        Tuple `(ProvenGraph[AcyclicSortedPhase], tuple[PatchAction, ...])`.
    """
    node_map = dict(graph.nodes)
    out_edges: dict[str, list[str]] = defaultdict(list)
    for e in graph.edges:
      out_edges[e.source].append(e.target)

    sorted_nodes = topological_sort(graph)
    visited_ids: set[str] = set()
    reserved_ids: set[str] = set(node_map.keys())
    new_nodes: list[LogicalNode] = []
    node_to_fused_id: dict[str, str] = {}
    fusion_map: dict[str, dict[str, str]] = {}
    fused_specs: list[tuple[LogicalNode, list[str]]] = []

    for node in sorted_nodes:
      if node.id in visited_ids:
        continue

      matched_pattern: PatternDef | None = None
      matched_chain: list[LogicalNode] = []

      for pat in self.patterns:
        chain = self._match_sequence(node, pat.sequence, node_map, out_edges, visited_ids)
        if chain:
          matched_pattern = pat
          matched_chain = chain
          break

      if matched_pattern is not None and matched_chain:
        matched_ids = [n.id for n in matched_chain]
        visited_ids.update(matched_ids)
        anchor_id = matched_chain[0].id
        fused_id = _make_pattern_node_id(matched_pattern, anchor_id, reserved_ids)
        reserved_ids.add(fused_id)

        merged_meta: dict[str, AttributeValue] = {}
        for idx, member in enumerate(matched_chain):
          op_prefix = matched_pattern.sequence[idx].lower()
          for k, v in member.attributes.items():
            merged_meta[f"{op_prefix}_{k}" if k in merged_meta else k] = v

        fused_node = LogicalNode(
          id=fused_id,
          op_type=matched_pattern.replace_with,
          attributes=merged_meta,
          inputs=[],
        )
        new_nodes.append(fused_node)
        for mid in matched_ids:
          node_to_fused_id[mid] = fused_id
        fusion_map[fused_id] = {"head": anchor_id, "tail": matched_chain[-1].id}
        fused_specs.append((fused_node, matched_ids))
      else:
        new_nodes.append(_copy_node_without_inputs(node))

    final_edges = self._reroute_fused_edges(graph.edges, node_to_fused_id, fusion_map)

    actions: list[PatchAction] = []
    for fused_node, matched_ids in fused_specs:
      anchor_id = matched_ids[0]
      input_vars = [e.source for e in final_edges if e.target == fused_node.id]
      stateful = is_stateful_op(fused_node.op_type, self.semantics)
      if stateful:
        actions.append(
          ReplaceAction(
            node_id=anchor_id,
            new_node=fused_node,
            input_vars=[],
            output_var="",
            is_init=True,
            is_stateful=True,
          )
        )
      actions.append(
        ReplaceAction(
          node_id=anchor_id,
          new_node=fused_node,
          input_vars=input_vars,
          output_var=fused_node.id,
          is_init=False,
          is_stateful=stateful,
        )
      )
      actions.extend(DeleteAction(node_id=absorbed_id) for absorbed_id in matched_ids[1:])

    optimized_graph = LogicalGraph(
      name=graph.name,
      nodes={n.id: n for n in new_nodes},
      edges=final_edges,
      inputs=list(graph.inputs),
      outputs=list(graph.outputs),
      mesh=graph.mesh,
    )
    ordered_out = tuple(topological_sort(optimized_graph))
    return ProvenGraph.mint(optimized_graph, ordered_nodes=ordered_out), tuple(actions)

  def _match_sequence(
    self,
    start_node: LogicalNode,
    sequence_kinds: list[str],
    node_map: dict[str, LogicalNode],
    out_edges: dict[str, list[str]],
    visited: set[str],
  ) -> list[LogicalNode] | None:
    """Attempt to match a linear sequence of `op_type`s starting at `start_node`.

    Args:
        start_node: Candidate chain head node.
        sequence_kinds: Ordered list of expected `op_type` strings.
        node_map: Graph node lookup dictionary.
        out_edges: Forward adjacency map.
        visited: Set of already-consumed node IDs.

    Returns:
        Matched list of `LogicalNode`s, or `None` if no valid linear chain matches.
    """
    if not sequence_kinds or start_node.op_type != sequence_kinds[0]:
      return None

    chain = [start_node]
    curr = start_node

    for expected_kind in sequence_kinds[1:]:
      targets = out_edges.get(curr.id, [])
      matched_next: LogicalNode | None = None
      for next_id in targets:
        if next_id in visited:
          continue
        next_node = node_map.get(next_id)
        if next_node is not None and next_node.op_type == expected_kind:
          matched_next = next_node
          break
      if matched_next is None:
        return None
      chain.append(matched_next)
      curr = matched_next

    return chain


__all__ = ["GraphOptimizer", "is_stateful_op"]
