"""Test suite for the provenance-consuming `GraphDiffer` module."""

from __future__ import annotations

from ml_switcheroo.core.compiler.differ import DeleteAction, GraphDiffer, ReplaceAction, _is_likely_stateful
from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.core.dsl import OperationDef, OpType, PatternDef
from ml_switcheroo.core.graph_optimizer import GraphOptimizer
from ml_switcheroo.semantics.manager import SemanticsManager


def test_differ_no_changes() -> None:
  """Verify `GraphDiffer` returns `0` actions when mutable or `FrozenLogicalGraph` graphs are identical."""
  from ml_switcheroo.core.compiler.ir import freeze_canonical_graph

  differ = GraphDiffer()
  g1 = LogicalGraph(nodes={"a": LogicalNode("a", "Conv")}, edges=[])
  g2 = LogicalGraph(nodes={"a": LogicalNode("a", "Conv")}, edges=[])
  assert len(differ.diff(g1, g2)) == 0
  fg1 = freeze_canonical_graph(g1)
  fg_empty = freeze_canonical_graph(LogicalGraph(nodes={}, edges=[]))
  assert len(differ.diff(fg1, fg1)) == 0
  assert len(differ.diff(fg1, fg_empty)) == 1


def test_differ_deleted_node() -> None:
  """Verify `GraphDiffer` emits `DeleteAction` for removed nodes."""
  differ = GraphDiffer()
  g1 = LogicalGraph(nodes={"a": LogicalNode("a", "Conv")}, edges=[])
  g2 = LogicalGraph(nodes={}, edges=[])
  actions = differ.diff(g1, g2)
  assert len(actions) == 1
  assert isinstance(actions[0], DeleteAction)
  assert actions[0].node_id == "a"


def test_differ_consumes_optimizer_provenance_directly() -> None:
  """Verify `GraphDiffer` consumes `GraphOptimizer.optimize_with_provenance` actions and extra deletions."""
  sem = SemanticsManager.empty()
  sem.operations["LinearGELU"] = OperationDef(
    operation="LinearGELU",
    op_type=OpType.CLASS,
    std_args=["x"],
    variants={},
  )
  g1 = LogicalGraph(
    nodes={
      "x": LogicalNode("x", "Input"),
      "a": LogicalNode("a", "Linear"),
      "b": LogicalNode("b", "GELU"),
      "dead": LogicalNode("dead", "Dropout"),
    },
    edges=[LogicalEdge("x", "a"), LogicalEdge("a", "b")],
  )
  optimizer = GraphOptimizer(
    [PatternDef(name="LG", sequence=["Linear", "GELU"], replace_with="LinearGELU")],
    semantics=sem,
  )
  proven_opt, prov_actions = optimizer.optimize_with_provenance(g1)
  # Simulate downstream pruning of 'dead' after fusion
  pruned_nodes = {k: v for k, v in proven_opt.graph.nodes.items() if k != "dead"}
  target = LogicalGraph(nodes=pruned_nodes, edges=list(proven_opt.graph.edges))

  differ = GraphDiffer(semantics=sem)
  actions = differ.diff(g1, target, provenance_actions=prov_actions)
  assert len(actions) == 4
  assert isinstance(actions[0], ReplaceAction)
  assert actions[0].is_init is True
  assert actions[0].is_stateful is True
  assert isinstance(actions[1], ReplaceAction)
  assert actions[1].is_init is False
  assert isinstance(actions[2], DeleteAction)
  assert actions[2].node_id == "b"
  assert isinstance(actions[3], DeleteAction)
  assert actions[3].node_id == "dead"


def test_differ_explicit_anchor_stateful_and_stateless() -> None:
  """Verify `GraphDiffer` resolves explicit `anchor` metadata without `'fused_'` string-stripping heuristics."""
  differ = GraphDiffer()
  g1 = LogicalGraph(nodes={"a": LogicalNode("a", "Conv")}, edges=[])
  g2 = LogicalGraph(
    nodes={"lin_a": LogicalNode("lin_a", "Linear", attributes={"anchor": "a", "in_features": 4})},
    edges=[],
  )
  actions = differ.diff(g1, g2)
  assert len(actions) == 2
  assert isinstance(actions[0], ReplaceAction)
  assert actions[0].is_init is True
  assert actions[0].new_node is not None
  assert isinstance(actions[0].new_node, LogicalNode)
  assert "anchor" not in actions[0].new_node.attributes
  assert actions[0].new_node.attributes == {"in_features": 4}
  assert isinstance(actions[1], ReplaceAction)
  assert actions[1].is_init is False

  g2_stateless = LogicalGraph(
    nodes={"op_a": LogicalNode("op_a", "add", attributes={"anchor": "a"})},
    edges=[],
  )
  stateless_actions = differ.diff(g1, g2_stateless)
  assert len(stateless_actions) == 1
  assert isinstance(stateless_actions[0], ReplaceAction)
  assert stateless_actions[0].is_init is False


def test_differ_retires_fused_prefix_heuristic() -> None:
  """Verify `GraphDiffer` does NOT match `fused_a` to `a` unless explicit provenance or `anchor` is supplied."""
  differ = GraphDiffer()
  g1 = LogicalGraph(nodes={"a": LogicalNode("a", "Conv")}, edges=[])
  g2 = LogicalGraph(nodes={"fused_a": LogicalNode("fused_a", "Linear")}, edges=[])
  actions = differ.diff(g1, g2)
  assert len(actions) == 1
  assert isinstance(actions[0], DeleteAction)
  assert actions[0].node_id == "a"


def test_differ_insert_and_complex_replace() -> None:
  """Verify missing anchors are ignored and absorbed chain tails emit `DeleteAction`."""
  differ = GraphDiffer()
  g_empty = LogicalGraph(nodes={}, edges=[])
  g_ins = LogicalGraph(nodes={"a": LogicalNode("a", "Conv", attributes={"anchor": "missing"})}, edges=[])
  assert differ.diff(g_empty, g_ins) == []

  g1 = LogicalGraph(
    nodes={"a": LogicalNode("a", "Linear"), "b": LogicalNode("b", "GELU")},
    edges=[LogicalEdge("a", "b")],
  )
  g2 = LogicalGraph(
    nodes={"lg_a": LogicalNode("lg_a", "FusedLinearGELU", attributes={"anchor": "a"})},
    edges=[LogicalEdge("x", "lg_a")],
  )
  actions = differ.diff(g1, g2)
  assert any(isinstance(a, ReplaceAction) and a.node_id == "a" for a in actions)
  assert any(isinstance(a, DeleteAction) and a.node_id == "b" for a in actions)


def test_is_likely_stateful_with_and_without_semantics() -> None:
  """Verify `_is_likely_stateful` uses `OperationDef.op_type == OpType.CLASS` when semantics are provided."""
  sem = SemanticsManager.empty()
  sem.operations["lowercase_class_op"] = OperationDef(
    operation="lowercase_class_op",
    op_type=OpType.CLASS,
    std_args=["x"],
    variants={},
  )
  sem.operations["UppercaseFuncOp"] = OperationDef(
    operation="UppercaseFuncOp",
    op_type=OpType.FUNCTION,
    std_args=["x"],
    variants={},
  )
  assert _is_likely_stateful(LogicalNode("1", "lowercase_class_op"), sem) is True
  assert _is_likely_stateful(LogicalNode("2", "UppercaseFuncOp"), sem) is False
  assert _is_likely_stateful(LogicalNode("3", "Conv2d")) is True
  assert _is_likely_stateful(LogicalNode("4", "add")) is False
  assert _is_likely_stateful(LogicalNode("5", "my_FusedOp")) is True
