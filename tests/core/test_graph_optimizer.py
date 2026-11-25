"""Unit tests for pure provenance-emitting `GraphOptimizer` (`ml_switcheroo.core.graph_optimizer`)."""

from __future__ import annotations

from ml_switcheroo_ir import AcyclicSortedPhase, ProvenGraph

from ml_switcheroo.core.compiler.ir import topological_sort
from ml_switcheroo.core.dsl import OperationDef, OpType, PatternDef
from ml_switcheroo.core.graph import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.core.graph_optimizer import GraphOptimizer, is_stateful_op
from ml_switcheroo.core.rewriter.patcher import DeleteAction, ReplaceAction
from ml_switcheroo.semantics.manager import SemanticsManager


def build_test_graph() -> LogicalGraph:
  """Construct a standard `Input -> Conv2d -> BatchNorm -> ReLU -> Output` test graph.

  Returns:
      Populated 5-node `LogicalGraph`.
  """
  nodes = {
    "in": LogicalNode("in", op_type="Input"),
    "conv": LogicalNode("conv", op_type="Conv2d", attributes={"arg_0": "3", "arg_1": "16"}),
    "bn": LogicalNode("bn", op_type="BatchNorm", attributes={"arg_0": "16", "eps": "1e-5"}),
    "relu": LogicalNode("relu", op_type="ReLU"),
    "out": LogicalNode("out", op_type="Output"),
  }
  edges = [
    LogicalEdge("in", "conv"),
    LogicalEdge("conv", "bn"),
    LogicalEdge("bn", "relu"),
    LogicalEdge("relu", "out"),
  ]
  return LogicalGraph(nodes=nodes, edges=edges)


def test_graph_optimizer_no_patterns_and_no_match() -> None:
  """Verify `GraphOptimizer` returns unchanged topology and empty provenance when no patterns match."""
  g = build_test_graph()
  empty_opt = GraphOptimizer([])
  assert empty_opt.optimize(g) is g

  proven_empty, actions_empty = empty_opt.optimize_with_provenance(g)
  assert actions_empty == ()
  assert len(proven_empty.graph.nodes) == 5

  unmatched = GraphOptimizer(
    [PatternDef(name="LinearReLU", sequence=["Linear", "ReLU"], replace_with="LinearReLU", description="test")]
  )
  proven_unmatched, actions_unmatched = unmatched.optimize_with_provenance(proven_empty)
  assert actions_unmatched == ()
  assert len(proven_unmatched.graph.nodes) == 5
  assert g.nodes["conv"].inputs == ["in"]
  assert proven_unmatched.graph.nodes["conv"].inputs == ["in"]


def test_graph_optimizer_single_and_isolated_fusion_with_provenance() -> None:
  """Verify `GraphOptimizer` fuses chains without `'fused_'` prefixes and emits typed `PatchAction` provenance."""
  g = build_test_graph()
  sem = SemanticsManager.empty()
  sem.operations["Conv2dBNReLU"] = OperationDef(
    operation="Conv2dBNReLU",
    op_type=OpType.CLASS,
    std_args=["x"],
    variants={},
  )
  patterns = [
    PatternDef(name="CBR", sequence=["Conv2d", "BatchNorm", "ReLU"], replace_with="Conv2dBNReLU", description="test")
  ]
  opt = GraphOptimizer(patterns, semantics=sem)
  proven_res, actions = opt.optimize_with_provenance(g)
  res = proven_res.graph

  assert set(res.nodes.keys()) == {"in", "cbr_conv", "out"}
  assert res.nodes["cbr_conv"].op_type == "Conv2dBNReLU"
  assert res.nodes["cbr_conv"].attributes["arg_0"] == "3"
  assert res.nodes["cbr_conv"].attributes["batchnorm_arg_0"] == "16"
  assert res.nodes["cbr_conv"].attributes["eps"] == "1e-5"
  assert [(e.source, e.target) for e in res.edges] == [("in", "cbr_conv"), ("cbr_conv", "out")]

  assert len(actions) == 4
  assert isinstance(actions[0], ReplaceAction)
  assert actions[0].is_init is True
  assert actions[0].is_stateful is True
  assert isinstance(actions[1], ReplaceAction)
  assert actions[1].is_init is False
  assert actions[1].input_vars == ["in"]
  assert isinstance(actions[2], DeleteAction)
  assert actions[2].node_id == "bn"
  assert isinstance(actions[3], DeleteAction)
  assert actions[3].node_id == "relu"

  # Stateless function replacement via explicit OpType.FUNCTION
  sem.operations["fast_cbr"] = OperationDef(
    operation="fast_cbr",
    op_type=OpType.FUNCTION,
    std_args=["x"],
    variants={},
  )
  isolated = LogicalGraph(
    nodes={
      "1": LogicalNode(id="1", op_type="Conv"),
      "2": LogicalNode(id="2", op_type="BatchNorm"),
      "3": LogicalNode(id="3", op_type="ReLU"),
    },
    edges=[LogicalEdge("1", "2"), LogicalEdge("2", "3")],
  )
  _, fn_actions = GraphOptimizer(
    [PatternDef(name="fused_block", sequence=["Conv", "BatchNorm", "ReLU"], replace_with="fast_cbr")],
    semantics=sem,
  ).optimize_with_provenance(isolated)
  assert len(fn_actions) == 3
  assert isinstance(fn_actions[0], ReplaceAction)
  assert fn_actions[0].is_stateful is False
  assert fn_actions[0].output_var == "macro_1"


def test_graph_optimizer_partial_chain_double_fusion_and_id_sanitization() -> None:
  """Verify selective fusion, consecutive fused blocks, numeric/collision pattern IDs, and `is_stateful_op`."""
  g = LogicalGraph(
    nodes={
      "in": LogicalNode("in", op_type="Input"),
      "p_2d_l1": LogicalNode("p_2d_l1", op_type="Input"),
      "l1": LogicalNode("l1", op_type="Linear"),
      "r1": LogicalNode("r1", op_type="ReLU"),
      "l2": LogicalNode("l2", op_type="Linear"),
      "out": LogicalNode("out", op_type="Output"),
    },
    edges=[
      LogicalEdge("in", "l1"),
      LogicalEdge("l1", "r1"),
      LogicalEdge("r1", "l2"),
      LogicalEdge("l2", "out"),
    ],
  )
  res = GraphOptimizer(
    [PatternDef(name="2d", sequence=["Linear", "ReLU"], replace_with="LinearReLU", description="test")]
  ).optimize(g)
  assert {"in", "p_2d_l1", "p_2d_l1_2", "l2", "out"} == set(res.nodes.keys())
  edges = [(e.source, e.target) for e in res.edges]
  assert edges == [("in", "p_2d_l1_2"), ("p_2d_l1_2", "l2"), ("l2", "out")]

  # Consecutive fused blocks with internal cross-edge dropped
  double_g = LogicalGraph(
    nodes={
      "A1": LogicalNode("A1", op_type="A"),
      "B1": LogicalNode("B1", op_type="B"),
      "A2": LogicalNode("A2", op_type="A"),
      "B2": LogicalNode("B2", op_type="B"),
    },
    edges=[
      LogicalEdge("A1", "B1"),
      LogicalEdge("B1", "A2"),
      LogicalEdge("A2", "B2"),
      LogicalEdge("A1", "B2"),
    ],
  )
  double_res = GraphOptimizer([PatternDef(name="AB", sequence=["A", "B"], replace_with="AB")]).optimize(double_g)
  assert [(e.source, e.target) for e in double_res.edges] == [("ab_A1", "ab_A2")]

  assert is_stateful_op("Input") is False
  assert is_stateful_op("func_relu") is False
  assert is_stateful_op("nn.Conv2d") is True
  assert is_stateful_op("add") is False
  sem = SemanticsManager.empty()
  assert is_stateful_op("UnregisteredLayer", sem) is True


def test_optimizer_internal_branch_edges_dropped_and_match_failures() -> None:
  """Verify edges entering non-head or exiting non-tail internal nodes are dropped and `_match_sequence` guards."""
  branch_g = LogicalGraph(
    nodes={
      "0": LogicalNode("0", op_type="Input"),
      "1": LogicalNode("1", op_type="Conv"),
      "2": LogicalNode("2", op_type="BatchNorm"),
      "3": LogicalNode("3", op_type="ReLU"),
      "4": LogicalNode("4", op_type="Output"),
    },
    edges=[
      LogicalEdge("1", "2"),
      LogicalEdge("2", "3"),
      LogicalEdge("1", "4"),
      LogicalEdge("0", "2"),
    ],
  )
  proven_in: ProvenGraph[AcyclicSortedPhase] = ProvenGraph(
    graph=branch_g,
    ordered_nodes=tuple(topological_sort(branch_g)),
  )
  branch_proven, _ = GraphOptimizer(
    [PatternDef(name="CBR", sequence=["Conv", "BatchNorm", "ReLU"], replace_with="FusedConv")]
  ).optimize_with_provenance(proven_in)
  assert list(branch_proven.graph.edges) == []

  opt = GraphOptimizer([])
  x = LogicalNode("x", op_type="X")
  y = LogicalNode("y", op_type="Y")
  z = LogicalNode("z", op_type="Z")
  assert opt._match_sequence(x, [], {}, {}, set()) is None
  assert opt._match_sequence(x, ["Y", "Z"], {}, {}, set()) is None
  assert opt._match_sequence(x, ["X", "Y"], {"x": x, "y": y}, {"x": []}, set()) is None
  assert opt._match_sequence(x, ["X", "Y"], {"x": x, "y": y}, {"x": ["y"]}, {"y"}) is None
  assert opt._match_sequence(x, ["X", "Y"], {"x": x, "y": z}, {"x": ["y"]}, set()) is None
  assert opt._match_sequence(x, ["X", "Y"], {"x": x, "y": y}, {"x": ["y"]}, set()) == [x, y]
