"""Test suite for the Ir module."""

from typing_extensions import override

from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode, topological_sort


def test_graph_structure() -> None:
  """Verify `LogicalNode` returns `2` for graph structure."""
  node_a = LogicalNode(id="a", op_type="Op", attributes={"k": "3"})
  node_b = LogicalNode(id="b", op_type="Op")
  assert node_a.id == "a"
  assert node_a.op_type == "Op"
  assert node_a.attributes["k"] == "3"
  edge = LogicalEdge(source="a", target="b")
  assert edge.source == "a"
  assert edge.target == "b"
  graph = LogicalGraph(nodes={"a": node_a, "b": node_b}, edges=[edge])
  assert len(graph.nodes) == 2
  assert len(graph.edges) == 1


def test_topological_sort_linear() -> None:
  """Verify `LogicalGraph` handles topological sort linear as expected."""
  nodes = {
    "c": LogicalNode(id="c", op_type="op"),
    "a": LogicalNode(id="a", op_type="op"),
    "b": LogicalNode(id="b", op_type="op"),
  }
  edges = [LogicalEdge("a", "b"), LogicalEdge("b", "c")]
  g = LogicalGraph(nodes=nodes, edges=edges)
  sorted_nodes: list[LogicalNode] = topological_sort(g)
  ids: list[str] = [n.id for n in sorted_nodes]
  assert ids == ["a", "b", "c"]


def test_topological_sort_branch() -> None:
  """Verify `LogicalGraph` emits `b` for topological sort branch."""
  nodes = {
    "a": LogicalNode("a", op_type="op"),
    "b": LogicalNode("b", op_type="op"),
    "c": LogicalNode("c", op_type="op"),
  }
  edges = [LogicalEdge("a", "b"), LogicalEdge("a", "c")]
  g = LogicalGraph(nodes=nodes, edges=edges)
  sorted_nodes: list[LogicalNode] = topological_sort(g)
  ids: list[str] = [n.id for n in sorted_nodes]
  assert ids[0] == "a"
  assert "b" in ids[1:]
  assert "c" in ids[1:]


def test_topological_sort_cycle_resilience() -> None:
  """Verify `LogicalGraph` handles topological sort cycle resilience as expected."""
  nodes = {
    "a": LogicalNode("a", op_type="op"),
    "b": LogicalNode("b", op_type="op"),
  }
  edges = [LogicalEdge("a", "b"), LogicalEdge("b", "a")]
  g = LogicalGraph(nodes=nodes, edges=edges)
  sorted_nodes: list[LogicalNode] = topological_sort(g)
  assert len(sorted_nodes) == 2


def test_logical_axis() -> None:
  """Verify `LogicalAxis` returns `1024` for logical axis."""
  from ml_switcheroo.core.compiler.ir import LogicalAxis

  axis = LogicalAxis(name="embed", size=1024)
  assert axis.name == "embed"
  assert axis.size == 1024


def test_partition_spec() -> None:
  """Verify `PartitionSpec` returns `3` for partition spec."""
  from ml_switcheroo.core.compiler.ir import PartitionSpec

  spec = PartitionSpec(axes=("data", None, ("model", "tensor")))
  assert len(spec.axes) == 3
  assert spec.axes[0] == "data"
  assert spec.axes[1] is None
  assert spec.axes[2] == ("model", "tensor")


def test_logical_mesh() -> None:
  """Verify `LogicalMesh` returns `2` for logical mesh."""
  from ml_switcheroo.core.compiler.ir import LogicalMesh

  mesh = LogicalMesh(shape={"data": 2, "model": 4})
  assert mesh.shape["data"] == 2
  assert mesh.shape["model"] == 4


def test_graph_sharding_attributes() -> None:
  """Verify `LogicalMesh` returns `8` for graph sharding attributes."""
  from ml_switcheroo.core.compiler.ir import LogicalGraph, LogicalMesh, LogicalNode, PartitionSpec

  mesh = LogicalMesh(shape={"data": 8})
  spec = PartitionSpec(axes=("data", None))
  node = LogicalNode(id="sharded_node", op_type="Op", sharding=spec)
  graph = LogicalGraph(nodes={"sharded_node": node}, mesh=mesh)
  assert isinstance(graph.mesh, LogicalMesh)
  assert graph.mesh.shape["data"] == 8
  sharded_spec = graph.nodes["sharded_node"].sharding
  assert isinstance(sharded_spec, PartitionSpec)
  assert sharded_spec.axes == ("data", None)


def test_topological_sort_missing_node() -> None:
  """Verifies the behavior when an edge points to a non-existent node."""
  n_a = LogicalNode(id="a", op_type="op")
  # edge points to "b" which is not in nodes
  g = LogicalGraph(nodes={"a": n_a}, edges=[LogicalEdge("a", "b")])
  sorted_nodes: list[LogicalNode] = topological_sort(g)
  assert len(sorted_nodes) == 1
  assert sorted_nodes[0].id == "a"


def test_ir_topological_sort_cycle() -> None:
  """Verify `LogicalGraph` returns `3` for IR topological sort cycle."""
  from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode, topological_sort

  nodes = {
    "A": LogicalNode("A", op_type="Op"),
    "B": LogicalNode("B", op_type="Op"),
    "C": LogicalNode("C", op_type="Op"),
  }
  # A -> B, B -> C, C -> B (cycle)
  edges = [
    LogicalEdge("A", "B"),
    LogicalEdge("B", "C"),
    LogicalEdge("C", "B"),
  ]
  g = LogicalGraph("Test", nodes=nodes, edges=edges)
  sorted_nodes: list[LogicalNode] = topological_sort(g)
  assert len(sorted_nodes) == 3


def test_topological_sort_raises_domain_error() -> None:
  """Verify `topological_sort` wraps `ValueError` from `_ir_topological_sort` in `TopologicalSortError`."""
  from unittest.mock import patch

  import pytest

  from ml_switcheroo.core.compiler.ir import LogicalGraph, topological_sort
  from ml_switcheroo.exceptions import TopologicalSortError

  with (
    patch("ml_switcheroo.core.compiler.ir._ir_topological_sort", side_effect=ValueError("cyclic")),
    pytest.raises(TopologicalSortError, match="cyclic"),
  ):
    topological_sort(LogicalGraph())


def test_v008_mesh_sharding_symbolic_and_attr_projection_helpers() -> None:
  """Verify all v0.0.8 mesh, sharding, symbolic dimension, attribute projection, and pass helpers."""
  from ml_switcheroo_ir import (
    DCE_PASS,
    DType,
    LogicalAxis,
    LogicalMesh,
    PartitionSpec,
    SymInt,
    SymVar,
    TensorShape,
    TensorSpec,
    project_attribute_value,
  )
  from ml_switcheroo_ir.types import AttrProtocolLeaf

  from ml_switcheroo.core.compiler.ir import (
    AcyclicSortedPhase,
    AttributeValue,
    Err,
    GraphTransformPass,
    LogicalEdge,
    LogicalGraph,
    LogicalNode,
    Ok,
    PassExecutionError,
    ProvenGraph,
    attr_term_to_json_value,
    clone_logical_graph,
    extract_mesh_shape,
    extract_partition_spec,
    format_symbolic_dimension,
    project_json_attributes,
    prove_acyclic_sorted,
    prove_schema_valid,
    run_proven_graph_pass,
  )

  class _SizedMeshStub:
    """Stub runtime mesh implementing `_SizedMeshProtocol`."""

    @property
    def axis_names(self) -> tuple[str, ...]:
      """Return axis names.

      Returns:
          Tuple of axis names.
      """
      return ("dp", "tp")

    @property
    def shape(self) -> tuple[int, ...]:
      """Return axis sizes.

      Returns:
          Tuple of axis sizes.
      """
      return (2, 4)

  class _UnsizedMeshStub:
    """Stub runtime mesh implementing `MeshLikeProtocol` without `.shape`."""

    @property
    def axis_names(self) -> tuple[str, ...]:
      """Return axis names.

      Returns:
          Tuple of axis names.
      """
      return ("batch",)

  class _SymNodeStub:
    """Stub external symbolic node implementing `SymbolicNodeProtocol`."""

    def eval(self, env: dict[str, int]) -> int:
      """Evaluate symbolic node.

      Args:
          env: Variable mapping.

      Returns:
          Evaluated dimension size.
      """
      return env.get("N", 8)

    @override
    def __str__(self) -> str:
      """Format symbolic expression.

      Returns:
          Symbolic expression string.
      """
      return "N"

  class _SymWrapperStub:
    """Stub external symbolic int wrapper implementing `SymbolicIntWrapperProtocol`."""

    @property
    def node(self) -> _SymNodeStub:
      """Return wrapped symbolic node.

      Returns:
          `_SymNodeStub` instance.
      """
      return _SymNodeStub()

  class _DeviceStub:
    """Stub external device implementing `DeviceLikeProtocol`."""

    @property
    def type(self) -> str:
      """Return device type string.

      Returns:
          Device type string.
      """
      return "cuda"

    @property
    def index(self) -> int | None:
      """Return device ordinal index.

      Returns:
          Device index integer.
      """
      return 0

    @override
    def __str__(self) -> str:
      """Format device string.

      Returns:
          Device identifier string.
      """
      return "cuda:0"

  assert extract_mesh_shape(LogicalMesh(shape={"dp": 2})) == {"dp": 2}
  assert extract_mesh_shape(_SizedMeshStub()) == {"dp": 2, "tp": 4}
  assert extract_mesh_shape(_UnsizedMeshStub()) == {"batch": 1}
  assert extract_mesh_shape(None) is None

  ps = PartitionSpec(axes=("dp", None))
  assert extract_partition_spec(ps) == ps
  assert extract_partition_spec("dp") == PartitionSpec(axes=("dp",))
  assert extract_partition_spec({"axes": ["dp", ["tp", "ep"], None]}) == PartitionSpec(axes=("dp", ("tp", "ep"), None))
  assert extract_partition_spec({"other": 1}) is None
  assert extract_partition_spec(None) is None

  assert format_symbolic_dimension(None) is None
  assert format_symbolic_dimension(16) == 16
  assert format_symbolic_dimension(True) == "True"
  assert format_symbolic_dimension(_SymWrapperStub()) == "N"
  assert format_symbolic_dimension(_SymNodeStub()) == "N"
  assert format_symbolic_dimension("B") == "B"

  sym_var = SymVar("B")
  sym_int = SymInt(sym_var)
  attrs: dict[str, AttributeValue] = {
    "none_v": None,
    "bool_v": True,
    "int_v": 7,
    "float_v": 1.5,
    "str_v": "relu",
    "bytes_v": b"weights",
    "dtype_v": DType.float32,
    "shape_v": TensorShape((2, sym_var)),
    "spec_v": TensorSpec(shape=(2, 4), dtype=DType.float16),
    "sym_node_v": sym_var,
    "sym_int_v": sym_int,
    "model_v": LogicalAxis(name="tp", size=4),
    "seq_v": [1, "two"],
    "map_v": {"nested": 3},
    "_skip": "omitted",
  }
  projected = project_json_attributes(attrs, exclude_keys=frozenset({"_skip"}))
  assert "_skip" not in projected
  assert projected["none_v"] is None
  assert projected["bool_v"] is True
  assert projected["int_v"] == 7
  assert projected["float_v"] == 1.5
  assert projected["str_v"] == "relu"
  assert projected["bytes_v"] == "weights"
  assert projected["dtype_v"] == "float32"
  assert projected["shape_v"] == [2, "B"]
  assert projected["sym_node_v"] == "B"
  assert projected["sym_int_v"] == "B"
  assert projected["seq_v"] == [1, "two"]
  assert projected["map_v"] == {"nested": 3}
  assert isinstance(projected["spec_v"], dict)
  assert isinstance(projected["model_v"], dict)
  assert project_json_attributes(None) == {}

  leaf_json = attr_term_to_json_value(AttrProtocolLeaf(value=_DeviceStub()))
  assert leaf_json == "cuda:0"
  assert attr_term_to_json_value(project_attribute_value(_DeviceStub())) == "cuda:0"

  g = LogicalGraph(
    name="PassGraph",
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "y": LogicalNode(id="y", op_type="Relu"),
      "dead": LogicalNode(id="dead", op_type="Sigmoid"),
    },
    edges=[LogicalEdge("x", "y")],
    outputs=["y"],
  )
  g.inputs = ["x"]
  proven_res = prove_acyclic_sorted(g)
  assert isinstance(proven_res, Ok)
  pass_res = run_proven_graph_pass(proven_res.value, DCE_PASS)
  assert isinstance(pass_res, Ok)
  assert "dead" in g.nodes
  assert "dead" not in pass_res.value.graph.nodes
  g = pass_res.value.graph
  assert prove_schema_valid(g).is_valid()
  assert prove_acyclic_sorted(g).is_ok()

  def _failing_pass(_in_g: LogicalGraph) -> LogicalGraph:
    """Raise ValueError to test Err(PassExecutionError) wrapping.

    Args:
        _in_g: Input graph.

    Returns:
        Never returns.

    Raises:
        ValueError: Always raised.
    """
    raise ValueError("boom")

  err_res = run_proven_graph_pass(
    ProvenGraph[AcyclicSortedPhase].mint(g, ordered_nodes=tuple(g.nodes.values())),
    GraphTransformPass(name="failing", apply=_failing_pass),
  )
  assert isinstance(err_res, Err)
  assert isinstance(err_res.error, PassExecutionError)
  assert "boom" in err_res.error.message

  from ml_switcheroo.core.compiler.ir import (
    FROZEN_LOGICAL_GRAPH_EQ,
    FROZEN_LOGICAL_GRAPH_HASH,
    freeze_canonical_graph,
    frozen_graphs_equal,
  )

  fg1 = freeze_canonical_graph(g)
  fg2 = freeze_canonical_graph(fg1)
  assert fg2 is fg1
  assert FROZEN_LOGICAL_GRAPH_EQ.eq(fg1, fg2)
  assert FROZEN_LOGICAL_GRAPH_HASH.hash_value(fg1) == FROZEN_LOGICAL_GRAPH_HASH.hash_value(fg2)
  assert frozen_graphs_equal(g, fg1) is True

  nested_sub = LogicalGraph(name="SubBranch", nodes={"s": LogicalNode(id="s", op_type="Relu")})
  g.nodes["y"].attributes = {
    "sub": nested_sub,
    "dict_sub": {"inner": nested_sub},
    "list_sub": [nested_sub, 1],
    "tuple_sub": (nested_sub, "ok"),
    "raw_bytes": b"weights",
  }
  g.attributes = {"top_sub": nested_sub}
  cloned_g = clone_logical_graph(g)
  assert cloned_g is not g
  assert isinstance(cloned_g.nodes["y"].attributes["sub"], LogicalGraph)
  assert cloned_g.nodes["y"].attributes["sub"] is not nested_sub
  assert isinstance(cloned_g.attributes["top_sub"], LogicalGraph)
