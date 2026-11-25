"""Unit tests for `CppBackend` and `ASTToCppMapper.resolve_op` over `ProvenGraph[AcyclicSortedPhase]`."""

from __future__ import annotations

from unittest.mock import patch

from ml_switcheroo_ir import LogicalEdge, LogicalGraph, LogicalNode

from ml_switcheroo.core.compiler.backend import coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.backends.cpp import ASTToCppMapper, CppBackend, CppMapper
from ml_switcheroo.semantics.manager import SemanticsManager


def test_cpp_mapper_resolve_op_and_missing_file() -> None:
  """Verify `CppMapper.resolve_op` handles mapped operators, `Mul` normalization, unmapped ops, and missing JSON."""
  assert CppMapper is ASTToCppMapper
  mapper = CppMapper()
  assert mapper.resolve_op("Add") == "+"
  assert mapper.resolve_op("Mul") == "*"
  assert mapper.resolve_op("Relu") is None

  with patch("ml_switcheroo.core.compiler.backends.cpp.mapper.os.path.exists", return_value=False):
    empty_mapper = CppMapper()
    assert empty_mapper.op_map == {}

  with patch("ml_switcheroo.core.compiler.backends.cpp.mapper.json.load", return_value=["not_a_dict"]):
    list_mapper = CppMapper()
    assert list_mapper.op_map == {}


def test_cpp_backend_compile_proven_variants() -> None:
  """Verify `CppBackend` compiles binary ops, `torch::` calls, outputless graphs, and inputless graphs."""
  sem = SemanticsManager()
  backend = CppBackend(semantics=sem)
  assert backend.semantics is sem

  g = LogicalGraph(
    name="MyCppExt",
    nodes={
      "a": LogicalNode(id="a", op_type="Input"),
      "b": LogicalNode(id="b", op_type="Input"),
      "sum_ab": LogicalNode(id="sum_ab", op_type="Add", inputs=["a", "b"]),
      "act": LogicalNode(id="act", op_type="torch.relu", inputs=["sum_ab"]),
      "out": LogicalNode(id="out", op_type="Output", inputs=["act"]),
    },
    edges=[
      LogicalEdge("a", "sum_ab"),
      LogicalEdge("b", "sum_ab"),
      LogicalEdge("sum_ab", "act"),
      LogicalEdge("act", "out"),
    ],
  )
  code = backend.compile(g)
  assert "a + b" in code
  assert "torch::relu(sum_ab)" in code
  assert "return act;" in code

  # Empty graph (no Input nodes, no Output edges) + dangling edge target outside ordered_nodes
  empty_backend = CppBackend()
  empty_proven = coerce_to_acyclic_proven(LogicalGraph(name="", nodes={"out": LogicalNode(id="out", op_type="Output")}))
  empty_code = empty_backend.compile_proven(empty_proven)
  assert "torch::Tensor x" in empty_code
  assert "return x;" in empty_code

  # Op node without Input nodes sets last_tensor_var before synthetic fn_args fallback
  op_only = coerce_to_acyclic_proven(LogicalGraph(nodes={"c1": LogicalNode(id="c1", op_type="Relu")}))
  op_only_code = empty_backend.compile_proven(op_only)
  assert "return c1;" in op_only_code
