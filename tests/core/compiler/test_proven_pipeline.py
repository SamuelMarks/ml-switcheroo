"""Exhaustive unit tests for Phase 3.2 `ProvenGraph[Phase]` pipeline, frontends, and emitter witnesses."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from ml_switcheroo_ir import (
  Err,
  GroundingDiagnostic,
  LogicalEdge,
  LogicalGraph,
  LogicalMesh,
  LogicalNode,
  Ok,
  PartitionSpec,
  ProvenGraph,
  SchemaValidPhase,
)
from ml_switcheroo_ir.validation.core import ValidationError, ValidationLevel

from ml_switcheroo.core.compiler.backend import coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.backends.ir import IrBackend
from ml_switcheroo.core.compiler.backends.python_snippet import PythonSnippetEmitter
from ml_switcheroo.core.compiler.frontends.ir import IrFrontend
from ml_switcheroo.core.compiler.frontends.nvidia_sass import NvidiaSassLifter, NvidiaSassParser, SassFrontend
from ml_switcheroo.core.compiler.frontends.python import PythonFrontend
from ml_switcheroo.core.compiler.frontends.rdna import RdnaFrontend, RdnaLifter, RdnaParser
from ml_switcheroo.core.compiler.frontends.semantic_parser import SemanticCommentParser, SemanticParser
from ml_switcheroo.core.compiler.proven_pipeline import (
  SchemaValidationError,
  ShardingError,
  SnapshotGroundingError,
  TopologicalSortError,
  build_permissive_schema_validator,
  lift_acyclic_sorted,
  lift_schema_valid,
  lift_sharding_valid,
  lift_snapshot_grounded,
)
from ml_switcheroo.core.compiler.registry import lift_isa_pair
from ml_switcheroo.core.mlir.parser import MlirParser
from ml_switcheroo.core.mlir.stablehlo_parser import StableHloParser
from ml_switcheroo.exceptions import FrontendError
from ml_switcheroo.semantics.manager import SemanticsManager


def test_proven_error_constructors_and_summaries() -> None:
  """Verify all summary branches across `SchemaValidationError`, `ShardingError`, and `SnapshotGroundingError`."""
  diag = ValidationError(node_id="n1", attribute="op_type", message="bad edge", level=ValidationLevel.ERROR)
  g_diag = GroundingDiagnostic(field="op_type", message="BadOp missing", node_id="n1")

  s1 = SchemaValidationError(())
  assert s1.message == "Graph schema validation failed."
  s2 = SchemaValidationError((diag,))
  assert "bad edge" in s2.message
  s3 = SchemaValidationError((diag,), message="custom schema msg")
  assert s3.message == "custom schema msg"

  sh1 = ShardingError(())
  assert sh1.message == "Graph sharding validation failed."
  sh2 = ShardingError((diag,), message="custom sharding msg")
  assert sh2.message == "custom sharding msg"

  gr1 = SnapshotGroundingError()
  assert gr1.message == "Snapshot grounding verification failed."
  gr2 = SnapshotGroundingError(ungrounded_ops=("FooOp", "BarOp"))
  assert "FooOp, BarOp" in gr2.message
  gr3 = SnapshotGroundingError(diagnostics=(g_diag,))
  assert "BadOp" in gr3.message
  gr4 = SnapshotGroundingError(message="explicit grounding msg")
  assert gr4.message == "explicit grounding msg"


def test_lift_schema_acyclic_sharding_and_grounding_phases() -> None:
  """Verify `lift_schema_valid`, `lift_acyclic_sorted`, `lift_sharding_valid`, and `lift_snapshot_grounded`."""
  sub = LogicalGraph(
    name="Inner",
    nodes={
      "s1": LogicalNode(id="s1", op_type="CustomSubOp"),
      "s2": LogicalNode(id="s2", op_type="CustomSubOp", inputs=["s1"]),
    },
  )
  dag = LogicalGraph(
    name="Outer",
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "h": LogicalNode(id="h", op_type="Relu", inputs=["x"], subgraphs={"body": sub}),
      "y": LogicalNode(id="y", op_type="Output", inputs=["h"]),
    },
    mesh=LogicalMesh(shape={"tp": 2}),
  )
  dag.nodes["h"].sharding = PartitionSpec(axes=("tp",))

  validator = build_permissive_schema_validator(dag)
  assert validator is not None

  schema_ok = lift_schema_valid(dag)
  assert isinstance(schema_ok, Ok)

  strict_err = lift_schema_valid(
    LogicalGraph(nodes={"u": LogicalNode(id="u", op_type="NonExistentUnknownOp123")}),
    strict_unknown_ops=True,
  )
  assert isinstance(strict_err, Err)
  assert isinstance(strict_err.error, SchemaValidationError)

  acyclic_ok = lift_acyclic_sorted(schema_ok.value)
  assert isinstance(acyclic_ok, Ok)
  assert [n.id for n in acyclic_ok.value.ordered_nodes] == ["x", "h", "y"]

  cyc = LogicalGraph(
    nodes={
      "a": LogicalNode(id="a", op_type="Relu", inputs=["b"]),
      "b": LogicalNode(id="b", op_type="Relu", inputs=["a"]),
    }
  )
  cyc_schema = ProvenGraph[SchemaValidPhase](graph=cyc, ordered_nodes=tuple(cyc.nodes.values()))
  acyclic_err = lift_acyclic_sorted(cyc_schema)
  assert isinstance(acyclic_err, Err)
  assert isinstance(acyclic_err.error, TopologicalSortError)

  shard_ok = lift_sharding_valid(acyclic_ok.value)
  assert isinstance(shard_ok, Ok)

  bad_shard_graph = LogicalGraph(
    nodes={
      "a": LogicalNode(id="a", op_type="Input", sharding=PartitionSpec(axes=("tp",))),
      "add_ab": LogicalNode(id="add_ab", op_type="Add", inputs=["a"], sharding=PartitionSpec(axes=("dp",))),
    },
    mesh=LogicalMesh(shape={"tp": 2, "dp": 2}),
  )
  bad_shard_proven = coerce_to_acyclic_proven(bad_shard_graph)
  shard_err = lift_sharding_valid(bad_shard_proven)
  assert isinstance(shard_err, Err)
  assert isinstance(shard_err.error, ShardingError)

  sem = SemanticsManager()
  grounded_onnx = coerce_to_acyclic_proven(
    LogicalGraph(
      nodes={
        "x": LogicalNode(id="x", op_type="Input"),
        "r": LogicalNode(id="r", op_type="Relu", inputs=["x"]),
        "y": LogicalNode(id="y", op_type="Output", inputs=["r"]),
      }
    )
  )
  ground_ok = lift_snapshot_grounded(grounded_onnx, semantics=sem, require_catalog_membership=True)
  assert isinstance(ground_ok, Ok)

  ungrounded_dag = coerce_to_acyclic_proven(
    LogicalGraph(nodes={"u": LogicalNode(id="u", op_type="TotallyUnknownCatalogOp999")})
  )
  ground_missing = lift_snapshot_grounded(ungrounded_dag, semantics=sem, require_catalog_membership=True)
  assert isinstance(ground_missing, Err)
  assert "TotallyUnknownCatalogOp999" in ground_missing.error.ungrounded_ops

  ground_snap_err = lift_snapshot_grounded(ungrounded_dag, require_catalog_membership=False)
  assert isinstance(ground_snap_err, Err)
  assert len(ground_snap_err.error.diagnostics) >= 1


def test_coerce_to_acyclic_proven_edge_cases() -> None:
  """Verify `coerce_to_acyclic_proven` handles schema fallback and strict cycle rejection."""
  cyc = LogicalGraph(
    nodes={
      "a": LogicalNode(id="a", op_type="Relu", inputs=["b"]),
      "b": LogicalNode(id="b", op_type="Relu", inputs=["a"]),
    }
  )
  with pytest.raises(TopologicalSortError):
    coerce_to_acyclic_proven(cyc, allow_cycle_fallback=False)

  diag = ValidationError(node_id="x", attribute="op_type", message="schema err", level=ValidationLevel.ERROR)
  dag = LogicalGraph(nodes={"x": LogicalNode(id="x", op_type="Input")})
  with patch(
    "ml_switcheroo.core.compiler.backend.lift_schema_valid",
    return_value=Err(SchemaValidationError((diag,))),
  ):
    coerced = coerce_to_acyclic_proven(dag)
    assert len(coerced.ordered_nodes) == 1


def test_frontends_lift_to_proven_graph() -> None:
  """Verify `lift_to_proven_graph` across Python, IR, Semantic, RDNA, SASS, MLIR, and StableHLO frontends."""
  # 1. PythonFrontend
  assert isinstance(PythonFrontend("   ").lift_to_proven_graph(), Ok)
  py_ok = PythonFrontend("import torch; x = 1").lift_to_proven_graph()
  assert isinstance(py_ok, Ok)
  py_syntax_err = PythonFrontend("def broken(:").lift_to_proven_graph()
  assert isinstance(py_syntax_err, Err)
  assert isinstance(py_syntax_err.error, FrontendError)

  diag = ValidationError(node_id="x", attribute="op_type", message="bad schema", level=ValidationLevel.ERROR)
  with patch(
    "ml_switcheroo.core.compiler.frontends.python.lift_schema_valid",
    return_value=Err(SchemaValidationError((diag,))),
  ):
    py_schema_err = PythonFrontend("x = 1").lift_to_proven_graph()
    assert isinstance(py_schema_err, Err)

  # 2. IrFrontend
  ir_ok = IrFrontend('{"name": "G", "nodes": [{"id": "x", "op_type": "Input"}], "edges": []}').lift_to_proven_graph()
  assert isinstance(ir_ok, Ok)
  ir_bad = IrFrontend("{not valid json").lift_to_proven_graph()
  assert isinstance(ir_bad, Err)
  with patch(
    "ml_switcheroo.core.compiler.frontends.ir.lift_schema_valid",
    return_value=Err(SchemaValidationError((diag,))),
  ):
    ir_schema_err = IrFrontend("{}").lift_to_proven_graph()
    assert isinstance(ir_schema_err, Err)

  # 3. SemanticCommentParser / SemanticParser
  assert SemanticParser is SemanticCommentParser
  sp = SemanticParser()
  sem_ok = sp.lift_to_proven_graph(
    [
      "   ",
      "Input x -> v0",
      "BEGIN Relu (r1)",
      "END Relu (r1)",
      "Unmapped Op: CustomFoo (u1)",
      "Return: v1",
    ],
    graph_name="SemG",
  )
  assert isinstance(sem_ok, Ok)
  assert set(sem_ok.value.graph.nodes.keys()) == {"x", "r1", "u1", "output"}

  sem_ret_only = sp.lift_to_proven_graph(["BEGIN Relu (b0)", "END Relu (b0)"], graph_name="NoPrev")
  assert isinstance(sem_ret_only, Ok)
  sem_ret_first = sp.lift_to_proven_graph(["Return: v0", "Unmapped Op: Foo (u0)"])
  assert isinstance(sem_ret_first, Ok)
  sem_self_loop_guard = sp.lift_to_proven_graph(
    [
      "Input b1 -> v0",
      "BEGIN Relu (b1)",
      "END Relu (b1)",
      "Unmapped Op: Foo (b1)",
    ]
  )
  assert isinstance(sem_self_loop_guard, Ok)

  assert isinstance(sp.lift_to_proven_graph(["NOT A MARKER"]), Err)
  assert isinstance(sp.lift_to_proven_graph(["BEGIN Relu (a)", "END Relu (b)"]), Err)
  assert isinstance(sp.lift_to_proven_graph(["BEGIN Relu (a)"]), Err)
  with patch(
    "ml_switcheroo.core.compiler.frontends.semantic_parser.lift_schema_valid",
    return_value=Err(SchemaValidationError((diag,))),
  ):
    assert isinstance(sp.lift_to_proven_graph(["Input x -> v0"]), Err)

  # 4. RdnaFrontend & lift_isa_pair
  rdna_src = """
; Input x -> v0
v_add_f32 v1, v0, v0
; Return: v1
"""
  rdna_fe = RdnaFrontend(rdna_src)
  assert isinstance(rdna_fe.lift_to_proven_graph(), Ok)
  assert isinstance(lift_isa_pair((RdnaParser, RdnaLifter), rdna_src), LogicalGraph)
  with patch.object(RdnaFrontend, "parse_to_graph", side_effect=ValueError("bad rdna")):
    assert isinstance(rdna_fe.lift_to_proven_graph(), Err)
  with patch(
    "ml_switcheroo.core.compiler.frontends.rdna.lifter.lift_schema_valid",
    return_value=Err(SchemaValidationError((diag,))),
  ):
    assert isinstance(rdna_fe.lift_to_proven_graph(), Err)

  # 5. SassFrontend
  sass_src = """
// Input x -> R0
FADD R1, R0, R0;
// Return: R1
"""
  sass_fe = SassFrontend(sass_src)
  assert isinstance(sass_fe.lift_to_proven_graph(), Ok)
  assert isinstance(lift_isa_pair((NvidiaSassParser, NvidiaSassLifter), sass_src), LogicalGraph)
  with patch.object(SassFrontend, "parse_to_graph", side_effect=ValueError("bad sass")):
    assert isinstance(sass_fe.lift_to_proven_graph(), Err)
  with patch(
    "ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter.lift_schema_valid",
    return_value=Err(SchemaValidationError((diag,))),
  ):
    assert isinstance(sass_fe.lift_to_proven_graph(), Err)

  # 6. MlirParser & StableHloParser
  mlir_ok = MlirParser("").lift_to_proven_graph()
  assert isinstance(mlir_ok, Ok)
  mlir_err = MlirParser("@@@ invalid mlir @@@").lift_to_proven_graph()
  assert isinstance(mlir_err, Err)
  shlo_ok = StableHloParser("").lift_to_proven_graph()
  assert isinstance(shlo_ok, Ok)


def test_python_snippet_and_ir_backend_proven_helpers() -> None:
  """Verify `PythonSnippetEmitter.emit_proven_statements` and `IrBackend` proven serializers."""
  g = LogicalGraph(
    name="SnippetG",
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "r": LogicalNode(id="r", op_type="func_relu", inputs=["x"]),
      "out": LogicalNode(id="out", op_type="Output", inputs=["r"]),
    },
    edges=[LogicalEdge("x", "r"), LogicalEdge("r", "out")],
  )
  proven = coerce_to_acyclic_proven(g)
  emitter = PythonSnippetEmitter(framework="torch")
  stmts = emitter.emit_proven_statements(proven)
  assert len(stmts) == 1

  ir_backend = IrBackend()
  json_str = ir_backend.compile_to_json(proven)
  assert '"SnippetG"' in json_str
  py_str = ir_backend.compile_to_python(proven)
  assert "build_graph" in py_str
