"""Exhaustive unit tests for Phase 4.2 cumulative `ProvenGraph[Phase]` pipeline, frontends, and emitter witnesses."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from ml_ecosystem_snapshots import (
  prove_envelope_valid,
  upgrade_to_hydrated,
)
from ml_switcheroo_ir import (
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  AcyclicSortedPhase,
  Err,
  FullyVerifiedPhase,
  GraphCycleDiagnosticError,
  GroundingAuditBatchError,
  GroundingDiagnostic,
  Invalid,
  LogicalEdge,
  LogicalGraph,
  LogicalMesh,
  LogicalNode,
  NonEmpty,
  Ok,
  PartitionSpec,
  ProvenGraph,
  SchemaValidationBatchError,
  SchemaValidPhase,
  ShardingValidationBatchError,
  Valid,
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
  lift_acyclic_sorted,
  lift_grounded,
  lift_schema_valid,
  lift_sharding_valid,
  prove_complete_pipeline,
  prove_graph_acyclic,
  validate_graph_grounding,
  validate_graph_schema,
  validate_graph_sharding,
)
from ml_switcheroo.core.compiler.registry import lift_isa_pair
from ml_switcheroo.core.mlir.parser import MlirParser
from ml_switcheroo.core.mlir.stablehlo_parser import StableHloParser
from ml_switcheroo.exceptions import FrontendError, TopologicalSortError
from ml_switcheroo.semantics.manager import SemanticsManager


def test_cumulative_proven_pipeline_and_nonempty_validations() -> None:
  """Verify cumulative `AcyclicSortedPhase -> AcyclicAndSchemaPhase -> AcyclicSchemaShardingPhase -> FullyVerifiedPhase`."""
  sub_custom = LogicalGraph(
    name="CustomSub",
    nodes={
      "c1": LogicalNode(id="c1", op_type="CustomDomainOp", domain="ml.switcheroo.custom"),
      "c2": LogicalNode(id="c2", op_type="CustomOnnxOp"),
    },
  )
  dag = LogicalGraph(
    name="Outer",
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "h": LogicalNode(
        id="h",
        op_type="Relu",
        inputs=["x"],
        subgraphs={"body": sub_custom},
        sharding=PartitionSpec(axes=("tp",)),
      ),
      "asm0": LogicalNode(id="asm0", op_type="asm.nop", inputs=["h"]),
      "y": LogicalNode(id="y", op_type="Output", inputs=["asm0"]),
    },
    mesh=LogicalMesh(shape={"tp": 2}),
  )

  acyclic_res = prove_graph_acyclic(dag)
  assert isinstance(acyclic_res, Ok)
  p_acyclic: ProvenGraph[AcyclicSortedPhase] = acyclic_res.value
  assert [n.id for n in p_acyclic.ordered_nodes] == ["x", "h", "asm0", "y"]

  schema_val = validate_graph_schema(p_acyclic)
  assert isinstance(schema_val, Valid)
  p_schema: ProvenGraph[AcyclicAndSchemaPhase] = schema_val.value

  shard_val = validate_graph_sharding(p_schema)
  assert isinstance(shard_val, Valid)
  p_shard: ProvenGraph[AcyclicSchemaShardingPhase] = shard_val.value

  sem = SemanticsManager()
  manifest = {
    "Input": {"name": "Input"},
    "Relu": {"name": "Relu"},
    "asm.nop": {"name": "asm.nop"},
    "Output": {"name": "Output"},
    "CustomDomainOp": {"name": "CustomDomainOp"},
    "CustomOnnxOp": {"name": "CustomOnnxOp"},
  }
  ground_val = validate_graph_grounding(
    p_shard,
    snapshots=manifest,
    semantics=sem,
    target_framework="torch",
  )
  assert isinstance(ground_val, Valid)
  p_full: ProvenGraph[FullyVerifiedPhase] = ground_val.value
  assert len(p_full.ordered_node_ids) == 4

  # Test Certified ProvenSnapshot grounding (both Valid and Invalid)
  from pydantic import JsonValue

  raw_env: dict[str, JsonValue] = {
    "target": "torch",
    "version": "2.5.0",
    "categories": {
      "ops": [
        {"name": "Relu", "api_path": "torch.nn.functional.relu", "domain_type": "python_callable", "params": []},
      ]
    },
  }
  env_val = prove_envelope_valid(raw_env)
  assert isinstance(env_val, Valid)
  cert_snap = upgrade_to_hydrated(env_val.value)
  assert isinstance(cert_snap, Valid)
  simple_dag = LogicalGraph(nodes={"x": LogicalNode(id="x", op_type="Input")})
  a_simple = prove_graph_acyclic(simple_dag)
  assert isinstance(a_simple, Ok)
  s_simple = validate_graph_schema(a_simple.value)
  assert isinstance(s_simple, Valid)
  sh_simple = validate_graph_sharding(s_simple.value)
  assert isinstance(sh_simple, Valid)
  snap_ground_ok = validate_graph_grounding(sh_simple.value, snapshots=cert_snap.value)
  assert isinstance(snap_ground_ok, Valid)

  bad_op_dag = LogicalGraph(nodes={"u": LogicalNode(id="u", op_type="MissingSnapOp999")})
  a_bad = prove_graph_acyclic(bad_op_dag)
  assert isinstance(a_bad, Ok)
  s_bad = validate_graph_schema(a_bad.value)
  assert isinstance(s_bad, Valid)
  sh_bad = validate_graph_sharding(s_bad.value)
  assert isinstance(sh_bad, Valid)
  snap_ground_err = validate_graph_grounding(
    sh_bad.value,
    snapshots=cert_snap.value,
    semantics=sem,
    target_framework="torch",
  )
  assert isinstance(snap_ground_err, Invalid)
  assert len(snap_ground_err.errors) >= 1

  # Complete pipeline delegation & custom branches
  onnx_relu_dag = LogicalGraph(nodes={"r": LogicalNode(id="r", op_type="Relu")})
  full_direct = prove_complete_pipeline(onnx_relu_dag)
  assert isinstance(full_direct, Ok)

  full_custom_ok = prove_complete_pipeline(
    simple_dag,
    snapshots=cert_snap.value,
    semantics=sem,
    target_framework="torch",
  )
  assert isinstance(full_custom_ok, Ok)

  full_custom_ground_err = prove_complete_pipeline(
    bad_op_dag,
    snapshots=cert_snap.value,
    semantics=sem,
    target_framework="torch",
  )
  assert isinstance(full_custom_ground_err, Err)
  assert isinstance(full_custom_ground_err.error, GroundingAuditBatchError)

  full_custom_schema_err = prove_complete_pipeline(
    bad_op_dag,
    snapshots=cert_snap.value,
    strict_unknown_ops=True,
  )
  assert isinstance(full_custom_schema_err, Err)
  assert isinstance(full_custom_schema_err.error, SchemaValidationBatchError)

  bad_shard_dag = LogicalGraph(
    nodes={
      "a": LogicalNode(id="a", op_type="Input", sharding=PartitionSpec(axes=("tp",))),
      "add_ab": LogicalNode(id="add_ab", op_type="Add", inputs=["a", "a"], sharding=PartitionSpec(axes=("dp",))),
    },
    mesh=LogicalMesh(shape={"tp": 2, "dp": 2}),
  )
  full_custom_shard_err = prove_complete_pipeline(bad_shard_dag, snapshots=cert_snap.value)
  assert isinstance(full_custom_shard_err, Err)
  assert isinstance(full_custom_shard_err.error, ShardingValidationBatchError)

  cyc = LogicalGraph(
    nodes={
      "a": LogicalNode(id="a", op_type="Relu", inputs=["b"]),
      "b": LogicalNode(id="b", op_type="Relu", inputs=["a"]),
    }
  )
  full_custom_cyc_err = prove_complete_pipeline(cyc, snapshots=cert_snap.value)
  assert isinstance(full_custom_cyc_err, Err)
  assert isinstance(full_custom_cyc_err.error, GraphCycleDiagnosticError)


def test_lift_helpers_ok_and_err_branches() -> None:
  """Verify `lift_schema_valid`, `lift_acyclic_sorted`, `lift_sharding_valid`, and `lift_grounded`."""
  dag = LogicalGraph(
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "r": LogicalNode(id="r", op_type="Relu", inputs=["x"]),
    }
  )
  s_ok = lift_schema_valid(dag)
  assert isinstance(s_ok, Ok)

  s_err = lift_schema_valid(
    LogicalGraph(nodes={"u": LogicalNode(id="u", op_type="UnknownOpXYZ")}),
    strict_unknown_ops=True,
  )
  assert isinstance(s_err, Err)
  assert isinstance(s_err.error, SchemaValidationBatchError)

  a_ok = lift_acyclic_sorted(s_ok.value)
  assert isinstance(a_ok, Ok)
  assert isinstance(lift_acyclic_sorted(dag), Ok)

  cyc = LogicalGraph(
    nodes={
      "a": LogicalNode(id="a", op_type="Relu", inputs=["b"]),
      "b": LogicalNode(id="b", op_type="Relu", inputs=["a"]),
    }
  )
  cyc_schema = ProvenGraph[SchemaValidPhase].mint(cyc, ordered_nodes=tuple(cyc.nodes.values()))
  a_err = lift_acyclic_sorted(cyc_schema)
  assert isinstance(a_err, Err)
  assert isinstance(a_err.error, GraphCycleDiagnosticError)

  sh_ok = lift_sharding_valid(a_ok.value)
  assert isinstance(sh_ok, Ok)

  bad_sh_dag = LogicalGraph(
    nodes={
      "a": LogicalNode(id="a", op_type="Input", sharding=PartitionSpec(axes=("tp",))),
      "add_ab": LogicalNode(id="add_ab", op_type="Add", inputs=["a"], sharding=PartitionSpec(axes=("dp",))),
    },
    mesh=LogicalMesh(shape={"tp": 2, "dp": 2}),
  )
  bad_sh_acyclic = coerce_to_acyclic_proven(bad_sh_dag)
  sh_err = lift_sharding_valid(bad_sh_acyclic)
  assert isinstance(sh_err, Err)
  assert isinstance(sh_err.error, ShardingValidationBatchError)

  s_cum = validate_graph_schema(a_ok.value)
  assert isinstance(s_cum, Valid)
  sh_cum = validate_graph_sharding(s_cum.value)
  assert isinstance(sh_cum, Valid)
  p_sh_cum = sh_cum.value
  gr_ok = lift_grounded(p_sh_cum, snapshots={"Input": {"name": "Input"}, "Relu": {"name": "Relu"}})
  assert isinstance(gr_ok, Ok)
  gr_err = lift_grounded(p_sh_cum, snapshots={"Input": {"name": "Input"}})
  assert isinstance(gr_err, Err)
  assert isinstance(gr_err.error, GroundingAuditBatchError)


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
  batch_err = SchemaValidationBatchError(diagnostics=NonEmpty(head=diag))
  dag = LogicalGraph(nodes={"x": LogicalNode(id="x", op_type="Input")})
  with patch(
    "ml_switcheroo.core.compiler.backend.lift_schema_valid",
    return_value=Err(batch_err),
  ):
    coerced = coerce_to_acyclic_proven(dag)
    assert len(coerced.ordered_nodes) == 1
    assert coerce_to_acyclic_proven(coerced) is coerced


def test_frontends_lift_to_proven_graph() -> None:
  """Verify `lift_to_proven_graph` across Python, IR, Semantic, RDNA, SASS, MLIR, and StableHLO frontends."""
  diag = ValidationError(node_id="x", attribute="op_type", message="bad schema", level=ValidationLevel.ERROR)
  batch_err = SchemaValidationBatchError(diagnostics=NonEmpty(head=diag))
  _ = GroundingDiagnostic(field="x", message="unused")

  assert isinstance(PythonFrontend("   ").lift_to_proven_graph(), Ok)
  py_ok = PythonFrontend("import torch; x = 1").lift_to_proven_graph()
  assert isinstance(py_ok, Ok)
  py_syntax_err = PythonFrontend("def broken(:").lift_to_proven_graph()
  assert isinstance(py_syntax_err, Err)
  assert isinstance(py_syntax_err.error, FrontendError)

  with patch(
    "ml_switcheroo.core.compiler.frontends.python.lift_schema_valid",
    return_value=Err(batch_err),
  ):
    py_schema_err = PythonFrontend("x = 1").lift_to_proven_graph()
    assert isinstance(py_schema_err, Err)
    assert py_schema_err.error.domain_error is not None

  ir_ok = IrFrontend('{"name": "G", "nodes": [{"id": "x", "op_type": "Input"}], "edges": []}').lift_to_proven_graph()
  assert isinstance(ir_ok, Ok)
  ir_bad = IrFrontend("{not valid json").lift_to_proven_graph()
  assert isinstance(ir_bad, Err)
  with patch(
    "ml_switcheroo.core.compiler.frontends.ir.lift_schema_valid",
    return_value=Err(batch_err),
  ):
    ir_schema_err = IrFrontend("{}").lift_to_proven_graph()
    assert isinstance(ir_schema_err, Err)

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

  assert isinstance(sp.lift_to_proven_graph(["BEGIN Relu (b0)", "END Relu (b0)"], graph_name="NoPrev"), Ok)
  assert isinstance(sp.lift_to_proven_graph(["Return: v0", "Unmapped Op: Foo (u0)"]), Ok)
  assert isinstance(
    sp.lift_to_proven_graph(["Input b1 -> v0", "BEGIN Relu (b1)", "END Relu (b1)", "Unmapped Op: Foo (b1)"]),
    Ok,
  )
  assert isinstance(sp.lift_to_proven_graph(["NOT A MARKER"]), Err)
  assert isinstance(sp.lift_to_proven_graph(["BEGIN Relu (a)", "END Relu (b)"]), Err)
  assert isinstance(sp.lift_to_proven_graph(["BEGIN Relu (a)"]), Err)
  with patch(
    "ml_switcheroo.core.compiler.frontends.semantic_parser.lift_schema_valid",
    return_value=Err(batch_err),
  ):
    assert isinstance(sp.lift_to_proven_graph(["Input x -> v0"]), Err)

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
    return_value=Err(batch_err),
  ):
    assert isinstance(rdna_fe.lift_to_proven_graph(), Err)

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
    return_value=Err(batch_err),
  ):
    assert isinstance(sass_fe.lift_to_proven_graph(), Err)

  assert isinstance(MlirParser("").lift_to_proven_graph(), Ok)
  assert isinstance(MlirParser("@@@ invalid mlir @@@").lift_to_proven_graph(), Err)
  assert isinstance(StableHloParser("").lift_to_proven_graph(), Ok)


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
