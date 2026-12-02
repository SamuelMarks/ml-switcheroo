"""Property-based catamorphism roundtrip and compiler pass idempotence law tests."""

from __future__ import annotations

from hypothesis import given, settings
from ml_switcheroo_ir import (
  CSE_PASS,
  DCE_PASS,
  SHAPE_CONSTANT_PROP_PASS,
  AcyclicSortedPhase,
  LogicalGraph,
  Ok,
  ProvenGraph,
  compose_passes,
  fixpoint_graph_pass,
)

from ml_switcheroo.core.compiler.backends.ir import IrBackend
from ml_switcheroo.core.compiler.frontends.ir import IrFrontend
from ml_switcheroo.core.compiler.ir import clone_logical_graph
from ml_switcheroo.core.mlir.types import MLIRType, parse_mlir_type, render_mlir_type
from ml_switcheroo.testing.fuzzer.type_parser import (
  ParsedTypeExpr,
  parse_type_annotation,
  render_parsed_type,
)
from tests.laws.strategies import mlir_types, parsed_type_exprs, proven_acyclic_graphs


def test_mlir_type_catamorphism_parse_pretty_roundtrip() -> None:
  """Verify `parse_mlir_type(render_mlir_type(x)) == Ok(x)` across generated `MLIRType` trees."""

  def _impl(mlir_t: MLIRType) -> None:
    """Verify `parse_mlir_type(render_mlir_type(x)) == Ok(x)` across generated `MLIRType` trees.

    Args:
        mlir_t: Generated `MLIRType`.
    """
    rendered = render_mlir_type(mlir_t)
    assert mlir_t.to_string() == rendered
    parsed = parse_mlir_type(rendered)
    assert parsed == Ok(mlir_t)

  (settings(max_examples=25, deadline=None))((given(mlir_t=mlir_types()))(_impl))()


def test_type_annotation_parser_pretty_roundtrip() -> None:
  """Verify `parse_type_annotation(render_parsed_type(x)) == x` across `ParsedTypeExpr` trees."""

  def _impl(type_expr: ParsedTypeExpr) -> None:
    """Verify `parse_type_annotation(render_parsed_type(x)) == x` across `ParsedTypeExpr` trees.

    Args:
        type_expr: Generated `ParsedTypeExpr`.
    """
    rendered = render_parsed_type(type_expr)
    reparsed = parse_type_annotation(rendered)
    assert reparsed == type_expr
    assert render_parsed_type(reparsed) == rendered

  (settings(max_examples=25, deadline=None))((given(type_expr=parsed_type_exprs()))(_impl))()


def test_ir_backend_frontend_json_roundtrip() -> None:
  """Verify `IrFrontend(IrBackend().compile_proven(g)).lift_to_graph()` preserves graph structure."""

  def _impl(proven: ProvenGraph[AcyclicSortedPhase]) -> None:
    """Verify `IrFrontend(IrBackend().compile_proven(g)).lift_to_graph()` preserves graph structure.

    Args:
        proven: Generated `ProvenGraph[AcyclicSortedPhase]`.
    """
    backend = IrBackend(format="json")
    serialized = backend.compile_proven(proven)
    lifted = IrFrontend(serialized).lift_to_proven_graph()
    assert isinstance(lifted, Ok)
    roundtripped: LogicalGraph = lifted.value.graph

    assert set(roundtripped.nodes.keys()) == set(proven.graph.nodes.keys())
    for nid, orig_node in proven.graph.nodes.items():
      rt_node = roundtripped.nodes[nid]
      assert rt_node.op_type == orig_node.op_type
      assert rt_node.attributes == orig_node.attributes
      assert rt_node.sharding == orig_node.sharding
    orig_edges = {(e.source, e.target) for e in proven.graph.edges}
    rt_edges = {(e.source, e.target) for e in roundtripped.edges}
    assert rt_edges == orig_edges

  (settings(max_examples=25, deadline=None))((given(proven=proven_acyclic_graphs()))(_impl))()


def test_graph_pass_idempotence_laws() -> None:
  """Verify idempotence `f(f(g)) == f(g)` for canonicalization, `DCE_PASS`, `CSE_PASS`, and `fixpoint_graph_pass`."""

  def _impl(proven: ProvenGraph[AcyclicSortedPhase]) -> None:
    """Verify idempotence `f(f(g)) == f(g)` for canonicalization, `DCE_PASS`, `CSE_PASS`, and `fixpoint_graph_pass`.

    Args:
        proven: Generated `ProvenGraph[AcyclicSortedPhase]`.
    """
    pipeline_pass = fixpoint_graph_pass(
      compose_passes(SHAPE_CONSTANT_PROP_PASS, CSE_PASS, DCE_PASS),
      max_iterations=6,
    )
    for pass_witness in (SHAPE_CONSTANT_PROP_PASS, DCE_PASS, CSE_PASS, pipeline_pass):
      once = pass_witness.apply(clone_logical_graph(proven.graph))
      twice = pass_witness.apply(clone_logical_graph(once))
      assert once == twice

  (settings(max_examples=25, deadline=None))((given(proven=proven_acyclic_graphs()))(_impl))()
