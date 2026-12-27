"""Test suite for the WASM Compiler Backend."""

from __future__ import annotations

from ml_switcheroo.core.compiler.backends.wasm_backend import WasmBackend
from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.semantics.manager import SemanticsManager


def test_wasm_backend_compile() -> None:
  """Verify WasmBackend compiles arithmetic and output nodes to valid WAT text."""
  nodes = {
    "in1": LogicalNode(id="in1", op_type="Input"),
    "in2": LogicalNode(id="in2", op_type="Input"),
    "add1": LogicalNode(id="add1", op_type="Add"),
    "mul1": LogicalNode(id="mul1", op_type="Mul"),
    "out1": LogicalNode(id="out1", op_type="Output"),
  }
  edges = [
    LogicalEdge(source="in1", target="add1"),
    LogicalEdge(source="in2", target="add1"),
    LogicalEdge(source="add1", target="mul1"),
    LogicalEdge(source="in1", target="mul1"),
    LogicalEdge(source="mul1", target="out1"),
  ]
  graph = LogicalGraph(name="test_graph", nodes=nodes, edges=edges)

  sem = SemanticsManager.empty()
  backend = WasmBackend(semantics=sem)
  assert backend.semantics is sem
  wat = backend.compile(graph)

  assert "(module" in wat
  assert '(func $test_graph (export "test_graph")' in wat
  assert "(param $arg0 f32) (param $arg1 f32)" in wat
  assert "(result f32)" in wat
  assert "(local $add1 f32)" in wat
  assert "local.get $arg0" in wat
  assert "local.get $arg1" in wat
  assert "f32.add" in wat
  assert "local.set $add1" in wat
  assert "local.get $add1" in wat
  assert "f32.mul" in wat
  assert "local.set $mul1" in wat
  assert "local.get $mul1" in wat


def test_wasm_backend_sub_and_custom() -> None:
  """Verify WasmBackend emits f32.sub and structured WAT escape-hatch comments on unmapped ops."""
  nodes = {
    "n1": LogicalNode(id="n1", op_type="Sub"),
    "n2": LogicalNode(id="n2", op_type="MyCustomOp"),
  }
  edges = [LogicalEdge(source="n1", target="n2")]
  graph = LogicalGraph(nodes=nodes, edges=edges)

  backend = WasmBackend()
  wat = backend.compile(graph)

  assert "f32.sub" in wat
  assert ";; <SWITCHEROO_FAILED_TO_TRANS>" in wat
  assert "MyCustomOp" in wat
  assert "unreachable" in wat
  assert "call $MyCustomOp" not in wat
  assert "(func $Model" in wat


def test_wasm_backend_compile_no_output() -> None:
  """Verify WasmBackend omits (result f32) when no Output node is present."""
  nodes = {
    "in1": LogicalNode(id="in1", op_type="Input"),
    "add1": LogicalNode(id="add1", op_type="Add"),
  }
  edges = [LogicalEdge(source="in1", target="add1")]
  graph = LogicalGraph(name="main", nodes=nodes, edges=edges)
  backend = WasmBackend()
  code = backend.compile(graph)

  assert "(func $main" in code
  assert "(result f32)" not in code


def test_wasm_backend_output_no_incoming() -> None:
  """Verify WasmBackend handles an Output node with no incoming edges and empty graph name."""
  nodes = {"out1": LogicalNode(id="out1", op_type="Output")}
  graph = LogicalGraph(name="", nodes=nodes)
  backend = WasmBackend()
  wat = backend.compile(graph)
  assert '(func $main (export "main")' in wat
  assert "(result f32)" in wat


def test_wasm_backend_incoming_not_found() -> None:
  """Verify WasmBackend emits local.get fallback for unresolved incoming edge sources."""
  nodes = {"n1": LogicalNode(id="n1", op_type="Add")}
  edges = [LogicalEdge(source="missing", target="n1")]
  graph = LogicalGraph(nodes=nodes, edges=edges)
  backend = WasmBackend()
  wat = backend.compile(graph)
  assert "local.get $missing" in wat
