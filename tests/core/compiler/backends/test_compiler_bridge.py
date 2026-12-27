"""Unit tests for `src/ml_switcheroo/core/compiler/backends/compiler_bridge.py`."""

from __future__ import annotations

import types
from unittest import mock

import pytest
from ml_switcheroo_ir import DType, LogicalGraph, LogicalNode

from ml_switcheroo.core.compiler.backends.compiler_bridge import (
  BRIDGED_COMPILER_TARGETS,
  CompilerGraphBackendAdapter,
  compile_logical_graph_with_backend,
  resolve_compiler_registry_key,
)
from ml_switcheroo.core.compiler.registry import get_backend_class, instantiate_backend, is_isa_target


def _sample_graph() -> LogicalGraph:
  """Create a minimal `LogicalGraph` for backend compilation tests.

  Returns:
      Populated `LogicalGraph`.
  """
  g = LogicalGraph(name="BridgeNet")
  g.nodes["x"] = LogicalNode(id="x", op_type="Input", shape_metadata=(2, 4), dtype=DType.float32)
  g.nodes["y"] = LogicalNode(id="y", op_type="Relu", shape_metadata=(2, 4), dtype=DType.float32)
  g.add_edge("x", "y")
  g.inputs = ["x"]
  g.outputs = ["y"]
  return g


def test_resolve_compiler_registry_key() -> None:
  """Verify alias resolution for webgpu, wasm_simd, webgl, onnx, and direct targets."""
  assert resolve_compiler_registry_key("webgpu") == "webgpu"
  assert resolve_compiler_registry_key("AUTO") == "webgpu"
  assert resolve_compiler_registry_key("pyodide") == "webgpu"
  assert resolve_compiler_registry_key("wasm_simd") == "edge_wasm_simd"
  assert resolve_compiler_registry_key("wasm") == "edge_wasm_simd"
  assert resolve_compiler_registry_key("webgl") == "edge_webgl"
  assert resolve_compiler_registry_key("onnx") == "edge_onnx"
  assert resolve_compiler_registry_key("cuda") == "cuda"


def test_compile_logical_graph_with_backend_live_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify compile_logical_graph_with_backend across live BackendRegistry and fallbacks.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  g = _sample_graph()
  stub_reg_mod = types.ModuleType("ml_switcheroo_compiler.backends.registry")

  class _StubGen:
    """Stub backend code generator."""

    def __init__(self, graph: LogicalGraph) -> None:
      """Initialize stub generator.

      Args:
          graph: Target graph.
      """
      self.graph = graph

    def generate(self) -> str:
      """Return stub kernel string.

      Returns:
          Kernel string.
      """
      return f"// compiled {self.graph.name}"

  class _StubBackendRegistry:
    """Stub BackendRegistry class."""

    @staticmethod
    def get(key: str) -> type[_StubGen]:
      """Return stub generator class for key.

      Args:
          key: Registry key.

      Returns:
          Stub generator class.
      """
      return _StubGen

  from ml_switcheroo.core.compiler.backend import coerce_to_acyclic_proven

  _ = coerce_to_acyclic_proven(g)
  monkeypatch.setattr(stub_reg_mod, "BackendRegistry", _StubBackendRegistry, raising=False)
  with mock.patch(
    "ml_switcheroo.core.compiler.backends.compiler_bridge.importlib.import_module", return_value=stub_reg_mod
  ):
    for target in ("webgpu", "wasm_simd", "webgl", "cuda", "metal", "rocm", "llvm_cpp", "pure_python"):
      code = compile_logical_graph_with_backend(g, target=target)
      assert isinstance(code, str)
      assert len(code) > 0

  # Test escape-hatch emission when BackendRegistry import fails
  with mock.patch(
    "ml_switcheroo.core.compiler.backends.compiler_bridge.importlib.import_module",
    side_effect=ImportError("no compiler"),
  ):
    wasm_fallback = compile_logical_graph_with_backend(g, target="wasm_simd")
    assert ";; <SWITCHEROO_FAILED_TO_TRANS>" in wasm_fallback
    assert "no compiler" in wasm_fallback

    wgsl_fallback = compile_logical_graph_with_backend(g, target="webgpu")
    assert "// <SWITCHEROO_FAILED_TO_TRANS>" in wgsl_fallback
    assert "no compiler" in wgsl_fallback

    py_fallback = compile_logical_graph_with_backend(g, target="pure_python")
    assert "# <SWITCHEROO_FAILED_TO_TRANS>" in py_fallback
    assert "no compiler" in py_fallback


def test_compiler_graph_backend_adapter_and_registry() -> None:
  """Verify CompilerGraphBackendAdapter registration and instantiation via compiler registry."""
  g = _sample_graph()
  for tgt in BRIDGED_COMPILER_TARGETS:
    cls = get_backend_class(tgt)
    assert cls is CompilerGraphBackendAdapter
    assert is_isa_target(tgt) is True
    inst = instantiate_backend(cls, target=tgt)
    assert isinstance(inst, CompilerGraphBackendAdapter)
    assert inst.target == tgt

  adapter = CompilerGraphBackendAdapter(target="webgpu")
  compiled = adapter.compile(g)
  assert isinstance(compiled, str)
  assert len(compiled) > 0

  import types
  from unittest.mock import patch

  from ml_switcheroo.core.compiler.backends import compiler_bridge as cb_mod

  with patch(
    "ml_switcheroo.core.compiler.backends.compiler_bridge.importlib.import_module",
    return_value=types.ModuleType("empty_errors"),
  ):
    assert ImportError in cb_mod._recoverable_compiler_exceptions()

  class _StubCompilerError(RuntimeError):
    """Stub CompilerError class."""

  err_mod_with_cls = types.ModuleType("ml_switcheroo_compiler.core.errors")
  with (
    patch.object(err_mod_with_cls, "CompilerError", _StubCompilerError, create=True),
    patch(
      "ml_switcheroo.core.compiler.backends.compiler_bridge.importlib.import_module",
      return_value=err_mod_with_cls,
    ),
  ):
    rec = cb_mod._recoverable_compiler_exceptions()
    assert _StubCompilerError in rec
