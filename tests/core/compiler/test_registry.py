"""Unit tests for compiler backend/frontend registry witnesses (`ml_switcheroo.core.compiler.registry`)."""

import pytest
from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.core.compiler import registry as reg_mod
from ml_switcheroo.core.compiler.backends.python import PythonBackend
from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.core.compiler.registry import (
  BackendWitness,
  CallableFrontendWitness,
  FrontendEnv,
  FrontendError,
  FrontendWitness,
  GraphFrontend,
  NvidiaSassBackend,
  get_backend_class,
  get_backend_witness,
  instantiate_backend,
  is_isa_source,
  is_isa_target,
  is_mlir_text_source,
  resolve_frontend_witness,
)


def test_compiler_registry_lookup_instantiation_predicates_and_abstract_frontend(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Verify `get_backend_class`, `BackendWitness`, `FrontendWitness`, predicates, and `GraphFrontend`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  assert get_backend_class("nvidia_sass") is NvidiaSassBackend
  assert get_backend_class("unknown_target") is PythonBackend

  ir_cls = get_backend_class("ir")
  cuda_cls = get_backend_class("cuda")
  assert ir_cls is not None
  assert cuda_cls is not None
  assert isinstance(instantiate_backend(PythonBackend, "jax", None), PythonBackend)
  assert instantiate_backend(ir_cls, "ir", None) is not None
  assert instantiate_backend(ir_cls, "ml_switcheroo_ir", None) is not None
  assert instantiate_backend(cuda_cls, "cuda", None) is not None
  assert isinstance(instantiate_backend(NvidiaSassBackend, "nvidia_sass", None), NvidiaSassBackend)

  witness_jax = get_backend_witness("jax")
  assert isinstance(witness_jax, BackendWitness)
  assert isinstance(witness_jax.create(None), PythonBackend)

  monkeypatch.setattr(reg_mod, "get_backend_class", lambda _t: None)
  assert get_backend_witness("missing") is None
  monkeypatch.undo()

  assert is_isa_target("nvidia_sass") is True
  assert is_isa_target("mlir") is True
  assert is_isa_target("python") is False

  assert is_isa_source("nvidia_sass") is True
  assert is_isa_source("rdna") is True
  assert is_isa_source("python") is False

  assert is_mlir_text_source("stablehlo") is True
  assert is_mlir_text_source("python") is False
  assert is_mlir_text_source("nonexistent") is False

  class _DummyFrontend(GraphFrontend):
    """Subclass inheriting unimplemented `parse_to_graph`."""

  with pytest.raises(NotImplementedError):
    _DummyFrontend().parse_to_graph("some code")


def test_frontend_witness_lifting_and_error_branches() -> None:
  """Verify `resolve_frontend_witness` and `CallableFrontendWitness` across valid, error, and invalid-schema paths."""
  assert resolve_frontend_witness("nonexistent_dialect") is None

  py_witness = resolve_frontend_witness("python")
  assert isinstance(py_witness, FrontendWitness)
  ok_res = py_witness.lift_to_graph("x = 1")
  assert isinstance(ok_res, Ok)

  sass_witness = resolve_frontend_witness("nvidia_sass")
  assert sass_witness is not None
  assert isinstance(sass_witness.lift_to_graph("FADD R0, R1, R2;"), Ok)

  rdna_witness = resolve_frontend_witness("rdna")
  assert rdna_witness is not None
  assert isinstance(rdna_witness.lift_to_graph("v_add_f32 v0, v1, v2"), Ok)

  ir_witness = resolve_frontend_witness("ir")
  assert ir_witness is not None
  assert isinstance(ir_witness.lift_to_graph('{"name": "M", "nodes": [], "edges": []}'), Ok)

  sw_ir_witness = resolve_frontend_witness("ml_switcheroo_ir")
  assert sw_ir_witness is not None
  assert isinstance(sw_ir_witness.lift_to_graph('{"name": "M", "nodes": [], "edges": []}'), Ok)

  shlo_witness = resolve_frontend_witness("stablehlo")
  assert shlo_witness is not None
  assert shlo_witness.is_mlir_text_frontend is True
  shlo_direct = shlo_witness.lift_to_graph(
    """module {
  func.func @main(%arg0: tensor<f32>) -> tensor<f32> {
    return %arg0 : tensor<f32>
  }
}"""
  )
  assert isinstance(shlo_direct, Ok)

  shlo_custom = shlo_witness.lift_to_graph(
    "ignored",
    FrontendEnv(code_ingestor=lambda _src: LogicalGraph()),
  )
  assert isinstance(shlo_custom, Ok)

  failing_witness = CallableFrontendWitness(
    source_key="broken",
    lifter=lambda _code, _env: (_ for _ in ()).throw(ValueError("boom")),
  )
  err_res = failing_witness.lift_to_graph("bad")
  assert isinstance(err_res, Err)
  assert isinstance(err_res.error, FrontendError)

  # Graph with dangling edge fails prove_schema_valid -> returns Err(FrontendError)
  invalid_graph = LogicalGraph(
    nodes={"n0": LogicalNode(id="n0", op_type="Add")},
    edges=[LogicalEdge(source="missing_src", target="n0")],
  )
  invalid_witness = CallableFrontendWitness(
    source_key="dangling",
    lifter=lambda _code, _env: invalid_graph,
  )
  schema_err = invalid_witness.lift_to_graph("x")
  assert isinstance(schema_err, Err)
  assert "invalid graph schema" in str(schema_err.error)

  sub_graph = LogicalGraph(nodes={"s0": LogicalNode(id="s0", op_type="Relu")})
  nested_graph = LogicalGraph(
    nodes={
      "n0": LogicalNode(id="n0", op_type="Relu", subgraphs={"body": sub_graph, "tag": "meta"}),
      "n1": LogicalNode(id="n1", op_type="Relu", inputs=["n0"]),
    },
    edges=[LogicalEdge(source="n0", target="n1")],
  )
  nested_witness = CallableFrontendWitness(source_key="nested", lifter=lambda _c, _e: nested_graph)
  assert isinstance(nested_witness.lift_to_graph("x"), Ok)
