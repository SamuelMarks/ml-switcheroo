"""Comprehensive unit and branch coverage tests for `ml-switcheroo-compiler` v0.0.3 conformance."""

from __future__ import annotations

import importlib
import types
import typing
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from ml_switcheroo_ir import (
  AcyclicSortedPhase,
  DType,
  Endo,
  Err,
  LogicalGraph,
  LogicalNode,
  Ok,
  ProvenGraph,
  SchemaValidPhase,
  ShardingValidPhase,
)

import ml_switcheroo.core.compiler.compiler_passes as cp_mod
from ml_switcheroo.config import ExecutionBackend, RuntimeConfig
from ml_switcheroo.core.compiler.backends.compiler_bridge import (
  CompilerGraphBackendAdapter,
  _extract_generator_capabilities,
  compile_proven_graph_result,
  resolve_backend_witness,
)
from ml_switcheroo.core.compiler.compiler_passes import (
  lift_compiler_pass_endo,
  lift_compiler_pass_typed,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  CONFORMED_IR_BYTES_CODEC,
  CONFORMED_IR_JSON_CODEC,
  CONFORMED_IR_YAML_CODEC,
  CONFORMED_LOGICAL_GRAPH_EQ,
  CONFORMED_LOGICAL_GRAPH_PRETTY,
  CONFORMED_LOGICAL_NODE_EQ,
  CONFORMED_PROVEN_ACYCLIC_JSON_CODEC,
  CONFORMED_SCHEMA_PROOF_PASS,
  CONFORMED_SHARDING_PROOF_PASS,
  AOTCompilerDictionary,
  CapabilityKind,
  CodeEmitterDictionary,
  ConformedBackendWitness,
  ConformedTypedPass,
  HostOperand,
  MinimalCoreEagerPrimitives,
  TypedCompilerPass,
  VariadicCallableProtocol,
  build_conformed_grounding_pass,
  conform_typed_compiler_pass,
  conformed_fixpoint_endo_pass,
  decode_with_domain_codec,
  derive_core_eager_dictionary,
  evaluate_proven_graph_typeclass,
  lift_endo_to_conformed_pass,
  lift_endo_to_typed_compiler_pass,
  run_conformed_full_graph_pipeline,
)
from ml_switcheroo.core.compiler.ir import (
  PassExecutionError,
  canonicalize_attribute_value,
  clone_logical_graph,
)
from ml_switcheroo.core.compiler.proven_pipeline import (
  SnapshotGroundingError,
  lift_acyclic_sorted,
  lift_schema_valid,
)
from ml_switcheroo.core.ir_bridge.proxy_tracing import _run_shape_inference_hooks
from ml_switcheroo.core.monad import CompileM
from ml_switcheroo.core.runtime_tracing.autodiff import (
  _invoke_codegen,
  _try_compiler_codegen,
)
from ml_switcheroo.exceptions import (
  BackendEmissionError,
  CompilerCodecError,
  CompilerPassError,
)
from ml_switcheroo.types import make_compiler_backend_key, make_pass_name


def _make_proven_acyclic() -> ProvenGraph[AcyclicSortedPhase]:
  """Build a valid 2-node `ProvenGraph[AcyclicSortedPhase]` for unit tests.

  Returns:
      Validated `ProvenGraph[AcyclicSortedPhase]`.
  """
  g = LogicalGraph(name="UnitGraph")
  g.nodes["x"] = LogicalNode(id="x", op_type="Input", shape_metadata=(2, 2), dtype=DType.float32)
  g.nodes["y"] = LogicalNode(id="y", op_type="Relu", inputs=["x"], shape_metadata=(2, 2), dtype=DType.float32)
  g.add_edge("x", "y")
  g.inputs = ["x"]
  g.outputs = ["y"]
  s_res = lift_schema_valid(g)
  assert isinstance(s_res, Ok)
  a_res = lift_acyclic_sorted(s_res.value)
  assert isinstance(a_res, Ok)
  return a_res.value


def test_conformed_eq_pretty_and_fixpoint_endo_branches() -> None:
  """Cover `CONFORMED_LOGICAL_NODE_EQ`, `CONFORMED_LOGICAL_GRAPH_EQ`, `PRETTY`, and `conformed_fixpoint_endo_pass`."""
  n1 = LogicalNode(id="c", op_type="Constant", attributes={"value": np.array([1, 2])})
  n2 = LogicalNode(id="c", op_type="Constant", attributes={"value": [1, 2]})
  assert CONFORMED_LOGICAL_NODE_EQ.eq(n1, n2)

  g = LogicalGraph(name="PrettyNet", nodes={"c": n1})
  rendered = CONFORMED_LOGICAL_GRAPH_PRETTY.render(g)
  assert "PrettyNet" in rendered or "Constant" in rendered

  with pytest.raises(ValueError, match="max_iterations"):
    conformed_fixpoint_endo_pass(Endo(app=lambda gr: gr), max_iterations=0)

  def _step_fn(gr: LogicalGraph) -> LogicalGraph:
    """Tag `gr` metadata once so fixed-point converges on iteration 2.

    Args:
        gr: Input `LogicalGraph`.

    Returns:
        Tagged `LogicalGraph`.
    """
    cloned = clone_logical_graph(gr)
    cloned.attributes["tagged"] = np.array([7, 8])
    return cloned

  fp_endo = conformed_fixpoint_endo_pass(Endo(app=_step_fn), max_iterations=4)
  converged = fp_endo.app(g)
  assert converged.attributes["tagged"] == [7, 8]
  assert CONFORMED_LOGICAL_GRAPH_EQ.eq(converged, fp_endo.app(converged))


def test_conformed_typed_pass_kleisli_and_compile_m_branches() -> None:
  """Cover `ConformedTypedPass.__call__`, `and_then`, `to_compile_m`, and `lift_endo_to_*` Ok/Err paths."""
  proven = _make_proven_acyclic()

  schema_res = CONFORMED_SCHEMA_PROOF_PASS(proven)
  assert isinstance(schema_res, Ok)

  composed_ok = CONFORMED_SCHEMA_PROOF_PASS.and_then(CONFORMED_SHARDING_PROOF_PASS)
  sharded_res = composed_ok(proven)
  assert isinstance(sharded_res, Ok)

  ok_monad: CompileM[str, ProvenGraph[ShardingValidPhase], CompilerPassError] = composed_ok.to_compile_m(proven)
  ok_step = ok_monad.run("env")
  assert isinstance(ok_step.outcome, Ok)
  assert len(ok_step.log.trace_events) == 1

  failing_raw: TypedCompilerPass[AcyclicSortedPhase, SchemaValidPhase] = TypedCompilerPass(
    name="always_fail",
    run_pass=lambda _p: Err("synthetic failure"),
  )
  failing_conformed = conform_typed_compiler_pass(failing_raw, CompilerPassError)
  short_circuit = failing_conformed.and_then(CONFORMED_SHARDING_PROOF_PASS)
  err_res = short_circuit(proven)
  assert isinstance(err_res, Err)
  assert isinstance(err_res.error, CompilerPassError)

  err_monad: CompileM[str, ProvenGraph[SchemaValidPhase], CompilerPassError] = failing_conformed.to_compile_m(proven)
  err_step = err_monad.run("env")
  assert isinstance(err_step.outcome, Err)
  assert len(err_step.log.diagnostics) == 1
  assert "always_fail" in err_step.log.diagnostics[0].message

  noop_conformed: ConformedTypedPass[AcyclicSortedPhase, AcyclicSortedPhase, PassExecutionError] = (
    lift_endo_to_conformed_pass(make_pass_name("noop_endo"), Endo(app=lambda gr: gr))
  )
  assert isinstance(noop_conformed(proven), Ok)

  def _introduce_cycle(gr: LogicalGraph) -> LogicalGraph:
    """Create a 2-cycle so `run_proven_graph_pass` returns `Err(PassExecutionError)`.

    Args:
        gr: Input `LogicalGraph`.

    Returns:
        Cyclic `LogicalGraph`.
    """
    cyc = clone_logical_graph(gr)
    cyc.add_edge("y", "x")
    return cyc

  cyclic_typed: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase] = lift_endo_to_typed_compiler_pass(
    "make_cycle",
    Endo(app=_introduce_cycle),
  )
  cyc_res = cyclic_typed.run_pass(proven)
  assert isinstance(cyc_res, Err)


def test_grounding_and_full_pipeline_ok_and_err_branches() -> None:
  """Cover `build_conformed_grounding_pass` and `run_conformed_full_graph_pipeline` Ok and Err paths."""
  proven = _make_proven_acyclic()
  sharded_res = CONFORMED_SCHEMA_PROOF_PASS.and_then(CONFORMED_SHARDING_PROOF_PASS)(proven)
  assert isinstance(sharded_res, Ok)

  manifest_ok = {"Input": {"name": "Input"}, "Relu": {"name": "Relu"}}
  ground_ok_pass = build_conformed_grounding_pass(snapshots_path=manifest_ok)
  grounded_ok = ground_ok_pass(sharded_res.value)
  assert isinstance(grounded_ok, Ok)

  manifest_missing = {"Add": {"name": "Add"}}
  ground_err_pass = build_conformed_grounding_pass(snapshots_path=manifest_missing)
  grounded_err = ground_err_pass(sharded_res.value)
  assert isinstance(grounded_err, Err)
  assert isinstance(grounded_err.error, SnapshotGroundingError)

  full_ok = run_conformed_full_graph_pipeline(proven.graph, snapshots_path=manifest_ok)
  assert isinstance(full_ok, Ok)

  cyc = clone_logical_graph(proven.graph)
  cyc.add_edge("y", "x")
  full_err = run_conformed_full_graph_pipeline(cyc, snapshots_path=manifest_ok)
  assert isinstance(full_err, Err)
  assert isinstance(full_err.error, CompilerPassError)


def test_conformed_backend_witness_and_adapter_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover `ConformedBackendWitness`, `_extract_generator_capabilities`, and `CompilerGraphBackendAdapter`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for module injection.
  """
  proven = _make_proven_acyclic()
  key = make_compiler_backend_key("webgpu")

  def _aot_runner(*_args: HostOperand, **_kwargs: HostOperand) -> HostOperand:
    """Return sample scalar AOT output.

    Args:
        *_args: Positional host operands.
        **_kwargs: Keyword host operands.

    Returns:
        Constant float `1.0`.
    """
    return 1.0

  aot_callable: VariadicCallableProtocol = _aot_runner
  aot_dict = AOTCompilerDictionary(compile_aot_fn=lambda: aot_callable)
  witness_ok = ConformedBackendWitness(
    backend_key=key,
    capabilities=frozenset({CapabilityKind.CODE_EMIT, CapabilityKind.AOT_COMPILE}),
    code_emitter=CodeEmitterDictionary(generate_fn=lambda: "// wgsl ok"),
    aot_compiler=aot_dict,
  )
  bundle = witness_ok.to_capability_bundle()
  assert CapabilityKind.CODE_EMIT in bundle.capabilities()
  assert CapabilityKind.AOT_COMPILE in bundle.capabilities()
  assert witness_ok.emit_result() == Ok("// wgsl ok")
  emit_ok_m: CompileM[None, str, BackendEmissionError] = witness_ok.emit_compile_m()
  step_ok = emit_ok_m.run(None)
  assert step_ok.outcome == Ok("// wgsl ok")
  assert len(step_ok.log.trace_events) == 1

  witness_empty = ConformedBackendWitness(
    backend_key=key,
    capabilities=frozenset({CapabilityKind.CODE_EMIT}),
    code_emitter=CodeEmitterDictionary(generate_fn=lambda: "   "),
  )
  assert isinstance(witness_empty.emit_result(), Err)

  def _raise_runtime() -> typing.NoReturn:
    """Raise `RuntimeError` to exercise `emit_result` error recovery.

    Returns:
        Never returns normally.

    Raises:
        RuntimeError: Always raised for test verification.
    """
    raise RuntimeError("boom")

  witness_boom = ConformedBackendWitness(
    backend_key=key,
    capabilities=frozenset({CapabilityKind.CODE_EMIT}),
    code_emitter=CodeEmitterDictionary(generate_fn=_raise_runtime),
  )
  emit_err_m: CompileM[None, str, BackendEmissionError] = witness_boom.emit_compile_m()
  step_err = emit_err_m.run(None)
  assert isinstance(step_err.outcome, Err)
  assert len(step_err.log.diagnostics) == 1

  class _EmptyCapsGen:
    """Generator returning an empty capability set to test default fallback."""

    def __init__(self, _g: LogicalGraph | None = None) -> None:
      """Accept optional `LogicalGraph` argument.

      Args:
          _g: Optional `LogicalGraph`.
      """

    def declared_capabilities(self) -> frozenset[CapabilityKind]:
      """Return empty capability set.

      Returns:
          Empty `frozenset`.
      """
      return frozenset()

    def generate(self) -> str:
      """Return kernel string.

      Returns:
          Kernel string.
      """
      return "kernel"

    def compile_aot(self) -> VariadicCallableProtocol:
      """Return AOT callable.

      Returns:
          Callable runner.
      """
      return _aot_runner

  assert _extract_generator_capabilities(_EmptyCapsGen()) == frozenset({CapabilityKind.CODE_EMIT})

  stub_reg_mod = types.ModuleType("ml_switcheroo_compiler.backends.registry")

  class _AotRegistry:
    """Stub registry returning `_EmptyCapsGen`."""

    @staticmethod
    def get(_k: str) -> type[_EmptyCapsGen]:
      """Return `_EmptyCapsGen` class.

      Args:
          _k: Backend key.

      Returns:
          `_EmptyCapsGen` class.
      """
      return _EmptyCapsGen

  orig_import = importlib.import_module
  monkeypatch.setattr(stub_reg_mod, "BackendRegistry", _AotRegistry, raising=False)
  monkeypatch.setattr(
    importlib,
    "import_module",
    lambda name: stub_reg_mod if name == "ml_switcheroo_compiler.backends.registry" else orig_import(name),
  )
  resolved = resolve_backend_witness(proven, "webgpu")
  assert isinstance(resolved, Ok)
  assert resolved.value.aot_compiler is not None

  adapter = CompilerGraphBackendAdapter(target="webgpu")
  assert adapter.compile_proven_result(proven) == Ok("kernel")
  adapter_ok_m: CompileM[None, str, BackendEmissionError] = adapter.compile_proven_monadic(proven)
  assert adapter_ok_m.run(None).outcome == Ok("kernel")

  adapter_bad = CompilerGraphBackendAdapter(target="nonexistent_backend_xyz")
  monkeypatch.setattr(
    importlib,
    "import_module",
    lambda name: types.ModuleType(name),
  )
  lacking_reg_res = resolve_backend_witness(proven, "webgpu")
  assert isinstance(lacking_reg_res, Err)

  monkeypatch.undo()
  bad_res = compile_proven_graph_result(proven, target="nonexistent_backend_xyz")
  assert isinstance(bad_res, Err)
  assert isinstance(bad_res.error, BackendEmissionError)
  adapter_bad_m: CompileM[None, str, BackendEmissionError] = adapter_bad.compile_proven_monadic(proven)
  bad_monad = adapter_bad_m.run(None)
  assert isinstance(bad_monad.outcome, Err)


def _sum_f32(
  arr: npt.NDArray[np.float32],
  axis: Sequence[int] | int | None,
  keepdims: bool,
) -> npt.NDArray[np.float32]:
  """Sum a float32 array along `axis` with literal `keepdims` branching.

  Args:
      arr: Input float32 array.
      axis: Optional reduction axis or sequence of axes.
      keepdims: Whether reduced axes are retained.

  Returns:
      Reduced float32 `ndarray`.
  """
  norm_axis = tuple(axis) if isinstance(axis, Sequence) else axis
  if keepdims:
    return np.asarray(np.sum(arr, axis=norm_axis, keepdims=True), dtype=np.float32)
  return np.asarray(np.sum(arr, axis=norm_axis, keepdims=False), dtype=np.float32)


def test_codec_error_and_evaluator_error_branches() -> None:
  """Cover `Err` branches of `CONFORMED_*_CODEC`, `decode_with_domain_codec`, and `evaluate_proven_graph_typeclass`."""
  proven = _make_proven_acyclic()

  json_err_res = decode_with_domain_codec(CONFORMED_IR_JSON_CODEC, "{not valid json")
  assert isinstance(json_err_res, Err)
  assert isinstance(json_err_res.error, CompilerCodecError)

  proven_err_res = decode_with_domain_codec(CONFORMED_PROVEN_ACYCLIC_JSON_CODEC, "{not valid json")
  assert isinstance(proven_err_res, Err)
  assert isinstance(proven_err_res.error, CompilerCodecError)

  yaml_err = decode_with_domain_codec(CONFORMED_IR_YAML_CODEC, "::: [invalid yaml")
  assert isinstance(yaml_err, Err)

  bytes_err = decode_with_domain_codec(CONFORMED_IR_BYTES_CODEC, b"\xff\xfeinvalid")
  assert isinstance(bytes_err, Err)

  primitives: MinimalCoreEagerPrimitives[npt.NDArray[np.float32]] = MinimalCoreEagerPrimitives(
    zeros_fn=lambda shape, _dtype: np.zeros(shape, dtype=np.float32),
    ones_fn=lambda shape, _dtype: np.ones(shape, dtype=np.float32),
    array_fn=lambda d, _dt: np.asarray(0.0 if d is None else d, dtype=np.float32),
    exp_fn=np.exp,
    log_fn=np.log,
    sin_fn=np.sin,
    cos_fn=np.cos,
    add_fn=np.add,
    multiply_fn=np.multiply,
    divide_fn=np.divide,
    matmul_fn=np.matmul,
    reshape_fn=np.reshape,
    transpose_fn=lambda a, ax: np.transpose(a, axes=tuple(ax) if ax is not None else None),
    sum_fn=_sum_f32,
  )
  eager_dict = derive_core_eager_dictionary(primitives)
  missing_in_res = evaluate_proven_graph_typeclass(proven, {}, eager_dict)
  assert isinstance(missing_in_res, Err)
  assert isinstance(missing_in_res.error, CompilerPassError)


def test_lift_compiler_pass_endo_and_typed_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover all branches of `lift_compiler_pass_endo` and `lift_compiler_pass_typed`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for pass module stubbing.
  """
  proven = _make_proven_acyclic()

  monkeypatch.setattr(cp_mod, "_load_compiler_passes_module", lambda: None)
  endo_missing_mod = lift_compiler_pass_endo("constant_folding_pass")
  assert set(endo_missing_mod.app(proven.graph).nodes.keys()) == {"x", "y"}

  stub_mod = types.ModuleType("stub_passes")
  monkeypatch.setattr(cp_mod, "_load_compiler_passes_module", lambda: stub_mod)
  endo_missing_fn = lift_compiler_pass_endo("constant_folding_pass")
  assert set(endo_missing_fn.app(proven.graph).nodes.keys()) == {"x", "y"}

  def _returning_graph(g: LogicalGraph) -> LogicalGraph:
    """Return a cloned `LogicalGraph` with metadata set.

    Args:
        g: Input `LogicalGraph`.

    Returns:
        Modified `LogicalGraph`.
    """
    out = clone_logical_graph(g)
    out.attributes["ran"] = True
    return out

  monkeypatch.setattr(stub_mod, "good_pass", _returning_graph, raising=False)
  assert lift_compiler_pass_endo("good_pass").app(proven.graph).attributes["ran"] is True

  monkeypatch.setattr(stub_mod, "constant_folding_pass", lambda _g: None, raising=False)
  typed_pass: ConformedTypedPass[AcyclicSortedPhase, AcyclicSortedPhase, PassExecutionError] = lift_compiler_pass_typed(
    "constant_folding_pass"
  )
  assert isinstance(typed_pass(proven), Ok)

  def _raising_pass(_g: LogicalGraph) -> typing.NoReturn:
    """Raise `RuntimeError` to exercise graceful pass recovery.

    Args:
        _g: Unused `LogicalGraph`.

    Returns:
        Never returns normally.

    Raises:
        RuntimeError: Always raised for test verification.
    """
    raise RuntimeError("pass error")

  monkeypatch.setattr(stub_mod, "bad_pass", _raising_pass, raising=False)
  assert set(lift_compiler_pass_endo("bad_pass").app(proven.graph).nodes.keys()) == {"x", "y"}


def test_ir_transform_attribute_and_autodiff_v003_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover `bytes` and deleted-mock `tolist` branches in `ir.py` and v0.0.3 `grad`/`debug_shapes`/`wasm` in `autodiff.py`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for compiler module stubbing.
  """
  assert canonicalize_attribute_value(b"raw_bytes") == b"raw_bytes"
  assert canonicalize_attribute_value(np.array([3, 4], dtype=np.int64)) == [3, 4]

  wasm_mod = types.ModuleType("ml_switcheroo_compiler.backends.edge.wasm")

  class _WasmGen:
    """Stub `WasmCodeGenerator` class."""

    def __init__(self, _g: LogicalGraph) -> None:
      """Store `_g`.

      Args:
          _g: Target `LogicalGraph`.
      """

    def generate(self) -> str:
      """Return WAT module text.

      Returns:
          WAT string.
      """
      return "(module ;; wasm_ok)"

  monkeypatch.setattr(wasm_mod, "WasmCodeGenerator", _WasmGen, raising=False)
  proven = _make_proven_acyclic()
  assert _invoke_codegen(wasm_mod, "WasmCodeGenerator", proven.graph) == "(module ;; wasm_ok)"

  ast_mod = types.ModuleType("ml_switcheroo_compiler.backends.ast_to_ir")
  graph_no_inputs = LogicalGraph(
    name="NoInputs",
    nodes={"n0": LogicalNode(id="n0", op_type="Input")},
  )
  monkeypatch.setattr(ast_mod, "parse_ast_to_ir", lambda _c: graph_no_inputs, raising=False)

  shape_mod = types.ModuleType("ml_switcheroo_compiler.transforms.passes.shape_inference")
  monkeypatch.setattr(shape_mod, "shape_inference_pass", lambda _g: None, raising=False)
  monkeypatch.setattr(shape_mod, "annotate_learned_shapes", lambda _g, _obs: None, raising=False)

  ad_mod = types.ModuleType("ml_switcheroo_compiler.transforms.autodiff")
  monkeypatch.setattr(ad_mod, "grad", lambda g, wrt, output_id=None: g, raising=False)

  dbg_mod = types.ModuleType("ml_switcheroo_compiler.diagnostics.shape_debugger")
  monkeypatch.setattr(dbg_mod, "debug_shapes", lambda _g: "| v0.0.3 debug_shapes |", raising=False)

  empty_dbg_mod = types.ModuleType("ml_switcheroo_compiler.diagnostics.shape_debugger")
  empty_ad_mod = types.ModuleType("ml_switcheroo_compiler.transforms.autodiff")

  cyc_graph = clone_logical_graph(proven.graph)
  cyc_graph.add_edge("y", "x")
  _run_shape_inference_hooks(cyc_graph, {})

  modules = {
    "ml_switcheroo_compiler.backends.ast_to_ir": ast_mod,
    "ml_switcheroo_compiler.transforms.passes.shape_inference": shape_mod,
    "ml_switcheroo_compiler.transforms.autodiff": ad_mod,
    "ml_switcheroo_compiler.backends.edge.wasm": wasm_mod,
    "ml_switcheroo_compiler.diagnostics.shape_debugger": dbg_mod,
  }
  orig_import = importlib.import_module
  monkeypatch.setattr(
    importlib,
    "import_module",
    lambda name: modules[name] if name in modules else orig_import(name),
  )
  cfg = RuntimeConfig(execution_backend=ExecutionBackend.WASM_SIMD)
  fwd, bwd, table = _try_compiler_codegen("def f(x): return x", cfg, {})
  assert fwd == "(module ;; wasm_ok)"
  assert bwd == "(module ;; wasm_ok)"
  assert table == "| v0.0.3 debug_shapes |"

  modules["ml_switcheroo_compiler.transforms.autodiff"] = empty_ad_mod
  modules["ml_switcheroo_compiler.diagnostics.shape_debugger"] = empty_dbg_mod
  _fwd2, _bwd2, table2 = _try_compiler_codegen("def f(x): return x", cfg, {})
  assert table2 == ""

  empty_ast_mod = types.ModuleType("ml_switcheroo_compiler.backends.ast_to_ir")
  monkeypatch.setattr(empty_ast_mod, "parse_ast_to_ir", lambda _c: LogicalGraph(name="Empty"), raising=False)
  modules["ml_switcheroo_compiler.backends.ast_to_ir"] = empty_ast_mod
  _fwd3, _bwd3, table3 = _try_compiler_codegen("def f(x): return x", cfg, {})
  assert table3 == ""
