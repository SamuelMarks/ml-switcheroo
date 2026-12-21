"""Comprehensive unit and branch coverage tests for `ml-switcheroo-compiler` v0.0.3 conformance."""

from __future__ import annotations

import importlib
import types
import typing
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from ml_switcheroo_compiler.core.errors import CompilerError, PassExecutionFault
from ml_switcheroo_ir import (
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  AcyclicSortedPhase,
  DType,
  Endo,
  Err,
  FullyVerifiedPhase,
  LogicalGraph,
  LogicalNode,
  Ok,
  ProvenGraph,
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
  FROZEN_TENSOR_ARCHIVE_PYTREE_TYPECLASS,
  AOTCompilerDictionary,
  CapabilityKind,
  CodeEmitterDictionary,
  ConformedBackendWitness,
  ConformedTypedPass,
  FrozenTensorArchive,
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
  prove_conformed_full_pipeline,
  register_traced_module_pytree,
  run_conformed_full_graph_pipeline,
  tree_flatten,
  tree_unflatten,
)
from ml_switcheroo.core.compiler.ir import (
  canonicalize_attribute_value,
  clone_logical_graph,
)
from ml_switcheroo.core.compiler.proven_pipeline import (
  prove_complete_pipeline,
  prove_graph_acyclic,
)
from ml_switcheroo.core.ir_bridge.proxy_tracing import _run_shape_inference_hooks
from ml_switcheroo.core.monad import CompileM
from ml_switcheroo.core.runtime_tracing.autodiff import (
  _invoke_codegen,
  _try_compiler_codegen,
)
from ml_switcheroo.errors import CompilerDomainFault, IrDomainFault, SwitcherooDomainError
from ml_switcheroo.types import parse_compiler_backend_key, parse_pass_name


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
  a_res = prove_graph_acyclic(g)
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

  with pytest.raises(CompilerError, match="max_iterations"):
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
  """Cover `ConformedTypedPass.__call__`, `and_then`, `to_compile_m`, `PyTreeNodeTypeclass`, and `lift_endo_to_*`."""
  proven = _make_proven_acyclic()

  schema_res = CONFORMED_SCHEMA_PROOF_PASS(proven)
  assert isinstance(schema_res, Ok)

  composed_ok = CONFORMED_SCHEMA_PROOF_PASS.and_then(CONFORMED_SHARDING_PROOF_PASS)
  sharded_res = composed_ok(proven)
  assert isinstance(sharded_res, Ok)

  ok_monad: CompileM[str, ProvenGraph[AcyclicSchemaShardingPhase], SwitcherooDomainError] = composed_ok.to_compile_m(
    proven
  )
  ok_step = ok_monad.run("env")
  assert isinstance(ok_step.outcome, Ok)
  assert len(ok_step.log.trace_events) == 1

  failing_raw: TypedCompilerPass[AcyclicSortedPhase, AcyclicAndSchemaPhase] = TypedCompilerPass(
    name="always_fail",
    run_pass=lambda _p: Err(
      PassExecutionFault(pass_name="always_fail", node_id=None, op_type=None, reason="synthetic failure")
    ),
  )
  failing_conformed = conform_typed_compiler_pass(failing_raw)
  short_circuit = failing_conformed.and_then(CONFORMED_SHARDING_PROOF_PASS)
  err_res = short_circuit(proven)
  assert isinstance(err_res, Err)
  assert isinstance(err_res.error, CompilerDomainFault)

  err_monad: CompileM[str, ProvenGraph[AcyclicAndSchemaPhase], SwitcherooDomainError] = failing_conformed.to_compile_m(
    proven
  )
  err_step = err_monad.run("env")
  assert isinstance(err_step.outcome, Err)
  assert len(err_step.log.diagnostics) == 1
  assert "always_fail" in err_step.log.diagnostics[0].message

  p_name_res = parse_pass_name("noop_endo")
  assert isinstance(p_name_res, Ok)
  noop_conformed: ConformedTypedPass[AcyclicSortedPhase, AcyclicSortedPhase, SwitcherooDomainError] = (
    lift_endo_to_conformed_pass(p_name_res.value, Endo(app=lambda gr: gr))
  )
  assert isinstance(noop_conformed(proven), Ok)

  # FrozenTensorArchive & custom traced module PyTreeNodeTypeclass flattening/unflattening
  assert FROZEN_TENSOR_ARCHIVE_PYTREE_TYPECLASS is not None
  archive = FrozenTensorArchive.from_dict({})
  leaves, treedef = tree_flatten(archive)
  assert tree_unflatten(treedef, leaves) == archive

  class _SampleTracedMod:
    """Minimal traced module for testing `register_traced_module_pytree`."""

    def __init__(self, w: float, tag: str) -> None:
      """Initialize module with weight and tag.

      Args:
          w: Scalar parameter.
          tag: Static auxiliary tag.
      """
      self.w = w
      self.tag = tag

  register_traced_module_pytree(
    _SampleTracedMod,
    flatten_fn=lambda m: ([m.w], m.tag),
    unflatten_fn=lambda tag, ch: _SampleTracedMod(
      float(ch[0]) if isinstance(ch[0], (int, float)) else 0.0,
      str(tag),
    ),
  )
  mod_leaves, mod_td = tree_flatten(_SampleTracedMod(2.5, "linear"))
  rebuilt_mod = tree_unflatten(mod_td, mod_leaves)
  assert isinstance(rebuilt_mod, _SampleTracedMod)
  assert rebuilt_mod.w == 2.5

  def _introduce_cycle(gr: LogicalGraph) -> LogicalGraph:
    """Create a 2-cycle so `run_proven_graph_pass` returns `Err`.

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
  """Cover `build_conformed_grounding_pass` and `prove_conformed_full_pipeline` Ok and Err paths."""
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
  assert isinstance(grounded_err.error, (CompilerDomainFault, IrDomainFault))

  full_ok = prove_conformed_full_pipeline(proven.thaw(), snapshots_path=manifest_ok)
  assert isinstance(full_ok, Ok)
  assert isinstance(run_conformed_full_graph_pipeline(proven.thaw(), snapshots_path=manifest_ok), Ok)

  cyc = clone_logical_graph(proven.thaw())
  cyc.add_edge("y", "x")
  full_err = run_conformed_full_graph_pipeline(cyc, snapshots_path=manifest_ok)
  assert isinstance(full_err, Err)
  assert isinstance(full_err.error, (CompilerDomainFault, IrDomainFault))


def test_conformed_backend_witness_and_adapter_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover `ConformedBackendWitness`, `_extract_generator_capabilities`, and `CompilerGraphBackendAdapter`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for module injection.
  """
  proven = _make_proven_acyclic()
  manifest_ok = {"Input": {"name": "Input"}, "Relu": {"name": "Relu"}}
  verified_res = prove_complete_pipeline(proven.thaw(), snapshots=manifest_ok)
  assert isinstance(verified_res, Ok)
  verified: ProvenGraph[FullyVerifiedPhase] = verified_res.value

  key_res = parse_compiler_backend_key("webgpu")
  assert isinstance(key_res, Ok)
  key = key_res.value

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
  emit_ok_m: CompileM[None, str, SwitcherooDomainError] = witness_ok.emit_compile_m()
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
  emit_err_m: CompileM[None, str, SwitcherooDomainError] = witness_boom.emit_compile_m()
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
  assert adapter.compile_proven_result(verified) == Ok("kernel")
  adapter_ok_m: CompileM[None, str, SwitcherooDomainError] = adapter.compile_proven_monadic(verified)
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
  bad_res = compile_proven_graph_result(verified, target="nonexistent_backend_xyz")
  assert isinstance(bad_res, Err)
  assert isinstance(bad_res.error, CompilerDomainFault)
  adapter_bad_m: CompileM[None, str, SwitcherooDomainError] = adapter_bad.compile_proven_monadic(verified)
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
  assert isinstance(json_err_res.error, CompilerDomainFault)

  proven_err_res = decode_with_domain_codec(CONFORMED_PROVEN_ACYCLIC_JSON_CODEC, "{not valid json")
  assert isinstance(proven_err_res, Err)
  assert isinstance(proven_err_res.error, CompilerDomainFault)

  yaml_err = decode_with_domain_codec(CONFORMED_IR_YAML_CODEC, "- not_a_mapping\n- second_item")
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
  assert isinstance(missing_in_res.error, CompilerDomainFault)


def test_lift_compiler_pass_endo_and_typed_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover all branches of `lift_compiler_pass_endo` and `lift_compiler_pass_typed`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for pass module stubbing.
  """
  proven = _make_proven_acyclic()

  monkeypatch.setattr(cp_mod, "_load_compiler_passes_module", lambda: None)
  endo_missing_mod = lift_compiler_pass_endo("constant_folding_pass")
  assert set(endo_missing_mod.app(proven.thaw()).nodes.keys()) == {"x", "y"}

  stub_mod = types.ModuleType("stub_passes")
  monkeypatch.setattr(cp_mod, "_load_compiler_passes_module", lambda: stub_mod)
  endo_missing_fn = lift_compiler_pass_endo("constant_folding_pass")
  assert set(endo_missing_fn.app(proven.thaw()).nodes.keys()) == {"x", "y"}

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
  assert lift_compiler_pass_endo("good_pass").app(proven.thaw()).attributes["ran"] is True

  monkeypatch.setattr(stub_mod, "constant_folding_pass", lambda _g: None, raising=False)
  typed_pass: ConformedTypedPass[AcyclicSortedPhase, AcyclicSortedPhase, SwitcherooDomainError] = (
    lift_compiler_pass_typed("constant_folding_pass")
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
  assert set(lift_compiler_pass_endo("bad_pass").app(proven.thaw()).nodes.keys()) == {"x", "y"}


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
  assert _invoke_codegen(wasm_mod, "WasmCodeGenerator", proven.thaw()) == "(module ;; wasm_ok)"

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

  cyc_graph = clone_logical_graph(proven.thaw())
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


def test_v004_backend_algebra_bundles_and_checked_isos(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `BackendAlgebraBundle` registration and all 5 `CheckedIso` bridges (`Ok` and `Err` branches).

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  import libcst as cst
  import pytest
  from ml_switcheroo_ir import Err, LogicalEdge, LogicalNode, Ok, Valid

  from ml_switcheroo.core.compiler.backends.compiler_bridge import (
    CompilerGraphBackendAdapter,
    resolve_backend_witness,
    resolve_target_algebra_bundle,
    verify_bridged_backend_bundle,
  )
  from ml_switcheroo.core.compiler.backends.ir import (
    PROVEN_GRAPH_JSON_IR_ISO,
    PROVEN_GRAPH_PYTHON_IR_ISO,
    IrBackend,
  )
  from ml_switcheroo.core.compiler.backends.mlir_backend import MLIR_MODULE_GRAPH_ISO, MlirBackend
  from ml_switcheroo.core.compiler.backends.nvidia_sass import NvidiaSassBackend
  from ml_switcheroo.core.compiler.backends.rdna import RdnaBackend
  from ml_switcheroo.core.compiler.backends.stablehlo import STABLEHLO_MODULE_GRAPH_ISO, StableHloBackend
  from ml_switcheroo.core.compiler.frontends.ir import get_python_ir_proven_graph_iso
  from ml_switcheroo.core.compiler.frontends.nvidia_sass import NvidiaSassLifter
  from ml_switcheroo.core.compiler.frontends.python import PythonFrontend
  from ml_switcheroo.core.compiler.frontends.rdna import RdnaLifter
  from ml_switcheroo.core.compiler.isa import RDNA_ISA_GRAPH_ISO, SASS_ISA_GRAPH_ISO
  from ml_switcheroo.core.compiler.isa.cst import IsaInstruction, IsaModule
  from ml_switcheroo.core.compiler.proven_pipeline import prove_graph_acyclic
  from ml_switcheroo.core.compiler.registry import get_backend_witness
  from ml_switcheroo.core.dsl import FrameworkVariant
  from ml_switcheroo.core.ir_bridge import CST_PROVEN_GRAPH_ISO, PythonBackend
  from ml_switcheroo.core.mlir.cst import BlockNode, ModuleNode
  from ml_switcheroo.core.mlir.generator import MlirToPythonGenerator
  from ml_switcheroo.core.mlir.types import MLIR_TYPE_STR_ISO, FloatType, TensorType
  from ml_switcheroo.semantics.arguments import (
    NCHW_TO_NHWC_SHAPE_ISO,
    NHWC_TO_NCHW_SHAPE_ISO,
    OIHW_TO_HWIO_WEIGHT_SHAPE_ISO,
    build_argument_checked_iso,
    build_axis_permutation_iso,
  )
  from ml_switcheroo.semantics.casting import JAX_TO_TORCH_DTYPE_ISO, TORCH_TO_JAX_DTYPE_ISO

  # 1. BackendAlgebraBundle verification across bridged and custom targets
  assert isinstance(verify_bridged_backend_bundle("webgpu"), Valid)
  assert isinstance(verify_bridged_backend_bundle("webgl"), Valid)
  assert resolve_target_algebra_bundle("custom_unlisted_target").backend_name == "custom_unlisted_target"
  adapter = CompilerGraphBackendAdapter(target="webgpu")
  assert adapter.algebra_bundle.backend_name == "webgpu"
  bw = get_backend_witness("webgpu")
  assert bw is not None
  assert bw.algebra_bundle.backend_name == "webgpu"
  conf_witness = resolve_backend_witness(_make_proven_acyclic(), "webgpu")
  assert isinstance(conf_witness, Ok)
  assert conf_witness.value.to_algebra_bundle().backend_name == "webgpu"

  # 2. CST <-> ProvenGraph[AcyclicSortedPhase] CheckedIso
  mod_in = cst.parse_module("def forward(x):\n    return x\n")
  lifted = CST_PROVEN_GRAPH_ISO.to_target(mod_in)
  assert isinstance(lifted, Ok)
  lowered = CST_PROVEN_GRAPH_ISO.from_target(lifted.value)
  assert isinstance(lowered, Ok)

  cyc = LogicalGraph(
    nodes={"a": LogicalNode(id="a", op_type="Add"), "b": LogicalNode(id="b", op_type="Add")},
    edges=[LogicalEdge(source="a", target="b"), LogicalEdge(source="b", target="a")],
  )
  with monkeypatch.context() as mp:
    mp.setattr(PythonFrontend, "parse_to_graph", lambda _self: cyc)
    assert isinstance(CST_PROVEN_GRAPH_ISO.to_target(mod_in), Err)
  with monkeypatch.context() as mp:
    mp.setattr(PythonFrontend, "parse_to_graph", lambda _self: (_ for _ in ()).throw(ValueError("lift err")))
    assert isinstance(CST_PROVEN_GRAPH_ISO.to_target(mod_in), Err)
  with monkeypatch.context() as mp:
    mp.setattr(PythonBackend, "compile_proven", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("emit err")))
    assert isinstance(CST_PROVEN_GRAPH_ISO.from_target(lifted.value), Err)

  # 3. ProvenGraph <-> Python / JSON IR CheckedIso
  g_simple = LogicalGraph(
    name="Simple",
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "y": LogicalNode(id="y", op_type="Relu"),
      "out": LogicalNode(id="out", op_type="Output"),
    },
    edges=[LogicalEdge(source="x", target="y"), LogicalEdge(source="y", target="out")],
  )
  acyc_ok = prove_graph_acyclic(g_simple)
  assert isinstance(acyc_ok, Ok)
  py_ir = PROVEN_GRAPH_PYTHON_IR_ISO.to_target(acyc_ok.value)
  assert isinstance(py_ir, Ok)
  inv_py_iso = get_python_ir_proven_graph_iso()
  assert isinstance(inv_py_iso.to_target(py_ir.value), Ok)
  json_ir = PROVEN_GRAPH_JSON_IR_ISO.to_target(acyc_ok.value)
  assert isinstance(json_ir, Ok)
  assert isinstance(PROVEN_GRAPH_JSON_IR_ISO.from_target(json_ir.value), Ok)
  assert isinstance(PROVEN_GRAPH_PYTHON_IR_ISO.from_target("   "), Err)
  assert isinstance(PROVEN_GRAPH_JSON_IR_ISO.from_target("{broken"), Err)
  cyc_json = '{"name": "C", "nodes": {"a": {"id": "a", "op_type": "Add"}, "b": {"id": "b", "op_type": "Add"}}, "edges": [{"source": "a", "target": "b"}, {"source": "b", "target": "a"}]}'
  assert isinstance(PROVEN_GRAPH_JSON_IR_ISO.from_target(cyc_json), Err)
  with monkeypatch.context() as mp:
    mp.setattr(IrBackend, "compile_proven", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("ir emit")))
    assert isinstance(PROVEN_GRAPH_PYTHON_IR_ISO.to_target(acyc_ok.value), Err)

  # 4. MLIRType <-> str & MLIR/StableHLO Module <-> LogicalGraph CheckedIso
  mt = TensorType(FloatType("f32"), (2, 4))
  assert MLIR_TYPE_STR_ISO.to_target(mt) == Ok("tensor<2x4xf32>")
  assert MLIR_TYPE_STR_ISO.from_target("tensor<2x4xf32>") == Ok(mt)
  assert isinstance(MLIR_TYPE_STR_ISO.from_target("tensor<unclosed"), Err)

  mlir_m_res = MLIR_MODULE_GRAPH_ISO.from_target(g_simple)
  assert isinstance(mlir_m_res, Ok)
  assert isinstance(MLIR_MODULE_GRAPH_ISO.to_target(mlir_m_res.value), Ok)
  shlo_m_res = STABLEHLO_MODULE_GRAPH_ISO.from_target(g_simple)
  assert isinstance(shlo_m_res, Ok)
  assert isinstance(STABLEHLO_MODULE_GRAPH_ISO.to_target(shlo_m_res.value), Ok)

  empty_mlir_mod = ModuleNode(body=BlockNode())
  with monkeypatch.context() as mp:
    mp.setattr(MlirToPythonGenerator, "generate", lambda *_a: (_ for _ in ()).throw(ValueError("gen err")))
    assert isinstance(MLIR_MODULE_GRAPH_ISO.to_target(empty_mlir_mod), Err)
    assert isinstance(STABLEHLO_MODULE_GRAPH_ISO.to_target(empty_mlir_mod), Err)
  assert isinstance(STABLEHLO_MODULE_GRAPH_ISO.from_target(cyc), Err)
  with monkeypatch.context() as mp:
    mp.setattr(MlirBackend, "compile", lambda *_a: (_ for _ in ()).throw(ValueError("mlir err")))
    mp.setattr(StableHloBackend, "compile_to_module", lambda *_a: (_ for _ in ()).throw(ValueError("shlo err")))
    assert isinstance(MLIR_MODULE_GRAPH_ISO.from_target(g_simple), Err)
    assert isinstance(STABLEHLO_MODULE_GRAPH_ISO.from_target(g_simple), Err)

  # 5. SASS & RDNA ISA <-> LogicalGraph CheckedIso
  sass_m = SASS_ISA_GRAPH_ISO.from_target(g_simple)
  assert isinstance(sass_m, Ok)
  assert isinstance(SASS_ISA_GRAPH_ISO.to_target(sass_m.value), Ok)
  rdna_m = RDNA_ISA_GRAPH_ISO.from_target(g_simple)
  assert isinstance(rdna_m, Ok)
  assert isinstance(RDNA_ISA_GRAPH_ISO.to_target(rdna_m.value), Ok)

  from ml_switcheroo.core.compiler.isa import IsaNode

  dummy_isa_mod: IsaModule[IsaNode] = IsaModule(statements=[IsaInstruction(opcode="NOP")])
  with monkeypatch.context() as mp:
    mp.setattr(NvidiaSassLifter, "lift", lambda *_a: (_ for _ in ()).throw(ValueError("sass lift")))
    mp.setattr(RdnaLifter, "lift", lambda *_a: (_ for _ in ()).throw(ValueError("rdna lift")))
    assert isinstance(SASS_ISA_GRAPH_ISO.to_target(dummy_isa_mod), Err)
    assert isinstance(RDNA_ISA_GRAPH_ISO.to_target(dummy_isa_mod), Err)
  with monkeypatch.context() as mp:
    mp.setattr(NvidiaSassBackend, "compile", lambda *_a: (_ for _ in ()).throw(ValueError("sass emit")))
    mp.setattr(RdnaBackend, "compile", lambda *_a: (_ for _ in ()).throw(ValueError("rdna emit")))
    assert isinstance(SASS_ISA_GRAPH_ISO.from_target(g_simple), Err)
    assert isinstance(RDNA_ISA_GRAPH_ISO.from_target(g_simple), Err)

  # 6. Dtype, parameter, and axis permutation CheckedIsos
  assert TORCH_TO_JAX_DTYPE_ISO.to_target("torch.float32") == Ok("jnp.float32")
  assert JAX_TO_TORCH_DTYPE_ISO.to_target("jnp.float32") == Ok("torch.float32")
  assert isinstance(TORCH_TO_JAX_DTYPE_ISO.to_target("torch.unknown"), Err)
  assert isinstance(TORCH_TO_JAX_DTYPE_ISO.from_target("jnp.unknown"), Err)
  from ml_switcheroo.semantics.casting import build_framework_to_canonical_dtype_iso

  assert isinstance(build_framework_to_canonical_dtype_iso("torch").from_target("not_a_dtype"), Err)

  arg_iso = build_argument_checked_iso(FrameworkVariant(api="jnp.sum", args={"axis": "dim", "keepdims": "keepdim"}))
  assert arg_iso.to_target({"dim": 1, "keepdim": True}) == Ok({"axis": 1, "keepdims": True})
  assert arg_iso.from_target({"axis": 1, "keepdims": True}) == Ok({"dim": 1, "keepdim": True})
  assert isinstance(arg_iso.to_target({"extra": 1}), Err)
  assert isinstance(arg_iso.from_target({"extra": 1}), Err)

  assert NCHW_TO_NHWC_SHAPE_ISO.to_target((2, 3, 8, 8)) == Ok((2, 8, 8, 3))
  assert NHWC_TO_NCHW_SHAPE_ISO.to_target((2, 8, 8, 3)) == Ok((2, 3, 8, 8))
  assert OIHW_TO_HWIO_WEIGHT_SHAPE_ISO.to_target((16, 3, 5, 5)) == Ok((5, 5, 3, 16))
  assert isinstance(NCHW_TO_NHWC_SHAPE_ISO.to_target((2, 3)), Err)
  assert isinstance(NCHW_TO_NHWC_SHAPE_ISO.from_target((2, 3)), Err)
  with pytest.raises(ValueError, match="Expected valid axis permutation"):
    build_axis_permutation_iso((0, 0, 2))


def test_compiler_typeclasses_and_bridge_100pct_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover every remaining branch in `compiler_typeclasses.py` and `compiler_bridge.py`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  from ml_switcheroo_compiler.backends.typeclasses import CodeEmitterDictionary
  from ml_switcheroo_compiler.core.errors import BackendEmitFault
  from ml_switcheroo_ir import Invalid, NonEmpty
  from ml_switcheroo_ir.validation.core import ValidationError

  import ml_switcheroo.core.compiler.backends.compiler_bridge as cb_mod
  import ml_switcheroo.core.compiler.compiler_typeclasses as ctc_mod
  from ml_switcheroo.core.tensor_core import ON_DEVICE_CORE_EAGER_DICT, OnDeviceTraceTensor
  from ml_switcheroo.types import PassName

  proven = _make_proven_acyclic()

  # 1. _coerce_pass_name fallback on empty/whitespace string and _render_pass_error fallback
  assert ctc_mod._coerce_pass_name("   ") == PassName("anonymous_pass")
  str_err_pass: ConformedTypedPass[AcyclicSortedPhase, AcyclicSortedPhase, str] = ConformedTypedPass(
    name=PassName("str_fail"),
    run_pass=lambda _p: Err("plain_str_error"),
  )
  from ml_switcheroo.core.monad import run_unit_compile_m

  str_step = run_unit_compile_m(str_err_pass.to_compile_m(proven))
  assert isinstance(str_step.outcome, Err)

  # 2. _is_ir_snapshot_manifest_dict branches + non-IR grounding pass & full pipeline branches
  assert ctc_mod._is_ir_snapshot_manifest_dict(None) is False
  assert ctc_mod._is_ir_snapshot_manifest_dict({"operations": []}) is True
  non_ir_ground = build_conformed_grounding_pass(snapshots_path={"ai.onnx": {"Input", "Relu"}})
  sharded_res = CONFORMED_SCHEMA_PROOF_PASS.and_then(CONFORMED_SHARDING_PROOF_PASS)(proven)
  assert isinstance(sharded_res, Ok)
  assert isinstance(non_ir_ground(sharded_res.value), Ok)
  assert isinstance(prove_conformed_full_pipeline(proven.thaw(), snapshots_path={"ai.onnx": {"Input", "Relu"}}), Ok)
  assert isinstance(prove_conformed_full_pipeline(proven.thaw(), snapshots_path="__empty_manifest__"), Err)

  # 3. _coerce_pytree_floats & _unflatten_frozen_tensor_archive & repeat register_traced_module_pytree
  non_empty_archive = FrozenTensorArchive.from_dict({"w": (1.0, 2.0)})
  ar_leaves, ar_td = tree_flatten(non_empty_archive)
  assert tree_unflatten(ar_td, ar_leaves) == non_empty_archive
  assert ctc_mod._coerce_pytree_floats(3.5) == (3.5,)
  assert ctc_mod._coerce_pytree_floats("not_float") == ()
  assert ctc_mod._unflatten_frozen_tensor_archive("non_tuple_aux", [[1.0]]).entries == (("param_0", (1.0,)),)

  class _DuplicatePyTreeMod:
    """Container registered twice to cover `is_registered_pytree_node(module_cls)` True branch."""

    def __init__(self, v: float) -> None:
      """Store `v`.

      Args:
          v: Scalar value.
      """
      self.v = v

  register_traced_module_pytree(
    _DuplicatePyTreeMod,
    flatten_fn=lambda m: ([m.v], None),
    unflatten_fn=lambda _aux, ch: _DuplicatePyTreeMod(float(ch[0]) if isinstance(ch[0], (int, float)) else 0.0),
  )
  register_traced_module_pytree(
    _DuplicatePyTreeMod,
    flatten_fn=lambda m: ([m.v], None),
    unflatten_fn=lambda _aux, ch: _DuplicatePyTreeMod(float(ch[0]) if isinstance(ch[0], (int, float)) else 0.0),
  )

  # 4. ConformedBackendWitness.emit_result catching CompilerError with domain_error populated
  domain_fault = BackendEmitFault(backend="webgpu", node_id=None, op_type=None, reason="emit boom")
  comp_err = CompilerError("boom", domain_error=domain_fault)
  key_res = parse_compiler_backend_key("webgpu")
  assert isinstance(key_res, Ok)
  witness_err = ConformedBackendWitness(
    backend_key=key_res.value,
    capabilities=frozenset(),
    code_emitter=CodeEmitterDictionary(generate_fn=lambda: (_ for _ in ()).throw(comp_err)),
  )
  assert witness_err.emit_result() == Err(CompilerDomainFault(error=domain_fault))

  # 5. Codec Ok roundtrips & decode_with_domain_codec Ok branch & evaluate_proven_graph_typeclass branches
  g_raw = proven.thaw()
  json_wire = CONFORMED_IR_JSON_CODEC.encode(g_raw)
  assert isinstance(CONFORMED_IR_JSON_CODEC.decode(json_wire), Ok)
  assert isinstance(decode_with_domain_codec(CONFORMED_IR_JSON_CODEC, json_wire), Ok)
  yaml_wire = CONFORMED_IR_YAML_CODEC.encode(g_raw)
  assert isinstance(CONFORMED_IR_YAML_CODEC.decode(yaml_wire), Ok)
  bytes_wire = CONFORMED_IR_BYTES_CODEC.encode(g_raw)
  assert isinstance(CONFORMED_IR_BYTES_CODEC.decode(bytes_wire), Ok)
  prov_wire = CONFORMED_PROVEN_ACYCLIC_JSON_CODEC.encode(proven)
  assert isinstance(CONFORMED_PROVEN_ACYCLIC_JSON_CODEC.decode(prov_wire), Ok)

  g_exp = LogicalGraph(
    name="EvalExp",
    nodes={
      "x": LogicalNode(id="x", op_type="Input"),
      "r": LogicalNode(id="r", op_type="Exp"),
    },
    inputs=["x"],
    outputs=["r"],
  )
  g_exp.add_edge("x", "r")
  prov_exp = prove_graph_acyclic(g_exp)
  assert isinstance(prov_exp, Ok)
  t_in = OnDeviceTraceTensor((2,), data=[0.0, 1.0])
  assert isinstance(evaluate_proven_graph_typeclass(prov_exp.value, {"x": t_in}, ON_DEVICE_CORE_EAGER_DICT), Ok)
  assert isinstance(evaluate_proven_graph_typeclass(prov_exp.value, {"": t_in}, ON_DEVICE_CORE_EAGER_DICT), Err)
  with monkeypatch.context() as mp:
    mp.setattr(ctc_mod, "evaluate_graph_with_typeclass", lambda *_a: Ok({"": t_in}))
    assert isinstance(evaluate_proven_graph_typeclass(prov_exp.value, {"x": t_in}, ON_DEVICE_CORE_EAGER_DICT), Err)

  # 6. CompilerGraphBackendAdapter.compile_proven_monadic schema Invalid branch
  from ml_switcheroo.core.monad import run_unit_compile_m

  adapter = CompilerGraphBackendAdapter(target="webgpu")
  with monkeypatch.context() as mp:
    mp.setattr(
      cb_mod,
      "validate_graph_schema",
      lambda _p: Invalid(errors=NonEmpty(head=ValidationError(node_id="x", attribute="op_type", message="bad schema"))),
    )
    mon_err = run_unit_compile_m(adapter.compile_proven_monadic(proven))
    assert isinstance(mon_err.outcome, Err)
    assert isinstance(mon_err.outcome.error, IrDomainFault)
    assert "// ml-switcheroo-compiler webgpu Kernel" in cb_mod.compile_proven_graph_with_backend(proven, "webgpu")
