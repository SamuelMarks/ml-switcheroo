"""Unit tests for `CompileM`, `CompileStepResult`, `DiagnosticLog`, and `DIAGNOSTIC_LOG_MONOID`."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path

import pytest
from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.dsl_variants import ImportReq
from ml_switcheroo.core.monad import (
  DIAGNOSTIC_LOG_MONOID,
  DIAGNOSTIC_LOG_SEMIGROUP,
  CompileError,
  CompileM,
  CompileStepResult,
  DiagnosticLog,
  combine_diagnostic_logs,
  kleisli_pipeline,
  lift_conversion_result,
  step_to_conversion_result,
)
from ml_switcheroo.core.runtime_models import RuntimeTraceReport
from ml_switcheroo.core.tracer import TraceEvent, TraceEventType, TraceLogger


@dataclasses.dataclass(frozen=True, slots=True)
class _SampleEnv:
  """Immutable test environment for `CompileM` Reader combinators.

  Attributes:
      multiplier: Integer factor used by sample computations.
      prefix: Prefix string used in warning messages.
  """

  multiplier: int = 2
  prefix: str = "root"


def test_diagnostic_log_monoid_and_renderers() -> None:
  """Verify `DiagnosticLog` helpers and `DIAGNOSTIC_LOG_MONOID` identity and associativity."""
  d_warn = Diagnostic(code="W1", severity=DiagnosticSeverity.WARNING, message="careful")
  d_err = Diagnostic(code="E1", severity=DiagnosticSeverity.ERROR, message="fatal")
  evt = TraceEvent(id="e1", type=TraceEventType.INSPECTION, timestamp=1.0, description="check")
  imp = ImportReq(module="jax.numpy", alias="jnp")

  log_a = DiagnosticLog(diagnostics=(d_warn,), trace_events=(evt,), required_imports=(imp,))
  log_b = DiagnosticLog(diagnostics=(d_err,))
  log_c = DiagnosticLog(required_imports=(ImportReq(module="flax"),))

  empty = DIAGNOSTIC_LOG_MONOID.empty()
  assert combine_diagnostic_logs(empty, log_a) == log_a
  assert DIAGNOSTIC_LOG_MONOID.combine(log_a, empty) == log_a
  assert DIAGNOSTIC_LOG_SEMIGROUP.combine(
    DIAGNOSTIC_LOG_SEMIGROUP.combine(log_a, log_b),
    log_c,
  ) == DIAGNOSTIC_LOG_SEMIGROUP.combine(
    log_a,
    DIAGNOSTIC_LOG_SEMIGROUP.combine(log_b, log_c),
  )

  merged = DIAGNOSTIC_LOG_MONOID.mconcat([log_a, log_b, log_c])
  assert merged.warning_messages() == ["[W1] careful"]
  assert merged.error_messages() == ["[E1] fatal"]


def test_compile_monad_combinators_and_error_short_circuit() -> None:
  """Verify `pure`, `fail`, `lift_result`, `ask`, `asks`, `local`, `tell`, `warn`, `map`, `map_err`, `and_then`, `zip_with`."""
  env = _SampleEnv(multiplier=3, prefix="outer")

  # pure + map + asks + zip_with
  m_val: CompileM[_SampleEnv, int, str] = CompileM[_SampleEnv, int, str].pure(4).map(lambda x: x + 1)
  m_mult: CompileM[_SampleEnv, int, str] = CompileM.asks(lambda e: e.multiplier)
  combined = m_val.zip_with(m_mult, lambda a, b: a * b)
  res = combined.run(env)
  assert res.is_ok is True
  assert res.is_err is False
  assert res.outcome == Ok(15)

  # ask + local + warn (both str and Diagnostic) + tell
  structured_diag = Diagnostic(code="STATIC", severity=DiagnosticSeverity.STATIC_SAFETY, message="shape")
  scoped_comp: CompileM[_SampleEnv, str, str] = (
    CompileM[_SampleEnv, None, str]
    .warn("hop1")
    .and_then(lambda _: CompileM[_SampleEnv, None, str].warn(structured_diag))
    .and_then(lambda _: CompileM[_SampleEnv, None, str].tell(DiagnosticLog(required_imports=(ImportReq(module="jax"),))))
    .and_then(lambda _: CompileM[_SampleEnv, _SampleEnv, str].ask())
    .map(lambda e: f"{e.prefix}:{e.multiplier}")
    .local(lambda e: dataclasses.replace(e, prefix="inner", multiplier=10))
  )
  scoped_res = scoped_comp.run(env)
  assert scoped_res.outcome == Ok("inner:10")
  assert len(scoped_res.log.diagnostics) == 2
  assert len(scoped_res.log.required_imports) == 1
  assert env.prefix == "outer"

  # lift_result + fail + map on Err + map_err + and_then short-circuit preserving prior log!
  prior_log = DiagnosticLog(
    diagnostics=(Diagnostic(code="W0", severity=DiagnosticSeverity.WARNING, message="before_fail"),)
  )
  failing: CompileM[_SampleEnv, int, str] = (
    CompileM[_SampleEnv, int, str]
    .lift_result(Ok(7), log=prior_log)
    .and_then(lambda _: CompileM[_SampleEnv, int, str].fail("boom"))
    .map(lambda x: x * 2)
    .and_then(lambda x: CompileM[_SampleEnv, int, str].pure(x + 1))
  )
  fail_res: CompileStepResult[int, str] = failing.run(env)
  assert fail_res.is_err is True
  assert fail_res.is_ok is False
  assert fail_res.outcome == Err("boom")
  assert fail_res.log.warning_messages() == ["[W0] before_fail"]

  mapped_err_ok = CompileM[_SampleEnv, int, str].pure(9).map_err(lambda e: f"wrapped:{e}").run(env)
  assert mapped_err_ok.outcome == Ok(9)

  explicit_fail_log = DiagnosticLog(
    diagnostics=(Diagnostic(code="W2", severity=DiagnosticSeverity.WARNING, message="explicit"),)
  )
  mapped_err_fail = (
    CompileM[_SampleEnv, int, str].fail("bad", log=explicit_fail_log).map_err(lambda e: f"wrapped:{e}").run(env)
  )
  assert mapped_err_fail.outcome == Err("wrapped:bad")
  assert mapped_err_fail.log.warning_messages() == ["[W2] explicit"]

  lifted_err: CompileStepResult[int, str] = CompileM[_SampleEnv, int, str].lift_result(Err("direct_err")).run(env)
  assert lifted_err.outcome == Err("direct_err")


def test_kleisli_pipeline_composition() -> None:
  """Verify `kleisli_pipeline` over empty, multi-step `Ok`, and mid-pipeline `Err` sequences."""
  env = _SampleEnv(multiplier=2)

  empty_steps: tuple[Callable[[int], CompileM[_SampleEnv, int, str]], ...] = ()
  empty_fn = kleisli_pipeline(empty_steps)
  assert empty_fn(10).run(env).outcome == Ok(10)

  def _add_one(x: int) -> CompileM[_SampleEnv, int, str]:
    """Increment `x` and emit a warning.

    Args:
        x: Input integer.

    Returns:
        Monadic step incrementing `x`.
    """
    return CompileM[_SampleEnv, None, str].warn(f"inc:{x}").map(lambda _: x + 1)

  def _scale(x: int) -> CompileM[_SampleEnv, int, str]:
    """Scale `x` by `env.multiplier`.

    Args:
        x: Input integer.

    Returns:
        Monadic step scaling `x`.
    """
    return CompileM.asks(lambda e: x * e.multiplier)

  def _abort(x: int) -> CompileM[_SampleEnv, int, str]:
    """Fail with an error referencing `x`.

    Args:
        x: Input integer.

    Returns:
        Failing monadic step.
    """
    return CompileM.fail(f"halt:{x}")

  ok_pipe = kleisli_pipeline([_add_one, _scale, _add_one])
  ok_res = ok_pipe(3).run(env)
  assert ok_res.outcome == Ok(9)
  assert ok_res.log.warning_messages() == ["[COMPILER_WARNING] inc:3", "[COMPILER_WARNING] inc:8"]

  err_pipe = kleisli_pipeline([_add_one, _abort, _scale])
  err_res = err_pipe(3).run(env)
  assert err_res.outcome == Err("halt:4")
  assert err_res.log.warning_messages() == ["[COMPILER_WARNING] inc:3"]


def test_lift_and_step_to_conversion_result_edge_cases() -> None:
  """Verify `lift_conversion_result` and `step_to_conversion_result` across Ok, degraded, Err, and tracer merging."""
  from unittest.mock import MagicMock

  from ml_switcheroo.core.conversion_result import ConversionResult

  rt1 = RuntimeTraceReport(executed=True)
  rt2 = RuntimeTraceReport(executed=False)
  env = _SampleEnv()

  evt1 = TraceEvent(id="evt-1", type=TraceEventType.INSPECTION, timestamp=1.0, description="hop1").model_dump()
  evt2 = TraceEvent(id="evt-2", type=TraceEventType.INSPECTION, timestamp=2.0, description="hop2").model_dump()

  hop1_res = ConversionResult(
    code="ir_code",
    success=True,
    errors=["escape_hatch_1"],
    warnings=["warn_1"],
    trace_events=[evt1],
    runtime_trace=rt1,
  )
  hop2_res = ConversionResult(
    code="target_code",
    success=True,
    warnings=["warn_2", "warn_1"],
    trace_events=[evt1, evt2],
    runtime_trace=rt2,
  )

  hop1_m: CompileM[_SampleEnv, str, CompileError] = lift_conversion_result(hop1_res)
  hop2_m: CompileM[_SampleEnv, str, CompileError] = lift_conversion_result(hop2_res)
  chained: CompileM[_SampleEnv, str, CompileError] = hop1_m.and_then(lambda _: hop2_m)
  step = chained.run(env)
  assert step.log.runtime_trace is rt2
  assert step.log.escape_hatch_messages() == ["escape_hatch_1"]

  real_tracer = TraceLogger()
  real_tracer.log_warning("phase_warn")
  materialized = step_to_conversion_result(step, tracer=real_tracer)
  assert materialized.success is True
  assert materialized.code == "target_code"
  assert materialized.warnings == ["warn_1", "warn_2"]
  assert materialized.errors == ["escape_hatch_1"]
  assert len(materialized.trace_events) == 3

  # Also test id-less dict event and non-list tracer.export() and tracer=None + Err outcome
  mock_tracer = MagicMock()
  mock_tracer.export.return_value = [{"id": "evt-1"}, {"no_id": 1}]
  mat_idless = step_to_conversion_result(step, tracer=mock_tracer)
  assert len(mat_idless.trace_events) == 3

  mock_non_list = MagicMock()
  mock_non_list.export.return_value = "opaque"
  assert step_to_conversion_result(step, tracer=mock_non_list).success is True

  fail_res = ConversionResult(code="partial", success=False, errors=["fatal_err"], warnings=["pre_warn"])
  fail_m: CompileM[_SampleEnv, str, CompileError] = lift_conversion_result(fail_res)
  fail_step = fail_m.run(env)
  mat_fail = step_to_conversion_result(fail_step, tracer=None)
  assert mat_fail.success is False
  assert mat_fail.errors == ["fatal_err"]
  assert mat_fail.warnings == ["pre_warn"]


def test_phase8_domain_compile_m_combinators_and_subsystems(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Cover all Phase 8 `CompileM[..., SwitcherooDomainError]` combinators, subsystem pipelines, and frozen ADTs.

  Args:
      tmp_path: Pytest temporary directory fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  import libcst as cst
  from ml_ecosystem_snapshots import SnapshotNotFoundFault
  from ml_switcheroo_compiler.core.errors import BackendEmitFault
  from ml_switcheroo_ir import IdentifierKind, IdentifierParseError, Invalid, NonEmpty, Valid

  from ml_switcheroo.cli.handlers.convert_weights import WeightScriptGenerator
  from ml_switcheroo.config import ParsedTomlSettings, RuntimeConfig
  from ml_switcheroo.core.conversion_result import ConversionResult
  from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef
  from ml_switcheroo.core.engine import ASTEngine
  from ml_switcheroo.core.hooks import HookContext, HookRegistry
  from ml_switcheroo.core.import_fixer import ImportFixer, ImportResolver, fix_imports_monadic
  from ml_switcheroo.core.monad import (
    interpret_cli_compile_m,
    lift_compiler_result,
    lift_domain_conversion_result,
    lift_ir_result,
    lift_snapshot_result,
    lift_validation_nonempty,
    run_unit_compile_m,
  )
  from ml_switcheroo.core.strategies import CompileEnv
  from ml_switcheroo.discovery.consensus import ConsensusEngine
  from ml_switcheroo.errors import (
    BatchDomainFault,
    CliConfigurationFault,
    CompilerDomainFault,
    IrDomainFault,
    SnapshotDomainFault,
    SwitcherooDomainError,
  )
  from ml_switcheroo.exceptions import ConfigurationError
  from ml_switcheroo.importers.array_api_reader import ArrayApiSpecImporter
  from ml_switcheroo.importers.nvidia_sass_reader import NvidiaSassSpecImporter
  from ml_switcheroo.importers.onnx_reader import OnnxSpecImporter
  from ml_switcheroo.importers.stablehlo_reader import StableHloSpecImporter
  from ml_switcheroo.ingestion import verified_pipeline as vp_mod
  from ml_switcheroo.ingestion.verified_pipeline import VerifiedIngestionError, VerifiedPipeline
  from ml_switcheroo.ingestion.visitors import extract_framework_ast_monadic
  from ml_switcheroo.plugins.utils import execute_plugin_hook_monadic
  from ml_switcheroo.semantics.manager import SemanticsManager
  from ml_switcheroo.semantics.merging import MergeEntryDescriptor, SemanticTier
  from ml_switcheroo.semantics.resolution import _LegacyResolveVariantProtocol, resolve_operation_record

  # 1. lift_ir_result, lift_snapshot_result, lift_compiler_result, lift_validation_nonempty
  assert run_unit_compile_m(lift_ir_result(Ok(7))).outcome == Ok(7)
  ir_err: CompileStepResult[int, SwitcherooDomainError] = run_unit_compile_m(
    lift_ir_result(Err(IdentifierParseError(kind=IdentifierKind.NODE_ID, raw_value="", reason="empty")))
  )
  assert isinstance(ir_err.outcome, Err)
  assert isinstance(ir_err.outcome.error, IrDomainFault)

  assert run_unit_compile_m(lift_snapshot_result(Ok("snap"))).outcome == Ok("snap")
  snap_err: CompileStepResult[str, SwitcherooDomainError] = run_unit_compile_m(
    lift_snapshot_result(Err(SnapshotNotFoundFault(target="torch", searched_paths=())))
  )
  assert isinstance(snap_err.outcome, Err)
  assert isinstance(snap_err.outcome.error, SnapshotDomainFault)

  assert run_unit_compile_m(lift_compiler_result(Ok("wgsl"))).outcome == Ok("wgsl")
  comp_err: CompileStepResult[str, SwitcherooDomainError] = run_unit_compile_m(
    lift_compiler_result(Err(BackendEmitFault(backend="webgpu", node_id=None, op_type=None, reason="fail")))
  )
  assert isinstance(comp_err.outcome, Err)
  assert isinstance(comp_err.outcome.error, CompilerDomainFault)

  val_ok = run_unit_compile_m(
    lift_validation_nonempty(
      Valid(value=42),
      lambda s: CliConfigurationFault(field_name="x", detail=str(s)),
    )
  )
  assert val_ok.outcome == Ok(42)

  val_err: CompileStepResult[int, SwitcherooDomainError] = run_unit_compile_m(
    lift_validation_nonempty(
      Invalid(errors=NonEmpty(head="e1", tail=("e2",))),
      lambda s: CliConfigurationFault(field_name="f", detail=str(s)),
      log=DiagnosticLog.of_warning("pre"),
    )
  )
  assert isinstance(val_err.outcome, Err)
  assert isinstance(val_err.outcome.error, BatchDomainFault)
  assert len(val_err.log.diagnostics) == 3

  # 2. lift_domain_conversion_result, ConversionResult.to_compile_m, step_to_conversion_result, interpret_cli_compile_m
  clean_conv = ConversionResult(code="y = x", success=True, errors=["esc"], warnings=["w1"])
  assert run_unit_compile_m(clean_conv.to_compile_m()).outcome == Ok("y = x")

  single_fail_conv = ConversionResult(code="bad", success=False, errors=["err_one"])
  single_step = run_unit_compile_m(lift_domain_conversion_result(single_fail_conv))
  assert isinstance(single_step.outcome, Err)
  assert step_to_conversion_result(single_step, partial_code="part").code == "part"

  multi_fail_conv = ConversionResult(code="bad", success=False, errors=["err_a", "err_b"])
  multi_step = run_unit_compile_m(lift_domain_conversion_result(multi_fail_conv))
  assert isinstance(multi_step.outcome, Err)
  assert len(step_to_conversion_result(multi_step).errors) == 2

  warns_seen: list[str] = []
  errs_seen: list[str] = []
  ok_cli: CompileM[None, int, SwitcherooDomainError] = (
    CompileM[None, None, SwitcherooDomainError].warn("cli_w").map(lambda _: 0)
  )
  assert interpret_cli_compile_m(ok_cli, warning_logger=warns_seen.append, error_logger=errs_seen.append) == 0
  assert len(warns_seen) == 1
  fail_cli: CompileM[None, int, SwitcherooDomainError] = CompileM.fail(
    CliConfigurationFault(field_name="k", detail="bad_k")
  )
  assert interpret_cli_compile_m(fail_cli, error_logger=errs_seen.append) == 1
  assert interpret_cli_compile_m(fail_cli) == 1
  assert any("bad_k" in m for m in errs_seen)

  # 3. ASTEngine.run_monadic & fix_imports_monadic
  sem = SemanticsManager.empty()
  eng = ASTEngine.from_options(semantics=sem, source="torch", target="jax")
  c_env = CompileEnv(engine=eng, tracer=TraceLogger(), hook_registry=HookRegistry())
  assert eng.run_monadic("x = 1\n").run(c_env).outcome == Ok("x = 1\n")
  with monkeypatch.context() as mp:
    mp.setattr(eng, "run", lambda *_a, **_kw: (_ for _ in ()).throw(ConfigurationError("bad inter")))
    assert isinstance(eng.run_monadic("x = 1\n").run(c_env).outcome, Err)

  plan = ImportResolver(sem).resolve(cst.parse_module("x = 1\n"), "jax")
  fixer = ImportFixer(plan=plan, source_frameworks={"torch"})
  assert isinstance(run_unit_compile_m(fix_imports_monadic(fixer)(cst.parse_module("x = 1\n"))).outcome, Ok)
  with monkeypatch.context() as mp:
    mp.setattr(cst.Module, "visit", lambda *_a: (_ for _ in ()).throw(ValueError("bad cst")))
    assert isinstance(run_unit_compile_m(fix_imports_monadic(fixer)(cst.parse_module("x = 1\n"))).outcome, Err)

  # 4. VerifiedPipeline.run_monadic & extract_framework_ast_monadic
  assert isinstance(VerifiedPipeline.run_monadic("def f(x):\n  return x\n").run(None).outcome, Ok)
  assert isinstance(VerifiedPipeline.run_monadic("def broken(:\n").run(None).outcome, Err)
  with monkeypatch.context() as mp:
    mp.setattr(
      vp_mod,
      "run_verified_pipeline",
      lambda _s: Ok(vp_mod.VerifiedIngestionSummary(ast_nodes=1, griffe_analysis=True, structural_normalized=True)),
    )
    assert VerifiedPipeline.run_monadic("x = 1").run(None).log.diagnostics == ()
    mp.setattr(
      vp_mod,
      "run_verified_pipeline",
      lambda _s: Err(VerifiedIngestionError(kind="missing_dependency", message="no cdd")),
    )
    assert isinstance(VerifiedPipeline.run_monadic("x = 1").run(None).outcome, Err)

  for dialect in ("torch", "keras", "jax", "mlx"):
    assert isinstance(
      extract_framework_ast_monadic("class M:\n  def forward(self, x):\n    self.w = 1\n    return x\n", dialect)
      .run(None)
      .outcome,
      Ok,
    )
  assert isinstance(extract_framework_ast_monadic("def (:\n", "torch").run(None).outcome, Err)
  assert isinstance(extract_framework_ast_monadic("x = 1\n", "unknown_dialect").run(None).outcome, Err)

  # 5. Importers, Discovery, Plugins, WeightScriptGenerator.generate_monadic
  onnx_imp = OnnxSpecImporter()
  missing_md = tmp_path / "missing.md"
  assert isinstance(onnx_imp.parse_file_monadic(missing_md).run(None).outcome, Err)
  empty_md = tmp_path / "empty.md"
  empty_md.write_text("# Empty\n", encoding="utf-8")
  assert isinstance(onnx_imp.parse_file_monadic(empty_md).run(None).outcome, Err)
  valid_onnx_md = tmp_path / "ops.md"
  valid_onnx_md.write_text('### <a name="Relu"></a><a name="relu">**Relu**</a>\n\nRelu op.\n', encoding="utf-8")
  assert isinstance(onnx_imp.parse_file_monadic(valid_onnx_md).run(None).outcome, Ok)

  from ml_switcheroo.cli.matrix import CompatibilityMatrix
  from ml_switcheroo.core.mlir.parser import MlirParser
  from ml_switcheroo.exceptions import SyntaxParseError

  assert isinstance(CompatibilityMatrix(sem).render_monadic().run(None).outcome, Ok)
  assert isinstance(MlirParser("module {}").parse_monadic().run(None).outcome, Ok)
  bad_mlir = MlirParser("module {")
  with monkeypatch.context() as mp:
    mp.setattr(bad_mlir, "parse", lambda: (_ for _ in ()).throw(SyntaxParseError("bad mlir")))
    assert isinstance(bad_mlir.parse_monadic().run(None).outcome, Err)

  shlo_imp = StableHloSpecImporter()
  assert isinstance(shlo_imp.parse_file_monadic(missing_md).run(None).outcome, Err)
  valid_shlo_md = tmp_path / "shlo.md"
  valid_shlo_md.write_text(
    "### `abs`\n\n#### Semantics\nAbs.\n\n#### Syntax\n```mlir\n%0 = stablehlo.abs %arg0 : tensor<f32>\n```\n",
    encoding="utf-8",
  )
  assert isinstance(shlo_imp.parse_file_monadic(valid_shlo_md).run(None).outcome, Ok)

  arr_imp = ArrayApiSpecImporter()
  assert isinstance(arr_imp.parse_snapshot_monadic(missing_md).run(None).outcome, Err)
  valid_arr_json = tmp_path / "array_api.json"
  valid_arr_json.write_text(
    '{"operations": {"abs": {"name": "abs", "params": [{"name": "x", "kind": "POSITIONAL_OR_KEYWORD"}]}}}',
    encoding="utf-8",
  )
  assert isinstance(arr_imp.parse_snapshot_monadic(valid_arr_json).run(None).outcome, Ok)

  sass_imp = NvidiaSassSpecImporter()
  assert isinstance(sass_imp.parse_file_monadic(missing_md).run(None).outcome, Err)
  valid_sass_html = tmp_path / "sass.html"
  valid_sass_html.write_text("<table><tbody><tr><td>FADD</td><td>FP32 Add</td></tr></tbody></table>", encoding="utf-8")
  assert isinstance(sass_imp.parse_file_monadic(valid_sass_html).run(None).outcome, Ok)

  ce = ConsensusEngine(["math", "nonexistent_pkg_xyz_999"])
  assert isinstance(ce.ingest_framework_monadic("math").run(None).outcome, Ok)
  assert isinstance(ce.ingest_framework_monadic("nonexistent_pkg_xyz_999").run(None).outcome, Err)
  disc_step = ce.discover_clusters_monadic().run(None)
  assert isinstance(disc_step.outcome, Ok)
  assert len(disc_step.log.diagnostics) == 1

  h_ctx = HookContext(semantics=sem, config=RuntimeConfig(source_framework="torch", target_framework="jax"))
  call_node = cst.parse_expression("foo(1)")
  assert isinstance(call_node, cst.Call)
  assert isinstance(execute_plugin_hook_monadic("p", "h", lambda n, _c: n, call_node, h_ctx).run(h_ctx).outcome, Ok)
  assert isinstance(
    execute_plugin_hook_monadic("p", "h", lambda _n, _c: (_ for _ in ()).throw(ValueError("boom")), call_node, h_ctx)
    .run(h_ctx)
    .outcome,
    Err,
  )

  w_gen = WeightScriptGenerator(sem, RuntimeConfig(source_framework="torch", target_framework="flax_nnx"))
  src_py = tmp_path / "model.py"
  src_py.write_text("x = 1\n", encoding="utf-8")
  out_py = tmp_path / "migrate.py"
  assert isinstance(w_gen.generate_monadic(src_py, out_py).run(None).outcome, Ok)
  assert isinstance(w_gen.generate_monadic(tmp_path / "nope.py", out_py).run(None).outcome, Err)

  # 6. ParsedTomlSettings nested list/dict & resolve_operation_record & MergeEntryDescriptor
  parsed_toml = ParsedTomlSettings.from_raw_toml(
    {
      "plugin_settings": {
        "nested": [1, {"k": "v", "none": None}, [2, [3]]],
        "top_dict": {"s": "val", "arr": [10, {"deep": 1}], "sub": {"x": True}},
      },
      "plugin_paths": "not_a_list",
    }
  )
  assert parsed_toml.plugin_paths == ()
  assert dict(parsed_toml.plugin_settings)["nested"] == (1, {"k": "v", "none": None}, (2, "[3]"))
  assert dict(parsed_toml.plugin_settings)["top_dict"] == {"s": "val", "arr": (10, "{'deep': 1}"), "sub": {"x": True}}
  assert ParsedTomlSettings.from_raw_toml({"plugin_settings": "bad"}).plugin_settings == ()

  assert MergeEntryDescriptor(op_name="Add", tier=SemanticTier.ARRAY_API).op_name == "Add"
  assert resolve_operation_record(None, "Add") is None
  sem_with_op = SemanticsManager.empty()
  op_add = OperationDef(
    operation="Add", description="add", std_args=["x", "y"], variants={"jax": FrameworkVariant(api="jnp.add")}
  )
  sem_with_op.operations["Add"] = op_add
  sem_with_op.data["Add"] = op_add.model_dump(by_alias=True, exclude_none=True)
  sem_with_op._reverse_index["jnp.add"] = ("Add", sem_with_op.data["Add"])
  assert resolve_operation_record(sem_with_op, "MissingOp") is None
  assert resolve_operation_record(sem_with_op, "Add") is not None
  rec_direct = resolve_operation_record(sem_with_op, "Add", target_framework="jax")
  assert rec_direct is not None
  assert rec_direct.target_variant is not None
  rec_by_api = resolve_operation_record(sem_with_op, "jnp.add", target_framework="torch")
  assert rec_by_api is not None
  assert rec_by_api.abstract_id == "Add"

  class _LegacySemStub:
    """Stub implementing `_DefinitionByIdProtocol` and `_LegacyResolveVariantProtocol`."""

    def get_definition_by_id(self, abstract_id: str) -> OperationDef | None:
      """Return `op_add` when `abstract_id == 'Add'`.

      Args:
          abstract_id: Lookup identifier.

      Returns:
          `OperationDef` or `None`.
      """
      return op_add if abstract_id == "Add" else None

    def resolve_variant(self, abstract_id: str, framework: str) -> FrameworkVariant | None:
      """Return fallback variant for `'mlx'`.

      Args:
          abstract_id: Operation ID.
          framework: Framework ID.

      Returns:
          `FrameworkVariant` or `None`.
      """
      if abstract_id == "Add" and framework == "mlx":
        return FrameworkVariant(api="mx.add")
      return None

  legacy_stub = _LegacySemStub()
  assert isinstance(legacy_stub, _LegacyResolveVariantProtocol)
  rec_leg = resolve_operation_record(legacy_stub, "Add", target_framework="mlx")
  assert rec_leg is not None
  assert rec_leg.target_variant is not None
