"""Unit tests for `CompileM`, `CompileStepResult`, `DiagnosticLog`, and `DIAGNOSTIC_LOG_MONOID`."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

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
  m_val: CompileM[_SampleEnv, int, str] = CompileM.pure(4).map(lambda x: x + 1)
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
    return CompileM.warn(f"inc:{x}").map(lambda _: x + 1)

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
