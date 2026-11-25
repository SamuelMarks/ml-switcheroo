"""Pure Compiler Monad Stack (`ReaderT Env (WriterT DiagnosticLog (Result E)) T`).

Provides immutable monoidal diagnostic/trace/import accumulation (`DiagnosticLog`
and `DIAGNOSTIC_LOG_MONOID`), outcome-preserving step results (`CompileStepResult`),
and the strictly typed `CompileM[Env, T, E]` effect stack with `Reader`, `Writer`,
`Applicative`, `Monad`, and Kleisli composition combinators.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Err, Monoid, Ok, Result, Semigroup
from pydantic import JsonValue

from ml_switcheroo.core.conversion_result import ConversionResult
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.dsl_variants import ImportReq
from ml_switcheroo.core.runtime_models import RuntimeTraceReport
from ml_switcheroo.core.tracer import TraceEvent, TraceLogger

_Env = typing.TypeVar("_Env")
_T = typing.TypeVar("_T")
_U = typing.TypeVar("_U")
_V = typing.TypeVar("_V")
_E = typing.TypeVar("_E")
_F = typing.TypeVar("_F")
_T_co = typing.TypeVar("_T_co", covariant=True)
_E_co = typing.TypeVar("_E_co", covariant=True)


@dataclasses.dataclass(frozen=True, slots=True)
class DiagnosticLog:
  """Immutable monoidal writer log of compiler diagnostics, trace events, and required imports.

  Attributes:
      diagnostics: Ordered tuple of structured `Diagnostic` records.
      trace_events: Ordered tuple of structured `TraceEvent` records.
      required_imports: Ordered tuple of `ImportReq` specifications requested by rewrites.
      runtime_trace: Optional latest `RuntimeTraceReport` (`Data.Monoid.Last` monoid).
  """

  diagnostics: tuple[Diagnostic, ...] = ()
  trace_events: tuple[TraceEvent, ...] = ()
  required_imports: tuple[ImportReq, ...] = ()
  runtime_trace: RuntimeTraceReport | None = None

  def warning_messages(self) -> list[str]:
    """Render all `WARNING` and `STATIC_SAFETY` diagnostics into formatted strings in emission order.

    Returns:
        List of formatted warning strings.
    """
    return [
      d.format_message()
      for d in self.diagnostics
      if d.severity in (DiagnosticSeverity.WARNING, DiagnosticSeverity.STATIC_SAFETY)
    ]

  def escape_hatch_messages(self) -> list[str]:
    """Render all `ESCAPE_HATCH` diagnostics into formatted strings in emission order.

    Returns:
        List of formatted escape-hatch / non-fatal degradation messages.
    """
    return [d.format_message() for d in self.diagnostics if d.severity == DiagnosticSeverity.ESCAPE_HATCH]

  def error_messages(self) -> list[str]:
    """Render all `ERROR`-severity diagnostics into formatted error strings in emission order.

    Returns:
        List of formatted error strings.
    """
    return [d.format_message() for d in self.diagnostics if d.severity == DiagnosticSeverity.ERROR]


def combine_diagnostic_logs(lhs: DiagnosticLog, rhs: DiagnosticLog) -> DiagnosticLog:
  """Associatively concatenate two `DiagnosticLog` values left-to-right.

  Args:
      lhs: Left `DiagnosticLog` operand.
      rhs: Right `DiagnosticLog` operand.

  Returns:
      Combined `DiagnosticLog` preserving deterministic emission order.
  """
  return DiagnosticLog(
    diagnostics=lhs.diagnostics + rhs.diagnostics,
    trace_events=lhs.trace_events + rhs.trace_events,
    required_imports=lhs.required_imports + rhs.required_imports,
    runtime_trace=rhs.runtime_trace if rhs.runtime_trace is not None else lhs.runtime_trace,
  )


DIAGNOSTIC_LOG_SEMIGROUP: Semigroup[DiagnosticLog] = Semigroup(combine=combine_diagnostic_logs)
DIAGNOSTIC_LOG_MONOID: Monoid[DiagnosticLog] = Monoid(
  empty=DiagnosticLog,
  semigroup=DIAGNOSTIC_LOG_SEMIGROUP,
)


@dataclasses.dataclass(frozen=True, slots=True)
class CompileStepResult(typing.Generic[_T_co, _E_co]):
  """Result of running a `CompileM` computation, preserving `DiagnosticLog` on both `Ok` and `Err`.

  Attributes:
      outcome: `Ok(value)` on success or `Err(error)` on failure.
      log: Accumulated `DiagnosticLog` up to the point of completion or short-circuit.
  """

  outcome: Result[_E_co, _T_co]
  log: DiagnosticLog = dataclasses.field(default_factory=DiagnosticLog)

  @property
  def is_ok(self) -> bool:
    """Return `True` when `self.outcome` is `Ok`.

    Returns:
        Boolean indicating success.
    """
    return isinstance(self.outcome, Ok)

  @property
  def is_err(self) -> bool:
    """Return `True` when `self.outcome` is `Err`.

    Returns:
        Boolean indicating failure.
    """
    return isinstance(self.outcome, Err)


@dataclasses.dataclass(frozen=True, slots=True)
class CompileM(typing.Generic[_Env, _T, _E]):
  """Pure compiler monad `Env -> CompileStepResult[T, E]`.

  Models `ReaderT Env (WriterT DiagnosticLog (Result E)) T` while preserving
  accumulated `DiagnosticLog` entries across both `Ok` and `Err` outcomes.

  Attributes:
      _runner: Pure callable executing the computation against an immutable `Env`.
  """

  _runner: Callable[[_Env], CompileStepResult[_T, _E]]

  def run(self, env: _Env) -> CompileStepResult[_T, _E]:
    """Execute this monadic computation with reader environment `env`.

    Args:
        env: Immutable compiler reader environment.

    Returns:
        `CompileStepResult[T, E]` containing `Ok`/`Err` outcome and accumulated `DiagnosticLog`.
    """
    return self._runner(env)

  @classmethod
  def pure(cls, value: _T) -> CompileM[_Env, _T, _E]:
    """Lift a pure value into `CompileM` with an empty `DiagnosticLog`.

    Args:
        value: Value to wrap in `Ok`.

    Returns:
        `CompileM` computation returning `Ok(value)` and `DiagnosticLog()`.
    """
    return CompileM(lambda _env: CompileStepResult(outcome=Ok(value), log=DIAGNOSTIC_LOG_MONOID.empty()))

  @classmethod
  def fail(cls, error: _E, log: DiagnosticLog | None = None) -> CompileM[_Env, _T, _E]:
    """Construct a failing `CompileM` computation carrying `Err(error)` and optional `log`.

    Args:
        error: Typed error payload.
        log: Optional `DiagnosticLog` accumulated prior to failure.

    Returns:
        `CompileM` computation returning `Err(error)`.
    """
    resolved_log = log if log is not None else DIAGNOSTIC_LOG_MONOID.empty()
    return CompileM(lambda _env: CompileStepResult(outcome=Err(error), log=resolved_log))

  @classmethod
  def lift_result(cls, result: Result[_E, _T], log: DiagnosticLog | None = None) -> CompileM[_Env, _T, _E]:
    """Lift a `Result[E, T]` and optional `DiagnosticLog` into `CompileM`.

    Args:
        result: `Ok(value)` or `Err(error)` outcome to lift.
        log: Optional initial `DiagnosticLog` to attach.

    Returns:
        `CompileM` computation yielding `result` and `log`.
    """
    resolved_log = log if log is not None else DIAGNOSTIC_LOG_MONOID.empty()
    return CompileM(lambda _env: CompileStepResult(outcome=result, log=resolved_log))

  @classmethod
  def ask(cls) -> CompileM[_Env, _Env, _E]:
    """Read the current immutable compiler environment `Env`.

    Returns:
        `CompileM` yielding the current `Env`.
    """
    return CompileM(lambda env: CompileStepResult(outcome=Ok(env), log=DIAGNOSTIC_LOG_MONOID.empty()))

  @classmethod
  def asks(cls, selector: Callable[[_Env], _U]) -> CompileM[_Env, _U, _E]:
    """Project a value from the current compiler environment `Env` via `selector`.

    Args:
        selector: Pure projection function `Env -> U`.

    Returns:
        `CompileM` yielding `selector(env)`.
    """
    return CompileM(lambda env: CompileStepResult(outcome=Ok(selector(env)), log=DIAGNOSTIC_LOG_MONOID.empty()))

  @classmethod
  def tell(cls, log: DiagnosticLog) -> CompileM[_Env, None, _E]:
    """Append `log` to the monoidal writer output.

    Args:
        log: `DiagnosticLog` entries to append.

    Returns:
        `CompileM` yielding `Ok(None)` with `log`.
    """
    return CompileM(lambda _env: CompileStepResult(outcome=Ok(None), log=log))

  @classmethod
  def warn(
    cls,
    diagnostic: Diagnostic | str,
    *,
    code: str = "COMPILER_WARNING",
    severity: DiagnosticSeverity = DiagnosticSeverity.WARNING,
  ) -> CompileM[_Env, None, _E]:
    """Emit a single warning or structured `Diagnostic` into the writer log.

    Args:
        diagnostic: Structured `Diagnostic` or plain warning message string.
        code: Diagnostic code used when `diagnostic` is a plain `str`.
        severity: Diagnostic severity used when `diagnostic` is a plain `str`.

    Returns:
        `CompileM` yielding `Ok(None)` with the single-diagnostic `DiagnosticLog`.
    """
    entry = (
      diagnostic if isinstance(diagnostic, Diagnostic) else Diagnostic(code=code, severity=severity, message=diagnostic)
    )
    return cls.tell(DiagnosticLog(diagnostics=(entry,)))

  def local(self, modify: Callable[[_Env], _Env]) -> CompileM[_Env, _T, _E]:
    """Execute `self` inside a lexically scoped modified environment `modify(env)`.

    Args:
        modify: Pure function deriving the scoped child environment from `env`.

    Returns:
        `CompileM` running `self` under `modify(env)` without mutating outer environments.
    """
    return CompileM(lambda env: self._runner(modify(env)))

  def map(self, fn: Callable[[_T], _U]) -> CompileM[_Env, _U, _E]:
    """Transform a successful `Ok(value)` via `fn` while preserving `DiagnosticLog`.

    Args:
        fn: Pure function `T -> U`.

    Returns:
        Mapped `CompileM[Env, U, E]`.
    """

    def _mapped(env: _Env) -> CompileStepResult[_U, _E]:
      """Run `self` under `env` and apply `fn` on `Ok`.

      Args:
          env: Immutable compiler reader environment.

      Returns:
          Mapped `CompileStepResult[_U, _E]`.
      """
      step = self._runner(env)
      if isinstance(step.outcome, Ok):
        return CompileStepResult(outcome=Ok(fn(step.outcome.value)), log=step.log)
      return CompileStepResult(outcome=Err(step.outcome.error), log=step.log)

    return CompileM(_mapped)

  def map_err(self, fn: Callable[[_E], _F]) -> CompileM[_Env, _T, _F]:
    """Transform a failing `Err(error)` via `fn` while preserving `DiagnosticLog`.

    Args:
        fn: Pure error-mapping function `E -> F`.

    Returns:
        Error-mapped `CompileM[Env, T, F]`.
    """

    def _mapped_err(env: _Env) -> CompileStepResult[_T, _F]:
      """Run `self` under `env` and apply `fn` on `Err`.

      Args:
          env: Immutable compiler reader environment.

      Returns:
          Error-mapped `CompileStepResult[_T, _F]`.
      """
      step = self._runner(env)
      if isinstance(step.outcome, Err):
        return CompileStepResult(outcome=Err(fn(step.outcome.error)), log=step.log)
      return CompileStepResult(outcome=Ok(step.outcome.value), log=step.log)

    return CompileM(_mapped_err)

  def and_then(self, fn: Callable[[_T], CompileM[_Env, _U, _E]]) -> CompileM[_Env, _U, _E]:
    """Monadic bind (`>>=`): sequence `fn` on `Ok`, monoidally concatenating `DiagnosticLog`s.

    Args:
        fn: Kleisli arrow `T -> CompileM[Env, U, E]`.

    Returns:
        Sequenced `CompileM[Env, U, E]` preserving logs across hops and short-circuits.
    """

    def _bound(env: _Env) -> CompileStepResult[_U, _E]:
      """Run `self` then `fn` under `env`, combining writer logs via `DIAGNOSTIC_LOG_MONOID`.

      Args:
          env: Immutable compiler reader environment.

      Returns:
          Combined `CompileStepResult[_U, _E]`.
      """
      first = self._runner(env)
      if isinstance(first.outcome, Err):
        return CompileStepResult(outcome=Err(first.outcome.error), log=first.log)
      second = fn(first.outcome.value).run(env)
      merged_log = DIAGNOSTIC_LOG_MONOID.combine(first.log, second.log)
      return CompileStepResult(outcome=second.outcome, log=merged_log)

    return CompileM(_bound)

  def zip_with(
    self,
    other: CompileM[_Env, _U, _E],
    fn: Callable[[_T, _U], _V],
  ) -> CompileM[_Env, _V, _E]:
    """Applicative combination of `self` and `other` via `fn`, concatenating `DiagnosticLog`s.

    Args:
        other: Second `CompileM` computation.
        fn: Binary combiner `(T, U) -> V`.

    Returns:
        Combined `CompileM[Env, V, E]`.
    """
    return self.and_then(lambda lhs_val: other.map(lambda rhs_val: fn(lhs_val, rhs_val)))


def kleisli_pipeline(
  steps: Sequence[Callable[[_T], CompileM[_Env, _T, _E]]],
) -> Callable[[_T], CompileM[_Env, _T, _E]]:
  """Compose a sequence of homogeneous Kleisli passes `T -> CompileM[Env, T, E]` left-to-right.

  Args:
      steps: Ordered sequence of monadic pass functions.

  Returns:
      Composed Kleisli arrow threading values and `DiagnosticLog`s across all steps.
  """
  frozen_steps = tuple(steps)

  def _composed(initial: _T) -> CompileM[_Env, _T, _E]:
    """Thread `initial` sequentially through `frozen_steps` via `CompileM.and_then`.

    Args:
        initial: Initial pipeline input value.

    Returns:
        Sequenced `CompileM` computation.
    """
    acc: CompileM[_Env, _T, _E] = CompileM[_Env, _T, _E].pure(initial)
    for step in frozen_steps:
      acc = acc.and_then(step)
    return acc

  return _composed


@dataclasses.dataclass(frozen=True, slots=True)
class CompileError:
  """Immutable error payload returned by failing `CompileM` pipeline steps.

  Attributes:
      errors: Tuple of fatal error messages.
      partial_code: Optional partial or original source code buffer.
  """

  errors: tuple[str, ...]
  partial_code: str = ""


def lift_conversion_result(result: ConversionResult) -> CompileM[_Env, str, CompileError]:
  """Lift a `ConversionResult` into `CompileM`, capturing warnings, escape hatches, and traces in `DiagnosticLog`.

  Args:
      result: Completed single-hop `ConversionResult`.

  Returns:
      `CompileM[Env, str, CompileError]` preserving all diagnostics and trace events.
  """
  diags: list[Diagnostic] = []
  if result.success:
    diags.extend(Diagnostic(code="", severity=DiagnosticSeverity.ESCAPE_HATCH, message=err) for err in result.errors)
  diags.extend(Diagnostic(code="", severity=DiagnosticSeverity.WARNING, message=warn) for warn in result.warnings)

  parsed_events = tuple(TraceEvent.model_validate(evt) for evt in result.trace_events)
  log = DiagnosticLog(
    diagnostics=tuple(diags),
    trace_events=parsed_events,
    runtime_trace=result.runtime_trace,
  )
  if not result.success:
    return CompileM[_Env, str, CompileError].fail(
      CompileError(errors=tuple(result.errors), partial_code=result.code),
      log=log,
    )
  return CompileM[_Env, str, CompileError].lift_result(Ok(result.code), log=log)


def step_to_conversion_result(
  step: CompileStepResult[str, CompileError],
  tracer: TraceLogger | None = None,
) -> ConversionResult:
  """Materialize a `CompileStepResult[str, CompileError]` into a canonical `ConversionResult`.

  Args:
      step: Completed monadic step outcome and accumulated `DiagnosticLog`.
      tracer: Optional active `TraceLogger` whose exported phase events are merged deduplicated by `id`.

  Returns:
      `ConversionResult` preserving all multi-hop warnings, escape-hatch errors, and trace events.
  """
  seen_ids: set[str] = set()
  merged_traces: list[dict[str, JsonValue]] = []
  for evt in step.log.trace_events:
    if evt.id not in seen_ids:
      seen_ids.add(evt.id)
      merged_traces.append(evt.model_dump())

  if tracer is not None:
    exported = tracer.export()
    if isinstance(exported, list):
      for raw_evt in exported:
        evt_id = raw_evt.get("id")
        if isinstance(evt_id, str):
          if evt_id not in seen_ids:
            seen_ids.add(evt_id)
            merged_traces.append(raw_evt)
        else:
          merged_traces.append(raw_evt)

  warnings = list(dict.fromkeys(step.log.warning_messages()))
  if isinstance(step.outcome, Ok):
    return ConversionResult(
      code=step.outcome.value,
      success=True,
      errors=step.log.escape_hatch_messages(),
      warnings=warnings,
      trace_events=merged_traces,
      runtime_trace=step.log.runtime_trace,
    )

  err = step.outcome.error
  return ConversionResult(
    code=err.partial_code,
    success=False,
    errors=list(err.errors),
    warnings=warnings,
    trace_events=merged_traces,
    runtime_trace=step.log.runtime_trace,
  )


__all__ = [
  "DIAGNOSTIC_LOG_MONOID",
  "DIAGNOSTIC_LOG_SEMIGROUP",
  "CompileError",
  "CompileM",
  "CompileStepResult",
  "DiagnosticLog",
  "combine_diagnostic_logs",
  "kleisli_pipeline",
  "lift_conversion_result",
  "step_to_conversion_result",
]
