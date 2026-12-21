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

import typing_extensions
from ml_ecosystem_snapshots.errors import SnapshotDomainError
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Err, IrDomainError, Monoid, NonEmpty, Ok, Result, Semigroup, Valid, Validation
from pydantic import JsonValue

from ml_switcheroo.core.conversion_result import ConversionResult
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.dsl_variants import ImportReq
from ml_switcheroo.core.runtime_models import RuntimeTraceReport
from ml_switcheroo.core.tracer import TraceEvent, TraceLogger
from ml_switcheroo.errors import (
  SWITCHEROO_DOMAIN_ERROR_PRETTY,
  BatchDomainFault,
  CompilerDomainFault,
  CstSyntaxFault,
  IrDomainFault,
  SnapshotDomainFault,
  SwitcherooDomainError,
  format_switcheroo_error,
)

_Env = typing.TypeVar("_Env")
_T = typing.TypeVar("_T")
_U = typing.TypeVar("_U")
_V = typing.TypeVar("_V")
_E = typing_extensions.TypeVar("_E", default=SwitcherooDomainError)
_F = typing.TypeVar("_F")
_VErrT = typing.TypeVar("_VErrT")
_T_co = typing.TypeVar("_T_co", covariant=True)
_E_co = typing_extensions.TypeVar("_E_co", covariant=True, default=SwitcherooDomainError)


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

  @classmethod
  def of_warning(
    cls,
    message: str,
    *,
    code: str = "COMPILER_WARNING",
    severity: DiagnosticSeverity = DiagnosticSeverity.WARNING,
  ) -> DiagnosticLog:
    """Construct a single-entry ``DiagnosticLog`` carrying one warning ``Diagnostic``.

    Args:
        message: Human-readable warning message.
        code: Diagnostic code tag.
        severity: Diagnostic severity level (defaults to ``DiagnosticSeverity.WARNING``).

    Returns:
        ``DiagnosticLog`` containing the single ``Diagnostic``.
    """
    return cls(diagnostics=(Diagnostic(code=code, severity=severity, message=message),))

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
    """Monadic bind (``>>=``): sequence ``fn`` on ``Ok``, monoidally concatenating ``DiagnosticLog`` entries.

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
    """Applicative combination of ``self`` and ``other`` via ``fn``, concatenating ``DiagnosticLog`` entries.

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
      Composed Kleisli arrow threading values and ``DiagnosticLog`` entries across all steps.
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


def _append_error_diag(
  base_log: DiagnosticLog | None,
  code: str,
  err: SwitcherooDomainError,
) -> DiagnosticLog:
  """Append a structured error ``Diagnostic`` for ``err`` onto ``base_log`` via ``DIAGNOSTIC_LOG_MONOID``.

  Args:
      base_log: Optional initial ``DiagnosticLog``.
      code: Diagnostic code tag.
      err: ``SwitcherooDomainError`` instance to format.

  Returns:
      Combined ``DiagnosticLog``.
  """
  prefix = base_log if base_log is not None else DIAGNOSTIC_LOG_MONOID.empty()
  diag = Diagnostic(
    code=code,
    severity=DiagnosticSeverity.ERROR,
    message=format_switcheroo_error(err),
  )
  return DIAGNOSTIC_LOG_MONOID.combine(prefix, DiagnosticLog(diagnostics=(diag,)))


def lift_ir_result(
  result: Result[IrDomainError, _T],
  log: DiagnosticLog | None = None,
) -> CompileM[_Env, _T, SwitcherooDomainError]:
  """Lift an ``ml_switcheroo_ir`` ``Result[IrDomainError, _T]`` into ``CompileM[Env, _T, SwitcherooDomainError]``.

  Args:
      result: Upstream IR ``Result``.
      log: Optional initial ``DiagnosticLog``.

  Returns:
      ``CompileM`` yielding ``Ok(_T)`` or failing with ``IrDomainFault`` and recorded ``Diagnostic``.
  """
  if isinstance(result, Ok):
    return CompileM[_Env, _T, SwitcherooDomainError].lift_result(Ok(result.value), log=log)
  fault = IrDomainFault(error=result.error)
  return CompileM[_Env, _T, SwitcherooDomainError].fail(fault, log=_append_error_diag(log, "IR_DOMAIN_FAULT", fault))


def lift_snapshot_result(
  result: Result[SnapshotDomainError, _T],
  log: DiagnosticLog | None = None,
) -> CompileM[_Env, _T, SwitcherooDomainError]:
  """Lift an ``ml_ecosystem_snapshots`` ``Result[SnapshotDomainError, _T]`` into ``CompileM[Env, _T, SwitcherooDomainError]``.

  Args:
      result: Upstream snapshot ``Result``.
      log: Optional initial ``DiagnosticLog``.

  Returns:
      ``CompileM`` yielding ``Ok(_T)`` or failing with ``SnapshotDomainFault`` and recorded ``Diagnostic``.
  """
  if isinstance(result, Ok):
    return CompileM[_Env, _T, SwitcherooDomainError].lift_result(Ok(result.value), log=log)
  fault = SnapshotDomainFault(error=result.error)
  return CompileM[_Env, _T, SwitcherooDomainError].fail(
    fault, log=_append_error_diag(log, "SNAPSHOT_DOMAIN_FAULT", fault)
  )


def lift_compiler_result(
  result: Result[CompilerDomainError, _T],
  log: DiagnosticLog | None = None,
) -> CompileM[_Env, _T, SwitcherooDomainError]:
  """Lift an ``ml_switcheroo_compiler`` ``Result[CompilerDomainError, _T]`` into ``CompileM[Env, _T, SwitcherooDomainError]``.

  Args:
      result: Upstream compiler ``Result``.
      log: Optional initial ``DiagnosticLog``.

  Returns:
      ``CompileM`` yielding ``Ok(_T)`` or failing with ``CompilerDomainFault`` and recorded ``Diagnostic``.
  """
  if isinstance(result, Ok):
    return CompileM[_Env, _T, SwitcherooDomainError].lift_result(Ok(result.value), log=log)
  fault = CompilerDomainFault(error=result.error)
  return CompileM[_Env, _T, SwitcherooDomainError].fail(
    fault, log=_append_error_diag(log, "COMPILER_DOMAIN_FAULT", fault)
  )


def lift_validation_nonempty(
  validation: Validation[NonEmpty[_VErrT], _T],
  lift_error: Callable[[_VErrT], SwitcherooDomainError],
  *,
  code: str = "BATCH_VALIDATION_FAULT",
  log: DiagnosticLog | None = None,
) -> CompileM[_Env, _T, SwitcherooDomainError]:
  """Lift ``Validation[NonEmpty[_VErrT], _T]`` into ``CompileM[Env, _T, SwitcherooDomainError]`` preserving all batch diagnostics.

  Args:
      validation: Applicative ``Validation`` carrying ``Valid(_T)`` or ``Invalid(NonEmpty[_VErrT])``.
      lift_error: Pure mapper lifting each ``_VErrT`` element into ``SwitcherooDomainError``.
      code: Diagnostic code tag attached to each batch ``Diagnostic`` entry.
      log: Optional initial ``DiagnosticLog`` combined via ``DIAGNOSTIC_LOG_MONOID``.

  Returns:
      ``CompileM`` yielding ``Ok(_T)`` on ``Valid`` or failing with ``BatchDomainFault`` and all batch diagnostics.
  """
  if isinstance(validation, Valid):
    return CompileM[_Env, _T, SwitcherooDomainError].lift_result(Ok(validation.value), log=log)

  mapped_head = lift_error(validation.errors.head)
  mapped_tail = tuple(lift_error(item) for item in validation.errors.tail)
  nonempty_faults: NonEmpty[SwitcherooDomainError] = NonEmpty(head=mapped_head, tail=mapped_tail)
  batch_diags = tuple(
    Diagnostic(code=code, severity=DiagnosticSeverity.ERROR, message=format_switcheroo_error(item))
    for item in nonempty_faults.to_tuple()
  )
  prefix = log if log is not None else DIAGNOSTIC_LOG_MONOID.empty()
  merged_log = DIAGNOSTIC_LOG_MONOID.combine(prefix, DiagnosticLog(diagnostics=batch_diags))
  return CompileM[_Env, _T, SwitcherooDomainError].fail(BatchDomainFault(errors=nonempty_faults), log=merged_log)


def _flatten_domain_error_messages(err: SwitcherooDomainError) -> list[str]:
  """Render ``err`` (recursively expanding ``BatchDomainFault``) into ``SWITCHEROO_DOMAIN_ERROR_PRETTY`` strings.

  Args:
      err: ``SwitcherooDomainError`` to flatten.

  Returns:
      Non-empty list of formatted error strings.
  """
  if isinstance(err, BatchDomainFault):
    out: list[str] = []
    for item in err.errors.to_tuple():
      out.extend(_flatten_domain_error_messages(item))
    return out
  return [SWITCHEROO_DOMAIN_ERROR_PRETTY.render(err)]


def lift_domain_conversion_result(
  result: ConversionResult,
  *,
  source_path: str | None = None,
) -> CompileM[_Env, str, SwitcherooDomainError]:
  """Lift a ``ConversionResult`` into ``CompileM[Env, str, SwitcherooDomainError]``.

  Args:
      result: Completed single-hop ``ConversionResult``.
      source_path: Optional source file path attached on failure.

  Returns:
      ``CompileM[Env, str, SwitcherooDomainError]`` preserving warnings, escape hatches, and trace events.
  """
  diags: list[Diagnostic] = []
  if result.success:
    diags.extend(Diagnostic(code="", severity=DiagnosticSeverity.ESCAPE_HATCH, message=err) for err in result.errors)
  else:
    diags.extend(
      Diagnostic(code="CONVERSION_ERROR", severity=DiagnosticSeverity.ERROR, message=err) for err in result.errors
    )
  diags.extend(Diagnostic(code="", severity=DiagnosticSeverity.WARNING, message=warn) for warn in result.warnings)

  parsed_events = tuple(TraceEvent.model_validate(evt) for evt in result.trace_events)
  log = DiagnosticLog(
    diagnostics=tuple(diags),
    trace_events=parsed_events,
    runtime_trace=result.runtime_trace,
  )
  if not result.success:
    faults = [
      CstSyntaxFault(source_path=source_path, line=None, column=None, detail=msg)
      for msg in (result.errors if result.errors else ["Conversion failed"])
    ]
    domain_err: SwitcherooDomainError = (
      faults[0] if len(faults) == 1 else BatchDomainFault(errors=NonEmpty(head=faults[0], tail=tuple(faults[1:])))
    )
    return CompileM[_Env, str, SwitcherooDomainError].fail(domain_err, log=log)
  return CompileM[_Env, str, SwitcherooDomainError].lift_result(Ok(result.code), log=log)


def run_unit_compile_m(comp: CompileM[None, _T, _E]) -> CompileStepResult[_T, _E]:
  """Execute an environment-free ``CompileM[None, _T, _E]`` computation under ``None``.

  Args:
      comp: ``CompileM`` computation parameterized over unit environment ``None``.

  Returns:
      ``CompileStepResult[_T, _E]`` containing ``Ok``/``Err`` outcome and ``DiagnosticLog``.
  """
  return comp.run(None)


def interpret_cli_compile_m(
  comp: CompileM[None, int, SwitcherooDomainError],
  *,
  error_logger: Callable[[str], None] | None = None,
  warning_logger: Callable[[str], None] | None = None,
) -> int:
  """Interpret a ``CompileM[None, int, SwitcherooDomainError]`` computation at the outermost CLI boundary.

  Args:
      comp: Pure CLI ``CompileM`` computation yielding an integer exit code.
      error_logger: Optional sink receiving ``SWITCHEROO_DOMAIN_ERROR_PRETTY`` messages on ``Err``.
      warning_logger: Optional sink receiving accumulated warning messages from ``DiagnosticLog``.

  Returns:
      Exit code ``0`` (or ``Ok`` code) on success, ``1`` on ``Err(SwitcherooDomainError)``.
  """
  step = comp.run(None)
  if warning_logger is not None:
    for warn_msg in dict.fromkeys(step.log.warning_messages()):
      warning_logger(warn_msg)
  if isinstance(step.outcome, Ok):
    return step.outcome.value
  if error_logger is not None:
    for err_msg in _flatten_domain_error_messages(step.outcome.error):
      error_logger(err_msg)
  return 1


def step_to_conversion_result(
  step: CompileStepResult[str, CompileError | SwitcherooDomainError],
  tracer: TraceLogger | None = None,
  *,
  partial_code: str = "",
) -> ConversionResult:
  """Materialize a ``CompileStepResult[str, CompileError | SwitcherooDomainError]`` into a ``ConversionResult``.

  Args:
      step: Completed monadic step outcome and accumulated ``DiagnosticLog``.
      tracer: Optional active ``TraceLogger`` whose exported phase events are merged deduplicated by ``id``.
      partial_code: Optional partial code buffer used when ``step.outcome`` is ``Err(SwitcherooDomainError)``.

  Returns:
      ``ConversionResult`` preserving all multi-hop warnings, escape-hatch errors, and trace events.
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
  if isinstance(err, CompileError):
    return ConversionResult(
      code=err.partial_code,
      success=False,
      errors=list(err.errors),
      warnings=warnings,
      trace_events=merged_traces,
      runtime_trace=step.log.runtime_trace,
    )
  return ConversionResult(
    code=partial_code,
    success=False,
    errors=_flatten_domain_error_messages(err),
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
  "interpret_cli_compile_m",
  "kleisli_pipeline",
  "lift_compiler_result",
  "lift_conversion_result",
  "lift_domain_conversion_result",
  "lift_ir_result",
  "lift_snapshot_result",
  "lift_validation_nonempty",
  "run_unit_compile_m",
  "step_to_conversion_result",
]
