"""Closed Algebraic Conversion Outcomes and Pipeline Result Model.

Eliminates boolean blindness in ``ConversionResult`` via the sealed
``ConversionOutcome`` sum type:

- :class:`CleanSuccess`: 100% translated output with zero escape hatches or errors.
- :class:`DegradedWithEscapeHatches`: Syntactically valid output containing escape hatches
  or non-fatal statement degradation diagnostics.
- :class:`FailedConversion`: Fatal pipeline error where translation did not succeed.

Backward-compatible ``.code``, ``.success``, ``.errors``, ``.warnings``,
``.has_errors``, and ``.has_warnings`` accessors are derived directly from
the canonical ``outcome`` and structured ``diagnostics``.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable, Mapping, Sequence

import typing_extensions
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from typing_extensions import assert_never

from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.core.runtime_models import RuntimeTraceReport

T = typing.TypeVar("T")


@dataclasses.dataclass(frozen=True, slots=True)
class CleanSuccess:
  """Represent a clean transpilation with zero escape hatches and zero errors.

  Attributes:
      code: Generated target source code.
  """

  code: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class DegradedWithEscapeHatches:
  """Represent a non-fatal transpilation degraded by escape hatches or linter issues.

  Attributes:
      code: Generated target source code containing preserved escape-hatch blocks.
      hatch_count: Positive count of escape-hatch blocks or degraded items (`>= 1`).
      reasons: Tuple of human-readable degradation / escape-hatch messages.
  """

  code: str
  hatch_count: int
  reasons: tuple[str, ...] = ()

  def __post_init__(self) -> None:
    """Enforce ``hatch_count >= 1`` invariant on degraded outcomes.

    Raises:
        ValueError: If ``hatch_count < 1``.
    """
    if self.hatch_count < 1:
      raise ValueError("DegradedWithEscapeHatches requires hatch_count >= 1.")


@dataclasses.dataclass(frozen=True, slots=True)
class FailedConversion:
  """Represent a fatal conversion failure where target emission could not complete.

  Attributes:
      reason: Primary fatal failure message (must be non-empty).
      additional_reasons: Optional supplementary error messages.
      partial_code: Optional partial or empty code buffer.
  """

  reason: str
  additional_reasons: tuple[str, ...] = ()
  partial_code: str = ""

  def __post_init__(self) -> None:
    """Enforce non-empty ``reason`` invariant on failed conversions.

    Raises:
        ValueError: If ``reason`` is empty.
    """
    if not self.reason:
      raise ValueError("FailedConversion requires a non-empty reason.")


ConversionOutcome: typing.TypeAlias = CleanSuccess | DegradedWithEscapeHatches | FailedConversion


def fold_conversion_outcome(
  outcome: ConversionOutcome,
  *,
  on_clean: Callable[[CleanSuccess], T],
  on_degraded: Callable[[DegradedWithEscapeHatches], T],
  on_failed: Callable[[FailedConversion], T],
) -> T:
  """Catamorphism folding a closed ``ConversionOutcome`` value into ``T``.

  Args:
      outcome: Closed ``ConversionOutcome`` instance.
      on_clean: Handler for :class:`CleanSuccess`.
      on_degraded: Handler for :class:`DegradedWithEscapeHatches`.
      on_failed: Handler for :class:`FailedConversion`.

  Returns:
      Folded value of type ``T``.
  """
  match outcome:
    case CleanSuccess():
      return on_clean(outcome)
    case DegradedWithEscapeHatches():
      return on_degraded(outcome)
    case FailedConversion():
      return on_failed(outcome)
    case _ as unreachable:
      assert_never(unreachable)


def _derive_outcome(
  code: str,
  success: bool,
  errors: Sequence[str],
) -> ConversionOutcome:
  """Derive a canonical ``ConversionOutcome`` from legacy ``(code, success, errors)`` inputs.

  Args:
      code: Generated code buffer.
      success: Whether pipeline completed without a fatal error.
      errors: Sequence of recorded error / escape-hatch messages.

  Returns:
      Canonical ``ConversionOutcome`` sum-type member.
  """
  if not success:
    primary = errors[0] if errors and errors[0] else "Conversion failed."
    rest = tuple(errors[1:]) if len(errors) > 1 else ()
    return FailedConversion(reason=primary, additional_reasons=rest, partial_code=code)

  marker_count = EscapeHatch.count_hatches_any_dialect(code)
  if marker_count > 0 or len(errors) > 0:
    return DegradedWithEscapeHatches(
      code=code,
      hatch_count=max(marker_count, len(errors)),
      reasons=tuple(errors),
    )

  return CleanSuccess(code=code)


def _build_diagnostics(
  outcome: ConversionOutcome,
  warnings: Sequence[str],
  explicit_diagnostics: Sequence[Diagnostic] | None,
) -> tuple[Diagnostic, ...]:
  """Synthesize structured ``Diagnostic`` records from ``outcome`` and warning strings.

  Args:
      outcome: Canonical ``ConversionOutcome``.
      warnings: Legacy warning strings.
      explicit_diagnostics: Optional pre-built structured diagnostics.

  Returns:
      Immutable tuple of structured ``Diagnostic`` items.
  """
  if explicit_diagnostics is not None:
    return tuple(explicit_diagnostics)

  built: list[Diagnostic] = []
  match outcome:
    case CleanSuccess():
      pass
    case DegradedWithEscapeHatches(reasons=reasons):
      built.extend(
        Diagnostic(code="ESCAPE_HATCH", severity=DiagnosticSeverity.ESCAPE_HATCH, message=msg) for msg in reasons
      )
    case FailedConversion(reason=primary, additional_reasons=extra):
      built.extend(
        Diagnostic(code="COMPILE_ERROR", severity=DiagnosticSeverity.ERROR, message=msg) for msg in (primary, *extra)
      )
    case _ as unreachable:
      assert_never(unreachable)

  built.extend(Diagnostic(code="WARNING", severity=DiagnosticSeverity.WARNING, message=warn) for warn in warnings)

  return tuple(built)


_RawConversionInput: typing.TypeAlias = (
  ConversionOutcome
  | str
  | bool
  | Sequence[str]
  | Sequence[Diagnostic]
  | Sequence[dict[str, JsonValue]]
  | RuntimeTraceReport
  | None
)


class ConversionResult(BaseModel):
  """Container for transpilation results backed by a closed ``ConversionOutcome`` ADT.

  Attributes:
      outcome: Canonical closed ``ConversionOutcome`` sum-type member.
      code: Generated target source code string.
      errors: List of error or escape-hatch messages.
      warnings: Diagnostic warnings and static safety recommendations.
      success: ``True`` for ``CleanSuccess`` and ``DegradedWithEscapeHatches``, ``False`` for ``FailedConversion``.
      diagnostics: Structured immutable tuple of :class:`Diagnostic` items.
      trace_events: Execution trace log data.
      runtime_trace: Optional on-device forward and backward pass telemetry report.
  """

  model_config = ConfigDict(arbitrary_types_allowed=True)

  outcome: ConversionOutcome = Field(
    default_factory=CleanSuccess,
    exclude=True,
    description="Canonical closed ConversionOutcome sum-type member.",
  )
  code: str = Field(default="", description="The generated source code.")
  errors: list[str] = Field(default_factory=list, description="List of error messages encountered.")
  warnings: list[str] = Field(
    default_factory=list,
    description="Diagnostic warnings and static safety recommendations.",
  )
  success: bool = Field(
    default=True,
    description="True if the pipeline completed without fatal crashes.",
  )
  diagnostics: tuple[Diagnostic, ...] = Field(
    default=(),
    exclude=True,
    description="Structured immutable compiler diagnostics.",
  )
  trace_events: list[dict[str, JsonValue]] = Field(default_factory=list, description="Execution trace log data.")
  runtime_trace: RuntimeTraceReport | None = Field(
    default=None,
    description="On-device forward and backward pass telemetry report.",
  )

  @model_validator(mode="before")
  @classmethod
  def _normalize_outcome_and_fields(
    cls,
    raw: Mapping[str, _RawConversionInput],
  ) -> Mapping[str, _RawConversionInput]:
    """Reconcile explicit ``outcome`` and legacy keyword arguments into canonical fields.

    Args:
        raw: Input field mapping supplied to ``ConversionResult``.

    Returns:
        Normalized mapping with consistent ``outcome``, ``code``, ``errors``, ``success``, and ``diagnostics``.

    Raises:
        ValueError: If ``outcome`` and ``success``/``errors`` contradict one another.
    """
    raw_outcome = raw.get("outcome")
    raw_code = raw.get("code")
    code = raw_code if isinstance(raw_code, str) else ""
    raw_warns = raw.get("warnings")
    warn_list = (
      [w for w in raw_warns if isinstance(w, str)]
      if isinstance(raw_warns, Sequence) and not isinstance(raw_warns, str)
      else []
    )
    raw_errs = raw.get("errors")
    err_list = (
      [e for e in raw_errs if isinstance(e, str)]
      if isinstance(raw_errs, Sequence) and not isinstance(raw_errs, str)
      else []
    )
    raw_success = raw.get("success")
    explicit_success = raw_success if isinstance(raw_success, bool) else None
    raw_diags = raw.get("diagnostics")
    explicit_diags = (
      [d for d in raw_diags if isinstance(d, Diagnostic)]
      if isinstance(raw_diags, Sequence) and not isinstance(raw_diags, str)
      else None
    )

    if isinstance(raw_outcome, (CleanSuccess, DegradedWithEscapeHatches, FailedConversion)):
      derived_code, derived_success, derived_errors = fold_conversion_outcome(
        raw_outcome,
        on_clean=lambda c: (c.code, True, list[str]()),
        on_degraded=lambda d: (d.code, True, list(d.reasons)),
        on_failed=lambda f: (f.partial_code, False, [f.reason, *f.additional_reasons]),
      )
      if explicit_success is not None and explicit_success != derived_success:
        raise ValueError("Contradictory 'outcome' and 'success' supplied to ConversionResult.")
      if isinstance(raw_outcome, CleanSuccess) and err_list:
        raise ValueError("CleanSuccess outcome cannot carry errors.")
      resolved_outcome: ConversionOutcome = raw_outcome
      resolved_code = derived_code
      resolved_success = derived_success
      resolved_errors = err_list if (err_list and not isinstance(raw_outcome, FailedConversion)) else derived_errors
    else:
      resolved_success = True if explicit_success is None else explicit_success
      resolved_outcome = _derive_outcome(code=code, success=resolved_success, errors=err_list)
      resolved_code = code
      resolved_errors = (
        err_list
        if resolved_success or err_list
        else ([resolved_outcome.reason] if isinstance(resolved_outcome, FailedConversion) else [])
      )

    out = dict(raw)
    out["outcome"] = resolved_outcome
    out["code"] = resolved_code
    out["errors"] = resolved_errors
    out["warnings"] = warn_list
    out["success"] = resolved_success
    out["diagnostics"] = _build_diagnostics(resolved_outcome, warn_list, explicit_diags)
    return out

  @property
  def has_errors(self) -> bool:
    """Check if the result contains any error messages or failed outcome.

    Returns:
        ``True`` if one or more errors are present or ``outcome`` is :class:`FailedConversion`.
    """
    return len(self.errors) > 0 or isinstance(self.outcome, FailedConversion)

  @property
  def has_warnings(self) -> bool:
    """Check if the result contains any diagnostic warnings.

    Returns:
        ``True`` if one or more warnings are present.
    """
    return len(self.warnings) > 0

  def to_compile_m(
    self,
    *,
    source_path: str | None = None,
  ) -> "CompileM[_EnvT, str, SwitcherooDomainError]":
    """Lift this ``ConversionResult`` into ``CompileM[_EnvT, str, SwitcherooDomainError]``.

    Args:
        source_path: Optional source path metadata attached on failure.

    Returns:
        ``CompileM[_EnvT, str, SwitcherooDomainError]`` preserving warnings, escape hatches, and trace events.
    """
    from ml_switcheroo.core.monad import lift_domain_conversion_result

    return lift_domain_conversion_result(self, source_path=source_path)


if typing.TYPE_CHECKING:
  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import SwitcherooDomainError

_EnvT = typing_extensions.TypeVar("_EnvT", default=None)


__all__ = [
  "CleanSuccess",
  "ConversionOutcome",
  "ConversionResult",
  "DegradedWithEscapeHatches",
  "FailedConversion",
  "fold_conversion_outcome",
]
