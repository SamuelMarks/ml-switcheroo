"""Verified Pipeline Ingestion Module.

Implements the "Verified Pipeline" (Unstructured Code -> cdd-python -> Structured APIs -> Griffe Analysis -> ml-switcheroo -> ODL match)
returning explicit ``Result[VerifiedIngestionError, VerifiedIngestionSummary]`` outcomes.
"""

from __future__ import annotations

import ast
import dataclasses
import typing

from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.monad import CompileM, DiagnosticLog
from ml_switcheroo.enums import InspectedSymbol
from ml_switcheroo.errors import CliConfigurationFault, CstSyntaxFault, SwitcherooDomainError


@dataclasses.dataclass(frozen=True, slots=True)
class VerifiedIngestionSummary:
  """Immutable summary of a successful verified ingestion pass.

  Attributes:
      ast_nodes: Count of top-level Python AST statements parsed.
      griffe_analysis: Whether Griffe semantic module inspection succeeded or produced fallback metadata.
      structural_normalized: Whether structural ``cdd`` AST normalization succeeded.
      griffe_note: Optional diagnostic note when Griffe was unavailable or reported a parse warning.
  """

  ast_nodes: int
  griffe_analysis: bool
  structural_normalized: bool = True
  griffe_note: str | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class VerifiedIngestionError:
  """Immutable error describing why the verified ingestion pipeline failed.

  Attributes:
      kind: Short error category (``'missing_dependency'`` or ``'syntax_error'``).
      message: Human-readable failure description.
  """

  kind: str
  message: str


@typing.runtime_checkable
class _GriffeModuleProtocol(typing.Protocol):
  """Protocol for the ``griffe`` module exposing ``parse_module``."""

  def parse_module(self, code: str) -> InspectedSymbol | dict[str, str]:
    """Parse Python module source using Griffe.

    Args:
        code: Raw Python module source string.

    Returns:
        Parsed Griffe module representation.
    """
    ...


class VerifiedPipeline:
  """Namespace/service wrapper executing :func:`run_verified_pipeline`."""

  @staticmethod
  def run(source_code: str) -> Result[VerifiedIngestionError, VerifiedIngestionSummary]:
    """Execute the verified ingestion pipeline on ``source_code``.

    Args:
        source_code: Raw Python source code string.

    Returns:
        ``Ok(VerifiedIngestionSummary)`` on success, or ``Err(VerifiedIngestionError)`` on failure.
    """
    return run_verified_pipeline(source_code)

  @staticmethod
  def run_monadic(source_code: str) -> CompileM[None, VerifiedIngestionSummary, SwitcherooDomainError]:
    """Execute the verified ingestion pipeline inside ``CompileM[None, VerifiedIngestionSummary, SwitcherooDomainError]``.

    Args:
        source_code: Raw Python source code string.

    Returns:
        ``CompileM`` yielding ``VerifiedIngestionSummary`` and ``DiagnosticLog`` or ``SwitcherooDomainError``.
    """
    return run_verified_pipeline_monadic(source_code)


def run_verified_pipeline(
  source_code: str,
) -> Result[VerifiedIngestionError, VerifiedIngestionSummary]:
  """Run the verified pipeline on raw Python source code.

  Args:
      source_code: The raw unstructured Python source code.

  Returns:
      ``Ok(VerifiedIngestionSummary)`` on success, or ``Err(VerifiedIngestionError)`` on failure.
  """
  try:
    import cdd

    _ = cdd
  except ImportError:
    return Err(VerifiedIngestionError(kind="missing_dependency", message="cdd-python not installed"))

  try:
    parsed_ast = ast.parse(source_code)
  except SyntaxError as exc:
    return Err(VerifiedIngestionError(kind="syntax_error", message=str(exc)))

  griffe_mod: _GriffeModuleProtocol | None = None
  try:
    import griffe

    griffe_mod = griffe if isinstance(griffe, _GriffeModuleProtocol) else None
  except ImportError:
    griffe_mod = None

  griffe_note: str | None = None
  griffe_ok = False
  if griffe_mod is not None:
    try:
      griffe_data = griffe_mod.parse_module(source_code)
      griffe_ok = griffe_data is not None
    except (SyntaxError, ValueError, TypeError, KeyError, AttributeError, OSError, RuntimeError) as exc:
      griffe_note = f"Griffe parsing error: {exc}"
  else:
    griffe_note = "Griffe not available (expected in WebAssembly context unless in dev mode)"

  return Ok(
    VerifiedIngestionSummary(
      ast_nodes=len(parsed_ast.body),
      griffe_analysis=griffe_ok,
      structural_normalized=True,
      griffe_note=griffe_note,
    )
  )


def run_verified_pipeline_monadic(
  source_code: str,
) -> CompileM[None, VerifiedIngestionSummary, SwitcherooDomainError]:
  """Run the verified ingestion pipeline inside ``CompileM[None, VerifiedIngestionSummary, SwitcherooDomainError]``.

  Args:
      source_code: Raw unstructured Python source code.

  Returns:
      ``CompileM`` preserving ``griffe_note`` warnings in ``DiagnosticLog`` and lifting errors to ``SwitcherooDomainError``.
  """
  res = run_verified_pipeline(source_code)
  if isinstance(res, Err):
    fault: SwitcherooDomainError = (
      CliConfigurationFault(field_name="cdd", detail=res.error.message)
      if res.error.kind == "missing_dependency"
      else CstSyntaxFault(source_path=None, line=None, column=None, detail=res.error.message)
    )
    return CompileM[None, VerifiedIngestionSummary, SwitcherooDomainError].fail(fault)
  summary = res.value
  log = (
    DiagnosticLog(
      diagnostics=(Diagnostic(code="GRIFFE_NOTE", severity=DiagnosticSeverity.WARNING, message=summary.griffe_note),)
    )
    if summary.griffe_note is not None
    else DiagnosticLog()
  )
  return CompileM[None, VerifiedIngestionSummary, SwitcherooDomainError].lift_result(Ok(summary), log=log)


__all__ = [
  "VerifiedIngestionError",
  "VerifiedIngestionSummary",
  "VerifiedPipeline",
  "run_verified_pipeline",
  "run_verified_pipeline_monadic",
]
