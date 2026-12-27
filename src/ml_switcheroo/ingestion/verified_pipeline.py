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
      grounded_symbols: Canonical ODL symbol keys resolved from API references in the source file.
      unmatched_symbols: Qualified API references that did not match any known ODL operation.
  """

  ast_nodes: int
  griffe_analysis: bool
  structural_normalized: bool = True
  griffe_note: str | None = None
  grounded_symbols: tuple[str, ...] = ()
  unmatched_symbols: tuple[str, ...] = ()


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


def _flatten_call_target(node: ast.AST) -> str | None:
  """Flatten a qualified ``ast.Attribute`` call target into a dotted API string.

  Args:
      node: Candidate call target AST node.

  Returns:
      Dotted string when ``node`` is an ``ast.Attribute`` chain, else ``None``.
  """
  if isinstance(node, ast.Name):
    return node.id
  if isinstance(node, ast.Attribute):
    base = _flatten_call_target(node.value)
    if base is not None:
      return f"{base}.{node.attr}"
  return None


def _ground_ast_calls_against_odl(parsed_ast: ast.Module) -> tuple[tuple[str, ...], tuple[str, ...]]:
  """Match qualified Python AST call targets against ``SemanticsManager`` ODL definitions.

  Args:
      parsed_ast: Parsed ``ast.Module`` under verification.

  Returns:
      Tuple of ``(grounded_symbols, unmatched_symbols)``.
  """
  from ml_switcheroo.semantics.manager import SemanticsManager

  sem = SemanticsManager()
  alias_expand = {
    "jnp.": "jax.numpy.",
    "np.": "numpy.",
    "nnx.": "flax.nnx.",
    "F.": "torch.nn.functional.",
    "nn.": "torch.nn.",
    "mx.": "mlx.core.",
  }
  grounded: set[str] = set()
  unmatched: set[str] = set()
  for node in ast.walk(parsed_ast):
    if isinstance(node, ast.Call):
      dotted = _flatten_call_target(node.func)
      if dotted is None or "." not in dotted:
        continue
      expanded = dotted
      for short_pref, full_pref in alias_expand.items():
        if dotted.startswith(short_pref):
          expanded = full_pref + dotted[len(short_pref) :]
          break
      if sem.get_definition(expanded) is not None or sem.get_definition(dotted) is not None:
        grounded.add(expanded)
      else:
        unmatched.add(expanded)
  return tuple(sorted(grounded)), tuple(sorted(unmatched))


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

    cdd_ready = callable(cdd.get_logger)
  except ImportError:
    return Err(VerifiedIngestionError(kind="missing_dependency", message="cdd-python not installed"))

  try:
    parsed_ast = ast.parse(source_code)
  except SyntaxError as exc:
    return Err(VerifiedIngestionError(kind="syntax_error", message=str(exc)))

  import libcst as cst

  from ml_switcheroo.ingestion.visitors import ASTNormalizer

  normalized_ok = cdd_ready
  try:
    normalized_mod = cst.parse_module(source_code).visit(ASTNormalizer())
    normalized_ok = cdd_ready and isinstance(normalized_mod.code, str)
  except cst.ParserSyntaxError:
    normalized_ok = False

  grounded_syms, unmatched_syms = _ground_ast_calls_against_odl(parsed_ast)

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
      structural_normalized=normalized_ok,
      griffe_note=griffe_note,
      grounded_symbols=grounded_syms,
      unmatched_symbols=unmatched_syms,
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
