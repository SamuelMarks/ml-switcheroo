"""Structured Compiler Diagnostic Algebraic Data Types.

Defines immutable source spans, severity levels, and diagnostic records emitted
by static safety scanners, CST passes, escape hatches, and IR validation stages.
"""

from __future__ import annotations

import dataclasses
from enum import Enum

from ml_switcheroo_ir import Eq, Pretty


class DiagnosticSeverity(str, Enum):
  """Severity classification for compiler diagnostics.

  Attributes:
      WARNING: Non-blocking behavioral or semantic advisory.
      STATIC_SAFETY: Static XLA/JIT purity or dynamic-shape hazard.
      ESCAPE_HATCH: Statement preserved verbatim behind an escape-hatch marker.
      ERROR: Fatal compilation, parsing, or schema violation.
  """

  WARNING = "warning"
  STATIC_SAFETY = "static_safety"
  ESCAPE_HATCH = "escape_hatch"
  ERROR = "error"


@dataclasses.dataclass(frozen=True, slots=True)
class SourceSpan:
  """Immutable source location span attached to a :class:`Diagnostic`.

  Attributes:
      line: 1-based source line number.
      column: 0-based source column offset.
      snippet: Optional excerpt of the offending source text.
  """

  line: int
  column: int = 0
  snippet: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class Diagnostic:
  """Immutable compiler diagnostic record.

  Attributes:
      code: Stable machine-readable diagnostic identifier (e.g., ``'DYNAMIC_SHAPE'``).
      severity: :class:`DiagnosticSeverity` level.
      message: Human-readable diagnostic explanation.
      recommendation: Optional remediation hint.
      span: Optional :class:`SourceSpan` pinpointing the offending syntax.
  """

  code: str
  severity: DiagnosticSeverity
  message: str
  recommendation: str = ""
  span: SourceSpan | None = None

  def format_message(self) -> str:
    """Format this diagnostic into a deterministic human-readable string.

    Returns:
        Formatted diagnostic string including code, location, message, and recommendation.
    """
    loc = f" (line {self.span.line}:{self.span.column})" if self.span is not None else ""
    prefix = f"[{self.code}]{loc} " if self.code else f"{loc.lstrip()}"
    rec = f" Recommendation: {self.recommendation}" if self.recommendation else ""
    return f"{prefix}{self.message}{rec}".strip()


def render_diagnostic(diag: Diagnostic) -> str:
  """Render ``diag`` via its canonical human-readable format.

  Args:
      diag: Diagnostic instance to render.

  Returns:
      Canonical string representation.
  """
  return diag.format_message()


PRETTY_DIAGNOSTIC: Pretty[Diagnostic] = Pretty(render=render_diagnostic)
EQ_DIAGNOSTIC: Eq[Diagnostic] = Eq(eq=lambda lhs, rhs: lhs == rhs)


__all__ = [
  "EQ_DIAGNOSTIC",
  "PRETTY_DIAGNOSTIC",
  "Diagnostic",
  "DiagnosticSeverity",
  "SourceSpan",
  "render_diagnostic",
]
