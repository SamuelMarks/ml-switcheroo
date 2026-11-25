"""Unit tests for `Diagnostic`, `ConversionOutcome`, `ConversionResult`, and `EscapeHatch`."""

from __future__ import annotations

from unittest.mock import MagicMock

import libcst as cst
import pytest

from ml_switcheroo.core.conversion_result import (
  CleanSuccess,
  ConversionResult,
  DegradedWithEscapeHatches,
  FailedConversion,
  fold_conversion_outcome,
)
from ml_switcheroo.core.diagnostics import (
  EQ_DIAGNOSTIC,
  PRETTY_DIAGNOSTIC,
  Diagnostic,
  DiagnosticSeverity,
  SourceSpan,
  render_diagnostic,
)
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.escape_hatch import EscapeHatch

_NL = chr(10)


def test_diagnostics_adts_formatting_and_witnesses() -> None:
  """Verify `SourceSpan`, `Diagnostic`, `PRETTY_DIAGNOSTIC`, and `EQ_DIAGNOSTIC`."""
  span = SourceSpan(line=12, column=4, snippet="x.item()")
  diag_full = Diagnostic(
    code="DYNAMIC_SHAPE",
    severity=DiagnosticSeverity.STATIC_SAFETY,
    message="Data-dependent control flow.",
    recommendation="Use lax.cond.",
    span=span,
  )
  rendered = render_diagnostic(diag_full)
  assert rendered == "[DYNAMIC_SHAPE] (line 12:4) Data-dependent control flow. Recommendation: Use lax.cond."
  assert PRETTY_DIAGNOSTIC.render(diag_full) == rendered
  assert EQ_DIAGNOSTIC.eq(diag_full, diag_full) is True

  diag_no_code = Diagnostic(code="", severity=DiagnosticSeverity.WARNING, message="Bare warning")
  assert diag_no_code.format_message() == "Bare warning"

  hatch_diag = EscapeHatch.to_diagnostic("Unsupported op", span=span)
  assert hatch_diag.severity == DiagnosticSeverity.ESCAPE_HATCH
  assert hatch_diag.span == span


def test_conversion_outcome_and_result_invariants() -> None:
  """Verify closed `ConversionOutcome` ADTs, validation guards, and backward-compatible properties."""
  res_success = ConversionResult(code="y = 1")
  assert isinstance(res_success.outcome, CleanSuccess)
  assert res_success.code == "y = 1"
  assert res_success.errors == []
  assert res_success.warnings == []
  assert res_success.success is True
  assert res_success.trace_events == []
  assert res_success.has_errors is False
  assert res_success.has_warnings is False

  res_failure = ConversionResult(code="", errors=["Failed to transpile node", "Extra"], success=False)
  assert isinstance(res_failure.outcome, FailedConversion)
  assert res_failure.has_errors is True
  assert res_failure.errors == ["Failed to transpile node", "Extra"]

  res_failure_default = ConversionResult(code="", success=False)
  assert isinstance(res_failure_default.outcome, FailedConversion)
  assert res_failure_default.errors == ["Conversion failed."]

  res_degraded_marker = ConversionResult(code=f"{EscapeHatch.START_MARKER}{_NL}x = 1")
  assert isinstance(res_degraded_marker.outcome, DegradedWithEscapeHatches)
  assert res_degraded_marker.outcome.hatch_count == 1
  assert res_degraded_marker.success is True

  res_warning = ConversionResult(
    outcome=DegradedWithEscapeHatches(code="y = 1", hatch_count=1, reasons=("Degraded stmt",)),
    warnings=["Dynamic construct detected"],
  )
  assert res_warning.has_warnings is True
  assert res_warning.has_errors is True
  assert len(res_warning.diagnostics) == 2

  explicit_diag = Diagnostic(code="CUSTOM", severity=DiagnosticSeverity.WARNING, message="custom")
  res_explicit_diag = ConversionResult(outcome=CleanSuccess(code="ok"), diagnostics=(explicit_diag,))
  assert res_explicit_diag.diagnostics == (explicit_diag,)

  res_explicit_failed = ConversionResult(outcome=FailedConversion(reason="Boom", partial_code="# partial"))
  assert res_explicit_failed.success is False
  assert res_explicit_failed.code == "# partial"
  assert res_explicit_failed.errors == ["Boom"]

  assert (
    fold_conversion_outcome(
      res_explicit_failed.outcome,
      on_clean=lambda _c: "clean",
      on_degraded=lambda _d: "degraded",
      on_failed=lambda f: f.reason,
    )
    == "Boom"
  )

  with pytest.raises(ValueError, match="hatch_count >= 1"):
    DegradedWithEscapeHatches(code="x", hatch_count=0)

  with pytest.raises(ValueError, match="non-empty reason"):
    FailedConversion(reason="")

  with pytest.raises(ValueError, match="Contradictory"):
    ConversionResult(outcome=CleanSuccess(code="x"), success=False)

  with pytest.raises(ValueError, match="CleanSuccess outcome cannot carry errors"):
    ConversionResult(outcome=CleanSuccess(code="x"), errors=["bad"])


def test_escape_hatch_mark_failure_statement_and_expression_fallbacks() -> None:
  """Verify `EscapeHatch.mark_failure` wraps statements with sentinel comments and returns expressions intact."""
  stmt = cst.parse_statement("y = unknown_func(x)")
  assert isinstance(stmt, cst.SimpleStatementLine)
  reason = "Unsupported dynamic operation"
  marked = EscapeHatch.mark_failure(stmt, reason)

  assert isinstance(marked, cst.FlattenSentinel)
  nodes: list[cst.SimpleStatementLine] = [cst.ensure_type(n, cst.SimpleStatementLine) for n in marked.nodes]
  assert len(nodes) == 2

  code = cst.Module(body=nodes).code
  assert EscapeHatch.START_MARKER in code
  assert EscapeHatch.count_hatches(code) == 1
  assert f"# Reason: {reason}" in code
  assert "y = unknown_func(x)" in code
  assert EscapeHatch.END_MARKER in code

  expr_node = cst.Name("x")
  assert EscapeHatch.mark_failure(expr_node, "expression fallback") is expr_node

  mock_node = MagicMock(spec=cst.SimpleStatementLine)
  mock_node.leading_lines = []
  mock_node.with_changes.side_effect = TypeError("Cannot change leading lines")
  assert EscapeHatch.mark_failure(mock_node, "Some failure reason") is mock_node


def test_conversion_result_collects_static_safety_warnings() -> None:
  """Verify `ASTEngine.run` populates static safety warnings in `ConversionResult`."""
  engine = ASTEngine.from_options(source="torch", target="jax")
  code_with_dynamic = _NL.join(
    [
      "import torch",
      "def func(x):",
      "    if x.item() > 0:",
      "        return x[x > 0]",
      "    return x",
      "",
    ]
  )
  res = engine.run(code_with_dynamic)
  assert res.has_warnings is True
  assert any("DYNAMIC_SHAPE" in w for w in res.warnings)
  assert any("VALUE_DEPENDENT_CONTROL_FLOW" in w for w in res.warnings)
