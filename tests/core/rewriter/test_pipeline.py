"""Unit tests for `RewriterPipeline` Kleisli composition (`ml_switcheroo.core.rewriter.pipeline`)."""

from __future__ import annotations

from unittest.mock import patch

import libcst as cst
import pytest
from ml_switcheroo_ir import Err, Ok
from typing_extensions import override

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.diagnostics import DiagnosticSeverity
from ml_switcheroo.core.monad import CompileStepResult, DiagnosticLog
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.interface import RewriterPass
from ml_switcheroo.core.rewriter.pipeline import RewriterPipeline
from ml_switcheroo.semantics.manager import SemanticsManager


class _HeaderCommentPass(RewriterPass):
  """Concrete `RewriterPass` appending a labeled comment line and optional diagnostic."""

  def __init__(self, label: str, emit_warning: bool = False) -> None:
    """Initialize pass label and optional warning trigger.

    Args:
        label: Marker label written into the module header comment.
        emit_warning: Whether to append a test `Diagnostic` onto `context`.
    """
    self.label = label
    self.emit_warning = emit_warning

  @override
  def transform(self, module: cst.Module, context: RewriterContext) -> cst.Module:
    """Append `# Pass: <label>` to `module.header` and optionally record a diagnostic.

    Args:
        module: Input CST module.
        context: Active `RewriterContext`.

    Returns:
        Updated `cst.Module` with the header comment appended.
    """
    if self.emit_warning:
      context.emit_diagnostic(
        f"warn:{self.label}",
        severity=DiagnosticSeverity.WARNING,
        code="TEST_PASS_WARN",
      )
    header = list(module.header)
    header.append(cst.EmptyLine(comment=cst.Comment(f"# Pass: {self.label}"), newline=cst.Newline()))
    return module.with_changes(header=header)


def test_pipeline_ordered_execution_and_kleisli_diagnostic_log() -> None:
  """Verify `RewriterPipeline` composes passes via `kleisli_pipeline` and accumulates `DiagnosticLog`."""
  ctx = RewriterContext(
    semantics=SemanticsManager(),
    config=RuntimeConfig(source_framework="torch", target_framework="jax"),
  )
  module = cst.parse_module("x = 1")

  pipeline = RewriterPipeline([_HeaderCommentPass("A", emit_warning=True), _HeaderCommentPass("B", emit_warning=True)])
  step = pipeline.run_monadic(module, ctx)
  assert isinstance(step.outcome, Ok)
  code = step.outcome.value.code
  assert "# Pass: A" in code
  assert "# Pass: B" in code
  assert code.index("# Pass: A") < code.index("# Pass: B")
  assert [d.message for d in step.log.diagnostics] == ["warn:A", "warn:B"]

  result = RewriterPipeline([_HeaderCommentPass("C")]).run(module, ctx)
  assert "# Pass: C" in result.code

  empty_res = RewriterPipeline([]).run(module, ctx)
  assert empty_res.code == "x = 1"


def test_rewriter_pass_abc_fallbacks_and_err_propagation() -> None:
  """Verify `RewriterPass` ABC enforcement, missing context attributes fallback, and `Err` raising."""
  assert RewriterPass.__abstractmethods__ == frozenset({"transform"})
  incomplete_cls = type("_IncompletePass", (RewriterPass,), {})
  with pytest.raises(TypeError):
    incomplete_cls()

  ctx = RewriterContext(semantics=SemanticsManager(), config=RuntimeConfig())
  assert RewriterPass.transform(_HeaderCommentPass("Base"), cst.parse_module("x = 1"), ctx) is None

  del ctx.hook_registry
  del ctx.tracer
  del ctx.diagnostic_log
  assert RewriterPipeline([_HeaderCommentPass("NoLog")]).run(cst.parse_module("x = 1"), ctx).code.endswith("x = 1")

  from ml_switcheroo.errors import PluginExecutionFault, SwitcherooDomainError
  from ml_switcheroo.exceptions import MLSwitcherooError

  pipeline = RewriterPipeline([])
  failing_step: CompileStepResult[cst.Module, SwitcherooDomainError] = CompileStepResult(
    outcome=Err(PluginExecutionFault(plugin_name="test", hook_name="run", detail="kleisli failure")),
    log=DiagnosticLog(),
  )
  with (
    patch.object(pipeline, "run_monadic", return_value=failing_step),
    pytest.raises(MLSwitcherooError, match="kleisli failure"),
  ):
    pipeline.run(cst.parse_module("x = 1"), RewriterContext(semantics=SemanticsManager()))
