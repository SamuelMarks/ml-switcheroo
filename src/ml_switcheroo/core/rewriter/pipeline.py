"""Orchestration logic for executing sequential rewriter passes via `CompileM` Kleisli composition.

Provides `RewriterPipeline`, composing `RewriterPass` stages into a single
`CompileM` Kleisli arrow via `kleisli_pipeline` while preserving boundary
`HookRegistry` and `TraceLogger` bindings for plugin compatibility.
"""

from __future__ import annotations

import typing
from collections.abc import Callable

import libcst as cst
from ml_switcheroo_ir import Ok

from ml_switcheroo.core.hooks import HookRegistry, bind_hook_registry, get_default_hook_registry
from ml_switcheroo.core.monad import (
  DIAGNOSTIC_LOG_MONOID,
  CompileM,
  CompileStepResult,
  DiagnosticLog,
  kleisli_pipeline,
)
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.interface import RewriterPass
from ml_switcheroo.core.tracer import TraceLogger, bind_tracer, get_tracer
from ml_switcheroo.errors import SwitcherooDomainError
from ml_switcheroo.exceptions import raise_switcheroo_boundary
from ml_switcheroo.types import PartialProtocol


@typing.runtime_checkable
class _HookRegistryContextProtocol(typing.Protocol):
  """Protocol for context objects exposing `hook_registry`."""

  @property
  def hook_registry(self) -> HookRegistry:
    """Return bound `HookRegistry` instance.

    Returns:
        Bound `HookRegistry` instance.
    """
    ...


@typing.runtime_checkable
class _TracerContextProtocol(typing.Protocol):
  """Protocol for context objects exposing `tracer`."""

  @property
  def tracer(self) -> TraceLogger:
    """Return bound `TraceLogger` instance.

    Returns:
        Bound `TraceLogger` instance.
    """
    ...


@typing.runtime_checkable
class _DiagnosticLogContextProtocol(typing.Protocol):
  """Protocol for context objects accumulating a `DiagnosticLog`."""

  @property
  def diagnostic_log(self) -> DiagnosticLog:
    """Return accumulated `DiagnosticLog`.

    Returns:
        Accumulated `DiagnosticLog`.
    """
    ...


def lift_rewriter_pass(
  pass_instance: RewriterPass,
) -> Callable[[cst.Module], CompileM[RewriterContext, cst.Module, SwitcherooDomainError]]:
  """Lift a `RewriterPass` into a Kleisli arrow `cst.Module -> CompileM[RewriterContext, cst.Module, SwitcherooDomainError]`.

  Args:
      pass_instance: Concrete `RewriterPass` stage to lift.

  Returns:
      Kleisli arrow threading `cst.Module` and newly emitted `DiagnosticLog` entries inside `CompileM`.
  """

  def _kleisli_step(module: cst.Module) -> CompileM[RewriterContext, cst.Module, SwitcherooDomainError]:
    """Execute `pass_instance` on `module` inside `CompileM`.

    Args:
        module: Input LibCST `Module`.

    Returns:
        `CompileM` yielding transformed `cst.Module` and pass `DiagnosticLog` delta.
    """

    def _run_step(ctx: RewriterContext) -> CompileStepResult[cst.Module, SwitcherooDomainError]:
      """Run `pass_instance.transform` and extract newly appended `DiagnosticLog` entries.

      Args:
          ctx: Active `RewriterContext`.

      Returns:
          `CompileStepResult` wrapping `Ok(transformed_module)` and pass `DiagnosticLog` delta.
      """
      ctx_cand: RewriterContext | PartialProtocol = ctx
      if isinstance(ctx_cand, _DiagnosticLogContextProtocol):
        prev_diag_len = len(ctx_cand.diagnostic_log.diagnostics)
        prev_trace_len = len(ctx_cand.diagnostic_log.trace_events)
        prev_imp_len = len(ctx_cand.diagnostic_log.required_imports)
      else:
        prev_diag_len = 0
        prev_trace_len = 0
        prev_imp_len = 0

      updated = pass_instance.transform(module, ctx)

      if isinstance(ctx_cand, _DiagnosticLogContextProtocol):
        delta = DiagnosticLog(
          diagnostics=ctx_cand.diagnostic_log.diagnostics[prev_diag_len:],
          trace_events=ctx_cand.diagnostic_log.trace_events[prev_trace_len:],
          required_imports=ctx_cand.diagnostic_log.required_imports[prev_imp_len:],
        )
      else:
        delta = DIAGNOSTIC_LOG_MONOID.empty()

      return CompileStepResult(outcome=Ok(updated), log=delta)

    return CompileM(_run_step)

  return _kleisli_step


class RewriterPipeline:
  """Compose and execute `RewriterPass` stages via `CompileM` Kleisli composition (`kleisli_pipeline`).

  Attributes:
      passes: Ordered sequence of `RewriterPass` stages executed by `run`.
  """

  def __init__(self, passes: list[RewriterPass]) -> None:
    """Initialize the pipeline with an ordered list of passes.

    Args:
        passes: Sequenced list of passes to execute.
    """
    self.passes: list[RewriterPass] = passes

  def to_kleisli(self) -> Callable[[cst.Module], CompileM[RewriterContext, cst.Module, SwitcherooDomainError]]:
    """Compose `self.passes` into a single Kleisli arrow via `kleisli_pipeline`.

    Returns:
        Composed Kleisli arrow `cst.Module -> CompileM[RewriterContext, cst.Module, SwitcherooDomainError]`.
    """
    return kleisli_pipeline([lift_rewriter_pass(p) for p in self.passes])

  def run_monadic(
    self,
    module: cst.Module,
    context: RewriterContext,
  ) -> CompileStepResult[cst.Module, SwitcherooDomainError]:
    """Execute the composed Kleisli pipeline and return the `CompileStepResult` (`Ok` + `DiagnosticLog`).

    Args:
        module: Source LibCST `Module` to transform.
        context: Shared `RewriterContext` environment.

    Returns:
        `CompileStepResult[cst.Module, SwitcherooDomainError]` containing transformed AST and accumulated `DiagnosticLog`.
    """
    ctx_candidate: RewriterContext | PartialProtocol = context
    active_reg = (
      ctx_candidate.hook_registry
      if isinstance(ctx_candidate, _HookRegistryContextProtocol)
      else get_default_hook_registry()
    )
    active_tracer = ctx_candidate.tracer if isinstance(ctx_candidate, _TracerContextProtocol) else get_tracer()
    with bind_hook_registry(active_reg), bind_tracer(active_tracer):
      return self.to_kleisli()(module).run(context)

  def run(self, module: cst.Module, context: RewriterContext) -> cst.Module:
    """Execute all registered passes via Kleisli composition and return the transformed `cst.Module`.

    Args:
        module: Source AST to transform.
        context: Shared execution context containing semantics, config, and hook registry.

    Returns:
        Transformed `cst.Module`.

    Raises:
        MLSwitcherooError: If any Kleisli pass step returns an `Err(SwitcherooDomainError)` outcome.
    """
    step = self.run_monadic(module, context)
    return raise_switcheroo_boundary(step.outcome)


__all__ = ["RewriterPipeline", "lift_rewriter_pass"]
