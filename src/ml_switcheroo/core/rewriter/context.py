"""Rewriter Context Module.

This module provides the `RewriterContext` container, which holds the shared state
for the transpilation pipeline. It decouples state management (Symbol Tables,
Scopes, Configuration) from the logic transformers (RewriterStages), enabling
a composition-based architecture.
"""

import dataclasses
import typing
from collections.abc import Callable

from pydantic import BaseModel, JsonValue

from ml_switcheroo.analysis.symbol_table import SymbolTable
from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.hooks import HookContext, HookRegistry, get_default_hook_registry
from ml_switcheroo.core.monad import DIAGNOSTIC_LOG_MONOID, DiagnosticLog
from ml_switcheroo.core.rewriter.types import LexicalRewriteEnv, SignatureContext
from ml_switcheroo.core.runtime_models import RuntimeTraceReport
from ml_switcheroo.core.tracer import TraceLogger, get_tracer
from ml_switcheroo.exceptions import ConfigurationError
from ml_switcheroo.semantics.resolution import query_framework_traits
from ml_switcheroo.semantics.schema import PluginTraits

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


@dataclasses.dataclass(frozen=True, slots=True)
class EscapeHatchEntry:
  """Immutable escape-hatch diagnostic entry recorded on a statement lexical frame.

  Attributes:
      reason: Deterministic failure message explaining why translation stopped.
      hint: Optional actionable completion hint for a human developer or LLM.
  """

  reason: str
  hint: str | None = None


@typing.runtime_checkable
class _ModelDumpProtocol(typing.Protocol):
  """Protocol for objects providing a `model_dump()` method."""

  def model_dump(self) -> dict[str, JsonValue]:
    """Dump object fields to a dictionary.

    Returns:
        Dictionary of field values.
    """


def _has_model_dump(
  obj: BaseModel | _ModelDumpProtocol | JsonValue,
) -> typing.TypeGuard[_ModelDumpProtocol]:
  """Check if `obj` provides a callable `model_dump` method.

  Args:
      obj: Candidate object.

  Returns:
      True if `obj` has `model_dump`.
  """
  if obj is None or isinstance(obj, (dict, list, str, int, float, bool)):
    return False
  return isinstance(obj, _ModelDumpProtocol)


class SemanticsProtocol(typing.Protocol):
  """Minimal structural protocol for semantics managers in RewriterContext."""


def _is_semantics_mgr(
  obj: "SemanticsManager | SemanticsProtocol | None",
) -> typing.TypeGuard["SemanticsManager"]:
  """Narrow `obj` to `SemanticsManager`.

  Args:
      obj: Semantics manager or mock object.

  Returns:
      True when `obj` is non-None.
  """
  return obj is not None


class RewriterContext:
  """Shared state container for the rewriting pipeline.

  Encapsulates all mutable state required during the AST traversal, allowing
  multiple `RewriterStage` passes to operate on a consistent context.
  """

  def __init__(
    self,
    semantics: "SemanticsManager | SemanticsProtocol | None",
    config: RuntimeConfig | None = None,
    symbol_table: SymbolTable | None = None,
    arg_injector: typing.Callable[[str, str | None], None] | None = None,
    preamble_injector: typing.Callable[[str], None] | None = None,
    runtime_trace: RuntimeTraceReport | None = None,
    hook_registry: HookRegistry | None = None,
  ) -> None:
    """Initialize the context.

    Args:
        semantics: The Semantic Knowledge Base manager.
        config: The runtime configuration for the conversion.
        symbol_table: Pre-computed symbol table for type resolution.
        arg_injector: Callback to inject arguments into the current function scope.
        preamble_injector: Callback to inject code blocks into the current scope.
        runtime_trace: Optional on-device forward and backward execution telemetry report.
        hook_registry: Optional isolated ``HookRegistry`` instance for plugin lookup.

    Raises:
        ConfigurationError: If ``semantics`` is ``None``.
    """
    if config is None:
      config = RuntimeConfig()
    if not _is_semantics_mgr(semantics):
      raise ConfigurationError("RewriterContext requires a non-None SemanticsManager instance.")
    self.semantics: "SemanticsManager" = semantics
    self.config = config
    self.symbol_table = symbol_table
    self.runtime_trace = runtime_trace
    self.hook_registry: HookRegistry = hook_registry if hook_registry is not None else get_default_hook_registry()
    self.tracer: TraceLogger = get_tracer()

    # -- Core State --
    # Tracks variable scopes (e.g. stateful variables in classes)
    self.scope_stack: list[set[str]] = [set()]

    # Tracks function signatures being visited (for argument injection)
    self.signature_stack: list[SignatureContext] = []

    # Maps import aliases to canonical names (e.g., 't' -> 'torch')
    self.alias_map: dict[str, str] = {}

    # Accumulates error/warning/hint messages for the current statement via lexical stack frames
    self._stmt_diag_stack: list[tuple[list[str], list[str]]] = [([], [])]
    self._stmt_hints_stack: list[list[str]] = [[]]

    # Pure Writer outputs (monoidal DiagnosticLog + module-level preamble buffer)
    self.diagnostic_log: DiagnosticLog = DIAGNOSTIC_LOG_MONOID.empty()
    self.module_preamble: list[str] = []
    self._satisfied_preamble_injections: set[str] = set()

    # Lexical Reader environment stack (pushed/popped symmetrically per AST subtree)
    self._lexical_env_stack: list[LexicalRewriteEnv] = [
      LexicalRewriteEnv(
        config=self.config,
        semantics=self.semantics,
        symbol_table=self.symbol_table,
        runtime_trace=self.runtime_trace,
        hook_registry=self.hook_registry,
      )
    ]

    # -- Helpers --
    # Provide default injectors that mutate context state if caller didn't provide overrides
    # This ensures plugins calling ctx.inject_* work out-of-the-box in standard pipeline/rewriter.
    final_arg_injector = arg_injector if arg_injector else self._default_arg_injector
    final_pre_injector = preamble_injector if preamble_injector else self._default_preamble_injector

    self.hook_context = HookContext(
      semantics=self.semantics,
      config=config,
      arg_injector=final_arg_injector,
      preamble_injector=final_pre_injector,
      symbol_table=symbol_table,
      hook_registry=self.hook_registry,
    ).bind_diagnostic_reporters(
      failure_reporter=self._report_hook_failure,
      warning_reporter=self.report_warning,
    )

    # Pre-populate alias map with source defaults
    self._hydrate_source_aliases()

  def with_tracer(self, tracer: TraceLogger) -> "RewriterContext":
    """Bind an explicit ``TraceLogger`` to this context and return ``self``.

    Args:
        tracer: Explicit ``TraceLogger`` instance to use during rewriting.

    Returns:
        This ``RewriterContext`` instance with ``self.tracer`` updated.
    """
    self.tracer = tracer
    return self

  @property
  def lexical_env(self) -> LexicalRewriteEnv:
    """Return the innermost immutable `LexicalRewriteEnv` frame.

    Returns:
        Active `LexicalRewriteEnv`.
    """
    return self._lexical_env_stack[-1]

  def push_lexical_env(
    self,
    modify: Callable[[LexicalRewriteEnv], LexicalRewriteEnv],
  ) -> LexicalRewriteEnv:
    """Push a lexically scoped `Reader.local` frame derived via `modify(self.lexical_env)`.

    Args:
        modify: Pure transformation `LexicalRewriteEnv -> LexicalRewriteEnv`.

    Returns:
        Newly pushed `LexicalRewriteEnv` frame.
    """
    next_env = modify(self.lexical_env)
    self._lexical_env_stack.append(next_env)
    return next_env

  def pop_lexical_env(self) -> LexicalRewriteEnv:
    """Pop and return the innermost `LexicalRewriteEnv` frame (preserving root frame if at depth 1).

    Returns:
        Popped `LexicalRewriteEnv` frame.
    """
    if len(self._lexical_env_stack) > 1:
      return self._lexical_env_stack.pop()
    return self._lexical_env_stack[0]

  @property
  def in_module_class(self) -> bool:
    """Return whether the current lexical AST frame is directly inside a framework `Module` class.

    Returns:
        Boolean `in_module_class` flag from `self.lexical_env`.
    """
    return self.lexical_env.in_module_class

  @in_module_class.setter
  def in_module_class(self, value: bool) -> None:
    """Update `in_module_class` on the active lexical frame for backward-compatible callers.

    Args:
        value: New boolean `in_module_class` value.
    """
    self._lexical_env_stack[-1] = dataclasses.replace(self.lexical_env, in_module_class=value)

  @property
  def enclosing_class_name(self) -> str | None:
    """Return the name of the innermost enclosing `ClassDef`, if any.

    Returns:
        Enclosing class name string or `None`.
    """
    return self.lexical_env.enclosing_class_name

  @property
  def current_stmt_errors(self) -> list[str]:
    """Return mutable error buffer for the active statement lexical frame.

    Returns:
        List of error strings for the current statement.
    """
    return self._stmt_diag_stack[-1][0]

  @current_stmt_errors.setter
  def current_stmt_errors(self, errors: list[str]) -> None:
    """Replace the error buffer on the active statement lexical frame.

    Args:
        errors: New error list for the current statement.
    """
    _, warnings = self._stmt_diag_stack[-1]
    self._stmt_diag_stack[-1] = (errors, warnings)

  @property
  def current_stmt_warnings(self) -> list[str]:
    """Return mutable warning buffer for the active statement lexical frame.

    Returns:
        List of warning strings for the current statement.
    """
    return self._stmt_diag_stack[-1][1]

  @current_stmt_warnings.setter
  def current_stmt_warnings(self, warnings: list[str]) -> None:
    """Replace the warning buffer on the active statement lexical frame.

    Args:
        warnings: New warning list for the current statement.
    """
    errors, _ = self._stmt_diag_stack[-1]
    self._stmt_diag_stack[-1] = (errors, warnings)

  @property
  def current_stmt_hints(self) -> list[str]:
    """Return mutable completion-hint buffer for the active statement lexical frame.

    Returns:
        List of hint strings for the current statement.
    """
    return self._stmt_hints_stack[-1]

  def _report_hook_failure(self, reason: str, hint: str | None) -> None:
    """Bridge ``HookContext.report_failure`` callback into ``self.report_failure``.

    Args:
        reason: Failure explanation text.
        hint: Optional completion hint text.
    """
    self.report_failure(reason, hint=hint)

  def report_failure(self, reason: str, *, hint: str | None = None) -> None:
    """Record a statement-scoped failure (and optional hint) and emit an ``ESCAPE_HATCH`` diagnostic.

    Args:
        reason: Deterministic explanation of why translation could not complete.
        hint: Optional actionable completion hint for a human developer or LLM.
    """
    entry = EscapeHatchEntry(reason=reason, hint=hint)
    self.current_stmt_errors.append(entry.reason)
    if entry.hint is not None and entry.hint.strip():
      self.current_stmt_hints.append(entry.hint.strip())
    self.emit_diagnostic(
      entry.reason,
      code="ESCAPE_HATCH",
      severity=DiagnosticSeverity.ESCAPE_HATCH,
    )

  def report_warning(self, message: str) -> None:
    """Record a statement-scoped warning and emit a ``WARNING`` diagnostic.

    Args:
        message: Human-readable warning message.
    """
    self.current_stmt_warnings.append(message)
    self.emit_diagnostic(
      message,
      code="WARNING",
      severity=DiagnosticSeverity.WARNING,
    )

  def enter_statement_scope(self) -> None:
    """Push a fresh `(errors, warnings, hints)` statement frame so nested statements isolate diagnostics."""
    self._stmt_diag_stack.append(([], []))
    self._stmt_hints_stack.append([])

  def leave_statement_scope_full(self) -> tuple[list[str], list[str], list[str]]:
    """Pop and return `(errors, warnings, hints)` for the completed statement frame.

    Returns:
        Tuple `(errors, warnings, hints)` recorded within the statement scope.
    """
    if len(self._stmt_diag_stack) > 1:
      errors, warnings = self._stmt_diag_stack.pop()
      hints = self._stmt_hints_stack.pop()
      return errors, warnings, hints
    errors, warnings = self._stmt_diag_stack[0]
    hints = list(self._stmt_hints_stack[0])
    self._stmt_diag_stack[0] = ([], [])
    self._stmt_hints_stack[0] = []
    return errors, warnings, hints

  def leave_statement_scope(self) -> tuple[list[str], list[str]]:
    """Pop and return `(errors, warnings)` for the completed statement frame.

    Returns:
        Tuple `(errors, warnings)` recorded within the statement scope.
    """
    errors, warnings, _ = self.leave_statement_scope_full()
    return errors, warnings

  def emit_diagnostic(
    self,
    message: str,
    *,
    code: str = "REWRITER",
    severity: DiagnosticSeverity = DiagnosticSeverity.WARNING,
  ) -> None:
    """Append a structured `Diagnostic` to `self.diagnostic_log` via `DIAGNOSTIC_LOG_MONOID`.

    Args:
        message: Diagnostic message text.
        code: Diagnostic identifier code.
        severity: Diagnostic severity classification.
    """
    diag = Diagnostic(code=code, severity=severity, message=message)
    self.diagnostic_log = DIAGNOSTIC_LOG_MONOID.combine(
      self.diagnostic_log,
      DiagnosticLog(diagnostics=(diag,)),
    )

  @property
  def preamble_statements(self) -> tuple[str, ...]:
    """Return an immutable snapshot of queued module-level preamble statements.

    Returns:
        Tuple of preamble statement strings.
    """
    return tuple(self.module_preamble)

  def _default_arg_injector(self, name: str, annotation: str | None) -> None:
    """Supply callback: Appends to the current signature context.

    Args:
        name: Name of the argument to inject.
        annotation: Optional type annotation for the argument.

    Returns:
        None
    """
    if self.signature_stack:
      # Avoid duplicates in list
      current_ctx = self.signature_stack[-1]
      existing = {n for n, _ in current_ctx.injected_args}
      if name not in existing:
        current_ctx.injected_args.append((name, annotation))

  def _default_preamble_injector(self, code: str) -> None:
    """Supply callback: Injects to function body or module header.

    Args:
        code: The block of code to inject.

    Returns:
        None
    """
    is_import = code.lstrip().startswith("import ") or code.lstrip().startswith("from ")
    if self.signature_stack and not is_import:
      # Inside a function: queue for body injection
      # Dedup based on presence in current stack frame
      current_ctx = self.signature_stack[-1]
      if code not in current_ctx.preamble_stmts:
        current_ctx.preamble_stmts.append(code)
    else:
      # Global scope: queue for module header
      # Check against cache to prevent duplicate injection
      if code not in self._satisfied_preamble_injections:
        self.module_preamble.append(code)
        self._satisfied_preamble_injections.add(code)

  @property
  def source_framework(self) -> str:
    """Return effective source framework string.

    Returns:
        The source framework identifier as a string.
    """
    return str(self.config.effective_source)

  @property
  def target_framework(self) -> str:
    """Return effective target framework string.

    Returns:
        The target framework identifier as a string.
    """
    return str(self.config.effective_target)

  @property
  def plugin_traits(self) -> PluginTraits:
    """Return plugin traits for target framework.

    Returns:
        PluginTraits for the target framework.
    """
    return self.hook_context.plugin_traits

  def _hydrate_source_aliases(self) -> None:
    """Load default aliases for the source framework from semantics config.

    Returns:
        None
    """
    try:
      fw_traits = query_framework_traits(self.semantics, self.source_framework)
      if fw_traits.alias is not None and fw_traits.alias.name:
        self.alias_map[fw_traits.alias.name] = fw_traits.alias.name
        return

      fw_conf = self.semantics.get_framework_config(self.source_framework)
      if not fw_conf:
        return

      alias_raw = fw_conf.get("alias")
      alias_info = alias_raw.model_dump() if _has_model_dump(alias_raw) else alias_raw

      if isinstance(alias_info, dict):
        name = alias_info.get("name")
        if isinstance(name, str) and name:
          self.alias_map[name] = name
    except (KeyError, TypeError, AttributeError, ValueError, RuntimeError) as exc:
      import logging

      logging.getLogger(__name__).debug("Startup alias hydration skipped: %s", exc)


__all__ = ["EscapeHatchEntry", "RewriterContext", "SignatureContext"]
