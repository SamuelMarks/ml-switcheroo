"""Strict type stubs for `ml_switcheroo_compiler.core.config` (v0.0.6)."""

from contextlib import AbstractContextManager

def EagerExecutionScope(enabled: bool = ...) -> AbstractContextManager[None]:
  """Temporarily override `config.eager_mode` with explicit precedence over `SWITCHEROO_EAGER_MODE`.

  Args:
      enabled: Desired eager execution mode inside the scope.

  Returns:
      Context manager applying the scoped eager execution flag.
  """

def EagerMode() -> AbstractContextManager[None]:
  """Provide context manager to temporarily enable eager execution mode.

  Returns:
      Context manager with eager mode enabled.
  """

__all__ = [
  "EagerExecutionScope",
  "EagerMode",
]
