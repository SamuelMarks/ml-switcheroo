"""Strict type stubs for `ml_switcheroo_compiler.core.errors`."""

class CompilerError(RuntimeError):
  """Root exception for all `ml-switcheroo-compiler` errors."""

  node_id: str | None
  op_type: str | None
  backend_target: str | None
  trace_context: str | None

  def __init__(
    self,
    message: str = ...,
    node_id: str | None = ...,
    op_type: str | None = ...,
    backend_target: str | None = ...,
    trace_context: str | None = ...,
    **kwargs: str | int | float | bool | None,
  ) -> None: ...

class MissingJVPRuleError(CompilerError):
  """Raised when no JVP rule is registered for an IR operation."""

class MissingVJPRuleError(CompilerError):
  """Raised when no VJP rule is registered for an IR operation."""

__all__ = ["CompilerError", "MissingJVPRuleError", "MissingVJPRuleError"]
