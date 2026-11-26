"""Strict type stubs for `ml_switcheroo_compiler.transforms.autodiff`."""

from ml_switcheroo_ir import LogicalGraph

from ml_switcheroo_compiler.core.errors import MissingJVPRuleError as MissingJVPRuleError

def grad(
  graph: LogicalGraph,
  wrt: list[str] | str,
  output_id: str | None = ...,
) -> LogicalGraph: ...

__all__ = ["MissingJVPRuleError", "grad"]
