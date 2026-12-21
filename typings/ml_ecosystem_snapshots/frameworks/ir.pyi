"""Strict type stubs for `ml_ecosystem_snapshots.frameworks.ir` (v0.0.10)."""

from ml_ecosystem_snapshots.utils import LivePythonTarget
from ml_switcheroo_ir.schema.ghost import GhostRef, SemanticTier

IR_EXPORTED_SYMBOLS: tuple[str, ...]

def collect_api(category: SemanticTier, include_nonpublic: bool = ...) -> list[GhostRef]:
  """Collect `ml_switcheroo_ir` API symbols dynamically for supported semantic tiers.

  Args:
      category: Target `SemanticTier` category.
      include_nonpublic: Whether to include private symbols.

  Returns:
      List of dynamically introspected `GhostRef` definitions.
  """

def extract_ir_summary_doc(name: str, target: LivePythonTarget, fallback_prefix: str) -> str:
  """Extract a single-line summary docstring for `target` with a deterministic fallback.

  Args:
      name: Public symbol name.
      target: Runtime symbol object.
      fallback_prefix: Prefix used when docstring is unavailable.

  Returns:
      Non-empty summary documentation line.
  """

def inspect_ir_symbol(name: str, target: LivePythonTarget) -> GhostRef:
  """Build a `GhostRef` for a single exported `ml_switcheroo_ir` symbol.

  Args:
      name: Public symbol name in `ml_switcheroo_ir`.
      target: Runtime class, enum, protocol, type alias, constant, or function object.

  Returns:
      Constructed `GhostRef` with live parameters, return type, and docstring.
  """

__all__ = [
  "IR_EXPORTED_SYMBOLS",
  "collect_api",
  "extract_ir_summary_doc",
  "inspect_ir_symbol",
]
