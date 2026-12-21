"""Strict type stubs for `ml_ecosystem_snapshots.frameworks.onnx_spec` (v0.0.10)."""

from ml_ecosystem_snapshots.frameworks._base import CanonicalSsaOpSpec
from ml_switcheroo_ir.schema.ghost import GhostRef, SemanticTier

CANONICAL_ONNX_OPS: list[CanonicalSsaOpSpec]

def _load_onnx_ops() -> list[CanonicalSsaOpSpec]:
  """Load ONNX operator definitions from `onnx.defs` or canonical fallback.

  Returns:
      List of ONNX operator specifications.
  """

def load_onnx_ops() -> list[CanonicalSsaOpSpec]:
  """Load ONNX operator definitions from `onnx.defs` or canonical fallback.

  Returns:
      List of ONNX operator specifications.
  """

def collect_api(category: SemanticTier, include_nonpublic: bool = ...) -> list[GhostRef]:
  """Collect ONNX operator definitions for the specified semantic tier.

  Args:
      category: Target `SemanticTier` category.
      include_nonpublic: Whether to include non-public or preview operations.

  Returns:
      List of `GhostRef` objects representing ONNX operators.
  """
