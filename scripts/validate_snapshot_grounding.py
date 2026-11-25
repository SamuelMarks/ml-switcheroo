"""Validates framework mappings against extracted snapshots.

Provides a unified entrypoint delegating to `scripts.audit_against_snapshots`
and the canonical `scripts.snapshots` grounding engine.
"""

import sys
import typing
from pathlib import Path

from ml_switcheroo_ir import Invalid, Valid, Validation
from ml_switcheroo_ir.typeclasses import collect_unit_validations, tuple_monoid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.audit_against_snapshots import main
from scripts.snapshots.ast_auditor import (
  NVIDIA_SASS_KNOWN_INSTRUCTIONS,
  RDNA_KNOWN_INSTRUCTIONS,
  audit_frameworks,
  audit_inline_snippets,
  audit_python_ast,
  extract_api_calls,
)
from scripts.snapshots.loader import (
  GroundingEngine,
  _flatten_single_framework,
  _resolve_grounding_engine,
  compute_snapshot_checksums,
  load_snapshots,
  load_snapshots_multi,
)
from scripts.snapshots.reporter import generate_audit_report


def validate_grounding_applicative(
  violations_by_framework: typing.Mapping[str, typing.Sequence[str]],
) -> Validation[tuple[str, ...], tuple[str, ...]]:
  """Accumulate complete snapshot grounding violation sets across all frameworks via `Validation`.

  Args:
      violations_by_framework: Mapping of framework key to sequence of grounding violation strings.

  Returns:
      `Valid(tuple_of_clean_frameworks)` when zero violations exist, or `Invalid(all_violations)`.
  """
  checks: list[Validation[tuple[str, ...], None]] = []
  clean_frameworks: list[str] = []
  for fw, violations in sorted(violations_by_framework.items()):
    if violations:
      checks.append(Invalid(tuple(f"[{fw}] {v}" for v in violations)))
    else:
      checks.append(Valid(None))
      clean_frameworks.append(fw)

  errors: tuple[str, ...] = collect_unit_validations(tuple_monoid(), checks)
  if not errors:
    return Valid(tuple(clean_frameworks))
  return Invalid(errors)


__all__ = [
  "NVIDIA_SASS_KNOWN_INSTRUCTIONS",
  "RDNA_KNOWN_INSTRUCTIONS",
  "GroundingEngine",
  "_flatten_single_framework",
  "_resolve_grounding_engine",
  "audit_frameworks",
  "audit_inline_snippets",
  "audit_python_ast",
  "compute_snapshot_checksums",
  "extract_api_calls",
  "generate_audit_report",
  "load_snapshots",
  "load_snapshots_multi",
  "main",
  "validate_grounding_applicative",
]

if __name__ == "__main__":
  sys.exit(main())
