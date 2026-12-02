"""Report generation, compliance monoid aggregation, and changelog formatting."""

from __future__ import annotations

import functools
import typing

from ml_ecosystem_snapshots import (
  COMPLIANCE_REPORT_MONOID,
  DIFF_CHANGELOG_PRETTY,
  DIFF_RESULT_MONOID,
  ComplianceReport,
)
from ml_ecosystem_snapshots.diff import DiffResult
from pydantic import JsonValue

from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.manager import SemanticsManager


def merge_compliance_reports(reports: typing.Iterable[ComplianceReport]) -> ComplianceReport:
  """Aggregate multiple `ComplianceReport` records via `COMPLIANCE_REPORT_MONOID`.

  Args:
      reports: Iterable of `ComplianceReport` instances across files or frameworks.

  Returns:
      Combined `ComplianceReport` preserving mismatched symbols and totals.
  """
  return functools.reduce(
    COMPLIANCE_REPORT_MONOID.combine,
    reports,
    COMPLIANCE_REPORT_MONOID.empty(),
  )


def merge_diff_results_and_render(diffs: typing.Iterable[DiffResult]) -> tuple[DiffResult, str]:
  """Combine multiple `DiffResult` values via `DIFF_RESULT_MONOID` and render via `DIFF_CHANGELOG_PRETTY`.

  Args:
      diffs: Iterable of `DiffResult` snapshot diffs.

  Returns:
      Pair `(combined_diff_result, markdown_changelog)`.
  """
  combined = functools.reduce(
    DIFF_RESULT_MONOID.combine,
    diffs,
    DIFF_RESULT_MONOID.empty(),
  )
  return combined, str(DIFF_CHANGELOG_PRETTY.render(combined))


def generate_audit_report(
  manager: SemanticsManager,
  snapshots: typing.Mapping[str, typing.Mapping[str, RuntimeTensorOrValue]],
  errors: list[str],
  checksums: dict[str, str] | None = None,
) -> dict[str, JsonValue]:
  """Generates a structured audit report dictionary across all supported targets.

  Args:
      manager: The active SemanticsManager instance.
      snapshots: Flattened snapshot lookup dictionary.
      errors: List of detected error strings.
      checksums: Optional dictionary of snapshot file SHA-256 checksums.

  Returns:
      A dictionary detailing coverage, mapped operation counts, and error metrics.
  """
  targets = ["torch", "jax", "mlx", "keras", "nvidia_sass", "rdna", "ir", "array_api", "scipy", "safetensors"]
  target_metrics: dict[str, JsonValue] = {}

  for target in targets:
    mapped_count = 0
    for op_details in manager.data.values():
      variants = op_details.get("variants")
      if isinstance(variants, dict) and target in variants:
        mapped_count += 1

    target_errors = [e for e in errors if f"[{target}]" in e]
    target_metrics[target] = {
      "mapped_operations": mapped_count,
      "snapshot_symbols": len(snapshots.get(target, {})),
      "errors": len(target_errors),
      "status": "valid" if len(target_errors) == 0 else "mismatched",
    }

  loaded_snaps: list[JsonValue] = [str(k) for k in snapshots]
  checksum_json: dict[str, JsonValue] = {str(k): str(v) for k, v in (checksums or {}).items()}

  return {
    "total_operations": len(manager.data),
    "loaded_snapshots": loaded_snaps,
    "snapshot_checksums": checksum_json,
    "total_errors": len(errors),
    "status": "pass" if len(errors) == 0 else "fail",
    "targets": target_metrics,
  }
