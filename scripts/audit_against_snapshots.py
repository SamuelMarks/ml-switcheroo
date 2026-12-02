"""Audits framework mappings against actual extracted snapshots (`ml_ecosystem_snapshots` `v0.0.9`).

Validates that APIs and parameters mapped in ODL/JSON exist in the real snapshots.
"""

from __future__ import annotations

import argparse
import importlib.resources
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml_switcheroo.semantics.file_loader import KnowledgeBaseLoader
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.registry_loader import RegistryLoader
from scripts.snapshots.ast_auditor import (
  NVIDIA_SASS_KNOWN_INSTRUCTIONS,
  RDNA_KNOWN_INSTRUCTIONS,
  audit_frameworks,
  audit_inline_snippets,
  audit_python_ast,
  audit_sources_monoidally,
  extract_api_calls,
  fold_file_compliance_results,
)
from scripts.snapshots.loader import (
  GroundingEngine,
  _flatten_single_framework,
  build_grounding_engine_from_proven,
  compute_snapshot_checksums,
  load_snapshots,
  load_snapshots_multi,
  render_snapshot_stubs,
  sanitize_snapshot_type_str,
)
from scripts.snapshots.reporter import (
  generate_audit_report,
  merge_compliance_reports,
  merge_diff_results_and_render,
)

__all__ = [
  "NVIDIA_SASS_KNOWN_INSTRUCTIONS",
  "RDNA_KNOWN_INSTRUCTIONS",
  "GroundingEngine",
  "_flatten_single_framework",
  "audit_frameworks",
  "audit_inline_snippets",
  "audit_python_ast",
  "audit_sources_monoidally",
  "build_grounding_engine_from_proven",
  "compute_snapshot_checksums",
  "extract_api_calls",
  "fold_file_compliance_results",
  "generate_audit_report",
  "load_snapshots",
  "load_snapshots_multi",
  "main",
  "merge_compliance_reports",
  "merge_diff_results_and_render",
  "render_snapshot_stubs",
  "sanitize_snapshot_type_str",
]


def main() -> int:
  """Main execution function.

  Returns:
      Exit code (0 for success, 1 for failures).
  """
  parser = argparse.ArgumentParser(description="Audit against snapshots")
  parser.add_argument("--strict", action="store_true", help="Fail if any mismatches found")
  parser.add_argument(
    "--framework", type=str, default=None, help="Audit only a specific framework (e.g. rdna, nvidia_sass)"
  )
  parser.add_argument(
    "--report", "--output", dest="report_path", type=str, default=None, help="Save structured audit report to JSON"
  )
  parser.add_argument(
    "--snapshots-dir",
    action="append",
    default=[],
    help="Explicit snapshot directory to audit against (can be specified multiple times)",
  )
  args = parser.parse_args()

  mgr = SemanticsManager()
  KnowledgeBaseLoader(mgr).load_knowledge_graph()
  RegistryLoader(mgr).hydrate()

  snapshot_dirs = [Path(p) for p in args.snapshots_dir]
  snapshot_dirs.extend(
    [
      Path("../ml-ecosystem-snapshots/src/ml_ecosystem_snapshots/snapshots"),
      Path("../ml-ecosystem-snapshots/src/ml_ecosystem_snapshots/frameworks"),
      Path("../ml-ecosystem-snapshots/snapshots"),
      Path("../ml-ecosystem-snapshots"),
      Path("../ml-framework-snapshots/src/ml_ecosystem_snapshots/snapshots"),
      Path("../ml-framework-snapshots/snapshots"),
      Path("../ml-framework-snapshots"),
      Path("../ml-switcheroo-ir"),
      Path("src/ml_switcheroo/semantics"),
    ]
  )
  try:
    snap_res = importlib.resources.files("ml_ecosystem_snapshots.snapshots")
    snapshot_dirs.append(Path(str(snap_res)))
  except (TypeError, OSError):
    pass
  snapshots = load_snapshots_multi(snapshot_dirs)

  grounding_engine: GroundingEngine | None = None
  try:
    ge_dirs = [str(d) for d in snapshot_dirs if d.exists()]
    grounding_engine = GroundingEngine(base_dirs=ge_dirs)
  except (OSError, ValueError, TypeError, RuntimeError):
    grounding_engine = None

  print(f"Loaded {len(snapshots)} snapshots.")
  if args.strict:
    if not snapshots:
      print("❌ No snapshots were loaded in --strict mode.")
      return 1
    if args.framework and args.framework not in snapshots:
      print(f"❌ Requested framework '{args.framework}' not found in loaded snapshots.")
      return 1

  errors = audit_frameworks(mgr, snapshots, framework=args.framework, grounding_engine=grounding_engine)

  src_dirs = [Path("src/ml_switcheroo")]
  ast_errors = audit_python_ast(src_dirs, snapshots)
  errors.extend(ast_errors)

  snippet_errors = audit_inline_snippets(mgr, snapshots)
  errors.extend(snippet_errors)

  if args.report_path:
    checksums = compute_snapshot_checksums(snapshot_dirs)
    report = generate_audit_report(mgr, snapshots, errors, checksums=checksums)
    with open(args.report_path, "w", encoding="utf-8") as f:
      json.dump(report, f, indent=2)
    print(f"Saved audit report to {args.report_path}")

  if errors:
    print(f"❌ Found {len(errors)} mismatches:")
    for error in errors:
      print(f"  - {error}")
    if args.strict:
      return 1
  else:
    print("✅ All mapped APIs and arguments verified against snapshots.")

  return 0


if __name__ == "__main__":
  sys.exit(main())
