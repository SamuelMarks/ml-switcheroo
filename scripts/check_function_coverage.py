"""Per-Function, Module, Statement, and Branch Coverage Verifier for ml-switcheroo.

Inspects a `coverage.py` JSON report (or generates one directly from a `.coverage`
data file) and verifies that every tracked `.py` file on disk, module-level `""`
scope, function, method, and nested closure in `src/`, `scripts/`, and `docs/`
achieves 100% statement and 100% branch coverage with zero unmeasured blind spots.
"""

import argparse
import sys
import tempfile
from pathlib import Path
from typing import Sequence

import coverage
from pydantic import BaseModel, ConfigDict


class CoverageSummaryModel(BaseModel):
  """Summary metrics for a single file or function in a coverage JSON report.

  Attributes:
      num_statements: Total executable statements in scope.
      missing_lines: Count of unexecuted statements.
      num_branches: Total conditional branches in scope.
      missing_branches: Count of unexecuted conditional branches.
  """

  model_config = ConfigDict(extra="ignore")

  num_statements: int = 0
  missing_lines: int = 0
  num_branches: int = 0
  missing_branches: int = 0


class FunctionEntryModel(BaseModel):
  """Per-function coverage entry emitted by `coverage.py` (>=7.6).

  Attributes:
      start_line: 1-based line number where the function definition begins.
      missing_lines: List of 1-based line numbers missed inside the function.
      summary: Aggregated statement and branch counts for this function.
  """

  model_config = ConfigDict(extra="ignore")

  start_line: int
  missing_lines: list[int] = []
  summary: CoverageSummaryModel


class FileCoverageModel(BaseModel):
  """Per-file coverage entry containing file-level and function-level metrics.

  Attributes:
      summary: File-wide statement and branch coverage summary.
      missing_lines: Unexecuted 1-based line numbers across the file.
      functions: Mapping from function/method qualified name to its coverage entry.
  """

  model_config = ConfigDict(extra="ignore")

  summary: CoverageSummaryModel
  missing_lines: list[int] = []
  functions: dict[str, FunctionEntryModel] = {}


class CoverageReportModel(BaseModel):
  """Top-level `coverage.json` schema model.

  Attributes:
      files: Mapping from relative or absolute file path to its coverage entry.
  """

  model_config = ConfigDict(extra="ignore")

  files: dict[str, FileCoverageModel] = {}


def load_coverage_report(json_file: Path | None, data_file: Path) -> CoverageReportModel:
  """Load and validate a `CoverageReportModel` from JSON or a `.coverage` SQLite file.

  Args:
      json_file: Optional path to a pre-generated `coverage.json` report.
      data_file: Path to a `.coverage` data file used when `json_file` is `None`.

  Returns:
      Validated `CoverageReportModel` instance.

  Raises:
      FileNotFoundError: If neither `json_file` nor `data_file` exists on disk.
  """
  if json_file is not None:
    if not json_file.is_file():
      raise FileNotFoundError(f"Coverage JSON file not found: {json_file}")
    return CoverageReportModel.model_validate_json(json_file.read_text(encoding="utf-8"))

  if not data_file.is_file():
    raise FileNotFoundError(f"Coverage data file not found: {data_file}")

  cov = coverage.Coverage(data_file=str(data_file))
  cov.load()
  with tempfile.NamedTemporaryFile(mode="r+", suffix=".json", encoding="utf-8") as tmp:
    cov.json_report(outfile=tmp.name, show_contexts=False)
    raw_json = Path(tmp.name).read_text(encoding="utf-8")
  return CoverageReportModel.model_validate_json(raw_json)


_EXCLUDED_DIR_PARTS: frozenset[str] = frozenset({"_build", "__pycache__", ".venv", "build", "dist", ".eggs"})


def discover_expected_python_files(source_roots: Sequence[Path]) -> list[Path]:
  """Discover all `.py` files on disk under `source_roots` excluding build/cache directories.

  Args:
      source_roots: Sequence of directory or file paths to inventory.

  Returns:
      Sorted list of discovered `.py` paths.
  """
  discovered: list[Path] = []
  for root in source_roots:
    if root.is_file() and root.suffix == ".py":
      discovered.append(root)
    elif root.is_dir():
      discovered.extend(
        candidate for candidate in sorted(root.rglob("*.py")) if not (_EXCLUDED_DIR_PARTS & set(candidate.parts))
      )
  return sorted(set(discovered))


def _check_single_file_entry(file_path: str, file_cov: FileCoverageModel) -> list[str]:
  """Collect module-scope, function-scope, and file-summary violations for `file_cov`.

  Args:
      file_path: Reported file path key in `report.files`.
      file_cov: `FileCoverageModel` entry for `file_path`.

  Returns:
      List of formatted violation messages for `file_path`.
  """
  violations: list[str] = []
  for func_name in sorted(file_cov.functions):
    fn_entry = file_cov.functions[func_name]
    scope_label = f"Function '{func_name}'" if func_name else "Module scope '<module>'"
    if fn_entry.summary.num_statements > 0 and fn_entry.summary.missing_lines > 0:
      violations.append(
        f"{file_path}:{fn_entry.start_line}: {scope_label} missed "
        f"{fn_entry.summary.missing_lines} statement(s): {fn_entry.missing_lines}"
      )
    if fn_entry.summary.num_branches > 0 and fn_entry.summary.missing_branches > 0:
      violations.append(
        f"{file_path}:{fn_entry.start_line}: {scope_label} missed {fn_entry.summary.missing_branches} branch(es)"
      )

  if file_cov.summary.missing_lines > 0:
    violations.append(
      f"{file_path}:1: File missed {file_cov.summary.missing_lines} statement(s): {file_cov.missing_lines}"
    )
  if file_cov.summary.missing_branches > 0:
    violations.append(f"{file_path}:1: File missed {file_cov.summary.missing_branches} branch(es)")
  return violations


def check_report_violations(
  report: CoverageReportModel,
  source_roots: Sequence[Path] | None = None,
) -> list[str]:
  """Collect all unmeasured-file, module-scope, function-, statement-, and branch-level violations.

  Args:
      report: Parsed `CoverageReportModel` to audit.
      source_roots: Optional disk directories/files cross-checked against `report.files`
          to detect unimported `0%` blind spots.

  Returns:
      Ordered list of human-readable violation messages (empty if 100% covered).
  """
  if not report.files:
    return ["Coverage report contains zero tracked files."]

  violations: list[str] = []
  if source_roots:
    measured_resolved = {Path(fp).resolve() for fp in report.files}
    violations.extend(
      f"{disk_py}:1: File is unmeasured (missing from coverage report)."
      for disk_py in discover_expected_python_files(source_roots)
      if disk_py.resolve() not in measured_resolved
    )

  for file_path in sorted(report.files):
    violations.extend(_check_single_file_entry(file_path, report.files[file_path]))

  return violations


def main(argv: Sequence[str] | None = None) -> int:
  """Execute CLI verification of 100% function, module, line, and branch coverage.

  Args:
      argv: Command-line arguments (defaults to `sys.argv[1:]` when `None`).

  Returns:
      Exit code (`0` if 100% covered, `1` if missing files or violations exist).
  """
  parser = argparse.ArgumentParser(description="Verify 100% function, module, line, and branch test coverage.")
  parser.add_argument(
    "--json-file",
    type=Path,
    default=None,
    help="Optional path to an existing coverage.json report.",
  )
  parser.add_argument(
    "--data-file",
    type=Path,
    default=Path(".coverage"),
    help="Path to the .coverage data file (default: .coverage).",
  )
  parser.add_argument(
    "--source-roots",
    nargs="*",
    type=Path,
    default=[Path("src"), Path("scripts"), Path("docs")],
    help="Source roots cross-checked on disk for unmeasured .py files.",
  )
  args = parser.parse_args(argv)

  try:
    report = load_coverage_report(args.json_file, args.data_file)
  except FileNotFoundError as exc:
    print(str(exc), file=sys.stderr)
    return 1

  violations = check_report_violations(report, source_roots=args.source_roots)
  if violations:
    for violation in violations:
      print(violation, file=sys.stderr)
    return 1

  return 0


if __name__ == "__main__":
  sys.exit(main())
