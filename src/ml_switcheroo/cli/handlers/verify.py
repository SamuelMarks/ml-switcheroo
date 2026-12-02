"""CLI verification commands.

Handles the execution of the verification suite (CI) and optional auto-repair logic.
"""

import json
from pathlib import Path

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.hooks import load_plugins
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import CliConfigurationFault, SwitcherooDomainError
from ml_switcheroo.exceptions import MLSwitcherooError
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.testing.batch_runner import BatchValidator
from ml_switcheroo.testing.bisector import SemanticsBisector
from ml_switcheroo.utils.console import log_error, log_info, log_success, log_warning
from ml_switcheroo.utils.readme_editor import ReadmeEditor


def ci_monadic(
  update_readme: bool,
  readme_path: Path,
  json_report: Path | None,
  repair: bool = False,
) -> CompileM[None, int, SwitcherooDomainError]:
  """Execute CI verification suite inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      update_readme: If True, updates the compatibility matrix in ``readme_path``.
      readme_path: Path to the README file.
      json_report: Optional path to dump results JSON.
      repair: If True, attempts to automatically relax tolerances for failing tests via bisection.

  Returns:
      ``CompileM`` yielding exit code ``0`` or failing with ``CliConfigurationFault``.
  """
  try:
    config = RuntimeConfig.load()
    if config.plugin_paths:
      loaded = load_plugins(extra_dirs=config.plugin_paths)
      if loaded > 0:
        log_info(f"Loaded {loaded} external extensions for CI environment.")
  except (OSError, ValueError, TypeError, RuntimeError, MLSwitcherooError) as e:
    log_warning(f"Could not load project config: {e}")

  semantics = SemanticsManager()
  log_info("Running Verification Suite...")
  validator = BatchValidator(semantics)

  tests_path = Path("tests")
  manual_tests_dir: Path | None = tests_path if tests_path.exists() else None

  results = validator.run_all(verbose=True, manual_test_dir=manual_tests_dir)

  if repair:
    log_info("Starting Auto-Repair Bisection for failing operations...")
    bisector = SemanticsBisector(validator.runner)
    repaired_count = 0
    failures = {op for op, passed in results.items() if not passed}

    for op_name in failures:
      log_info(f"Attempting repair for '{op_name}'...")
      defn = semantics.get_definition_by_id(op_name)
      if not defn:
        continue

      patch = bisector.propose_fix(op_name, defn)
      if patch:
        semantics.update_definition(op_name, patch)
        results[op_name] = True
        repaired_count += 1
        log_success(f"Repaired '{op_name}' with new constraints.")
      else:
        log_warning(f"Could not repair '{op_name}'.")

    if repaired_count > 0:
      log_success(f"Auto-Repair completed. Fixed {repaired_count} operations.")
    else:
      log_info("Auto-Repair yielded no fixes.")

  pass_count = sum(results.values())
  print(f"\n📊 Results: {pass_count}/{len(results)} mappings verified.")

  if update_readme:
    editor = ReadmeEditor(semantics, readme_path)
    editor.update_matrix(results)

  if json_report:
    try:
      json_report.parent.mkdir(parents=True, exist_ok=True)
      with open(json_report, "wt", encoding="utf-8") as f:
        json.dump(results, f, indent=2, sort_keys=True)
      log_success(f"Verification report saved to [path]{json_report}[/path]")
    except (OSError, TypeError, ValueError, RuntimeError) as e:
      return CompileM.fail(CliConfigurationFault(field_name="json_report", detail=f"Failed to save report: {e}"))
  return CompileM.pure(0)


def handle_ci(update_readme: bool, readme_path: Path, json_report: Path | None, repair: bool = False) -> int:
  """Handle 'ci' command.

  Args:
      update_readme: If True, updates the compatibility matrix in the README.
      readme_path: Path to the README file.
      json_report: Optional path to dump results JSON.
      repair: If True, attempts to automatically relax tolerances for failing tests via bisection.

  Returns:
      int: Exit code (0 on success, 1 on error).

  """
  return interpret_cli_compile_m(
    ci_monadic(update_readme=update_readme, readme_path=readme_path, json_report=json_report, repair=repair),
    error_logger=log_error,
  )
