"""CLI Command Handlers Facade.

This module primarily re-exports handlers from `ml_switcheroo.cli.handlers`
to maintain backward compatibility with existing tests and imports. Must remain
synced with handler modules.
"""

from pathlib import Path

from ml_switcheroo.cli.handlers.convert import (
  CliConvertOptions,
  _convert_single_file,
  _print_batch_summary,
  handle_convert,
)

# New export
from ml_switcheroo.cli.handlers.convert_weights import WeightScriptGenerator
from ml_switcheroo.cli.handlers.define import handle_define
from ml_switcheroo.cli.handlers.dev import handle_docs, handle_gen_tests, handle_matrix
from ml_switcheroo.cli.handlers.verify import handle_ci
from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import SwitcherooDomainError, WeightConversionFault
from ml_switcheroo.semantics.manager import SemanticsManager

# Re-export dependent classes to satisfy test patches that target this module
from ml_switcheroo.semantics.paths import resolve_semantics_dir, resolve_snapshots_dir


# Helper wrapper for the new handler to maintain signature consistency in CLI dispatch
def handle_gen_weight_script(
  source_file: Path, out_script: Path, source_framework: str | None = None, target_framework: str | None = None
) -> int:
  """Manage for generating weight migration script.

  Delegates to the `WeightScriptGenerator` class.

  Args:
      source_file: Path to the model source code.
      out_script: Path to write the output script.
      source_framework: Source framework key (optional).
      target_framework: Target framework key (optional).

  Returns:
      int: Exit Code (0 for success, 1 for failure).

  """
  config = RuntimeConfig.load(source=source_framework, target=target_framework)
  semantics = SemanticsManager()

  generator = WeightScriptGenerator(semantics, config)
  comp: CompileM[None, int, SwitcherooDomainError] = (
    CompileM.pure(0)
    if generator.generate(source_file, out_script)
    else CompileM.fail(
      WeightConversionFault(
        source_framework=str(source_framework or "unknown"),
        target_framework=str(target_framework or "unknown"),
        parameter_key=None,
        detail=f"Weight migration script generation failed for {source_file}",
      )
    )
  )
  return interpret_cli_compile_m(comp)


__all__ = [
  "CliConvertOptions",
  "_convert_single_file",
  "_print_batch_summary",
  "handle_ci",
  "handle_convert",
  "handle_define",
  "handle_docs",
  "handle_gen_tests",
  "handle_gen_weight_script",
  "handle_matrix",
  "resolve_semantics_dir",
  "resolve_snapshots_dir",
]
