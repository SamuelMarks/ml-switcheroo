"""Define CLI Command Handler.

This module implements the logic for the `define` CLI command, which takes
a user-provided YAML file, validates it against the Operation Definition Language (ODL)
schema, and installs it into the project's knowledge base.
"""

import shutil
from pathlib import Path

import yaml
from pydantic import ValidationError

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import CliConfigurationFault, SemanticLookupFault, SwitcherooDomainError
from ml_switcheroo.exceptions import MLSwitcherooError
from ml_switcheroo.semantics.paths import resolve_semantics_dir
from ml_switcheroo.utils.console import log_error, log_success


def define_monadic(path: Path) -> CompileM[None, int, SwitcherooDomainError]:
  """Validate and install an ODL YAML definition inside ``CompileM[None, int, SwitcherooDomainError]``.

  Args:
      path: Path to the candidate ODL YAML file.

  Returns:
      ``CompileM`` yielding exit code ``0`` or failing with ``CliConfigurationFault`` / ``SemanticLookupFault``.
  """
  if not path.exists():
    return CompileM.fail(CliConfigurationFault(field_name="path", detail=f"File not found: {path}"))

  try:
    with open(path, "r", encoding="utf-8") as f:
      data = yaml.safe_load(f)

    op_def = OperationDef.model_validate(data)
    semantics_dir = resolve_semantics_dir()
    odl_dir = semantics_dir / "odl"
    odl_dir.mkdir(parents=True, exist_ok=True)

    target_path = odl_dir / f"{op_def.operation}.yaml"
    shutil.copy2(path, target_path)

    log_success(f"Successfully defined '{op_def.operation}' and saved to {target_path}")
    return CompileM.pure(0)
  except (
    OSError,
    yaml.YAMLError,
    ValidationError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    MLSwitcherooError,
  ) as e:
    return CompileM.fail(
      SemanticLookupFault(op_or_api=str(path), framework=None, detail=f"Failed to define operation: {e}")
    )


def handle_define(path: Path) -> int:
  """Handle the 'define' command.

  Reads a YAML file, validates it against the ODL schema, and copies it
  to the semantics directory.

  Args:
      path: Path to the ODL YAML file.

  Returns:
      int: 0 on success, 1 on failure.
  """
  return interpret_cli_compile_m(define_monadic(path), error_logger=log_error)
