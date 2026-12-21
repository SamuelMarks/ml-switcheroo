"""Define CLI Command Handler.

Validates user-provided ODL YAML definitions against the Tier-0 ``OperationDef``
schema and persists them via ``ml_ecosystem_snapshots.odl``.
"""

from __future__ import annotations

from pathlib import Path

from ml_ecosystem_snapshots.odl import dump_odl_yaml_str
from ml_switcheroo_types import Err
from pydantic import ValidationError

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.core.monad import CompileM, interpret_cli_compile_m
from ml_switcheroo.errors import CliConfigurationFault, SemanticLookupFault, SwitcherooDomainError
from ml_switcheroo.exceptions import MLSwitcherooError
from ml_switcheroo.semantics.paths import resolve_odl_operations_dir, resolve_semantics_dir
from ml_switcheroo.semantics.schema import parse_strict_odl_yaml_str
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
    raw_text = path.read_text(encoding="utf-8")
    parsed_res = parse_strict_odl_yaml_str(raw_text)
    if isinstance(parsed_res, Err):
      raise ValueError(f"Malformed ODL YAML: {parsed_res.error}")

    op_def = OperationDef.model_validate(parsed_res.value)
    operations_dir = resolve_odl_operations_dir(resolve_semantics_dir())
    operations_dir.mkdir(parents=True, exist_ok=True)

    target_path = operations_dir / f"{op_def.operation}.yaml"
    target_path.write_text(dump_odl_yaml_str(parsed_res.value), encoding="utf-8")

    log_success(f"Successfully defined '{op_def.operation}' and saved to {target_path}")
    return CompileM.pure(0)
  except (
    OSError,
    ValidationError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    MLSwitcherooError,
  ) as exc:
    return CompileM.fail(
      SemanticLookupFault(op_or_api=str(path), framework=None, detail=f"Failed to define operation: {exc}")
    )


def handle_define(path: Path) -> int:
  """Handle the ``define`` CLI command.

  Args:
      path: Path to the ODL YAML file.

  Returns:
      ``0`` on success, ``1`` on failure.
  """
  return interpret_cli_compile_m(define_monadic(path), error_logger=log_error)
