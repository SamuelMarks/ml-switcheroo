"""JSON Injector for Semantic Specifications.

This module provides the `StandardsInjector`, a utility to update the Semantic
Knowledge Base JSON files (The Hub) with new operation definitions.

It replaces the legacy LibCST-based injector that modified `standards_internal.py`.
"""

import dataclasses
import typing
from enum import Enum

import yaml
from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.core.dsl import OperationDef, ParameterDef
from ml_switcheroo.enums import OdlSpecValue, RuntimeTensorOrValue
from ml_switcheroo.semantics.paths import resolve_semantics_dir
from ml_switcheroo.utils.console import log_info, log_success


@dataclasses.dataclass(frozen=True, slots=True)
class HubOperationRecord:
  """Immutable serialized Hub operation record prior to YAML emission.

  Attributes:
      description: Operation summary description.
      std_args: Tuple of normalized parameter specifications.
      op_type: Operation kind string (default ``'function'``).
      return_type: Return type string (default ``'Any'``).
      is_inplace: Whether operation mutates in-place.
      output_shape_calc: Optional symbolic output shape expression.
  """

  description: str
  std_args: tuple[OdlSpecValue, ...]
  op_type: str = "function"
  return_type: str = "Any"
  is_inplace: bool = False
  output_shape_calc: str | None = None

  def to_storage_dict(self) -> dict[str, OdlSpecValue]:
    """Project this frozen record into a compact storage dictionary omitting default fields.

    Returns:
        Dictionary ready for YAML serialization.
    """
    out: dict[str, OdlSpecValue] = {
      "description": self.description,
      "std_args": list(self.std_args),
      "variants": {},
    }
    if self.op_type != "function":
      out["op_type"] = self.op_type
    if self.return_type != "Any":
      out["return_type"] = self.return_type
    if self.is_inplace:
      out["is_inplace"] = True
    if self.output_shape_calc:
      out["output_shape_calc"] = self.output_shape_calc
    return out


class StandardsInjector:
  """Inject a new operation definition into the Semantic Knowledge Base (JSON).

  It determines the correct JSON file based on naming heuristics or provided tier,
  serializes the `OperationDef` to JSON-compatible dict, and updates the file.
  """

  def __init__(self, op_def: "OperationDef", tier: "SemanticTier" = SemanticTier.EXTRAS) -> None:
    """Initialize the injector.

    Args:
        op_def: The definition model containing metadata and signatures.
        tier: The target semantic tier (default: EXTRAS).
              Heuristics in `inject()` may override this if the name suggests
              a Neural operation.

    """
    self.op_def = op_def
    self.tier = tier
    self.found = False

  def inject(self, dry_run: bool = False) -> bool:
    """Execute the injection.

    Args:
        dry_run: If True, prints intended changes without writing to disk.

    Returns:
        bool: True on success.

    """
    # 1. Determine Tier / Filename
    # Heuristic: Start with uppercase (PascalCase) usually implies Neural/Class
    op_name = self.op_def.operation

    if op_name[0].isupper() and self.tier == SemanticTier.EXTRAS:
      # Simple heuristic: "Conv2d" -> Neural, "abs" -> Math
      self.tier = SemanticTier.NEURAL

    # NOTE: Removed islower() heuristic that forced EXTRAS->ARRAY_API.
    # Explicit EXTRAS assignment should be respected for utilities like 'save' or 'load'.

    safe_name = op_name.replace("/", "_")
    filename = f"{safe_name}.yaml"
    target_path = resolve_semantics_dir() / "odl" / filename

    data_entry = self._serialize_op(self.op_def)
    data_entry["operation"] = op_name

    if target_path.exists():
      log_info(f"  Updating existing Hub definition for '{op_name}' in {filename}")
    else:
      log_info(f"  Adding new Hub definition for '{op_name}' to {filename}")

    self.found = True

    if dry_run:
      print(f"[Dry Run] Writing to {filename}:\n{yaml.dump(data_entry, indent=2)}")
    else:
      target_path.parent.mkdir(parents=True, exist_ok=True)
      with open(target_path, "w", encoding="utf-8") as f:
        yaml.dump(data_entry, f, sort_keys=False, indent=2, default_flow_style=False)
      log_success(f"  Updated Hub: {filename}")

    return True

  def _serialize_op(self, op: "OperationDef") -> dict[str, OdlSpecValue]:
    """Convert the OperationDef to a storage dict via frozen ``HubOperationRecord``.

    Args:
        op: The operation definition model to serialize.

    Returns:
        A serialized dictionary representing the operation, omitting fields that match defaults.
    """
    op_t: Enum | str = op.op_type
    resolved_op_type = str(op_t.value) if isinstance(op_t, Enum) else str(op_t)
    record = HubOperationRecord(
      description=op.description,
      std_args=tuple(self._serialize_args(op.std_args)),
      op_type=resolved_op_type,
      return_type=op.return_type or "Any",
      is_inplace=bool(op.is_inplace),
      output_shape_calc=op.output_shape_calc,
    )
    return record.to_storage_dict()

  def _serialize_args(
    self,
    args: typing.Sequence["str | typing.Mapping[str, RuntimeTensorOrValue] | ParameterDef"],
  ) -> list[OdlSpecValue]:
    """Normalize argument list to clean dictionaries or strings.

    Args:
        args: A list of operation arguments in various formats, such as ParameterDef
            objects, raw dictionaries, or plain strings.

    Returns:
        A list of normalized argument specifications formatted as either dictionaries or strings.
    """
    result: list[OdlSpecValue] = []
    for arg in args:
      if isinstance(arg, ParameterDef):
        d_model: dict[str, OdlSpecValue] = {
          str(k): v for k, v in arg.model_dump(exclude_none=True).items() if v is not None
        }
        result.append(d_model)
      elif isinstance(arg, dict):
        d_raw: dict[str, OdlSpecValue] = {str(k): v for k, v in arg.items() if v is not None}
        result.append(d_raw)
      elif isinstance(arg, str):
        result.append(arg)

    return result
