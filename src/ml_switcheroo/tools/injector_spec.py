"""ODL Specification Injector for Semantic Knowledge Base.

Serializes validated ``OperationDef`` records into deterministic ODL YAML
specifications via ``ml_ecosystem_snapshots.odl.dump_odl_yaml_str``.
"""

from __future__ import annotations

import dataclasses
import typing
from enum import Enum

from ml_ecosystem_snapshots.odl import dump_odl_yaml_str
from ml_switcheroo_types import SemanticTier
from pydantic import JsonValue

from ml_switcheroo.core.dsl import OperationDef, ParameterDef
from ml_switcheroo.enums import OdlSpecValue, RuntimeTensorOrValue
from ml_switcheroo.semantics.paths import resolve_odl_operations_dir, resolve_semantics_dir
from ml_switcheroo.utils.console import log_info, log_success


def _to_json_value(val: OdlSpecValue | RuntimeTensorOrValue) -> JsonValue:
  """Normalize an ``OdlSpecValue`` or ``RuntimeTensorOrValue`` tree into pure ``JsonValue`` for ``dump_odl_yaml_str``.

  Args:
      val: Candidate ``OdlSpecValue`` or ``RuntimeTensorOrValue``.

  Returns:
      Pure ``JsonValue`` structure.
  """
  if val is None or isinstance(val, (str, int, float, bool)):
    return val
  if isinstance(val, Enum):
    raw_enum_val = val.value
    return raw_enum_val if isinstance(raw_enum_val, (str, int, float, bool)) else str(raw_enum_val)
  if isinstance(val, typing.Mapping):
    return {str(k): _to_json_value(v) for k, v in val.items()}
  if isinstance(val, (list, tuple, set, frozenset)):
    return [_to_json_value(item) for item in val]
  return str(val)


@dataclasses.dataclass(frozen=True, slots=True)
class HubOperationRecord:
  """Immutable serialized Hub operation record prior to YAML emission.

  Attributes:
      description: Operation summary description.
      std_args: Tuple of normalized parameter specifications.
      op_type: Operation kind string (default ``'function'``).
      return_type: Return type string (``None`` when omitted).
      is_inplace: Whether operation mutates in-place.
      output_shape_calc: Optional symbolic output shape expression.
  """

  description: str
  std_args: tuple[OdlSpecValue, ...]
  op_type: str = "function"
  return_type: str | None = None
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
    if self.return_type is not None and self.return_type != "Any":
      out["return_type"] = self.return_type
    if self.is_inplace:
      out["is_inplace"] = True
    if self.output_shape_calc:
      out["output_shape_calc"] = self.output_shape_calc
    return out


class StandardsInjector:
  """Inject a new operation definition into the ODL YAML Knowledge Base."""

  def __init__(self, op_def: OperationDef, tier: SemanticTier = SemanticTier.EXTRAS) -> None:
    """Initialize the injector.

    Args:
        op_def: Definition model containing metadata and signatures.
        tier: Target semantic tier (default ``SemanticTier.EXTRAS``).
    """
    self.op_def = op_def
    self.tier = tier
    self.found = False

  def inject(self, dry_run: bool = False) -> bool:
    """Execute the ODL YAML injection via ``ml_ecosystem_snapshots.odl``.

    Args:
        dry_run: If ``True``, prints intended changes without writing to disk.

    Returns:
        ``True`` on success.
    """
    op_name = self.op_def.operation

    if op_name[0].isupper() and self.tier == SemanticTier.EXTRAS:
      self.tier = SemanticTier.NEURAL

    safe_name = op_name.replace("/", "_")
    filename = f"{safe_name}.yaml"
    operations_dir = resolve_odl_operations_dir(resolve_semantics_dir())
    target_path = operations_dir / filename

    data_entry = self._serialize_op(self.op_def)
    data_entry["operation"] = op_name
    yaml_text = dump_odl_yaml_str(_to_json_value(data_entry))

    if target_path.exists():
      log_info(f"  Updating existing Hub definition for '{op_name}' in {filename}")
    else:
      log_info(f"  Adding new Hub definition for '{op_name}' to {filename}")

    self.found = True

    if dry_run:
      print(f"[Dry Run] Writing to {filename}:\n{yaml_text}")
    else:
      target_path.parent.mkdir(parents=True, exist_ok=True)
      target_path.write_text(yaml_text, encoding="utf-8")
      log_success(f"  Updated Hub: {filename}")

    return True

  def _serialize_op(self, op: OperationDef) -> dict[str, OdlSpecValue]:
    """Convert ``OperationDef`` to a storage dict via frozen ``HubOperationRecord``.

    Args:
        op: Operation definition model to serialize.

    Returns:
        Serialized dictionary representing the operation, omitting fields that match defaults.
    """
    op_t: Enum | str = op.op_type
    resolved_op_type = str(op_t.value) if isinstance(op_t, Enum) else str(op_t)
    explicit_ret = op.return_type if "return_type" in op.model_fields_set else None
    record = HubOperationRecord(
      description=op.description,
      std_args=tuple(self._serialize_args(op.std_args)),
      op_type=resolved_op_type,
      return_type=explicit_ret,
      is_inplace=bool(op.is_inplace),
      output_shape_calc=op.output_shape_calc,
    )
    return record.to_storage_dict()

  def _serialize_args(
    self,
    args: typing.Sequence[str | tuple[str, str] | typing.Mapping[str, RuntimeTensorOrValue] | ParameterDef],
  ) -> list[OdlSpecValue]:
    """Normalize argument list to clean dictionaries or strings.

    Args:
        args: Sequence of ``ParameterDef`` models, tuples, raw dictionaries, or strings.

    Returns:
        Normalized list of parameter specifications.
    """
    result: list[OdlSpecValue] = []
    for arg in args:
      if isinstance(arg, ParameterDef):
        explicit_fields = arg.model_fields_set
        dumped = arg.model_dump(exclude_none=True)
        if "type" not in explicit_fields and dumped.get("type") == "Tensor":
          dumped.pop("type", None)
        d_model: dict[str, OdlSpecValue] = {str(k): v for k, v in dumped.items() if v is not None}
        result.append(d_model)
      elif isinstance(arg, dict):
        d_raw: dict[str, OdlSpecValue] = {str(k): v for k, v in arg.items() if v is not None}
        result.append(d_raw)
      elif isinstance(arg, str):
        result.append(arg)

    return result
