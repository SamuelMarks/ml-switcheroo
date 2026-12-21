"""Pydantic Schemas and Pure-Python YAML Validation for Semantic Knowledge Base.

Re-exports Tier-0 ODL knowledge-base models (``VariantMappingModel``, ``ParameterDefModel``,
``OperationDataModel``, ``FrameworkConfigModel``, ``ProviderConfigModel``, ``PluginTraits``,
``StructuralTraits``, ``FrameworkAlias``, ``FrameworkTraits``, ``PatternDef``, and
``SemanticsFile``) from ``ml_switcheroo_types.odl_schema``, alongside pure-Python YAML
parsing and schema validation via ``ml_ecosystem_snapshots.odl.parse_odl_yaml_str``.
"""

from __future__ import annotations

import json

from ml_ecosystem_snapshots.errors import SnapshotDomainError, SnapshotEnvelopeFault
from ml_ecosystem_snapshots.odl import parse_odl_yaml_str
from ml_ecosystem_snapshots.odl._yaml_codec import split_yaml_key_value
from ml_switcheroo_types import Err, Ok, Result
from ml_switcheroo_types import SemanticTier as SemanticTier
from ml_switcheroo_types.odl_schema import ContainerType as ContainerType
from ml_switcheroo_types.odl_schema import FrameworkAlias as FrameworkAlias
from ml_switcheroo_types.odl_schema import FrameworkConfigModel as FrameworkConfigModel
from ml_switcheroo_types.odl_schema import FrameworkTraits as FrameworkTraits
from ml_switcheroo_types.odl_schema import FrameworkVariant as FrameworkVariant
from ml_switcheroo_types.odl_schema import ImportReq as ImportReq
from ml_switcheroo_types.odl_schema import OperationDataModel as OperationDataModel
from ml_switcheroo_types.odl_schema import OperationDef as OperationDef
from ml_switcheroo_types.odl_schema import OpType as OpType
from ml_switcheroo_types.odl_schema import ParameterDef as ParameterDef
from ml_switcheroo_types.odl_schema import ParameterDefModel as ParameterDefModel
from ml_switcheroo_types.odl_schema import PatternDef as PatternDef
from ml_switcheroo_types.odl_schema import PluginTraits as PluginTraits
from ml_switcheroo_types.odl_schema import ProviderConfigModel as ProviderConfigModel
from ml_switcheroo_types.odl_schema import RawVariantFields as RawVariantFields
from ml_switcheroo_types.odl_schema import Rule as Rule
from ml_switcheroo_types.odl_schema import SemanticsFile as SemanticsFile
from ml_switcheroo_types.odl_schema import StructuralTraits as StructuralTraits
from ml_switcheroo_types.odl_schema import UnsupportedRewrite as UnsupportedRewrite
from ml_switcheroo_types.odl_schema import VariantMappingModel as VariantMappingModel
from ml_switcheroo_types.odl_schema import VariantRewrite as VariantRewrite
from ml_switcheroo_types.odl_schema import fold_variant_rewrite_to_fields as fold_variant_rewrite_to_fields
from ml_switcheroo_types.odl_schema import parse_variant_rewrite as parse_variant_rewrite
from pydantic import JsonValue, ValidationError


def _has_balanced_flow_delimiters(token: str) -> bool:
  """Check whether unquoted YAML scalar ``token`` has balanced ``[]`` / ``{}`` brackets.

  Args:
      token: Unquoted inline YAML value string.

  Returns:
      ``True`` if bracket delimiters are balanced and any leading ``[``/``{`` is valid JSON flow syntax.
  """
  if token[0] in "[{":
    try:
      json.loads(token)
    except ValueError:
      return False
    return True
  stack: list[str] = []
  pairs = {"]": "[", "}": "{"}
  for ch in token:
    if ch in "[{":
      stack.append(ch)
    elif ch in "]}":
      if not stack or stack[-1] != pairs[ch]:
        return False
      stack.pop()
  return len(stack) == 0


def parse_strict_odl_yaml_str(yaml_content: str) -> Result[SnapshotDomainError, JsonValue]:
  """Parse an ODL YAML string via ``parse_odl_yaml_str`` with strict flow-bracket validation.

  Args:
      yaml_content: Raw UTF-8 YAML source string.

  Returns:
      ``Ok(JsonValue)`` on valid YAML, or ``Err(SnapshotDomainError)`` on malformed syntax.
  """
  for lineno, raw_line in enumerate(yaml_content.splitlines(), start=1):
    stripped = raw_line.strip()
    if not stripped or stripped.startswith("#"):
      continue
    body = stripped[2:].strip() if stripped.startswith("- ") else stripped
    _, raw_v, is_map = split_yaml_key_value(body)
    candidate = raw_v if is_map else body
    if candidate and not candidate.startswith(("'", '"')) and not _has_balanced_flow_delimiters(candidate):
      return Err(SnapshotEnvelopeFault(reason=f"YAML line {lineno}: unbalanced flow bracket in {candidate!r}."))
  parsed = parse_odl_yaml_str(yaml_content)
  if isinstance(parsed, Err):
    return parsed
  return Ok(parsed.value)


def validate_yaml_schema(yaml_content: str) -> SemanticsFile:
  """Validate a YAML string against the Tier-0 ``SemanticsFile`` schema without PyYAML.

  Args:
      yaml_content: Raw ODL YAML document string to parse and validate.

  Returns:
      Validated ``SemanticsFile`` model instance.

  Raises:
      ValueError: If ``yaml_content`` is malformed YAML or violates ``SemanticsFile``.
  """
  parsed_res = parse_strict_odl_yaml_str(yaml_content)
  if isinstance(parsed_res, Err):
    raise ValueError(f"Invalid YAML content: {parsed_res.error}")

  data = parsed_res.value if parsed_res.value is not None else {}

  try:
    return SemanticsFile.model_validate(data)
  except ValidationError as exc:
    raise ValueError(f"Schema validation failed: {exc}") from exc


__all__ = [
  "ContainerType",
  "FrameworkAlias",
  "FrameworkConfigModel",
  "FrameworkTraits",
  "FrameworkVariant",
  "ImportReq",
  "OpType",
  "OperationDataModel",
  "OperationDef",
  "ParameterDef",
  "ParameterDefModel",
  "PatternDef",
  "PluginTraits",
  "ProviderConfigModel",
  "RawVariantFields",
  "Rule",
  "SemanticTier",
  "SemanticsFile",
  "StructuralTraits",
  "UnsupportedRewrite",
  "VariantMappingModel",
  "VariantRewrite",
  "fold_variant_rewrite_to_fields",
  "parse_strict_odl_yaml_str",
  "parse_variant_rewrite",
  "validate_yaml_schema",
]
