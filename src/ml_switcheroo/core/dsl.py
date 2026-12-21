"""Operation Definition Language (ODL) Schema and Plugin Scaffolding Models.

Re-exports Tier-0 ODL specification models (``OpType``, ``ParameterDef``, ``PatternDef``,
``FrameworkVariant``, ``OperationDef``, ``Rule``, ``ImportReq``, ``ContainerType``, and
the closed ``VariantRewrite`` sum type) from ``ml_switcheroo_types.odl_schema``, alongside
CST plugin scaffolding descriptors (``PluginType``, ``PluginScaffoldDef``).
"""

from __future__ import annotations

from enum import Enum

from ml_switcheroo_types import LogicOp as LogicOp
from ml_switcheroo_types.odl_schema import ContainerType as ContainerType
from ml_switcheroo_types.odl_schema import DirectCallRewrite as DirectCallRewrite
from ml_switcheroo_types.odl_schema import FrameworkVariant as FrameworkVariant
from ml_switcheroo_types.odl_schema import ImportReq as ImportReq
from ml_switcheroo_types.odl_schema import InfixOpRewrite as InfixOpRewrite
from ml_switcheroo_types.odl_schema import InlineLambdaRewrite as InlineLambdaRewrite
from ml_switcheroo_types.odl_schema import MacroTemplateRewrite as MacroTemplateRewrite
from ml_switcheroo_types.odl_schema import OperationDef as OperationDef
from ml_switcheroo_types.odl_schema import OpType as OpType
from ml_switcheroo_types.odl_schema import ParameterDef as ParameterDef
from ml_switcheroo_types.odl_schema import PatternDef as PatternDef
from ml_switcheroo_types.odl_schema import PluginHookRewrite as PluginHookRewrite
from ml_switcheroo_types.odl_schema import RawVariantFields as RawVariantFields
from ml_switcheroo_types.odl_schema import Rule as Rule
from ml_switcheroo_types.odl_schema import SubgraphMacroRewrite as SubgraphMacroRewrite
from ml_switcheroo_types.odl_schema import UnsupportedRewrite as UnsupportedRewrite
from ml_switcheroo_types.odl_schema import VariantRewrite as VariantRewrite
from ml_switcheroo_types.odl_schema import fold_variant_rewrite_to_fields as fold_variant_rewrite_to_fields
from ml_switcheroo_types.odl_schema import parse_variant_rewrite as parse_variant_rewrite
from pydantic import BaseModel, Field, JsonValue


class PluginType(str, Enum):
  """Enumeration of supported CST plugin hook structures to scaffold.

  Attributes:
      CALL: Call-expression rewrite hook (``'call_transform'``).
      BLOCK: Statement-block rewrite hook (``'block_transform'``).
  """

  CALL = "call_transform"
  BLOCK = "block_transform"


class PluginScaffoldDef(BaseModel):
  """Metadata for scaffolding a new Python CST plugin module.

  Attributes:
      name: Unique hook name (e.g. ``'shard_map_rewriter'``).
      type: Target CST node transform kind.
      doc: Docstring for the generated plugin hook function.
      rules: Conditional dispatch rules compiled into the generated plugin.
      auto_wire: Optional ODL ``OperationDef`` dictionary auto-registered by the plugin.
  """

  name: str = Field(..., description="Unique hook name (e.g. 'shard_map_rewriter').")
  type: PluginType = Field(PluginType.CALL, description="Type of AST node the plugin targets.")
  doc: str = Field("Auto-generated plugin.", description="Docstring for the generated function.")
  rules: list[Rule] = Field(
    default_factory=list,
    description="List of conditional dispatch rules to compile into the plugin.",
  )
  auto_wire: dict[str, JsonValue] = Field(
    default_factory=dict,
    description="Dictionary defining Semantic Operations to be automatically injected via the plugin itself.",
  )


def _populate_call_and_arg_fields(fields: RawVariantFields, payload: dict[str, JsonValue]) -> None:
  """Populate call target, argument remapping, and dispatch rule fields on a variant payload.

  Args:
      fields: Folded ``RawVariantFields`` projection.
      payload: Mutable dictionary being assembled for ``FrameworkVariant.model_validate``.
  """
  if fields.api is not None:
    payload["api"] = fields.api
  if fields.args is not None:
    payload["args"] = {k: v for k, v in fields.args.items()}
  if fields.arg_values:
    payload["arg_values"] = dict(fields.arg_values)
  if fields.kwargs_map:
    payload["kwargs_map"] = {k: v for k, v in fields.kwargs_map.items()}
  if fields.inject_args:
    payload["inject_args"] = dict(fields.inject_args)
  if fields.requires_plugin is not None:
    payload["requires_plugin"] = fields.requires_plugin
  if fields.dispatch_rules:
    payload["rules"] = [r.model_dump(exclude_none=True) for r in fields.dispatch_rules]


def _populate_packing_and_transform_fields(fields: RawVariantFields, payload: dict[str, JsonValue]) -> None:
  """Populate container packing, layout/cast maps, and transformation fields on a variant payload.

  Args:
      fields: Folded ``RawVariantFields`` projection.
      payload: Mutable dictionary being assembled for ``FrameworkVariant.model_validate``.
  """
  if fields.pack_to_tuple is not None:
    payload["pack_to_tuple"] = fields.pack_to_tuple
  if fields.pack_as != ContainerType.TUPLE:
    payload["pack_as"] = fields.pack_as.value
  if fields.layout_map is not None:
    payload["layout_map"] = {k: v for k, v in fields.layout_map.items()}
  if fields.type_cast_map is not None:
    payload["type_cast_map"] = {k: v for k, v in fields.type_cast_map.items()}
  if fields.transformation_type is not None:
    payload["transformation_type"] = fields.transformation_type
  if fields.operator is not None:
    payload["operator"] = fields.operator
  if fields.macro_template is not None:
    payload["macro_template"] = fields.macro_template


def _populate_metadata_and_graph_fields(fields: RawVariantFields, payload: dict[str, JsonValue]) -> None:
  """Populate output post-processing, version bounds, imports, and graph/unsupported fields.

  Args:
      fields: Folded ``RawVariantFields`` projection.
      payload: Mutable dictionary being assembled for ``FrameworkVariant.model_validate``.
  """
  if fields.output_select_index is not None:
    payload["output_select_index"] = fields.output_select_index
  if fields.output_cast is not None:
    payload["output_cast"] = fields.output_cast
  if fields.min_version is not None:
    payload["min_version"] = fields.min_version
  if fields.max_version is not None:
    payload["max_version"] = fields.max_version
  if fields.required_imports:
    payload["required_imports"] = [
      imp if isinstance(imp, str) else imp.model_dump(exclude_none=True) for imp in fields.required_imports
    ]
  if fields.replace_with_graph is not None:
    payload["replace_with_graph"] = [dict(n) for n in fields.replace_with_graph]
  if fields.unsupported_reason is not None:
    payload["missing_message"] = fields.unsupported_reason


def framework_variant_from_rewrite(rewrite: VariantRewrite) -> FrameworkVariant:
  """Project a closed ``VariantRewrite`` ADT into a validated ``FrameworkVariant`` model.

  Args:
      rewrite: Closed ``VariantRewrite`` sum-type member.

  Returns:
      Validated ``FrameworkVariant`` instance carrying the folded rewrite fields.
  """
  fields = fold_variant_rewrite_to_fields(rewrite)
  payload: dict[str, JsonValue] = {}
  _populate_call_and_arg_fields(fields, payload)
  _populate_packing_and_transform_fields(fields, payload)
  _populate_metadata_and_graph_fields(fields, payload)
  return FrameworkVariant.model_validate(payload)


__all__ = [
  "ContainerType",
  "DirectCallRewrite",
  "FrameworkVariant",
  "ImportReq",
  "InfixOpRewrite",
  "InlineLambdaRewrite",
  "LogicOp",
  "MacroTemplateRewrite",
  "OpType",
  "OperationDef",
  "ParameterDef",
  "PatternDef",
  "PluginHookRewrite",
  "PluginScaffoldDef",
  "PluginType",
  "RawVariantFields",
  "Rule",
  "SubgraphMacroRewrite",
  "UnsupportedRewrite",
  "VariantRewrite",
  "fold_variant_rewrite_to_fields",
  "framework_variant_from_rewrite",
  "parse_variant_rewrite",
]
