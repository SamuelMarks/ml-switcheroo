"""Closed Algebraic Data Types for ODL Framework Variant Rewrites.

Defines the sealed ``VariantRewrite`` sum type replacing optional-field soup on
``FrameworkVariant`` and ``VariantMappingModel`` with seven mutually exclusive,
frozen, slotted rewrite variants:

- ``DirectCallRewrite``: Standard API/method/class call rewrite with argument normalization.
- ``InfixOpRewrite``: Binary or unary infix/prefix operator rewrite.
- ``InlineLambdaRewrite``: Inline Python lambda expression rewrite.
- ``MacroTemplateRewrite``: String template expansion rewrite.
- ``PluginHookRewrite``: Imperative plugin hook rewrite.
- ``SubgraphMacroRewrite``: Multi-node subgraph macro rewrite.
- ``UnsupportedRewrite``: Explicitly unsupported variant with optional diagnostic reason.
"""

from __future__ import annotations

import dataclasses
import typing
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from typing_extensions import assert_never

from ml_switcheroo.enums import LogicOp


class ContainerType(str, Enum):
  """Supported container types for variadic argument packing."""

  TUPLE = "Tuple"
  LIST = "List"


class Rule(BaseModel):
  """Conditional dispatch rule evaluated against runtime/AST call arguments.

  Attributes:
      if_arg: Name of the standard argument to inspect.
      op: Logical comparison operator to apply.
      is_val: Reference value to compare the argument against.
      val: Optional legacy alias for ``is_val``, excluded from serialized dumps.
      use_api: Target API path selected when the rule condition matches.
  """

  model_config = ConfigDict(populate_by_name=True, extra="allow")

  if_arg: str = Field(..., description="Name of the standard argument to inspect.")
  op: LogicOp = Field(LogicOp.EQ, description="Logical operator to apply.")
  is_val: JsonValue = Field(None, description="Value to compare the argument against.")
  val: JsonValue = Field(None, exclude=True, description="Alias for is_val.")
  use_api: str = Field(..., description="Target API string to use if condition holds.")

  @model_validator(mode="before")
  @classmethod
  def _normalize_legacy_val(
    cls,
    data: dict[str, JsonValue] | typing.Mapping[str, JsonValue] | Rule,
  ) -> dict[str, JsonValue] | typing.Mapping[str, JsonValue] | Rule:
    """Support legacy ``val`` alias for ``is_val`` in JSON/YAML rule specifications.

    Args:
        data: Raw input dictionary or ``Rule`` instance.

    Returns:
        Normalized input dictionary or ``Rule`` instance.
    """
    if isinstance(data, dict) and "val" in data and "is_val" not in data:
      copied = dict(data)
      copied["is_val"] = copied["val"]
      return copied
    return data


class ImportReq(BaseModel):
  """Structured import requirement with optional alias binding.

  Attributes:
      module: Fully qualified module path to import.
      alias: Optional local alias bound to the imported module.
  """

  module: str = Field(..., description="The name of the module to import.")
  alias: str | None = Field(None, description="Optional alias bound to the module.")


VariantArgMap: typing.TypeAlias = dict[str, str | float | int | None]
VariantArgValuesMap: typing.TypeAlias = dict[str, dict[str, JsonValue] | JsonValue]
VariantImportsTuple: typing.TypeAlias = tuple[str | ImportReq, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class DirectCallRewrite:
  """Standard callable, method, attribute, or class rewrite specification.

  Attributes:
      api: Non-empty qualified target API path.
      args: Optional mapping from standard parameter names to target parameter names.
      arg_values: Value/enum remapping or constant-injection dictionary per standard parameter.
      kwargs_map: Mapping applied to unpacked ``**kwargs`` keys.
      pack_to_tuple: Optional target parameter name that packs variadic positional args.
      pack_as: Container type used when packing variadic args.
      layout_map: Optional tensor layout permutation rules keyed by parameter or ``'return'``.
      output_select: Optional tuple element index extracted from the target call result.
      output_cast: Optional dtype target string used to cast the output expression.
      type_cast_map: Optional mapping from parameter names to target dtype strings.
      dispatch_rules: Ordered tuple of conditional API override rules.
      required_imports: Tuple of required import declarations.
      min_version: Optional minimum supported backend version string.
      max_version: Optional maximum supported backend version string.
      inject_args: Fixed keyword arguments injected into the target call.
      inject_defaults: Whether standard parameter defaults are injected during normalization.
  """

  api: str
  args: VariantArgMap | None = None
  arg_values: VariantArgValuesMap = dataclasses.field(default_factory=dict)
  kwargs_map: dict[str, str | None] = dataclasses.field(default_factory=dict)
  pack_to_tuple: str | None = None
  pack_as: ContainerType = ContainerType.TUPLE
  layout_map: dict[str, str] | None = None
  output_select: int | None = None
  output_cast: str | None = None
  type_cast_map: dict[str, str] | None = None
  dispatch_rules: tuple[Rule, ...] = ()
  required_imports: VariantImportsTuple = ()
  min_version: str | None = None
  max_version: str | None = None
  inject_args: dict[str, JsonValue] = dataclasses.field(default_factory=dict)
  inject_defaults: bool = True

  def __post_init__(self) -> None:
    """Validate that ``api`` is a non-empty string.

    Raises:
        ValueError: If ``api`` is empty.
    """
    if not self.api:
      raise ValueError("DirectCallRewrite requires a non-empty 'api' string.")


@dataclasses.dataclass(frozen=True, slots=True)
class InfixOpRewrite:
  """Infix or unary prefix operator rewrite specification.

  Attributes:
      operator: Non-empty Python operator token (e.g. ``'+'``, ``'-'``, ``'@'``).
      args: Optional mapping from standard parameter names to target parameter names.
      required_imports: Tuple of required import declarations.
  """

  operator: str
  args: VariantArgMap | None = None
  required_imports: VariantImportsTuple = ()

  def __post_init__(self) -> None:
    """Validate that ``operator`` is a non-empty string.

    Raises:
        ValueError: If ``operator`` is empty.
    """
    if not self.operator:
      raise ValueError("InfixOpRewrite requires a non-empty 'operator' string.")


@dataclasses.dataclass(frozen=True, slots=True)
class InlineLambdaRewrite:
  """Inline Python lambda expression rewrite specification.

  Attributes:
      lambda_source: Non-empty Python ``lambda ...`` expression source string.
      args: Optional mapping from standard parameter names to target parameter names.
      required_imports: Tuple of required import declarations.
  """

  lambda_source: str
  args: VariantArgMap | None = None
  required_imports: VariantImportsTuple = ()

  def __post_init__(self) -> None:
    """Validate that ``lambda_source`` is a non-empty string.

    Raises:
        ValueError: If ``lambda_source`` is empty.
    """
    if not self.lambda_source:
      raise ValueError("InlineLambdaRewrite requires a non-empty 'lambda_source' string.")


@dataclasses.dataclass(frozen=True, slots=True)
class MacroTemplateRewrite:
  """Composite Python expression template rewrite specification.

  Attributes:
      macro_template: Non-empty template string containing ``{param}`` placeholders.
      args: Optional mapping from standard parameter names to target parameter names.
      required_imports: Tuple of required import declarations.
  """

  macro_template: str
  args: VariantArgMap | None = None
  required_imports: VariantImportsTuple = ()

  def __post_init__(self) -> None:
    """Validate that ``macro_template`` is a non-empty string.

    Raises:
        ValueError: If ``macro_template`` is empty.
    """
    if not self.macro_template:
      raise ValueError("MacroTemplateRewrite requires a non-empty 'macro_template' string.")


@dataclasses.dataclass(frozen=True, slots=True)
class PluginHookRewrite:
  """Registered imperative plugin hook rewrite specification.

  Attributes:
      plugin_name: Non-empty registered plugin hook identifier.
      api: Optional target API path exposed to the plugin via ``current_variant``.
      args: Optional mapping from standard parameter names to target parameter names.
      plugin_kwargs: Static configuration dictionary forwarded to plugin consumers.
      required_imports: Tuple of required import declarations.
  """

  plugin_name: str
  api: str | None = None
  args: VariantArgMap | None = None
  plugin_kwargs: dict[str, JsonValue] = dataclasses.field(default_factory=dict)
  required_imports: VariantImportsTuple = ()

  def __post_init__(self) -> None:
    """Validate that ``plugin_name`` is a non-empty string.

    Raises:
        ValueError: If ``plugin_name`` is empty.
    """
    if not self.plugin_name:
      raise ValueError("PluginHookRewrite requires a non-empty 'plugin_name' string.")


@dataclasses.dataclass(frozen=True, slots=True)
class SubgraphMacroRewrite:
  """Multi-node IR subgraph macro replacement specification.

  Attributes:
      graph_nodes: Non-empty tuple of serialized subgraph node dictionaries.
      output_node: Optional identifier of the terminal output node in ``graph_nodes``.
      required_imports: Tuple of required import declarations.
  """

  graph_nodes: tuple[dict[str, JsonValue], ...]
  output_node: str | None = None
  required_imports: VariantImportsTuple = ()

  def __post_init__(self) -> None:
    """Validate that ``graph_nodes`` contains at least one node dictionary.

    Raises:
        ValueError: If ``graph_nodes`` is empty.
    """
    if not self.graph_nodes:
      raise ValueError("SubgraphMacroRewrite requires a non-empty 'graph_nodes' tuple.")


@dataclasses.dataclass(frozen=True, slots=True)
class UnsupportedRewrite:
  """Explicitly unsupported variant specification.

  Attributes:
      missing_message: Optional human-readable explanation for why the op is unsupported.
  """

  missing_message: str | None = None


VariantRewrite: typing.TypeAlias = (
  DirectCallRewrite
  | InfixOpRewrite
  | InlineLambdaRewrite
  | MacroTemplateRewrite
  | PluginHookRewrite
  | SubgraphMacroRewrite
  | UnsupportedRewrite
)

_ALLOWED_TRANSFORMATION_TYPES: frozenset[str] = frozenset({"infix", "inline_lambda", "macro", "strip_context"})


@dataclasses.dataclass(frozen=True, slots=True)
class RawVariantFields:
  """Normalized flat ODL variant fields prior to ``VariantRewrite`` sum-type parsing.

  Attributes:
      api: Optional target API path string.
      args: Optional parameter rename mapping.
      arg_values: Value remapping dictionary.
      kwargs_map: Keyword argument expansion mapping.
      inject_args: Injected keyword argument defaults.
      inject_defaults: Whether standard parameter defaults are injected.
      casts: Optional argument dtype cast mapping.
      requires_plugin: Optional plugin hook name.
      dispatch_rules: Tuple of conditional dispatch rules.
      pack_to_tuple: Optional variadic packing parameter name.
      pack_as: Container kind used for variadic packing.
      layout_map: Optional layout permutation mapping.
      transformation_type: Optional explicit rewrite mode tag.
      operator: Optional infix operator token.
      macro_template: Optional expression macro template string.
      output_select_index: Optional tuple output index.
      output_cast: Optional output dtype cast string.
      min_version: Optional minimum backend version.
      max_version: Optional maximum backend version.
      required_imports: Tuple of required imports.
      missing_message: Optional unsupported diagnostic message.
      replace_with_graph: Optional list of subgraph node dictionaries.
  """

  api: str | None = None
  args: VariantArgMap | None = None
  arg_values: VariantArgValuesMap = dataclasses.field(default_factory=dict)
  kwargs_map: dict[str, str | None] = dataclasses.field(default_factory=dict)
  inject_args: dict[str, JsonValue] = dataclasses.field(default_factory=dict)
  inject_defaults: bool = True
  casts: dict[str, str] | None = None
  requires_plugin: str | None = None
  dispatch_rules: tuple[Rule, ...] = ()
  pack_to_tuple: str | None = None
  pack_as: ContainerType = ContainerType.TUPLE
  layout_map: dict[str, str] | None = None
  transformation_type: str | None = None
  operator: str | None = None
  macro_template: str | None = None
  output_select_index: int | None = None
  output_cast: str | None = None
  min_version: str | None = None
  max_version: str | None = None
  required_imports: VariantImportsTuple = ()
  missing_message: str | None = None
  replace_with_graph: list[dict[str, JsonValue]] | None = None


def _validate_raw_exclusivity(raw: RawVariantFields) -> None:
  """Reject illegal mixed-mode combinations in ``RawVariantFields``.

  Args:
      raw: Flat ODL variant fields to validate.

  Raises:
      ValueError: If mutually exclusive rewrite modes or incomplete mode fields are present.
  """
  if raw.transformation_type is not None and raw.transformation_type not in _ALLOWED_TRANSFORMATION_TYPES:
    raise ValueError(f"Unsupported transformation_type: {raw.transformation_type!r}")
  if raw.macro_template and raw.replace_with_graph is not None:
    raise ValueError("Ambiguous variant: cannot combine 'macro_template' and 'replace_with_graph'.")
  if raw.requires_plugin and raw.replace_with_graph is not None:
    raise ValueError("Ambiguous variant: cannot combine 'requires_plugin' and 'replace_with_graph'.")
  if raw.operator is not None and raw.transformation_type != "infix":
    raise ValueError("Ambiguous variant: 'operator' requires transformation_type='infix'.")


def _parse_explicit_transformation(raw: RawVariantFields) -> VariantRewrite | None:
  """Parse explicit ``transformation_type`` modes when set on ``raw``.

  Args:
      raw: Validated ``RawVariantFields`` container.

  Returns:
      Parsed ``VariantRewrite`` for ``'infix'``, ``'inline_lambda'``, or ``'macro'``, else ``None``.

  Raises:
      ValueError: If required fields for the declared ``transformation_type`` are missing or conflicting.
  """
  if raw.transformation_type == "infix":
    if not raw.operator:
      raise ValueError("Invalid infix variant: 'operator' must be set when transformation_type='infix'.")
    if raw.macro_template or raw.requires_plugin or raw.replace_with_graph is not None:
      raise ValueError(
        "Ambiguous infix variant: cannot combine transformation_type='infix' with macro, plugin, or graph."
      )
    return InfixOpRewrite(
      operator=raw.operator,
      args=dict(raw.args) if raw.args is not None else None,
      required_imports=raw.required_imports,
    )

  if raw.transformation_type == "inline_lambda":
    if not raw.api:
      raise ValueError(
        "Invalid inline_lambda variant: 'api' lambda expression must be set when transformation_type='inline_lambda'."
      )
    if raw.macro_template or raw.requires_plugin or raw.replace_with_graph is not None:
      raise ValueError(
        "Ambiguous inline_lambda variant: cannot combine transformation_type='inline_lambda' with macro, plugin, or graph."
      )
    return InlineLambdaRewrite(
      lambda_source=raw.api,
      args=dict(raw.args) if raw.args is not None else None,
      required_imports=raw.required_imports,
    )

  if raw.transformation_type == "macro":
    if not raw.macro_template:
      raise ValueError("Invalid macro variant: 'macro_template' must be set when transformation_type='macro'.")
    if raw.requires_plugin:
      raise ValueError("Ambiguous macro variant: cannot combine transformation_type='macro' with 'requires_plugin'.")
    return MacroTemplateRewrite(
      macro_template=raw.macro_template,
      args=dict(raw.args) if raw.args is not None else None,
      required_imports=raw.required_imports,
    )

  return None


def parse_variant_rewrite(raw: RawVariantFields) -> VariantRewrite:
  """Parse flat ODL fields into a canonical ``VariantRewrite`` sum-type member.

  Args:
      raw: Flat ODL variant field bundle.

  Returns:
      Canonical frozen ``VariantRewrite`` instance.

  Raises:
      ValueError: If ``raw`` specifies an invalid or ambiguous mixed-mode configuration.
  """
  _validate_raw_exclusivity(raw)
  explicit = _parse_explicit_transformation(raw)
  if explicit is not None:
    return explicit

  if raw.replace_with_graph is not None:
    if len(raw.replace_with_graph) == 0:
      raise ValueError("Invalid subgraph macro variant: 'replace_with_graph' must be non-empty.")
    last_id = raw.replace_with_graph[-1].get("id")
    out_node = str(last_id) if isinstance(last_id, str) and last_id else None
    return SubgraphMacroRewrite(
      graph_nodes=tuple(dict(n) for n in raw.replace_with_graph),
      output_node=out_node,
      required_imports=raw.required_imports,
    )

  if raw.requires_plugin:
    return PluginHookRewrite(
      plugin_name=raw.requires_plugin,
      api=raw.api if raw.api else None,
      args=dict(raw.args) if raw.args is not None else None,
      plugin_kwargs=dict(raw.inject_args),
      required_imports=raw.required_imports,
    )

  if raw.macro_template:
    return MacroTemplateRewrite(
      macro_template=raw.macro_template,
      args=dict(raw.args) if raw.args is not None else None,
      required_imports=raw.required_imports,
    )

  if raw.api:
    return DirectCallRewrite(
      api=raw.api,
      args=dict(raw.args) if raw.args is not None else None,
      arg_values=dict(raw.arg_values),
      kwargs_map=dict(raw.kwargs_map),
      pack_to_tuple=raw.pack_to_tuple,
      pack_as=raw.pack_as,
      layout_map=dict(raw.layout_map) if raw.layout_map is not None else None,
      output_select=raw.output_select_index,
      output_cast=raw.output_cast,
      type_cast_map=dict(raw.casts) if raw.casts is not None else None,
      dispatch_rules=raw.dispatch_rules,
      required_imports=raw.required_imports,
      min_version=raw.min_version,
      max_version=raw.max_version,
      inject_args=dict(raw.inject_args),
      inject_defaults=raw.inject_defaults,
    )

  return UnsupportedRewrite(missing_message=raw.missing_message)


def _serialize_imports(imports: tuple[str | ImportReq, ...]) -> list[JsonValue]:
  """Serialize ``required_imports`` into JSON-compatible strings or dictionaries.

  Args:
      imports: Tuple of import strings or :class:`ImportReq` models.

  Returns:
      Serialized list of JSON import specifications.
  """
  return [imp if isinstance(imp, str) else imp.model_dump(exclude_none=True) for imp in imports]


def _fold_direct_call_routing(direct: DirectCallRewrite, out: dict[str, JsonValue]) -> None:
  """Populate version bounds, dispatch rules, imports, and default injection flags on ``out``.

  Args:
      direct: :class:`DirectCallRewrite` variant being serialized.
      out: Output dictionary to populate.
  """
  if direct.dispatch_rules:
    out["dispatch_rules"] = [r.model_dump() for r in direct.dispatch_rules]
  if direct.required_imports:
    out["required_imports"] = _serialize_imports(direct.required_imports)
  if direct.min_version is not None:
    out["min_version"] = direct.min_version
  if direct.max_version is not None:
    out["max_version"] = direct.max_version
  if direct.inject_args:
    out["inject_args"] = dict(direct.inject_args)
  if not direct.inject_defaults:
    out["inject_defaults"] = False


def _fold_direct_call_to_fields(direct: DirectCallRewrite) -> dict[str, JsonValue]:
  """Project a :class:`DirectCallRewrite` into canonical ODL JSON dictionary fields.

  Args:
      direct: :class:`DirectCallRewrite` variant instance.

  Returns:
      Dictionary of ODL JSON-compatible fields.
  """
  out: dict[str, JsonValue] = {"api": direct.api}
  if direct.args is not None:
    out["args"] = dict(direct.args)
  if direct.arg_values:
    out["arg_values"] = dict(direct.arg_values)
  if direct.kwargs_map:
    out["kwargs_map"] = {k: v for k, v in direct.kwargs_map.items()}
  if direct.pack_to_tuple is not None:
    out["pack_to_tuple"] = direct.pack_to_tuple
  if direct.pack_as != ContainerType.TUPLE:
    out["pack_as"] = direct.pack_as.value
  if direct.layout_map is not None:
    out["layout_map"] = {k: v for k, v in direct.layout_map.items()}
  if direct.output_select is not None:
    out["output_select_index"] = direct.output_select
  if direct.output_cast is not None:
    out["output_cast"] = direct.output_cast
  if direct.type_cast_map is not None:
    out["casts"] = {k: v for k, v in direct.type_cast_map.items()}
  _fold_direct_call_routing(direct, out)
  return out


def _attach_args_and_imports(
  out: dict[str, JsonValue],
  args: VariantArgMap | None,
  required_imports: VariantImportsTuple,
) -> dict[str, JsonValue]:
  """Populate optional ``args`` and ``required_imports`` keys onto ``out``.

  Args:
      out: Mutable target field dictionary.
      args: Optional parameter rename mapping.
      required_imports: Tuple of required import descriptors.

  Returns:
      Updated ``out`` dictionary.
  """
  if args is not None:
    out["args"] = dict(args)
  if required_imports:
    out["required_imports"] = _serialize_imports(required_imports)
  return out


def _fold_plugin_hook_to_fields(plugin: PluginHookRewrite) -> dict[str, JsonValue]:
  """Project ``PluginHookRewrite`` into canonical ODL JSON dictionary fields.

  Args:
      plugin: ``PluginHookRewrite`` instance.

  Returns:
      Dictionary of ODL JSON-compatible plugin hook fields.
  """
  out: dict[str, JsonValue] = {"requires_plugin": plugin.plugin_name}
  if plugin.api is not None:
    out["api"] = plugin.api
  if plugin.plugin_kwargs:
    out["inject_args"] = dict(plugin.plugin_kwargs)
  return _attach_args_and_imports(out, plugin.args, plugin.required_imports)


def fold_variant_rewrite_to_fields(rewrite: VariantRewrite) -> dict[str, JsonValue]:
  """Project a ``VariantRewrite`` ADT back into canonical ODL JSON dictionary fields.

  Args:
      rewrite: Closed ``VariantRewrite`` variant instance.

  Returns:
      Dictionary of ODL JSON-compatible variant fields.
  """
  match rewrite:
    case DirectCallRewrite() as direct:
      return _fold_direct_call_to_fields(direct)

    case InfixOpRewrite() as infix:
      return _attach_args_and_imports(
        {"transformation_type": "infix", "operator": infix.operator},
        infix.args,
        infix.required_imports,
      )

    case InlineLambdaRewrite() as lam:
      return _attach_args_and_imports(
        {"transformation_type": "inline_lambda", "api": lam.lambda_source},
        lam.args,
        lam.required_imports,
      )

    case MacroTemplateRewrite() as macro:
      return _attach_args_and_imports(
        {"macro_template": macro.macro_template},
        macro.args,
        macro.required_imports,
      )

    case PluginHookRewrite() as plugin:
      return _fold_plugin_hook_to_fields(plugin)

    case SubgraphMacroRewrite() as sub:
      nodes_json: list[JsonValue] = [dict(n) for n in sub.graph_nodes]
      return _attach_args_and_imports({"replace_with_graph": nodes_json}, None, sub.required_imports)

    case UnsupportedRewrite() as unsup:
      return {"missing_message": unsup.missing_message} if unsup.missing_message is not None else {}

    case _ as unreachable:
      assert_never(unreachable)


__all__ = [
  "ContainerType",
  "DirectCallRewrite",
  "ImportReq",
  "InfixOpRewrite",
  "InlineLambdaRewrite",
  "MacroTemplateRewrite",
  "PluginHookRewrite",
  "RawVariantFields",
  "Rule",
  "SubgraphMacroRewrite",
  "UnsupportedRewrite",
  "VariantArgMap",
  "VariantArgValuesMap",
  "VariantImportsTuple",
  "VariantRewrite",
  "fold_variant_rewrite_to_fields",
  "parse_variant_rewrite",
]
