"""Shared Utilities for Plugins.

This module provides common helper functions for AST manipulation, variant API
lookup, and framework detection, decoupling individual plugins from hardcoded
framework paths and source-only call arity assumptions.
"""

import typing

import libcst as cst
from pydantic import JsonValue

from ml_switcheroo.core.dsl import FrameworkVariant
from ml_switcheroo.types import PartialProtocol, is_mock_with_attr


@typing.runtime_checkable
class _ModelDumpProtocol(typing.Protocol):
  """Protocol for objects providing ``model_dump()``."""

  def model_dump(self) -> dict[str, JsonValue]:
    """Dump object fields to dictionary.

    Returns:
        Dictionary of field values.
    """
    ...


@typing.runtime_checkable
class _AliasContainerProtocol(typing.Protocol):
  """Protocol for configuration objects exposing ``alias``.

  Attributes:
      alias: Optional alias configuration mapping or dumpable model.
  """

  alias: _ModelDumpProtocol | dict[str, JsonValue] | None


@typing.runtime_checkable
class _CurrentOpIdBearing(typing.Protocol):
  """Protocol for hook contexts exposing ``current_op_id``."""

  @property
  def current_op_id(self) -> str | None:
    """Return active abstract operation ID.

    Returns:
        Active abstract operation ID or ``None``.
    """
    ...


@typing.runtime_checkable
class _SemanticsAttrBearing(typing.Protocol):
  """Protocol for hook contexts exposing ``semantics``."""

  @property
  def semantics(self) -> "SemanticsManager | PartialProtocol | None":
    """Return bound ``SemanticsManager``.

    Returns:
        Bound ``SemanticsManager`` or ``None``.
    """
    ...


@typing.runtime_checkable
class _CurrentVariantBearing(typing.Protocol):
  """Protocol for hook contexts exposing ``current_variant``."""

  @property
  def current_variant(self) -> FrameworkVariant | None:
    """Return active ``FrameworkVariant`` if bound.

    Returns:
        Active ``FrameworkVariant`` or ``None``.
    """
    ...


@typing.runtime_checkable
class _SourceRegistryBearing(typing.Protocol):
  """Protocol for semantics objects exposing ``_source_registry``."""

  @property
  def _source_registry(self) -> typing.Mapping[str, tuple[str, str]]:
    """Return module-path source registry mapping.

    Returns:
        Source registry mapping.
    """
    ...


def _has_current_op_id(obj: PartialProtocol) -> typing.TypeGuard[_CurrentOpIdBearing]:
  """Return whether ``obj`` exposes ``current_op_id``.

  Args:
      obj: Candidate hook context.

  Returns:
      ``True`` if ``current_op_id`` is available.
  """
  return isinstance(obj, _CurrentOpIdBearing) or is_mock_with_attr(obj, "current_op_id")


def _has_semantics_attr(obj: PartialProtocol) -> typing.TypeGuard[_SemanticsAttrBearing]:
  """Return whether ``obj`` exposes ``semantics``.

  Args:
      obj: Candidate hook context.

  Returns:
      ``True`` if ``semantics`` is available.
  """
  return isinstance(obj, _SemanticsAttrBearing) or is_mock_with_attr(obj, "semantics")


def _has_current_variant(obj: PartialProtocol) -> typing.TypeGuard[_CurrentVariantBearing]:
  """Return whether ``obj`` exposes ``current_variant``.

  Args:
      obj: Candidate hook context.

  Returns:
      ``True`` if ``current_variant`` is available.
  """
  return isinstance(obj, _CurrentVariantBearing) or is_mock_with_attr(obj, "current_variant")


def _has_source_registry(obj: PartialProtocol) -> typing.TypeGuard[_SourceRegistryBearing]:
  """Return whether ``obj`` exposes ``_source_registry``.

  Args:
      obj: Candidate semantics object.

  Returns:
      ``True`` if ``_source_registry`` is available.
  """
  return isinstance(obj, _SourceRegistryBearing) or is_mock_with_attr(obj, "_source_registry")


if typing.TYPE_CHECKING:
  from ml_switcheroo.core.hooks import HookContext
  from ml_switcheroo.semantics.manager import SemanticsManager


def is_valid_dotted_api(api: str | None) -> typing.TypeGuard[str]:
  """Check whether a candidate string is a valid dotted Python API identifier path.

  Args:
      api: Candidate dotted API string (e.g., ``"jax.numpy.add"``) or ``None``.

  Returns:
      True if ``api`` is a non-empty string of valid Python identifier segments.
  """
  return isinstance(api, str) and bool(api) and all(part.isidentifier() for part in api.split("."))


def resolve_variant_api(
  ctx: "HookContext",
  fallback_op_ids: str | typing.Sequence[str] | None = None,
) -> str | None:
  """Resolve the target API path strictly from ``HookContext`` variant or lookup.

  Queries ``ctx.lookup_api`` for ``ctx.current_op_id`` (and any explicit fallback
  operation IDs) first, and also honors explicit ``FrameworkVariant`` instances
  attached to ``ctx.current_variant`` when ``semantics`` is absent. Never fabricates
  hardcoded framework strings when semantic mappings are missing.

  Args:
      ctx: Active plugin ``HookContext``.
      fallback_op_ids: Optional abstract operation ID or sequence of IDs to query
          when ``ctx.current_op_id`` is unset.

  Returns:
      Validated dotted API string if mapped in semantics, otherwise ``None``.
  """
  ctx_cand: HookContext | PartialProtocol = ctx
  raw_op_id = ctx_cand.current_op_id if _has_current_op_id(ctx_cand) else None

  candidates: list[str] = []
  if isinstance(raw_op_id, str) and raw_op_id:
    candidates.append(raw_op_id)
  if isinstance(fallback_op_ids, str):
    if fallback_op_ids not in candidates:
      candidates.append(fallback_op_ids)
  elif fallback_op_ids is not None:
    for item in fallback_op_ids:
      if item not in candidates:
        candidates.append(item)

  for op_id in candidates:
    looked_up = ctx.lookup_api(op_id)
    if is_valid_dotted_api(looked_up):
      return looked_up

  sem = ctx_cand.semantics if _has_semantics_attr(ctx_cand) else None
  if sem is None or not candidates:
    variant = ctx_cand.current_variant if _has_current_variant(ctx_cand) else None
    if isinstance(variant, FrameworkVariant) and is_valid_dotted_api(variant.api):
      return variant.api

  return None


def resolve_variant_arg_name(ctx: "HookContext", std_name: str, default: str) -> str:
  """Resolve a target keyword argument name from ``HookContext.current_variant.args``.

  Args:
      ctx: Active plugin ``HookContext``.
      std_name: Standard or source parameter name to look up.
      default: Default target parameter name if not overridden in ``current_variant``.

  Returns:
      Target parameter name string.
  """
  ctx_cand: HookContext | PartialProtocol = ctx
  variant = ctx_cand.current_variant if _has_current_variant(ctx_cand) else None
  if isinstance(variant, FrameworkVariant) and variant.args:
    mapped = variant.args.get(std_name)
    if isinstance(mapped, str) and mapped.isidentifier():
      return mapped
  return default


def create_dotted_name(name_str: str) -> cst.BaseExpression:
  """Create a CST Attribute chain from a dotted string.

  Example: ``"jax.numpy.add"`` -> ``Attribute(value=Attribute(value=Name("jax"), ...), ...)``.

  Args:
      name_str: The dot-separated API path.

  Returns:
      The constructed LibCST expression node.
  """
  parts = name_str.split(".")
  node: cst.Name | cst.Attribute = cst.Name(parts[0])
  for part in parts[1:]:
    node = cst.Attribute(value=node, attr=cst.Name(part))
  return node


def _matches_semantics_namespace(name: str, ctx: "HookContext") -> bool:
  """Check if ``name`` matches a registered framework key, alias, or source root.

  Args:
      name: Root identifier string extracted from CST node.
      ctx: Active plugin ``HookContext``.

  Returns:
      True if ``name`` is a registered framework module identifier.
  """
  if ctx.semantics is None:
    return False

  configs = ctx.semantics.framework_configs or {}
  if name in configs:
    return True

  for conf_obj in configs.values():
    conf: dict[str, JsonValue] | _AliasContainerProtocol | JsonValue = conf_obj
    if isinstance(conf, dict):
      alias_info = conf.get("alias")
    else:
      alias_raw = conf.alias if isinstance(conf, _AliasContainerProtocol) else None
      alias_info = alias_raw.model_dump() if isinstance(alias_raw, _ModelDumpProtocol) else alias_raw
    if isinstance(alias_info, dict) and alias_info.get("name") == name:
      return True

  sem_cand: SemanticsManager | PartialProtocol = ctx.semantics
  source_registry = sem_cand._source_registry if _has_source_registry(sem_cand) else {}
  return any(name == mod_path.split(".")[0] for mod_path in source_registry)


def is_framework_module_node(node: cst.CSTNode, ctx: "HookContext") -> bool:
  """Determine if a CST node represents a known framework namespace root.

  Args:
      node: The node to inspect (e.g., the value of an ``Attribute``).
      ctx: The execution context containing framework configuration.

  Returns:
      True if the node is a known framework identifier.
  """
  name = _extract_root_name(node)
  if not name:
    return False
  from ml_switcheroo.frameworks.base import available_frameworks

  if name in available_frameworks():
    return True
  if (ctx.source_framework and name == ctx.source_framework) or (ctx.target_framework and name == ctx.target_framework):
    return True
  return _matches_semantics_namespace(name, ctx)


def _extract_root_name(node: cst.CSTNode) -> str | None:
  """Recursively extract the root identifier from a ``Name`` or ``Attribute`` chain.

  Args:
      node: The CST node (``Name`` or ``Attribute``) to inspect.

  Returns:
      The root identifier name if found, otherwise ``None``.
  """
  if isinstance(node, cst.Name):
    return node.value
  if isinstance(node, cst.Attribute):
    return _extract_root_name(node.value)
  return None


def execute_plugin_hook_monadic(
  plugin_name: str,
  hook_name: str,
  hook_fn: typing.Callable[[cst.Call, "HookContext"], cst.CSTNode],
  node: cst.Call,
  ctx: "HookContext",
) -> "CompileM[HookContext, cst.CSTNode, SwitcherooDomainError]":
  """Execute ``hook_fn(node, ctx)`` inside ``CompileM[HookContext, cst.CSTNode, SwitcherooDomainError]``.

  Args:
      plugin_name: Registered plugin identifier.
      hook_name: Hook function name.
      hook_fn: Pure CST hook callable ``(node, ctx) -> cst.CSTNode``.
      node: Input ``cst.Call`` node.
      ctx: Active ``HookContext``.

  Returns:
      ``CompileM`` yielding transformed ``cst.CSTNode`` or failing with ``PluginExecutionFault``.
  """
  from ml_switcheroo_ir import Err, Ok

  from ml_switcheroo.core.monad import DIAGNOSTIC_LOG_MONOID, CompileM, CompileStepResult
  from ml_switcheroo.errors import PluginExecutionFault
  from ml_switcheroo.exceptions import MLSwitcherooError

  def _step(active_ctx: "HookContext") -> CompileStepResult[cst.CSTNode, "SwitcherooDomainError"]:
    """Invoke ``hook_fn`` and wrap failures into ``PluginExecutionFault``.

    Args:
        active_ctx: Bound ``HookContext``.

    Returns:
        ``CompileStepResult[cst.CSTNode, SwitcherooDomainError]``.
    """
    try:
      return CompileStepResult(outcome=Ok(hook_fn(node, active_ctx)), log=DIAGNOSTIC_LOG_MONOID.empty())
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, RuntimeError, MLSwitcherooError) as exc:
      return CompileStepResult(
        outcome=Err(PluginExecutionFault(plugin_name=plugin_name, hook_name=hook_name, detail=str(exc))),
        log=DIAGNOSTIC_LOG_MONOID.empty(),
      )

  return CompileM(_step)


if typing.TYPE_CHECKING:
  from ml_switcheroo.core.hooks import HookContext
  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import SwitcherooDomainError
