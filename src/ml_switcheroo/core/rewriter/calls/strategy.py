"""Core Transformation Strategies for Call Rewriting."""

from __future__ import annotations

import typing

import libcst as cst
from pydantic import ValidationError
from typing_extensions import assert_never

from ml_switcheroo.core.dsl import (
  DirectCallRewrite,
  FrameworkVariant,
  InfixOpRewrite,
  InlineLambdaRewrite,
  MacroTemplateRewrite,
  OperationDef,
  ParameterDef,
  PluginHookRewrite,
  SubgraphMacroRewrite,
  UnsupportedRewrite,
  VariantRewrite,
)
from ml_switcheroo.core.hooks import HookContext, get_hook
from ml_switcheroo.core.rewriter.calls.dispatch import evaluate_dispatch_rules
from ml_switcheroo.core.rewriter.calls.guards import apply_strict_guards
from ml_switcheroo.core.rewriter.calls.transformers import (
  rewrite_as_infix,
  rewrite_as_inline_lambda,
  rewrite_as_macro,
)
from ml_switcheroo.core.rewriter.calls.utils import (
  compute_permutation,
  inject_permute_call,
  is_neural_on_math_backend,
)
from ml_switcheroo.core.rewriter.interface import (
  RewriterCapabilities,
  RewriterHost,
  resolve_rewriter_capabilities,
)
from ml_switcheroo.core.rewriter.interface import (
  StrategyRewriterProtocol as StrategyRewriterProtocol,
)
from ml_switcheroo.core.rewriter.normalization_utils import normalize_arguments
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.exceptions import MLSwitcherooError, PluginExecutionError

VariantTargetSpec: typing.TypeAlias = FrameworkVariant | typing.Mapping[str, RuntimeTensorOrValue]
OperationDetailsSpec: typing.TypeAlias = OperationDef | typing.Mapping[str, RuntimeTensorOrValue]


def _extract_std_arg_names(details: OperationDetailsSpec) -> list[str]:
  """Extract ordered standard parameter names from ``OperationDef`` or ``details['std_args']``.

  Args:
      details: Typed ``OperationDef`` or operation semantic details mapping.

  Returns:
      Ordered list of standard argument name strings.
  """
  if isinstance(details, OperationDef):
    return [
      param.name if isinstance(param, ParameterDef) else (param[0] if isinstance(param, tuple) else param)
      for param in details.std_args
    ]

  raw_std_args = details.get("std_args", [])
  std_arg_seq = raw_std_args if isinstance(raw_std_args, list) else []
  names: list[str] = []
  for item in std_arg_seq:
    if isinstance(item, dict):
      names.append(str(item.get("name", "")))
    elif isinstance(item, (list, tuple)) and item:
      names.append(str(item[0]))
    else:
      names.append(str(item))
  return names


def _resolve_variant_and_mapping(
  mapping: VariantTargetSpec,
) -> tuple[VariantRewrite, FrameworkVariant]:
  """Resolve ``mapping`` into canonical ``(VariantRewrite, FrameworkVariant)`` without dict dumping.

  Args:
      mapping: Validated ``FrameworkVariant`` or raw variant mapping dictionary.

  Returns:
      Tuple of canonical ``VariantRewrite`` ADT and validated ``FrameworkVariant``.

  Raises:
      ValueError: If ``mapping`` contains an invalid or ambiguous mixed-mode configuration.
      ValidationError: If ``mapping`` fails ``FrameworkVariant`` schema validation.
  """
  if isinstance(mapping, FrameworkVariant):
    return mapping.rewrite, mapping

  raw_dict = dict(mapping)
  if "dispatch_rules" in raw_dict and "rules" not in raw_dict and raw_dict["dispatch_rules"] is not None:
    raw_dict["rules"] = raw_dict.pop("dispatch_rules")
  if "casts" in raw_dict and "type_cast_map" not in raw_dict and raw_dict["casts"] is not None:
    raw_dict["type_cast_map"] = raw_dict.pop("casts")
  validated = FrameworkVariant.model_validate(raw_dict)
  return validated.rewrite, validated


def _execute_infix_strategy(
  rewriter: RewriterHost | StrategyRewriterProtocol,
  caps: RewriterCapabilities,
  original: cst.Call,
  updated: cst.Call,
  infix_rw: InfixOpRewrite,
  target_variant: VariantTargetSpec,
  details: OperationDetailsSpec,
) -> cst.BaseExpression:
  """Execute an ``InfixOpRewrite`` call transformation strategy.

  Args:
      rewriter: Active rewriter instance.
      caps: Resolved ``RewriterCapabilities`` witness dictionary.
      original: Original source ``cst.Call`` node.
      updated: Pre-processed ``cst.Call`` node.
      infix_rw: Validated ``InfixOpRewrite`` sum variant.
      target_variant: Resolved ``FrameworkVariant`` or variant mapping.
      details: Typed ``OperationDef`` or standard operation details mapping.

  Returns:
      Rewritten CST expression or ``updated`` on failure.
  """
  try:
    norm_args = normalize_arguments(
      original,
      updated,
      details,
      target_variant,
      rewriter.source_framework,
      caps.is_module_alias,
    )
    return rewrite_as_infix(original, norm_args, infix_rw.operator, _extract_std_arg_names(details))
  except (ValueError, IndexError) as e:
    rewriter._report_failure(f"Infix/Prefix transformation failed: {e}")
    return updated


def _execute_inline_lambda_strategy(
  rewriter: RewriterHost | StrategyRewriterProtocol,
  caps: RewriterCapabilities,
  original: cst.Call,
  updated: cst.Call,
  lambda_rw: InlineLambdaRewrite,
  target_variant: VariantTargetSpec,
  details: OperationDetailsSpec,
) -> cst.BaseExpression:
  """Execute an ``InlineLambdaRewrite`` call transformation strategy.

  Args:
      rewriter: Active rewriter instance.
      caps: Resolved ``RewriterCapabilities`` witness dictionary.
      original: Original source ``cst.Call`` node.
      updated: Pre-processed ``cst.Call`` node.
      lambda_rw: Validated ``InlineLambdaRewrite`` sum variant.
      target_variant: Resolved ``FrameworkVariant`` or variant mapping.
      details: Typed ``OperationDef`` or standard operation details mapping.

  Returns:
      Rewritten CST expression or ``updated`` on failure.
  """
  try:
    norm_args = normalize_arguments(
      original,
      updated,
      details,
      target_variant,
      rewriter.source_framework,
      caps.is_module_alias,
    )
    return rewrite_as_inline_lambda(lambda_rw.lambda_source, norm_args)
  except (cst.ParserSyntaxError, ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as e:
    rewriter._report_failure(f"Inline lambda transformation failed: {e}")
    return updated


def _execute_macro_strategy(
  rewriter: RewriterHost | StrategyRewriterProtocol,
  caps: RewriterCapabilities,
  original: cst.Call,
  updated: cst.Call,
  macro_rw: MacroTemplateRewrite,
  target_variant: VariantTargetSpec,
  details: OperationDetailsSpec,
) -> cst.BaseExpression:
  """Execute a ``MacroTemplateRewrite`` call transformation strategy.

  Args:
      rewriter: Active rewriter instance.
      caps: Resolved ``RewriterCapabilities`` witness dictionary.
      original: Original source ``cst.Call`` node.
      updated: Pre-processed ``cst.Call`` node.
      macro_rw: Validated ``MacroTemplateRewrite`` sum variant.
      target_variant: Resolved ``FrameworkVariant`` or variant mapping.
      details: Typed ``OperationDef`` or standard operation details mapping.

  Returns:
      Rewritten CST expression or ``updated`` on failure.
  """
  try:
    norm_args = normalize_arguments(
      original,
      updated,
      details,
      target_variant,
      rewriter.source_framework,
      caps.is_module_alias,
    )
    return rewrite_as_macro(macro_rw.macro_template, norm_args, _extract_std_arg_names(details))
  except (cst.ParserSyntaxError, ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as e:
    rewriter._report_failure(f"Macro expansion failed: {e}")
    return updated


def _execute_plugin_strategy(
  rewriter: RewriterHost | StrategyRewriterProtocol,
  updated: cst.Call,
  plugin_name: str,
  hook_ctx: HookContext | None,
) -> cst.BaseExpression:
  """Dispatch rewriting to a registered plugin hook from ``PluginHookRewrite``.

  Args:
      rewriter: Active rewriter instance.
      updated: Pre-processed ``cst.Call`` node.
      plugin_name: Non-empty registered plugin hook identifier.
      hook_ctx: Active ``HookContext`` if bound on ``rewriter``.

  Returns:
      Hook-transformed ``cst.BaseExpression`` or ``updated`` on fallback/missing hook.

  Raises:
      PluginExecutionError: If the hook exists but ``hook_ctx`` is ``None``.
  """
  hook = get_hook(plugin_name)
  if not hook:
    rewriter._report_failure(f"Missing required plugin: '{plugin_name}'")
    return updated
  if hook_ctx is None:
    raise PluginExecutionError(f"Plugin '{plugin_name}' requires a valid HookContext.")
  res = hook(updated, hook_ctx)
  return res if isinstance(res, cst.BaseExpression) else updated


def _report_missing_target_api(
  rewriter: RewriterHost | StrategyRewriterProtocol,
  caps: RewriterCapabilities,
  missing_message: str | None,
  abstract_id: str,
) -> None:
  """Report a structured failure diagnostic for ``UnsupportedRewrite``.

  Args:
      rewriter: Active rewriter instance.
      caps: Resolved ``RewriterCapabilities`` witness dictionary.
      missing_message: Optional custom diagnostic message from ``UnsupportedRewrite``.
      abstract_id: Canonical abstract operation identifier.
  """
  sem_obj = caps.semantics
  raw_tier = sem_obj._key_origins.get(abstract_id) if sem_obj is not None else None
  tier = raw_tier if isinstance(raw_tier, str) else None

  if is_neural_on_math_backend(tier, rewriter.target_framework):
    msg = (
      f"Cannot map neural network abstraction '{abstract_id}' directly to pure math backend "
      f"'{rewriter.target_framework}'. Use a stateful neural framework."
    )
  elif missing_message:
    msg = missing_message
  else:
    msg = f"No mapping available for '{abstract_id}' -> '{rewriter.target_framework}'"
  rewriter._report_failure(msg)


def _execute_direct_call(
  rewriter: RewriterHost | StrategyRewriterProtocol,
  caps: RewriterCapabilities,
  original: cst.Call,
  updated: cst.Call,
  direct_rw: DirectCallRewrite,
  target_variant: VariantTargetSpec,
  details: OperationDetailsSpec,
) -> cst.BaseExpression:
  """Execute ``DirectCallRewrite`` including conditional dispatch, strict guards, and layouts.

  Args:
      rewriter: Active rewriter instance.
      caps: Resolved ``RewriterCapabilities`` witness dictionary.
      original: Original source ``cst.Call`` node.
      updated: Pre-processed ``cst.Call`` node.
      direct_rw: Validated ``DirectCallRewrite`` sum variant.
      target_variant: Resolved ``FrameworkVariant`` or variant mapping.
      details: Typed ``OperationDef`` or standard operation details mapping.

  Returns:
      Rewritten CST expression or ``updated`` on failure.
  """
  target_api = direct_rw.api
  if direct_rw.dispatch_rules:
    dispatched_api = evaluate_dispatch_rules(rewriter, original, list(direct_rw.dispatch_rules), details)
    if dispatched_api:
      target_api = dispatched_api

  try:
    norm_args = normalize_arguments(
      original,
      updated,
      details,
      target_variant,
      rewriter.source_framework,
      caps.is_module_alias,
    )
    if caps.strict_mode:
      norm_args = apply_strict_guards(rewriter, norm_args, details, target_variant)

    rewritten_call = updated.with_changes(func=rewriter._create_name_node(target_api), args=norm_args)
    if direct_rw.layout_map:
      return _apply_layout_permutation(rewritten_call, target_variant, details, rewriter)
    return rewritten_call
  except ValueError:
    rewriter._report_failure("Argument normalization failed")
    return updated


def execute_strategy(
  rewriter: RewriterHost | StrategyRewriterProtocol,
  original: cst.Call,
  updated: cst.Call,
  mapping: VariantTargetSpec,
  details: OperationDetailsSpec,
  abstract_id: str,
) -> cst.BaseExpression:
  """Apply the canonical ``VariantRewrite`` strategy for rewriting a function call.

  Args:
      rewriter: Active rewriter instance providing context, semantics, and target framework details.
      original: Original ``cst.Call`` node from the source tree before modifications.
      updated: Pre-processed ``cst.Call`` node.
      mapping: Validated ``FrameworkVariant`` or raw variant mapping dictionary.
      details: Validated ``OperationDef`` or general API details dictionary.
      abstract_id: Unique identifier for the abstract operation (e.g., ``'Add'``).

  Returns:
      Transformed CST node representing the rewritten call or expression.

  Raises:
      PluginExecutionError: If a registered plugin hook is invoked without an active ``HookContext``.
  """
  try:
    variant_rewrite, resolved_variant = _resolve_variant_and_mapping(mapping)
  except (ValidationError, ValueError) as exc:
    rewriter._report_failure(f"Invalid variant configuration for '{abstract_id}': {exc}")
    return updated

  caps = resolve_rewriter_capabilities(rewriter)
  if caps.hook_context is not None:
    caps.hook_context.current_op_id = abstract_id

  if caps.typed_import_injector is not None:
    caps.typed_import_injector(resolved_variant)
  elif caps.import_injector is not None:
    raw_imp_map: typing.Mapping[str, RuntimeTensorOrValue] = (
      mapping if isinstance(mapping, typing.Mapping) else resolved_variant.model_dump(by_alias=True, exclude_none=True)
    )
    caps.import_injector(raw_imp_map)

  match variant_rewrite:
    case InfixOpRewrite() as infix_rw:
      return _execute_infix_strategy(rewriter, caps, original, updated, infix_rw, resolved_variant, details)

    case InlineLambdaRewrite() as lambda_rw:
      return _execute_inline_lambda_strategy(rewriter, caps, original, updated, lambda_rw, resolved_variant, details)

    case PluginHookRewrite() as plugin_rw:
      return _execute_plugin_strategy(rewriter, updated, plugin_rw.plugin_name, caps.hook_context)

    case MacroTemplateRewrite() as macro_rw:
      return _execute_macro_strategy(rewriter, caps, original, updated, macro_rw, resolved_variant, details)

    case SubgraphMacroRewrite() as subgraph_rw:
      rewriter._report_failure(
        f"Subgraph macro '{abstract_id}' ({len(subgraph_rw.nodes)} nodes) requires graph-level lowering."
      )
      return updated

    case UnsupportedRewrite() as unsup_rw:
      extra_msg = (resolved_variant.model_extra or {}).get("missing_message")
      reason = unsup_rw.reason if unsup_rw.reason is not None else (extra_msg if isinstance(extra_msg, str) else None)
      _report_missing_target_api(rewriter, caps, reason, abstract_id)
      return updated

    case DirectCallRewrite() as direct_rw:
      return _execute_direct_call(rewriter, caps, original, updated, direct_rw, resolved_variant, details)

    case _ as unreachable:
      assert_never(unreachable)


def _apply_layout_permutation(
  node: cst.Call,
  mapping: VariantTargetSpec,
  details: OperationDetailsSpec,
  rewriter: RewriterHost | StrategyRewriterProtocol,
) -> cst.BaseExpression:
  """Apply layout permutation to the arguments or return value of a call.

  Args:
      node: Call node whose arguments or return value need layout permutation.
      mapping: ``FrameworkVariant`` or transformation mapping dictionary containing ``'layout_map'`` rules.
      details: ``OperationDef`` or general API details dictionary specifying standard argument names.
      rewriter: Active rewriter instance providing semantics and target framework details.

  Returns:
      Modified call node with permuted arguments or a permutation wrapped around the return value.
  """
  if isinstance(mapping, FrameworkVariant):
    layout_map: dict[str, str] = dict(mapping.layout_map) if mapping.layout_map else {}
  else:
    raw_layout_map = mapping.get("layout_map")
    layout_map = {str(k): str(v) for k, v in raw_layout_map.items()} if isinstance(raw_layout_map, dict) else {}

  arg_names = _extract_std_arg_names(details)
  modified_args = list(node.args)
  sem = resolve_rewriter_capabilities(rewriter).semantics
  if sem is None:
    return node

  for idx, arg_name in enumerate(arg_names):
    if arg_name and arg_name in layout_map:
      rule = layout_map[arg_name]
      if "->" in rule:
        src_l, tgt_l = rule.split("->")
        perm_indices = compute_permutation(src_l.strip(), tgt_l.strip())
        if perm_indices and idx < len(modified_args):
          original_arg = modified_args[idx]
          wrapped_val = inject_permute_call(
            original_arg.value,
            perm_indices,
            sem,
            rewriter.target_framework,
          )
          modified_args[idx] = original_arg.with_changes(value=wrapped_val)

  res_node: cst.BaseExpression = node.with_changes(args=modified_args)

  if "return" in layout_map:
    rule = layout_map["return"]
    if "->" in rule:
      src_l, tgt_l = rule.split("->")
      perm_indices = compute_permutation(src_l.strip(), tgt_l.strip())
      if perm_indices:
        res_node = inject_permute_call(res_node, perm_indices, sem, rewriter.target_framework)

  return res_node
