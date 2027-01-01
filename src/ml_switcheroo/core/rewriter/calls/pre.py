"""Pre-processing Phase for Call Rewriting.

Handles functional unwrapping, plugin claims, and lifecycle method stripping
against the unified ``RewriterHost`` contract.
"""

import types
import typing

import libcst as cst

from ml_switcheroo.analysis.symbol_types import ModuleSymbolType, resolve_tensor_framework
from ml_switcheroo.core.dsl import PluginHookRewrite
from ml_switcheroo.core.hooks import get_hook
from ml_switcheroo.core.rewriter.calls.utils import is_functional_apply, log_diff, rewrite_stateful_call
from ml_switcheroo.core.rewriter.interface import TypedMappingLookupHost
from ml_switcheroo.semantics.resolution import query_resolve_operation

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.rewriter.interface import RewriterHost

_MODULE_CONTAINER_METHODS: frozenset[str] = frozenset(
  {
    "register_buffer",
    "register_parameter",
    "state_dict",
    "load_state_dict",
    "parameters",
  }
)
_OPTIMIZER_METHODS: frozenset[str] = frozenset({"step", "zero_grad"})
IMPLICIT_RECEIVER_METHOD_OPS: frozenset[str] = _MODULE_CONTAINER_METHODS | _OPTIMIZER_METHODS


def _has_verified_target_mapping(rewriter: "RewriterHost", candidate_api: str) -> bool:
  """Check whether ``candidate_api`` resolves to a verified target mapping on ``rewriter``.

  Args:
      rewriter: Active ``RewriterHost`` instance.
      candidate_api: Candidate qualified API string.

  Returns:
      ``True`` if ``candidate_api`` has a verified target mapping.
  """
  if isinstance(rewriter, TypedMappingLookupHost) and isinstance(rewriter._get_mapping, types.MethodType):
    return rewriter._resolve_typed_mapping(candidate_api, silent=True) is not None
  return bool(rewriter._get_mapping(candidate_api, silent=True))


def _resolve_plugin_and_inplace_flags(
  rewriter: "RewriterHost",
  func_name: str | None,
) -> tuple[bool, bool]:
  """Determine ``(plugin_claim, is_inplace)`` for ``func_name`` using typed or fallback lookup.

  Args:
      rewriter: Active ``RewriterHost`` instance.
      func_name: Optional resolved source API name.

  Returns:
      Tuple of ``(plugin_claim, is_inplace)``.
  """
  if not func_name:
    return False, False

  plugin_claim = False
  if isinstance(rewriter, TypedMappingLookupHost) and isinstance(rewriter._get_mapping, types.MethodType):
    typed_hit = rewriter._resolve_typed_mapping(func_name, silent=True)
    if typed_hit is not None and isinstance(typed_hit[2].rewrite, PluginHookRewrite):
      plugin_claim = True
  else:
    mapping = rewriter._get_mapping(func_name, silent=True)
    if isinstance(mapping, dict) and "requires_plugin" in mapping:
      plugin_claim = True

  typed_op = query_resolve_operation(rewriter.semantics, func_name)
  if typed_op is not None:
    return plugin_claim, bool(typed_op[1].is_inplace)

  defn = rewriter.semantics.get_definition(func_name)
  return plugin_claim, bool(defn is not None and defn[1].get("is_inplace"))


def handle_pre_checks(
  rewriter: "RewriterHost",
  original: cst.Call,
  updated: cst.Call,
  func_name: str | None,
) -> tuple[bool, cst.BaseExpression]:
  """Execute pre-lookup checks and transformations.

  Args:
      rewriter: Host CST rewriter conforming to ``RewriterHost``.
      original: The original CST ``Call`` node.
      updated: The updated CST ``Call`` node.
      func_name: Resolved function name if available.

  Returns:
      Tuple of ``(handled, result_node)``.
  """
  # 1. Functional 'apply' unwrapping (Dynamic Trait)
  unwrap_method = rewriter.source_traits.functional_execution_method
  if is_functional_apply(original, unwrap_method) and isinstance(updated.func, cst.Attribute):
    receiver = updated.func.value
    new_args = updated.args[1:] if len(updated.args) > 0 else []
    result_node: cst.BaseExpression = updated.with_changes(func=receiver, args=new_args)
    log_diff("Functional Unwrap", original, result_node)
    return True, result_node

  # 2. Plugin Check (Explicit Requirement or ODL In-Place Metadata)
  plugin_claim, is_inplace = _resolve_plugin_and_inplace_flags(rewriter, func_name)

  # 3. Lifecycle Method Handling (Strip/Warn) — runs before heuristic '_'-suffix unrolling
  # so lifecycle methods like `.requires_grad_()` and `.share_memory_()` strip cleanly.
  strip_set, warn_set = rewriter._get_source_lifecycle_lists()
  if not plugin_claim and isinstance(original.func, cst.Attribute) and isinstance(original.func.attr, cst.Name):
    method_name = original.func.attr.value

    if method_name in strip_set and isinstance(updated.func, cst.Attribute):
      rewriter._report_warning(f"Stripped framework-specific lifecycle method '.{method_name}()'.")
      result_node = updated.func.value
      log_diff("Lifecycle Strip", original, result_node)
      return True, result_node

    if method_name in warn_set and isinstance(updated.func, cst.Attribute):
      rewriter._report_warning(f"Ignored model state method '.{method_name}()'.")
      result_node = updated.func.value
      log_diff("Lifecycle Warn", original, result_node)
      return True, result_node

  # 3b. Heuristic: In-Place Unrolling
  leaf_attr = (
    original.func.attr.value
    if isinstance(original.func, cst.Attribute) and isinstance(original.func.attr, cst.Name)
    else (func_name or "")
  )
  should_unroll = is_inplace or (
    not plugin_claim and leaf_attr.endswith("_") and leaf_attr != "_" and not leaf_attr.startswith("__")
  )
  if should_unroll:
    hook = get_hook("unroll_inplace_ops")
    if hook:
      new_node = hook(updated, rewriter.ctx)
      if isinstance(new_node, cst.BaseExpression) and new_node != updated:
        log_diff("In-place Unroll", updated, new_node)
        return True, new_node

  # 4. Stateful Call
  if func_name and rewriter._is_stateful(func_name):
    from ml_switcheroo.semantics.resolution import query_framework_traits

    fw_traits = query_framework_traits(rewriter.semantics, rewriter.target_framework)
    if fw_traits.stateful_call:
      result_node = rewrite_stateful_call(rewriter, updated, func_name, dict(fw_traits.stateful_call))
      log_diff("State Mechanism", original, result_node)
      return True, result_node

  return False, updated


def _is_resolvable_candidate(rewriter: "RewriterHost", candidate_api: str) -> bool:
  """Check whether ``candidate_api`` has a target mapping or resolves to a known abstract operation.

  Args:
      rewriter: Active ``RewriterHost`` instance.
      candidate_api: Candidate qualified API string or canonical operation identifier.

  Returns:
      ``True`` if ``candidate_api`` resolves on ``rewriter``.
  """
  return _has_verified_target_mapping(rewriter, candidate_api) or (
    query_resolve_operation(rewriter.semantics, candidate_api) is not None
  )


def resolve_implicit_method(
  rewriter: "RewriterHost",
  original: cst.Call,
  func_name: str | None,
) -> str | None:
  """Attempt to resolve method calls on objects to full API paths.

  Args:
      rewriter: Host CST rewriter conforming to ``RewriterHost``.
      original: The original ``Call`` node from LibCST.
      func_name: The optional unresolved function name string.

  Returns:
      The resolved full API path if found, otherwise ``None``.
  """
  if isinstance(original.func, cst.Attribute) and isinstance(original.func.attr, cst.Name):
    receiver = original.func.value
    leaf_method = original.func.attr.value

    is_self = isinstance(receiver, cst.Name) and receiver.value == "self"
    is_module = rewriter._is_module_alias(receiver)

    if is_self:
      in_mod = bool(
        rewriter.context.in_module_class
        or (rewriter.context.signature_stack and rewriter.context.signature_stack[-1].is_module_method)
      )
      if in_mod and leaf_method in _MODULE_CONTAINER_METHODS:
        return leaf_method

    if not is_self and not is_module:
      # 1. Symbol Table Inference
      sym_table = rewriter.context.symbol_table
      if sym_table is not None:
        sym_type = sym_table.get_type(receiver)
        if sym_type is not None:
          fw = resolve_tensor_framework(sym_type)
          if fw is not None and fw != "unknown":
            candidate_api = f"{fw}.Tensor.{leaf_method}"
          elif isinstance(sym_type, ModuleSymbolType):
            candidate_api = (
              leaf_method
              if str(sym_type.path).endswith(".optim.Optimizer") and leaf_method in _OPTIMIZER_METHODS
              else f"{sym_type.path}.{leaf_method}"
            )
          else:
            candidate_api = f"{sym_type.name}.{leaf_method}"

          if _is_resolvable_candidate(rewriter, candidate_api):
            return candidate_api

      # 2. Implicit Method Roots Fallback
      for root in rewriter.source_traits.implicit_method_roots:
        candidate_api = f"{root}.{leaf_method}"
        if _has_verified_target_mapping(rewriter, candidate_api):
          return candidate_api

  return None
