"""Call Rewrite Collaborator for ``ApiTransformer``.

Provides ``CallRewriteHandler``, which orchestrates pre-checks, explicit and
implicit mapping resolution, strict-mode diagnostics, version checks, strategy
execution, and post-processing for ``cst.Call`` nodes.
"""

from __future__ import annotations

import types
import typing

import libcst as cst

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef
from ml_switcheroo.core.rewriter.calls.post import handle_post_processing
from ml_switcheroo.core.rewriter.calls.pre import (
  IMPLICIT_RECEIVER_METHOD_OPS,
  handle_pre_checks,
  resolve_implicit_method,
)
from ml_switcheroo.core.rewriter.calls.strategy import execute_strategy
from ml_switcheroo.core.rewriter.calls.utils import (
  is_builtin,
  is_neural_on_math_backend,
  is_super_call,
  log_diff,
)
from ml_switcheroo.core.rewriter.interface import TypedMappingLookupHost
from ml_switcheroo.core.tracer import get_tracer
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.resolution import query_resolve_operation
from ml_switcheroo.types import PartialProtocol, has_protocol_attrs

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.rewriter.interface import RewriterHost
  from ml_switcheroo.semantics.manager import SemanticsManager


@typing.runtime_checkable
class _ResolveOpIdProtocol(typing.Protocol):
  """Protocol for semantics objects providing ``resolve_op_id``."""

  def resolve_op_id(self, source_framework: str, func_name: str) -> str | None:
    """Resolve abstract operation ID from source framework and function name.

    Args:
        source_framework: Source framework key.
        func_name: Function name.

    Returns:
        Resolved operation ID or ``None``.
    """
    ...


@typing.runtime_checkable
class _KeyOriginsProtocol(typing.Protocol):
  """Protocol for semantics objects exposing ``_key_origins``."""

  @property
  def _key_origins(self) -> typing.Mapping[str, str]:
    """Return operation-to-tier origin map.

    Returns:
        Tier origin mapping.
    """
    ...


class CallRewriteHandler:
  """Single-responsibility handler rewriting ``cst.Call`` expressions over a ``RewriterHost``.

  Attributes:
      host: Bound ``RewriterHost`` (e.g. ``ApiTransformer``) supplying state and resolution hooks.
  """

  def __init__(self, host: RewriterHost) -> None:
    """Initialize ``CallRewriteHandler`` bound to ``host``.

    Args:
        host: Bound ``RewriterHost`` instance.
    """
    self.host: RewriterHost = host

  def _report_strict_unmapped_call(self, func_name: str | None) -> None:
    """Emit diagnostics when ``func_name`` failed mapping resolution and was not yet reported.

    Args:
        func_name: Resolved qualified source function name, if available.
    """
    if not func_name:
      return
    sem_obj = self.host.semantics
    sem_cand: SemanticsManager | PartialProtocol = sem_obj
    abstract_id = (
      sem_obj.resolve_op_id(self.host.source_framework, func_name)
      if has_protocol_attrs(sem_cand, "resolve_op_id") and isinstance(sem_obj, _ResolveOpIdProtocol)
      else None
    )
    is_source_prefixed = func_name.startswith(f"{self.host.source_framework}.")
    if abstract_id is None and not (self.host.strict_mode and is_source_prefixed):
      return
    origins = (
      sem_cand._key_origins
      if has_protocol_attrs(sem_cand, "_key_origins") and isinstance(sem_cand, _KeyOriginsProtocol)
      else {}
    )
    lookup_id = abstract_id if abstract_id else func_name.split(".")[-1]
    tier = origins.get(lookup_id)

    if is_neural_on_math_backend(tier, self.host.target_framework):
      msg = (
        f"Cannot map neural network abstraction '{func_name}' directly to pure math backend "
        f"'{self.host.target_framework}'. Use a framework like Flax or Keras."
      )
    elif abstract_id is not None:
      msg = f"No mapping available for '{func_name}' -> '{self.host.target_framework}'"
    else:
      msg = f"API '{func_name}' not found in semantics."

    if msg in self.host.context.current_stmt_errors:
      return
    self.host._report_failure(msg)

  def _resolve_call_target(
    self,
    original_node: cst.Call,
    func_name: str | None,
  ) -> tuple[
    str | None,
    tuple[
      str,
      OperationDef | typing.Mapping[str, RuntimeTensorOrValue],
      FrameworkVariant | typing.Mapping[str, RuntimeTensorOrValue],
    ]
    | None,
  ]:
    """Resolve explicit or implicit method calls to ``(abstract_id, op_def, target_variant)``.

    Args:
        original_node: Original ``cst.Call`` node.
        func_name: Initially resolved qualified function name, if any.

    Returns:
        Tuple of ``(effective_func_name, resolved_triple_or_none)``.
    """
    if isinstance(original_node.func, cst.Name) and func_name in IMPLICIT_RECEIVER_METHOD_OPS:
      return func_name, None
    if isinstance(self.host, TypedMappingLookupHost) and isinstance(self.host._get_mapping, types.MethodType):
      typed_hit = self.host._resolve_typed_mapping(func_name) if func_name else None
      if typed_hit is None:
        guessed_name = resolve_implicit_method(self.host, original_node, func_name)
        if guessed_name:
          is_known_op = query_resolve_operation(self.host.semantics, guessed_name) is not None
          typed_hit = self.host._resolve_typed_mapping(guessed_name, silent=not is_known_op)
          func_name = guessed_name
      return func_name, typed_hit

    mapping = self.host._get_mapping(func_name) if func_name else None
    if not mapping:
      guessed_name = resolve_implicit_method(self.host, original_node, func_name)
      if guessed_name:
        mapping = self.host._get_mapping(guessed_name, silent=True)
        func_name = guessed_name
    if not mapping:
      return func_name, None

    typed_op = query_resolve_operation(self.host.semantics, str(func_name or ""))
    if typed_op is not None:
      abs_id, op_def = typed_op
      return func_name, (abs_id, op_def, mapping)

    lookup = self.host.semantics.get_definition(str(func_name or ""))
    if not lookup:
      return func_name, None
    abs_id, details = lookup
    return func_name, (abs_id, details, mapping)

  def rewrite_call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
    """Rewrite a ``cst.Call`` node from the source framework to the target framework.

    Args:
        original_node: Original ``cst.Call`` node prior to child traversal.
        updated_node: Updated ``cst.Call`` node after child traversal.

    Returns:
        Rewritten ``cst.BaseExpression`` or ``updated_node`` when unmapped.
    """
    func_name = self.host._get_qualified_name(original_node.func)

    handled, result_node = handle_pre_checks(self.host, original_node, updated_node, func_name)
    if handled:
      return result_node

    func_name, resolved = self._resolve_call_target(original_node, func_name)
    if resolved is None:
      if is_super_call(original_node):
        return updated_node
      if func_name and not is_builtin(func_name):
        get_tracer().log_inspection(node_str=func_name, outcome="Skipped", detail="No Entry in Semantics Knowledge Base")
      self._report_strict_unmapped_call(func_name)
      return updated_node

    abstract_id, details_or_op, variant_or_mapping = resolved
    if isinstance(variant_or_mapping, FrameworkVariant):
      min_v = variant_or_mapping.min_version
      max_v = variant_or_mapping.max_version
    else:
      raw_min_v = variant_or_mapping.get("min_version")
      raw_max_v = variant_or_mapping.get("max_version")
      min_v = str(raw_min_v) if isinstance(raw_min_v, str) else None
      max_v = str(raw_max_v) if isinstance(raw_max_v, str) else None

    v_warn = self.host.check_version_constraints(min_v, max_v)
    if v_warn:
      self.host._report_warning(v_warn)

    result_node = execute_strategy(self.host, original_node, updated_node, variant_or_mapping, details_or_op, abstract_id)
    result_node = handle_post_processing(self.host, result_node, variant_or_mapping, abstract_id)

    log_diff(f"Operation ({abstract_id})", original_node, result_node)
    return result_node


__all__ = ["CallRewriteHandler"]
