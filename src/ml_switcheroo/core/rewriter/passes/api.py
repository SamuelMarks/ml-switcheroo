"""API Logic Pass.

Provides ``ApiPass`` and ``ApiTransformer``, a single-inheritance ``cst.CSTTransformer``
composing ``CallRewriteHandler``, ``AttributeRewriteHandler``, and ``MappingResolver``
over a typed ``ApiPassState`` container.
"""

from __future__ import annotations

import dataclasses
import typing

import libcst as cst
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.interface import RewriterPass
from ml_switcheroo.core.rewriter.passes.api_attr_mixin import AttributeRewriteHandler
from ml_switcheroo.core.rewriter.passes.api_call_mixin import CallRewriteHandler
from ml_switcheroo.core.rewriter.passes.api_helpers import ApiPassState, MappingResolver
from ml_switcheroo.core.rewriter.types import SignatureContext
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.schema import StructuralTraits

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


class ApiPass(RewriterPass):
  """Transformation pass for rewiring API usage across frameworks."""

  @override
  def transform(self, module: cst.Module, context: RewriterContext) -> cst.Module:
    """Execute the API transformation pass over ``module``.

    Args:
        module: Source CST module.
        context: Shared ``RewriterContext``.

    Returns:
        Transformed CST module.
    """
    transformer = ApiTransformer(context)
    return module.visit(transformer)


class ApiTransformer(cst.CSTTransformer):
  """Single-inheritance LibCST transformer composing ``ApiPassState`` and rewrite handlers.

  Attributes:
      context: Shared ``RewriterContext`` for the current pass.
      state: Typed ``ApiPassState`` holding trait caches and scope state helpers.
      resolver: ``MappingResolver`` handling FQN resolution, variant lookups, and injections.
      attr_handler: ``AttributeRewriteHandler`` handling ``Assign`` and ``Attribute`` nodes.
      call_handler: ``CallRewriteHandler`` handling ``Call`` expressions.
  """

  def __init__(self, context: RewriterContext) -> None:
    """Initialize ``ApiTransformer`` and its composed handlers over ``context``.

    Args:
        context: Shared ``RewriterContext``.
    """
    self.context: RewriterContext = context
    self.state: ApiPassState = ApiPassState(context=context)
    self.resolver: MappingResolver = MappingResolver(self.state)
    self.attr_handler: AttributeRewriteHandler = AttributeRewriteHandler(self)
    self.call_handler: CallRewriteHandler = CallRewriteHandler(self)
    self._elif_node_ids: set[int] = set()
    self._active_call_func_ids: set[int] = set()
    self._parent_attr_value_ids: set[int] = set()

  @property
  def _cached_source_traits(self) -> StructuralTraits | None:
    """Return cached source ``StructuralTraits`` stored on ``self.state``.

    Returns:
        Cached source ``StructuralTraits`` or ``None``.
    """
    return self.state.cached_source_traits

  @_cached_source_traits.setter
  def _cached_source_traits(self, value: StructuralTraits | None) -> None:
    """Update cached source ``StructuralTraits`` stored on ``self.state``.

    Args:
        value: ``StructuralTraits`` instance or ``None``.
    """
    self.state.cached_source_traits = value

  @property
  def _cached_target_traits(self) -> StructuralTraits | None:
    """Return cached target ``StructuralTraits`` stored on ``self.state``.

    Returns:
        Cached target ``StructuralTraits`` or ``None``.
    """
    return self.state.cached_target_traits

  @_cached_target_traits.setter
  def _cached_target_traits(self, value: StructuralTraits | None) -> None:
    """Update cached target ``StructuralTraits`` stored on ``self.state``.

    Args:
        value: ``StructuralTraits`` instance or ``None``.
    """
    self.state.cached_target_traits = value

  @property
  def semantics(self) -> "SemanticsManager":
    """Return the ``SemanticsManager`` bound to ``self.state``.

    Returns:
        Active ``SemanticsManager``.
    """
    return self.state.semantics

  @property
  def config(self) -> RuntimeConfig:
    """Return the ``RuntimeConfig`` bound to ``self.state``.

    Returns:
        Active ``RuntimeConfig``.
    """
    return self.state.config

  @property
  def source_framework(self) -> str:
    """Return the source framework identifier.

    Returns:
        Source framework name.
    """
    return self.state.source_framework

  @property
  def target_framework(self) -> str:
    """Return the target framework identifier.

    Returns:
        Target framework name.
    """
    return self.state.target_framework

  @property
  def strict_mode(self) -> bool:
    """Return whether strict mode is enabled.

    Returns:
        ``True`` if strict mode is active.
    """
    return self.state.strict_mode

  @property
  def ctx(self) -> HookContext:
    """Return the ``HookContext`` exposed for plugin execution.

    Returns:
        Bound ``HookContext``.
    """
    return self.state.ctx

  @property
  def source_traits(self) -> StructuralTraits:
    """Return lazily loaded ``StructuralTraits`` for the source framework.

    Returns:
        Source ``StructuralTraits``.
    """
    return self.state.source_traits

  @property
  def target_traits(self) -> StructuralTraits:
    """Return lazily loaded ``StructuralTraits`` for the target framework.

    Returns:
        Target ``StructuralTraits``.
    """
    return self.state.target_traits

  def _get_target_traits(self) -> StructuralTraits:
    """Return lazily loaded ``StructuralTraits`` for the target framework.

    Returns:
        Target ``StructuralTraits``.
    """
    return self.state.target_traits

  def _get_source_lifecycle_lists(self) -> tuple[set[str], set[str]]:
    """Return strip and warning lifecycle method sets for the source framework.

    Returns:
        Tuple of ``(strip_methods, warn_methods)``.
    """
    return self.state.get_source_lifecycle_lists()

  def _report_failure(self, reason: str) -> None:
    """Record a statement-level failure message.

    Args:
        reason: Failure description string.
    """
    self.state.report_failure(reason)

  def _report_warning(self, reason: str) -> None:
    """Record a statement-level warning message.

    Args:
        reason: Warning description string.
    """
    self.state.report_warning(reason)

  def _mark_stateful(self, var_name: str) -> None:
    """Mark ``var_name`` as stateful in the innermost lexical scope.

    Args:
        var_name: Variable name to mark stateful.
    """
    self.state.mark_stateful(var_name)

  def _is_stateful(self, var_name: str) -> bool:
    """Return whether ``var_name`` is marked stateful in any active scope.

    Args:
        var_name: Variable name to inspect.

    Returns:
        ``True`` if ``var_name`` is stateful.
    """
    return self.state.is_stateful(var_name)

  # --- Delegated Resolver Methods (supporting RewriterHost protocol) ---

  def _cst_to_string(self, node: cst.CSTNode) -> str | None:
    """Delegate CST expression flattening to ``self.resolver``.

    Args:
        node: CST node to flatten.

    Returns:
        Dotted string representation or ``None``.
    """
    return self.resolver.cst_to_string(node)

  def _get_qualified_name(self, node: cst.BaseExpression) -> str | None:
    """Delegate alias-resolved FQN lookup to ``self.resolver``.

    Args:
        node: CST expression node.

    Returns:
        Fully qualified name string or ``None``.
    """
    return self.resolver.get_qualified_name(node, cst_to_string_fn=self._cst_to_string)

  def _create_name_node(self, api_path: str) -> cst.Name | cst.Attribute:
    """Delegate CST ``Name``/``Attribute`` construction to ``self.resolver``.

    Args:
        api_path: Dotted API path string.

    Returns:
        Constructed ``cst.Name`` or ``cst.Attribute``.
    """
    return self.resolver.create_name_node(api_path)

  def _create_dotted_name(self, name_str: str) -> cst.Name | cst.Attribute:
    """Delegate dotted CST expression construction to ``self.resolver``.

    Args:
        name_str: Dotted name string.

    Returns:
        Constructed ``cst.Name`` or ``cst.Attribute``.
    """
    return self.resolver.create_dotted_name(name_str)

  def _is_module_alias(self, node: cst.CSTNode) -> bool:
    """Delegate module-alias detection to ``self.resolver``.

    Args:
        node: CST node to inspect.

    Returns:
        ``True`` if ``node`` references a module alias or framework root.
    """
    return self.resolver.is_module_alias(node, cst_to_string_fn=self._cst_to_string)

  def _apply_preamble(self, node: cst.FunctionDef, stmts_code: list[str]) -> cst.FunctionDef:
    """Delegate function preamble statement injection to ``self.resolver``.

    Args:
        node: Target ``cst.FunctionDef`` node.
        stmts_code: List of Python statement strings to inject.

    Returns:
        Updated ``cst.FunctionDef``.
    """
    return self.resolver.apply_preamble(node, stmts_code)

  def _inject_stmts_to_body(
    self,
    node: cst.FunctionDef,
    new_stmts: typing.Sequence[cst.SimpleStatementLine | cst.BaseCompoundStatement],
  ) -> cst.FunctionDef:
    """Delegate statement body insertion to ``self.resolver``.

    Args:
        node: Target ``cst.FunctionDef`` node.
        new_stmts: Statements to insert after any docstring.

    Returns:
        Updated ``cst.FunctionDef``.
    """
    return self.resolver.inject_stmts_to_body(node, new_stmts)

  def _convert_to_indented_block(self, node: cst.FunctionDef) -> cst.FunctionDef:
    """Delegate one-liner suite normalization to ``self.resolver``.

    Args:
        node: ``cst.FunctionDef`` node to normalize.

    Returns:
        Updated ``cst.FunctionDef``.
    """
    return self.resolver.convert_to_indented_block(node)

  def _resolve_typed_mapping(
    self,
    name: str,
    silent: bool = False,
  ) -> tuple[str, OperationDef, FrameworkVariant] | None:
    """Resolve ``name`` into ``(abstract_id, OperationDef, FrameworkVariant)`` via ``self.resolver``.

    Args:
        name: Fully qualified source API name.
        silent: Whether to suppress failure reporting.

    Returns:
        Tuple of ``(abstract_id, OperationDef, FrameworkVariant)`` or ``None``.
    """
    return self.resolver.resolve_typed_mapping(name, silent=silent, report_failure_fn=self._report_failure)

  def _get_mapping(self, name: str, silent: bool = False) -> dict[str, JsonValue] | None:
    """Delegate semantic variant lookup to ``self.resolver``.

    Args:
        name: Fully qualified source API name.
        silent: Whether to suppress failure reporting.

    Returns:
        Target variant mapping dict or ``None``.
    """
    return self.resolver.get_mapping(name, silent=silent, report_failure_fn=self._report_failure)

  def _inject_typed_variant_imports(self, variant: FrameworkVariant) -> None:
    """Delegate typed ``FrameworkVariant`` import preamble injection to ``self.resolver``.

    Args:
        variant: Validated ``FrameworkVariant`` model.
    """
    self.resolver.handle_variant_imports(variant)

  def _handle_variant_imports(self, variant: typing.Mapping[str, RuntimeTensorOrValue]) -> None:
    """Delegate variant ``required_imports`` preamble injection to ``self.resolver``.

    Args:
        variant: Target variant mapping dictionary.
    """
    self.resolver.handle_variant_imports(variant)

  def _is_framework_base(self, name: str) -> bool:
    """Delegate framework module-base detection to ``self.resolver``.

    Args:
        name: Candidate class name.

    Returns:
        ``True`` if ``name`` matches a known framework module base.
    """
    return self.resolver.is_framework_base(name)

  def check_version_constraints(self, min_v: str | None, max_v: str | None) -> str | None:
    """Delegate version constraint checking to ``self.resolver``.

    Args:
        min_v: Optional minimum version string.
        max_v: Optional maximum version string.

    Returns:
        Warning string if violated, else ``None``.
    """
    return self.resolver.check_version_constraints(min_v, max_v)

  def _inject_argument_to_signature(
    self,
    node: cst.FunctionDef,
    arg_name: str,
    annotation: str | None,
  ) -> cst.FunctionDef:
    """Delegate function parameter injection to ``self.resolver``.

    Args:
        node: Target ``cst.FunctionDef``.
        arg_name: Parameter name to inject.
        annotation: Optional type annotation string.

    Returns:
        Updated ``cst.FunctionDef``.
    """
    return self.resolver.inject_argument_to_signature(node, arg_name, annotation)

  # --- CST Visitor & Transformer Hooks ---

  @override
  def leave_Assign(self, original_node: cst.Assign, updated_node: cst.Assign) -> cst.Assign:
    """Delegate ``cst.Assign`` rewriting to ``self.attr_handler``.

    Args:
        original_node: Assign node prior to child traversal.
        updated_node: Assign node after child traversal.

    Returns:
        Transformed or unchanged ``cst.Assign``.
    """
    return self.attr_handler.rewrite_assign(original_node, updated_node)

  @override
  def visit_Attribute(self, node: cst.Attribute) -> bool | None:
    """Record parent ``Attribute.value`` node IDs so standalone attributes are distinguishable.

    Args:
        node: ``cst.Attribute`` node being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    self._parent_attr_value_ids.add(id(node.value))
    return True

  @override
  def leave_Attribute(self, original_node: cst.Attribute, updated_node: cst.Attribute) -> cst.BaseExpression:
    """Delegate ``cst.Attribute`` rewriting to ``self.attr_handler``.

    Args:
        original_node: Attribute node prior to child traversal.
        updated_node: Attribute node after child traversal.

    Returns:
        Transformed ``cst.BaseExpression``.
    """
    self._parent_attr_value_ids.discard(id(original_node.value))
    is_standalone = (
      id(original_node) not in self._active_call_func_ids and id(original_node) not in self._parent_attr_value_ids
    )
    return self.attr_handler.rewrite_attribute(original_node, updated_node, is_standalone=is_standalone)

  @override
  def visit_Call(self, node: cst.Call) -> bool | None:
    """Record ``Call.func`` node IDs so direct call targets defer to ``leave_Call``.

    Args:
        node: ``cst.Call`` node being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    self._active_call_func_ids.add(id(node.func))
    return True

  @override
  def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
    """Delegate ``cst.Call`` rewriting to ``self.call_handler``.

    Args:
        original_node: Call node prior to child traversal.
        updated_node: Call node after child traversal.

    Returns:
        Transformed ``cst.BaseExpression``.
    """
    self._active_call_func_ids.discard(id(original_node.func))
    return self.call_handler.rewrite_call(original_node, updated_node)

  @override
  def leave_Module(self, original_node: cst.Module, updated_node: cst.Module) -> cst.Module:
    """Flush accumulated module-level preamble statements onto ``updated_node``.

    Args:
        original_node: Original ``cst.Module`` prior to traversal.
        updated_node: Transformed ``cst.Module``.

    Returns:
        Updated ``cst.Module`` with deduplicated preamble statements prepended.
    """
    if not self.context.module_preamble:
      return updated_node

    new_stmts: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = []
    seen: set[str] = set()
    for code in self.context.module_preamble:
      if code in seen:
        continue
      seen.add(code)
      try:
        mod = cst.parse_module(code)
        new_stmts.extend(mod.body)
      except cst.ParserSyntaxError:
        pass

    self.context.module_preamble.clear()

    if not new_stmts:
      return updated_node

    return updated_node.with_changes(body=new_stmts + list(updated_node.body))

  def _finalize_statement_diagnostics(
    self,
    original_node: cst.SimpleStatementLine | cst.BaseCompoundStatement,
    updated_node: cst.SimpleStatementLine | cst.BaseCompoundStatement,
    *,
    is_compound: bool,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop the active statement diagnostic frame and wrap in ``EscapeHatch`` if failures occurred.

    Args:
        original_node: Unmodified CST statement prior to child traversal.
        updated_node: Transformed CST statement after child traversal.
        is_compound: Whether the statement is a compound block rather than ``SimpleStatementLine``.

    Returns:
        Marked ``FlattenSentinel`` on error (or simple-statement warning), or ``updated_node`` when clean.
    """
    if is_compound and len(self.context._stmt_diag_stack) <= 1:
      return updated_node
    stmt_errors, stmt_warnings, stmt_hints = self.context.leave_statement_scope_full()
    if stmt_errors:
      unique_errors = list(dict.fromkeys(stmt_errors))
      unique_hints = list(dict.fromkeys(stmt_hints))
      joined_hint = "; ".join(unique_hints) if unique_hints else None
      return EscapeHatch.mark_failure(original_node, "; ".join(unique_errors), hint=joined_hint)

    if stmt_warnings:
      unique_warnings = list(dict.fromkeys(stmt_warnings))
      if is_compound:
        for warn_msg in unique_warnings:
          self.context.emit_diagnostic(warn_msg)
        return updated_node
      return EscapeHatch.mark_failure(updated_node, "; ".join(unique_warnings))

    return updated_node

  @override
  def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
    """Enter class lexical & diagnostic scope and detect `Module` subclasses.

    Args:
        node: ``cst.ClassDef`` being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    self.context.scope_stack.append(set())
    self.context.enter_statement_scope()

    is_module = False
    for base in node.bases:
      name = self._get_qualified_name(base.value)
      if name and self._is_framework_base(name):
        is_module = True
        break

    if not is_module:
      for base in node.bases:
        raw_name = self._cst_to_string(base.value)
        if raw_name and raw_name.split(".")[0] not in self.context.alias_map and self._is_framework_base(raw_name):
          is_module = True
          break

    self.context.push_lexical_env(
      lambda env: dataclasses.replace(
        env,
        in_module_class=is_module,
        enclosing_class_name=node.name.value,
      )
    )
    return True

  @override
  def leave_ClassDef(
    self,
    original_node: cst.ClassDef,
    updated_node: cst.ClassDef,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop class lexical & diagnostic scope symmetrically.

    Args:
        original_node: ``cst.ClassDef`` prior to child traversal.
        updated_node: ``cst.ClassDef`` after child traversal.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.ClassDef``.
    """
    self.context.scope_stack.pop()
    self.context.pop_lexical_env()
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Push function lexical, diagnostic, and ``SignatureContext`` frames.

    Args:
        node: ``cst.FunctionDef`` being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    self.context.scope_stack.append(set())
    self.context.enter_statement_scope()

    existing_args = {param.name.value for param in node.params.params}
    init_names = {"__init__", self.target_traits.init_method_name}
    is_init = node.name.value in init_names
    sig_ctx = SignatureContext(
      existing_args=existing_args,
      is_init=is_init,
      is_module_method=self.context.in_module_class,
    )
    self.context.signature_stack.append(sig_ctx)
    self.context.push_lexical_env(
      lambda env: dataclasses.replace(
        env,
        in_module_class=False,
        signature_ctx=sig_ctx,
      )
    )
    return True

  @override
  def leave_FunctionDef(
    self,
    original_node: cst.FunctionDef,
    updated_node: cst.FunctionDef,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop function scope and apply pending signature argument, preamble, and header escape hatches.

    Args:
        original_node: ``cst.FunctionDef`` prior to child traversal.
        updated_node: ``cst.FunctionDef`` after child traversal.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.FunctionDef``.
    """
    self.context.scope_stack.pop()
    self.context.pop_lexical_env()

    if self.context.signature_stack:
      sig_ctx = self.context.signature_stack.pop()
      for name, annotation in sig_ctx.injected_args:
        updated_node = self._inject_argument_to_signature(updated_node, name, annotation)
      if sig_ctx.preamble_stmts:
        updated_node = self._apply_preamble(updated_node, sig_ctx.preamble_stmts)

    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_If(self, node: cst.If) -> bool | None:
    """Push an isolated compound diagnostic scope on outer ``if`` blocks (delegating ``elif`` to outer ``if``).

    Args:
        node: ``cst.If`` node being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    if isinstance(node.orelse, cst.If):
      self._elif_node_ids.add(id(node.orelse))
    if id(node) not in self._elif_node_ids:
      self.context.enter_statement_scope()
    return True

  @override
  def leave_If(
    self,
    original_node: cst.If,
    updated_node: cst.If,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop outer ``if`` diagnostic scope and wrap via ``EscapeHatch`` on header errors.

    Args:
        original_node: ``cst.If`` prior to child traversal.
        updated_node: ``cst.If`` after child traversal.

    Returns:
        Updated ``cst.If`` or ``EscapeHatch``-wrapped sentinel for outer ``if`` blocks.
    """
    if id(original_node) in self._elif_node_ids:
      self._elif_node_ids.discard(id(original_node))
      return updated_node
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_For(self, node: cst.For) -> bool | None:
    """Push a compound diagnostic scope for ``for`` loop headers.

    Args:
        node: ``cst.For`` node being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    _ = node
    self.context.enter_statement_scope()
    return True

  @override
  def leave_For(
    self,
    original_node: cst.For,
    updated_node: cst.For,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop ``for`` loop diagnostic scope and wrap via ``EscapeHatch`` on header errors.

    Args:
        original_node: ``cst.For`` prior to child traversal.
        updated_node: ``cst.For`` after child traversal.

    Returns:
        Updated ``cst.For`` or ``EscapeHatch``-wrapped sentinel.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_While(self, node: cst.While) -> bool | None:
    """Push a compound diagnostic scope for ``while`` loop headers.

    Args:
        node: ``cst.While`` node being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    _ = node
    self.context.enter_statement_scope()
    return True

  @override
  def leave_While(
    self,
    original_node: cst.While,
    updated_node: cst.While,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop ``while`` loop diagnostic scope and wrap via ``EscapeHatch`` on header errors.

    Args:
        original_node: ``cst.While`` prior to child traversal.
        updated_node: ``cst.While`` after child traversal.

    Returns:
        Updated ``cst.While`` or ``EscapeHatch``-wrapped sentinel.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_With(self, node: cst.With) -> bool | None:
    """Push a compound diagnostic scope for ``with`` context-manager headers.

    Args:
        node: ``cst.With`` node being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    _ = node
    self.context.enter_statement_scope()
    return True

  @override
  def leave_With(
    self,
    original_node: cst.With,
    updated_node: cst.With,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop ``with`` diagnostic scope and wrap via ``EscapeHatch`` on context-manager errors.

    Args:
        original_node: ``cst.With`` prior to child traversal.
        updated_node: ``cst.With`` after child traversal.

    Returns:
        Updated ``cst.With`` or ``EscapeHatch``-wrapped sentinel.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_Try(self, node: cst.Try) -> bool | None:
    """Push a compound diagnostic scope for ``try`` blocks.

    Args:
        node: ``cst.Try`` node being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    _ = node
    self.context.enter_statement_scope()
    return True

  @override
  def leave_Try(
    self,
    original_node: cst.Try,
    updated_node: cst.Try,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop ``try`` diagnostic scope and wrap via ``EscapeHatch`` on handler header errors.

    Args:
        original_node: ``cst.Try`` prior to child traversal.
        updated_node: ``cst.Try`` after child traversal.

    Returns:
        Updated ``cst.Try`` or ``EscapeHatch``-wrapped sentinel.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> bool | None:
    """Push an isolated per-statement diagnostic scope.

    Args:
        node: ``cst.SimpleStatementLine`` being visited.

    Returns:
        ``True`` to traverse child nodes.
    """
    _ = node
    self.context.enter_statement_scope()
    return True

  @override
  def leave_SimpleStatementLine(
    self,
    original_node: cst.SimpleStatementLine,
    updated_node: cst.SimpleStatementLine,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement] | cst.RemovalSentinel:
    """Pop statement diagnostic scope, promote standalone in-place unrolls, and wrap via ``EscapeHatch``.

    Args:
        original_node: ``cst.SimpleStatementLine`` prior to child traversal.
        updated_node: ``cst.SimpleStatementLine`` after child traversal.

    Returns:
        Updated statement or ``EscapeHatch``-marked statement sentinel.
    """
    pending = self.context.hook_context.metadata.pop("_inplace_unroll_target", None)
    if (
      isinstance(pending, dict)
      and len(updated_node.body) == 1
      and isinstance(updated_node.body[0], cst.Expr)
      and updated_node.body[0].value is pending.get("result")
    ):
      recv_expr = pending.get("receiver")
      res_expr = pending.get("result")
      if isinstance(recv_expr, (cst.Name, cst.Attribute, cst.Subscript)) and isinstance(res_expr, cst.BaseExpression):
        updated_node = updated_node.with_changes(
          body=[cst.Assign(targets=[cst.AssignTarget(target=recv_expr)], value=res_expr)]
        )
      else:
        self.context.report_failure(
          "Cannot unroll in-place mutation on non-assignable receiver expression.",
          hint="Bind receiver to a variable first: `tmp = ...; tmp = ...`.",
        )
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=False)

  @override
  def visit_Import(self, node: cst.Import) -> bool | None:
    """Record ``import`` aliases in ``self.context.alias_map``.

    Args:
        node: ``cst.Import`` node being visited.

    Returns:
        ``False`` because import children do not require expression rewriting.
    """
    for alias in node.names:
      full_name = self._cst_to_string(alias.name)
      if not full_name:
        continue

      if alias.asname and isinstance(alias.asname.name, cst.Name):
        self.context.alias_map[alias.asname.name.value] = full_name
      else:
        root = full_name.split(".")[0]
        self.context.alias_map[root] = root
    return False

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> bool | None:
    """Record ``from ... import ...`` aliases in ``self.context.alias_map``.

    Args:
        node: ``cst.ImportFrom`` node being visited.

    Returns:
        ``False`` because import children do not require expression rewriting.
    """
    if node.relative:
      return False

    module_name = self._cst_to_string(node.module) if node.module else ""
    if not module_name or isinstance(node.names, cst.ImportStar):
      return False

    for alias in node.names:
      name_obj = alias.name
      imported_name = name_obj.value if isinstance(name_obj, cst.Name) else name_obj.attr.value
      canonical_source = f"{module_name}.{imported_name}"
      local_name = alias.asname.name.value if alias.asname and isinstance(alias.asname.name, cst.Name) else imported_name
      self.context.alias_map[local_name] = canonical_source

    return False


__all__ = [
  "ApiPass",
  "ApiPassState",
  "ApiTransformer",
  "AttributeRewriteHandler",
  "CallRewriteHandler",
  "MappingResolver",
]
