"""Auxiliary Logic Pass.

This module consolidates transformations that are adjacent to the core API logic,
specifically:

 **Decorators**: Rewriting or stripping function decorators (e.g., `@torch.jit.script`).

**Control Flow**: Analyzing and transforming loops (`for`, `while`) to ensure safety
    in functional frameworks (e.g., JAX/XLA compatibility checks).

It merges logic previously found in `decorators.py` and `control_flow.py`.
"""

import dataclasses
import typing

import libcst as cst
from typing_extensions import override

from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.core.hooks import get_hook
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.interface import RewriterPass
from ml_switcheroo.semantics.schema import StructuralTraits


def _is_loop_return(
  node: cst.CSTNode | cst.RemovalSentinel | cst.FlattenSentinel[cst.BaseStatement],
) -> typing.TypeGuard[cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]]:
  """Check if a hook return node is a valid statement or flatten sentinel for a loop.

  Args:
      node: Candidate CST node returned by a loop hook.

  Returns:
      True if ``node`` is a valid statement or flatten sentinel.
  """
  return isinstance(node, (cst.BaseStatement, cst.BaseSmallStatement, cst.FlattenSentinel))


class AuxiliaryPass(RewriterPass):
  """Pas dealing with auxiliary syntax constructs: decorators and control flow."""

  @override
  def transform(self, module: cst.Module, context: RewriterContext) -> cst.Module:
    """Execute the auxiliary transformation logic.

    Args:
        module: The source CST.
        context: Shared state.

    Returns:
        The transformed CST.
    """
    transformer = AuxiliaryTransformer(context)
    return module.visit(transformer)


class AuxiliaryTransformer(cst.CSTTransformer):
  """LibCST Transformer for auxiliary constructs.

  Attributes:
      context: The shared execution context.
  """

  def __init__(self, context: RewriterContext) -> None:
    """Initialize.

    Args:
        context: The execution context.
    """
    self.context = context
    self._cached_traits: StructuralTraits | None = None
    self._elif_node_ids: set[int] = set()

  # --- Properties ---

  def _get_traits(self) -> StructuralTraits:
    """Lazily loads target structural traits.

    Returns:
        The StructuralTraits instance for the target framework.
    """
    if self._cached_traits:
      return self._cached_traits

    from ml_switcheroo.semantics.resolution import query_framework_traits

    fw_traits = query_framework_traits(self.context.semantics, self.context.target_framework)
    self._cached_traits = fw_traits.traits if fw_traits.traits is not None else StructuralTraits()
    return self._cached_traits

  def _get_qualified_name(self, node: cst.BaseExpression) -> str | None:
    """Resolve node to string using context alias map.

    Args:
        node: The CST expression node to resolve.

    Returns:
        The canonical qualified name as a dot-separated string, or None if the
        expression cannot be resolved.
    """
    full_str = self._cst_to_string(node)
    if not full_str:
      return None

    parts = full_str.split(".")
    root = parts[0]

    if root in self.context.alias_map:
      canonical_root = str(self.context.alias_map[root])
      if len(parts) > 1:
        return f"{canonical_root}.{'.'.join(parts[1:])}"
      return canonical_root

    return full_str

  def _cst_to_string(self, node: cst.BaseExpression) -> str | None:
    """Flatten CST to dot-string.

    Args:
        node: The CST expression node to flatten.

    Returns:
        The flattened dot-separated string representation of the node, or None
        if the node type is not supported.
    """
    if isinstance(node, cst.Name):
      return node.value
    if isinstance(node, cst.Attribute):
      base = self._cst_to_string(node.value)
      if base:
        return f"{base}.{node.attr.value}"
    return None

  def _create_dotted_name(self, name_str: str) -> cst.BaseExpression:
    """Create CST node from string.

    Args:
        name_str: A dot-separated name string.

    Returns:
        The constructed CST expression node representing the dotted name.
    """
    parts = name_str.split(".")
    node: cst.Name | cst.Attribute = cst.Name(parts[0])
    for part in parts[1:]:
      node = cst.Attribute(value=node, attr=cst.Name(part))
    return node

  # --- Error Handling ---

  def _report_failure(self, reason: str) -> None:
    """Report error to context.

    Args:
        reason: The error message string describing the failure.
    """
    self.context.current_stmt_errors.append(reason)

  def _report_warning(self, reason: str) -> None:
    """Report warning to context.

    Args:
        reason: The warning message string describing the issue.
    """
    self.context.current_stmt_warnings.append(reason)

  def _finalize_statement_diagnostics(
    self,
    original_node: cst.SimpleStatementLine | cst.BaseCompoundStatement,
    updated_node: cst.SimpleStatementLine | cst.BaseCompoundStatement,
    *,
    is_compound: bool,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop the active statement diagnostic frame and wrap via ``EscapeHatch`` on errors.

    Args:
        original_node: Original CST statement prior to child traversal.
        updated_node: Transformed CST statement after child traversal.
        is_compound: Whether the node is a compound statement rather than ``SimpleStatementLine``.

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
    """Push enclosing class name and statement diagnostic scope onto ``self.context``.

    Args:
        node: The ``cst.ClassDef`` node being visited.

    Returns:
        ``True`` to continue visiting children.
    """
    self.context.enter_statement_scope()
    self.context.push_lexical_env(lambda env: dataclasses.replace(env, enclosing_class_name=node.name.value))
    return True

  @override
  def leave_ClassDef(
    self,
    original_node: cst.ClassDef,
    updated_node: cst.ClassDef,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop enclosing class lexical environment and compound diagnostic scope symmetrically.

    Args:
        original_node: Original ``cst.ClassDef`` node.
        updated_node: Updated ``cst.ClassDef`` node.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.ClassDef``.
    """
    self.context.pop_lexical_env()
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Push compound diagnostic scope for function decorators and signatures.

    Args:
        node: The ``cst.FunctionDef`` node being visited.

    Returns:
        ``True`` to continue visiting children.
    """
    _ = node
    self.context.enter_statement_scope()
    return True

  @override
  def leave_FunctionDef(
    self,
    original_node: cst.FunctionDef,
    updated_node: cst.FunctionDef,
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement]:
    """Pop function diagnostic scope and wrap via ``EscapeHatch`` on decorator/signature errors.

    Args:
        original_node: Original ``cst.FunctionDef`` node.
        updated_node: Updated ``cst.FunctionDef`` node.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.FunctionDef``.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_If(self, node: cst.If) -> bool | None:
    """Push compound diagnostic scope for outer ``if`` blocks (delegating ``elif`` to outer ``if``).

    Args:
        node: ``cst.If`` node being visited.

    Returns:
        ``True`` to continue visiting children.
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
        original_node: Original ``cst.If`` node.
        updated_node: Updated ``cst.If`` node.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.If``.
    """
    if id(original_node) in self._elif_node_ids:
      self._elif_node_ids.discard(id(original_node))
      return updated_node
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_While(self, node: cst.While) -> bool | None:
    """Push compound diagnostic scope for ``while`` blocks.

    Args:
        node: ``cst.While`` node being visited.

    Returns:
        ``True`` to continue visiting children.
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
    """Pop ``while`` diagnostic scope and wrap via ``EscapeHatch`` on header errors.

    Args:
        original_node: Original ``cst.While`` node.
        updated_node: Updated ``cst.While`` node.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.While``.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_With(self, node: cst.With) -> bool | None:
    """Push compound diagnostic scope for ``with`` blocks.

    Args:
        node: ``cst.With`` node being visited.

    Returns:
        ``True`` to continue visiting children.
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
    """Pop ``with`` diagnostic scope and wrap via ``EscapeHatch`` on header errors.

    Args:
        original_node: Original ``cst.With`` node.
        updated_node: Updated ``cst.With`` node.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.With``.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_Try(self, node: cst.Try) -> bool | None:
    """Push compound diagnostic scope for ``try`` blocks.

    Args:
        node: ``cst.Try`` node being visited.

    Returns:
        ``True`` to continue visiting children.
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
    """Pop ``try`` diagnostic scope and wrap via ``EscapeHatch`` on header errors.

    Args:
        original_node: Original ``cst.Try`` node.
        updated_node: Updated ``cst.Try`` node.

    Returns:
        Updated or ``EscapeHatch``-wrapped ``cst.Try``.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)

  @override
  def visit_For(self, node: cst.For) -> bool | None:
    """Push compound diagnostic scope for ``for`` loops.

    Args:
        node: ``cst.For`` node being visited.

    Returns:
        ``True`` to continue visiting children.
    """
    _ = node
    self.context.enter_statement_scope()
    return True

  @override
  def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> bool | None:
    """Push an isolated per-statement diagnostic scope.

    Args:
        node: The SimpleStatementLine node being visited.

    Returns:
        True to continue visiting children.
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
    """Pop statement diagnostic scope and wrap with ``EscapeHatch`` prioritizing errors over warnings.

    Args:
        original_node: The original SimpleStatementLine node.
        updated_node: The updated SimpleStatementLine node.

    Returns:
        The updated node, or an error-marked node if errors/warnings occurred.
    """
    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=False)

  # --- Decorator Logic ---

  @override
  def leave_Decorator(
    self, original_node: cst.Decorator, updated_node: cst.Decorator
  ) -> cst.Decorator | cst.RemovalSentinel:
    """Rewrite decorators.

    Args:
        original_node: The original Decorator node.
        updated_node: The updated Decorator node.

    Returns:
        The renamed decorator, a removal sentinel, or the unchanged node.
    """
    # Extract expression
    expr = original_node.decorator
    func_node = expr.func if isinstance(expr, cst.Call) else expr

    name = self._get_qualified_name(func_node)
    if not name:
      return updated_node

    lookup = self.context.semantics.get_definition(name)
    if not lookup:
      return updated_node

    abs_id, details = lookup
    raw_variants = details.get("variants", {})
    if not isinstance(raw_variants, dict):
      return updated_node
    variants = raw_variants

    tgt_fw = self.context.target_framework
    if tgt_fw in variants:
      target_variant = variants[tgt_fw]
    else:
      target_variant = self.context.semantics.resolve_variant(abs_id, tgt_fw)
      if target_variant is None:
        return updated_node

    # Case: Removal
    if target_variant is None:
      return cst.RemoveFromParent()

    # Case: Rename
    target_api = target_variant.get("api") if isinstance(target_variant, dict) else None
    if isinstance(target_api, str) and target_api:
      new_name_node = self._create_dotted_name(target_api)
      current_expr = updated_node.decorator

      new_expr: cst.BaseExpression
      new_expr = current_expr.with_changes(func=new_name_node) if isinstance(current_expr, cst.Call) else new_name_node

      return updated_node.with_changes(decorator=new_expr)

    return updated_node

  # --- Control Flow Logic ---

  @override
  def leave_For(
    self, original_node: cst.For, updated_node: cst.For
  ) -> cst.BaseStatement | cst.FlattenSentinel[cst.BaseStatement] | cst.RemovalSentinel:
    """Process 'for' loops for safety checks, unrolling, and scoped header diagnostics.

    Args:
        original_node: The original For loop node.
        updated_node: The updated For loop node.

    Returns:
        The transformed loop node, unrolled statement list, or an EscapeHatch block on error.
    """
    # 1. Attempt Static Unroll (Optimization Hook)
    static_hook = get_hook("transform_for_loop_static")
    if static_hook:
      try:
        new_node = static_hook(updated_node, self.context.hook_context)
        if new_node is not updated_node and _is_loop_return(new_node):
          self.context.leave_statement_scope_full()
          return new_node
      except (cst.CSTValidationError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError) as e:
        import traceback

        traceback.print_exc()
        self._report_warning(f"Static loop unrolling failed: {e!s}")

    # 2. General Safety Check Hook
    hook = get_hook("transform_for_loop")
    if hook:
      try:
        new_node = hook(updated_node, self.context.hook_context)
        if new_node is not updated_node and _is_loop_return(new_node):
          self.context.leave_statement_scope_full()
          return new_node
      except (cst.CSTValidationError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError) as e:
        self._report_failure(f"Loop transformation failed: {e!s}")
        self.context.leave_statement_scope_full()
        failed: cst.CSTNode | cst.RemovalSentinel | cst.FlattenSentinel[cst.BaseStatement] = EscapeHatch.mark_failure(
          original_node,
          f"Loop transformation failed: {e!s}",
        )
        if isinstance(failed, (cst.BaseStatement, cst.FlattenSentinel)):
          return failed
        return updated_node

    return self._finalize_statement_diagnostics(original_node, updated_node, is_compound=True)
