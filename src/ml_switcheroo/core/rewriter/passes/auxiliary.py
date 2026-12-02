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

  @override
  def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
    """Push enclosing class name onto `self.context`'s lexical environment stack.

    Args:
        node: The `cst.ClassDef` node being visited.

    Returns:
        `True` to continue visiting children.
    """
    self.context.push_lexical_env(lambda env: dataclasses.replace(env, enclosing_class_name=node.name.value))
    return True

  @override
  def leave_ClassDef(self, original_node: cst.ClassDef, updated_node: cst.ClassDef) -> cst.ClassDef:
    """Pop enclosing class lexical environment symmetrically.

    Args:
        original_node: Original `cst.ClassDef` node.
        updated_node: Updated `cst.ClassDef` node.

    Returns:
        Unchanged `updated_node`.
    """
    _ = original_node
    self.context.pop_lexical_env()
    return updated_node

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
    """Pop statement diagnostic scope and wrap with `EscapeHatch` if warnings or errors occurred.

    Args:
        original_node: The original SimpleStatementLine node.
        updated_node: The updated SimpleStatementLine node.

    Returns:
        The updated node, or an error-marked node if warnings/errors occurred.
    """
    stmt_errors, stmt_warnings = self.context.leave_statement_scope()
    if stmt_warnings:
      unique = list(dict.fromkeys(stmt_warnings))
      msg = "; ".join(unique)
      return EscapeHatch.mark_failure(updated_node, msg)

    if stmt_errors:
      unique = list(dict.fromkeys(stmt_errors))
      msg = "; ".join(unique)
      return EscapeHatch.mark_failure(original_node, msg)

    return updated_node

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

    _, details = lookup
    raw_variants = details.get("variants", {})
    if not isinstance(raw_variants, dict):
      return updated_node
    variants = raw_variants

    if self.context.target_framework not in variants:
      return updated_node

    target_variant = variants[self.context.target_framework]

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
    """Process 'for' loops for safety checks and unrolling.

    Args:
        original_node: The original For loop node.
        updated_node: The updated For loop node.

    Returns:
        The transformed loop node, unrolled statement list, or the original node in case of errors.
    """
    # 1. Attempt Static Unroll (Optimization Hook)
    static_hook = get_hook("transform_for_loop_static")
    if static_hook:
      try:
        new_node = static_hook(updated_node, self.context.hook_context)
        if new_node is not updated_node and _is_loop_return(new_node):
          return new_node
      except (cst.CSTValidationError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError) as e:
        import traceback

        traceback.print_exc()
        self._report_warning(f"Static loop unrolling failed: {e!s}")

    # -  General Safety Check Hook
    hook = get_hook("transform_for_loop")
    if hook:
      try:
        new_node = hook(updated_node, self.context.hook_context)
        if new_node is not updated_node and _is_loop_return(new_node):
          return new_node
      except (cst.CSTValidationError, ValueError, TypeError, KeyError, IndexError, AttributeError, RuntimeError) as e:
        self._report_failure(f"Loop transformation failed: {e!s}")
        # Since Compound statements aren't handled by leave_SimpleStatementLine error logic,
        # we must wrap manually here.
        failed = EscapeHatch.mark_failure(original_node, f"Loop transformation failed: {e!s}")
        if isinstance(failed, (cst.BaseStatement, cst.FlattenSentinel)):
          return failed

    return updated_node
