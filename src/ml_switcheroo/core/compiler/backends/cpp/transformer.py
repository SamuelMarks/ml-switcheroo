"""C++ CST Transformer.

Provides a visitor pattern for traversing and mutating C++ CST nodes.
"""

import typing

from ml_switcheroo.core.compiler.backends.cpp.cst import (
  BinaryExpression,
  BlockStatement,
  CppModule,
  CppNode,
  Expression,
  FunctionArgument,
  FunctionDefinition,
  Identifier,
  IncludeDirective,
  MethodCall,
  PyBindDef,
  PyBindModule,
  ReturnStatement,
  TypeIdentifier,
  VariableDeclaration,
)
from ml_switcheroo.exceptions import DialectLoweringError

NodeSubT = typing.TypeVar("NodeSubT", bound=CppNode)


class CppCSTTransformer:
  """Base visitor/transformer for CppNode trees."""

  def visit(self, node: CppNode) -> CppNode:
    """Visit a node and dispatch to the corresponding ``visit_*`` method.

    Args:
        node (CppNode): The concrete syntax tree node to visit.

    Returns:
        CppNode: The visited/transformed concrete syntax tree node.

    """
    if isinstance(node, CppModule):
      return self.visit_CppModule(node)
    if isinstance(node, FunctionDefinition):
      return self.visit_FunctionDefinition(node)
    if isinstance(node, VariableDeclaration):
      return self.visit_VariableDeclaration(node)
    if isinstance(node, ReturnStatement):
      return self.visit_ReturnStatement(node)
    if isinstance(node, BinaryExpression):
      return self.visit_BinaryExpression(node)
    if isinstance(node, MethodCall):
      return self.visit_MethodCall(node)
    if isinstance(node, Identifier):
      return self.visit_Identifier(node)
    if isinstance(node, TypeIdentifier):
      return self.visit_TypeIdentifier(node)
    return self.generic_visit(node)

  def _visit_typed(self, node: CppNode, expected_cls: type[NodeSubT]) -> NodeSubT:
    """Visit a child node and verify its returned CppNode subtype.

    Args:
        node: Child CppNode to visit.
        expected_cls: Expected CppNode subclass of the transformed child.

    Returns:
        Transformed child node narrowed to ``expected_cls``.

    Raises:
        DialectLoweringError: If the transformed node is not an instance of ``expected_cls``.
    """
    res = self.visit(node)
    if not isinstance(res, expected_cls):
      raise DialectLoweringError(f"Expected {expected_cls.__name__}, got {type(res).__name__}.")
    return res

  def _visit_compound_or_call(self, node: CppNode) -> CppNode:
    """Traverse expression, call, block, and pybind child nodes.

    Args:
        node: Candidate ``CppNode`` child container.

    Returns:
        Transformed or original ``CppNode`` instance.
    """
    if isinstance(node, BinaryExpression):
      new_left = self._visit_typed(node.left, Expression)
      new_right = self._visit_typed(node.right, Expression)
      if new_left is node.left and new_right is node.right:
        return node
      return node.model_copy(update={"left": new_left, "right": new_right})
    if isinstance(node, MethodCall):
      new_expr_args = [self._visit_typed(arg, Expression) for arg in node.arguments]
      if all(a is b for a, b in zip(new_expr_args, node.arguments, strict=True)):
        return node
      return node.model_copy(update={"arguments": new_expr_args})
    if isinstance(node, BlockStatement):
      new_stmts = [self.visit(stmt) for stmt in node.statements]
      if all(a is b for a, b in zip(new_stmts, node.statements, strict=True)):
        return node
      return node.model_copy(update={"statements": new_stmts})
    if isinstance(node, PyBindModule):
      new_defs = [self._visit_typed(d, PyBindDef) for d in node.defs]
      if all(a is b for a, b in zip(new_defs, node.defs, strict=True)):
        return node
      return node.model_copy(update={"defs": new_defs})
    return node

  def generic_visit(self, node: CppNode) -> CppNode:
    """Fallback visitor that traverses children.

    Args:
        node (CppNode): The concrete syntax tree node whose children will be visited.

    Returns:
        CppNode: The visited/transformed node after child traversal.

    """
    if isinstance(node, CppModule):
      new_includes = [self._visit_typed(inc, IncludeDirective) for inc in node.includes]
      new_body = [self.visit(stmt) for stmt in node.body]
      if all(a is b for a, b in zip(new_includes, node.includes, strict=True)) and all(
        a is b for a, b in zip(new_body, node.body, strict=True)
      ):
        return node
      return node.model_copy(update={"includes": new_includes, "body": new_body})
    if isinstance(node, FunctionDefinition):
      new_ret = self._visit_typed(node.return_type, TypeIdentifier)
      new_args = [self._visit_typed(arg, FunctionArgument) for arg in node.arguments]
      new_body = [self.visit(stmt) for stmt in node.body]
      if (
        new_ret is node.return_type
        and all(a is b for a, b in zip(new_args, node.arguments, strict=True))
        and all(a is b for a, b in zip(new_body, node.body, strict=True))
      ):
        return node
      return node.model_copy(update={"return_type": new_ret, "arguments": new_args, "body": new_body})
    if isinstance(node, FunctionArgument):
      new_type = self._visit_typed(node.type_id, TypeIdentifier)
      return node if new_type is node.type_id else node.model_copy(update={"type_id": new_type})
    if isinstance(node, VariableDeclaration):
      new_type = self._visit_typed(node.type_id, TypeIdentifier)
      new_init = (
        self._visit_typed(node.initializer, Expression) if isinstance(node.initializer, CppNode) else node.initializer
      )
      if new_type is node.type_id and new_init is node.initializer:
        return node
      return node.model_copy(update={"type_id": new_type, "initializer": new_init})
    if isinstance(node, ReturnStatement):
      if node.value:
        new_val = self._visit_typed(node.value, Expression)
        return node if new_val is node.value else node.model_copy(update={"value": new_val})
      return node
    return self._visit_compound_or_call(node)

  def visit_CppModule(self, node: CppModule) -> CppNode:
    """Visit a CppModule node.

    Args:
        node (CppModule): The CppModule node to visit.

    Returns:
        CppNode: The visited/transformed CppModule node.

    """
    return self.generic_visit(node)

  def visit_FunctionDefinition(self, node: FunctionDefinition) -> CppNode:
    """Visit a FunctionDefinition node.

    Args:
        node (FunctionDefinition): The FunctionDefinition node to visit.

    Returns:
        CppNode: The visited/transformed FunctionDefinition node.

    """
    return self.generic_visit(node)

  def visit_VariableDeclaration(self, node: VariableDeclaration) -> CppNode:
    """Visit a VariableDeclaration node.

    Args:
        node (VariableDeclaration): The VariableDeclaration node to visit.

    Returns:
        CppNode: The visited/transformed VariableDeclaration node.

    """
    return self.generic_visit(node)

  def visit_ReturnStatement(self, node: ReturnStatement) -> CppNode:
    """Visit a ReturnStatement node.

    Args:
        node (ReturnStatement): The ReturnStatement node to visit.

    Returns:
        CppNode: The visited/transformed ReturnStatement node.

    """
    return self.generic_visit(node)

  def visit_BinaryExpression(self, node: BinaryExpression) -> CppNode:
    """Visit a BinaryExpression node.

    Args:
        node (BinaryExpression): The BinaryExpression node to visit.

    Returns:
        CppNode: The visited/transformed BinaryExpression node.

    """
    return self.generic_visit(node)

  def visit_MethodCall(self, node: MethodCall) -> CppNode:
    """Visit a MethodCall node.

    Args:
        node (MethodCall): The MethodCall node to visit.

    Returns:
        CppNode: The visited/transformed MethodCall node.

    """
    return self.generic_visit(node)

  def visit_Identifier(self, node: Identifier) -> CppNode:
    """Visit an Identifier node.

    Args:
        node (Identifier): The Identifier node to visit.

    Returns:
        CppNode: The same Identifier node (leaf node).

    """
    return node

  def visit_TypeIdentifier(self, node: TypeIdentifier) -> CppNode:
    """Visit a TypeIdentifier node.

    Args:
        node (TypeIdentifier): The TypeIdentifier node to visit.

    Returns:
        CppNode: The same TypeIdentifier node (leaf node).

    """
    return node
