"""AST to C++ CST Mapper.

Maps standard Python AST nodes and abstract IR operation identifiers to C++ CST
nodes using the ``cpp_operators`` manifest from ``ml_ecosystem_snapshots.compiler_manifests``.
"""

from __future__ import annotations

import ast

from ml_ecosystem_snapshots.compiler_manifests import load_compiler_manifest
from ml_switcheroo_types import Ok

from ml_switcheroo.core.compiler.backends.cpp.cst import BinaryExpression, Expression, Identifier, MethodCall


class ASTToCppMapper:
  """Translate Python AST nodes and abstract IR op names to ``CppNode`` representations.

  Attributes:
      op_map: Mapping of abstract/AST operator names to C++ operator tokens.
  """

  def __init__(self) -> None:
    """Initialize the AST mapper and load operator mappings from ``ml_ecosystem_snapshots``."""
    self.op_map: dict[str, str] = {}
    manifest_res = load_compiler_manifest("cpp_operators")
    if isinstance(manifest_res, Ok):
      self.op_map = {str(k): str(v) for k, v in manifest_res.value.items()}

  def resolve_op(self, op_type: str) -> str | None:
    """Resolve an abstract IR ``op_type`` to its mapped C++ operator token.

    Args:
        op_type: Abstract operation type string (e.g. ``'Add'``, ``'Mul'``, ``'Relu'``).

    Returns:
        Infix operator token if mapped in ``cpp_operators``, normalized ``Mult`` alias, or ``None``.
    """
    normalized = "Mult" if op_type == "Mul" else op_type
    return self.op_map.get(normalized)

  def map_expression(self, node: ast.expr) -> Expression:
    """Map a Python AST expression to a C++ CST ``Expression``.

    Args:
        node: Python AST expression node to map.

    Returns:
        Mapped C++ CST ``Expression`` node.

    Raises:
        ValueError: If the AST node type is not supported.
    """
    if isinstance(node, ast.Name):
      return Identifier(name=node.id)
    if isinstance(node, ast.BinOp):
      left = self.map_expression(node.left)
      right = self.map_expression(node.right)
      op_name = type(node.op).__name__
      op = self.op_map.get(op_name, "+")
      return BinaryExpression(left=left, operator=op, right=right)
    if isinstance(node, ast.Call):
      if isinstance(node.func, ast.Name):
        func_name = node.func.id
      elif isinstance(node.func, ast.Attribute):
        func_name = f"{node.func.value.id}.{node.func.attr}" if isinstance(node.func.value, ast.Name) else node.func.attr
      else:
        func_name = "unknown"
      args = [self.map_expression(arg) for arg in node.args]
      return MethodCall(name=func_name, arguments=args)
    if isinstance(node, ast.Constant):
      return Identifier(name=str(node.value))

    raise ValueError(f"Unsupported AST node: {type(node)}")


CppMapper = ASTToCppMapper
