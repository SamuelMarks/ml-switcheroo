"""C++ Compiler Backend consuming ``ProvenGraph[AcyclicSortedPhase]``.

Translates acyclic, topologically sorted ``ProvenGraph[AcyclicSortedPhase]`` instances
into PyTorch C++ extension source modules via ``TorchCppExtensionGenerator`` and ``CppMapper``.
"""

from __future__ import annotations

import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.cpp.cst import (
  BinaryExpression,
  CppNode,
  Expression,
  Identifier,
  MethodCall,
  ReturnStatement,
  TypeIdentifier,
  VariableDeclaration,
)
from ml_switcheroo.core.compiler.backends.cpp.generator import TorchCppExtensionGenerator
from ml_switcheroo.core.compiler.backends.cpp.mapper import CppMapper
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, ProvenGraph

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


class CppBackend(CompilerBackend):
  """Compiler backend emitting C++ PyTorch extension modules from ``ProvenGraph[AcyclicSortedPhase]``.

  Attributes:
      mapper: ``CppMapper`` translating abstract operator types to ``torch::*`` C++ symbols.
  """

  def __init__(self, semantics: "SemanticsManager | None" = None) -> None:
    """Initialize ``CppBackend`` with optional ``SemanticsManager``.

    Args:
        semantics: Optional ``SemanticsManager`` instance.
    """
    super().__init__(semantics=semantics)
    self.mapper: CppMapper = CppMapper()

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` into a C++ extension source file.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Rendered C++ source code string.
    """
    graph = proven.graph
    mod_name = graph.name or "switcheroo_cpp_ext"
    generator = TorchCppExtensionGenerator(module_name=mod_name)

    fn_args: list[dict[str, str]] = []
    body_stmts: list[CppNode] = []
    last_tensor_var: str = "x"

    for node in proven.ordered_nodes:
      srcs = list(node.inputs)
      if node.op_type == "Input":
        fn_args.append({"name": node.id, "type": "torch::Tensor"})
        last_tensor_var = node.id
      elif node.op_type == "Output":
        if srcs:
          last_tensor_var = srcs[0]
      else:
        mapped_op = self.mapper.resolve_op(node.op_type)
        init_expr: Expression
        if mapped_op is not None and len(srcs) == 2:
          init_expr = BinaryExpression(
            left=Identifier(name=srcs[0]),
            operator=mapped_op,
            right=Identifier(name=srcs[1]),
          )
        else:
          clean_op = node.op_type.split(".")[-1].lower()
          init_expr = MethodCall(
            name=f"torch::{clean_op}",
            arguments=[Identifier(name=s) for s in srcs],
          )
        body_stmts.append(
          VariableDeclaration(
            type_id=TypeIdentifier(name="torch::Tensor"),
            name=node.id,
            initializer=init_expr,
          )
        )
        last_tensor_var = node.id

    if not fn_args:
      fn_args.append({"name": "x", "type": "torch::Tensor"})

    body_stmts.append(ReturnStatement(value=Identifier(name=last_tensor_var)))
    fwd_func = generator.generate_forward_function(fn_args, body_stmts)
    return generator.build_module(fwd_func).to_text()


__all__ = ["CppBackend"]
