"""Strict type stubs for `ml_switcheroo_compiler.backends.ast_to_ir` (v0.0.4)."""

import libcst as cst
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import AcyclicSortedPhase, IRGraph, ProvenGraph, Result

class ASTToIRVisitor(cst.CSTVisitor):
  """LibCST visitor lifting Python function/module CST nodes into an `IRGraph`."""

  def __init__(self, parent_scope: dict[str, str] | None = ...) -> None:
    """Initialize an `ASTToIRVisitor` with optional lexical `parent_scope`.

    Args:
        parent_scope: Optional mapping from outer variable names to IR node IDs.
    """

def parse_ast_to_ir(source_code: str) -> IRGraph:
  """Lift Python `source_code` into an `IRGraph` at an imperative boundary.

  Args:
      source_code: Python source string to parse and lift.

  Returns:
      Extracted `IRGraph`.
  """

def parse_ast_to_proven_ir(
  source_code: str,
) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
  """Lift Python `source_code` purely into `Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]`.

  Args:
      source_code: Python source string to parse, lift, and prove acyclic.

  Returns:
      `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(CompilerDomainError)`.
  """

__all__ = [
  "ASTToIRVisitor",
  "parse_ast_to_ir",
  "parse_ast_to_proven_ir",
]
