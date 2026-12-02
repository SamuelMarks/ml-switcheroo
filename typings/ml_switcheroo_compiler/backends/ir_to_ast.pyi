"""Strict type stubs for `ml_switcheroo_compiler.backends.ir_to_ast` (v0.0.4)."""

import libcst as cst
from ml_switcheroo_compiler.backends.typeclasses import CodeEmitterDictionary, GraphInputType
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Result

def emit_ir_to_ast(graph: GraphInputType, target_framework: str) -> cst.Module:
  """Lower `graph` into a target framework `cst.Module` syntax tree.

  Args:
      graph: Input `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.
      target_framework: Target Python ML framework identifier.

  Returns:
      Synthesized `cst.Module`.
  """

def emit_ir_to_class(
  graph: GraphInputType,
  target_framework: str,
  class_name: str = ...,
) -> cst.ClassDef:
  """Lower `graph` into a stateful OOP `cst.ClassDef` in `target_framework`.

  Args:
      graph: Input `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.
      target_framework: Target Python ML framework identifier.
      class_name: Generated class name.

  Returns:
      Synthesized `cst.ClassDef`.
  """

def emit_ir_to_source_result(
  graph: GraphInputType,
  target_framework: str,
  class_name: str | None = ...,
) -> Result[CompilerDomainError, str]:
  """Lower `graph` purely into `Result[CompilerDomainError, str]` source code.

  Args:
      graph: Input `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.
      target_framework: Target Python ML framework identifier.
      class_name: Optional class name when emitting a stateful class definition.

  Returns:
      `Ok(str)` formatted Python code or `Err(CompilerDomainError)`.
  """

def build_cst_code_emitter(
  graph: GraphInputType,
  target_framework: str,
  class_name: str | None = ...,
) -> CodeEmitterDictionary:
  """Construct a `CodeEmitterDictionary` lowering `graph` to `target_framework` Python code.

  Args:
      graph: Input `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.
      target_framework: Target Python ML framework identifier.
      class_name: Optional class name for class-based code emission.

  Returns:
      `CodeEmitterDictionary` witness.
  """

__all__ = [
  "build_cst_code_emitter",
  "emit_ir_to_ast",
  "emit_ir_to_class",
  "emit_ir_to_source_result",
]
