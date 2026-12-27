"""WebAssembly (WAT) Compiler Backend.

This module provides the WasmBackend class, which compiles a LogicalGraph representing
computational steps into its WebAssembly Text (WAT) equivalent.
"""

import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, ProvenGraph
from ml_switcheroo.core.cst.base import Trivia
from ml_switcheroo.core.escape_hatch import DIALECT_COMMENT_SYNTAX, EscapeHatch, EscapeHatchNotice
from ml_switcheroo.core.wasm.cst import (
  WasmArgument,
  WasmOpcode,
  WasmRegister,
  WatFunc,
  WatInstr,
  WatLocal,
  WatModule,
  WatParam,
  WatResult,
)

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

_SCALAR_F32_WAT_OPCODES: typing.Final[dict[str, str]] = {
  "Add": "f32.add",
  "Sub": "f32.sub",
  "Mul": "f32.mul",
  "Div": "f32.div",
  "Abs": "f32.abs",
  "Neg": "f32.neg",
  "Sqrt": "f32.sqrt",
  "Min": "f32.min",
  "Max": "f32.max",
}


class WasmBackend(CompilerBackend):
  """Back-end for generating WebAssembly Text (WAT) from a LogicalGraph.

  This backend converts nodes of a LogicalGraph into corresponding stack-based WAT instructions,
  handling parameters, local variables, and outputs.
  """

  def __init__(self, semantics: "SemanticsManager | None" = None) -> None:
    """Initialize the WebAssembly backend.

    Args:
        semantics: Optional semantic information or rules used during translation of graph nodes.
    """
    self.semantics = semantics

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` into a WAT string.

    This method translates an acyclic, topologically sorted computation graph into
    WebAssembly instructions, structures the inputs as function parameters, maps intermediate
    results to local variables, and produces the final WebAssembly Text (WAT) format.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        The generated WAT code representing the compiled module and functions.
    """
    graph = proven.graph
    module = WatModule()

    # Simple heuristic mapping for this backend
    func_name = graph.name or "main"
    func = WatFunc(name=func_name, export=True)

    # Determine inputs
    inputs = [n for n in proven.ordered_nodes if n.op_type == "Input"]
    for i, _inp in enumerate(inputs):
      func.params.append(WatParam(name=WasmRegister(f"arg{i}"), type_id="f32"))

    # Group incoming edges per target ordered by (target_idx, edge_order)
    incoming_by_target: dict[str, list[tuple[int, int, str]]] = {}
    for edge_idx, edge in enumerate(graph.edges):
      incoming_by_target.setdefault(edge.target, []).append((edge.target_idx, edge_idx, edge.source))

    # Map nodes to instructions
    # Since WASM is stack-based, we map variables to locals
    for node in proven.ordered_nodes:
      op_type = node.op_type
      if op_type in ["Input", "Output"]:
        continue

      # Map common IR nodes to basic WASM instructions
      func.locals.append(WatLocal(name=WasmRegister(node.id), type_id="f32"))

      # Find incoming edges in positional operand order
      incoming = [src for _, _, src in sorted(incoming_by_target.get(node.id, []))]
      for inc in incoming:
        # Map source to param if it's an input
        src_node = graph.nodes.get(inc)
        src_op_type = src_node.op_type if src_node else ""
        if src_node and src_op_type == "Input":
          idx = inputs.index(src_node)
          func.body.append(WatInstr(opcode=WasmOpcode("local.get"), args=[WasmArgument(f"$arg{idx}")]))
        else:
          func.body.append(WatInstr(opcode=WasmOpcode("local.get"), args=[WasmArgument(f"${inc}")]))

      wat_op = _SCALAR_F32_WAT_OPCODES.get(op_type)
      if wat_op is not None:
        func.body.append(WatInstr(opcode=WasmOpcode(wat_op)))
      else:
        notice = EscapeHatchNotice(
          source_construct=f"{op_type} ({node.id})",
          target_dialect="wat",
          reason=f"Operation '{op_type}' has no scalar f32 WAT stack lowering.",
          hint=f"Lower '{op_type}' into scalar f32 arithmetic ops or target 'wasm_simd' tensor kernels.",
        )
        hatch_lines = EscapeHatch.render_dialect_block(notice, DIALECT_COMMENT_SYNTAX["wat"]).splitlines()
        func.body.append(
          WatInstr(
            opcode=WasmOpcode("unreachable"),
            leading_trivia=[Trivia(line) for line in hatch_lines],
          )
        )

      func.body.append(WatInstr(opcode=WasmOpcode("local.set"), args=[WasmArgument(f"${node.id}")]))

    # Output
    outputs = [n for n in graph.nodes.values() if n.op_type == "Output"]
    if outputs:
      func.results.append(WatResult(type_id="f32"))
      out_incoming = [src for _, _, src in sorted(incoming_by_target.get(outputs[0].id, []))]
      if out_incoming:
        func.body.append(WatInstr(opcode=WasmOpcode("local.get"), args=[WasmArgument(f"${out_incoming[0]}")]))

    module.functions.append(func)
    return module.to_text()
