"""MLIR Compiler Backend."""

import typing

from ml_switcheroo_ir import AttributeValue
from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.mlir_printer import MlirPrinter
from ml_switcheroo.core.compiler.backends.python_strategies.init import _INTERNAL_TRIVIA_KEYS
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, LogicalGraph, ProvenGraph, project_json_attributes
from ml_switcheroo.core.cst.base import Trivia
from ml_switcheroo.core.mlir.cst import AttributeNode, BlockNode, ModuleNode, OperationNode, TypeNode, ValueNode
from ml_switcheroo.core.mlir.types import format_mlir_tensor_type

if typing.TYPE_CHECKING:
  from ml_ecosystem_snapshots.grounding.models import GroundingReport

  from ml_switcheroo.semantics.manager import SemanticsManager


def extract_mlir_node_trivia(node_attrs: typing.Mapping[str, AttributeValue]) -> list[Trivia]:
  """Convert ``leading_trivia``, ``trailing_trivia``, and ``runtime_comment`` into MLIR ``Trivia`` nodes.

  Args:
      node_attrs: ``LogicalNode.attributes`` mapping.

  Returns:
      List of ``Trivia`` items formatted as ``// ...``.
  """
  out: list[Trivia] = []
  for key in ("leading_trivia", "trailing_trivia", "runtime_comment"):
    raw = node_attrs.get(key)
    lines = (
      [s.strip() for s in raw.splitlines() if s.strip()]
      if isinstance(raw, str)
      else ([str(item).strip() for item in raw if str(item).strip()] if isinstance(raw, list) else [])
    )
    for line in lines:
      clean = line.lstrip("#;/ ").strip()
      out.append(Trivia(f"// {clean}"))
      out.append(Trivia("\n"))
  return out


class MlirBackend(CompilerBackend):
  """Back-end for generating MLIR text from a LogicalGraph.

  This implementation constructs an MLIR CST (Concrete Syntax Tree)
  mapping each logical node to an `sw.op` operation, and then prints it.
  """

  def __init__(self, semantics: "SemanticsManager | None" = None) -> None:
    """Initialize the MLIR backend.

    Args:
        semantics: Optional semantics manager to configure generation behaviors.
    """
    self.semantics = semantics

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` into an MLIR string representation.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        str: Generated MLIR code.
    """
    incoming_by_target: dict[str, list[tuple[int, int, str]]] = {}
    for edge_idx, edge in enumerate(proven.graph.edges):
      incoming_by_target.setdefault(edge.target, []).append((edge.target_idx, edge_idx, edge.source))

    operations: list[OperationNode] = []

    for node in proven.ordered_nodes:
      op_type = node.op_type
      node_attrs = node.attributes
      shape_meta = node.shape_metadata
      dtype_str = str(node.dtype or "float32")
      res_type_body = (
        format_mlir_tensor_type(shape_meta, dtype_str) if isinstance(shape_meta, tuple) and shape_meta else "!sw.unknown"
      )
      leading_triv = extract_mlir_node_trivia(node_attrs)
      incoming_srcs = [src for _, _, src in sorted(incoming_by_target.get(node.id, []))]
      incoming_vals = [ValueNode(name=f"%{src}") for src in incoming_srcs]

      if op_type == "Input":
        val = node_attrs.get("value", "1")
        if str(val).isdigit() and not (isinstance(shape_meta, tuple) and shape_meta):
          op = OperationNode(
            name='"sw.constant"',
            results=[ValueNode(name=f"%{node.id}")],
            attributes=[AttributeNode(name="value", value=str(val))],
            result_types=[TypeNode(body="i32")],
            leading_trivia=leading_triv,
          )
        else:
          op = OperationNode(
            name='"sw.op"',
            results=[ValueNode(name=f"%{node.id}")],
            attributes=[AttributeNode(name="type", value='"Input"')],
            result_types=[TypeNode(body=res_type_body)],
            leading_trivia=leading_triv,
          )
      elif op_type == "Output":
        ret_sig = f"({', '.join(['!sw.unknown'] * len(incoming_vals))}) -> ()" if incoming_vals else "()"
        op = OperationNode(
          name='"sw.return"',
          operands=incoming_vals,
          result_types=[TypeNode(body=ret_sig)],
          leading_trivia=leading_triv,
        )
      else:
        attrs = [AttributeNode(name="type", value=f'"{op_type}"')]
        for k, v in node_attrs.items():
          if k in _INTERNAL_TRIVIA_KEYS:
            continue
          val_str = v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
          attrs.append(AttributeNode(name=k, value=f'"{val_str}"'))

        op_sig = (
          f"({', '.join(['!sw.unknown'] * len(incoming_vals))}) -> {res_type_body}" if incoming_vals else res_type_body
        )
        op = OperationNode(
          name='"sw.op"',
          results=[ValueNode(name=f"%{node.id}")],
          operands=incoming_vals,
          attributes=attrs,
          result_types=[TypeNode(body=op_sig)],
          leading_trivia=leading_triv,
        )
      operations.append(op)

    module = ModuleNode(body=BlockNode(label="", operations=operations))
    printer = MlirPrinter()
    return printer.emit(module)

  def validate_op(
    self,
    op_name: str,
    operand_count: int = 0,
    attributes: dict[str, AttributeValue] | None = None,
  ) -> "GroundingReport | None":
    """Validate an MLIR operation against grounded dialect specifications.

    Args:
        op_name: The MLIR operation name (e.g. 'func.func', 'arith.addi').
        operand_count: Number of input operands.
        attributes: Operation attributes dictionary.

    Returns:
        Optional[GroundingReport]: A GroundingReport if ml_ecosystem_snapshots is available, or None.
    """
    from ml_ecosystem_snapshots.grounding.compiler import validate_mlir_op

    try:
      if "." in op_name:
        dialect, name = op_name.split(".", 1)
      else:
        dialect, name = "builtin", op_name
      report: "GroundingReport" = validate_mlir_op(
        dialect=dialect,
        op_name=name,
        operand_count=operand_count,
        attributes=project_json_attributes(attributes),
      )
      return report
    except (OSError, SyntaxError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
      return None


def build_mlir_module_graph_iso(
  semantics: "SemanticsManager | None" = None,
) -> "CheckedIso[ModuleNode, LogicalGraph]":
  """Construct a ``CheckedIso[ModuleNode, LogicalGraph]`` between MLIR CST modules and ``LogicalGraph``.

  Args:
      semantics: Optional ``SemanticsManager`` catalog.

  Returns:
      ``CheckedIso[ModuleNode, LogicalGraph]`` witness.
  """
  from ml_switcheroo_compiler.contracts.iso import CheckedIso
  from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerDomainError, FrontendLiftFault
  from ml_switcheroo_ir import Err, Ok, Result

  def _to_graph(mod: ModuleNode) -> Result[CompilerDomainError, LogicalGraph]:
    """Lift an MLIR ``ModuleNode`` into a canonical ``LogicalGraph``.

    Args:
        mod: Parsed MLIR ``ModuleNode``.

    Returns:
        ``Ok(LogicalGraph)`` or ``Err(FrontendLiftFault)``.
    """
    from ml_switcheroo.core.compiler.frontends.python import PythonFrontend
    from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph
    from ml_switcheroo.core.mlir.generator import MlirToPythonGenerator
    from ml_switcheroo.exceptions import MLSwitcherooError

    try:
      py_mod = MlirToPythonGenerator().generate(mod)
      return Ok(canonicalize_compiler_graph(PythonFrontend(py_mod.code).parse_to_graph()))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendLiftFault(source_span=None, node_type="ModuleNode", reason=str(exc)))

  def _from_graph(graph: LogicalGraph) -> Result[CompilerDomainError, ModuleNode]:
    """Emit MLIR text from ``graph`` and parse into a ``ModuleNode``.

    Args:
        graph: Source ``LogicalGraph``.

    Returns:
        ``Ok(ModuleNode)`` or ``Err(BackendEmitFault)``.
    """
    from ml_switcheroo.core.mlir.parser import MlirParser
    from ml_switcheroo.exceptions import MLSwitcherooError

    try:
      mlir_src = MlirBackend(semantics=semantics).compile(graph)
      return Ok(MlirParser(mlir_src).parse())
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(BackendEmitFault(backend=MlirBackend.__name__, node_id=None, op_type=None, reason=str(exc)))

  return CheckedIso(to_target=_to_graph, from_target=_from_graph)


if typing.TYPE_CHECKING:
  from ml_switcheroo_compiler.contracts.iso import CheckedIso

MLIR_MODULE_GRAPH_ISO = build_mlir_module_graph_iso()
