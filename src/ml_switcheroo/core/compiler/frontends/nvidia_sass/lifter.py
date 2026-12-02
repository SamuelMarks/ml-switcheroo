"""NVIDIA_SASS Lifter (Frontend).

This module provides the logic to "lift" low-level NVIDIA_SASS AST nodes back into a
high-level `LogicalGraph`. It relies on semantic comment markers (e.g. `; BEGIN`)
to reconstruct the control flow and layer definitions.
"""

from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.nvidia_sass.analysis import NvidiaSassAnalyzer
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassInstruction,
  NvidiaSassNode,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
from ml_switcheroo.core.compiler.ir import (
  Err,
  LogicalGraph,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  format_ir_domain_error,
)
from ml_switcheroo.core.compiler.isa.analysis import IsaAnalyzer
from ml_switcheroo.core.compiler.isa.cst import IsaComment, IsaInstruction
from ml_switcheroo.core.compiler.isa.lifter import IsaLifter
from ml_switcheroo.core.compiler.proven_pipeline import lift_schema_valid
from ml_switcheroo.errors import IrDomainFault
from ml_switcheroo.exceptions import FrontendError, MLSwitcherooError


class NvidiaSassLifter(IsaLifter[NvidiaSassNode, NvidiaSassInstruction, NvidiaSassComment]):
  """Reconstruct a LogicalGraph from a sequence of NVIDIA_SASS AST nodes.

  Attributes:
      DEFAULT_GRAPH_NAME: The default graph name (`str`).
      COMMENT_TYPE: The comment type (`type[IsaComment]`).
      INSTRUCTION_TYPE: The instruction type (`type[IsaInstruction]`).
      ANALYZER_CLS: The analyzer cls (`type[IsaAnalyzer]`).
      ORPHAN_PREFIX: The orphan prefix (`str`).
  """

  DEFAULT_GRAPH_NAME: str = "DecompiledModel"
  COMMENT_TYPE: type[IsaComment] = NvidiaSassComment
  INSTRUCTION_TYPE: type[IsaInstruction] = NvidiaSassInstruction
  ANALYZER_CLS: type[IsaAnalyzer] = NvidiaSassAnalyzer
  ORPHAN_PREFIX: str = "asm"

  @override
  def _resolve_orphan_instruction(
    self,
    node: NvidiaSassInstruction,
    instruction_counter: int,
  ) -> tuple[str, str, dict[str, str | int | float]]:
    """Resolve an unenclosed NVIDIA SASS instruction into `(dest_name, kind, metadata)`.

    Args:
        node: The raw NvidiaSassInstruction node.
        instruction_counter: Monotonic counter for unnamed instructions.

    Returns:
        Tuple of `(dest_name, op_kind, metadata_dict)`.
    """
    dest_name = f"inst_{instruction_counter}"
    is_alu = node.opcode.upper() in {"FADD", "FMUL", "IADD3", "FFMA", "MOV"}
    if is_alu and node.operands and isinstance(node.operands[0], NvidiaSassRegister):
      dest_name = node.operands[0].name

    kind = f"asm.{node.opcode}"
    meta: dict[str, str | int | float] = {
      f"arg_{i}": str(op).lstrip(", \t").strip() for i, op in enumerate(node.operands)
    }
    return dest_name, kind, meta


class SassFrontend:
  """Frontend parsing NVIDIA SASS assembly text and lifting into ``ProvenGraph[SchemaValidPhase]``.

  Attributes:
      code: Raw NVIDIA SASS assembly text.
  """

  def __init__(self, code: str) -> None:
    """Initialize ``SassFrontend`` with ``code``.

    Args:
        code: Raw NVIDIA SASS assembly string.
    """
    self.code: str = code

  def parse_to_graph(self) -> LogicalGraph:
    """Parse NVIDIA SASS assembly statements and lift into an unverified ``LogicalGraph``.

    Returns:
        Lifted ``LogicalGraph``.
    """
    parsed = NvidiaSassParser(self.code).parse()
    return NvidiaSassLifter().lift(parsed.statements)

  def lift_to_proven_graph(self) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Parse NVIDIA SASS assembly text and mint a ``ProvenGraph[SchemaValidPhase]``.

    Returns:
        ``Ok(ProvenGraph[SchemaValidPhase])`` on valid assembly and graph schema, or ``Err(FrontendError)``.
    """
    try:
      graph = self.parse_to_graph()
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendError(f"SassFrontend failed to parse/lift SASS source: {exc}"))

    schema_res = lift_schema_valid(graph)
    if isinstance(schema_res, Ok):
      return Ok(schema_res.value)
    return Err(
      FrontendError(
        f"SassFrontend produced invalid graph schema: {format_ir_domain_error(schema_res.error)}",
        domain_error=IrDomainFault(schema_res.error),
      )
    )
