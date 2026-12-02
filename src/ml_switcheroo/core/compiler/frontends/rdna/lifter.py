"""RDNA Lifter (Frontend).

This module provides the logic to "lift" low-level RDNA AST nodes back into a
high-level `LogicalGraph`. It relies on semantic comment markers (e.g. `; BEGIN`)
emitted during compilation to reconstruct the control flow and layer definitions.
"""

from ml_switcheroo.core.compiler.frontends.rdna.analysis import RdnaAnalyzer
from ml_switcheroo.core.compiler.frontends.rdna.cst import RdnaComment, RdnaInstruction, RdnaNode
from ml_switcheroo.core.compiler.frontends.rdna.parser import RdnaParser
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


class RdnaLifter(IsaLifter[RdnaNode, RdnaInstruction, RdnaComment]):
  """Reconstruct a LogicalGraph from a sequence of RDNA AST nodes.

  Attributes:
      DEFAULT_GRAPH_NAME: The default graph name (`str`).
      COMMENT_TYPE: The comment type (`type[IsaComment]`).
      INSTRUCTION_TYPE: The instruction type (`type[IsaInstruction]`).
      ANALYZER_CLS: The analyzer cls (`type[IsaAnalyzer]`).
      ORPHAN_PREFIX: The orphan prefix (`str`).
  """

  DEFAULT_GRAPH_NAME: str = "DecompiledNet"
  COMMENT_TYPE: type[IsaComment] = RdnaComment
  INSTRUCTION_TYPE: type[IsaInstruction] = RdnaInstruction
  ANALYZER_CLS: type[IsaAnalyzer] = RdnaAnalyzer
  ORPHAN_PREFIX: str = "rdna"


class RdnaFrontend:
  """Frontend parsing AMD RDNA assembly text and lifting into ``ProvenGraph[SchemaValidPhase]``.

  Attributes:
      code: Raw RDNA assembly text.
  """

  def __init__(self, code: str) -> None:
    """Initialize ``RdnaFrontend`` with ``code``.

    Args:
        code: Raw RDNA assembly string.
    """
    self.code: str = code

  def parse_to_graph(self) -> LogicalGraph:
    """Parse RDNA assembly statements and lift into an unverified ``LogicalGraph``.

    Returns:
        Lifted ``LogicalGraph``.
    """
    parsed = RdnaParser(self.code).parse()
    return RdnaLifter().lift(parsed.statements)

  def lift_to_proven_graph(self) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Parse RDNA assembly text and mint a ``ProvenGraph[SchemaValidPhase]``.

    Returns:
        ``Ok(ProvenGraph[SchemaValidPhase])`` on valid assembly and graph schema, or ``Err(FrontendError)``.
    """
    try:
      graph = self.parse_to_graph()
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendError(f"RdnaFrontend failed to parse/lift RDNA source: {exc}"))

    schema_res = lift_schema_valid(graph)
    if isinstance(schema_res, Ok):
      return Ok(schema_res.value)
    return Err(
      FrontendError(
        f"RdnaFrontend produced invalid graph schema: {format_ir_domain_error(schema_res.error)}",
        domain_error=IrDomainFault(schema_res.error),
      )
    )
