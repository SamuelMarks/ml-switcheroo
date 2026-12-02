"""Python Frontend.

Wraps the LibCST parser and GraphExtractor to provide a standard interface
for ingesting Python code into the Logical Graph IR.
"""

import libcst as cst

from ml_switcheroo.core.compiler.ir import (
  Err,
  LogicalGraph,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  format_ir_domain_error,
)
from ml_switcheroo.core.compiler.proven_pipeline import lift_schema_valid
from ml_switcheroo.core.graph import GraphExtractor
from ml_switcheroo.errors import IrDomainFault
from ml_switcheroo.exceptions import FrontendError, GraphExtractionError, SyntaxParseError


class PythonFrontend:
  """Ingest Python source code into a LogicalGraph or ProvenGraph[SchemaValidPhase].

  This class acts as the frontend interface for converting Python source code
  into a Logical Graph intermediate representation (IR) by utilizing a LibCST
  parser and a custom GraphExtractor visitor.
  """

  def __init__(self, code: str) -> None:
    """Initialize the PythonFrontend with the target source code.

    Args:
        code: The Python source code string to be parsed and analyzed.
    """
    self.code = code

  def parse_to_graph(self) -> LogicalGraph:
    """Parse the Python source code and extracts the computation graph.

    This method parses the stored Python code into a concrete syntax tree (CST)
    and uses the GraphExtractor to visit the tree nodes, building up the
    LogicalGraph. In case of syntax or parsing errors (e.g., empty code),
    it safely falls back and returns an empty LogicalGraph.

    Returns:
        LogicalGraph: A LogicalGraph representing the extracted computation graph structure.
    """
    try:
      tree = cst.parse_module(self.code)
    except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, SyntaxParseError, GraphExtractionError):
      # Fallback (e.g. empty code) -> Empty Graph
      return LogicalGraph()

    extractor = GraphExtractor()
    tree.visit(extractor)
    return extractor.graph

  def lift_to_proven_graph(self) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Parse Python source code and lift into a ``ProvenGraph[SchemaValidPhase]``.

    Returns:
        ``Ok(ProvenGraph[SchemaValidPhase])`` on valid Python syntax and schema, or ``Err(FrontendError)``.
    """
    if not self.code.strip():
      return Ok(ProvenGraph.mint(LogicalGraph(), ordered_nodes=()))

    try:
      tree = cst.parse_module(self.code)
      extractor = GraphExtractor()
      tree.visit(extractor)
    except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, SyntaxParseError, GraphExtractionError) as exc:
      return Err(FrontendError(f"PythonFrontend failed to parse source: {exc}"))

    schema_res = lift_schema_valid(extractor.graph)
    if isinstance(schema_res, Ok):
      return Ok(schema_res.value)
    return Err(
      FrontendError(
        f"PythonFrontend produced invalid graph schema: {format_ir_domain_error(schema_res.error)}",
        domain_error=IrDomainFault(schema_res.error),
      )
    )
