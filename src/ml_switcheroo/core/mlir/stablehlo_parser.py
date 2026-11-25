"""StableHLO Parser module.

This module provides the StableHloParser, which parses StableHLO textual representation.
It leverages the existing MlirParser infrastructure to produce an MLIR CST.
"""

from ml_switcheroo_ir import ProvenGraph, Result, SchemaValidPhase

from ml_switcheroo.core.mlir.cst import ModuleNode
from ml_switcheroo.core.mlir.parser import MlirParser
from ml_switcheroo.exceptions import FrontendError


class StableHloParser:
  """Parse StableHLO textual representation."""

  def __init__(self, text: str) -> None:
    """Initialize the StableHLO parser.

    Args:
        text (str): The StableHLO source code to parse.
    """
    self.parser = MlirParser(text)

  def parse(self) -> ModuleNode:
    """Parse the text into an MLIR CST ModuleNode.

    Returns:
        ModuleNode: The root node of the parsed CST.
    """
    return self.parser.parse()

  def lift_to_proven_graph(self) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Parse StableHLO text and mint a ``ProvenGraph[SchemaValidPhase]``.

    Returns:
        ``Ok(ProvenGraph[SchemaValidPhase])`` on valid StableHLO text and schema, or ``Err(FrontendError)``.
    """
    return self.parser.lift_to_proven_graph()
