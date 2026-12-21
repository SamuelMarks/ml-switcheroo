"""Strict type stubs for `docutils.parsers.rst`."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from docutils import nodes
from docutils.statemachine import StringList

class RSTStateProtocol(Protocol):
  """Structural protocol for Docutils RST parser state handles."""

class RSTStateMachineProtocol(Protocol):
  """Structural protocol for Docutils RST parser state-machine handles."""

class Directive:
  """Base class for Docutils reStructuredText directives.

  Attributes:
      has_content: Whether the directive accepts body content lines.
      content: Body content lines parsed inside the directive block.
  """

  has_content: bool
  content: StringList

  def __init__(
    self,
    name: str,
    arguments: Sequence[str],
    options: Mapping[str, str | int | bool | None],
    content: StringList,
    lineno: int,
    content_offset: int,
    block_text: str,
    state: RSTStateProtocol,
    state_machine: RSTStateMachineProtocol,
  ) -> None:
    """Initialize a reStructuredText `Directive` instance.

    Args:
        name: Directive type name as used in the document.
        arguments: Positional directive arguments.
        options: Parsed directive option dictionary.
        content: Body content lines as a `StringList`.
        lineno: 1-based source line number of the directive block.
        content_offset: Line offset of the first content line.
        block_text: Raw directive block source string.
        state: Active RST parser state.
        state_machine: Active RST parser state machine.
    """

  def run(self) -> Sequence[nodes.Node]:
    """Execute the directive and emit generated Docutils nodes.

    Returns:
        Sequence of Docutils `Node` instances.
    """

__all__ = [
  "Directive",
  "RSTStateMachineProtocol",
  "RSTStateProtocol",
]
