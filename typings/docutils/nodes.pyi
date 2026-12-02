"""Strict type stubs for `docutils.nodes`."""

class Node:
  """Base Docutils document tree node."""

class raw(Node):
  """Raw pass-through Docutils document tree node."""

  def __init__(self, rawsource: str = ..., text: str = ..., *, format: str = ...) -> None:
    """Initialize a `raw` pass-through node.

    Args:
        rawsource: Unprocessed source markup text.
        text: Raw body payload string.
        format: Output format identifier (for example `'html'`).
    """

__all__ = [
  "Node",
  "raw",
]
