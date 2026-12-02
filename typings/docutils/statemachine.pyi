"""Strict type stubs for `docutils.statemachine`."""

from collections.abc import Sequence

class StringList:
  """Docutils line-numbered string sequence."""

  def __init__(
    self,
    initlist: Sequence[str] | None = ...,
    source: str | None = ...,
  ) -> None:
    """Initialize `StringList`.

    Args:
        initlist: Optional initial sequence of line strings.
        source: Optional origin path or label string.
    """

__all__ = [
  "StringList",
]
