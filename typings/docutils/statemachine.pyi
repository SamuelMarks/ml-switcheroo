"""Strict type stubs for `docutils.statemachine`."""

from collections.abc import Iterator, Sequence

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

  def __iter__(self) -> Iterator[str]:
    """Iterate over line strings in this `StringList`.

    Returns:
        Iterator yielding each line string.
    """

  def __len__(self) -> int:
    """Return the number of lines in this `StringList`.

    Returns:
        Line count.
    """

__all__ = [
  "StringList",
]
