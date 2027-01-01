"""Type stubs for `tomli` (Python <3.11 TOML parser fallback)."""

import typing

from pydantic import JsonValue

class TOMLDecodeError(ValueError):
  """Exception raised when parsing invalid TOML input."""

def load(fp: typing.BinaryIO) -> dict[str, JsonValue]:
  """Parse TOML from a binary stream into a dictionary.

  Args:
      fp: Binary input stream positioned at UTF-8 TOML text.

  Returns:
      Parsed TOML mapping.
  """

def loads(s: str) -> dict[str, JsonValue]:
  """Parse TOML from a UTF-8 string into a dictionary.

  Args:
      s: Raw TOML document string.

  Returns:
      Parsed TOML mapping.
  """
