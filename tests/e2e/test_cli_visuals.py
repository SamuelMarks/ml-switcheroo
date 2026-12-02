"""Test suite for the Cli Visuals module."""

import pathlib
from unittest.mock import patch

from pydantic import JsonValue
from rich.console import Console
from typing_extensions import override

from ml_switcheroo.cli.matrix import CompatibilityMatrix
from ml_switcheroo.semantics.manager import SemanticsManager
from tests.conftest import SnapshotAssert


class StableMockSemantics(SemanticsManager):
  """Test double `StableMockSemantics` used in CLI visuals tests."""

  @override
  def get_known_apis(self) -> dict[str, dict[str, JsonValue]]:
    """Mock implementation of get known apis.

    Returns:
        Resulting `dict[str, dict[str, JsonValue]]` from get known apis.
    """
    return {
      "abs": {"std_args": ["x"], "variants": {"torch": {"api": "torch.abs"}, "jax": {"api": "jax.numpy.abs"}}},
      "magic_op": {
        "std_args": ["x"],
        "variants": {"torch": {"api": "torch.magic"}, "jax": {"requires_plugin": "magic_fix"}},
      },
      "unsupported_op": {"std_args": ["x"], "variants": {"torch": {"api": "torch.oops"}}},
    }

  @override
  def get_definition(self, api_name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Mock implementation of get definition.

    Args:
        api_name: Input `api_name` parameter value (`str`).

    Returns:
        Tuple of abstract operation ID and definition metadata, or None.
    """
    if api_name == "torch.abs":
      return ("abs", {})
    return None


class MockInspector:
  """Test double `MockInspector` implementing `inspect` for CLI visuals tests."""

  def inspect(self, _pkg: str) -> dict[str, JsonValue]:
    """Mock implementation of inspect.

    Args:
        _pkg: Input `_pkg` parameter value (`str`).

    Returns:
        Resulting `dict[str, JsonValue]` from inspect.
    """
    return {
      "torch.abs": {"name": "abs", "params": ["x"], "docstring_summary": "Calculates abs."},
      "torch.new_thing": {"name": "new_thing", "params": ["a", "b"], "docstring_summary": "Brand new feature."},
    }


def test_matrix_visual_snapshot(snapshot: SnapshotAssert, tmp_path: pathlib.Path) -> None:
  """Verify `StableMockSemantics` handles matrix visual snapshot as expected.

  Args:
      snapshot: Input `snapshot` parameter value (`SnapshotAssert`).
      tmp_path: Pytest temporary directory path fixture.
  """
  semantics = StableMockSemantics()
  semantics._key_origins = {}
  console = Console(file=None, force_terminal=True, width=100, record=True)
  matrix = CompatibilityMatrix(semantics)
  matrix.console = console
  expected_order: list[str] = ["torch", "jax", "numpy", "tensorflow", "mlx", "paxml"]
  with patch("ml_switcheroo.cli.matrix.get_framework_priority_order", return_value=expected_order):
    matrix.render()
  output: str = console.export_text()

  def header_insensitive(text: str) -> str:
    """Execute `header_insensitive` helper in CLI visuals tests.

    Args:
        text: Input `text` parameter value (`str`).

    Returns:
        Resulting `str` from header insensitive.
    """
    lines: list[str] = text.splitlines()
    if not lines:
      return text
    lines[0] = lines[0].strip()
    return "\n".join(lines) + "\n"

  snapshot.assert_match(output, normalizer=header_insensitive)


def test_snapshot_posix_normalization() -> None:
  """Verify `SnapshotAssert._normalize_posix_text` normalizes empty, CRLF, and trailing whitespace."""
  assert SnapshotAssert._normalize_posix_text("") == ""
  assert SnapshotAssert._normalize_posix_text("\r\n\n") == ""
  assert SnapshotAssert._normalize_posix_text("line1  \r\nline2\t") == "line1\nline2\n"
