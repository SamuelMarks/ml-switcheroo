"""Test suite for the Matrix module."""

from unittest.mock import MagicMock, patch

import pytest
from pydantic import JsonValue
from rich.console import Console
from typing_extensions import override

from ml_switcheroo.cli.matrix import CompatibilityMatrix
from ml_switcheroo.semantics.manager import SemanticsManager


class MockMatrixSemantics(SemanticsManager):
  """Stub `SemanticsManager` subclass implementing `get_known_apis` for matrix tests."""

  def __init__(self) -> None:
    """Initializes the MockMatrixSemantics instance."""
    self.data = {
      "Abs": {"variants": {"torch": {"api": "torch.abs"}, "jax": {"api": "jax.numpy.abs"}}},
      "ComplexOp": {"variants": {"torch": {"api": "torch.complex"}, "jax": {"requires_plugin": "magic_fix"}}},
      "MissingOp": {"variants": {"torch": {"api": "torch.foo"}}},
    }
    self._key_origins: dict[str, str] = {"Abs": "array", "ComplexOp": "neural", "MissingOp": "extras"}

  @override
  def get_known_apis(self) -> dict[str, dict[str, JsonValue]]:
    """Mock implementation of get known apis.

    Returns:
        Resulting `dict[str, dict[str, JsonValue]]` from get known apis.
    """
    return self.data


@pytest.fixture
def semantics() -> MockMatrixSemantics:
  """Create a configured `MockMatrixSemantics` fixture for matrix tests.

  Returns:
      Configured `semantics` fixture value (MockMatrixSemantics).
  """
  return MockMatrixSemantics()


@pytest.fixture
def matrix(semantics: MockMatrixSemantics) -> CompatibilityMatrix:
  """Create a configured `CompatibilityMatrix` fixture for matrix tests.

  Args:
      semantics: SemanticsManager instance providing operation and trait definitions.

  Returns:
      Configured `matrix` fixture value (CompatibilityMatrix).
  """
  mat = CompatibilityMatrix(semantics)
  mat.console = Console(file=None, force_terminal=True, width=200, record=True)
  return mat


def test_status_icon_resolution(matrix: CompatibilityMatrix) -> None:
  """Verify `matrix._get_status_icon` handles status icon resolution as expected.

  Args:
      matrix: CompatibilityMatrix instance under test.
  """
  assert matrix._get_status_icon({"api": "foo"}) == "✅"
  assert matrix._get_status_icon({"requires_plugin": "foo"}) == "🧩"
  assert matrix._get_status_icon(None) == "❌"
  assert matrix._get_status_icon({}) == "❌"


def test_dynamic_column_sorting(matrix: CompatibilityMatrix) -> None:
  """Verify `matrix.get_json` emits `gamma` for dynamic column sorting.

  Args:
      matrix: CompatibilityMatrix instance under test.
  """

  def _impl(mock_get_adapter: MagicMock, mock_avail: MagicMock, matrix: CompatibilityMatrix) -> None:
    """Verify `matrix.get_json` emits `gamma` for dynamic column sorting.

    Args:
        mock_get_adapter: Mock object for get adapter.
        mock_avail: Mock object for avail.
        matrix: CompatibilityMatrix instance under test.
    """
    mock_avail.return_value = ["beta", "alpha", "gamma"]
    adapter_alpha = MagicMock(ui_priority=10, inherits_from=None)
    adapter_beta = MagicMock(ui_priority=50, inherits_from=None)
    adapter_gamma = MagicMock(ui_priority=5, inherits_from=None)

    def get_adp(name: str) -> MagicMock | None:
      """Gets adp.

      Args:
          name: Identifier or operation name string.

      Returns:
          Resulting `MagicMock | None` from get adp.
      """
      if name == "alpha":
        return adapter_alpha
      if name == "beta":
        return adapter_beta
      if name == "gamma":
        return adapter_gamma
      return None

    mock_get_adapter.side_effect = get_adp
    rows: list[dict[str, str]] = matrix.get_json()
    engines: list[str] = matrix._get_sorted_engines()
    assert engines == ["gamma", "alpha", "beta"]
    row0: dict[str, str] = rows[0]
    assert "gamma" in row0
    assert "alpha" in row0
    assert "beta" in row0

  (patch("ml_switcheroo.frameworks.base.available_frameworks"))(
    (patch("ml_switcheroo.frameworks.base.get_adapter"))(_impl)
  )(matrix=matrix)


def test_render_output_contains_headers(matrix: CompatibilityMatrix) -> None:
  """Renders output contains headers.

  Args:
      matrix: CompatibilityMatrix instance under test.
  """

  def _impl(mock_get_adapter: MagicMock, mock_avail: MagicMock, matrix: CompatibilityMatrix) -> None:
    """Renders output contains headers.

    Args:
        mock_get_adapter: Mock object for get adapter.
        mock_avail: Mock object for avail.
        matrix: CompatibilityMatrix instance under test.
    """
    mock_avail.return_value = ["torch", "jax"]
    mock_get_adapter.side_effect = lambda n: MagicMock(ui_priority=0 if n == "torch" else 10, inherits_from=None)
    matrix.render()
    output: str = matrix.console.export_text()
    assert "TORCH" in output
    assert "JAX" in output
    assert "Abs" in output
    assert "Array" in output
    assert "✅" in output
    assert "🧩" in output
    assert "❌" in output

  (patch("ml_switcheroo.frameworks.base.available_frameworks"))(
    (patch("ml_switcheroo.frameworks.base.get_adapter"))(_impl)
  )(matrix=matrix)


def test_inheritance_hiding_logic(matrix: CompatibilityMatrix) -> None:
  """Verify `matrix._get_sorted_engines` emits `jax` for inheritance hiding logic.

  Args:
      matrix: CompatibilityMatrix instance under test.
  """

  def _impl(mock_get_adapter: MagicMock, mock_avail: MagicMock, matrix: CompatibilityMatrix) -> None:
    """Verify `matrix._get_sorted_engines` emits `jax` for inheritance hiding logic.

    Args:
        mock_get_adapter: Mock object for get adapter.
        mock_avail: Mock object for avail.
        matrix: CompatibilityMatrix instance under test.
    """
    mock_avail.return_value = ["jax", "flax_nnx"]
    adp_jax = MagicMock(ui_priority=10, inherits_from=None)
    adp_flax = MagicMock(ui_priority=15, inherits_from="jax")
    mock_get_adapter.side_effect = lambda n: adp_jax if n == "jax" else adp_flax
    engines: list[str] = matrix._get_sorted_engines()
    assert engines[-1] == "flax_nnx"
    assert "jax" in engines

  (patch("ml_switcheroo.frameworks.base.available_frameworks"))(
    (patch("ml_switcheroo.frameworks.base.get_adapter"))(_impl)
  )(matrix=matrix)
