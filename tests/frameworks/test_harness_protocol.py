"""Test suite for the `HarnessExecutable` typeclass across registered dialects."""

import sys
import typing
from unittest.mock import MagicMock, patch

import pytest

import ml_switcheroo.frameworks.flax_nnx
import ml_switcheroo.frameworks.jax
import ml_switcheroo.frameworks.torch
from ml_switcheroo.frameworks import available_frameworks
from ml_switcheroo.frameworks.base import get_adapter, get_harness_executable


@pytest.fixture
def mock_all_imports() -> typing.Generator[None, None, None]:
  """Mock framework imports for `HarnessExecutable` protocol verification.

  Yields:
      `None` while framework modules are mocked in `sys.modules`.
  """
  with patch.dict(
    sys.modules,
    {
      "jax": MagicMock(),
      "jax.numpy": MagicMock(),
      "flax.nnx": MagicMock(),
      "torch": MagicMock(),
      "tensorflow": MagicMock(),
      "mlx": MagicMock(),
      "mlx.core": MagicMock(),
    },
  ):
    yield


def test_protocol_implementation_coverage(mock_all_imports: None) -> None:
  """Verify every `HarnessExecutable` dialect returns valid `harness_imports` and init code.

  Args:
      mock_all_imports: Active import mock fixture (`None`).
  """
  fws = available_frameworks()
  assert {"jax", "flax_nnx", "torch", "tikz", "mlir"} <= set(fws)
  for fw in ("jax", "flax_nnx", "torch", "numpy", "mlx", "keras", "tensorflow", "paxml", "ir", "stablehlo"):
    assert get_adapter(fw) is not None
    harness = get_harness_executable(fw)
    assert harness is not None, f"{fw} must implement HarnessExecutable"
    assert isinstance(harness.harness_imports, list)
    assert isinstance(harness.get_harness_init_code(), str)

  for non_exec_fw in ("tikz", "mlir", "rdna", "nvidia_sass", "latex_dsl", "html"):
    assert get_harness_executable(non_exec_fw) is None


def test_jax_implementation_content() -> None:
  """Verify `JaxCoreAdapter` emits `import jax.random` and `_make_jax_key`."""
  adapter = ml_switcheroo.frameworks.jax.JaxCoreAdapter()
  assert "import jax.random" in adapter.harness_imports
  code = adapter.get_harness_init_code()
  assert "def _make_jax_key" in code
  assert "jax.random.PRNGKey" in code


def test_flax_implementation_content() -> None:
  """Verify `FlaxNNXAdapter` emits `from flax import nnx` and `_make_flax_rngs`."""
  with patch.dict(sys.modules, {"flax.nnx": MagicMock()}):
    adapter = ml_switcheroo.frameworks.flax_nnx.FlaxNNXAdapter()
    assert "from flax import nnx" in adapter.harness_imports
    code = adapter.get_harness_init_code()
    assert "def _make_flax_rngs" in code
    assert "nnx.Rngs" in code


def test_torch_no_op_implementation() -> None:
  """Verify `TorchAdapter` returns empty harness imports and init code."""
  with patch.dict(sys.modules, {"torch": MagicMock()}):
    adapter = ml_switcheroo.frameworks.torch.TorchAdapter()
    assert adapter.harness_imports == []
    assert adapter.get_harness_init_code() == ""
