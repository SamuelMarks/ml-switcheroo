"""Tests for generated framework mapping stubs."""

import pytest

from ml_switcheroo.semantics.paths import resolve_semantics_dir
from ml_switcheroo.semantics.schema import validate_yaml_schema

STUBS_DIR = resolve_semantics_dir() / "operations"


@pytest.mark.parametrize(
  ("stub_file", "expected_frameworks"),
  [
    ("ml_ecosystem_snapshots_jax.yaml", ["jax", "flax"]),
    ("ml_ecosystem_snapshots_torch.yaml", ["torch", "torch_nn"]),
    ("ml_ecosystem_snapshots_mlx.yaml", ["mlx", "mlx_nn"]),
    ("ml_ecosystem_snapshots_keras.yaml", ["keras", "keras_layers"]),
    ("ml_ecosystem_snapshots_nvidia_sass.yaml", ["nvidia_sass"]),
    ("ml_ecosystem_snapshots_rdna.yaml", ["rdna"]),
  ],
)
def test_framework_stubs(stub_file: str, expected_frameworks: list[str]) -> None:
  """Test that each framework stub is valid and contains expected keys.

  Args:
      stub_file: Input `stub_file` parameter value (`str`).
      expected_frameworks: Input `expected_frameworks` parameter value (`list[str]`).
  """
  file_path = STUBS_DIR / stub_file
  assert file_path.exists(), f"{stub_file} missing"

  content = file_path.read_text(encoding="utf-8")
  result = validate_yaml_schema(content)

  assert result.frameworks is not None
  for fw in expected_frameworks:
    assert fw in result.frameworks
