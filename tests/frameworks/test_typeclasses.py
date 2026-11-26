"""Comprehensive unit tests for orthogonal dialect typeclasses and capability witnesses."""

from pathlib import Path
from unittest.mock import MagicMock

from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.cli.handlers.convert_weights import WeightScriptGenerator
from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.exceptions import SnapshotLoadError, UnsupportedCapabilityError
from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  DevicePlaceable,
  DialectCapabilities,
  RegisteredAdapterObject,
  get_capabilities,
  get_checkpointable,
  get_custom_syntax_dialect,
  get_device_placeable,
  get_explicit_rng,
  get_harness_executable,
  get_python_importable,
  get_serialization_capable,
  get_snapshot_wirable,
  require_checkpointable,
  resolve_dialect_capabilities,
  try_load_snapshot_for_adapter,
)
from ml_switcheroo.semantics.manager import SemanticsManager


class _StructuralOnlyStub(RegisteredAdapterObject):
  """Minimal adapter stub without `.capabilities` exercising structural witness derivation."""

  @property
  def rng_seed_methods(self) -> list[str]:
    """Return mock seed method list.

    Returns:
        Single-element seed method list.
    """
    return ["seed"]

  def get_rng_split_syntax(self, rng_var: str, key_var: str) -> str:
    """Return mock RNG split statement.

    Args:
        rng_var: Input RNG variable name.
        key_var: Output key variable name.

    Returns:
        Assignment statement string.
    """
    return f"{key_var} = {rng_var}"


def test_capability_lookup_helpers_across_runtime_and_missing_dialects() -> None:
  """Verify all capability witness lookup functions for full runtime, non-runtime, and unknown keys."""
  torch_caps = get_capabilities("torch")
  assert isinstance(torch_caps, DialectCapabilities)
  assert get_python_importable("torch") is not None
  assert get_explicit_rng("torch") is not None
  assert get_device_placeable("torch") is not None
  assert get_serialization_capable("torch") is not None
  assert get_checkpointable("torch") is not None
  assert get_harness_executable("torch") is not None
  assert get_snapshot_wirable("torch") is not None
  assert get_custom_syntax_dialect("torch") is None

  flax_rng = get_explicit_rng("flax_nnx")
  assert flax_rng is not None
  assert "random.PRNGKey" in flax_rng.rng_seed_methods

  for fw in ("jax", "flax_nnx", "mlx", "tensorflow", "keras", "numpy", "paxml"):
    assert isinstance(get_capabilities(fw), DialectCapabilities)

  ok_ckpt = require_checkpointable("torch")
  assert isinstance(ok_ckpt, Ok)

  err_ckpt = require_checkpointable("tikz")
  assert isinstance(err_ckpt, Err)
  assert isinstance(err_ckpt.error, UnsupportedCapabilityError)

  assert get_capabilities("nonexistent_dialect_xyz") is None
  assert get_python_importable("nonexistent_dialect_xyz") is None
  assert get_explicit_rng("nonexistent_dialect_xyz") is None
  assert get_device_placeable("nonexistent_dialect_xyz") is None
  assert get_serialization_capable("nonexistent_dialect_xyz") is None
  assert get_checkpointable("nonexistent_dialect_xyz") is None
  assert get_harness_executable("nonexistent_dialect_xyz") is None
  assert get_snapshot_wirable("nonexistent_dialect_xyz") is None
  assert get_custom_syntax_dialect("nonexistent_dialect_xyz") is None


def test_structural_capability_fallback_and_weight_generator_validation() -> None:
  """Verify structural `resolve_dialect_capabilities` fallback and `WeightScriptGenerator.validate_capabilities`."""
  stub = _StructuralOnlyStub()
  caps = resolve_dialect_capabilities(stub)
  assert caps.rng is stub
  assert caps.checkpoint is None

  sem = SemanticsManager.empty()
  valid_gen = WeightScriptGenerator(
    sem,
    RuntimeConfig(source_framework="torch", target_framework="jax"),
  )
  assert isinstance(valid_gen.validate_capabilities(), Ok)

  invalid_gen = WeightScriptGenerator(
    sem,
    RuntimeConfig(source_framework="torch", target_framework="tikz"),
  )
  cap_err = invalid_gen.validate_capabilities()
  assert isinstance(cap_err, Err)
  assert isinstance(cap_err.error, UnsupportedCapabilityError)


def test_try_load_snapshot_for_adapter_result_branches(tmp_path: Path) -> None:
  """Verify `try_load_snapshot_for_adapter` across missing dir, empty dir, corrupt JSON, list root, and valid dict.

  Args:
      tmp_path: Temporary pytest directory.
  """
  missing = try_load_snapshot_for_adapter("demo", snapshot_dir=tmp_path / "does_not_exist")
  assert isinstance(missing, Err)
  assert isinstance(missing.error, SnapshotLoadError)

  no_files = try_load_snapshot_for_adapter("demo", snapshot_dir=tmp_path)
  assert isinstance(no_files, Err)

  bad_file = tmp_path / "demo_v1.json"
  bad_file.write_text("{corrupt", encoding="utf-8")
  corrupt = try_load_snapshot_for_adapter("demo", snapshot_dir=tmp_path)
  assert isinstance(corrupt, Err)

  list_file = tmp_path / "demo_v2.json"
  list_file.write_text("[1, 2, 3]", encoding="utf-8")
  non_dict = try_load_snapshot_for_adapter("demo", snapshot_dir=tmp_path)
  assert isinstance(non_dict, Err)

  good_file = tmp_path / "demo_v3.json"
  good_file.write_text('{"version": "3.0"}', encoding="utf-8")
  loaded = try_load_snapshot_for_adapter("demo", snapshot_dir=tmp_path)
  assert isinstance(loaded, Ok)
  assert loaded.value == {"version": "3.0"}


def test_resolve_dialect_capabilities_mock_isolation() -> None:
  """Verify `resolve_dialect_capabilities` preserves `DialectCapabilities` return invariants on mocks."""
  unspec_mock = MagicMock()
  unspec_caps = resolve_dialect_capabilities(unspec_mock)
  assert isinstance(unspec_caps, DialectCapabilities)
  assert unspec_caps == DialectCapabilities()
  assert "capabilities" not in dir(unspec_mock)

  spec_cap_mock = MagicMock(spec=CapabilityBearingDialect)
  fallback_caps = resolve_dialect_capabilities(spec_cap_mock)
  assert isinstance(fallback_caps, DialectCapabilities)
  assert fallback_caps == DialectCapabilities()

  explicit_mock = MagicMock()
  stub = _StructuralOnlyStub()
  declared = DialectCapabilities(rng=stub)
  explicit_mock.capabilities = declared
  assert resolve_dialect_capabilities(explicit_mock) is declared

  spec_dev_mock = MagicMock(spec=DevicePlaceable)
  dev_caps = resolve_dialect_capabilities(spec_dev_mock)
  assert dev_caps.device is spec_dev_mock
  assert dev_caps.python_imports is None
