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


def test_frontend_dialect_contracts_and_n_to_m_conversion() -> None:
  """Verify all 8 `FrontendDialectContract`s, `NCHW <-> NHWC` conversion, RNG seeds, and `EquivalenceRunner`."""
  import numpy as np
  from ml_switcheroo_compiler.core.device import Device
  from ml_switcheroo_ir import Err, Invalid, Ok, Valid

  from ml_switcheroo.cli.handlers.convert_weights import (
    convert_module_between_dialects,
    convert_rng_between_dialects,
    convert_weights_between_dialects,
  )
  from ml_switcheroo.frameworks.base import get_adapter
  from ml_switcheroo.frameworks.dialect_contracts import (
    COMPILER_TENSOR_EQ,
    JAX_DIALECT_CONTRACT,
    TORCH_DIALECT_CONTRACT,
    DialectModuleState,
    DialectRngSeed,
    DialectTensor,
    SpatialLayout,
    StateParadigm,
    _compiler_tensor_from_flat,
    build_dialect_law_samples,
    verify_dialect_conversion_commutativity,
    verify_registered_dialect_contract,
  )
  from ml_switcheroo.testing.runner import EquivalenceRunner

  expected_layouts_and_paradigms = {
    "torch": (SpatialLayout.NCHW, StateParadigm.STATEFUL_OOP),
    "jax": (SpatialLayout.NHWC, StateParadigm.PURE_PYTREE),
    "flax_nnx": (SpatialLayout.NHWC, StateParadigm.TREE_MODULE),
    "mlx": (SpatialLayout.NHWC, StateParadigm.TREE_MODULE),
    "keras": (SpatialLayout.NHWC, StateParadigm.STATEFUL_OOP),
    "tensorflow": (SpatialLayout.NHWC, StateParadigm.STATEFUL_OOP),
    "numpy": (SpatialLayout.NCHW, StateParadigm.PURE_PYTREE),
    "paxml": (SpatialLayout.NHWC, StateParadigm.PURE_PYTREE),
  }
  for fw_key, (exp_layout, exp_paradigm) in expected_layouts_and_paradigms.items():
    adapter = get_adapter(fw_key)
    assert adapter is not None
    caps = resolve_dialect_capabilities(adapter)
    assert caps.dialect_contract is not None
    assert caps.dialect_contract.spatial_layout is exp_layout
    assert caps.dialect_contract.state_paradigm is exp_paradigm
    assert isinstance(verify_registered_dialect_contract(fw_key), Valid)

  # Structural DialectContractBearing resolution (without CapabilityBearingDialect)
  from ml_switcheroo.frameworks.dialect_contracts import ExecutableDialectContract

  class _ContractOnlyStub:
    """Minimal adapter stub implementing `DialectIdentity` + `DialectContractBearing`.

    Attributes:
        display_name: Configured `str` attribute on `_ContractOnlyStub`.
        inherits_from: Configured `str | None` attribute on `_ContractOnlyStub`.
        ui_priority: Configured `int` attribute on `_ContractOnlyStub`.
    """

    display_name: str = "torch_stub"
    inherits_from: str | None = None
    ui_priority: int = 1

    @property
    def dialect_contract(self) -> ExecutableDialectContract:
      """Return `TORCH_DIALECT_CONTRACT`.

      Returns:
          `TORCH_DIALECT_CONTRACT`.
      """
      return TORCH_DIALECT_CONTRACT

  assert resolve_dialect_capabilities(_ContractOnlyStub()).dialect_contract is TORCH_DIALECT_CONTRACT

  # Mixin spatial layout properties & configurable JAX contract
  torch_ad = get_adapter("torch")
  mlx_ad = get_adapter("mlx")
  keras_ad = get_adapter("keras")
  jax_ad = get_adapter("jax")
  assert torch_ad is not None
  assert mlx_ad is not None
  assert keras_ad is not None
  assert jax_ad is not None
  from ml_switcheroo.frameworks.common.jax_stack import JAXStackMixin
  from ml_switcheroo.frameworks.keras_io import KerasIOMixin
  from ml_switcheroo.frameworks.mlx_io import MlxIOMixin
  from ml_switcheroo.frameworks.torch_io import TorchIOMixin

  assert isinstance(torch_ad, TorchIOMixin)
  assert torch_ad.default_spatial_layout is SpatialLayout.NCHW
  assert isinstance(mlx_ad, MlxIOMixin)
  assert mlx_ad.default_spatial_layout is SpatialLayout.NHWC
  assert isinstance(keras_ad, KerasIOMixin)
  assert keras_ad.default_spatial_layout is SpatialLayout.NHWC
  assert isinstance(jax_ad, JAXStackMixin)
  assert jax_ad.build_jax_dialect_contract(SpatialLayout.NCHW).spatial_layout is SpatialLayout.NCHW

  # Commutativity & error branches on dialect_contracts
  samples = build_dialect_law_samples("torch", "torch")
  comm = verify_dialect_conversion_commutativity(
    TORCH_DIALECT_CONTRACT,
    JAX_DIALECT_CONTRACT,
    samples.sample_modules[0],
    lambda p, b: Ok(DialectModuleState("jax", p, b)),
    samples.sample_inputs,
    COMPILER_TENSOR_EQ,
  )
  assert isinstance(comm, Valid)
  assert isinstance(verify_registered_dialect_contract("nonexistent_dialect"), Invalid)
  assert TORCH_DIALECT_CONTRACT.device_codec.encode("cpu") == Device("cpu", 0)
  assert _compiler_tensor_from_flat((), (5.0,)).shape == ()
  assert isinstance(
    TORCH_DIALECT_CONTRACT.tensor_iso.to_target(DialectTensor("torch", (2, 2), (1.0,))),
    Err,
  )
  assert isinstance(
    TORCH_DIALECT_CONTRACT.rng_discipline.split_key(DialectRngSeed("torch", 1), 0),
    Err,
  )
  assert isinstance(
    TORCH_DIALECT_CONTRACT.rng_discipline.from_canonical_seed(_compiler_tensor_from_flat((0,), ())),
    Err,
  )

  # convert_weights / convert_module / convert_rng + EquivalenceRunner alignment
  w_nchw = DialectTensor("torch", (1, 3, 4, 4), tuple(float(i) for i in range(48)))
  w_conv = convert_weights_between_dialects("torch", "jax", {"conv.weight": w_nchw})
  assert isinstance(w_conv, Ok)
  assert w_conv.value["conv.weight"].shape == (1, 4, 4, 3)
  assert isinstance(convert_weights_between_dialects("unknown_fw", "jax", {}), Err)
  assert isinstance(
    convert_weights_between_dialects("torch", "jax", {"bad": DialectTensor("torch", (2, 2), (1.0,))}),
    Err,
  )

  mod_conv = convert_module_between_dialects("torch", "mlx", samples.sample_modules[0])
  assert isinstance(mod_conv, Ok)
  assert mod_conv.value.target_module.dialect == "mlx"
  assert isinstance(convert_module_between_dialects("torch", "unknown_fw", samples.sample_modules[0]), Err)

  rng_conv = convert_rng_between_dialects("torch", "jax", 123)
  assert rng_conv == Ok(DialectRngSeed("jax", 123))
  assert isinstance(convert_rng_between_dialects("unknown_fw", "jax", 123), Err)

  import dataclasses

  from ml_switcheroo_compiler.core.errors import ShapeDTypeFault

  from ml_switcheroo.frameworks import dialect_contracts as dc_mod

  broken_torch = dataclasses.replace(
    TORCH_DIALECT_CONTRACT,
    rng_discipline=dataclasses.replace(
      TORCH_DIALECT_CONTRACT.rng_discipline,
      to_canonical_seed=lambda _r: Err(
        ShapeDTypeFault(node_id=None, op_type=None, expected="seed", actual="bad", reason="bad")
      ),
    ),
  )
  assert isinstance(
    dc_mod.convert_rng_seed_between_dialects(broken_torch, JAX_DIALECT_CONTRACT, DialectRngSeed("torch", 1)),
    Err,
  )

  runner = EquivalenceRunner()
  arr_4d = np.zeros((1, 3, 4, 4), dtype=np.float32)
  assert runner.align_dialect_tensor("torch", "jax", arr_4d).shape == (1, 4, 4, 3)
  assert runner.align_dialect_tensor("unknown_fw", "jax", arr_4d).shape == (1, 3, 4, 4)
  assert runner.align_dialect_seed("torch", "jax", 99) == 99
  assert runner.align_dialect_seed("unknown_fw", "jax", 99) == 99
