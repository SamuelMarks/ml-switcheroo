"""Test suite for `HarnessExecutable.get_to_numpy_code` across runtime adapters."""

import ml_switcheroo.frameworks.jax
import ml_switcheroo.frameworks.keras
import ml_switcheroo.frameworks.mlx
import ml_switcheroo.frameworks.numpy
import ml_switcheroo.frameworks.tensorflow
import ml_switcheroo.frameworks.torch
from ml_switcheroo.frameworks import available_frameworks
from ml_switcheroo.frameworks.base import get_harness_executable


def test_torch_implementation() -> None:
  """Verify `TorchAdapter` emits `detach` and `cpu().numpy()`."""
  adapter = ml_switcheroo.frameworks.torch.TorchAdapter()
  code = adapter.get_to_numpy_code()
  assert "detach" in code
  assert "cpu().numpy()" in code


def test_jax_implementation() -> None:
  """Verify `JaxCoreAdapter` emits `np.asarray`."""
  adapter = ml_switcheroo.frameworks.jax.JaxCoreAdapter()
  assert "np.asarray" in adapter.get_to_numpy_code()


def test_tensorflow_implementation() -> None:
  """Verify `TensorFlowAdapter` emits `numpy()`."""
  adapter = ml_switcheroo.frameworks.tensorflow.TensorFlowAdapter()
  code = adapter.get_to_numpy_code()
  assert "numpy()" in code


def test_keras_implementation() -> None:
  """Verify `KerasAdapter` emits `numpy()`."""
  adapter = ml_switcheroo.frameworks.keras.KerasAdapter()
  assert "numpy()" in adapter.get_to_numpy_code()


def test_numpy_implementation() -> None:
  """Verify `NumpyAdapter` emits `isinstance(obj, np.ndarray)`."""
  adapter = ml_switcheroo.frameworks.numpy.NumpyAdapter()
  assert "isinstance(obj, np.ndarray)" in adapter.get_to_numpy_code()


def test_mlx_implementation() -> None:
  """Verify `MLXAdapter` emits `tolist`."""
  adapter = ml_switcheroo.frameworks.mlx.MLXAdapter()
  assert "tolist" in adapter.get_to_numpy_code()


def test_all_harness_executable_adapters_comply(isolate_framework_registry: None) -> None:
  """Verify every `HarnessExecutable` dialect returns a non-empty `get_to_numpy_code` snippet.

  Args:
      isolate_framework_registry: Registry isolation fixture (`None`).
  """
  fws = available_frameworks()
  assert "torch" in fws
  checked_count = 0
  for fw in fws:
    harness = get_harness_executable(fw)
    if harness is None:
      continue
    checked_count += 1
    code = harness.get_to_numpy_code()
    assert isinstance(code, str), f"{fw}: get_to_numpy_code must return str"
    assert len(code.strip()) >= 1, f"{fw}: get_to_numpy_code must be non-empty"
  assert checked_count >= 6
