"""Test suite for plugin device checks."""

from unittest.mock import MagicMock, patch

import libcst as cst

from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.frameworks.typeclasses import DevicePlaceable
from ml_switcheroo.plugins.device_checks import transform_cuda_check


@patch("ml_switcheroo.plugins.device_checks.get_adapter")
def test_transform_cuda_check(mock_get_adapter: MagicMock) -> None:
  """Verify `Call` handles transform cuda check as expected.

  Args:
      mock_get_adapter: Mock object for get adapter.
  """
  node: cst.Call = cst.Call(func=cst.Name("is_available"))
  ctx: MagicMock = MagicMock(spec=HookContext)
  ctx.target_framework = "jax"

  adapter: MagicMock = MagicMock(spec=DevicePlaceable)
  adapter.get_device_check_syntax.return_value = "len(jax.devices('gpu')) > 0"
  mock_get_adapter.return_value = adapter

  result: cst.CSTNode = transform_cuda_check(node, ctx)
  assert isinstance(result, cst.Comparison)
  assert len(result.comparisons) == 1
  assert cst.Module([]).code_for_node(result) == "len(jax.devices('gpu')) > 0"
  mock_get_adapter.assert_called_once_with("jax")


@patch("ml_switcheroo.plugins.device_checks.get_adapter")
def test_transform_cuda_check_no_adapter(mock_get_adapter: MagicMock) -> None:
  """Verify `Call` handles transform cuda check no adapter as expected.

  Args:
      mock_get_adapter: Mock object for get adapter.
  """
  node: cst.Call = cst.Call(func=cst.Name("is_available"))
  ctx: MagicMock = MagicMock(spec=HookContext)
  ctx.target_framework = "unknown"
  mock_get_adapter.return_value = None

  result: cst.CSTNode = transform_cuda_check(node, ctx)
  assert result is node


@patch("ml_switcheroo.plugins.device_checks.get_adapter")
def test_transform_cuda_check_not_implemented(mock_get_adapter: MagicMock) -> None:
  """Verify `Call` handles transform cuda check not implemented as expected.

  Args:
      mock_get_adapter: Mock object for get adapter.
  """
  node: cst.Call = cst.Call(func=cst.Name("is_available"))
  ctx: MagicMock = MagicMock(spec=HookContext)
  ctx.target_framework = "jax"
  adapter: MagicMock = MagicMock(spec=DevicePlaceable)
  adapter.get_device_check_syntax.side_effect = NotImplementedError
  mock_get_adapter.return_value = adapter

  result: cst.CSTNode = transform_cuda_check(node, ctx)
  assert result is node


@patch("ml_switcheroo.plugins.device_checks.get_adapter")
def test_transform_cuda_check_exception(mock_get_adapter: MagicMock) -> None:
  """Verify `Call` handles transform cuda check exception as expected.

  Args:
      mock_get_adapter: Mock object for get adapter.
  """
  node: cst.Call = cst.Call(func=cst.Name("is_available"))
  ctx: MagicMock = MagicMock(spec=HookContext)
  ctx.target_framework = "jax"
  adapter: MagicMock = MagicMock(spec=DevicePlaceable)
  adapter.get_device_check_syntax.side_effect = RuntimeError("Test")
  mock_get_adapter.return_value = adapter

  result: cst.CSTNode = transform_cuda_check(node, ctx)
  assert result is node


@patch("ml_switcheroo.plugins.device_checks.get_adapter")
def test_transform_cuda_check_no_syntax(mock_get_adapter: MagicMock) -> None:
  """Verify `Call` handles transform cuda check no syntax as expected.

  Args:
      mock_get_adapter: Mock object for get adapter.
  """
  node: cst.Call = cst.Call(func=cst.Name("is_available"))
  ctx: MagicMock = MagicMock(spec=HookContext)
  ctx.target_framework = "jax"
  adapter: MagicMock = MagicMock(spec=DevicePlaceable)
  adapter.get_device_check_syntax.return_value = ""
  mock_get_adapter.return_value = adapter

  result: cst.CSTNode = transform_cuda_check(node, ctx)
  assert result is node


@patch("ml_switcheroo.plugins.device_checks.get_adapter")
def test_transform_cuda_check_bad_syntax(mock_get_adapter: MagicMock) -> None:
  """Verify `Call` handles transform cuda check bad syntax as expected.

  Args:
      mock_get_adapter: Mock object for get adapter.
  """
  node: cst.Call = cst.Call(func=cst.Name("is_available"))
  ctx: MagicMock = MagicMock(spec=HookContext)
  ctx.target_framework = "jax"
  adapter: MagicMock = MagicMock(spec=DevicePlaceable)
  adapter.get_device_check_syntax.return_value = "invalid syntax("
  mock_get_adapter.return_value = adapter

  result: cst.CSTNode = transform_cuda_check(node, ctx)
  assert result is node
