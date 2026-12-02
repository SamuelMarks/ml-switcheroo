"""Test suite for the Device Checks module."""

from unittest.mock import MagicMock, patch

import libcst as cst
import pytest

import ml_switcheroo.core.hooks as hooks
import ml_switcheroo.plugins.device_checks as dc
from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.frameworks.typeclasses import DevicePlaceable
from tests.conftest import TestRewriter as PivotRewriter


def rewrite_code(rewriter: PivotRewriter, code: str) -> str:
  """Rewrites code.

  Args:
      code: Python or DSL source code string to parse or transpile.
      rewriter: Configured CST rewriter test helper instance.

  Returns:
      Resulting `str` from rewrite code.
  """
  return str(rewriter.convert(cst.parse_module(code)).code)


@pytest.fixture
def rewriter() -> PivotRewriter:
  """Create a configured `PivotRewriter` fixture for device checks tests.

  Returns:
      Configured `rewriter` fixture value (PivotRewriter).
  """
  hooks.register_hook("cuda_is_available")(dc.transform_cuda_check)
  hooks.set_plugins_loaded(True)
  mgr = MagicMock()
  op_def = {"variants": {"jax": {"api": "jax.devices", "requires_plugin": "cuda_is_available"}}}
  mgr.get_definition.return_value = ("cuda_is", op_def)
  mgr.resolve_variant.side_effect = lambda aid, fw: op_def["variants"].get(fw)
  cfg = RuntimeConfig(source_framework="torch", target_framework="jax")
  return PivotRewriter(mgr, cfg)


def test_is_available_transform(rewriter: PivotRewriter) -> None:
  """Checks if is available transform.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """
  code: str = "if torch.cuda.is_available(): pass"
  res: str = rewrite_code(rewriter, code)
  assert "len(jax.devices('gpu')) > 0" in res


def test_assignment_transform(rewriter: PivotRewriter) -> None:
  """Verify `rewrite_code` emits `len(jax.devices('gpu')) > 0` for assignment transform.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """
  code: str = "x = torch.cuda.is_available()"
  res: str = rewrite_code(rewriter, code)
  assert "len(jax.devices('gpu')) > 0" in res


def test_ignore_wrong_fw(rewriter: PivotRewriter, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `rewrite_code` emits `torch.cuda` for ignore wrong fw.

  Args:
      rewriter: Configured CST rewriter test helper instance.
      monkeypatch: Pytest monkeypatch fixture.
  """
  rewriter.context.config.target_framework = "numpy"
  rewriter.context.hook_context.target_framework = "numpy"
  monkeypatch.setattr(
    rewriter.semantics.resolve_variant, "side_effect", lambda a, f: None if f == "numpy" else {}, raising=False
  )
  code: str = "x = torch.cuda.is_available()"
  assert "torch.cuda" in rewrite_code(rewriter, code)


def test_device_checks_adapter_error(rewriter: PivotRewriter) -> None:
  """Verifies adapter errors are caught.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """

  def _impl(mock_get_adapter: MagicMock, rewriter: PivotRewriter) -> None:
    """Verifies adapter errors are caught.

    Args:
        mock_get_adapter: Mock object for get adapter.
        rewriter: Configured CST rewriter test helper instance.
    """

    def raiser(fw: str) -> None:
      """Execute `RuntimeError` to support raiser in device checks tests.

      Args:
          fw: Framework identifier string (e.g., torch, jax, mlx).

      Raises:
          RuntimeError: Raised intentionally during `raiser` test execution.
      """
      raise RuntimeError("Adapter crashed")

    mock_get_adapter.side_effect = raiser
    code: str = "torch.cuda.is_available()"
    res: str = rewrite_code(rewriter, code)
    assert "torch.cuda.is_available()" in res

  (patch("ml_switcheroo.plugins.device_checks.get_adapter"))(_impl)(rewriter=rewriter)


def test_device_checks_syntax_error(rewriter: PivotRewriter) -> None:
  """Verifies syntax errors are caught.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """

  def _impl(mock_get_adapter: MagicMock, rewriter: PivotRewriter) -> None:
    """Verifies syntax errors are caught.

    Args:
        mock_get_adapter: Mock object for get adapter.
        rewriter: Configured CST rewriter test helper instance.
    """
    mock_adapter = MagicMock(spec=DevicePlaceable)
    mock_adapter.get_device_check_syntax.return_value = "invalid syntax {{{"
    mock_get_adapter.return_value = mock_adapter
    code: str = "torch.cuda.is_available()"
    res: str = rewrite_code(rewriter, code)
    assert "torch.cuda.is_available()" in res
    mock_adapter.get_device_check_syntax.assert_called_once()

  (patch("ml_switcheroo.plugins.device_checks.get_adapter"))(_impl)(rewriter=rewriter)


def test_device_checks_not_implemented(rewriter: PivotRewriter) -> None:
  """Verifies NotImplementedError is caught.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """

  def _impl(mock_get_adapter: MagicMock, rewriter: PivotRewriter) -> None:
    """Verifies NotImplementedError is caught.

    Args:
        mock_get_adapter: Mock object for get adapter.
        rewriter: Configured CST rewriter test helper instance.
    """
    mock_adapter = MagicMock(spec=DevicePlaceable)
    mock_adapter.get_device_check_syntax.side_effect = NotImplementedError()
    mock_get_adapter.return_value = mock_adapter
    code: str = "torch.cuda.is_available()"
    res: str = rewrite_code(rewriter, code)
    assert "torch.cuda.is_available()" in res
    mock_adapter.get_device_check_syntax.assert_called_once()

  (patch("ml_switcheroo.plugins.device_checks.get_adapter"))(_impl)(rewriter=rewriter)


def test_device_checks_get_adapter_none(rewriter: PivotRewriter) -> None:
  """Verifies None adapter returns original node.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """

  def _impl(mock_get_adapter: MagicMock, rewriter: PivotRewriter) -> None:
    """Verifies None adapter returns original node.

    Args:
        mock_get_adapter: Mock object for get adapter.
        rewriter: Configured CST rewriter test helper instance.
    """
    mock_get_adapter.return_value = None
    code: str = "torch.cuda.is_available()"
    res: str = rewrite_code(rewriter, code)
    assert "torch.cuda.is_available()" in res

  (patch("ml_switcheroo.plugins.device_checks.get_adapter"))(_impl)(rewriter=rewriter)


def test_device_checks_empty_code(rewriter: PivotRewriter) -> None:
  """Verifies empty syntax returns original node.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """

  def _impl(mock_get_adapter: MagicMock, rewriter: PivotRewriter) -> None:
    """Verifies empty syntax returns original node.

    Args:
        mock_get_adapter: Mock object for get adapter.
        rewriter: Configured CST rewriter test helper instance.
    """
    mock_adapter = MagicMock(spec=DevicePlaceable)
    mock_adapter.get_device_check_syntax.return_value = ""
    mock_get_adapter.return_value = mock_adapter
    code: str = "torch.cuda.is_available()"
    res: str = rewrite_code(rewriter, code)
    assert "torch.cuda.is_available()" in res
    mock_adapter.get_device_check_syntax.assert_called_once()

  (patch("ml_switcheroo.plugins.device_checks.get_adapter"))(_impl)(rewriter=rewriter)


def test_device_checks_adapter_exception(rewriter: PivotRewriter) -> None:
  """Verifies Exception is caught.

  Args:
      rewriter: Configured CST rewriter test helper instance.
  """

  def _impl(mock_get_adapter: MagicMock, rewriter: PivotRewriter) -> None:
    """Verifies Exception is caught.

    Args:
        mock_get_adapter: Mock object for get adapter.
        rewriter: Configured CST rewriter test helper instance.
    """
    mock_adapter = MagicMock(spec=DevicePlaceable)
    mock_adapter.get_device_check_syntax.side_effect = RuntimeError()
    mock_get_adapter.return_value = mock_adapter
    code: str = "torch.cuda.is_available()"
    res: str = rewrite_code(rewriter, code)
    assert "torch.cuda.is_available()" in res
    mock_adapter.get_device_check_syntax.assert_called_once()

  (patch("ml_switcheroo.plugins.device_checks.get_adapter"))(_impl)(rewriter=rewriter)


def test_device_checks_get_adapter_raises() -> None:
  """Verify device checks plugin returns original node if get_adapter raises an exception."""
  from ml_switcheroo.core.hooks import HookContext
  from ml_switcheroo.plugins.device_checks import transform_cuda_check

  ctx = MagicMock(spec=HookContext)
  ctx.target_framework = "jax"
  node = cst.ensure_type(cst.parse_expression("torch.cuda.is_available()"), cst.Call)
  with patch("ml_switcheroo.plugins.device_checks.get_adapter", side_effect=RuntimeError("mock")):
    assert transform_cuda_check(node, ctx) == node
