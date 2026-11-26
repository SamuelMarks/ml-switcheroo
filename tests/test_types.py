"""Unit tests for zero-cost domain NewTypes and smart constructors in `ml_switcheroo.types`."""

import typing
from unittest.mock import MagicMock

import pytest

from ml_switcheroo.exceptions import ConfigurationError
from ml_switcheroo.types import (
  AbstractOpId,
  CompilerBackendKey,
  FrameworkKey,
  NodeId,
  PartialProtocol,
  PassName,
  PluginName,
  QualifiedApiPath,
  has_protocol_attrs,
  is_mock_with_attr,
  make_abstract_op_id,
  make_compiler_backend_key,
  make_framework_key,
  make_node_id,
  make_pass_name,
  make_plugin_name,
  make_qualified_api_path,
)


def test_smart_constructors_normalize_and_validate() -> None:
  """Verify all nominal identifier smart constructors strip whitespace and preserve identity."""
  fw: FrameworkKey = make_framework_key("  torch  ")
  op: AbstractOpId = make_abstract_op_id("  Linear  ")
  api: QualifiedApiPath = make_qualified_api_path("  torch.nn.Linear  ")
  nid: NodeId = make_node_id("  node_0  ")
  plug: PluginName = make_plugin_name("  topk_rewriter  ")
  backend: CompilerBackendKey = make_compiler_backend_key("  webgpu  ")
  p_name: PassName = make_pass_name("  constant_folding_pass  ")

  assert fw == "torch"
  assert op == "Linear"
  assert api == "torch.nn.Linear"
  assert nid == "node_0"
  assert plug == "topk_rewriter"
  assert backend == "webgpu"
  assert p_name == "constant_folding_pass"


@pytest.mark.parametrize(
  "raw_value",
  [
    "",
    "   ",
    chr(9) + chr(10),
  ],
)
def test_smart_constructors_reject_blank_identifiers(raw_value: str) -> None:
  """Verify blank or whitespace-only identifiers raise `ConfigurationError` across all constructors.

  Args:
      raw_value: Empty or whitespace-only string tested against each constructor.
  """
  with pytest.raises(ConfigurationError, match="FrameworkKey"):
    make_framework_key(raw_value)
  with pytest.raises(ConfigurationError, match="AbstractOpId"):
    make_abstract_op_id(raw_value)
  with pytest.raises(ConfigurationError, match="QualifiedApiPath"):
    make_qualified_api_path(raw_value)
  with pytest.raises(ConfigurationError, match="NodeId"):
    make_node_id(raw_value)
  with pytest.raises(ConfigurationError, match="PluginName"):
    make_plugin_name(raw_value)
  with pytest.raises(ConfigurationError, match="CompilerBackendKey"):
    make_compiler_backend_key(raw_value)
  with pytest.raises(ConfigurationError, match="PassName"):
    make_pass_name(raw_value)


@typing.runtime_checkable
class _AlphaProtocol(typing.Protocol):
  """Sample `@runtime_checkable` protocol for `matches_runtime_protocol` tests."""

  def alpha(self) -> int:
    """Return sample integer.

    Returns:
        Integer value.
    """
    ...


def test_matches_runtime_protocol_branches() -> None:
  """Verify `matches_runtime_protocol` across `None`, real classes, non-matching classes, and `MagicMock`."""

  class _RealImpl:
    """Concrete implementation of `_AlphaProtocol`."""

    def alpha(self) -> int:
      """Return `1`.

      Returns:
          Literal `1`.
      """
      return 1

  class _EmptyImpl:
    """Stub lacking `alpha`."""

  assert isinstance(_EmptyImpl(), PartialProtocol)
  assert is_mock_with_attr(None) is False
  assert is_mock_with_attr(_RealImpl(), "alpha") is False
  assert is_mock_with_attr(MagicMock()) is True
  assert is_mock_with_attr(MagicMock(), "alpha") is True
  assert is_mock_with_attr(MagicMock(spec=_EmptyImpl), "alpha") is False
  assert is_mock_with_attr(MagicMock(spec=_RealImpl), "alpha") is True
  deleted_mock = MagicMock()
  del deleted_mock.alpha
  assert is_mock_with_attr(deleted_mock, "alpha") is False

  assert has_protocol_attrs(_EmptyImpl(), "alpha") is True
  bare_mock = MagicMock()
  assert has_protocol_attrs(bare_mock, "alpha") is False
  assert "alpha" not in dir(bare_mock)
  configured_mock = MagicMock()
  configured_mock.alpha = 42
  assert has_protocol_attrs(configured_mock, "alpha") is True
  assert has_protocol_attrs(MagicMock(spec=_RealImpl), "alpha") is True
  assert has_protocol_attrs(MagicMock(spec=_EmptyImpl), "alpha") is False
