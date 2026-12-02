"""Unit tests for validated domain NewTypes and pure `Result` smart constructors in `ml_switcheroo.types`."""

from __future__ import annotations

import typing
from unittest.mock import MagicMock

import pytest
from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.types import (
  AbstractOpId,
  ApiPath,
  CategoryName,
  CompilerBackendKey,
  DomainName,
  FrameworkId,
  IdentifierParseError,
  IdentifierValidationFault,
  MeshAxisName,
  NodeId,
  OpName,
  PartialProtocol,
  PassName,
  PluginName,
  Sha256Hex,
  SnapshotVersion,
  SsaValueName,
  SymbolPath,
  compute_sha256_hex,
  has_protocol_attrs,
  is_mock_with_attr,
  parse_abstract_op_id,
  parse_api_path,
  parse_category_name,
  parse_compiler_backend_key,
  parse_domain_name,
  parse_framework_id,
  parse_mesh_axis_name,
  parse_node_id,
  parse_op_name,
  parse_pass_name,
  parse_plugin_name,
  parse_sha256_hex,
  parse_snapshot_version,
  parse_ssa_name,
  parse_symbol_path,
)


def test_smart_constructors_ok_paths() -> None:
  """Verify all upstream and native identifier smart constructors return `Ok` on valid inputs."""
  nid_res = parse_node_id("node_0")
  assert isinstance(nid_res, Ok)
  nid: NodeId = nid_res.value
  assert nid == "node_0"

  op_name_res = parse_op_name("Add")
  assert isinstance(op_name_res, Ok)
  op_name: OpName = op_name_res.value
  assert op_name == "Add"

  dom_res = parse_domain_name("ai.onnx")
  assert isinstance(dom_res, Ok)
  dom: DomainName = dom_res.value
  assert dom == "ai.onnx"

  default_dom_res = parse_domain_name("")
  assert isinstance(default_dom_res, Ok)
  assert default_dom_res.value == ""

  ssa_res = parse_ssa_name("%v0")
  assert isinstance(ssa_res, Ok)
  ssa: SsaValueName = ssa_res.value
  assert ssa == "%v0"

  axis_res = parse_mesh_axis_name("data")
  assert isinstance(axis_res, Ok)
  axis: MeshAxisName = axis_res.value
  assert axis == "data"

  fw_res = parse_framework_id("  Torch  ")
  assert isinstance(fw_res, Ok)
  fw: FrameworkId = fw_res.value
  assert fw == "torch"

  api_res = parse_api_path("  torch.nn.Linear  ")
  assert isinstance(api_res, Ok)
  api: ApiPath = api_res.value
  assert api == "torch.nn.Linear"

  cat_res = parse_category_name("  neural  ")
  assert isinstance(cat_res, Ok)
  cat: CategoryName = cat_res.value
  assert cat == "neural"

  digest = compute_sha256_hex(b"switcheroo")
  sha_res = parse_sha256_hex(str(digest))
  assert isinstance(sha_res, Ok)
  sha: Sha256Hex = sha_res.value
  assert sha == digest

  ver_res = parse_snapshot_version("  2.5.0  ")
  assert isinstance(ver_res, Ok)
  ver: SnapshotVersion = ver_res.value
  assert ver == "2.5.0"

  sym_res = parse_symbol_path("  torch.nn.functional.relu  ")
  assert isinstance(sym_res, Ok)
  sym: SymbolPath = sym_res.value
  assert sym == "torch.nn.functional.relu"

  aop_res = parse_abstract_op_id("  Linear  ")
  assert isinstance(aop_res, Ok)
  aop: AbstractOpId = aop_res.value
  assert aop == "Linear"

  plug_res = parse_plugin_name("  topk_rewriter  ")
  assert isinstance(plug_res, Ok)
  plug: PluginName = plug_res.value
  assert plug == "topk_rewriter"

  backend_res = parse_compiler_backend_key("  webgpu  ")
  assert isinstance(backend_res, Ok)
  backend: CompilerBackendKey = backend_res.value
  assert backend == "webgpu"

  pass_res = parse_pass_name("  constant_folding_pass  ")
  assert isinstance(pass_res, Ok)
  p_name: PassName = pass_res.value
  assert p_name == "constant_folding_pass"


@pytest.mark.parametrize(
  "raw_value",
  [
    "",
    "   ",
    chr(9) + chr(10),
  ],
)
def test_smart_constructors_err_on_blank_identifiers(raw_value: str) -> None:
  """Verify invalid empty or whitespace-only identifiers return `Err` without raising exceptions.

  Args:
      raw_value: Empty or whitespace-only string tested against each constructor.
  """
  assert isinstance(parse_node_id(""), Err)
  assert isinstance(parse_op_name(""), Err)
  assert isinstance(parse_ssa_name(""), Err)
  assert isinstance(parse_mesh_axis_name(""), Err)
  if raw_value:
    assert isinstance(parse_domain_name(raw_value), Err)

  fw_err = parse_framework_id(raw_value)
  assert isinstance(fw_err, Err)
  assert isinstance(fw_err.error, IdentifierValidationFault)

  assert isinstance(parse_api_path(raw_value), Err)
  assert isinstance(parse_category_name(raw_value), Err)
  assert isinstance(parse_sha256_hex(raw_value), Err)
  assert isinstance(parse_snapshot_version(raw_value), Err)
  assert isinstance(parse_symbol_path(raw_value), Err)

  aop_err = parse_abstract_op_id(raw_value)
  assert isinstance(aop_err, Err)
  assert isinstance(aop_err.error, IdentifierParseError)

  assert isinstance(parse_plugin_name(raw_value), Err)
  assert isinstance(parse_compiler_backend_key(raw_value), Err)
  assert isinstance(parse_pass_name(raw_value), Err)


def test_native_smart_constructors_reject_internal_whitespace() -> None:
  """Verify native token smart constructors return `Err(IdentifierParseError)` on internal whitespace."""
  for parser in (
    parse_abstract_op_id,
    parse_plugin_name,
    parse_compiler_backend_key,
    parse_pass_name,
  ):
    res = parser("bad identifier")
    assert isinstance(res, Err)
    assert "internal whitespace" in res.error.reason


@typing.runtime_checkable
class _AlphaProtocol(typing.Protocol):
  """Sample `@runtime_checkable` protocol for mock protocol helper tests."""

  def alpha(self) -> int:
    """Return sample integer.

    Returns:
        Integer value.
    """
    ...


def test_mock_and_protocol_attr_helpers() -> None:
  """Verify `is_mock_with_attr` and `has_protocol_attrs` across real classes and `MagicMock`."""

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
  plain_mock = MagicMock()
  assert has_protocol_attrs(plain_mock, "alpha") is False
  plain_mock.alpha = lambda: 1
  assert has_protocol_attrs(plain_mock, "alpha") is True
