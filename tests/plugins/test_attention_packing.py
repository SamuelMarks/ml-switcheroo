"""Test suite for the Attention Packing module."""

from unittest.mock import MagicMock

import libcst as cst
import pytest

from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.plugins.attention_packing import repack_attn_flax, repack_attn_keras, repack_attn_torch


@pytest.fixture
def mock_ctx() -> MagicMock:
  """Create a configured `MagicMock` fixture for attention packing tests.

  Returns:
      Configured `mock_ctx` fixture value (MagicMock).
  """
  ctx = MagicMock(spec=HookContext)
  ctx.lookup_api.return_value = "target.Attention"
  return ctx


def parse_call_node(code: str) -> cst.Call:
  """Parses call node.

  Args:
      code: Python or DSL source code string to parse or transpile.

  Returns:
      Resulting `cst.Call` from parse call node.

  Raises:
      ValueError: Raised intentionally during `parse_call_node` test execution.
  """
  tree = cst.parse_module(code)
  stmt = tree.body[0]
  if isinstance(stmt, cst.SimpleStatementLine):
    body = stmt.body[0]
    if isinstance(body, cst.Assign):
      return cst.ensure_type(body.value, cst.Call)
    if isinstance(body, cst.Expr):
      return cst.ensure_type(body.value, cst.Call)
  raise ValueError(f"Could not extract Call node from: {code}")


def to_code(node: cst.CSTNode) -> str:
  """Execute `Module` to support to code in attention packing tests.

  Args:
      node: CST or AST node under inspection or transformation.

  Returns:
      Resulting `str` from to code.
  """
  return cst.Module(body=[cst.SimpleStatementLine([cst.Expr(cst.ensure_type(node, cst.Call))])]).code


def test_keras_strategy_constructor_happy_path(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles keras strategy constructor happy path as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = "keras.layers.MultiHeadAttention"
  code: str = "m = torch.nn.MultiheadAttention(embed_dim=256, num_heads=8)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_keras(call_node, mock_ctx)
  res_code: str = to_code(res)
  assert "keras.layers.MultiHeadAttention" in res_code
  assert "key_dim=256" in res_code


def test_keras_strategy_constructor_missing_api_aborts(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles keras strategy constructor missing API aborts as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = None
  code: str = "m = torch.nn.MultiheadAttention(embed_dim=256, num_heads=8)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_keras(call_node, mock_ctx)
  assert res is call_node


def test_keras_strategy_forward(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` emits `(q,v,` for keras strategy forward.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k, v, attn_mask=m)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_keras(call_node, mock_ctx)
  res_code: str = to_code(res)
  clean: str = res_code.replace(" ", "")
  assert "(q,v," in clean
  assert "key=k" in clean
  assert "attention_mask=m" in clean
  assert "attn_mask" not in clean


def test_flax_strategy_constructor_happy_path(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles flax strategy constructor happy path as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = "flax.nnx.MultiHeadAttention"
  code: str = "m = MultiheadAttention(embed_dim=10, num_heads=2)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_flax(call_node, mock_ctx)
  res_code: str = to_code(res)
  assert "flax.nnx.MultiHeadAttention" in res_code


def test_flax_strategy_constructor_missing_api_aborts(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles flax strategy constructor missing API aborts as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = None
  code: str = "m = MultiheadAttention(embed_dim=10, num_heads=2)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_flax(call_node, mock_ctx)
  assert res is call_node


def test_flax_strategy_forward(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` emits `mask=m` for flax strategy forward.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k, v, key_padding_mask=m)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_flax(call_node, mock_ctx)
  res_code: str = to_code(res)
  assert "mask=m" in res_code
  assert "key_padding_mask" not in res_code


def test_torch_strategy_constructor_happy_path(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles torch strategy constructor happy path as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = "torch.nn.MultiheadAttention"
  code: str = "m = keras.layers.MultiHeadAttention(key_dim=256, in_features=128, dropout_rate=0.1, other_arg=1)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_torch(call_node, mock_ctx)
  res_code: str = to_code(res).replace(" ", "")
  assert "torch.nn.MultiheadAttention" in res_code
  assert "embed_dim=256" in res_code
  assert "embed_dim=128" in res_code
  assert "dropout=0.1" in res_code
  assert "other_arg=1" in res_code
  assert "batch_first=True" in res_code


def test_torch_strategy_constructor_with_batch_first(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles torch strategy constructor with batch first as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = "torch.nn.MultiheadAttention"
  code: str = "m = Attention(key_dim=256, batch_first=False)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_torch(call_node, mock_ctx)
  res_code: str = to_code(res).replace(" ", "")
  assert "batch_first=False" in res_code


def test_torch_strategy_constructor_missing_api(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles torch strategy constructor missing API as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = None
  code: str = "m = keras.layers.MultiHeadAttention(key_dim=256)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_torch(call_node, mock_ctx)
  assert res is call_node


def test_torch_strategy_forward(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` emits `(q,k,v` for torch strategy forward.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k, v, mask=m1, attention_mask=m2, other_arg=2)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_torch(call_node, mock_ctx)
  res_code: str = to_code(res).replace(" ", "")
  assert "(q,k,v" in res_code
  assert "attn_mask=m1" in res_code
  assert "attn_mask=m2" in res_code
  assert "other_arg=2" in res_code


def test_torch_strategy_forward_keras_style(mock_ctx: MagicMock) -> None:
  """Verifies PyTorch forward strategy repacks Keras keyword and positional styles.

  Args:
      mock_ctx: Mocked HookContext instance.
  """
  code2: str = "y = self.attn(q, key=k, v=v, attention_mask=m)"
  call_node2: cst.Call = parse_call_node(code2)
  res2: cst.CSTNode = repack_attn_torch(call_node2, mock_ctx)
  res_code2: str = to_code(res2).replace(" ", "")
  assert "(q,k,v,attn_mask=m)" in res_code2

  keras_pos_code: str = "y = self.attn(q, v, key=k, attention_mask=m)"
  keras_res: cst.CSTNode = repack_attn_torch(parse_call_node(keras_pos_code), mock_ctx)
  assert "(q,k,v,attn_mask=m)" in to_code(keras_res).replace(" ", "")

  self_attn_code: str = "y = self.attn(query=q, value=v)"
  self_res: cst.CSTNode = repack_attn_torch(parse_call_node(self_attn_code), mock_ctx)
  assert "(q,v,v)" in to_code(self_res).replace(" ", "")


def test_torch_strategy_forward_too_few_args(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles torch strategy forward too few args as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_torch(call_node, mock_ctx)
  assert res is call_node


def test_torch_constructor_fallback(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles torch constructor fallback as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = "torch.nn.MultiheadAttention"
  code: str = "m = Attention(256, 8)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_torch(call_node, mock_ctx)
  res_code: str = to_code(res).replace(" ", "")
  assert "torch.nn.MultiheadAttention(256,8,batch_first=True)" in res_code


def test_keras_strategy_constructor_positional(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles keras strategy constructor positional as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  mock_ctx.lookup_api.return_value = "keras.layers.MultiHeadAttention"
  code: str = "m = torch.nn.MultiheadAttention(256, num_heads=8)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_keras(call_node, mock_ctx)
  res_code: str = to_code(res)
  assert "256" in res_code


def test_keras_strategy_forward_positional_after_kwargs(mock_ctx: MagicMock) -> None:
  """Verify keras strategy forward positional after kwargs works as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k, v, 10)"
  call_node: cst.Call = parse_call_node(code)
  with pytest.raises(cst.CSTValidationError) as excinfo:
    repack_attn_keras(call_node, mock_ctx)
  assert "Cannot have positional argument after keyword argument" in str(excinfo.value)


def test_keras_strategy_forward_too_few_args(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles keras strategy forward too few args as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_keras(call_node, mock_ctx)
  assert res is call_node


def test_flax_strategy_forward_too_few_args(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles flax strategy forward too few args as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_flax(call_node, mock_ctx)
  assert res is call_node


def test_flax_strategy_forward_other_args(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` emits `10` for flax strategy forward other args.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k, v, 10, other_arg=2)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_flax(call_node, mock_ctx)
  res_code: str = to_code(res)
  assert "10" in res_code
  assert "other_arg=2" in res_code


def test_keras_strategy_forward_other_kwargs(mock_ctx: MagicMock) -> None:
  """Verify `parse_call_node` handles keras strategy forward other kwargs as expected.

  Args:
      mock_ctx: Mocked HookContext or RewriterContext instance.
  """
  code: str = "y = self.attn(q, k, v, other_arg=2)"
  call_node: cst.Call = parse_call_node(code)
  res: cst.CSTNode = repack_attn_keras(call_node, mock_ctx)
  res_code: str = to_code(res)
  assert "other_arg=2" in res_code


def test_attention_packing_pos_args() -> None:
  """Verify attention packing positional arguments for Keras and Torch."""
  node: cst.BaseExpression = cst.parse_expression("MultiheadAttention(a, b, c)")
  assert isinstance(node, cst.Call)
  ctx = MagicMock(spec=HookContext)
  ctx.current_op_id = None
  ctx.lookup_api.return_value = "tf.keras.layers.MultiHeadAttention"
  res_keras = repack_attn_keras(node, ctx)
  assert to_code(res_keras).strip() == "MultiheadAttention(a, c, key=b, )"

  ctx_torch = MagicMock(spec=HookContext)
  ctx_torch.current_op_id = None
  ctx_torch.lookup_api.return_value = "torch.nn.MultiheadAttention"
  res_torch = repack_attn_torch(node, ctx_torch)
  assert to_code(res_torch).strip() == "MultiheadAttention(a, b, c)"
