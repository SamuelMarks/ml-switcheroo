"""Comprehensive Phase 4 unit & E2E tests covering all 9 remediated plugins."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import libcst as cst
import pytest

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, OpType
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.core.hooks import HookContext, PluginMetadataValue
from ml_switcheroo.exceptions import PluginExecutionError
from ml_switcheroo.plugins.auto_fsdp_wrapper import wrap_with_sharding
from ml_switcheroo.plugins.batch_norm import _extract_numeric_literal, _is_strict_mode, transform_batch_norm_init
from ml_switcheroo.plugins.in_top_k_plugin import _resolve_target_framework, in_top_k_plugin
from ml_switcheroo.plugins.inplace_unroll import _resolve_zeros_like_api, unroll_inplace_ops
from ml_switcheroo.plugins.mlx_optimizers import transform_mlx_optimizer_step
from ml_switcheroo.plugins.optimizer_step import strip_zero_grad, transform_optimizer_init, transform_optimizer_step
from ml_switcheroo.plugins.schedulers import transform_scheduler_init
from ml_switcheroo.plugins.state_flag_injection import capture_eval_state
from ml_switcheroo.plugins.topk import transform_topk
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.schema import PluginTraits


def _render_expr(node: cst.CSTNode | cst.FlattenSentinel[cst.BaseStatement]) -> str:
  """Render a LibCST expression node to stripped Python code.

  Args:
      node: Expression CST node.

  Returns:
      Rendered Python expression string.
  """
  assert isinstance(node, cst.BaseExpression)
  return cst.Module(body=[cst.SimpleStatementLine(body=[cst.Expr(value=node)])]).code.strip()


def test_zero_grad_and_eval_never_emit_callable_none_and_steps_report_failure() -> None:
  """Verify `strip_zero_grad` and `capture_eval_state` emit `None`, and step hooks call `report_failure`."""
  failures: list[tuple[str, str | None]] = []
  ctx = HookContext(semantics=None, config=RuntimeConfig(source_framework="torch", target_framework="jax"))
  ctx.bind_diagnostic_reporters(
    failure_reporter=lambda r, h: failures.append((r, h)),
    warning_reporter=lambda _w: None,
  )

  zg_node = cst.ensure_type(cst.parse_expression("optimizer.zero_grad()"), cst.Call)
  assert _render_expr(strip_zero_grad(zg_node, ctx)) == "None"

  ev_node = cst.ensure_type(cst.parse_expression("model.eval()"), cst.Call)
  assert _render_expr(capture_eval_state(ev_node, ctx)) == "None"

  step_node = cst.ensure_type(cst.parse_expression("optimizer.step()"), cst.Call)
  assert transform_optimizer_step(step_node, ctx) is step_node
  assert len(failures) == 1
  assert failures[0][1] is not None

  mlx_step = transform_mlx_optimizer_step(step_node, ctx)
  assert isinstance(mlx_step, cst.Call)
  assert len(failures) == 2
  assert "optimizer.update(model, grads)" in (failures[1][1] or "")

  ctx.metadata["state_flag_injection"] = "corrupted"
  with pytest.raises(PluginExecutionError):
    capture_eval_state(ev_node, ctx)

  opt_scalar = cst.ensure_type(cst.parse_expression("Adam(0.001)"), cst.Call)
  assert "0.001" in _render_expr(transform_optimizer_init(opt_scalar, ctx))


def test_inplace_unroll_standalone_promotion_non_assignable_failure_and_zero_() -> None:
  """Verify standalone `x.add_(y) -> x = x + y`, `.zero_() -> zeros_like(x)`, and non-assignable failures."""
  failures: list[tuple[str, str | None]] = []
  ctx = HookContext(semantics=None, config=RuntimeConfig(source_framework="torch", target_framework="jax"))
  ctx.bind_diagnostic_reporters(
    failure_reporter=lambda r, h: failures.append((r, h)),
    warning_reporter=lambda _w: None,
  )

  # `.zero_()` across framework fallbacks and explicit lookup
  for fw, expected in (
    ("jax", "jnp.zeros_like(x)"),
    ("numpy", "np.zeros_like(x)"),
    ("keras", "keras.ops.zeros_like(x)"),
    ("tensorflow", "tf.zeros_like(x)"),
    ("mlx", "mx.zeros_like(x)"),
    ("mlir", "jnp.zeros_like(x)"),
    ("latex_dsl", "jnp.zeros_like(x)"),
  ):
    ctx_fw = HookContext(semantics=None, config=RuntimeConfig(source_framework="torch", target_framework=fw))
    zero_call = cst.ensure_type(cst.parse_expression("x.zero_()"), cst.Call)
    assert _render_expr(unroll_inplace_ops(zero_call, ctx_fw)) == expected

  mock_ctx = MagicMock(spec=HookContext)
  mock_ctx.lookup_api.return_value = "custom.zeros_like"
  assert _resolve_zeros_like_api(mock_ctx) == "custom.zeros_like"

  # Non-assignable receiver in `cst.Expr` reports failure
  bad_expr = cst.Expr(value=cst.ensure_type(cst.parse_expression("get_tensor().add_(y)"), cst.Call))
  assert unroll_inplace_ops(bad_expr, ctx) is bad_expr
  assert len(failures) == 1

  # Full E2E standalone statement promotion in `ASTEngine`
  e2e_res = ASTEngine.from_options(source="torch", target="jax").run("import torch\nx.add_(y)\nget_tensor().add_(y)\n")
  assert "x = x + y" in e2e_res.code
  assert EscapeHatch.START_MARKER in e2e_res.code


def test_schedulers_extract_traced_inline_and_explicit_lr_or_report_failure() -> None:
  """Verify `transform_scheduler_init` extracts traceable learning rates and flags untraceable variables."""
  failures: list[str] = []
  sem = MagicMock(spec=SemanticsManager)
  sem.resolve_variant.return_value = FrameworkVariant(
    api="optax.piecewise_constant_schedule",
    args={"step_size": "transition_steps", "gamma": "decay_rate"},
  )
  ctx = HookContext(semantics=sem, config=RuntimeConfig(source_framework="torch", target_framework="jax"))
  ctx.current_op_id = "StepLR"
  ctx.bind_diagnostic_reporters(
    failure_reporter=lambda r, _h: failures.append(r),
    warning_reporter=lambda _w: None,
  )

  # 1. Explicit `init_value=0.05` -> no failure
  c_explicit = cst.ensure_type(cst.parse_expression("StepLR(opt, step_size=10, init_value=0.05)"), cst.Call)
  assert "init_value=0.05" in _render_expr(transform_scheduler_init(c_explicit, ctx))
  assert len(failures) == 0

  # 2. Inline optimizer constructor with keyword `lr=0.002` and positional scalar `0.004` and literal `0.01`
  c_inline_kw = cst.ensure_type(cst.parse_expression("StepLR(Adam(p, lr=0.002), step_size=10)"), cst.Call)
  assert "init_value=0.002" in _render_expr(transform_scheduler_init(c_inline_kw, ctx))

  c_inline_pos = cst.ensure_type(cst.parse_expression("StepLR(SGD(p, 0.004), step_size=10)"), cst.Call)
  assert "init_value=0.004" in _render_expr(transform_scheduler_init(c_inline_pos, ctx))

  c_scalar = cst.ensure_type(cst.parse_expression("StepLR(0.01, step_size=10)"), cst.Call)
  assert "init_value=0.01" in _render_expr(transform_scheduler_init(c_scalar, ctx))

  c_inline_no_lr = cst.ensure_type(cst.parse_expression("StepLR(Adam(p), step_size=10)"), cst.Call)
  transform_scheduler_init(c_inline_no_lr, ctx)
  assert len(failures) == 1

  # 3. Metadata `traced_optimizer_lrs` lookup (including non-dict and non-CST fallbacks)
  c_traced = cst.ensure_type(cst.parse_expression("StepLR(my_opt, step_size=10)"), cst.Call)
  ctx.metadata["traced_optimizer_lrs"] = "invalid"
  transform_scheduler_init(c_traced, ctx)
  assert len(failures) == 2

  bad_map: dict[str, PluginMetadataValue] = {"my_opt": "not_cst"}
  ctx.metadata["traced_optimizer_lrs"] = bad_map
  transform_scheduler_init(c_traced, ctx)
  assert len(failures) == 3

  good_map: dict[str, PluginMetadataValue] = {"my_opt": cst.Float("0.003")}
  ctx.metadata["traced_optimizer_lrs"] = good_map
  assert "init_value=0.003" in _render_expr(transform_scheduler_init(c_traced, ctx))
  assert len(failures) == 3


def test_in_top_k_plugin_multi_target_dispatch() -> None:
  """Verify `in_top_k_plugin` emits target-native array operations across JAX, Keras, TF, MLX, and NumPy."""
  expr = cst.ensure_type(cst.parse_expression("in_top_k(preds, targets, 3)"), cst.Call)
  cases = [
    ("jax", "jax.lax.top_k", "jnp.any(jnp.expand_dims(targets, -1) == jax.lax.top_k(preds, 3)[1], axis=-1)"),
    (
      "keras",
      "keras.ops.top_k",
      "keras.ops.any(keras.ops.expand_dims(targets, -1) == keras.ops.top_k(preds, 3)[1], axis=-1)",
    ),
    (
      "tensorflow",
      "tf.math.top_k",
      "tf.reduce_any(tf.expand_dims(targets, -1) == tf.math.top_k(preds, 3).indices, axis=-1)",
    ),
    ("mlx", "mx.topk", "mx.any(mx.expand_dims(targets, -1) == mx.topk(preds, 3)[1], axis=-1)"),
    ("numpy", "np_topk", "np.any(np.expand_dims(targets, -1) == np_topk(preds, 3)[1], axis=-1)"),
  ]
  for fw, topk_api, expected in cases:
    sem = MagicMock(spec=SemanticsManager)
    sem.resolve_variant.return_value = FrameworkVariant(api=topk_api)
    sem.get_framework_config.return_value = {"plugin_traits": PluginTraits(has_numpy_compatible_arrays=True)}
    ctx = HookContext(semantics=sem, config=RuntimeConfig(source_framework="torch", target_framework=fw))
    assert _render_expr(in_top_k_plugin(expr, ctx)) == expected

  class _TargetOnlyCtx:
    """Minimal context carrying only `target_framework`."""

    def __init__(self, target_framework: str) -> None:
      """Initialize `_TargetOnlyCtx`.

      Args:
          target_framework: Target framework string.
      """
      self.target_framework = target_framework

  class _NoneCfgCtx:
    """Minimal context carrying `_runtime_config = None` and `target_framework`.

    Attributes:
        target_framework: Fallback target framework identifier.
    """

    _runtime_config: RuntimeConfig | None = None
    target_framework: str = "jax"

  assert _resolve_target_framework(_TargetOnlyCtx("jax")) == "jax"
  assert _resolve_target_framework(_TargetOnlyCtx("")) is None
  assert _resolve_target_framework(_NoneCfgCtx()) == "jax"


def test_topk_largest_false_dynamic_largest_and_axis_permutation() -> None:
  """Verify `transform_topk` handles `largest=False`, dynamic `largest`, `dim=-1`, and `dim != -1`."""
  failures: list[str] = []
  sem = MagicMock(spec=SemanticsManager)
  sem.resolve_variant.return_value = FrameworkVariant(api="jax.lax.top_k")
  ctx = HookContext(semantics=sem, config=RuntimeConfig(source_framework="torch", target_framework="jax"))
  ctx.bind_diagnostic_reporters(
    failure_reporter=lambda r, _h: failures.append(r),
    warning_reporter=lambda _w: None,
  )

  # largest=False + dim=1 -> swapaxes & negation
  c_small_axis = cst.ensure_type(cst.parse_expression("torch.topk(x, 3, dim=1, largest=False)"), cst.Call)
  out_small = _render_expr(transform_topk(c_small_axis, ctx))
  assert "-jnp.swapaxes(x, 1, -1)" in out_small
  assert "jnp.swapaxes(-_v, 1, -1)" in out_small
  assert "jnp.swapaxes(_i, 1, -1)" in out_small

  # dim=-1 -> stripped cleanly without swapaxes
  c_last_axis = cst.ensure_type(cst.parse_expression("torch.topk(x, 3, dim=-1, largest=True)"), cst.Call)
  out_last = _render_expr(transform_topk(c_last_axis, ctx))
  assert "swapaxes" not in out_last
  assert "*jax.lax.top_k(x, 3)" in out_last

  # Dynamic `largest=flag` -> reports escape-hatch failure
  c_dyn = cst.ensure_type(cst.parse_expression("torch.topk(x, 3, largest=flag)"), cst.Call)
  transform_topk(c_dyn, ctx)
  assert len(failures) == 1

  # Empty args edge case, nested module attribute receiver, object attribute receiver, and largest=False without dim
  c_empty = cst.ensure_type(cst.parse_expression("torch.topk()"), cst.Call)
  assert "jax.lax.top_k()" in _render_expr(transform_topk(c_empty, ctx))

  c_nested_mod = cst.ensure_type(cst.parse_expression("tf.math.top_k(x, 3)"), cst.Call)
  assert "*jax.lax.top_k(x, 3)" in _render_expr(transform_topk(c_nested_mod, ctx))

  c_obj_attr = cst.ensure_type(cst.parse_expression("self.buf.topk(3, largest=False)"), cst.Call)
  out_obj = _render_expr(transform_topk(c_obj_attr, ctx))
  assert "jax.lax.top_k(-self.buf, 3)" in out_obj
  assert "swapaxes" not in out_obj

  c_two_pos = cst.ensure_type(cst.parse_expression("helper.topk(x, 3)"), cst.Call)
  assert "*jax.lax.top_k(x, 3)" in _render_expr(transform_topk(c_two_pos, ctx))

  c_bare_fn = cst.ensure_type(cst.parse_expression("topk(x, 3)"), cst.Call)
  assert "*jax.lax.top_k(x, 3)" in _render_expr(transform_topk(c_bare_fn, ctx))


def test_batch_norm_init_momentum_complement_and_dynamic_strict_failure() -> None:
  """Verify `transform_batch_norm_init` converts `momentum` to `1.0 - momentum` and flags dynamic strict mode."""
  assert _extract_numeric_literal(cst.Float("0.1")) == 0.1
  assert _extract_numeric_literal(cst.UnaryOperation(operator=cst.Minus(), expression=cst.Float("0.2"))) == -0.2
  assert _extract_numeric_literal(cst.Name("m")) is None

  class _NoCfgCtx:
    """Minimal dummy context lacking `_runtime_config`."""

  assert _is_strict_mode(_NoCfgCtx()) is False

  failures: list[str] = []
  sem = MagicMock(spec=SemanticsManager)
  sem.resolve_variant.return_value = FrameworkVariant(api="flax.nnx.BatchNorm")
  ctx = HookContext(
    semantics=sem,
    config=RuntimeConfig(source_framework="torch", target_framework="flax_nnx", strict_mode=True),
  )
  ctx.current_op_id = "BatchNorm2d"
  ctx.bind_diagnostic_reporters(
    failure_reporter=lambda r, _h: failures.append(r),
    warning_reporter=lambda _w: None,
  )

  lit_call = cst.ensure_type(cst.parse_expression("nn.BatchNorm2d(32, momentum=0.1, eps=1e-5)"), cst.Call)
  assert _render_expr(transform_batch_norm_init(lit_call, ctx)) == "flax.nnx.BatchNorm(32, momentum=0.9, eps=1e-5)"
  assert len(failures) == 0

  dyn_call = cst.ensure_type(cst.parse_expression("nn.BatchNorm2d(32, momentum=mom)"), cst.Call)
  assert _render_expr(transform_batch_norm_init(dyn_call, ctx)) == "flax.nnx.BatchNorm(32, momentum=1.0 - mom)"
  assert len(failures) == 1

  ctx_non_strict = HookContext(
    semantics=None,
    config=RuntimeConfig(source_framework="torch", target_framework="flax_nnx", strict_mode=False),
  )
  assert _render_expr(transform_batch_norm_init(dyn_call, ctx_non_strict)) == "nn.BatchNorm2d(32, momentum=1.0 - mom)"


def test_auto_fsdp_wrapper_mesh_json_settings_and_missing_spec_failure(tmp_path: Path) -> None:
  """Verify `wrap_with_sharding` loads `mesh.json` / `plugin_settings` or reports missing-spec failure.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  op_def = OperationDef(
    operation="Dense",
    description="Dense Layer",
    op_type=OpType.CLASS,
    sharding_supported=True,
    variants={},
  )
  sem = MagicMock()
  sem.get_operation.return_value = op_def
  sem.get_framework_config.return_value = {"plugin_traits": {"sharding_wrapper_api": "jax.experimental.pjit.pjit"}}
  node = cst.ensure_type(cst.parse_expression("Dense(16)"), cst.Call)

  # 1. Missing spec -> reports failure
  failures: list[str] = []
  ctx_missing = HookContext(semantics=sem, config=RuntimeConfig(source_framework="torch", target_framework="jax"))
  ctx_missing.current_op_id = "Dense"
  ctx_missing.bind_diagnostic_reporters(
    failure_reporter=lambda r, _h: failures.append(r),
    warning_reporter=lambda _w: None,
  )
  res_missing = wrap_with_sharding(node, ctx_missing)
  assert _render_expr(res_missing) == "jax.experimental.pjit.pjit(Dense(16))"
  assert len(failures) == 1

  # 2. `mesh.json` + `plugin_settings` override + invalid syntax skip + broken JSON graceful fallback
  mesh_file = tmp_path / "mesh.json"
  mesh_file.write_text(
    json.dumps({"in_shardings": "PartitionSpec('data')", "out_shardings": "def *bad*"}),
    encoding="utf-8",
  )
  cfg_mesh = RuntimeConfig(
    source_framework="torch",
    target_framework="jax",
    plugin_settings={
      "mesh_config": str(mesh_file),
      "out_axis_resources": "PartitionSpec('model')",
    },
  )
  ctx_mesh = HookContext(semantics=sem, config=cfg_mesh)
  ctx_mesh.current_op_id = "Dense"
  res_mesh = wrap_with_sharding(node, ctx_mesh)
  rendered_mesh = _render_expr(res_mesh)
  assert "in_shardings=PartitionSpec('data')" in rendered_mesh
  assert "out_axis_resources=PartitionSpec('model')" in rendered_mesh

  bad_json = tmp_path / "bad.json"
  bad_json.write_text("{broken json", encoding="utf-8")
  ctx_bad_json = HookContext(
    semantics=sem,
    config=RuntimeConfig(
      source_framework="torch", target_framework="jax", plugin_settings={"mesh_config": str(bad_json)}
    ),
  )
  ctx_bad_json.current_op_id = "Dense"
  assert _render_expr(wrap_with_sharding(node, ctx_bad_json)) == "jax.experimental.pjit.pjit(Dense(16))"

  non_dict_json = tmp_path / "list.json"
  non_dict_json.write_text("[1, 2]", encoding="utf-8")
  ctx_list_json = HookContext(
    semantics=sem,
    config=RuntimeConfig(
      source_framework="torch",
      target_framework="jax",
      plugin_settings={"mesh_config": str(non_dict_json)},
    ),
  )
  ctx_list_json.current_op_id = "Dense"
  assert _render_expr(wrap_with_sharding(node, ctx_list_json)) == "jax.experimental.pjit.pjit(Dense(16))"

  ctx_missing_file = HookContext(
    semantics=sem,
    config=RuntimeConfig(
      source_framework="torch",
      target_framework="jax",
      plugin_settings={"mesh_config": str(tmp_path / "does_not_exist.json")},
    ),
  )
  ctx_missing_file.current_op_id = "Dense"
  assert _render_expr(wrap_with_sharding(node, ctx_missing_file)) == "jax.experimental.pjit.pjit(Dense(16))"

  ctx_blank_mesh = HookContext(
    semantics=sem,
    config=RuntimeConfig(
      source_framework="torch",
      target_framework="jax",
      plugin_settings={"mesh_config": "   "},
    ),
  )
  ctx_blank_mesh.current_op_id = "Dense"
  assert _render_expr(wrap_with_sharding(node, ctx_blank_mesh)) == "jax.experimental.pjit.pjit(Dense(16))"
