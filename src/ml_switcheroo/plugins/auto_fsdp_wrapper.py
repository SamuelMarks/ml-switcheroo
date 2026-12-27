"""Automatic Fully Sharded Data Parallel (FSDP) and PJIT Wrapper Plugin.

This plugin automatically handles the injection of distributed sharding primitives
like PyTorch's FSDP or JAX's `pjit`/`shard_map` into the translated AST. It relies
on a user-provided `mesh.json` configuration, parsing it to inject logical axis bindings.
"""

import json
import typing
from pathlib import Path

import libcst as cst

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.hooks import HookContext, register_hook
from ml_switcheroo.plugins.utils import create_dotted_name


class _OperationGetterProtocol(typing.Protocol):
  """Protocol for semantics objects providing `get_operation`."""

  def get_operation(self, op_id: str) -> "_ShardingOpProtocol | None":
    """Retrieve operation definition by ID.

    Args:
        op_id: Operation identifier.

    Returns:
        Operation definition object.
    """
    ...


@typing.runtime_checkable
class _ShardingOpProtocol(typing.Protocol):
  """Protocol for operation definitions exposing `sharding_supported`.

  Attributes:
      sharding_supported: The sharding supported (`bool`).
  """

  sharding_supported: bool


if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


def _is_op_getter(
  obj: "SemanticsManager | _OperationGetterProtocol | None",
) -> typing.TypeGuard[_OperationGetterProtocol]:
  """Check if `obj` is a non-None semantics object providing `get_operation`.

  Args:
      obj: Candidate semantics object.

  Returns:
      True if non-None.
  """
  return obj is not None


def _try_parse_sharding_arg(kw: str, expr_str: str) -> cst.Arg | None:
  """Parse a single sharding specification expression into a keyword ``cst.Arg``.

  Args:
      kw: Target sharding keyword name.
      expr_str: Python expression string representing the ``PartitionSpec``.

  Returns:
      Parsed keyword ``cst.Arg`` node, or ``None`` on syntax error.
  """
  try:
    expr_node = cst.parse_expression(expr_str)
    return cst.Arg(
      keyword=cst.Name(kw),
      equal=cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace("")),
      value=expr_node,
    )
  except cst.ParserSyntaxError:
    return None


def _extract_pjit_sharding_kwargs(ctx: HookContext) -> list[cst.Arg]:
  """Load ``in_shardings`` / ``out_shardings`` arguments from ``plugin_settings`` or ``mesh.json``.

  Args:
      ctx: Active ``HookContext``.

  Returns:
      List of keyword ``cst.Arg`` nodes, or empty list when no sharding spec is configured.
  """
  cfg = ctx._runtime_config
  if not isinstance(cfg, RuntimeConfig) or not cfg.plugin_settings:
    return []

  settings = cfg.plugin_settings
  spec_pairs: list[tuple[str, str]] = []
  mesh_cfg = settings.get("mesh_config")
  if isinstance(mesh_cfg, str) and mesh_cfg.strip():
    mesh_path = Path(mesh_cfg)
    if mesh_path.is_file():
      try:
        loaded = json.loads(mesh_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
          for kw in ("in_shardings", "out_shardings", "in_axis_resources", "out_axis_resources"):
            raw_v = loaded.get(kw)
            if isinstance(raw_v, str) and raw_v.strip():
              spec_pairs.append((kw, raw_v.strip()))
      except (OSError, ValueError, TypeError):
        pass

  for kw in ("in_shardings", "out_shardings", "in_axis_resources", "out_axis_resources"):
    raw_s = settings.get(kw)
    if isinstance(raw_s, str) and raw_s.strip() and all(k != kw for k, _ in spec_pairs):
      spec_pairs.append((kw, raw_s.strip()))

  built: list[cst.Arg] = []
  for kw, expr_str in spec_pairs:
    parsed_arg = _try_parse_sharding_arg(kw, expr_str)
    if parsed_arg is not None:
      built.append(parsed_arg)
  return built


@register_hook("auto_fsdp_wrapper")
def wrap_with_sharding(node: cst.Call, ctx: HookContext) -> cst.Call | cst.BaseExpression:
  """Wrap module instantiations in distributed sharding primitives based on target framework.

  If the target is PyTorch, it wraps the layer instantiation in FSDP.
  If the target is JAX/Flax, it uses pjit mappings.

  This function reads `ctx.op_def.sharding_supported` and only wraps if
  sharding is enabled and the hardware topology warrants it.

  Args:
      node: The CST Call node (e.g., `nn.Linear(...)`).
      ctx: Hook context providing access to the current operation traits.

  Returns:
      A wrapped CST Call node. For example, `FSDP(nn.Linear(...), mesh=mesh)`.

  """
  # 1. Ensure the operation supports sharding conceptually
  op_def = None
  if ctx.current_op_id and _is_op_getter(ctx.semantics):
    op_def = ctx.semantics.get_operation(ctx.current_op_id)

  if not (isinstance(op_def, _ShardingOpProtocol) and op_def.sharding_supported):
    return node

  # 2. Extract sharding configuration from traits
  sharding_api = ctx.plugin_traits.sharding_wrapper_api
  if not sharding_api:
    return node

  # 3. Apply appropriate sharding wrapper
  wrapper_func = create_dotted_name(sharding_api)

  if "fsdp" in sharding_api.lower():
    # Wrap: FSDP(node, use_orig_params=True)
    args = [
      cst.Arg(value=node),
      cst.Arg(
        keyword=cst.Name("use_orig_params"),
        equal=cst.AssignEqual(cst.SimpleWhitespace(""), cst.SimpleWhitespace("")),
        value=cst.Name("True"),
      ),
    ]
    return cst.Call(func=wrapper_func, args=args)

  if "pjit" in sharding_api.lower():
    sharding_kwargs = _extract_pjit_sharding_kwargs(ctx)
    if not sharding_kwargs:
      ctx.report_failure(
        "Missing sharding specification ('in_shardings'/'out_shardings' or 'mesh_config') for pjit.",
        hint="Provide `in_shardings`/`out_shardings` or `mesh_config='mesh.json'` in plugin_settings.",
      )
      return cst.Call(func=wrapper_func, args=[cst.Arg(value=node)])

    pjit_args: list[cst.Arg] = [
      cst.Arg(value=node, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
      *sharding_kwargs,
    ]
    return cst.Call(func=wrapper_func, args=pjit_args)

  # Return unmodified if no logic matches
  return node
