"""Perform plugin for in_top_k.

Checks if target indices are present in top_k(predictions).
"""

import typing

import libcst as cst

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.hooks import HookContext, register_hook
from ml_switcheroo.frameworks.base import get_adapter
from ml_switcheroo.plugins.utils import create_dotted_name


@typing.runtime_checkable
class _RuntimeConfigBearingContext(typing.Protocol):
  """Protocol for hook contexts exposing ``_runtime_config``.

  Attributes:
      _runtime_config: Optional ``RuntimeConfig`` instance.
  """

  _runtime_config: RuntimeConfig | None


@typing.runtime_checkable
class _TargetFrameworkBearingContext(typing.Protocol):
  """Protocol for hook contexts exposing ``target_framework``.

  Attributes:
      target_framework: Effective target framework identifier.
  """

  target_framework: str


def _resolve_target_framework(
  ctx: HookContext | _RuntimeConfigBearingContext | _TargetFrameworkBearingContext,
) -> str | None:
  """Extract the configured target framework string from ``ctx`` safely.

  Args:
      ctx: Active ``HookContext`` or mock context.

  Returns:
      Target framework identifier string or ``None``.
  """
  if isinstance(ctx, _RuntimeConfigBearingContext):
    cfg = ctx._runtime_config
    if isinstance(cfg, RuntimeConfig) and cfg.target_framework:
      return cfg.target_framework
  if isinstance(ctx, _TargetFrameworkBearingContext) and ctx.target_framework:
    return ctx.target_framework
  return None


@register_hook("in_top_k_plugin")
def in_top_k_plugin(node: cst.Call, ctx: HookContext) -> cst.CSTNode:
  """Plugin Transform Generic plugin for in_top_k.

  Checks if target indices are present in top_k(predictions).
  Typically translates in_top_k(predictions, targets, k) to
  `(targets.unsqueeze(-1) == top_k(predictions, k).indices).any(dim=-1)`.

  Args:
      node: The CST Call node representing the in_top_k operation to be
          processed.
      ctx: The hook context containing metadata, configuration, and translation
          environment details.

  Returns:
      The transformed CST node, or the original node if no transformation was
          applied.
  """
  if len(node.args) < 3:
    return node

  target_framework = _resolve_target_framework(ctx)
  topk_api = ctx.lookup_api("TopK")
  if not topk_api:
    if not target_framework or get_adapter(target_framework) is None or ctx.plugin_traits.has_numpy_compatible_arrays:
      return node
    topk_api = f"{target_framework}.topk"

  predictions = node.args[0].value
  targets = node.args[1].value
  k = node.args[2].value
  neg_one = cst.UnaryOperation(operator=cst.Minus(), expression=cst.Integer("1"))

  topk_call = cst.Call(
    func=create_dotted_name(topk_api),
    args=[
      cst.Arg(value=predictions, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
      cst.Arg(value=k),
    ],
  )

  fw_lower = (target_framework or "").lower()
  if fw_lower not in ("", "torch") and ctx.plugin_traits.has_numpy_compatible_arrays:
    if fw_lower in ("tensorflow", "tf"):
      expand_fn, any_fn, uses_indices_attr = "tf.expand_dims", "tf.reduce_any", True
    elif fw_lower == "keras":
      expand_fn, any_fn, uses_indices_attr = "keras.ops.expand_dims", "keras.ops.any", False
    elif fw_lower == "mlx":
      expand_fn, any_fn, uses_indices_attr = "mx.expand_dims", "mx.any", False
    elif fw_lower == "numpy":
      expand_fn, any_fn, uses_indices_attr = "np.expand_dims", "np.any", False
    else:
      expand_fn, any_fn, uses_indices_attr = "jnp.expand_dims", "jnp.any", False

    expanded_targets = cst.Call(
      func=create_dotted_name(expand_fn),
      args=[
        cst.Arg(value=targets, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
        cst.Arg(value=neg_one),
      ],
    )
    topk_idx: cst.BaseExpression = (
      cst.Attribute(value=topk_call, attr=cst.Name("indices"))
      if uses_indices_attr
      else cst.Subscript(value=topk_call, slice=[cst.SubscriptElement(slice=cst.Index(value=cst.Integer("1")))])
    )
    eq_comp = cst.Comparison(
      left=expanded_targets,
      comparisons=[
        cst.ComparisonTarget(
          operator=cst.Equal(
            whitespace_before=cst.SimpleWhitespace(" "),
            whitespace_after=cst.SimpleWhitespace(" "),
          ),
          comparator=topk_idx,
        )
      ],
    )
    return cst.Call(
      func=create_dotted_name(any_fn),
      args=[
        cst.Arg(value=eq_comp, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
        cst.Arg(
          keyword=cst.Name("axis"),
          equal=cst.AssignEqual(
            whitespace_before=cst.SimpleWhitespace(""),
            whitespace_after=cst.SimpleWhitespace(""),
          ),
          value=neg_one,
        ),
      ],
    )

  # PyTorch / non-NumPy-array target: (targets.unsqueeze(-1) == <topk_api>(predictions, k).indices).any(dim=-1)
  unsqueeze_call = cst.Call(
    func=cst.Attribute(value=targets, attr=cst.Name("unsqueeze")),
    args=[cst.Arg(value=neg_one)],
  )
  topk_indices = cst.Attribute(value=topk_call, attr=cst.Name("indices"))
  comparison = cst.Comparison(
    left=unsqueeze_call,
    comparisons=[
      cst.ComparisonTarget(
        operator=cst.Equal(
          whitespace_before=cst.SimpleWhitespace(" "),
          whitespace_after=cst.SimpleWhitespace(" "),
        ),
        comparator=topk_indices,
      )
    ],
    lpar=[cst.LeftParen()],
    rpar=[cst.RightParen()],
  )
  return cst.Call(
    func=cst.Attribute(value=comparison, attr=cst.Name("any")),
    args=[
      cst.Arg(
        keyword=cst.Name("dim"),
        equal=cst.AssignEqual(
          whitespace_before=cst.SimpleWhitespace(""),
          whitespace_after=cst.SimpleWhitespace(""),
        ),
        value=neg_one,
      )
    ],
  )
