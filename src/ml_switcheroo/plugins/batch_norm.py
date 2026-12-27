"""Plugin for Functionalizing Batch Normalization (State Unwrapping).

Addresses the semantic mismatch between:
1.  **PyTorch (In-Place)**: `y = bn(x)`. Updates `running_mean`/`var` attributes on `bn` silently.
2.  **Functional Frameworks (JAX)**: `y, new_state = bn(x, mutable=['batch_stats'])`.

This plugin:
1.  Injects specific kwargs (`use_running_average`, `mutable`).
2.  Adapts the return value to fit into an expression context by selecting the output tensor `[0]`.

Decoupling Update:
Checks `traits.requires_functional_state` instead of hardcoding target frameworks.
"""

import typing

import libcst as cst

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.hooks import HookContext, register_hook


@typing.runtime_checkable
class _RuntimeConfigBearingContext(typing.Protocol):
  """Protocol for hook contexts exposing ``_runtime_config``.

  Attributes:
      _runtime_config: Optional ``RuntimeConfig`` instance.
  """

  _runtime_config: RuntimeConfig | None


@typing.runtime_checkable
class _HookContextStubProtocol(typing.Protocol):
  """Marker protocol satisfied by minimal hook context test doubles."""


def _is_strict_mode(ctx: HookContext | _RuntimeConfigBearingContext | _HookContextStubProtocol) -> bool:
  """Return whether ``strict_mode`` is enabled on ``ctx`` safely.

  Args:
      ctx: Active ``HookContext`` or mock context.

  Returns:
      ``True`` if ``ctx._runtime_config.strict_mode`` is truthy.
  """
  if isinstance(ctx, _RuntimeConfigBearingContext):
    cfg = ctx._runtime_config
    return isinstance(cfg, RuntimeConfig) and bool(cfg.strict_mode)
  return False


def _extract_numeric_literal(expr: cst.BaseExpression) -> float | None:
  """Parse a non-negative or negated numeric CST literal into a ``float``.

  Args:
      expr: Candidate CST expression.

  Returns:
      Parsed ``float`` if ``expr`` is a numeric literal, otherwise ``None``.
  """
  if isinstance(expr, (cst.Float, cst.Integer)):
    return float(expr.value)
  if (
    isinstance(expr, cst.UnaryOperation)
    and isinstance(expr.operator, cst.Minus)
    and isinstance(expr.expression, (cst.Float, cst.Integer))
  ):
    return -float(expr.expression.value)
  return None


@register_hook("batch_norm_init")
def transform_batch_norm_init(node: cst.Call, ctx: HookContext) -> cst.Call:
  """Convert PyTorch ``momentum`` (`0.1`) to decay ``1.0 - momentum`` (`0.9`) on BatchNorm constructors.

  Reports an escape-hatch failure via ``ctx.report_failure`` when ``momentum`` is a dynamic
  non-literal expression and ``strict_mode`` is enabled.

  Args:
      node: Original BatchNorm constructor ``cst.Call`` node.
      ctx: Active ``HookContext``.

  Returns:
      Updated ``cst.Call`` with converted ``momentum`` decay parameter.
  """
  target_api = ctx.lookup_api(ctx.current_op_id) if ctx.current_op_id else None
  from ml_switcheroo.plugins.utils import create_dotted_name

  new_func = create_dotted_name(target_api) if target_api else node.func
  new_args: list[cst.Arg] = []

  for arg in node.args:
    if arg.keyword is not None and arg.keyword.value == "momentum":
      lit_val = _extract_numeric_literal(arg.value)
      if lit_val is not None:
        decay = round(1.0 - lit_val, 6)
        new_args.append(arg.with_changes(value=cst.Float(str(decay))))
      else:
        if _is_strict_mode(ctx):
          ctx.report_failure(
            "Dynamic BatchNorm 'momentum' expression cannot be verified statically as decay `1.0 - momentum`.",
            hint="Pass a literal momentum or compute `1.0 - momentum` explicitly.",
          )
        complement = cst.BinaryOperation(
          left=cst.Float("1.0"),
          operator=cst.Subtract(
            whitespace_before=cst.SimpleWhitespace(" "),
            whitespace_after=cst.SimpleWhitespace(" "),
          ),
          right=arg.value,
        )
        new_args.append(arg.with_changes(value=complement))
      continue
    new_args.append(arg)

  return node.with_changes(func=new_func, args=new_args)


@register_hook("batch_norm_unwrap")
def transform_batch_norm(node: cst.Call, ctx: HookContext) -> cst.CSTNode:
  """Transform Wraps BatchNorm calls to handle functional state returns.

  Transformation:
      Input:  `self.bn1(x)`
      Output: `self.bn1(x, use_running_average=not training, mutable=['batch_stats'])[0]`

  Logic:
      1.  **Capability Check**: Verifies if the target framework requires
          functional state processing via `plugin_traits.requires_functional_state`.
      2.  **Mode Switching**: Injects `use_running_average=not training`.
      3.  **Mutability**: Injects `mutable=['batch_stats']`.
      4.  **Unwrapping**: Applies `[0]` subscript to return just the tensor.

  Args:
      node: The original CST Call node.
      ctx: Hook Context containing target framework metadata.

  Returns:
      A CST Subscript node representing the tensor output of the BN call.

  """
  # 0. Capability Check
  if not ctx.plugin_traits.requires_functional_state:
    return node

  # 1. Prepare Arguments
  new_args = list(node.args)

  # 1a. Inject 'use_running_average'
  # Pattern: use_running_average = not training
  # Check if user manually supplied it first
  if not any(a.keyword and a.keyword.value == "use_running_average" for a in new_args):
    # Ensure previous arg has comma
    if new_args and new_args[-1].comma == cst.MaybeSentinel.DEFAULT:
      new_args[-1] = new_args[-1].with_changes(comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")))

    not_training_expr = cst.UnaryOperation(operator=cst.Not(), expression=cst.Name("training"))

    new_args.append(
      cst.Arg(
        keyword=cst.Name("use_running_average"),
        value=not_training_expr,
        equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace(" ")),
      )
    )

  # 1b. Inject 'mutable'
  # Pattern: mutable=['batch_stats']
  if not any(a.keyword and a.keyword.value == "mutable" for a in new_args):
    # Ensure previous arg has comma
    if new_args and new_args[-1].comma == cst.MaybeSentinel.DEFAULT:
      new_args[-1] = new_args[-1].with_changes(comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")))

    batch_stats_list = cst.List(elements=[cst.Element(value=cst.SimpleString("'batch_stats'"))])

    new_args.append(
      cst.Arg(
        keyword=cst.Name("mutable"),
        value=batch_stats_list,
        equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace(" ")),
      )
    )

  # 2. Reconstruct Call
  stateful_call = node.with_changes(args=new_args)

  # 3. Wrap in Subscript [0]
  # We select the first element (the output tensor)
  # The second element (the collection updates) is discarded in this AST replacement
  return cst.Subscript(value=stateful_call, slice=[cst.SubscriptElement(slice=cst.Index(value=cst.Integer("0")))])
