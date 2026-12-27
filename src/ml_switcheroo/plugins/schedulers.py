"""Plugin for Learning Rate Scheduler Rewiring.

Addresses the architectural difference between:

1. PyTorch: `scheduler = StepLR(optimizer, step_size=30)` (Stateful object wrapping optimizer).
2. JAX/Optax: `schedule_fn = optax.piecewise_constant(...)` (Pure function passed to optimizer).

**Transformation**

1.  **Instantiation**:

    -   Detects specific Scheduler constructors via `scheduler_rewire`.
    -   Removes the `optimizer` argument (Arg 0).
    -   Maps hyperparameters to target equivalents using keys defined in the semantic map
        (e.g. `step_size` -> `transition_steps` for Optax or `decay_steps` for Keras).
    -   Changes the API call to the target factory declared in the Knowledge Base.
    -   Injects `init_value=1.0` (as partial schedule) or tries to preserve semantics.

2.  **Stepping**:

    -   Detects `scheduler.step()` via `scheduler_step_noop`.
    -   Replaces `scheduler.step()` with a no-op placeholder `None`.
"""

import libcst as cst

from ml_switcheroo.core.hooks import HookContext, PluginMetadataValue, register_hook
from ml_switcheroo.plugins.utils import create_dotted_name


def _safe_metadata(ctx: HookContext) -> dict[str, PluginMetadataValue] | None:
  """Return ``ctx._metadata`` when initialized as a ``dict``, else ``None`` for bare mocks.

  Args:
      ctx: Active ``HookContext`` or mock object.

  Returns:
      Mutable plugin metadata dictionary or ``None``.
  """
  raw_meta = ctx._metadata
  return raw_meta if isinstance(raw_meta, dict) else None


def _create_dotted_name(name_str: str) -> cst.BaseExpression:
  """Create a CST Attribute/Name node from a dotted string.

  Args:
      name_str: A dot-separated string representation of the target name
          (e.g., 'optax.exponential_decay').

  Returns:
      A LibCST expression node corresponding to the dotted name structure.
  """
  return create_dotted_name(name_str)


_INIT_LR_KEYWORDS = frozenset({"init_value", "initial_learning_rate", "initial_lr", "lr"})


def _extract_lr_from_optimizer_expr(expr: cst.BaseExpression) -> cst.BaseExpression | None:
  """Extract a learning-rate expression from an inline optimizer constructor or numeric literal.

  Args:
      expr: Optimizer argument expression passed to a PyTorch scheduler constructor.

  Returns:
      Extracted learning-rate ``cst.BaseExpression`` if traceable, else ``None``.
  """
  if isinstance(expr, (cst.Float, cst.Integer)):
    return expr
  if isinstance(expr, cst.Call):
    for arg in expr.args:
      if arg.keyword is not None and arg.keyword.value in ("lr", "learning_rate"):
        return arg.value
    if len(expr.args) >= 2 and expr.args[1].keyword is None and isinstance(expr.args[1].value, (cst.Float, cst.Integer)):
      return expr.args[1].value
  return None


def _resolve_initial_lr(
  opt_arg: cst.Arg | None,
  remaining_args: list[cst.Arg],
  ctx: HookContext,
) -> tuple[cst.BaseExpression, list[cst.Arg]]:
  """Resolve the initial learning rate for a functional schedule or report an escape-hatch diagnostic.

  Args:
      opt_arg: Stripped first argument (typically the optimizer reference), if present.
      remaining_args: Remaining scheduler constructor arguments.
      ctx: Active ``HookContext``.

  Returns:
      Tuple of ``(init_lr_expression, filtered_remaining_args)``.
  """
  filtered: list[cst.Arg] = []
  explicit_lr: cst.BaseExpression | None = None
  for arg in remaining_args:
    if arg.keyword is not None and arg.keyword.value in _INIT_LR_KEYWORDS:
      explicit_lr = arg.value
      continue
    filtered.append(arg)
  if explicit_lr is not None:
    return explicit_lr, filtered

  if opt_arg is not None:
    inline_lr = _extract_lr_from_optimizer_expr(opt_arg.value)
    if inline_lr is not None:
      return inline_lr, filtered
    meta = _safe_metadata(ctx)
    if isinstance(opt_arg.value, cst.Name) and meta is not None:
      traced_map = meta.get("traced_optimizer_lrs")
      if isinstance(traced_map, dict):
        traced_val = traced_map.get(opt_arg.value.value)
        if isinstance(traced_val, cst.BaseExpression):
          return traced_val, filtered

  ctx.report_failure(
    "Cannot infer initial learning rate for functional scheduler from imperative optimizer variable.",
    hint="Pass explicit `init_value=<base_lr>` to the schedule and pass the schedule into your optimizer.",
  )
  return cst.Float("1.0"), filtered


def _get_target_arg_name(ctx: HookContext, std_name: str, default: str) -> str:
  """Resolve the target keyword argument name.

  Checks the Semantic Knowledge Base (Variant Args) first, falls back to default.

  Args:
      ctx: The hook context containing current variant arguments mapping.
      std_name: The standard argument name in the source framework.
      default: The default argument name to fall back to if no variant mapping is found.

  Returns:
      The mapped target argument name or the default value.
  """
  if ctx.current_variant and ctx.current_variant.args:
    val = ctx.current_variant.args.get(std_name)
    return str(val) if val is not None else default
  return default


@register_hook("scheduler_rewire")
def transform_scheduler_init(node: cst.Call, ctx: HookContext) -> cst.CSTNode:
  """Transform Transforms Scheduler instantiation.

  Logic routes based on detected Operation ID in context (StepLR vs Cosine).
  Now fully decoupled: reads target API and argument names from `ctx`.

  Args:
      node: Original CST call representing the scheduler constructor.
      ctx: Hook context containing operation ID and metadata.

  Returns:
      Transformed CST node with target scheduler construction.
  """
  op_id = ctx.current_op_id or ""
  target_api = ctx.lookup_api(op_id)

  # Safety: If API mapping is missing, we cannot rewrite.
  if not target_api:
    return node

  if "StepLR" in op_id:
    return _transform_step_lr(node, ctx, target_api)
  if "CosineAnnealingLR" in op_id:
    return _transform_cosine_lr(node, ctx, target_api)

  return node


def _transform_step_lr(node: cst.Call, ctx: HookContext, target_api: str) -> cst.Call:
  """Transform StepLR.

  Source: StepLR(optim, step_size, gamma)
  Target: target_api(init_value=1.0, transition_steps=step_size, decay_rate=gamma, staircase=True)

  Args:
      node: Original CST Call node representing StepLR instantiation.
      ctx: Hook context for looking up variant argument configurations.
      target_api: The resolved target API dotted name.

  Returns:
      The transformed CST Call node with mapped learning rate scheduler parameters.
  """
  # Parse Args
  args = list(node.args)
  opt_arg = args.pop(0) if args else None
  init_lr_expr, args = _resolve_initial_lr(opt_arg, args, ctx)

  new_args = []

  init_val_kw = _get_target_arg_name(ctx, "initial_learning_rate", "init_value")
  new_args.append(
    cst.Arg(
      value=init_lr_expr,
      keyword=cst.Name(init_val_kw),
      equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")),
      comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")),
    )
  )

  # 2. transition_steps (was step_size)
  step_size_arg = None
  gamma_arg = None

  # Find existing args
  for arg in args:
    kw = arg.keyword.value if arg.keyword else None
    if kw == "step_size":
      step_size_arg = arg
    elif kw == "gamma":
      gamma_arg = arg
    elif not kw:
      # Positional mapping assumes step_size is 1st remaining, gamma is 2nd
      if step_size_arg is None:
        step_size_arg = arg
      elif gamma_arg is None:
        gamma_arg = arg

  if step_size_arg:
    # Optax defaults to 'transition_steps'. Keras uses 'decay_steps'.
    # We map from standard arg 'step_size'.
    target_kw = _get_target_arg_name(ctx, "step_size", "transition_steps")
    new_args.append(
      step_size_arg.with_changes(
        keyword=cst.Name(target_kw),
        equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")),
        comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")),
      )
    )

  if gamma_arg:
    # Optax: 'decay_rate', Keras: 'decay_rate'
    target_kw = _get_target_arg_name(ctx, "gamma", "decay_rate")
    new_args.append(
      gamma_arg.with_changes(
        keyword=cst.Name(target_kw),
        equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")),
        comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")),
      )
    )

  # 3. Inject staircase=True (Common for StepLR behavior)
  target_stair_kw = _get_target_arg_name(ctx, "staircase", "staircase")
  new_args.append(
    cst.Arg(
      value=cst.Name("True"),
      keyword=cst.Name(target_stair_kw),
      equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")),
    )
  )

  # Construct Call
  return node.with_changes(func=_create_dotted_name(target_api), args=new_args)


def _transform_cosine_lr(node: cst.Call, ctx: HookContext, target_api: str) -> cst.Call:
  """Transform CosineAnnealingLR.

  Source: CosineAnnealingLR(optim, T_max, eta_min)
  Target: target_api(init_value=1.0, decay_steps=T_max, alpha=eta_min/1.0)

  Args:
      node: Original CST Call node representing CosineAnnealingLR instantiation.
      ctx: Hook context for looking up variant argument configurations.
      target_api: The resolved target API dotted name.

  Returns:
      The transformed CST Call node with mapped cosine annealing parameters.
  """
  args = list(node.args)
  opt_arg = args.pop(0) if args else None
  init_lr_expr, args = _resolve_initial_lr(opt_arg, args, ctx)

  new_args = []
  # 1. init_value
  init_val_kw = _get_target_arg_name(ctx, "initial_learning_rate", "init_value")
  new_args.append(
    cst.Arg(
      value=init_lr_expr,
      keyword=cst.Name(init_val_kw),
      equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")),
      comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")),
    )
  )

  # 2. decay_steps (was T_max)
  t_max_arg = None
  eta_min_arg = None

  for arg in args:
    kw = arg.keyword.value if arg.keyword else None
    if kw == "T_max":
      t_max_arg = arg
    elif kw == "eta_min":
      eta_min_arg = arg
    elif not kw:
      if t_max_arg is None:
        t_max_arg = arg
      elif eta_min_arg is None:
        eta_min_arg = arg

  if t_max_arg:
    # Optax: 'decay_steps'
    # Map from standard 'T_max'
    target_kw = _get_target_arg_name(ctx, "T_max", "decay_steps")

    # Ensure trailing comma consistency
    comma_val = cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")) if eta_min_arg else cst.MaybeSentinel.DEFAULT

    new_args.append(
      t_max_arg.with_changes(
        keyword=cst.Name(target_kw),
        equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")),
        comma=comma_val,
      )
    )

  if eta_min_arg:
    # Optax: 'alpha' (end learning rate ratio)
    target_kw = _get_target_arg_name(ctx, "eta_min", "alpha")
    new_args.append(
      eta_min_arg.with_changes(
        keyword=cst.Name(target_kw),
        equal=cst.AssignEqual(whitespace_before=cst.SimpleWhitespace(""), whitespace_after=cst.SimpleWhitespace("")),
        comma=cst.MaybeSentinel.DEFAULT,
      )
    )

  return node.with_changes(func=_create_dotted_name(target_api), args=new_args)


@register_hook("scheduler_step_noop")
def transform_scheduler_step(node: cst.Call, ctx: HookContext) -> cst.CSTNode:
  """Transform Replaces ``scheduler.step()`` with a no-op value (None).

  Triggered if the scheduler step operation is wired to `scheduler_step_noop`.

  Args:
      node: Original CST Call node representing the step method call.
      ctx: Hook context associated with the transformation.

  Returns:
      A CST Name node representing `None`.
  """
  # Return explicit None. In an expression statement, `None` does nothing.
  return cst.Name("None")
