"""Plugin for TopK Output Adaptation.

Addresses semantic mismatch:
1.  **PyTorch**: `values, indices = torch.topk(x, k)` (Returns named-tuple-like result).
2.  **JAX**: `values, indices = jax.lax.top_k(x, k)` (Returns tuple).

Transformation:
Wraps the target function call in a `collections.namedtuple` factory construction to maintain
attribute access (e.g. `.values`, `.indices`) while using a backend that returns raw tuples.

Decoupling Logic:
- Strict API lookup for "TopK".
- If not found, returns original node.
"""

import typing

import libcst as cst

from ml_switcheroo.core.hooks import HookContext, register_hook
from ml_switcheroo.plugins.utils import create_dotted_name


def _create_dotted_name(name_str: str) -> cst.BaseExpression:
  """Create a CST node structure representing a dotted path.

  Args:
      name_str: The dotted string (e.g. 'collections.namedtuple').

  Returns:
      A LibCST node (Name or nested Attribute).

  """
  return create_dotted_name(name_str)


_MODULE_RECEIVER_NAMES = frozenset({"torch", "tf", "tensorflow", "jnp", "jax", "np", "numpy", "mx", "mlx", "keras"})


def _normalize_method_receiver_args(node: cst.Call) -> typing.Sequence[cst.Arg]:
  """Prepend tensor receiver ``x`` when ``node`` is a method call ``x.topk(k, ...)``.

  Args:
      node: Original ``cst.Call`` node.

  Returns:
      Sequence of ``cst.Arg`` nodes including the tensor receiver as first operand when needed.
  """
  if not isinstance(node.func, cst.Attribute):
    return node.args
  recv = node.func.value
  if isinstance(recv, cst.Name) and recv.value in _MODULE_RECEIVER_NAMES:
    return node.args
  if isinstance(recv, cst.Attribute):
    # Check root module like `tf.math.top_k` or `jax.lax.top_k`
    curr: cst.BaseExpression = recv
    while isinstance(curr, cst.Attribute):
      curr = curr.value
    if isinstance(curr, cst.Name) and curr.value in _MODULE_RECEIVER_NAMES:
      return node.args
  pos_count = sum(1 for a in node.args if a.keyword is None and a.star == "")
  has_input_kw = any(a.keyword is not None and a.keyword.value in ("input", "a", "operand") for a in node.args)
  if pos_count < 2 and not has_input_kw:
    return [cst.Arg(value=recv), *node.args]
  return node.args


def _is_neg_one(expr: cst.BaseExpression) -> bool:
  """Return whether ``expr`` is the literal integer ``-1``.

  Args:
      expr: Candidate CST expression.

  Returns:
      ``True`` if ``expr`` represents ``-1``.
  """
  return (
    isinstance(expr, cst.UnaryOperation)
    and isinstance(expr.operator, cst.Minus)
    and isinstance(expr.expression, cst.Integer)
    and expr.expression.value == "1"
  )


def _build_swapaxes_expr(tensor_expr: cst.BaseExpression, axis_expr: cst.BaseExpression) -> cst.Call:
  """Construct ``jnp.swapaxes(<tensor_expr>, <axis_expr>, -1)``.

  Args:
      tensor_expr: Input tensor expression.
      axis_expr: Source axis expression.

  Returns:
      ``cst.Call`` invoking ``jnp.swapaxes``.
  """
  neg_one = cst.UnaryOperation(operator=cst.Minus(), expression=cst.Integer("1"))
  return cst.Call(
    func=_create_dotted_name("jnp.swapaxes"),
    args=[
      cst.Arg(value=tensor_expr, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
      cst.Arg(value=axis_expr, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
      cst.Arg(value=neg_one),
    ],
  )


def _adapt_topk_args(
  raw_args: typing.Sequence[cst.Arg],
  *,
  is_jax_lax_topk: bool,
  ctx: HookContext,
) -> tuple[list[cst.Arg], bool, cst.BaseExpression | None]:
  """Filter unsupported ``topk`` kwargs and extract ``largest=False`` / ``dim != -1`` adaptations.

  Args:
      raw_args: Original ``cst.Arg`` sequence from ``node.args``.
      is_jax_lax_topk: Whether target API is ``jax.lax.top_k``.
      ctx: Active ``HookContext`` for reporting dynamic ``largest`` failures.

  Returns:
      Tuple of ``(cleaned_args, negate_for_smallest, optional_axis_swap_expr)``.
  """
  clean_args: list[cst.Arg] = []
  negate_for_smallest = False
  axis_swap_expr: cst.BaseExpression | None = None

  for arg in raw_args:
    kw = arg.keyword.value if arg.keyword else None
    if kw == "largest":
      if isinstance(arg.value, cst.Name) and arg.value.value == "False":
        negate_for_smallest = True
      elif not (isinstance(arg.value, cst.Name) and arg.value.value == "True"):
        ctx.report_failure(
          "Dynamic 'largest' argument in topk cannot be lowered statically.",
          hint="Branch explicitly on `largest` or negate `-x` for smallest-k.",
        )
      continue
    if kw in ("sorted", "out"):
      continue
    if is_jax_lax_topk and kw in ("dim", "axis"):
      if not _is_neg_one(arg.value):
        axis_swap_expr = arg.value
      continue
    clean_args.append(arg.with_changes(comma=cst.MaybeSentinel.DEFAULT))

  if clean_args:
    first_val = clean_args[0].value
    if axis_swap_expr is not None:
      first_val = _build_swapaxes_expr(first_val, axis_swap_expr)
    if negate_for_smallest:
      first_val = cst.UnaryOperation(operator=cst.Minus(), expression=first_val)
    if first_val is not clean_args[0].value:
      clean_args[0] = clean_args[0].with_changes(value=first_val)

  return clean_args, negate_for_smallest, axis_swap_expr


@register_hook("topk_adapter")
def transform_topk(node: cst.Call, ctx: HookContext) -> cst.CSTNode:
  """Wrap target ``top_k`` call in a NamedTuple constructor with ``largest`` and ``dim`` adaptation.

  Args:
      node: The original CST Call node.
      ctx: HookContext for API lookup and preamble injection.

  Returns:
      cst.Call: The transformed call.

  """
  target_api = ctx.lookup_api("TopK")
  if not target_api:
    return node

  inner_func = _create_dotted_name(target_api)
  clean_args, negate_for_smallest, axis_swap_expr = _adapt_topk_args(
    _normalize_method_receiver_args(node),
    is_jax_lax_topk=(target_api == "jax.lax.top_k"),
    ctx=ctx,
  )

  inner_call: cst.BaseExpression = cst.Call(func=inner_func, args=clean_args)

  if negate_for_smallest or axis_swap_expr is not None:
    v_expr: cst.BaseExpression = cst.Name("_v")
    i_expr: cst.BaseExpression = cst.Name("_i")
    if negate_for_smallest:
      v_expr = cst.UnaryOperation(operator=cst.Minus(), expression=v_expr)
    if axis_swap_expr is not None:
      v_expr = _build_swapaxes_expr(v_expr, axis_swap_expr)
      i_expr = _build_swapaxes_expr(i_expr, axis_swap_expr)
    post_lambda = cst.Lambda(
      params=cst.Parameters(
        params=[
          cst.Param(name=cst.Name("_v"), comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
          cst.Param(name=cst.Name("_i")),
        ]
      ),
      body=cst.Tuple(
        elements=[
          cst.Element(value=v_expr, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
          cst.Element(value=i_expr),
        ]
      ),
      lpar=[cst.LeftParen()],
      rpar=[cst.RightParen()],
    )
    inner_call = cst.Call(func=post_lambda, args=[cst.Arg(value=inner_call, star="*")])

  # 3. Create NamedTuple wrapper
  ctx.inject_preamble("import collections")

  factory = _create_dotted_name("collections.namedtuple")
  type_name = cst.SimpleString('"TopK"')
  fields_list = cst.List(
    elements=[
      cst.Element(value=cst.SimpleString('"values"')),
      cst.Element(
        value=cst.SimpleString('"indices"'),
        comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")),
      ),
    ]
  )
  factory_args = [
    cst.Arg(value=type_name, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
    cst.Arg(value=fields_list),
  ]

  constructor_call = cst.Call(func=factory, args=factory_args)
  unpacked_arg = cst.Arg(value=inner_call, star="*")

  return cst.Call(func=constructor_call, args=[unpacked_arg])
