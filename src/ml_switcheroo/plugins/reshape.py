"""Plugin for "View" Semantics and Reshape strictness.

Addresses:
    PyTorch `tensor.view(*shape)` requires contiguous memory and shares data.
    JAX/NumPy `reshape(arr, shape)` works on any array.

Plugin Logic:
    1.  **Strict Mode**: If `config.strict_mode` is enabled, this plugin can inject
        synchronization (e.g. `block_until_ready()`).
    2.  **Argument Packing**: Packs varargs `view(a, b)` -> `reshape((a, b))`.
    3.  **Decoupling**: Strictly relies on lookup API. If `Reshape` or `View` are
        not mapped in semantics for the target framework, returns original node.
"""

import libcst as cst

from ml_switcheroo.core.hooks import HookContext, register_hook
from ml_switcheroo.plugins.utils import create_dotted_name, is_framework_module_node


def _is_signed_int_cst(expr: cst.BaseExpression) -> bool:
  """Return whether ``expr`` is an integer literal or unary ``-`` integer literal.

  Args:
      expr: Candidate CST expression node.

  Returns:
      ``True`` if ``expr`` represents a signed integer literal.
  """
  if isinstance(expr, cst.Integer):
    return True
  return (
    isinstance(expr, cst.UnaryOperation)
    and isinstance(expr.operator, cst.Minus)
    and isinstance(expr.expression, cst.Integer)
  )


def _create_dotted_name(name_str: str) -> cst.BaseExpression:
  """Support to create a CST Attribute chain from string.

  Args:
      name_str: A string representing a dotted name path (e.g., "jax.numpy.reshape").

  Returns:
      A CST BaseExpression representing the dotted name, constructed as either
      a Name node or a nested chain of Attribute nodes.
  """
  return create_dotted_name(name_str)


@register_hook("view_semantics")
def transform_view_semantics(node: cst.Call, ctx: HookContext) -> cst.Call:
  """Transform Maps `view` -> `reshape` with optional strictness injections.

  Transformation:
      Input: `x.view(a, b)`
      Standard Output: `target_api(x, (a, b))`
      Strict Output:   `target_api(x, (a, b)).block_until_ready()` [If defined in Traits]

  Decoupling:
      Lookup precedence: "Reshape" -> "View".
      If lookup fails, aborts transformation.

  Args:
      node: The CST Call node representing the original `view` call.
      ctx: The hook context containing target API maps, runtime configuration,
        and plugin traits.

  Returns:
      The transformed CST Call node representing the reshaped/view operation,
      potentially with an appended strict materialization method call.
  """
  # 0. Resolve Target API
  target_api = ctx.lookup_api("Reshape") or ctx.lookup_api("View")
  if not target_api:
    # Fail safe if target framework has no mapping
    return node

  # 1. Normalize Arguments (Pack Varargs -> Tuple)
  input_tensor: cst.BaseExpression
  orig_args: list[cst.Arg]
  is_method_call = isinstance(node.func, cst.Attribute) and not is_framework_module_node(node.func.value, ctx)

  if is_method_call and isinstance(node.func, cst.Attribute):
    # Method call x.view(...)
    input_tensor = node.func.value
    orig_args = list(node.args)
  else:
    # Function call view(x, ...) or torch.reshape(x, ...)
    if not node.args:
      return node
    input_tensor = node.args[0].value
    orig_args = list(node.args[1:])

  # Check if args need packing (multiple args or single int arg, including -1)
  needs_tuple = False
  if len(orig_args) > 1:
    needs_tuple = True
  elif len(orig_args) == 1:
    val = orig_args[0].value
    if _is_signed_int_cst(val):
      needs_tuple = True

  if needs_tuple:
    # Pack
    elements = [
      cst.Element(
        value=arg.value,
        comma=(
          cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")) if idx < len(orig_args) - 1 else cst.MaybeSentinel.DEFAULT
        ),
      )
      for idx, arg in enumerate(orig_args)
    ]
    shape_arg_val = cst.Tuple(elements=elements)
    new_args = [
      cst.Arg(value=input_tensor, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))),
      cst.Arg(value=shape_arg_val),
    ]
  else:
    # Args are already likely a tuple or singular var.
    # Just ensure input tensor is first arg if converting method->func
    if is_method_call:
      # method x.view(shape) -> func(x, shape)
      new_args = [cst.Arg(value=input_tensor, comma=cst.Comma(whitespace_after=cst.SimpleWhitespace(" ")))]
      if orig_args:
        new_args.append(orig_args[0])
    else:
      new_args = list(node.args)

  # 2. Rename Function
  new_func = _create_dotted_name(target_api)
  reshape_call = node.with_changes(func=new_func, args=new_args)

  # 3. Handle Strict Mode (Optional Blocking)
  # Read strict mode from config and trait method from context
  is_strict = bool(ctx._runtime_config and ctx._runtime_config.strict_mode)

  if is_strict:
    trait_method = ctx.plugin_traits.strict_materialization_method
    if trait_method:
      reshape_call = cst.Call(func=cst.Attribute(value=reshape_call, attr=cst.Name(trait_method)), args=[])

  return reshape_call
