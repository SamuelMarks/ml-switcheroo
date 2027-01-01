"""Plugin for handling Input/Output (IO) Serialization.

Delegates serialization logic to the target FrameworkAdapter to ensure logic
remains decoupled from the core transpiler.

Supported:
- `torch.save(obj, f)` rewriting.
- `torch.load(f)` rewriting.
- Arg extraction from keyword or positional parameters.
- Automatic preamble injection via Adapter request.
"""

import libcst as cst

from ml_switcheroo.core.hooks import HookContext, register_hook
from ml_switcheroo.frameworks.base import get_adapter, resolve_dialect_capabilities
from ml_switcheroo.utils.node_diff import capture_node_source


def _get_func_name(node: cst.Call) -> str | None:
  """Support to get function name from Call node (Attribute or Name).

  Args:
      node: The Call node representing the function call.

  Returns:
      The name of the function as a string, or None if it cannot be determined.
  """
  if isinstance(node.func, cst.Name):
    return node.func.value
  if isinstance(node.func, cst.Attribute):
    return node.func.attr.value
  return None


def _get_arg(args: list[cst.Arg], index: int, names: str | tuple[str, ...]) -> cst.Arg | None:
  """Retrieve argument by keyword name(s) or positional index.

  Args:
      args: The list of arguments from the function call.
      index: The expected positional index of the argument.
      names: Accepted keyword name or tuple of alias keyword names.

  Returns:
      The matching Arg node, or None if the argument is not found.
  """
  accepted = (names,) if isinstance(names, str) else names
  for arg in args:
    if arg.keyword and arg.keyword.value in accepted:
      return arg
  if index < len(args):
    candidate = args[index]
    if candidate.keyword is None:
      return candidate
  return None


@register_hook("io_handler")
def transform_io_calls(node: cst.Call, ctx: HookContext) -> cst.BaseExpression:
  """Transform to rewrite save/load calls using Adapter-specific logic.

  Triggers:
      `torch.save` and `torch.load`.

  Args:
      node: The Call node representing the IO call to be transformed.
      ctx: The HookContext containing context and utilities for the
        transformation.

  Returns:
      The rewritten CST Call node or parsed expression, or the original node if
      no transformation was applied.
  """
  target_framework = ctx.target_framework
  raw_adapter = get_adapter(target_framework)
  adapter = resolve_dialect_capabilities(raw_adapter).serialization if raw_adapter is not None else None

  # Safety: If no adapter logic is available, return original
  if adapter is None:
    return node

  func_name = _get_func_name(node)
  if not func_name:
    return node

  # Determine Operation Type
  op = "save" if "save" in func_name else ("load" if "load" in func_name else None)
  if not op:
    return node

  # Extract Arguments based on 'torch' convention (source)
  # save(obj, f) / load(f)
  args = list(node.args)
  obj_arg = None
  file_arg = None

  if op == "save":
    obj_arg = _get_arg(args, 0, ("obj", "arr"))
    file_arg = _get_arg(args, 1, ("f", "file"))

    # Must have both
    if not obj_arg or not file_arg:
      return node

  else:  # op == "load"
    file_arg = _get_arg(args, 0, ("f", "file"))
    if not file_arg:
      return node

  # Serialize args to Python strings for the adapter
  f_str = capture_node_source(file_arg.value)
  obj_str = capture_node_source(obj_arg.value) if obj_arg else None

  # 1. Preamble Injection
  imports = adapter.get_serialization_imports()
  for imp in imports:
    ctx.inject_preamble(imp)

  # 2. Syntax Generation
  try:
    new_code = adapter.get_serialization_syntax(op, f_str, obj_str)
    if not new_code:
      return node

    # 3. Parse back to CST
    return cst.parse_expression(new_code)
  except (cst.ParserSyntaxError, AttributeError, ValueError, TypeError, KeyError, NotImplementedError, RuntimeError):
    return node
