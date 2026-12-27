"""Plugin for unrolling in-place tensor operations to functional assignments.

PyTorch uses a trailing underscore convention (e.g., `x.add_(y)`) to denote in-place
mutation. JAX and other functional frameworks require immutable operations, where
the result must be assigned back to the variable (e.g., `x = x.add(y)`).

This plugin:
1.  Detects calls ending in `_` (e.g., `add_`).
2.  Checks validity (excludes special methods like `__init__`).
3.  Transforms the expression statement `x.op_(y)` into an assignment `x = x.op(y)`.
"""

import libcst as cst
from typing_extensions import TypeIs

from ml_switcheroo.core.hooks import HookContext, PluginMetadataValue, register_hook
from ml_switcheroo.plugins.utils import create_dotted_name

_INPLACE_PENDING_KEY = "_inplace_unroll_target"


def _safe_metadata(ctx: HookContext) -> dict[str, PluginMetadataValue] | None:
  """Return ``ctx._metadata`` when initialized as a ``dict``, else ``None`` for bare mocks.

  Args:
      ctx: Active ``HookContext`` or mock object.

  Returns:
      Mutable plugin metadata dictionary or ``None``.
  """
  raw_meta = ctx._metadata
  return raw_meta if isinstance(raw_meta, dict) else None


def _is_assignable_receiver(expr: cst.BaseExpression) -> TypeIs[cst.Name | cst.Attribute | cst.Subscript]:
  """Return whether ``expr`` can appear as the LHS target of a Python assignment.

  Args:
      expr: Candidate receiver expression from an in-place method call.

  Returns:
      ``True`` for ``Name``, ``Attribute``, and ``Subscript`` expressions.
  """
  return isinstance(expr, (cst.Name, cst.Attribute, cst.Subscript))


def _resolve_zeros_like_api(ctx: HookContext) -> str:
  """Resolve the ``zeros_like`` API path for ``ctx.target_framework``.

  Args:
      ctx: Active ``HookContext``.

  Returns:
      Target ``zeros_like`` dotted API path.
  """
  looked_up = ctx.lookup_api("zeros_like") or ctx.lookup_api("ZerosLike")
  if isinstance(looked_up, str) and looked_up:
    return looked_up
  fw = str(ctx.target_framework or "").lower()
  from ml_switcheroo_ir.schema.ghost import SemanticTier

  from ml_switcheroo.frameworks.base import ImportConfig, get_adapter, resolve_dialect_capabilities

  adapter = get_adapter(fw) if fw else None
  py_imp = resolve_dialect_capabilities(adapter).python_imports if adapter is not None else None
  if py_imp is not None:
    pkg, alias = py_imp.import_alias
    if alias and alias != pkg:
      return f"{alias}.zeros_like"
    for ns_path, ns_cfg in py_imp.import_namespaces.items():
      if isinstance(ns_cfg, ImportConfig) and ns_cfg.tier == SemanticTier.ARRAY_API:
        return f"{ns_path}.zeros_like"
  return "jnp.zeros_like"


def _get_receiver_name(node: cst.Call) -> cst.BaseExpression | None:
  """Extract the receiver object from a method call.

  Args:
      node (cst.Call): The function call node.

  Returns:
      Optional[cst.BaseExpression]: The object being called (e.g. `x` in `x.add_()`),
      or None if not a method call.

  """
  if isinstance(node.func, cst.Attribute):
    return node.func.value
  return None


def _get_method_name(node: cst.Call) -> str | None:
  """Extract the method name string.

  Args:
      node (cst.Call): The function call node.

  Returns:
      Optional[str]: The method name (e.g. "add_"), or None.

  """
  if isinstance(node.func, cst.Attribute):
    return node.func.attr.value
  return None


@register_hook("unroll_inplace_ops")
def unroll_inplace_ops(
  node: cst.Call | cst.Expr | cst.CSTNode, ctx: HookContext
) -> cst.Call | cst.Assign | cst.Expr | cst.BinaryOperation | cst.CSTNode:
  """Plugin Transform Transforms in-place method calls to functional assignments.

  **Scope**

  This hook mechanism in `ml-switcheroo` typically operates on `cst.Call` nodes.
  However, to transform a standalone expression statement `x.add_(y)` into
  an assignment `x = ...`, we ideally need access to the statement container.

  If the hook infrastructure passes `cst.Call`, we can only mutate the call itself.
  Replacing `x.add_(y)` with `x = x.add(y)` *inside* another expression is invalid syntax.
  Therefore, this logic assumes usage primarily in top-level expression statements
  or relies on the Rewriter's ability to handle statement expansion if this returns a wrapper.

  **Current Strategy**: We strip the underscore to make the call functional.
  If the Call is part of an Expression Statement (standalone), it effectively becomes
  a no-op output (`x.add(y)` computed but lost) unless assigned.

  **Refined Strategy**: Since we can't easily ascend to the statement level from a Call hook,
  we strip the `_` to ensure the API mapping (e.g. `torch.add`) works.
  The user receives `x.add(y)`, which is valid execution but discards result.
  WARNING: This is a limitation of Call-level hooks. Ideally, we flag this.

  **Implementation**:

  1. Strip `_` from method name: `x.add_(y)` -> `x.add(y)`.
  2. If Context allows or we detect usage context, we might attempt assignment injection,
     but `Call` replacement with `Assign` is risky in nested contexts.
     However, standard PyTorch in-place ops `x.add_(y)` return `x`.
     So `z = x.add_(y)` -> `z = x.add(y)` is semantically correct conversion to functional.
     The only "Loss" is that `x` itself isn't updated in the scope.

  Args:
      node: The original CST node.
      ctx: HookContext for target framework access.

  Returns:
      Union[cst.Call, cst.Assign, cst.Expr, cst.BinaryOperation]: Transformed functional CST node.
  """
  # 1. Identify Method Call
  target_call: cst.Call
  if isinstance(node, cst.Expr):
    if not isinstance(node.value, cst.Call):
      return node
    target_call = node.value
  elif isinstance(node, cst.Call):
    target_call = node
  else:
    return node

  method_name = _get_method_name(target_call)
  receiver = _get_receiver_name(target_call)

  if not method_name or not receiver:
    return node

  # 2. Check for In-Place Suffix convention
  # Must end in "_" but not be internal "__"
  if not method_name.endswith("_") or method_name == "_":
    return node
  if method_name.startswith("__"):
    return node

  # 3. Strip Suffix
  clean_name = method_name[:-1]

  # 4. Strategy A: Map to Infix Operator (Best for JAX/NumPy compatibility)
  # JAX arrays don't have .add(), .sub() methods, so we convert to x + y
  infix_map = {
    "add": cst.Add(),
    "sub": cst.Subtract(),
    "mul": cst.Multiply(),
    "div": cst.Divide(),
    "pow": cst.Power(),
  }

  res: cst.Call | cst.BinaryOperation
  if clean_name == "zero" and len(target_call.args) == 0:
    res = cst.Call(func=create_dotted_name(_resolve_zeros_like_api(ctx)), args=[cst.Arg(value=receiver)])
  elif clean_name in infix_map and len(target_call.args) == 1:
    # x.add_(y) -> x + y
    right_operand = target_call.args[0].value
    res = cst.BinaryOperation(left=receiver, operator=infix_map[clean_name], right=right_operand)
  else:
    # 5. Strategy B: Construct Functional Method Call (Fallback)
    new_func = target_call.func.with_changes(attr=cst.Name(clean_name))
    res = target_call.with_changes(func=new_func)

  meta = _safe_metadata(ctx)
  if meta is not None:
    pending_pair: dict[str, cst.BaseExpression] = {"receiver": receiver, "result": res}
    meta[_INPLACE_PENDING_KEY] = pending_pair

  if isinstance(node, cst.Expr):
    if _is_assignable_receiver(receiver):
      return cst.Assign(targets=[cst.AssignTarget(target=receiver)], value=res)
    ctx.report_failure(
      "Cannot unroll in-place mutation on non-assignable receiver expression.",
      hint="Bind receiver to a variable first: `tmp = ...; tmp = ...`.",
    )
    return node
  return res
