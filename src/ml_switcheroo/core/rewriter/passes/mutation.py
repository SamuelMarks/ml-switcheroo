"""Functional State and Mutation Desugaring Pass.

Consolidates transformation logic for:

1. In-place mutation replacement:

   - Augmented assignments: ``x += y`` -> ``x = x + y`` for functional targets.
   - Indexed assignments: ``x[indices] = values`` -> ``x = x.at[indices].set(values)`` for JAX.
   - Reverse desugaring: ``x = x.at[indices].set(values)`` -> ``x[indices] = values`` for eager frameworks.

2. PRNG key management and threading:

   - Injecting ``rng = jax.random.PRNGKey(seed)`` and key threading for JAX.
   - Extracting/stripping seed and key arguments when translating from JAX to eager frameworks.
"""

import dataclasses

import libcst as cst
from typing_extensions import override

from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.interface import RewriterPass

AUG_OP_MAP: dict[type, type] = {
  cst.AddAssign: cst.Add,
  cst.SubtractAssign: cst.Subtract,
  cst.MultiplyAssign: cst.Multiply,
  cst.DivideAssign: cst.Divide,
  cst.MatrixMultiplyAssign: cst.MatrixMultiply,
  cst.FloorDivideAssign: cst.FloorDivide,
  cst.ModuloAssign: cst.Modulo,
  cst.PowerAssign: cst.Power,
  cst.BitAndAssign: cst.BitAnd,
  cst.BitOrAssign: cst.BitOr,
  cst.BitXorAssign: cst.BitXor,
  cst.LeftShiftAssign: cst.LeftShift,
  cst.RightShiftAssign: cst.RightShift,
}

STOCHASTIC_CALL_NAMES: tuple[str, ...] = (
  "torch.randn",
  "torch.rand",
  "torch.randn_like",
  "torch.rand_like",
  "torch.randint",
  "torch.normal",
  "torch.bernoulli",
  "torch.dropout",
  "torch.nn.functional.dropout",
  "F.dropout",
  "mx.random.normal",
  "mx.random.uniform",
  "mx.random.bernoulli",
  "mlx.core.random.normal",
  "mlx.core.random.uniform",
  "keras.random.normal",
  "keras.random.uniform",
)


class FunctionalMutationPass(RewriterPass):
  """Pass responsible for desugaring mutations and managing functional PRNG state."""

  @override
  def transform(self, module: cst.Module, context: RewriterContext) -> cst.Module:
    """Execute functional mutation and PRNG desugaring on the module.

    Args:
        module: The source CST Module.
        context: Shared rewriter execution state.

    Returns:
        The transformed CST Module.
    """
    transformer = FunctionalMutationTransformer(context)
    return module.visit(transformer)


class FunctionalMutationTransformer(cst.CSTTransformer):
  """LibCST Transformer for mutation desugaring and PRNG state threading."""

  def __init__(self, context: RewriterContext) -> None:
    """Initialize the transformer with rewriter context.

    Args:
        context: The shared rewriter context.
    """
    self.context = context
    self._stochastic_count_stack: list[int] = [0]

  @property
  def _stochastic_call_count(self) -> int:
    """Return stochastic call count for the innermost function frame.

    Returns:
        Stochastic call count integer.
    """
    return self._stochastic_count_stack[-1]

  @_stochastic_call_count.setter
  def _stochastic_call_count(self, value: int) -> None:
    """Update stochastic call count on the innermost function frame.

    Args:
        value: Updated stochastic call count.
    """
    self._stochastic_count_stack[-1] = value

  @property
  def _has_rng_param(self) -> bool:
    """Return whether the innermost lexical function frame declares an explicit RNG parameter.

    Returns:
        Boolean `has_rng_param` flag from `self.context.lexical_env`.
    """
    return self.context.lexical_env.has_rng_param

  @_has_rng_param.setter
  def _has_rng_param(self, value: bool) -> None:
    """Update `has_rng_param` on the innermost lexical frame.

    Args:
        value: Updated boolean `has_rng_param` value.
    """
    self.context._lexical_env_stack[-1] = dataclasses.replace(self.context.lexical_env, has_rng_param=value)

  def _is_functional_target(self) -> bool:
    """Check if the target framework requires purely functional state/mutations.

    Returns:
        True if the target framework enforces functional state.
    """
    return bool(self.context.plugin_traits.requires_functional_state)

  def _requires_explicit_rng(self) -> bool:
    """Check if the target framework requires explicit PRNG keys.

    Returns:
        True if the target framework requires explicit RNG passing.
    """
    return bool(self.context.plugin_traits.requires_explicit_rng)

  def _match_at_call(
    self, call: cst.Call
  ) -> tuple[cst.BaseExpression, list[cst.SubscriptElement], str, cst.BaseExpression] | None:
    """Match a `target.at[indices].method(values)` JAX call structure.

    Args:
        call: The candidate Call node.

    Returns:
        A tuple of (base_expr, slice_elements, method_name, val_expr) if matched, else None.
    """
    if not isinstance(call.func, cst.Attribute):
      return None

    method_name = call.func.attr.value
    if method_name not in ("set", "add", "multiply", "divide"):
      return None

    if not call.args:
      return None
    val_expr = call.args[0].value

    subscript = call.func.value
    if not isinstance(subscript, cst.Subscript):
      return None

    at_attr = subscript.value
    if not isinstance(at_attr, cst.Attribute) or at_attr.attr.value != "at":
      return None

    base_expr = at_attr.value
    slice_elements = list(subscript.slice)
    return base_expr, slice_elements, method_name, val_expr

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Push lexical RNG parameter state and stochastic call counter for `node`.

    Args:
        node: The CST FunctionDef node being visited.

    Returns:
        True to continue visiting child nodes.
    """
    has_rng = any(param.name.value in ("rng", "key", "rngs") for param in node.params.params)
    self._stochastic_count_stack.append(0)
    self.context.push_lexical_env(lambda env: dataclasses.replace(env, has_rng_param=has_rng))
    return True

  @override
  def leave_FunctionDef(self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef) -> cst.FunctionDef:
    """Pop lexical RNG state and inject `PRNGKey` initialization if stochastic calls lacked an RNG param.

    Args:
        original_node: The original CST FunctionDef node.
        updated_node: The transformed CST FunctionDef node.

    Returns:
        The updated CST FunctionDef node.
    """
    fn_stochastic_count = self._stochastic_count_stack.pop()
    popped_env = self.context.pop_lexical_env()
    if self._requires_explicit_rng() and fn_stochastic_count > 0 and not popped_env.has_rng_param:
      from ml_switcheroo.frameworks.base import get_adapter

      tgt_adapter = get_adapter(self.context.target_framework)
      prng_parts = tgt_adapter.structural_traits.prng_key_function if tgt_adapter else ("random", "PRNGKey")
      prng_func: cst.BaseExpression = cst.Name(prng_parts[0])
      for part in prng_parts[1:]:
        prng_func = cst.Attribute(value=prng_func, attr=cst.Name(part))

      stmt = cst.SimpleStatementLine(
        body=[
          cst.Assign(
            targets=[cst.AssignTarget(target=cst.Name("rng"))],
            value=cst.Call(
              func=prng_func,
              args=[cst.Arg(value=cst.Integer("0"))],
            ),
          )
        ]
      )

      if isinstance(updated_node.body, cst.IndentedBlock):
        existing_stmts = list(updated_node.body.body)
        idx = 0
        if existing_stmts and isinstance(existing_stmts[0], cst.SimpleStatementLine):
          first_expr = existing_stmts[0].body[0]
          if isinstance(first_expr, cst.Expr) and isinstance(
            first_expr.value, (cst.SimpleString, cst.ConcatenatedString)
          ):
            idx = 1
        new_body = [*existing_stmts[:idx], stmt, *existing_stmts[idx:]]
        updated_node = updated_node.with_changes(body=updated_node.body.with_changes(body=new_body))

    return updated_node

  @override
  def leave_AugAssign(self, original_node: cst.AugAssign, updated_node: cst.AugAssign) -> cst.AugAssign | cst.Assign:
    """Desugar augmented assignments to functional assignments for JAX targets.

    Args:
        original_node: Original AugAssign node.
        updated_node: Updated AugAssign node.

    Returns:
        A functional cst.Assign node if target is functional, otherwise the updated node.
    """
    if not self._is_functional_target():
      return updated_node

    op_type = type(updated_node.operator)
    if op_type not in AUG_OP_MAP:
      return updated_node

    bin_op_cls = AUG_OP_MAP[op_type]

    # Special case: x[indices] <op>= values -> x = x.at[indices].<method>(...)
    if isinstance(updated_node.target, cst.Subscript):
      base_var = updated_node.target.value
      if isinstance(base_var, cst.BaseAssignTargetExpression):
        at_method_map: dict[type[cst.BaseAugOp], tuple[str, bool]] = {
          cst.AddAssign: ("add", False),
          cst.SubtractAssign: ("add", True),
          cst.MultiplyAssign: ("multiply", False),
          cst.DivideAssign: ("divide", False),
        }
        if op_type in at_method_map:
          at_method, negate_rhs = at_method_map[op_type]
          rhs_expr: cst.BaseExpression = (
            cst.UnaryOperation(operator=cst.Minus(), expression=updated_node.value) if negate_rhs else updated_node.value
          )
          slice_elements = list(updated_node.target.slice)
          call_node = cst.Call(
            func=cst.Attribute(
              value=cst.Subscript(
                value=cst.Attribute(value=base_var, attr=cst.Name("at")),
                slice=slice_elements,
              ),
              attr=cst.Name(at_method),
            ),
            args=[cst.Arg(value=rhs_expr)],
          )
          return cst.Assign(
            targets=[cst.AssignTarget(target=base_var)],
            value=call_node,
          )

    # General case: x += y -> x = x + y
    bin_op = cst.BinaryOperation(
      left=updated_node.target,
      operator=bin_op_cls(),
      right=updated_node.value,
    )
    return cst.Assign(
      targets=[cst.AssignTarget(target=updated_node.target)],
      value=bin_op,
    )

  @override
  def leave_Assign(self, original_node: cst.Assign, updated_node: cst.Assign) -> cst.Assign | cst.AugAssign:
    """Handle indexed assignment desugaring for JAX and reverse desugaring for eager targets.

    Args:
        original_node: Original Assign node.
        updated_node: Updated Assign node.

    Returns:
        The desugared or resugared assignment node.
    """
    # 1. Target is Functional (JAX): x[indices] = values -> x = x.at[indices].set(values)
    if self._is_functional_target() and len(updated_node.targets) == 1:
      target = updated_node.targets[0].target
      if isinstance(target, cst.Subscript):
        base_var = target.value
        if isinstance(base_var, cst.BaseAssignTargetExpression):
          slice_elements = list(target.slice)
          call_node = cst.Call(
            func=cst.Attribute(
              value=cst.Subscript(
                value=cst.Attribute(value=base_var, attr=cst.Name("at")),
                slice=slice_elements,
              ),
              attr=cst.Name("set"),
            ),
            args=[cst.Arg(value=updated_node.value)],
          )
          return updated_node.with_changes(
            targets=[cst.AssignTarget(target=base_var)],
            value=call_node,
          )

    # 2. Target is Eager (PyTorch, MLX, Keras): Reverse desugaring
    # x = x.at[indices].set(values) -> x[indices] = values (only when LHS matches base_expr)
    if not self._is_functional_target() and len(updated_node.targets) == 1 and isinstance(updated_node.value, cst.Call):
      match = self._match_at_call(updated_node.value)
      if match:
        base_expr, slice_elements, method_name, val_expr = match
        lhs_target = updated_node.targets[0].target
        if lhs_target.deep_equals(base_expr):
          subscript_target = cst.Subscript(value=base_expr, slice=slice_elements)
          if method_name == "set":
            return updated_node.with_changes(
              targets=[cst.AssignTarget(target=subscript_target)],
              value=val_expr,
            )
          rev_aug_ops: dict[str, cst.BaseAugOp] = {
            "add": cst.AddAssign(),
            "multiply": cst.MultiplyAssign(),
            "divide": cst.DivideAssign(),
          }
          return cst.AugAssign(
            target=subscript_target,
            operator=rev_aug_ops[method_name],
            value=val_expr,
          )

    return updated_node

  @override
  def leave_Expr(self, original_node: cst.Expr, updated_node: cst.Expr) -> cst.Expr | cst.Assign:
    """Handle standalone expression reverse desugaring: x.at[indices].set(values) -> x[indices] = values.

    Args:
        original_node: Original Expr node.
        updated_node: Updated Expr node.

    Returns:
        The resugared assignment or the updated expression node.
    """
    if not self._is_functional_target() and isinstance(updated_node.value, cst.Call):
      match = self._match_at_call(updated_node.value)
      if match:
        base_expr, slice_elements, _method_name, val_expr = match
        if isinstance(base_expr, cst.BaseAssignTargetExpression):
          subscript_target = cst.Subscript(value=base_expr, slice=slice_elements)
          return cst.Assign(
            targets=[cst.AssignTarget(target=subscript_target)],
            value=val_expr,
          )
    return updated_node

  @staticmethod
  def _extract_call_dotted_name(func: cst.BaseExpression) -> str:
    """Extract up to 3-part dotted callable name from ``func``.

    Args:
        func: Call target expression node.

    Returns:
        Dotted callable string or empty string if dynamic.
    """
    if isinstance(func, cst.Attribute):
      if isinstance(func.value, cst.Name):
        return f"{func.value.value}.{func.attr.value}"
      if isinstance(func.value, cst.Attribute) and isinstance(func.value.value, cst.Name):
        return f"{func.value.value.value}.{func.value.attr.value}.{func.attr.value}"
    elif isinstance(func, cst.Name):
      return func.value
    return ""

  def _rewrite_eager_rng_call(self, fn_name: str, updated_node: cst.Call) -> cst.BaseExpression:
    """Convert ``PRNGKey``/``SeedGenerator`` calls or strip explicit RNG keys on eager targets.

    Args:
        fn_name: Extracted dotted callable name.
        updated_node: Transformed ``cst.Call`` node.

    Returns:
        Rewritten eager RNG ``cst.Call`` node.
    """
    from ml_switcheroo.frameworks.base import StructuralTraitsBearing, get_adapter

    tgt_adapter = get_adapter(self.context.target_framework)
    seed_fn = (
      tgt_adapter.structural_traits.rng_seed_function if isinstance(tgt_adapter, StructuralTraitsBearing) else None
    )

    is_prng_key = fn_name.endswith(".random.PRNGKey") or fn_name == "PRNGKey"
    fn_root = fn_name.split(".")[0] if "." in fn_name else self.context.source_framework
    is_seed_gen = (fn_name.endswith(".random.SeedGenerator") or fn_name == "SeedGenerator") and bool(
      seed_fn and seed_fn[0] != fn_root and seed_fn[0] != self.context.source_framework
    )
    if is_prng_key or is_seed_gen:
      seed_arg = updated_node.args[0].value if updated_node.args else cst.Integer("0")
      parts = seed_fn if seed_fn else (self.context.target_framework, "utils", "set_random_seed")
      func_expr: cst.BaseExpression = cst.Name(parts[0])
      for part in parts[1:]:
        func_expr = cst.Attribute(value=func_expr, attr=cst.Name(part))
      return cst.Call(func_expr, args=[cst.Arg(value=seed_arg)])

    if fn_name in ("sorted", "min", "max"):
      return updated_node

    cleaned_args = [
      arg for arg in updated_node.args if not (arg.keyword and arg.keyword.value in ("key", "rng", "subkey"))
    ]
    if (
      cleaned_args
      and ".random." in fn_name
      and isinstance(cleaned_args[0].value, cst.Name)
      and cleaned_args[0].value.value in ("key", "rng", "subkey")
    ):
      cleaned_args = cleaned_args[1:]
    if cleaned_args and cleaned_args[-1].comma != cst.MaybeSentinel.DEFAULT:
      cleaned_args[-1] = cleaned_args[-1].with_changes(comma=cst.MaybeSentinel.DEFAULT)
    return updated_node.with_changes(args=cleaned_args)

  @override
  def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
    """Manage stochastic calls and seed generation across functional and eager targets.

    Args:
        original_node: Original Call node.
        updated_node: Updated Call node.

    Returns:
        The transformed Call node.
    """
    fn_name = self._extract_call_dotted_name(original_node.func)
    if any(fn_name.endswith(s.split(".")[-1]) for s in STOCHASTIC_CALL_NAMES):
      self._stochastic_call_count += 1
    if not self._requires_explicit_rng():
      return self._rewrite_eager_rng_call(fn_name, updated_node)
    return updated_node
