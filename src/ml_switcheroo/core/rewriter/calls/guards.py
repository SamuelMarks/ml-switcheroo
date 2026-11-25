"""Strict Mode Guards Injection."""

import typing

import libcst as cst
from ml_switcheroo_ir import Invalid, Valid, Validation
from ml_switcheroo_ir.typeclasses import collect_unit_validations, tuple_monoid
from pydantic import JsonValue

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, ParameterDef
from ml_switcheroo.enums import RuntimeTensorOrValue

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.rewriter.calls.strategy import StrategyRewriterProtocol
  from ml_switcheroo.core.rewriter.interface import RewriterHost


@typing.runtime_checkable
class _HookCtxProtocol(typing.Protocol):
  """Minimal hook context protocol for strict guard preamble injection."""

  @property
  def metadata(self) -> dict[str, JsonValue]:
    """Return hook context metadata dictionary.

    Returns:
        Hook context metadata dictionary.
    """

  def inject_preamble(self, code_str: str) -> None:
    """Inject preamble code into the module.

    Args:
        code_str: Preamble code string to inject.
    """


@typing.runtime_checkable
class _ContextWithHookProtocol(typing.Protocol):
  """Minimal rewriter context protocol exposing hook_context."""

  @property
  def hook_context(self) -> _HookCtxProtocol | None:
    """Return hook context.

    Returns:
        Active hook context or None.
    """


@typing.runtime_checkable
class GuardRewriterProtocol(typing.Protocol):
  """Minimal rewriter protocol required by apply_strict_guards."""

  @property
  def context(self) -> _ContextWithHookProtocol:
    """Return rewriter context.

    Returns:
        Active rewriter context.
    """


STRICT_RANK_HELPER = """
def _check_rank(x, rank):
    if hasattr(x, 'ndim'): n = x.ndim
    elif hasattr(x, 'shape'): n = len(x.shape)
    else: return x
    assert n == rank, f"Strict Guard: Expected rank {rank}, got {n}"
    return x
"""


def _extract_guards_and_target_args(
  details: OperationDef | typing.Mapping[str, RuntimeTensorOrValue],
  target_impl: FrameworkVariant | typing.Mapping[str, RuntimeTensorOrValue],
) -> tuple[dict[str, int], dict[str, str | None]]:
  """Extract parameter rank guards and target parameter renames from typed or raw specs.

  Args:
      details: Typed ``OperationDef`` or raw operation mapping.
      target_impl: Typed ``FrameworkVariant`` or raw target mapping.

  Returns:
      Tuple of ``(guards_map, target_arg_map)``.
  """
  guards_map: dict[str, int] = {}
  if isinstance(details, OperationDef):
    for param in details.std_args:
      if isinstance(param, ParameterDef) and param.rank is not None:
        guards_map[param.name] = int(param.rank)
  else:
    raw_std_args = details.get("std_args", [])
    std_args = raw_std_args if isinstance(raw_std_args, list) else []
    for item in std_args:
      if isinstance(item, dict):
        r = item.get("rank")
        name = item.get("name")
        if isinstance(name, str) and name and isinstance(r, (int, float, str)):
          guards_map[name] = int(r)

  if isinstance(target_impl, FrameworkVariant):
    target_arg_map: dict[str, str | None] = (
      {str(k): (str(v) if v is not None else None) for k, v in target_impl.args.items()} if target_impl.args else {}
    )
  else:
    raw_target_args = target_impl.get("args", {})
    target_arg_map = (
      {str(k): (str(v) if v is not None else None) for k, v in raw_target_args.items()}
      if isinstance(raw_target_args, dict)
      else {}
    )
  return guards_map, target_arg_map


def apply_strict_guards(
  rewriter: "RewriterHost | StrategyRewriterProtocol | GuardRewriterProtocol",
  norm_args: list[cst.Arg],
  details: OperationDef | typing.Mapping[str, RuntimeTensorOrValue],
  target_impl: FrameworkVariant | typing.Mapping[str, RuntimeTensorOrValue],
) -> list[cst.Arg]:
  """Wrap arguments with rank assertion helper calls if required by strict mode.

  Args:
      rewriter: The CST rewriter instance containing context.
      norm_args: The normalized list of arguments.
      details: Typed ``OperationDef`` or details of the standard API.
      target_impl: Typed ``FrameworkVariant`` or target framework implementation details.

  Returns:
      List[cst.Arg]: A new list of arguments, potentially wrapped in assertion logic.
  """
  guards_map, target_arg_map = _extract_guards_and_target_args(details, target_impl)

  if not guards_map:
    return norm_args

  new_args = []
  guards_applied = False

  for arg in norm_args:
    arg_key = arg.keyword.value if arg.keyword else None
    found_std_name = None

    if arg_key:
      found = [s for s, t in target_arg_map.items() if t == arg_key]
      if found:
        found_std_name = found[0]
      elif arg_key in guards_map:
        found_std_name = arg_key

    if found_std_name and found_std_name in guards_map:
      rank = guards_map[found_std_name]
      wrapper = cst.Call(
        func=cst.Name("_check_rank"),
        args=[
          cst.Arg(value=arg.value),
          cst.Arg(value=cst.Integer(str(rank))),
        ],
      )
      new_args.append(arg.with_changes(value=wrapper))
      guards_applied = True
    else:
      new_args.append(arg)

  if guards_applied and isinstance(rewriter, GuardRewriterProtocol):
    hook_ctx = rewriter.context.hook_context
    if hook_ctx is not None and not hook_ctx.metadata.get("strict_helper_injected"):
      hook_ctx.inject_preamble(STRICT_RANK_HELPER)
      hook_ctx.metadata["strict_helper_injected"] = True

  return new_args


def _infer_static_literal_rank(expr: cst.BaseExpression) -> int | None:
  """Infer tensor rank for nested list/tuple literal expressions when statically known.

  Args:
      expr: LibCST value expression.

  Returns:
      Non-negative integer rank for scalar/list/tuple literals, or `None` for dynamic expressions.
  """
  if isinstance(expr, (cst.Integer, cst.Float)):
    return 0
  if isinstance(expr, (cst.List, cst.Tuple)):
    if not expr.elements:
      return 1
    first_sub = _infer_static_literal_rank(expr.elements[0].value)
    return (1 + first_sub) if first_sub is not None else None
  return None


def validate_strict_guard_args(
  norm_args: typing.Sequence[cst.Arg],
  details: OperationDef | typing.Mapping[str, RuntimeTensorOrValue],
  target_impl: FrameworkVariant | typing.Mapping[str, RuntimeTensorOrValue],
) -> Validation[tuple[str, ...], tuple[cst.Arg, ...]]:
  """Validate static literal ranks across all `norm_args` simultaneously via applicative `Validation`.

  Args:
      norm_args: Normalized call arguments.
      details: Standard `OperationDef` or raw specification mapping.
      target_impl: Target `FrameworkVariant` or raw mapping.

  Returns:
      `Valid(tuple_of_args)` if no static rank violations exist, or `Invalid(all_violations)`.
  """
  guards_map, target_arg_map = _extract_guards_and_target_args(details, target_impl)
  checks: list[Validation[tuple[str, ...], None]] = []

  for arg in norm_args:
    arg_key = arg.keyword.value if arg.keyword else None
    found_std_name: str | None = None
    if arg_key:
      found = [s for s, t in target_arg_map.items() if t == arg_key]
      found_std_name = found[0] if found else (arg_key if arg_key in guards_map else None)

    if found_std_name is not None and found_std_name in guards_map:
      expected_rank = guards_map[found_std_name]
      actual_rank = _infer_static_literal_rank(arg.value)
      if actual_rank is not None and actual_rank != expected_rank:
        checks.append(
          Invalid((f"Strict Guard: Argument '{found_std_name}' expected rank {expected_rank}, got {actual_rank}.",))
        )
      else:
        checks.append(Valid(None))
    else:
      checks.append(Valid(None))

  errors: tuple[str, ...] = collect_unit_validations(tuple_monoid(), checks)
  if not errors:
    return Valid(tuple(norm_args))
  return Invalid(errors)
