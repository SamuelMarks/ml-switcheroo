"""Plugin for Statically Unrolling Loops.

JAX and XLA-based frameworks generally require functional loops (``scan``, ``fori_loop``)
which are difficult to automatically generate from imperative Python ``for`` loops
due to complex variable scoping and state containment rules.

However, many neural network definitions use loops over **fixed constants**
(e.g., ``for i in range(3): layer(x)``). Unrolling these provides a valid,
optimizable graph structure without requiring complex functional rewrite logic.

Usage:
    This plugin registers the hook ``transform_for_loop_static``. It is invoked
    by the ``ControlFlowMixin`` prior to general loop safety scanners.

Process:
    1.  **Analysis**: Detects ``for i in range(N)`` where N is a static integer literal.
    2.  **Safety**: Checks if N is within a reasonable limit to prevent code explosion.
    3.  **Expansion**: Duplicates the loop body N times.
    4.  **Substitution**: Replaces usages of the loop variable (``i``) with the
        literal integer for that iteration (``0``, ``1``, etc.).
    5.  **Output**: Returns a ``cst.FlattenSentinel[cst.BaseStatement]`` containing the list of statements.
"""

import typing

import libcst as cst
from typing_extensions import override

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.hooks import HookContext, register_hook
from ml_switcheroo.exceptions import PreambleInjectionError
from ml_switcheroo.types import PartialProtocol


@typing.runtime_checkable
class _RuntimeConfigContextProtocol(typing.Protocol):
  """Protocol for hook contexts exposing ``_runtime_config``."""

  @property
  def _runtime_config(self) -> RuntimeConfig | PartialProtocol | None:
    """Return bound runtime configuration object.

    Returns:
        Runtime configuration object or ``None``.
    """
    ...


class LoopVarReplacer(cst.CSTTransformer):
  """Support visitor to replace loop variable value references with a constant integer."""

  def __init__(self, var_name: str, value: int) -> None:
    """Initialize the replacer.

    Args:
        var_name: The identifier string of the loop variable.
        value: The current iteration index.

    """
    self.var_name = var_name
    self.value = value
    self._ignored_name_ids: set[int] = set()

  @override
  def visit_Attribute(self, node: cst.Attribute) -> bool | None:
    """Skip replacing attribute suffixes (e.g. ``opt.step`` when loop var is ``step``).

    Args:
        node: Attribute CST node.

    Returns:
        ``True`` to continue visiting receiver expression.
    """
    self._ignored_name_ids.add(id(node.attr))
    return True

  @override
  def visit_Arg(self, node: cst.Arg) -> bool | None:
    """Skip replacing keyword argument labels (e.g. ``f(i=i)``).

    Args:
        node: Arg CST node.

    Returns:
        ``True`` to continue visiting argument value.
    """
    if node.keyword is not None:
      self._ignored_name_ids.add(id(node.keyword))
    return True

  @override
  def visit_Lambda(self, node: cst.Lambda) -> bool | None:
    """Skip replacing inside a ``lambda`` body when a lambda parameter shadows ``self.var_name``.

    Args:
        node: Lambda CST node.

    Returns:
        ``False`` when ``self.var_name`` is shadowed by a parameter, else ``True``.
    """
    params = (*node.params.posonly_params, *node.params.params, *node.params.kwonly_params)
    return not any(p.name.value == self.var_name for p in params)

  @override
  def visit_AssignTarget(self, node: cst.AssignTarget) -> bool | None:
    """Skip replacing direct assignment target identifiers (preventing ``0 = ...``).

    Args:
        node: AssignTarget CST node.

    Returns:
        ``True`` to continue visiting subscript indices if present.
    """
    if isinstance(node.target, cst.Name):
      self._ignored_name_ids.add(id(node.target))
    return True

  @override
  def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.BaseExpression:
    """Replace occurrences of variables matching `var_name` with `Integer(value)`.

    Args:
        original_node: The original CST Name node before visiting children.
        updated_node: The updated CST Name node after visiting children.

    Returns:
        The replaced Integer node if the variable name matches `var_name`,
        otherwise the updated_node itself.
    """
    if id(original_node) not in self._ignored_name_ids and original_node.value == self.var_name:
      return cst.Integer(str(self.value))
    return updated_node


class _LoopControlHazardScanner(cst.CSTVisitor):
  """Detect direct ``break``, ``continue``, or loop-variable reassignment inside a loop body."""

  def __init__(self, loop_var: str) -> None:
    """Initialize the hazard scanner.

    Args:
        loop_var: Loop target variable name.
    """
    self.loop_var = loop_var
    self.has_hazard = False
    self._nested_loop_depth = 0

  @override
  def visit_For(self, node: cst.For) -> bool | None:
    """Enter a nested ``for`` loop scope.

    Args:
        node: Nested CST For node.

    Returns:
        ``True`` to traverse nested body for loop-variable mutation checks.
    """
    self._nested_loop_depth += 1
    if isinstance(node.target, cst.Name) and node.target.value == self.loop_var:
      self.has_hazard = True
    return not self.has_hazard

  @override
  def leave_For(self, node: cst.For) -> None:
    """Exit a nested ``for`` loop scope.

    Args:
        node: Nested CST For node.
    """
    self._nested_loop_depth -= 1

  @override
  def visit_While(self, node: cst.While) -> bool | None:
    """Enter a nested ``while`` loop scope.

    Args:
        node: Nested CST While node.

    Returns:
        ``True`` to traverse nested body.
    """
    self._nested_loop_depth += 1
    return not self.has_hazard

  @override
  def leave_While(self, node: cst.While) -> None:
    """Exit a nested ``while`` loop scope.

    Args:
        node: Nested CST While node.
    """
    self._nested_loop_depth -= 1

  @override
  def visit_Break(self, node: cst.Break) -> None:
    """Flag direct ``break`` statements targeting the unrolled loop.

    Args:
        node: CST Break node.
    """
    if self._nested_loop_depth == 0:
      self.has_hazard = True

  @override
  def visit_Continue(self, node: cst.Continue) -> None:
    """Flag direct ``continue`` statements targeting the unrolled loop.

    Args:
        node: CST Continue node.
    """
    if self._nested_loop_depth == 0:
      self.has_hazard = True

  @override
  def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
    """Flag direct reassignment of ``loop_var``.

    Args:
        node: CST AssignTarget node.
    """
    if isinstance(node.target, cst.Name) and node.target.value == self.loop_var:
      self.has_hazard = True

  @override
  def visit_AugAssign(self, node: cst.AugAssign) -> None:
    """Flag augmented reassignment of ``loop_var``.

    Args:
        node: CST AugAssign node.
    """
    if isinstance(node.target, cst.Name) and node.target.value == self.loop_var:
      self.has_hazard = True


def _extract_static_range_limit(iter_node: cst.BaseExpression) -> int | None:
  """Extract bounded static integer limit ``N`` from ``range(N)`` if ``N <= 16``.

  Args:
      iter_node: ``For.iter`` expression node.

  Returns:
      Static range bound ``N`` when ``0 <= N <= 16``, otherwise ``None``.
  """
  if not isinstance(iter_node, cst.Call):
    return None
  func_name = iter_node.func.value if isinstance(iter_node.func, cst.Name) else ""
  if func_name != "range" or len(iter_node.args) != 1 or not isinstance(iter_node.args[0].value, cst.Integer):
    return None
  try:
    limit = int(iter_node.args[0].value.value)
    return limit if limit <= 16 else None
  except ValueError:
    return None


def _attach_iteration_leading_lines(
  stmt: cst.BaseStatement,
  node: cst.For,
  header_comment: cst.Comment | None,
  *,
  iter_idx: int,
  limit: int,
  on_device: bool,
) -> cst.BaseStatement:
  """Prepend preserved loop comments and optional on-device telemetry markers to the first statement of an iteration.

  Args:
      stmt: First unrolled statement in iteration ``iter_idx``.
      node: Original ``cst.For`` loop node.
      header_comment: Optional trailing comment from the ``for ...:`` header line.
      iter_idx: Current zero-based unroll iteration index.
      limit: Total unrolled iteration count.
      on_device: Whether on-device iteration comments are enabled.

  Returns:
      Updated ``cst.BaseStatement`` carrying combined leading lines.
  """
  extra_leading: list[cst.EmptyLine] = []
  if iter_idx == 0:
    extra_leading.extend(node.leading_lines)
    if header_comment is not None:
      extra_leading.append(cst.EmptyLine(comment=header_comment, newline=cst.Newline()))
  if on_device:
    extra_leading.append(
      cst.EmptyLine(comment=cst.Comment(f"# [on-device unrolled iter={iter_idx}/{limit}]"), newline=cst.Newline())
    )
  existing_leading = (
    list(stmt.leading_lines) if isinstance(stmt, (cst.SimpleStatementLine, cst.BaseCompoundStatement)) else []
  )
  return stmt.with_changes(leading_lines=[*extra_leading, *existing_leading])


@register_hook("transform_for_loop_static")
def unroll_static_loops(node: cst.For, ctx: HookContext) -> cst.For | cst.FlattenSentinel[cst.BaseStatement]:
  """Transform Unrolls loops with static ranges.

  Triggers:
      Invoked by ``ControlFlowMixin`` via the ``transform_for_loop_static`` key.

  Transformation:
      Input:
          for i in range(2):
              x = f(x, i)
      Output:
          x = f(x, 0)
          x = f(x, 1)

  Args:
      node (cst.For): The original For loop node.
      ctx (HookContext): The execution context (unused in this logic but required by protocol).

  Returns:
      Union[cst.For, cst.FlattenSentinel[cst.BaseStatement]]:
          - ``FlattenSentinel`` containing unrolled statements if successful.
          - Original ``node`` if the loop is dynamic or too large.

  Raises:
      PreambleInjectionError: If loop statement expansion yields a non-statement CST node.
  """
  limit = _extract_static_range_limit(node.iter)
  if limit is None or not isinstance(node.target, cst.Name) or not isinstance(node.body, cst.IndentedBlock):
    return node

  ctx_cand: HookContext | PartialProtocol = ctx
  on_device = (
    bool(ctx_cand._runtime_config.enable_on_device_execution)
    if isinstance(ctx_cand, _RuntimeConfigContextProtocol) and isinstance(ctx_cand._runtime_config, RuntimeConfig)
    else False
  )
  from ml_switcheroo.semantics.manager import SemanticsManager

  if (
    not on_device
    and isinstance(ctx_cand, HookContext)
    and type(ctx_cand.semantics) is SemanticsManager
    and bool(ctx_cand.semantics.framework_configs)
    and not ctx_cand.plugin_traits.requires_functional_control_flow
  ):
    return node

  loop_var = node.target.value
  hazard_scanner = _LoopControlHazardScanner(loop_var)
  node.body.visit(hazard_scanner)
  if hazard_scanner.has_hazard:
    return node

  original_statements = node.body.body
  header_comment = node.body.header.comment

  unrolled_stmts: list[cst.BaseStatement] = []
  for i in range(limit):
    replacer = LoopVarReplacer(loop_var, i)
    for stmt_idx, stmt in enumerate(original_statements):
      new_stmt = stmt.visit(replacer)
      if not isinstance(new_stmt, cst.BaseStatement):
        raise PreambleInjectionError(f"Unrolled loop body expected BaseStatement, got {type(new_stmt).__name__}.")
      if stmt_idx == 0:
        new_stmt = _attach_iteration_leading_lines(
          new_stmt, node, header_comment, iter_idx=i, limit=limit, on_device=on_device
        )
      unrolled_stmts.append(new_stmt)

  return cst.FlattenSentinel[cst.BaseStatement](unrolled_stmts)
