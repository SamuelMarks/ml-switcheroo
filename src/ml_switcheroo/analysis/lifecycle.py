"""Lifecycle Analysis for Class Member Initialization via `Monoid` Witnesses.

Verifies that class attributes accessed in `forward`/`__call__`/`call` are initialized
in `__init__`, accumulating member sets via `frozenset_union_monoid()` and warning
records via `tuple_monoid()`.
"""

from __future__ import annotations

import dataclasses

import libcst as cst
from ml_switcheroo_ir import Monoid
from ml_switcheroo_ir.typeclasses import frozenset_union_monoid, tuple_monoid
from typing_extensions import override

MEMBER_SET_MONOID: Monoid[frozenset[str]] = frozenset_union_monoid()


@dataclasses.dataclass(frozen=True, slots=True)
class LifecycleWarning:
  """Immutable record describing class attributes accessed in forward but absent in ``__init__``.

  Attributes:
      class_name: Name of the enclosing class.
      missing_members: Sorted tuple of uninitialized attribute names.
  """

  class_name: str
  missing_members: tuple[str, ...]

  def format_message(self) -> str:
    """Format a human-readable diagnostic warning string.

    Returns:
        Formatted lifecycle warning string.
    """
    return (
      f"Class '{self.class_name}': Members used in forward/call "
      f"but not initialized in __init__: {', '.join(self.missing_members)}"
    )


LIFECYCLE_WARNING_MONOID: Monoid[tuple[LifecycleWarning, ...]] = tuple_monoid()


@dataclasses.dataclass(slots=True)
class _ClassContext:
  """Track monoidal member-set state for the current class scope.

  Attributes:
      name: Name of the class being analyzed.
      initialized_members: Frozenset of attributes assigned in ``__init__``.
      used_in_forward: Frozenset of attributes accessed in ``forward`` methods.
      in_init: Flag indicating if traversal is inside ``__init__``.
      in_forward: Flag indicating if traversal is inside a forward method.
  """

  name: str
  initialized_members: frozenset[str] = dataclasses.field(default_factory=MEMBER_SET_MONOID.empty)
  used_in_forward: frozenset[str] = dataclasses.field(default_factory=MEMBER_SET_MONOID.empty)
  in_init: bool = False
  in_forward: bool = False


class InitializationTracker(cst.CSTVisitor):
  """Scan classes to ensure members used in forward are initialized in ``__init__``."""

  def __init__(self) -> None:
    """Initialize the tracker with empty monoidal state."""
    self._diagnostics_tuple: tuple[LifecycleWarning, ...] = LIFECYCLE_WARNING_MONOID.empty()
    self._scope_stack: list[_ClassContext] = []

  @property
  def diagnostics(self) -> list[LifecycleWarning]:
    """Return accumulated `LifecycleWarning` records as a list.

    Returns:
        List of `LifecycleWarning` items in discovery order.
    """
    return list(self._diagnostics_tuple)

  @property
  def warnings(self) -> list[str]:
    """Return formatted lifecycle warning messages.

    Returns:
        List of formatted warning strings.
    """
    return [diag.format_message() for diag in self._diagnostics_tuple]

  @override
  def visit_ClassDef(self, node: cst.ClassDef) -> None:
    """Enter a class definition and push a new `_ClassContext`.

    Args:
        node: Class definition CST node.
    """
    self._scope_stack.append(_ClassContext(name=node.name.value))

  @override
  def leave_ClassDef(self, node: cst.ClassDef) -> None:
    """Exit a class definition and record any uninitialized forward attributes.

    Args:
        node: Class definition CST node.
    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack.pop()
    missing = ctx.used_in_forward - ctx.initialized_members
    if missing:
      diag = LifecycleWarning(class_name=ctx.name, missing_members=tuple(sorted(missing)))
      self._diagnostics_tuple = LIFECYCLE_WARNING_MONOID.combine(self._diagnostics_tuple, (diag,))

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Track entry into `__init__` or `forward`/`__call__`/`call` methods.

    Args:
        node: Function definition CST node.
    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack[-1]
    func_name = node.name.value
    if func_name == "__init__":
      ctx.in_init = True
    elif func_name in ("forward", "__call__", "call"):
      ctx.in_forward = True

  @override
  def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Exit function scope and reset `in_init` / `in_forward` flags.

    Args:
        node: Function definition CST node.
    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack[-1]
    func_name = node.name.value
    if func_name == "__init__":
      ctx.in_init = False
    elif func_name in ("forward", "__call__", "call"):
      ctx.in_forward = False

  @override
  def visit_Assign(self, node: cst.Assign) -> None:
    """Track assignments to `self.x` inside `__init__`.

    Args:
        node: Assignment CST node.
    """
    if not self._scope_stack:
      return
    ctx = self._scope_stack[-1]
    if ctx.in_init:
      for target in node.targets:
        self._check_assignment_target(target.target, ctx)

  @override
  def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
    """Track annotated assignments (`self.x: int = ...`) inside `__init__`.

    Args:
        node: Annotated assignment CST node.
    """
    if not self._scope_stack:
      return
    ctx = self._scope_stack[-1]
    if ctx.in_init:
      self._check_assignment_target(node.target, ctx)

  @override
  def visit_Attribute(self, node: cst.Attribute) -> None:
    """Track `self.x` attribute reads inside `forward`.

    Args:
        node: Attribute access CST node.
    """
    if not self._scope_stack:
      return
    ctx = self._scope_stack[-1]
    if ctx.in_forward and self._is_self(node.value):
      ctx.used_in_forward = MEMBER_SET_MONOID.combine(
        ctx.used_in_forward,
        frozenset({node.attr.value}),
      )

  def _check_assignment_target(self, node: cst.BaseExpression, ctx: _ClassContext) -> None:
    """Extract `self.<attr>` names from simple or tuple/list assignment targets.

    Args:
        node: Assignment target expression CST node.
        ctx: Active `_ClassContext`.
    """
    if isinstance(node, cst.Attribute) and self._is_self(node.value):
      ctx.initialized_members = MEMBER_SET_MONOID.combine(
        ctx.initialized_members,
        frozenset({node.attr.value}),
      )
    elif isinstance(node, (cst.Tuple, cst.List)):
      for element in node.elements:
        self._check_assignment_target(element.value, ctx)

  def _is_self(self, node: cst.BaseExpression) -> bool:
    """Check whether `node` is `Name('self')`.

    Args:
        node: Expression CST node.

    Returns:
        `True` if `node` is `cst.Name(value='self')`.
    """
    return isinstance(node, cst.Name) and node.value == "self"


@dataclasses.dataclass(frozen=True, slots=True)
class LifecycleReport:
  """Immutable report of class member initialization lifecycle warnings.

  Attributes:
      records: Immutable tuple of `LifecycleWarning` items.
      warnings: Immutable tuple of formatted warning strings.
  """

  records: tuple[LifecycleWarning, ...] = ()
  warnings: tuple[str, ...] = ()


def analyze_lifecycle(module: cst.Module) -> LifecycleReport:
  """Pure functional class lifecycle check returning an immutable `LifecycleReport`.

  Args:
      module: Parsed LibCST `Module` to inspect.

  Returns:
      Frozen `LifecycleReport` containing `records` and `warnings`.
  """
  tracker = InitializationTracker()
  module.visit(tracker)
  return LifecycleReport(
    records=tracker._diagnostics_tuple,
    warnings=tuple(tracker.warnings),
  )


__all__ = [
  "LIFECYCLE_WARNING_MONOID",
  "MEMBER_SET_MONOID",
  "InitializationTracker",
  "LifecycleReport",
  "LifecycleWarning",
  "analyze_lifecycle",
]
