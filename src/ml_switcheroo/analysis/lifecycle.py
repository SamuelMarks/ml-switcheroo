"""Lifecycle Analysis for Class Member Initialization.

This module provides the `InitializationTracker`, a static analysis tool that
verifies that class members used in the forward pass (inference) are properly
defined in the initialization phase (`__init__`).

This check helps detect:
1.  Dynamic attribute definition (valid in Python, often invalid in static graph compilation like JAX/XLA).
2.  Typos in member names between init and forward.
3.  Implicit state that might be lost during transpilation if not explicitly declared.
"""

import dataclasses

import libcst as cst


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


@dataclasses.dataclass(slots=True)
class _ClassContext:
  """Track state for the current class scope.

  Attributes:
      name: Name of the class being analyzed.
      initialized_members: Set of attributes assigned in ``__init__``.
      used_in_forward: Set of attributes accessed in ``forward`` methods.
      in_init: Flag indicating if traversal is inside ``__init__``.
      in_forward: Flag indicating if traversal is inside a forward method.
  """

  name: str
  initialized_members: set[str] = dataclasses.field(default_factory=set)
  used_in_forward: set[str] = dataclasses.field(default_factory=set)
  in_init: bool = False
  in_forward: bool = False


class InitializationTracker(cst.CSTVisitor):
  """Scan classes to ensure members used in forward are initialized in __init__.

  It maintains a stack of Class Contexts to handle nested class definitions correctly.
  """

  def __init__(self) -> None:
    """Initialize the tracker with empty state."""
    self.warnings: list[str] = []
    self.diagnostics: list[LifecycleWarning] = []
    self._scope_stack: list[_ClassContext] = []

  def visit_ClassDef(self, node: cst.ClassDef) -> None:
    """Enter a class definition.

    Pushes a new Context onto the stack.

    Args:
        node: The class definition node.

    """
    self._scope_stack.append(_ClassContext(name=node.name.value))

  def leave_ClassDef(self, node: cst.ClassDef) -> None:
    """Exit a class definition and computes the difference between usages and inits.

    If discrepancies are found, they are recorded in `self.warnings`.

    Args:
        node: The class definition node.

    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack.pop()

    # Check for members used but not initialized
    # We assume members starting with '_' are private/internal and might be ignored,
    # but stricter graph compilers might still care. For now, we check all.
    missing = ctx.used_in_forward - ctx.initialized_members

    if missing:
      sorted_missing = tuple(sorted(missing))
      diag = LifecycleWarning(class_name=ctx.name, missing_members=sorted_missing)
      self.diagnostics.append(diag)
      self.warnings.append(diag.format_message())

  def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Track entry into __init__ or forward/call methods.

    Sets context flags `in_init` or `in_forward`.

    Args:
        node: The function definition node.

    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack[-1]
    func_name = node.name.value

    if func_name == "__init__":
      ctx.in_init = True
    elif func_name in ["forward", "__call__", "call"]:
      ctx.in_forward = True

  def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Exit function scope.

    Resets context flags.

    Args:
        node: The function definition node.

    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack[-1]
    func_name = node.name.value

    if func_name == "__init__":
      ctx.in_init = False
    elif func_name in ["forward", "__call__", "call"]:
      ctx.in_forward = False

  def visit_Assign(self, node: cst.Assign) -> None:
    """Track assignments to `self.x` inside `__init__`.

    Args:
        node: The assignment node.

    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack[-1]
    if ctx.in_init:
      # Check targets for self.attribute
      for target in node.targets:
        self._check_assignment_target(target.target, ctx)

  def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
    """Track annotated assignments (`self.x: int = ...`) inside `__init__`.

    Args:
        node: The annotated assignment node.

    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack[-1]
    if ctx.in_init:
      self._check_assignment_target(node.target, ctx)

  def visit_Attribute(self, node: cst.Attribute) -> None:
    """Track attribute access (`self.x`) inside `forward`.

    Args:
        node: The attribute access node.

    """
    if not self._scope_stack:
      return

    ctx = self._scope_stack[-1]

    # We only care about usage tracking in forward methods
    # Check if accessing 'self.something'
    # Note: We visit children, so 'self.layer.sublayer' will trigger twice?
    # 'self.layer' -> Attribute(value=Name(self), attr=layer)
    # 'self.layer.sublayer' -> Attribute(value=Attribute(self, layer), attr=sublayer)
    # We want the root member on self.
    if ctx.in_forward and self._is_self(node.value):
      member_name = node.attr.value
      ctx.used_in_forward.add(member_name)

  def _check_assignment_target(self, node: cst.BaseExpression, ctx: _ClassContext) -> None:
    """Support to extract attribute name from assignment target.

    Recurses for tuple unpacking.

    Args:
        node: The target expression node.
        ctx: Current class context.

    """
    # We look for self.name
    if isinstance(node, cst.Attribute) and self._is_self(node.value):
      ctx.initialized_members.add(node.attr.value)
    # Handle tuple unpacking? (self.x, self.y) = (1, 2)
    elif isinstance(node, (cst.Tuple, cst.List)):
      for element in node.elements:
        # Recursively check element.value
        self._check_assignment_target(element.value, ctx)

  def _is_self(self, node: cst.BaseExpression) -> bool:
    """Check if a node is the Name 'self'.

    Args:
        node: The node to check.

    Returns:
        True if it is a Name node with value 'self'.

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
      Frozen `LifecycleReport`.
  """
  tracker = InitializationTracker()
  module.visit(tracker)
  return LifecycleReport(
    records=tuple(tracker.diagnostics),
    warnings=tuple(tracker.warnings),
  )
