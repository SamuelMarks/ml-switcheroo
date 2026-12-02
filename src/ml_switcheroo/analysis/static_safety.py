"""Static Safety Scanner and Feasibility Verifier via `Monoid` and `Semiring` Witnesses.

Inspects Concrete Syntax Trees (CST) to flag dynamic boolean tensor masking,
value-dependent control flow, unbounded `while` loops, and dynamic Autograd calls,
accumulating `StaticSafetyDiagnostic` records via `SAFETY_DIAGNOSTIC_MONOID`.
"""

from __future__ import annotations

from enum import Enum

import libcst as cst
import pydantic
from ml_switcheroo_ir import Monoid
from ml_switcheroo_ir.typeclasses import BOOL_ANY_MONOID, tuple_monoid
from typing_extensions import override


class StaticSafetyCategory(str, Enum):
  """Categories of static analysis boundaries and violations."""

  DYNAMIC_SHAPE = "DYNAMIC_SHAPE"
  VALUE_DEPENDENT_CONTROL_FLOW = "VALUE_DEPENDENT_CONTROL_FLOW"
  DATA_DEPENDENT_LOOP = "DATA_DEPENDENT_LOOP"
  DYNAMIC_AUTOGRAD = "DYNAMIC_AUTOGRAD"


class StaticSafetyDiagnostic(pydantic.BaseModel):
  """Diagnostic information for a static safety violation.

  Attributes:
      category: Classification of the static violation.
      message: Explanation of the static analysis limitation.
      recommendation: Actionable refactoring guidance for static compatibility.
      snippet: Code snippet or representation of the offending construct.
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  category: StaticSafetyCategory
  message: str
  recommendation: str
  snippet: str


SAFETY_DIAGNOSTIC_MONOID: Monoid[tuple[StaticSafetyDiagnostic, ...]] = tuple_monoid()


class _ValueCallFinder(cst.CSTVisitor):
  """Visitor accumulating tensor value extraction taint via `BOOL_ANY_MONOID`."""

  def __init__(self) -> None:
    """Initialize with `BOOL_ANY_MONOID.empty()` (`False`)."""
    self.found: bool = BOOL_ANY_MONOID.empty()

  @override
  def visit_Call(self, call_node: cst.Call) -> None:
    """Join `True` into `self.found` when `call_node` invokes `.item()`, `.all()`, `.any()`, or `.nonzero()`.

    Args:
        call_node: Call CST node to inspect.
    """
    if isinstance(call_node.func, cst.Attribute):
      is_value_extract = call_node.func.attr.value in ("item", "all", "any", "nonzero")
      self.found = BOOL_ANY_MONOID.combine(self.found, is_value_extract)


class StaticSafetyScanner(cst.CSTVisitor):
  """Visitor flagging dynamic and non-static language constructs in CST."""

  def __init__(self) -> None:
    """Initialize the StaticSafetyScanner with `SAFETY_DIAGNOSTIC_MONOID.empty()`."""
    self._diagnostics_tuple: tuple[StaticSafetyDiagnostic, ...] = SAFETY_DIAGNOSTIC_MONOID.empty()

  @property
  def diagnostics(self) -> list[StaticSafetyDiagnostic]:
    """Return accumulated `StaticSafetyDiagnostic` records as a list.

    Returns:
        List of `StaticSafetyDiagnostic` items.
    """
    return list(self._diagnostics_tuple)

  def _emit(self, diag: StaticSafetyDiagnostic) -> None:
    """Append `diag` via `SAFETY_DIAGNOSTIC_MONOID`.

    Args:
        diag: `StaticSafetyDiagnostic` item to record.
    """
    self._diagnostics_tuple = SAFETY_DIAGNOSTIC_MONOID.combine(self._diagnostics_tuple, (diag,))

  @override
  def visit_Subscript(self, node: cst.Subscript) -> None:
    """Detect dynamic boolean tensor masking in subscripts.

    Args:
        node: Subscript CST node being visited.
    """
    for slice_element in node.slice:
      slice_val = slice_element.slice
      if isinstance(slice_val, cst.Index):
        val = slice_val.value
        if isinstance(val, (cst.Comparison, cst.BooleanOperation, cst.BinaryOperation)):
          self._emit(
            StaticSafetyDiagnostic(
              category=StaticSafetyCategory.DYNAMIC_SHAPE,
              message="Dynamic boolean tensor masking creates value-dependent output dimensions.",
              recommendation="Use static masking with where() or pad to fixed capacity with attention masks.",
              snippet="tensor[condition]",
            )
          )

  @override
  def visit_If(self, node: cst.If) -> None:
    """Detect value-dependent branching on tensor contents.

    Args:
        node: If statement CST node being visited.
    """
    finder = _ValueCallFinder()
    node.test.visit(finder)
    if finder.found:
      self._emit(
        StaticSafetyDiagnostic(
          category=StaticSafetyCategory.VALUE_DEPENDENT_CONTROL_FLOW,
          message="Value-dependent branching on tensor values cannot be traced statically.",
          recommendation="Replace dynamic if/else branching with tensor selection (e.g. where/select).",
          snippet="if tensor.item() > ...:",
        )
      )

  @override
  def visit_While(self, node: cst.While) -> None:
    """Detect while loops without static trip counts.

    Args:
        node: While statement CST node being visited.
    """
    is_static_counter = isinstance(node.test, cst.Comparison) and (
      isinstance(node.test.left, cst.Integer)
      or any(isinstance(comp.comparator, cst.Integer) for comp in node.test.comparisons)
    )
    if not is_static_counter:
      self._emit(
        StaticSafetyDiagnostic(
          category=StaticSafetyCategory.DATA_DEPENDENT_LOOP,
          message="Dynamic while-loop without static trip count detected.",
          recommendation="Replace with bounded for-loop or functional scan operator (e.g., lax.scan).",
          snippet="while condition:",
        )
      )

  @override
  def visit_Call(self, node: cst.Call) -> None:
    """Detect dynamic Autograd and gradient invocations in forward paths.

    Args:
        node: Call CST node being visited.
    """
    func_name: str | None = None
    if isinstance(node.func, cst.Attribute):
      val = node.func.value
      if (isinstance(val, cst.Attribute) and val.attr.value == "autograd") or (
        isinstance(val, cst.Name) and val.value == "autograd"
      ):
        func_name = f"autograd.{node.func.attr.value}"
      elif node.func.attr.value in ("backward", "grad"):
        func_name = node.func.attr.value

    if func_name in ("autograd.grad", "autograd.backward", "backward"):
      self._emit(
        StaticSafetyDiagnostic(
          category=StaticSafetyCategory.DYNAMIC_AUTOGRAD,
          message="Dynamic Autograd invocation in model execution path.",
          recommendation="Separate backward differentiation passes from pure static forward representations.",
          snippet=str(func_name),
        )
      )

  @classmethod
  def scan(cls, code_or_module: str | cst.Module) -> list[StaticSafetyDiagnostic]:
    """Scan source code or CST module for static safety boundaries.

    Args:
        code_or_module: Python source code string or parsed LibCST `Module`.

    Returns:
        List of detected `StaticSafetyDiagnostic` objects.
    """
    module = cst.parse_module(code_or_module) if isinstance(code_or_module, str) else code_or_module
    scanner = cls()
    module.visit(scanner)
    return scanner.diagnostics


def analyze_static_safety(module: cst.Module) -> tuple[StaticSafetyDiagnostic, ...]:
  """Pure functional entry point scanning ``module`` and returning immutable ``StaticSafetyDiagnostic`` records.

  Args:
      module: Parsed LibCST `Module` to inspect.

  Returns:
      Immutable tuple of `StaticSafetyDiagnostic` records.
  """
  scanner = StaticSafetyScanner()
  module.visit(scanner)
  return scanner._diagnostics_tuple


__all__ = [
  "SAFETY_DIAGNOSTIC_MONOID",
  "StaticSafetyCategory",
  "StaticSafetyDiagnostic",
  "StaticSafetyScanner",
  "analyze_static_safety",
]
