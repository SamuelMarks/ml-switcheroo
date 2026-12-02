"""Structural Anti-Pollution Linter via Deduplicating `Monoid` Witnesses.

Scans generated CST modules to verify zero forbidden source-framework imports,
aliases, or root attributes remain after transpilation, accumulating deduplicated
violation tuples via `VIOLATION_TUPLE_MONOID`.
"""

from __future__ import annotations

import typing

import libcst as cst
from ml_switcheroo_ir import Monoid, Semigroup
from ml_switcheroo_ir.typeclasses import frozenset_union_monoid
from typing_extensions import override

from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.types import FrameworkId

_ROOT_SET_MONOID: Monoid[frozenset[str]] = frozenset_union_monoid()


def _combine_dedup_violations(lhs: tuple[str, ...], rhs: tuple[str, ...]) -> tuple[str, ...]:
  """Concatenate `lhs` and `rhs` preserving first-seen order without duplicates.

  Args:
      lhs: Left violation tuple.
      rhs: Right violation tuple.

  Returns:
      Order-preserving deduplicated violation tuple.
  """
  return tuple(dict.fromkeys((*lhs, *rhs)))


VIOLATION_TUPLE_MONOID: Monoid[tuple[str, ...]] = Monoid(
  semigroup=Semigroup(combine=_combine_dedup_violations),
  empty=lambda: (),
)


class StructuralLinter(cst.CSTVisitor):
  """Scan CST for forbidden framework usage.

  Attributes:
      forbidden_roots: Frozenset of forbidden package root identifiers.
  """

  forbidden_roots: frozenset[str]

  def __init__(self, forbidden_roots: typing.Iterable[str]) -> None:
    """Initialize the linter.

    Args:
        forbidden_roots: Root package names that must not appear (e.g. `{'torch'}`).
    """
    self.forbidden_roots = _ROOT_SET_MONOID.combine(_ROOT_SET_MONOID.empty(), frozenset(forbidden_roots))
    self._violations_tuple: tuple[str, ...] = VIOLATION_TUPLE_MONOID.empty()
    self._local_aliases: dict[str, str] = {}
    self._context_stack: list[str] = []

  @property
  def violations(self) -> list[str]:
    """Return accumulated violation strings as a list.

    Returns:
        Ordered list of structural pollution violation messages.
    """
    return list(self._violations_tuple)

  def _record(self, msg: str) -> None:
    """Combine `msg` into `self._violations_tuple` via `VIOLATION_TUPLE_MONOID`.

    Args:
        msg: Violation message string.
    """
    self._violations_tuple = VIOLATION_TUPLE_MONOID.combine(self._violations_tuple, (msg,))

  def check(self, code: str | cst.Module) -> list[str]:
    """Run the linter on `code` (`str` or `cst.Module`) and return detected violation messages.

    Args:
        code: Python source string or parsed LibCST `Module` to validate.

    Returns:
        Ordered list of violation strings (empty if clean).
    """
    self._violations_tuple = VIOLATION_TUPLE_MONOID.empty()
    self._local_aliases = {}
    self._context_stack = []
    if isinstance(code, cst.Module):
      code.visit(self)
    else:
      try:
        tree = cst.parse_module(code)
        tree.visit(self)
      except (cst.ParserSyntaxError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        self._record(f"Linter Parse Error: {exc}")
    return self.violations

  @override
  def visit_Import(self, node: cst.Import) -> None:
    """Check `import x` and `import x as y` statements.

    Args:
        node: Import CST node.
    """
    self._context_stack.append("import")
    for alias in node.names:
      root = self._get_root_name(alias.name)
      if root in self.forbidden_roots:
        self._record(f"Forbidden Import: '{root}'")
        local_name = cst.ensure_type(alias.asname.name, cst.Name).value if alias.asname else root
        self._local_aliases[local_name] = root

  @override
  def leave_Import(self, node: cst.Import) -> None:
    """Exit the import scope context.

    Args:
        node: Import CST node being exited.
    """
    self._context_stack.pop()

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Check `from x import y` statements.

    Args:
        node: ImportFrom CST node.
    """
    self._context_stack.append("import")
    if node.module:
      module_name = self._get_full_name_from_node(node.module)
      root = module_name.split(".")[0]
      if root in self.forbidden_roots:
        self._record(f"Forbidden Import: 'from {module_name} ...'")
        if isinstance(node.names, cst.ImportStar):
          self._record(f"Forbidden Wildcard Import from '{root}'")
        else:
          for alias in node.names:
            local_name = (
              cst.ensure_type(alias.asname.name, cst.Name).value
              if alias.asname
              else cst.ensure_type(alias.name, cst.Name).value
            )
            self._local_aliases[local_name] = root

  @override
  def leave_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Exit the import-from scope context.

    Args:
        node: ImportFrom CST node being exited.
    """
    self._context_stack.pop()

  @override
  def visit_Name(self, node: cst.Name) -> None:
    """Check usage of aliased or direct forbidden package names outside import statements.

    Args:
        node: Name CST node.
    """
    if "import" in self._context_stack:
      return
    if node.value in self._local_aliases:
      root = self._local_aliases[node.value]
      self._record(f"Forbidden Usage: Alias '{node.value}' (alias of {root})")
    elif node.value in self.forbidden_roots:
      self._record(f"Forbidden Usage: Direct access '{node.value}'")

  @override
  def visit_Attribute(self, node: cst.Attribute) -> None:
    """Check qualified attribute accesses on forbidden aliases or roots.

    Args:
        node: Attribute CST node.
    """
    if isinstance(node.value, cst.Name):
      name = node.value.value
      if name in self._local_aliases:
        root = self._local_aliases[name]
        self._record(f"Forbidden Attribute: '{name}.{node.attr.value}' (alias of {root})")
      elif name in self.forbidden_roots:
        self._record(f"Forbidden Attribute: Direct root '{name}.{node.attr.value}'")

  def _get_root_name(self, node: cst.BaseExpression) -> str:
    """Extract root package from dotted path node.

    Args:
        node: Expression CST node.

    Returns:
        Root package string.
    """
    if isinstance(node, cst.Name):
      return node.value
    if isinstance(node, cst.Attribute):
      return self._get_root_name(node.value)
    return ""

  def _get_full_name_from_node(self, node: cst.BaseExpression) -> str:
    """Recursively resolve CST node to a dot-separated string.

    Args:
        node: Expression CST node.

    Returns:
        Full dot-separated string name.
    """
    if isinstance(node, cst.Name):
      return node.value
    if isinstance(node, cst.Attribute):
      return f"{self._get_full_name_from_node(node.value)}.{node.attr.value}"
    return ""


_KNOWN_FRAMEWORK_ROOTS: frozenset[str] = frozenset(
  {"torch", "jax", "flax", "mlx", "tensorflow", "tf", "keras", "paxml", "praxis"}
)


def _allowed_roots_for_target(target: str) -> frozenset[str]:
  """Map `target` framework key to root package names permitted in output code.

  Args:
      target: Target framework identifier.

  Returns:
      Frozenset of allowed root package identifiers.
  """
  t = target.strip().lower()
  if t in ("flax_nnx", "flax"):
    return frozenset({"flax", "jax"})
  if t == "paxml":
    return frozenset({"paxml", "praxis", "jax"})
  if t in ("tensorflow", "tf"):
    return frozenset({"tensorflow", "tf", "keras"})
  if t == "keras":
    return frozenset({"keras"})
  return frozenset({t})


def lint_structure(
  module: cst.Module,
  target: FrameworkId | str,
  forbidden_roots: typing.AbstractSet[str] | None = None,
) -> tuple[Diagnostic, ...]:
  """Pure structural anti-pollution check returning immutable `Diagnostic` records.

  Args:
      module: Parsed LibCST `Module` to validate.
      target: Target framework key (`FrameworkId` or `str`).
      forbidden_roots: Optional explicit set of forbidden root package names.

  Returns:
      Immutable tuple of `Diagnostic` items (`STRUCTURAL_POLLUTION`, `ERROR`).
  """
  roots = (
    frozenset(forbidden_roots)
    if forbidden_roots is not None
    else (_KNOWN_FRAMEWORK_ROOTS - _allowed_roots_for_target(str(target)))
  )
  linter = StructuralLinter(roots)
  linter.check(module)
  return tuple(
    Diagnostic(
      code="STRUCTURAL_POLLUTION",
      severity=DiagnosticSeverity.ERROR,
      message=violation,
    )
    for violation in linter._violations_tuple
  )


__all__ = ["VIOLATION_TUPLE_MONOID", "StructuralLinter", "lint_structure"]
