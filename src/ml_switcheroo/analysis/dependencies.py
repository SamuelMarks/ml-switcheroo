"""Static Dependency Reachability Analysis via `Monoid` and `BoundedLattice` Witnesses.

Identifies unmapped third-party package imports in a LibCST module, accumulating
known semantic roots and unmapped package roots via `PACKAGE_SET_MONOID` and
`PACKAGE_TAINT_LATTICE` (`BoundedLattice[frozenset[str]]`).
"""

from __future__ import annotations

import dataclasses
import functools
import sys
import typing

import libcst as cst
from ml_switcheroo_ir import BoundedLattice, Monoid
from ml_switcheroo_ir.typeclasses import frozenset_union_monoid
from typing_extensions import override

from ml_switcheroo.analysis.cfg import BOOL_REACHABILITY_SEMIRING, make_frozenset_bounded_lattice
from ml_switcheroo.semantics.manager import SemanticsManager

PACKAGE_SET_MONOID: Monoid[frozenset[str]] = frozenset_union_monoid()


@typing.runtime_checkable
class _ImportDataProtocol(typing.Protocol):
  """Protocol for semantics managers exposing ``import_data``.

  Attributes:
      import_data: Mapping from dotted source module to target import triple.
  """

  import_data: dict[str, tuple[str, str | None, str | None]]


def make_dependency_lattice(universe: frozenset[str]) -> BoundedLattice[frozenset[str]]:
  """Construct a subset `BoundedLattice[frozenset[str]]` over candidate package roots.

  Args:
      universe: Frozenset of candidate package root names.

  Returns:
      `BoundedLattice[frozenset[str]]` witness.
  """
  return make_frozenset_bounded_lattice(universe)


class DependencyScanner(cst.CSTVisitor):
  """Scan for 3rd-party imports not covered by the Semantic Knowledge Base."""

  def __init__(self, semantics: SemanticsManager, source_framework: str) -> None:
    """Initialize the scanner.

    Args:
        semantics: Semantics manager containing valid import maps.
        source_framework: Root name of the source framework to ignore.
    """
    self.semantics: SemanticsManager = semantics
    self.source_framework: str = source_framework
    self._unknown_frozenset: frozenset[str] = PACKAGE_SET_MONOID.empty()

    roots_iter = (
      (frozenset({str(key).split(".")[0]}) for key in semantics.import_data)
      if isinstance(semantics, _ImportDataProtocol) and isinstance(semantics.import_data, dict)
      else ()
    )
    self._known_semantic_roots: frozenset[str] = functools.reduce(
      PACKAGE_SET_MONOID.combine,
      roots_iter,
      PACKAGE_SET_MONOID.empty(),
    )

  @property
  def unknown_imports(self) -> set[str]:
    """Return accumulated unknown third-party root packages as a set view.

    Returns:
        Set of unmapped third-party package root strings.
    """
    return set(self._unknown_frozenset)

  @override
  def visit_Import(self, node: cst.Import) -> None:
    """Visit `import x` and `import x.y` statements.

    Args:
        node: Import statement CST node.
    """
    for alias in node.names:
      root_pkg = self._get_root_package(alias.name)
      self._validate_package(root_pkg)

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Visit `from x import y` statements (ignoring relative imports).

    Args:
        node: ImportFrom statement CST node.
    """
    if node.relative or not node.module:
      return
    root_pkg = self._get_root_package(node.module)
    self._validate_package(root_pkg)

  def _get_root_package(self, node: cst.BaseExpression) -> str:
    """Extract the leftmost root package identifier from `node`.

    Args:
        node: Module path expression CST node.

    Returns:
        Root identifier string or empty string if unresolvable.
    """
    curr = node
    while isinstance(curr, cst.Attribute):
      curr = curr.value
    if isinstance(curr, cst.Name):
      return curr.value
    return ""

  def _validate_package(self, pkg_name: str) -> None:
    """Classify `pkg_name` using `BOOL_REACHABILITY_SEMIRING` and accumulate unknown roots monoidally.

    Args:
        pkg_name: Root package identifier string.
    """
    if not pkg_name:
      return

    is_exempt = functools.reduce(
      BOOL_REACHABILITY_SEMIRING.add,
      (
        pkg_name == self.source_framework,
        self._is_stdlib(pkg_name),
        pkg_name in self._known_semantic_roots,
      ),
      BOOL_REACHABILITY_SEMIRING.zero(),
    )
    if not is_exempt:
      self._unknown_frozenset = PACKAGE_SET_MONOID.combine(
        self._unknown_frozenset,
        frozenset({pkg_name}),
      )

  def _is_stdlib(self, name: str) -> bool:
    """Determine if `name` is part of the Python Standard Library.

    Args:
        name: Package root identifier.

    Returns:
        `True` if `name` belongs to `sys.stdlib_module_names` or `sys.builtin_module_names`.
    """
    return BOOL_REACHABILITY_SEMIRING.add(
      name in sys.stdlib_module_names,
      name in sys.builtin_module_names,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class DependencyReport:
  """Immutable third-party dependency audit report.

  Attributes:
      unknown_imports: Sorted tuple of unmapped third-party package root names.
  """

  unknown_imports: tuple[str, ...] = ()


def analyze_dependencies(
  module: cst.Module,
  semantics: SemanticsManager,
  source_framework: str,
) -> DependencyReport:
  """Pure functional dependency scan returning an immutable `DependencyReport`.

  Args:
      module: Parsed LibCST `Module` to inspect.
      semantics: `SemanticsManager` instance providing mapped import namespaces.
      source_framework: Source framework root identifier to exclude.

  Returns:
      Frozen `DependencyReport` with sorted `unknown_imports`.
  """
  scanner = DependencyScanner(semantics=semantics, source_framework=source_framework)
  module.visit(scanner)
  return DependencyReport(unknown_imports=tuple(sorted(scanner._unknown_frozenset)))


__all__ = [
  "PACKAGE_SET_MONOID",
  "DependencyReport",
  "DependencyScanner",
  "analyze_dependencies",
  "make_dependency_lattice",
]
