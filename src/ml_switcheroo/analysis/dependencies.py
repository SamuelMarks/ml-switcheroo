"""Static Dependency Analysis for Transpilation Safety.

This module provides the ``DependencyScanner``, a LibCST visitor that identifies
third-party dependencies imported in the source code.

It serves as a safety check during transpilation:

1.  Identifies imports (e.g., ``import pandas``, ``from sklearn import metrics``).
2.  Filters out **Standard Library** modules (e.g., ``os``, ``sys``, ``json``).
3.  Filters out the **Source Framework** (e.g., ``torch``), as these are handled
    by the core ``ImportFixer`` and ``PivotRewriter``.
4.  Validates the remaining imports against the **Semantics Manager**.

If a third-party import (e.g., ``cv2``) is found but not mapped in the
semantics (Import Map), it warns the user that the target environment
might lack the equivalent library or that the mapping logic is missing.
"""

import dataclasses
import sys
import typing

import libcst as cst

from ml_switcheroo.semantics.manager import SemanticsManager


@typing.runtime_checkable
class _ImportDataProtocol(typing.Protocol):
  """Protocol for semantics managers exposing ``import_data``.

  Attributes:
      import_data: The import data (`dict[str, tuple[str, str | None, str | None]]`).
  """

  import_data: dict[str, tuple[str, str | None, str | None]]


class DependencyScanner(cst.CSTVisitor):
  """Scan for 3rd-party imports not covered by the Semantic Knowledge Base."""

  def __init__(self, semantics: SemanticsManager, source_framework: str):
    """Initialize the scanner.

    Args:
        semantics: The semantics manager containing valid import maps.
        source_framework: The root name of the source framework to ignore (transpilation target).

    """
    self.semantics = semantics
    self.source_framework = source_framework
    # Accumulated list of unmapped 3rd-party root packages.
    self.unknown_imports: set[str] = set()

    # Build local cache of known mapped roots to avoid repeated deep lookups.
    # Logic: Semantics import_data keys are "source.module". We want the roots.
    self._known_semantic_roots = set()
    if isinstance(semantics, _ImportDataProtocol) and isinstance(semantics.import_data, dict):
      for key in semantics.import_data:
        root = str(key).split(".")[0]
        self._known_semantic_roots.add(root)

  def visit_Import(self, node: cst.Import) -> None:
    """Visit ``import x``, ``import x.y``.

    Checks the root package name.

    Args:
        node: The import statement node.

    """
    for alias in node.names:
      root_pkg = self._get_root_package(alias.name)
      self._validate_package(root_pkg)

  def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Visit ``from x import y``.

    Checks the module root package name.

    Args:
        node: The import-from statement node.

    """
    # Ignore relative imports (starting with dots like `from . import utils`)
    if node.relative:
      return

    if not node.module:
      return

    root_pkg = self._get_root_package(node.module)
    self._validate_package(root_pkg)

  def _get_root_package(self, node: cst.BaseExpression) -> str:
    """Extract the root package string from a CST node.

    e.g., ``Attribute(Name(os), Name(path))`` -> "os".

    Args:
        node: The node representing the module name.

    Returns:
        The root identifier string (e.g. 'os') or empty string if not found.

    """
    # Unwrap Attribute chains to find the leftmost Name
    curr = node
    while isinstance(curr, cst.Attribute):
      curr = curr.value

    if isinstance(curr, cst.Name):
      return curr.value

    return ""

  def _validate_package(self, pkg_name: str) -> None:
    """Filter and checks the package name.

    If it's external and unmapped, adds to unknown_imports.

    Args:
        pkg_name: The root package identifier.

    """
    if not pkg_name:
      return

    # 1. Ignore Source Framework (Handled by Rewriter)
    if pkg_name == self.source_framework:
      return

    # 2. Ignore Standard Library
    if self._is_stdlib(pkg_name):
      return

    # 3. Check Semantics
    if pkg_name in self._known_semantic_roots:
      return

    # 4. Flag as Unknown

    self.unknown_imports.add(pkg_name)

  def _is_stdlib(self, name: str) -> bool:
    """Determine if a package is part of the Python Standard Library.

    Uses ``sys.stdlib_module_names`` and ``sys.builtin_module_names`` (Python 3.10+).

    Args:
        name: The package name to check.

    Returns:
        True if the package is in the standard library.

    """
    return name in sys.stdlib_module_names or name in sys.builtin_module_names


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
  return DependencyReport(unknown_imports=tuple(sorted(scanner.unknown_imports)))
