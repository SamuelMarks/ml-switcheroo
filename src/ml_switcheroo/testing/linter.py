"""Structural Validation Linter Facade (The Anti-Pollution Check).

Re-exports :class:`ml_switcheroo.analysis.linter.StructuralLinter` and provides
``validate_transpilation`` expanding source framework aliases, search modules,
and inheritance parents via ``get_adapter``.
"""

import typing

from ml_switcheroo.analysis.linter import StructuralLinter as StructuralLinter
from ml_switcheroo.frameworks import get_adapter
from ml_switcheroo.frameworks.base import (
  FrameworkAdapter,
  InheritanceBearing,
  RegisteredAdapterObject,
  resolve_dialect_capabilities,
)
from ml_switcheroo.types import has_protocol_attrs


@typing.runtime_checkable
class _ImportAliasProtocol(typing.Protocol):
  """Protocol for partial adapters exposing ``import_alias``.

  Attributes:
      import_alias: Tuple of ``(package_path, alias_name)``.
  """

  @property
  def import_alias(self) -> tuple[str, str]:
    """Return adapter import alias tuple.

    Returns:
        Tuple of canonical module path and recommended alias.
    """
    ...


@typing.runtime_checkable
class _SearchModulesProtocol(typing.Protocol):
  """Protocol for adapters exposing ``search_modules``.

  Attributes:
      search_modules: Sequence of module names searched by the adapter.
  """

  @property
  def search_modules(self) -> list[str]:
    """Return adapter search module names.

    Returns:
        List of search module strings.
    """
    ...


def validate_transpilation(code: str, source_framework: str) -> tuple[bool, list[str]]:
  """Lint generated code against a specific ``source_framework`` and its aliases/parents.

  Args:
      code: Generated Python source code.
      source_framework: Source framework identifier that should have been eliminated.

  Returns:
      tuple[bool, list[str]]: ``(is_valid, list_of_errors)``.
  """
  forbidden = {source_framework}

  adapter: FrameworkAdapter | RegisteredAdapterObject | None = get_adapter(source_framework)
  if adapter is not None:
    caps = resolve_dialect_capabilities(adapter)
    imp_alias = (
      caps.python_imports.import_alias
      if caps.python_imports is not None
      else (
        adapter.import_alias
        if has_protocol_attrs(adapter, "import_alias") and isinstance(adapter, _ImportAliasProtocol)
        else None
      )
    )
    if imp_alias is not None:
      mod, _ = imp_alias
      forbidden.add(mod.split(".")[0])

    if has_protocol_attrs(adapter, "search_modules") and isinstance(adapter, _SearchModulesProtocol):
      for mod in adapter.search_modules:
        forbidden.add(str(mod).split(".")[0])

    if has_protocol_attrs(adapter, "inherits_from") and isinstance(adapter, InheritanceBearing) and adapter.inherits_from:
      forbidden.add(adapter.inherits_from)

  linter = StructuralLinter(forbidden)
  errors = linter.check(code)
  return len(errors) == 0, errors


__all__ = ["StructuralLinter", "validate_transpilation"]
