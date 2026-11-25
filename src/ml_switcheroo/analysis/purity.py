"""Static Purity Analysis for JAX Compliance.

This module provides the `PurityScanner`, a LibCST transformer that detects
operations unsafe for functional frameworks (like JAX). JAX transformation
(JIT, VMap, Grad) requires pure functions with no side effects.

Operations flagged:
1.  **I/O**: `print`, `input`, `open`, `write` (Standard Python).
2.  **Global State**: `global` keyword usage.
3.  **Closure State**: `nonlocal` keyword usage (Feature 05).
4.  **Structure Mutation**: List methods `append`, `extend`, etc.
5.  **Global RNG**: Seeding operations (dynamically loaded from semantic config).
6.  **Framework Impurities**: Methods like `add_`, `copy_` loaded from source framework config.

Violations are marked via the `EscapeHatch` mechanism.
"""

import dataclasses
import typing

import libcst as cst
from pydantic import JsonValue
from typing_extensions import assert_never

from ml_switcheroo.analysis.symbol_types import (
  FunctionSymbolType,
  ModuleSymbolType,
  SymbolType,
  TensorSymbolType,
  UnionSymbolType,
  UnknownSymbolType,
)
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.semantics.schema import StructuralTraits
from ml_switcheroo.types import PartialProtocol

if typing.TYPE_CHECKING:
  from ml_switcheroo.analysis.symbol_table import SymbolTable
  from ml_switcheroo.semantics.manager import SemanticsManager


@typing.runtime_checkable
class PuritySemanticsProtocol(typing.Protocol):
  """Minimal semantics protocol consumed by ``PurityScanner``."""

  def get_all_rng_methods(self) -> typing.Iterable[str]:
    """Return known RNG seeding method names.

    Returns:
        Iterable of RNG method names.
    """
    ...


@typing.runtime_checkable
class _FrameworkConfigSemanticsProtocol(typing.Protocol):
  """Optional semantics protocol providing ``get_framework_config``."""

  def get_framework_config(self, framework: str) -> dict[str, JsonValue]:
    """Return raw configuration dictionary for ``framework``.

    Args:
        framework: Framework identifier string.

    Returns:
        Configuration mapping for ``framework``.
    """
    ...


def _is_tensor_symbol(sym: SymbolType | None) -> bool:
  """Return whether ``sym`` is a ``TensorSymbolType`` or a union containing one.

  Args:
      sym: Optional inferred symbol type from the ``SymbolTable``.

  Returns:
      ``True`` if ``sym`` represents a tensor or union including a tensor.
  """
  if sym is None:
    return False
  match sym:
    case TensorSymbolType():
      return True
    case UnionSymbolType(members=members):
      return any(_is_tensor_symbol(member) for member in members)
    case UnknownSymbolType() | ModuleSymbolType() | FunctionSymbolType():
      return False
    case _ as unreachable:  # pragma: no cover
      assert_never(unreachable)


class PurityScanner(cst.CSTTransformer):
  """Scan CST for impurities and wraps violations in EscapeHatch markers.

  Attributes:
      _current_violations (List[str]): Accumulator of errors for the current statement.
      _IO_FUNCTIONS (Set[str]): Standard Python I/O function names.
      _MUTATION_METHODS (Set[str]): Standard Python container mutation methods.
      _dynamic_impurity_methods (Set[str]): Methods loaded from framework configs (e.g. `add_`).
      _global_rng_methods (Set[str]): Methods loaded from framework configs (e.g. `manual_seed`).

  """

  # Standard Python Language Impurities (Constant across frameworks)
  _IO_FUNCTIONS: typing.ClassVar[set[str]] = {"print", "input", "open", "write"}

  _MUTATION_METHODS: typing.ClassVar[set[str]] = {
    "append",
    "extend",
    "insert",
    "remove",
    "pop",
    "clear",
    "sort",
    "reverse",
  }

  # Fallback only if semantics not provided
  _DEFAULT_RNG_METHODS: typing.ClassVar[set[str]] = {"seed"}

  def __init__(
    self,
    semantics: "SemanticsManager | PuritySemanticsProtocol | _FrameworkConfigSemanticsProtocol | PartialProtocol | None" = None,
    source_framework: str | None = None,
    symbol_table: "SymbolTable | None" = None,
  ) -> None:
    """Initialize the PurityScanner.

    Args:
        semantics: SemanticsManager instance to load dynamic configs.
        source_framework: The framework being analyzed (to load specific impure methods).
                   If None, framework-specific impurity checks are skipped.
        symbol_table: Optional SymbolTable for resolving receiver types.

    """
    self._current_violations: list[str] = []
    self.emitted_diagnostics: list[Diagnostic] = []
    self.source_framework = source_framework
    self._symbol_table = symbol_table

    # Initialize sets
    self._global_rng_methods = set(self._DEFAULT_RNG_METHODS)
    self._dynamic_impurity_methods: set[str] = set()

    # Dynamic Loading
    if semantics is not None:
      # A. Global RNG Methods
      if isinstance(semantics, PuritySemanticsProtocol):
        self._global_rng_methods.update(semantics.get_all_rng_methods())

      # B. Source Framework Specific Impurities (e.g. add_, copy_)
      if source_framework:
        conf = (
          semantics.get_framework_config(source_framework)
          if isinstance(semantics, _FrameworkConfigSemanticsProtocol)
          else {}
        )
        if conf and "traits" in conf:
          traits = StructuralTraits.model_validate(conf["traits"])
          self._dynamic_impurity_methods.update(traits.impurity_methods)

  def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> bool | None:
    """Enter a statement line. Resets violation tracking.

    Args:
        node: The statement line node.

    Returns:
        Always True to visit children.

    """
    self._current_violations = []
    return True

  def leave_SimpleStatementLine(
    self,
    original_node: cst.SimpleStatementLine,
    updated_node: cst.SimpleStatementLine,
  ) -> cst.SimpleStatementLine | cst.FlattenSentinel[cst.BaseStatement]:
    """Exit a statement line.

    If violations were found within this statement, wraps it in the EscapeHatch.

    Args:
        original_node: The original CST node structure.
        updated_node: The potentially transformed inner node logic.

    Returns:
        The wrapped node if unsafe, otherwise the updated node.

    """
    if self._current_violations:
      # Deduplicate reasons
      unique_reasons = sorted(list(set(self._current_violations)))
      reason_msg = f"Side-effect unsafe for JAX: {', '.join(unique_reasons)}"
      self.emitted_diagnostics.append(
        Diagnostic(
          code="PURITY_VIOLATION",
          severity=DiagnosticSeverity.ESCAPE_HATCH,
          message=reason_msg,
        )
      )

      # We wrap the *updated_node*.
      return EscapeHatch.mark_failure(updated_node, reason_msg)

    return updated_node

  def visit_Global(self, node: cst.Global) -> bool | None:
    """Detect usage of the 'global' keyword.

    Args:
        node: The global statement node.

    Returns:
        False to stop recursion (impure).

    """
    names = [n.name.value for n in node.names]
    self._current_violations.append(f"Global mutation ({', '.join(names)})")
    return False

  def visit_Nonlocal(self, node: cst.Nonlocal) -> bool | None:
    """Detect usage of the 'nonlocal' keyword.

    Args:
        node: The nonlocal statement node.

    Returns:
        False to stop recursion (impure).

    """
    names = [n.name.value for n in node.names]
    self._current_violations.append(f"Nonlocal mutation ({', '.join(names)})")
    return False

  def visit_Call(self, node: cst.Call) -> bool | None:
    """Inspect calls for I/O functions, list mutations, or global RNG seeding.

    Args:
        node: The call expression node.

    Returns:
        True to continue traversal.

    """
    # 1. Check Function Name (e.g., print())
    if isinstance(node.func, cst.Name):
      func_name = node.func.value
      if func_name in self._IO_FUNCTIONS:
        self._current_violations.append(f"I/O Call ({func_name})")

    # 2. Check Method Call (e.g., x.append(), random.seed(), x.add_())
    elif isinstance(node.func, cst.Attribute):
      attr_name = node.func.attr.value
      receiver_sym = self._symbol_table.get_type(node.func.value) if self._symbol_table else None
      is_tensor_receiver = _is_tensor_symbol(receiver_sym)

      # 2a. List Mutation (skip if receiver is known to be a Tensor, e.g. tensor.sort())
      if attr_name in self._MUTATION_METHODS and not is_tensor_receiver:
        self._current_violations.append(f"In-place Mutation (. {attr_name})")

      # 2b. Global Random Seeding (Dynamic)
      elif attr_name in self._global_rng_methods:
        self._current_violations.append(f"Global RNG State (. {attr_name})")

      # 2c. Framework Specific Impurity (New)
      elif attr_name in self._dynamic_impurity_methods:
        self._current_violations.append(f"State Mutation (. {attr_name})")

      # 2d. Specific I/O (File objects)
      elif attr_name == "write":
        self._current_violations.append("I/O Call (.write)")

    return True


@dataclasses.dataclass(frozen=True, slots=True)
class PurityEnv:
  """Immutable environment configuring pure `analyze_purity` execution.

  Attributes:
      semantics: Optional semantics provider supplying RNG and impurity traits.
      source_framework: Optional source framework identifier.
      symbol_table: Optional `SymbolTable` for receiver tensor type resolution.
  """

  semantics: "SemanticsManager | PuritySemanticsProtocol | _FrameworkConfigSemanticsProtocol | PartialProtocol | None" = (
    None
  )
  source_framework: str | None = None
  symbol_table: "SymbolTable | None" = None


def analyze_purity(
  module: cst.Module,
  env: PurityEnv | None = None,
) -> tuple[cst.Module, tuple[Diagnostic, ...]]:
  """Pure functional purity analysis returning `(transformed_module, immutable_diagnostics)`.

  Args:
      module: Parsed LibCST `Module` to analyze.
      env: Optional `PurityEnv` supplying semantics, source framework, and symbol table.

  Returns:
      Tuple `(transformed_module, diagnostics)`.
  """
  resolved_env = env if env is not None else PurityEnv()
  scanner = PurityScanner(
    semantics=resolved_env.semantics,
    source_framework=resolved_env.source_framework,
    symbol_table=resolved_env.symbol_table,
  )
  transformed = module.visit(scanner)
  return transformed, tuple(scanner.emitted_diagnostics)
