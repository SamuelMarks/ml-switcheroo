"""Static Purity & Effect-Taint Analysis via `BoundedLattice` and `Monoid` Witnesses.

Detects side-effecting operations unsafe for pure functional compilation (e.g. JAX):
I/O calls, `global`/`nonlocal` mutations, in-place container mutations, global RNG
seeding, and framework-declared impurity methods, accumulating per-statement taint
frozensets via `PURITY_TAINT_MONOID` (`frozenset_union_monoid()`) and emitted
`Diagnostic` records via `PURITY_DIAGNOSTIC_MONOID` (`tuple_monoid()`).
"""

from __future__ import annotations

import dataclasses
import typing

import libcst as cst
from ml_switcheroo_ir import BoundedLattice, Monoid
from ml_switcheroo_ir.typeclasses import frozenset_union_monoid, tuple_monoid
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.analysis.cfg import make_frozenset_bounded_lattice
from ml_switcheroo.analysis.symbol_types import SymbolType, contains_tensor_symbol
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.semantics.schema import StructuralTraits
from ml_switcheroo.types import PartialProtocol

if typing.TYPE_CHECKING:
  from ml_switcheroo.analysis.symbol_table import SymbolTable
  from ml_switcheroo.semantics.manager import SemanticsManager

PURITY_TAINT_MONOID: Monoid[frozenset[str]] = frozenset_union_monoid()
PURITY_DIAGNOSTIC_MONOID: Monoid[tuple[Diagnostic, ...]] = tuple_monoid()


def make_purity_taint_lattice(universe: frozenset[str]) -> BoundedLattice[frozenset[str]]:
  """Construct a taint `BoundedLattice[frozenset[str]]` over candidate impurity tags.

  Args:
      universe: Greatest element (`top`) frozenset of impurity labels.

  Returns:
      `BoundedLattice[frozenset[str]]` witness.
  """
  return make_frozenset_bounded_lattice(universe)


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
  """Return whether ``sym`` is a tensor, top, or union containing a tensor.

  Args:
      sym: Optional inferred symbol type from the ``SymbolTable``.

  Returns:
      ``True`` if ``sym`` represents a tensor or union including a tensor.
  """
  if sym is None:
    return False
  return contains_tensor_symbol(sym)


class PurityScanner(cst.CSTTransformer):
  """Scan CST for impurities and wrap tainted statements in `EscapeHatch` markers.

  Attributes:
      source_framework: Optional source framework identifier.
  """

  _IO_FUNCTIONS: typing.ClassVar[frozenset[str]] = frozenset({"print", "input", "open", "write"})
  _MUTATION_METHODS: typing.ClassVar[frozenset[str]] = frozenset(
    {"append", "extend", "insert", "remove", "pop", "clear", "sort", "reverse"}
  )
  _DEFAULT_RNG_METHODS: typing.ClassVar[frozenset[str]] = frozenset({"seed"})

  source_framework: str | None

  def __init__(
    self,
    semantics: SemanticsManager
    | PuritySemanticsProtocol
    | _FrameworkConfigSemanticsProtocol
    | PartialProtocol
    | None = None,
    source_framework: str | None = None,
    symbol_table: SymbolTable | None = None,
  ) -> None:
    """Initialize the PurityScanner.

    Args:
        semantics: Optional `SemanticsManager` instance to load dynamic RNG and impurity configs.
        source_framework: Optional source framework identifier.
        symbol_table: Optional `SymbolTable` for resolving receiver types.
    """
    self._current_taint: frozenset[str] = PURITY_TAINT_MONOID.empty()
    self._diagnostics_tuple: tuple[Diagnostic, ...] = PURITY_DIAGNOSTIC_MONOID.empty()
    self.source_framework = source_framework
    self._symbol_table = symbol_table

    rng_methods = self._DEFAULT_RNG_METHODS
    impurity_methods = PURITY_TAINT_MONOID.empty()

    if semantics is not None:
      if isinstance(semantics, PuritySemanticsProtocol):
        rng_methods = PURITY_TAINT_MONOID.combine(
          rng_methods,
          frozenset(semantics.get_all_rng_methods()),
        )
      if source_framework:
        conf = (
          semantics.get_framework_config(source_framework)
          if isinstance(semantics, _FrameworkConfigSemanticsProtocol)
          else {}
        )
        if conf and "traits" in conf:
          traits = StructuralTraits.model_validate(conf["traits"])
          impurity_methods = PURITY_TAINT_MONOID.combine(
            impurity_methods,
            frozenset(traits.impurity_methods),
          )

    self._global_rng_methods: frozenset[str] = rng_methods
    self._dynamic_impurity_methods: frozenset[str] = impurity_methods

  @property
  def emitted_diagnostics(self) -> list[Diagnostic]:
    """Return accumulated purity `Diagnostic` records as a list.

    Returns:
        List of emitted `Diagnostic` items.
    """
    return list(self._diagnostics_tuple)

  def _record_taint(self, reason: str) -> None:
    """Join `reason` into the active statement's purity taint frozenset.

    Args:
        reason: Formatted purity violation reason label.
    """
    self._current_taint = PURITY_TAINT_MONOID.combine(self._current_taint, frozenset({reason}))

  @override
  def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> bool | None:
    """Reset statement-local taint to `PURITY_TAINT_MONOID.empty()` on entry.

    Args:
        node: Statement line CST node.

    Returns:
        `True` to visit child expressions.
    """
    self._current_taint = PURITY_TAINT_MONOID.empty()
    return True

  @override
  def leave_SimpleStatementLine(
    self,
    original_node: cst.SimpleStatementLine,
    updated_node: cst.SimpleStatementLine,
  ) -> cst.SimpleStatementLine | cst.FlattenSentinel[cst.BaseStatement]:
    """Wrap `updated_node` in an `EscapeHatch` when statement taint is non-bottom.

    Args:
        original_node: Original CST statement line.
        updated_node: Transformed CST statement line.

    Returns:
        Escape-hatch-wrapped statement if tainted, otherwise `updated_node`.
    """
    if self._current_taint:
      unique_reasons = sorted(self._current_taint)
      reason_msg = f"Side-effect unsafe for JAX: {', '.join(unique_reasons)}"
      diag = Diagnostic(
        code="PURITY_VIOLATION",
        severity=DiagnosticSeverity.ESCAPE_HATCH,
        message=reason_msg,
      )
      self._diagnostics_tuple = PURITY_DIAGNOSTIC_MONOID.combine(self._diagnostics_tuple, (diag,))
      return EscapeHatch.mark_failure(updated_node, reason_msg)
    return updated_node

  @override
  def visit_Global(self, node: cst.Global) -> bool | None:
    """Flag `global` declarations as impure global state mutation.

    Args:
        node: Global statement CST node.

    Returns:
        `False` to stop child traversal.
    """
    names = [n.name.value for n in node.names]
    self._record_taint(f"Global mutation ({', '.join(names)})")
    return False

  @override
  def visit_Nonlocal(self, node: cst.Nonlocal) -> bool | None:
    """Flag `nonlocal` declarations as impure closure mutation.

    Args:
        node: Nonlocal statement CST node.

    Returns:
        `False` to stop child traversal.
    """
    names = [n.name.value for n in node.names]
    self._record_taint(f"Nonlocal mutation ({', '.join(names)})")
    return False

  @override
  def visit_Call(self, node: cst.Call) -> bool | None:
    """Inspect calls for I/O functions, container mutations, RNG seeding, and framework impurities.

    Args:
        node: Call expression CST node.

    Returns:
        `True` to continue traversal.
    """
    if isinstance(node.func, cst.Name):
      func_name = node.func.value
      if func_name in self._IO_FUNCTIONS:
        self._record_taint(f"I/O Call ({func_name})")
    elif isinstance(node.func, cst.Attribute):
      attr_name = node.func.attr.value
      receiver_sym = self._symbol_table.get_type(node.func.value) if self._symbol_table else None
      is_tensor_receiver = _is_tensor_symbol(receiver_sym)

      if attr_name in self._MUTATION_METHODS and not is_tensor_receiver:
        self._record_taint(f"In-place Mutation (. {attr_name})")
      elif attr_name in self._global_rng_methods:
        self._record_taint(f"Global RNG State (. {attr_name})")
      elif attr_name in self._dynamic_impurity_methods:
        self._record_taint(f"State Mutation (. {attr_name})")
      elif attr_name == "write":
        self._record_taint("I/O Call (.write)")

    return True


@dataclasses.dataclass(frozen=True, slots=True)
class PurityEnv:
  """Immutable environment configuring pure `analyze_purity` execution.

  Attributes:
      semantics: Optional semantics provider supplying RNG and impurity traits.
      source_framework: Optional source framework identifier.
      symbol_table: Optional `SymbolTable` for receiver tensor type resolution.
  """

  semantics: SemanticsManager | PuritySemanticsProtocol | _FrameworkConfigSemanticsProtocol | PartialProtocol | None = (
    None
  )
  source_framework: str | None = None
  symbol_table: SymbolTable | None = None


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
  return transformed, scanner._diagnostics_tuple


__all__ = [
  "PURITY_DIAGNOSTIC_MONOID",
  "PURITY_TAINT_MONOID",
  "PurityEnv",
  "PurityScanner",
  "PuritySemanticsProtocol",
  "analyze_purity",
  "make_purity_taint_lattice",
]
