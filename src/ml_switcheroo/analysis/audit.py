"""Coverage Audit Analysis via `Monoid` Witnesses and Pure `Result` Outcomes.

Inspects LibCST source modules to resolve framework API usages and verify semantic
coverage via `AUDIT_RESULTS_MONOID`, projecting boundary faults via `SwitcherooDomainError`
without raising `MLSwitcherooError` subclasses inside pure analysis logic.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable

import libcst as cst
from ml_ecosystem_snapshots.errors import GroundingBatchFault
from ml_switcheroo_ir import Err, Monoid, NonEmpty, Ok, Result
from ml_switcheroo_ir.typeclasses import dict_monoid, last_semigroup
from typing_extensions import override

from ml_switcheroo.core.scanners import get_full_name
from ml_switcheroo.errors import SnapshotDomainFault, SwitcherooDomainError
from ml_switcheroo.exceptions import raise_switcheroo_boundary
from ml_switcheroo.semantics.manager import SemanticsManager

AUDIT_RESULTS_MONOID: Monoid[dict[str, tuple[bool, str]]] = dict_monoid(last_semigroup())


@dataclasses.dataclass(frozen=True, slots=True)
class AuditFinding:
  """Immutable coverage audit record for a single resolved qualified API symbol.

  Attributes:
      fqn: Fully qualified API symbol path.
      is_supported: Whether `fqn` has a definition in `SemanticsManager`.
      framework: Resolved framework key owning `fqn`.
  """

  fqn: str
  is_supported: bool
  framework: str


@dataclasses.dataclass(frozen=True, slots=True)
class AuditReport:
  """Immutable report produced by `analyze_coverage`.

  Attributes:
      findings: Sorted tuple of `AuditFinding` records.
  """

  findings: tuple[AuditFinding, ...] = ()


class CoverageScanner(cst.CSTVisitor):
  """Scan a CST module to identify API calls and verify support in `SemanticsManager`.

  Attributes:
      semantics: Knowledge base manager used to verify support.
      allowed_roots: Frozenset of framework root strings to inspect.
      results: Dictionary mapping Fully Qualified Names (FQN) to `(is_supported, framework_key)`.
  """

  semantics: SemanticsManager
  allowed_roots: frozenset[str]
  results: dict[str, tuple[bool, str]]

  def __init__(
    self,
    semantics: SemanticsManager,
    allowed_roots: Iterable[str],
    *,
    raise_on_fault: bool = True,
  ) -> None:
    """Initialize the scanner.

    Args:
        semantics: Knowledge base manager used to verify support.
        allowed_roots: Framework root strings to consider (e.g. `{'torch', 'jax'}`).
        raise_on_fault: Whether `_check_node` projects domain faults into exceptions immediately.
    """
    self.semantics = semantics
    self.allowed_roots = frozenset(allowed_roots)
    self._alias_map: dict[str, str] = {}
    self.results = AUDIT_RESULTS_MONOID.empty()
    self._fault: SwitcherooDomainError | None = None
    self._raise_on_fault: bool = raise_on_fault

  @override
  def visit_Import(self, node: cst.Import) -> None:
    """Visit `import ...` statements to populate `self._alias_map`.

    Args:
        node: Import CST node.
    """
    for alias in node.names:
      full_name = get_full_name(alias.name)
      local_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "")
        if alias.asname
        else full_name.split(".")[0]
      )
      self._alias_map[local_name] = full_name

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Visit `from ... import ...` statements to populate `self._alias_map`.

    Args:
        node: ImportFrom CST node.
    """
    if not node.module or isinstance(node.names, cst.ImportStar):
      return
    module_name = get_full_name(node.module)
    for alias in node.names:
      import_name = alias.name.value if isinstance(alias.name, cst.Name) else ""
      local_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "") if alias.asname else import_name
      )
      self._alias_map[local_name] = f"{module_name}.{import_name}"

  @override
  def visit_Call(self, node: cst.Call) -> None:
    """Visit function call nodes to inspect the invoked target.

    Args:
        node: Call CST node.
    """
    self._check_node(node.func)

  @override
  def visit_Attribute(self, node: cst.Attribute) -> None:
    """Visit attributes to check framework constants and qualified references.

    Args:
        node: Attribute CST node.
    """
    self._check_node(node)

  def _check_node(self, node: cst.CSTNode) -> None:
    """Check `node` and optionally project any `SwitcherooDomainError` at the visitor boundary.

    Args:
        node: CST node to inspect.
    """
    res = self._check_node_pure(node)
    if isinstance(res, Err):
      if self._fault is None:
        self._fault = res.error
      if self._raise_on_fault:
        raise_switcheroo_boundary(res)

  def _check_node_pure(self, node: cst.CSTNode) -> Result[SwitcherooDomainError, None]:
    """Resolve the FQN of `node` and fold its support status via `AUDIT_RESULTS_MONOID`.

    Args:
        node: Expression CST node (`Name` or `Attribute`).

    Returns:
        `Ok(None)` or `Err(SnapshotDomainFault)` if semantic `variants` is malformed.
    """
    fqn = self._resolve_fqn(node)
    if not fqn:
      return Ok(None)

    root = fqn.split(".")[0]
    if root not in self.allowed_roots:
      return Ok(None)

    definition = self.semantics.get_definition(fqn)
    is_supported = definition is not None
    framework = root

    if definition:
      _, details = definition
      variants = details.get("variants", {})
      if not isinstance(variants, dict):
        return Err(
          SnapshotDomainFault(
            error=GroundingBatchFault(
              ungrounded_ops=NonEmpty(head=f"Expected dict for 'variants' on '{fqn}', got {type(variants).__name__}.")
            )
          )
        )
      for fw_key, vari in variants.items():
        if isinstance(vari, dict) and vari.get("api") == fqn:
          framework = fw_key
          break

    self.results = AUDIT_RESULTS_MONOID.combine(self.results, {fqn: (is_supported, framework)})
    return Ok(None)

  def _resolve_fqn(self, node: cst.CSTNode) -> str:
    """Resolve a CST node to its alias-expanded Fully Qualified Name string.

    Args:
        node: CST node to resolve.

    Returns:
        Resolved FQN string or empty string if unresolvable.
    """
    raw_name = get_full_name(node) if isinstance(node, cst.BaseExpression) else ""
    if not raw_name:
      return ""
    parts = raw_name.split(".")
    root = parts[0]
    if root in self._alias_map:
      resolved_root = self._alias_map[root]
      if len(parts) > 1:
        return f"{resolved_root}.{'.'.join(parts[1:])}"
      return resolved_root
    return raw_name


def analyze_coverage_result(
  module: cst.Module,
  semantics: SemanticsManager,
  allowed_roots: Iterable[str],
) -> Result[SwitcherooDomainError, AuditReport]:
  """Pure coverage audit returning `Result[SwitcherooDomainError, AuditReport]`.

  Args:
      module: Parsed LibCST `Module` to audit.
      semantics: `SemanticsManager` catalog used to check API support.
      allowed_roots: Framework root package names to inspect.

  Returns:
      `Ok(AuditReport)` or `Err(SwitcherooDomainError)`.
  """
  scanner = CoverageScanner(semantics=semantics, allowed_roots=allowed_roots, raise_on_fault=False)
  module.visit(scanner)
  if scanner._fault is not None:
    return Err(scanner._fault)
  findings = tuple(
    AuditFinding(fqn=fqn, is_supported=supported, framework=fw)
    for fqn, (supported, fw) in sorted(scanner.results.items())
  )
  return Ok(AuditReport(findings=findings))


def analyze_coverage(
  module: cst.Module,
  semantics: SemanticsManager,
  allowed_roots: Iterable[str],
) -> AuditReport:
  """Coverage audit returning an immutable `AuditReport` (projecting faults at boundary).

  Args:
      module: Parsed LibCST `Module` to audit.
      semantics: `SemanticsManager` catalog used to check API support.
      allowed_roots: Framework root package names to inspect.

  Returns:
      Frozen `AuditReport` sorted deterministically by `fqn`.
  """
  return raise_switcheroo_boundary(analyze_coverage_result(module, semantics, allowed_roots))


__all__ = [
  "AUDIT_RESULTS_MONOID",
  "AuditFinding",
  "AuditReport",
  "CoverageScanner",
  "analyze_coverage",
  "analyze_coverage_result",
]
