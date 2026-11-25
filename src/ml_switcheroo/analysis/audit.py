"""Audit functionality to determine coverage gaps for a source codebase.

This module provides the :class:`CoverageScanner`, a static analysis visitor
that inspects source code to identify API usage (calls and attributes) relative
to specific frameworks (e.g., PyTorch, JAX). It resolves import aliases to
fully qualified names (FQNs) and checks them against the :class:`SemanticsManager`
to determine if they are currently supported by the transpiler.
"""

import dataclasses

import libcst as cst

from ml_switcheroo.core.scanners import get_full_name
from ml_switcheroo.exceptions import SnapshotGroundingError
from ml_switcheroo.semantics.manager import SemanticsManager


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
  """Scan a file to identify API calls and checks if they exist in the Semantics Manager.

  It tracks import aliases to correctly resolve calls like `jnp.sum` back to
  `jax.numpy.sum` before querying the knowledge base.
  """

  results: dict[str, tuple[bool, str]]
  """Dictionary mapping Fully Qualified Names (FQN) to a tuple of (is_supported, framework_key)."""

  def __init__(self, semantics: SemanticsManager, allowed_roots: set[str]):
    """Initialize the scanner.

    Args:
        semantics: The knowledge base manager used to verify support.
        allowed_roots: A set of framework root strings to consider (e.g. `{'torch', 'jax'}`).
            APIs not starting with these roots are ignored.

    """
    self.semantics = semantics
    self.allowed_roots = allowed_roots

    # Maps local alias -> Full Path (e.g., 'jnp' -> 'jax.numpy')
    self._alias_map: dict[str, str] = {}

    # Results: Map FQN -> (IsSupported, FrameworkKey)
    self.results = {}

  def visit_Import(self, node: cst.Import) -> None:
    """Visit `import ...` statements to populate the alias map.

    Args:
        node: The CST import node.

    """
    for alias in node.names:
      full_name = get_full_name(alias.name)
      local_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "")
        if alias.asname
        else full_name.split(".")[0]
      )
      self._alias_map[local_name] = full_name

  def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Visit `from ... import ...` statements to populate the alias map.

    Args:
        node: The CST import-from node.

    """
    if not node.module:
      return
    module_name = get_full_name(node.module)

    if isinstance(node.names, cst.ImportStar):
      return

    for alias in node.names:
      import_name = alias.name.value if isinstance(alias.name, cst.Name) else ""
      local_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "") if alias.asname else import_name
      )
      full_path = f"{module_name}.{import_name}"
      self._alias_map[local_name] = full_path

  def visit_Call(self, node: cst.Call) -> None:
    """Visit function call nodes to check the invoked function.

    Args:
        node: The CST call node.

    """
    self._check_node(node.func)

  def visit_Attribute(self, node: cst.Attribute) -> None:
    """Visit attributes to check for framework constants.

    This allows detecting usage like `torch.float32` which are not calls
    but still require support. Checks are idempotent via the results dictionary.

    Args:
        node: The CST attribute node.

    """
    self._check_node(node)

  def _check_node(self, node: cst.CSTNode) -> None:
    """Resolve the FQN of a node and record its support status.

    Args:
        node: The AST node to inspect (Name or Attribute).

    Raises:
        SnapshotGroundingError: If a matched definition's ``variants`` entry is not a dictionary.
    """
    fqn = self._resolve_fqn(node)
    if not fqn:
      return

    # Check Root filtering
    root = fqn.split(".")[0]
    if root not in self.allowed_roots:
      return

    # Identify Status
    definition = self.semantics.get_definition(fqn)
    is_supported = definition is not None

    # Identify Framework
    # If supported, use the variant info from Semantics to get exact framework Key.
    # Else guess from root.
    framework = root

    if definition:
      # definition is (abstract_id, details_dict)
      _, details = definition
      variants = details.get("variants", {})
      if not isinstance(variants, dict):
        raise SnapshotGroundingError(f"Expected dict for 'variants' on '{fqn}', got {type(variants).__name__}.")
      for fw_key, vari in variants.items():
        if isinstance(vari, dict) and vari.get("api") == fqn:
          framework = fw_key
          break

    self.results[fqn] = (is_supported, framework)

  def _resolve_fqn(self, node: cst.CSTNode) -> str:
    """Resolve a CST node to its Fully Qualified Name string.

    Applies alias rewriting (e.g. `jnp.abs` -> `jax.numpy.abs`) based on
    imports found earlier in the file.

    Args:
        node: The node to resolve.

    Returns:
        The resolved fully qualified name, or empty string if unresolvable.

    """
    # 1. Flatten CST to string
    raw_name = get_full_name(node) if isinstance(node, cst.BaseExpression) else ""
    if not raw_name:
      return ""

    # 2. Resolve Alias
    parts = raw_name.split(".")
    root = parts[0]

    if root in self._alias_map:
      resolved_root = self._alias_map[root]
      if len(parts) > 1:
        return f"{resolved_root}.{'.'.join(parts[1:])}"
      return resolved_root

    return raw_name


def analyze_coverage(
  module: cst.Module,
  semantics: SemanticsManager,
  allowed_roots: set[str],
) -> AuditReport:
  """Pure functional coverage audit returning an immutable `AuditReport`.

  Args:
      module: Parsed LibCST `Module` to audit.
      semantics: `SemanticsManager` catalog used to check API support.
      allowed_roots: Set of framework root package names to inspect.

  Returns:
      Frozen `AuditReport` sorted deterministically by `fqn`.
  """
  scanner = CoverageScanner(semantics=semantics, allowed_roots=set(allowed_roots))
  module.visit(scanner)
  findings = tuple(
    AuditFinding(fqn=fqn, is_supported=supported, framework=fw)
    for fqn, (supported, fw) in sorted(scanner.results.items())
  )
  return AuditReport(findings=findings)
