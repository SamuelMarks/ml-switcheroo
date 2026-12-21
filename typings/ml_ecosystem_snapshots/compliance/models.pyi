"""Strict type stubs for `ml_ecosystem_snapshots.compliance.models` (v0.0.10)."""

import typing

import pydantic
import typing_extensions

ParamSignatureTuple: typing_extensions.TypeAlias = tuple[str, str, str | None, str | None]

class NamespaceAlignmentRule(pydantic.BaseModel):
  """Immutable rule set for normalizing and aligning target symbol paths to reference namespaces.

  Attributes:
      prefix_map: Ordered tuple of `(source_prefix, reference_prefix)` pairs.
      subpackage_roots: Tuple of promoted subpackage root names.
      node_prefix_rewrites: Tuple of `(node_prefix, format_template)` rewrite pairs.
      path_rewrites: Tuple of `(old_segment, new_segment)` substring rewrites.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  prefix_map: tuple[tuple[str, str], ...] = ...
  subpackage_roots: tuple[str, ...] = ...
  node_prefix_rewrites: tuple[tuple[str, str], ...] = ...
  path_rewrites: tuple[tuple[str, str], ...] = ...

  def lookup_prefix(self, key: str) -> str | None:
    """Look up `key` inside `prefix_map`.

    Args:
        key: Exact symbol or namespace prefix key.

    Returns:
        Mapped canonical namespace string if present, else `None`.
    """

  def lookup_node_rewrite(self, key: str) -> str | None:
    """Look up `key` inside `node_prefix_rewrites`.

    Args:
        key: Node prefix string to match.

    Returns:
        Replacement format string if present, else `None`.
    """

class ComplianceMismatchEntry(pydantic.BaseModel):
  """Immutable mismatch entry within `ComplianceScoreReport`.

  Attributes:
      api_path: Canonical API path with mismatched signature.
      expected: Expected parameter signature tuple sequence.
      actual: Actual parameter signature tuple sequence.
      reason: Optional mismatch diagnostic reason.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  api_path: str
  expected: tuple[ParamSignatureTuple, ...] = ...
  actual: tuple[ParamSignatureTuple, ...] = ...
  reason: str | None = ...

class ComplianceScoreReport(pydantic.BaseModel):
  """Immutable compliance report returned by `score_compliance` and `audit_module_sources`.

  Attributes:
      score_percentage: Computed compliance percentage (`0.0` to `100.0`).
      total_endpoints: Total reference endpoints audited.
      matched: Tuple of matched canonical API paths.
      missing: Tuple of missing canonical API paths.
      mismatched: Tuple of `ComplianceMismatchEntry` records.
      opaque_signatures: Tuple of opaque C-extension API paths.
      warnings: Tuple of diagnostic warning messages.
      found_ir: Whether an IR compiler/frontend class was discovered.
      ir_score: Tuple of `(matched_ir_methods, required_ir_methods)`.
      found_fw: Whether a framework adapter/importer class was discovered.
      fw_score: Tuple of `(matched_fw_methods, required_fw_methods)`.
      implemented_ops: Tuple of discovered canonical dialect operation names.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  score_percentage: float = ...
  total_endpoints: int = ...
  matched: tuple[str, ...] = ...
  missing: tuple[str, ...] = ...
  mismatched: tuple[ComplianceMismatchEntry, ...] = ...
  opaque_signatures: tuple[str, ...] = ...
  warnings: tuple[str, ...] = ...
  found_ir: bool = ...
  ir_score: tuple[int, int] = ...
  found_fw: bool = ...
  fw_score: tuple[int, int] = ...
  implemented_ops: tuple[str, ...] = ...

ComplianceReport: typing_extensions.TypeAlias = ComplianceScoreReport

class SnippetComplianceReport(pydantic.BaseModel):
  """Immutable compliance report returned by MLIR, WGSL, SASS, and RDNA snippet verifiers.

  Attributes:
      is_compliant: Whether all analyzed operations/instructions passed verification.
      total_ops: Total IR/shader operations analyzed.
      verified_ops: Count of verified IR/shader operations.
      total_instructions: Total hardware assembly instructions analyzed.
      verified_instructions: Count of verified hardware assembly instructions.
      errors: Tuple of verification error messages.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  is_compliant: bool = ...
  total_ops: int = ...
  verified_ops: int = ...
  total_instructions: int = ...
  verified_instructions: int = ...
  errors: tuple[str, ...] = ...

__all__ = [
  "ComplianceMismatchEntry",
  "ComplianceReport",
  "ComplianceScoreReport",
  "NamespaceAlignmentRule",
  "ParamSignatureTuple",
  "SnippetComplianceReport",
]
