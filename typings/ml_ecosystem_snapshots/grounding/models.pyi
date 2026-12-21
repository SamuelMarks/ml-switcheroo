"""Strict type stubs for `ml_ecosystem_snapshots.grounding.models` (v0.0.10)."""

import typing

import pydantic
from ml_ecosystem_snapshots.models import JsonValue
from ml_switcheroo_ir.validation.grounding import DiagnosticSeverity as DiagnosticSeverity
from ml_switcheroo_ir.validation.grounding import GroundingDiagnostic as GroundingDiagnostic
from ml_switcheroo_ir.validation.grounding import GroundingReport as GroundingReport

class HallucinationCheckResult(pydantic.BaseModel):
  """Immutable verification result for Python API signature and call checks.

  Attributes:
      api_exists: Whether the target API exists in the snapshot.
      is_hallucinated: Whether the call site exhibits a hallucination or constraint error.
      invalid_kwargs: Tuple of unrecognized or invalid keyword argument names.
      canonical_params: Tuple of canonical formal parameter names.
      has_unconstrained_kwargs: Whether the target signature accepts unconstrained `**kwargs`.
      reason: Human-readable verification summary reason.
      snapshot_source: Provenance label of the backing snapshot.
      signature_completeness: Completeness classification (`'exact'` or `'opaque'`).
      is_c_extension: Whether the target symbol is a C-extension callable.
      dtype_errors: Optional tuple of tensor dtype mismatch messages.
      rank_errors: Optional tuple of tensor rank mismatch messages.
      shape_errors: Optional tuple of tensor shape/broadcasting error messages.
      warning: Optional diagnostic warning message.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  api_exists: bool = ...
  is_hallucinated: bool = ...
  invalid_kwargs: tuple[str, ...] = ...
  canonical_params: tuple[str, ...] = ...
  has_unconstrained_kwargs: bool = ...
  reason: str = ...
  snapshot_source: str = ...
  signature_completeness: str = ...
  is_c_extension: bool = ...
  dtype_errors: tuple[str, ...] | None = ...
  rank_errors: tuple[str, ...] | None = ...
  shape_errors: tuple[str, ...] | None = ...
  warning: str | None = ...

class AntiPatternExplanationResult(pydantic.BaseModel):
  """Immutable verification result explaining hallucinated arguments and anti-patterns.

  Attributes:
      framework: Target framework identifier.
      api_path: Target API path string.
      hallucinated_argument: Flagged keyword argument name.
      is_known_anti_pattern: Whether a known cross-framework migration rule matched.
      canonical_argument: Optional canonical parameter replacement name.
      explanation: Detailed explanation of the anti-pattern.
      canonical_params: Optional tuple of valid canonical parameter names.
      canonical_example: Example usage snippet using canonical parameters.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  framework: str = ...
  api_path: str = ...
  hallucinated_argument: str = ...
  is_known_anti_pattern: bool = ...
  canonical_argument: str | None = ...
  explanation: str = ...
  canonical_params: tuple[str, ...] | None = ...
  canonical_example: str = ...

class CodeBlockFinding(pydantic.BaseModel):
  """Immutable finding item within `CodeBlockCheckResult`.

  Attributes:
      line: 1-based source line number.
      type: Finding classification tag.
      framework: Optional framework identifier.
      target: Target API path, operation name, or mnemonic.
      reason: Human-readable diagnostic message.
      invalid_kwargs: Optional tuple of invalid keyword argument names.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  line: int = ...
  type: str = ...
  framework: str | None = ...
  target: str = ...
  reason: str = ...
  invalid_kwargs: tuple[str, ...] | None = ...

class CodeBlockCheckResult(pydantic.BaseModel):
  """Immutable verification result for Python/MLIR/SASS/RDNA code blocks.

  Attributes:
      total_analyzed: Total call sites or instructions analyzed.
      hallucinations_detected: Total hallucinations or errors detected.
      is_valid: Whether zero hallucinations were detected.
      findings: Tuple of `CodeBlockFinding` records.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  total_analyzed: int
  hallucinations_detected: int
  is_valid: bool
  findings: tuple[CodeBlockFinding, ...] = ...

class IsaCheckResult(pydantic.BaseModel):
  """Immutable verification result for SASS, RDNA, and PTX hardware ISA checks.

  Attributes:
      is_valid: Whether the instruction passed all ISA checks.
      mnemonic_exists: Whether the mnemonic exists in the ISA catalog.
      encoding: Optional instruction encoding format.
      category: Optional instruction category string.
      min_sm: Optional minimum NVIDIA SM architecture tag.
      supported_types: Optional tuple of supported PTX type qualifiers.
      supported_architectures: Optional tuple of supported microarchitectures.
      valid_modifiers: Optional tuple of valid instruction modifiers.
      errors: Tuple of ISA validation error messages.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  is_valid: bool = ...
  mnemonic_exists: bool = ...
  encoding: str | None = ...
  category: str | None = ...
  min_sm: str | None = ...
  supported_types: tuple[str, ...] | None = ...
  supported_architectures: tuple[str, ...] | None = ...
  valid_modifiers: tuple[str, ...] | None = ...
  errors: tuple[str, ...] = ...

class IrCheckResult(pydantic.BaseModel):
  """Immutable verification result for MLIR and StableHLO operation checks.

  Attributes:
      is_valid: Whether the dialect operation passed all checks.
      op_exists: Whether the operation exists in the dialect snapshot.
      expected_operands: Optional tuple of expected operand descriptors.
      expected_attributes: Optional tuple of expected attribute names.
      errors: Tuple of dialect verification error messages.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  is_valid: bool = ...
  op_exists: bool = ...
  expected_operands: tuple[str | dict[str, JsonValue], ...] | None = ...
  expected_attributes: tuple[str, ...] | None = ...
  errors: tuple[str, ...] = ...

class DomainOpCheckResult(pydantic.BaseModel):
  """Immutable verification result for domain operation checks.

  Attributes:
      is_valid: Whether the domain operation passed all checks.
      op_exists: Whether the operation exists in the domain catalog.
      expected_inputs: Tuple of expected positional input names.
      expected_attributes: Tuple of expected attribute or keyword names.
      errors: Tuple of validation error messages.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  is_valid: bool
  op_exists: bool
  expected_inputs: tuple[str, ...] = ...
  expected_attributes: tuple[str, ...] = ...
  errors: tuple[str, ...] = ...

class ConceptTranslationResult(pydantic.BaseModel):
  """Immutable verification result for cross-framework concept argument translation.

  Attributes:
      concept: Canonical concept identifier.
      description: Optional concept description.
      source_framework: Source framework identifier.
      target_framework: Target framework identifier.
      translated_kwargs: Mapping of translated target keyword arguments.
      unmapped_kwargs: Mapping of source keyword arguments with no concept role mapping.
      error: Optional translation error string.
      available_concepts: Optional tuple of available concept names.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  concept: str = ...
  description: str | None = ...
  source_framework: str = ...
  target_framework: str = ...
  translated_kwargs: dict[str, JsonValue] = ...
  unmapped_kwargs: dict[str, JsonValue] = ...
  error: str | None = ...
  available_concepts: tuple[str, ...] | None = ...

__all__ = [
  "AntiPatternExplanationResult",
  "CodeBlockCheckResult",
  "CodeBlockFinding",
  "ConceptTranslationResult",
  "DiagnosticSeverity",
  "DomainOpCheckResult",
  "GroundingDiagnostic",
  "GroundingReport",
  "HallucinationCheckResult",
  "IrCheckResult",
  "IsaCheckResult",
]
