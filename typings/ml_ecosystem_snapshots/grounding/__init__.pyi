"""Strict type stubs for `ml_ecosystem_snapshots.grounding` (v0.0.10)."""

import typing

import pydantic
import typing_extensions
from ml_ecosystem_snapshots.frameworks._base import (
  CanonicalPythonOpSpec,
  CanonicalSsaOpSpec,
  CanonicalSubmoduleOpSpec,
)
from ml_ecosystem_snapshots.grounding.compiler import validate_metal_op as validate_metal_op
from ml_ecosystem_snapshots.grounding.compiler import validate_mlir_op as validate_mlir_op
from ml_ecosystem_snapshots.grounding.compiler import validate_onnx_op as validate_onnx_op
from ml_ecosystem_snapshots.grounding.compiler import validate_stablehlo_op as validate_stablehlo_op
from ml_ecosystem_snapshots.grounding.compiler import validate_wasm_op as validate_wasm_op
from ml_ecosystem_snapshots.grounding.compiler import validate_webgl_op as validate_webgl_op
from ml_ecosystem_snapshots.grounding.compiler import validate_wgsl_op as validate_wgsl_op
from ml_ecosystem_snapshots.grounding.compiler import verify_mlir_op as verify_mlir_op
from ml_ecosystem_snapshots.grounding.engine import GroundingEngine as GroundingEngine
from ml_ecosystem_snapshots.grounding.engine import GroundingEngineInput as GroundingEngineInput
from ml_ecosystem_snapshots.grounding.engine import coerce_grounding_engine as coerce_grounding_engine
from ml_ecosystem_snapshots.grounding.engine import compute_levenshtein as compute_levenshtein
from ml_ecosystem_snapshots.grounding.engine import ground_proven_graph as ground_proven_graph
from ml_ecosystem_snapshots.grounding.hardware import validate_ptx_instruction as validate_ptx_instruction
from ml_ecosystem_snapshots.grounding.hardware import validate_rdna_instruction as validate_rdna_instruction
from ml_ecosystem_snapshots.grounding.hardware import validate_sass_instruction as validate_sass_instruction
from ml_ecosystem_snapshots.grounding.hardware import verify_ptx_instruction as verify_ptx_instruction
from ml_ecosystem_snapshots.grounding.hardware import verify_rdna_instruction as verify_rdna_instruction
from ml_ecosystem_snapshots.grounding.hardware import verify_sass_instruction as verify_sass_instruction
from ml_ecosystem_snapshots.grounding.models import AntiPatternExplanationResult as AntiPatternExplanationResult
from ml_ecosystem_snapshots.grounding.models import CodeBlockCheckResult as CodeBlockCheckResult
from ml_ecosystem_snapshots.grounding.models import CodeBlockFinding as CodeBlockFinding
from ml_ecosystem_snapshots.grounding.models import ConceptTranslationResult as ConceptTranslationResult
from ml_ecosystem_snapshots.grounding.models import DiagnosticSeverity as DiagnosticSeverity
from ml_ecosystem_snapshots.grounding.models import DomainOpCheckResult as DomainOpCheckResult
from ml_ecosystem_snapshots.grounding.models import GroundingDiagnostic as GroundingDiagnostic
from ml_ecosystem_snapshots.grounding.models import GroundingReport as GroundingReport
from ml_ecosystem_snapshots.grounding.models import HallucinationCheckResult as HallucinationCheckResult
from ml_ecosystem_snapshots.grounding.models import IrCheckResult as IrCheckResult
from ml_ecosystem_snapshots.grounding.models import IsaCheckResult as IsaCheckResult
from ml_ecosystem_snapshots.grounding.python_fw import validate_python_call as validate_python_call
from ml_ecosystem_snapshots.grounding.python_fw import verify_python_call as verify_python_call
from ml_ecosystem_snapshots.models import JsonValue
from ml_switcheroo_ir.types import AttributeValue, TensorSpec

DomainOpRecord: typing_extensions.TypeAlias = (
  CanonicalSsaOpSpec | CanonicalPythonOpSpec | CanonicalSubmoduleOpSpec | dict[str, JsonValue]
)

class DomainOpCheckConfig(pydantic.BaseModel):
  """Declarative configuration for a domain-specific operation verifier.

  Attributes:
      tool_name: MCP tool identifier name.
      display_name: Human-readable domain display name.
      op_label: Label used for operations or instructions.
      unknown_label: Label used in missing-operation diagnostics.
      key_field: Identifier key field (`'name'`, `'mnemonic'`, or `'api_path'`).
      prefixes: Tuple of recognized namespace prefixes.
      split_last_dot: Whether to strip leading dotted segments.
      lowercase: Whether to lowercase operation names before lookup.
      is_python_params: Whether parameters follow Python positional/keyword semantics.
      loader_fn: Callback returning canonical `DomainOpRecord` entries.
      tool_description: MCP tool schema description.
      op_arg_name: MCP schema primary operation argument name.
      op_arg_description: MCP schema primary operation argument description.
      count_arg_name: MCP schema count argument name.
      count_arg_description: MCP schema count argument description.
      attr_arg_description: MCP schema attribute list description.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  tool_name: str
  display_name: str
  op_label: str
  unknown_label: str
  key_field: str
  prefixes: tuple[str, ...]
  split_last_dot: bool
  lowercase: bool
  is_python_params: bool
  loader_fn: typing.Callable[[], typing.Sequence[DomainOpRecord]]
  tool_description: str
  op_arg_name: str = ...
  op_arg_description: str = ...
  count_arg_name: str = ...
  count_arg_description: str = ...
  attr_arg_description: str = ...

class PythonCallCheckerProto(typing.Protocol):
  """Protocol for Python API call hallucination checker callbacks."""

  def __call__(
    self,
    framework: str,
    api_path: str,
    *,
    kwargs: list[str] | None = ...,
    args_count: int | None = ...,
    kwarg_values: typing.Mapping[str, JsonValue] | None = ...,
  ) -> HallucinationCheckResult:
    """Verify a Python call site against framework snapshots.

    Args:
        framework: Framework name.
        api_path: Qualified API path.
        kwargs: Passed keyword argument names.
        args_count: Passed positional argument count.
        kwarg_values: Passed literal keyword argument values.

    Returns:
        `HallucinationCheckResult` report.
    """

class SimpleDomainValidateFn(typing.Protocol):
  """Protocol for a standard domain validator callable."""

  def __call__(
    self,
    op_name: str,
    inputs_count: int | None = ...,
    attributes: list[str] | None = ...,
    engine: GroundingEngineInput = ...,
  ) -> GroundingReport:
    """Validate a domain operation against `GroundingEngine`, `ProvenSnapshot`, or canonical specs.

    Args:
        op_name: Operation name.
        inputs_count: Optional count of positional inputs.
        attributes: Optional list of attributes or keyword arguments.
        engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

    Returns:
        `GroundingReport` containing diagnostic results.
    """

DEFAULT_CONCEPT_MAP: dict[str, JsonValue]
CONCEPT_ALIAS_MAP: dict[str, JsonValue]
DOMAIN_OP_CONFIGS: dict[str, DomainOpCheckConfig]
DTYPE_CANONICAL_ALIASES: dict[str, str]

def explain_python_anti_pattern(
  framework: str,
  api_path: str,
  hallucinated_argument: str,
  passed_value: JsonValue = ...,
  sig_lookup_fn: typing.Callable[[str, str], dict[str, JsonValue] | None] | None = ...,
) -> AntiPatternExplanationResult:
  """Provide canonical migration advice and rationale for a flagged anti-pattern or hallucinated argument.

  Args:
      framework: Target ML framework name.
      api_path: Target API path.
      hallucinated_argument: Name of the flagged/hallucinated keyword argument.
      passed_value: Optional value passed to the argument for contextual advice.
      sig_lookup_fn: Optional callback `(framework, api_path) -> signature_dict | None`.

  Returns:
      Structured `AntiPatternExplanationResult` report.
  """

def verify_code_block(
  code: str,
  call_checker: PythonCallCheckerProto,
  mlir_checker: typing.Callable[[str], IrCheckResult],
  sass_checker: typing.Callable[[str, list[str], list[str], str | None], IsaCheckResult],
  rdna_checker: typing.Callable[[str, list[str], list[str], str | None], IsaCheckResult],
  framework: str | None = ...,
  sm_arch: str | None = ...,
  gfx_arch: str | None = ...,
) -> CodeBlockCheckResult:
  """Analyze a multi-line code snippet (Python, MLIR, SASS, or RDNA) for API/ISA hallucinations.

  Args:
      code: Raw source code block string.
      call_checker: Python call verifier callback.
      mlir_checker: MLIR/StableHLO op verifier callback.
      sass_checker: NVIDIA SASS instruction verifier callback.
      rdna_checker: AMD RDNA instruction verifier callback.
      framework: Optional explicit framework override.
      sm_arch: Optional NVIDIA architecture target.
      gfx_arch: Optional AMD RDNA architecture target.

  Returns:
      Structured `CodeBlockCheckResult` report.
  """

def load_concept_map(custom_path: str | None = ...) -> dict[str, JsonValue]:
  """Load concept ontology mapping from bundled JSON or custom external file with fallback.

  Args:
      custom_path: Optional custom file path to concept map JSON.

  Returns:
      Mapping from concept string to framework-specific API paths.
  """

def translate_concept_arguments(
  concept: str,
  source_framework: str,
  target_framework: str,
  source_kwargs: typing.Mapping[str, JsonValue],
  alias_map: typing.Mapping[str, JsonValue] | None = ...,
) -> ConceptTranslationResult:
  """Translate operation arguments across frameworks using concept parameter mapping schemas.

  Args:
      concept: Canonical concept name.
      source_framework: Source framework identifier.
      target_framework: Target framework identifier.
      source_kwargs: Dictionary of source kwargs or parameter values.
      alias_map: Optional concept alias mapping override.

  Returns:
      `ConceptTranslationResult` model with translated target keyword arguments.
  """

def verify_domain_op_generic(
  config: DomainOpCheckConfig,
  op_name: str,
  inputs_count: int | None = ...,
  attributes: list[str] | None = ...,
  domain: str | None = ...,
  address_space: str | None = ...,
  engine: GroundingEngineInput = ...,
) -> DomainOpCheckResult:
  """Validate a domain operation against a `GroundingEngine`, `ProvenSnapshot`, or canonical specs.

  Args:
      config: Declarative `DomainOpCheckConfig` instance.
      op_name: Operation or instruction name to verify.
      inputs_count: Optional count of positional inputs or operands.
      attributes: Optional list of attribute or keyword parameter names to verify.
      domain: Optional operator domain.
      address_space: Optional memory address space.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `DomainOpCheckResult` validation report model.
  """

def check_domain_op(
  domain_key: str,
  op_name: str,
  inputs_count: int | None = ...,
  attributes: list[str] | None = ...,
  domain: str | None = ...,
  address_space: str | None = ...,
  engine: GroundingEngineInput = ...,
) -> DomainOpCheckResult:
  """Verify a domain operation by `DOMAIN_OP_CONFIGS` key.

  Args:
      domain_key: Key into `DOMAIN_OP_CONFIGS`.
      op_name: Operation or instruction name.
      inputs_count: Optional count of positional inputs/operands.
      attributes: Optional list of attributes or keyword arguments.
      domain: Optional ONNX operator domain.
      address_space: Optional Metal address space.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `DomainOpCheckResult` validation report model.
  """

def validate_domain_op(
  domain_key: str,
  op_name: str,
  inputs_count: int | None = ...,
  attributes: list[str] | None = ...,
  engine: GroundingEngineInput = ...,
) -> GroundingReport:
  """Verify any registered domain operation via `GroundingEngine`.

  Args:
      domain_key: Key into `DOMAIN_OP_CONFIGS`.
      op_name: Operation name.
      inputs_count: Optional count of positional inputs.
      attributes: Optional list of attributes or keyword arguments.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `GroundingReport` containing diagnostic results.
  """

validate_cpp_op: SimpleDomainValidateFn
validate_array_api_op: SimpleDomainValidateFn
validate_scipy_op: SimpleDomainValidateFn
validate_torchvision_op: SimpleDomainValidateFn
validate_torchaudio_op: SimpleDomainValidateFn
validate_safetensors_op: SimpleDomainValidateFn
validate_aten_op: SimpleDomainValidateFn
validate_nccl_op: SimpleDomainValidateFn
validate_flash_attention_op: SimpleDomainValidateFn
validate_flash_attn_op: SimpleDomainValidateFn
validate_chex_op: SimpleDomainValidateFn
validate_grain_op: SimpleDomainValidateFn
validate_orbax_op: SimpleDomainValidateFn
validate_optax_op: SimpleDomainValidateFn

def normalize_dtype_name(raw_dt: str) -> str:
  """Normalize framework-specific dtype representations into canonical dtype names.

  Args:
      raw_dt: Raw dtype representation.

  Returns:
      Canonical dtype name.
  """

def matches_rank_constraint(passed_rk: int, constraint: int | str) -> bool:
  """Check whether a passed tensor rank satisfies a rank constraint specification.

  Args:
      passed_rk: Integer tensor rank passed by the caller.
      constraint: Rank constraint specification.

  Returns:
      True if valid, False if constraint is violated.
  """

def extract_tensor_spec_metadata(
  spec: TensorSpec,
) -> tuple[str, int, tuple[int | str, ...]]:
  """Project a Tier-0 `TensorSpec` into `(normalized_dtype, rank, shape_tuple)`.

  Args:
      spec: `ml_switcheroo_ir.types.TensorSpec` instance.

  Returns:
      Tuple `(normalized_dtype, rank, shape_dims_tuple)`.
  """

def coerce_ir_attribute_to_json(val: AttributeValue) -> JsonValue:
  """Convert an `ml_switcheroo_ir.types.AttributeValue` into a JSON-compatible `JsonValue`.

  Args:
      val: IR node attribute value.

  Returns:
      JSON-compatible scalar, list, or dictionary value.
  """

def lookup_api_signature_in_snapshot(
  framework: str,
  api_path: str,
  snap: typing.Mapping[str, JsonValue],
  version: str | None = ...,
  use_index: bool = ...,
) -> dict[str, JsonValue] | None:
  """Look up an API signature in the local SQLite index or a resolved snapshot dictionary.

  Args:
      framework: Target framework name.
      api_path: Canonical API path or mnemonic.
      snap: Categorized framework snapshot dictionary.
      version: Optional framework version string.
      use_index: Whether to query the local SQLite FTS5 index first.

  Returns:
      Dictionary of the matched `GhostRef`, or `None` if not found.
  """

def search_snapshot_apis(
  framework: str,
  query: str,
  snap_loader: typing.Callable[[], typing.Mapping[str, JsonValue]],
  limit: int = ...,
  version: str | None = ...,
  concept_map: typing.Mapping[str, JsonValue] | None = ...,
) -> list[str]:
  """Search APIs or instructions in a framework snapshot matching a query.

  Args:
      framework: Target framework name.
      query: Search term or prefix.
      snap_loader: Lazy callback loading the target framework snapshot dictionary.
      limit: Maximum number of matches to return.
      version: Optional framework version string.
      concept_map: Optional concept alias mapping override.

  Returns:
      List of matching API paths or mnemonics.
  """

__all__ = [
  "CONCEPT_ALIAS_MAP",
  "DEFAULT_CONCEPT_MAP",
  "DOMAIN_OP_CONFIGS",
  "DTYPE_CANONICAL_ALIASES",
  "AntiPatternExplanationResult",
  "CodeBlockCheckResult",
  "CodeBlockFinding",
  "ConceptTranslationResult",
  "DiagnosticSeverity",
  "DomainOpCheckConfig",
  "DomainOpCheckResult",
  "GroundingDiagnostic",
  "GroundingEngine",
  "GroundingEngineInput",
  "GroundingReport",
  "HallucinationCheckResult",
  "IrCheckResult",
  "IsaCheckResult",
  "check_domain_op",
  "coerce_grounding_engine",
  "coerce_ir_attribute_to_json",
  "compute_levenshtein",
  "explain_python_anti_pattern",
  "extract_tensor_spec_metadata",
  "ground_proven_graph",
  "load_concept_map",
  "lookup_api_signature_in_snapshot",
  "matches_rank_constraint",
  "normalize_dtype_name",
  "search_snapshot_apis",
  "translate_concept_arguments",
  "validate_array_api_op",
  "validate_aten_op",
  "validate_chex_op",
  "validate_cpp_op",
  "validate_domain_op",
  "validate_flash_attention_op",
  "validate_flash_attn_op",
  "validate_grain_op",
  "validate_metal_op",
  "validate_mlir_op",
  "validate_nccl_op",
  "validate_onnx_op",
  "validate_optax_op",
  "validate_orbax_op",
  "validate_ptx_instruction",
  "validate_python_call",
  "validate_rdna_instruction",
  "validate_safetensors_op",
  "validate_sass_instruction",
  "validate_scipy_op",
  "validate_stablehlo_op",
  "validate_torchaudio_op",
  "validate_torchvision_op",
  "validate_wasm_op",
  "validate_webgl_op",
  "validate_wgsl_op",
  "verify_code_block",
  "verify_domain_op_generic",
  "verify_mlir_op",
  "verify_ptx_instruction",
  "verify_python_call",
  "verify_rdna_instruction",
  "verify_sass_instruction",
]
