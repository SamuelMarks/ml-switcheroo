"""Strict type stubs for `ml_ecosystem_snapshots.compliance` (v0.0.10)."""

import ast
import typing

import griffe as griffe
from ml_ecosystem_snapshots.compliance.models import ComplianceMismatchEntry as ComplianceMismatchEntry
from ml_ecosystem_snapshots.compliance.models import ComplianceReport as ComplianceReport
from ml_ecosystem_snapshots.compliance.models import ComplianceScoreReport as ComplianceScoreReport
from ml_ecosystem_snapshots.compliance.models import NamespaceAlignmentRule as NamespaceAlignmentRule
from ml_ecosystem_snapshots.compliance.models import ParamSignatureTuple as ParamSignatureTuple
from ml_ecosystem_snapshots.compliance.models import SnippetComplianceReport as SnippetComplianceReport
from ml_ecosystem_snapshots.errors import IntrospectionFault, SnapshotDomainError
from ml_ecosystem_snapshots.models import JsonValue, WireSerializableProtocol
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot
from ml_switcheroo_ir.compliance import FileComplianceResult
from ml_switcheroo_ir.identifiers import PositiveInt
from ml_switcheroo_ir.schema.ghost import GhostRef, SnapshotEnvelope
from ml_switcheroo_ir.typeclasses.algebra import NonEmpty
from ml_switcheroo_ir.typeclasses.outcome import Result, Validation

DTYPE_BITWIDTHS: dict[str, int]

def check_mlir_text_compliance(mlir_text: str) -> SnippetComplianceReport:
  """Verify MLIR / StableHLO text snippet compliance via `SNIPPET_REPORT_MONOID`.

  Args:
      mlir_text: Text snippet of MLIR or StableHLO assembly code.

  Returns:
      Monoid-aggregated `SnippetComplianceReport`.
  """

def check_wgsl_shader_compliance(shader_text: str) -> SnippetComplianceReport:
  """Verify WebGPU WGSL shader snippet compliance via `SNIPPET_REPORT_MONOID`.

  Args:
      shader_text: Text snippet of WebGPU WGSL shader code.

  Returns:
      Monoid-aggregated `SnippetComplianceReport`.
  """

def check_sass_assembly_compliance(assembly_text: str, sm_arch: str | None = ...) -> SnippetComplianceReport:
  """Verify NVIDIA SASS assembly snippet compliance via `SNIPPET_REPORT_MONOID`.

  Args:
      assembly_text: NVIDIA SASS assembly text.
      sm_arch: Optional target SM architecture (e.g. `'sm_80'`, `'sm_90'`).

  Returns:
      Monoid-aggregated `SnippetComplianceReport`.
  """

def check_rdna_assembly_compliance(assembly_text: str, gfx_arch: str | None = ...) -> SnippetComplianceReport:
  """Verify AMD RDNA assembly snippet compliance via `SNIPPET_REPORT_MONOID`.

  Args:
      assembly_text: AMD RDNA assembly text.
      gfx_arch: Optional target GFX architecture (e.g. `'GFX11/RDNA3'`, `'GFX9/CDNA'`).

  Returns:
      Monoid-aggregated `SnippetComplianceReport`.
  """

def get_module_info_from_path(
  file_path: str,
  target_prefix: str = ...,
) -> Result[SnapshotDomainError, tuple[str, str]]:
  """Resolve a file path totally into `(root_search_path, derived_module_name)`.

  Args:
      file_path: Path to a Python file or directory.
      target_prefix: Optional module prefix fallback.

  Returns:
      `Ok((search_path, module_name))` on success, or `Err(SnapshotDomainError)`.
  """

def extract_target_ast(
  file_path: str,
  target_prefix: str = ...,
) -> Result[SnapshotDomainError, griffe.Module | griffe.Object | griffe.Alias]:
  """Extract the static Griffe AST totally for `file_path` without code execution.

  Args:
      file_path: Path to a Python file or directory.
      target_prefix: Prefix of the target module.

  Returns:
      `Ok(griffe_node)` on success, or `Err(SnapshotDomainError)` on missing/unparseable target.
  """

def align_namespace(
  api_path: str,
  target_prefix: str,
  reference_prefix: str,
  alignment_rule: NamespaceAlignmentRule | None = ...,
) -> str:
  """Align a target namespace path to a reference namespace path via `make_namespace_align_endo`.

  Args:
      api_path: API path to align.
      target_prefix: Prefix in the target namespace.
      reference_prefix: Prefix in the reference namespace.
      alignment_rule: Optional `NamespaceAlignmentRule`.

  Returns:
      Aligned canonical API path string.
  """

def normalize_source_module_name(module_key: str, target_prefix: str = ...) -> str:
  """Normalize an in-memory module key or virtual file path into a dotted module name.

  Args:
      module_key: Dotted module identifier or virtual path.
      target_prefix: Optional fallback module prefix.

  Returns:
      Normalized dotted Python module name.
  """

def analyze_source_ir_fw_compliance(tree: ast.Module, module_key: str) -> FileComplianceResult:
  """Analyze an in-memory `ast.Module` purely via `FILE_COMPLIANCE_MONOID`.

  Args:
      tree: Parsed Python `ast.Module`.
      module_key: Source module name or virtual filepath.

  Returns:
      `FileComplianceResult` capturing IR, FrameworkAdapter, and dialect op coverage.
  """

def extract_refs_from_source(
  module_key: str,
  source: str,
  target_prefix: str,
  reference_prefix: str,
  alignment_rule: NamespaceAlignmentRule | None = ...,
) -> Result[IntrospectionFault, tuple[tuple[GhostRef, ...], FileComplianceResult]]:
  """Purely extract aligned `GhostRef`s and `FileComplianceResult` from in-memory Python source.

  Args:
      module_key: Dotted module name or virtual file path for `source`.
      source: Raw Python source string.
      target_prefix: Prefix of the target package namespace.
      reference_prefix: Prefix of the reference snapshot namespace.
      alignment_rule: Optional `NamespaceAlignmentRule`.

  Returns:
      `Ok((ghost_refs_tuple, file_compliance))` on valid Python syntax, else `Err(IntrospectionFault)`.
  """

def extract_target_refs_single(
  file_path: str,
  target_prefix: str,
  reference_prefix: str,
  alignment_rule: NamespaceAlignmentRule | None = ...,
) -> Result[SnapshotDomainError, tuple[GhostRef, ...]]:
  """Statically extract an immutable `GhostRef` tuple from `file_path` wrapped in `Result`.

  Args:
      file_path: Path to a Python file or directory.
      target_prefix: Prefix of the target module.
      reference_prefix: Prefix of the reference module.
      alignment_rule: Optional `NamespaceAlignmentRule` for namespace normalization.

  Returns:
      `Ok(tuple[GhostRef, ...])` on success, or `Err(SnapshotDomainError)` on path/load failure.
  """

def extract_target_refs(
  file_paths: typing.Sequence[str] | str,
  target_prefix: str,
  reference_prefix: str,
  alignment_rule: NamespaceAlignmentRule | None = ...,
) -> Result[SnapshotDomainError, tuple[GhostRef, ...]]:
  """Extract a deduplicated `GhostRef` tuple statically from one or more target paths.

  Args:
      file_paths: Single path string or sequence of paths to Python files or directories.
      target_prefix: Prefix of the target module.
      reference_prefix: Prefix of the reference module.
      alignment_rule: Optional `NamespaceAlignmentRule` for namespace normalization.

  Returns:
      `Ok(tuple[GhostRef, ...])` on success, or `Err(SnapshotDomainError)` if any path fails.
  """

def validate_broadcast_shapes(
  shape_a: typing.Sequence[int | str],
  shape_b: typing.Sequence[int | str],
) -> Result[str, tuple[int, ...]]:
  """Validate NumPy/PyTorch broadcasting compatibility totally into `Result[str, tuple[int, ...]]`.

  Args:
      shape_a: Shape sequence of the first tensor operand.
      shape_b: Shape sequence of the second tensor operand.

  Returns:
      `Ok(broadcast_shape_tuple)` if compatible, else `Err(error_message)`.
  """

def validate_matmul_shapes(
  shape_a: typing.Sequence[int | str],
  shape_b: typing.Sequence[int | str],
  strict_2d: bool = ...,
) -> Result[str, tuple[int, ...]]:
  """Validate matrix multiplication shape and contracting inner-dimension constraints totally.

  Args:
      shape_a: Shape sequence of LHS matrix tensor.
      shape_b: Shape sequence of RHS matrix tensor.
      strict_2d: Flag enforcing strictly rank-2 matrix operands.

  Returns:
      `Ok(output_shape_tuple)` if compatible, else `Err(error_message)`.
  """

def get_dtype_bitwidth(dtype_name: str) -> Result[str, PositiveInt]:
  """Resolve bitwidth totally for canonical, sub-byte, and quantized data types.

  Args:
      dtype_name: Canonical or normalized dtype name.

  Returns:
      `Ok(PositiveInt(bits))` when `dtype_name` is non-empty, else `Err(reason)`.
  """

def estimate_tensor_memory_bytes(
  shape: typing.Sequence[int],
  dtype_name: str,
) -> Result[str, float]:
  """Estimate memory footprint in bytes totally supporting sub-byte and quantized bitwidths.

  Args:
      shape: Tensor dimensions sequence.
      dtype_name: Canonical or normalized data type name.

  Returns:
      `Ok(estimated_bytes)` on valid shape and dtype, else `Err(reason)`.
  """

def canonicalize_ir_dtype_name(dtype_name: str) -> str:
  """Normalize `dtype_name` via Tier-0 `ml_switcheroo_ir.types.normalize_dtype` with alias fallback.

  Args:
      dtype_name: Raw framework or dialect data type string.

  Returns:
      Canonical lowercase dtype string.
  """

def validate_dtype_for_op(op_name: str, dtype_name: str) -> Result[str, str]:
  """Validate totally that a data type is legally applicable to a mathematical operator.

  Args:
      op_name: Operation or function name.
      dtype_name: Data type name to validate.

  Returns:
      `Ok(normalized_dtype)` if compatible, else `Err(error_message)`.
  """

def score_compliance(
  reference_snapshot: (
    ProvenSnapshot[EnvelopeAndHydratedPhase]
    | SnapshotEnvelope
    | WireSerializableProtocol
    | typing.Mapping[str, JsonValue]
  ),
  target_refs: typing.Sequence[GhostRef],
  strict_c_extensions: bool = ...,
) -> ComplianceScoreReport:
  """Purely score the compliance of `target_refs` against `reference_snapshot`.

  Args:
      reference_snapshot: Reference `ProvenSnapshot`, `SnapshotEnvelope`, or wire dictionary.
      target_refs: Extracted and aligned `GhostRef` items from the target codebase.
      strict_c_extensions: Whether to reject fallback matches on opaque C-extension signatures.

  Returns:
      Frozen `ComplianceScoreReport` containing tuple-backed compliance metrics.
  """

def audit_module_sources(
  sources: typing.Mapping[str, str],
  snapshot: ProvenSnapshot[EnvelopeAndHydratedPhase],
  *,
  target_prefix: str = ...,
  alignment_rule: NamespaceAlignmentRule | None = ...,
  strict_c_extensions: bool = ...,
) -> Validation[NonEmpty[SnapshotDomainError], ComplianceReport]:
  """Purely audit in-memory Python `sources` against `snapshot` with `FILE_COMPLIANCE_MONOID`.

  Args:
      sources: Mapping of module names or virtual paths to raw Python source strings.
      snapshot: Reference `ProvenSnapshot[EnvelopeAndHydratedPhase]` (or covariant subtype).
      target_prefix: Optional target package prefix.
      alignment_rule: Optional `NamespaceAlignmentRule`.
      strict_c_extensions: Whether opaque C-extension signatures fail signature checks.

  Returns:
      `Valid(ComplianceReport)` on clean AST extraction across all `sources`,
      else `Invalid(NonEmpty[SnapshotDomainError])`.
  """

__all__ = [
  "DTYPE_BITWIDTHS",
  "ComplianceMismatchEntry",
  "ComplianceReport",
  "ComplianceScoreReport",
  "NamespaceAlignmentRule",
  "ParamSignatureTuple",
  "SnippetComplianceReport",
  "align_namespace",
  "analyze_source_ir_fw_compliance",
  "audit_module_sources",
  "canonicalize_ir_dtype_name",
  "check_mlir_text_compliance",
  "check_rdna_assembly_compliance",
  "check_sass_assembly_compliance",
  "check_wgsl_shader_compliance",
  "estimate_tensor_memory_bytes",
  "extract_refs_from_source",
  "extract_target_ast",
  "extract_target_refs",
  "extract_target_refs_single",
  "get_dtype_bitwidth",
  "get_module_info_from_path",
  "griffe",
  "normalize_source_module_name",
  "score_compliance",
  "validate_broadcast_shapes",
  "validate_dtype_for_op",
  "validate_matmul_shapes",
]
