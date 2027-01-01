"""Closed Algebraic Domain Error Sum Type (`SwitcherooDomainError`) for ML Switcheroo.

Defines pure, immutable, slotted value types (`@dataclass(frozen=True, slots=True)`)
with zero `Exception` inheritance, embedding all upstream algebraic domain faults:
- `IrDomainFault(error: IrDomainError)` (`ml_switcheroo_ir` v0.0.11 — 8 variants)
- `SnapshotDomainFault(error: SnapshotDomainError)` (`ml_ecosystem_snapshots` v0.0.10 — 11 variants)
- `CompilerDomainFault(error: CompilerDomainError)` (`ml_switcheroo_compiler` v0.0.6 — 12 variants)
alongside native `ml-switcheroo` subsystem fault variants and `BatchDomainFault(NonEmpty[SwitcherooDomainError])`,
complete with an exhaustive catamorphism (`fold_switcheroo_error`), deterministic renderer
(`format_switcheroo_error`), and lawful `Pretty` / `Eq` typeclass witnesses.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Callable

import typing_extensions
from ml_ecosystem_snapshots.errors import (
  SNAPSHOT_DOMAIN_ERROR_EQ,
  SnapshotDomainError,
  format_snapshot_error,
)
from ml_switcheroo_compiler.core.errors import (
  COMPILER_DOMAIN_ERROR_EQ,
  CompilerDomainError,
  format_compiler_domain_error,
)
from ml_switcheroo_ir import (
  IR_DOMAIN_ERROR_EQ,
  Eq,
  IrDomainError,
  NonEmpty,
  Pretty,
  format_ir_domain_error,
)

_R = typing.TypeVar("_R")


@dataclasses.dataclass(frozen=True, slots=True)
class IrDomainFault:
  """Domain fault embedding an upstream `ml_switcheroo_ir.IrDomainError` variant.

  Attributes:
      error: Closed `IrDomainError` value (any of its 8 algebraic variants).
  """

  error: IrDomainError


@dataclasses.dataclass(frozen=True, slots=True)
class SnapshotDomainFault:
  """Domain fault embedding an upstream `ml_ecosystem_snapshots.SnapshotDomainError` variant.

  Attributes:
      error: Closed `SnapshotDomainError` value (any of its 11 algebraic variants).
  """

  error: SnapshotDomainError


@dataclasses.dataclass(frozen=True, slots=True)
class CompilerDomainFault:
  """Domain fault embedding an upstream `ml_switcheroo_compiler.CompilerDomainError` variant.

  Attributes:
      error: Closed `CompilerDomainError` value (any of its 12 algebraic variants).
  """

  error: CompilerDomainError


@dataclasses.dataclass(frozen=True, slots=True)
class CstSyntaxFault:
  """Domain fault representing a Concrete Syntax Tree (CST) parse or validation failure.

  Attributes:
      source_path: Optional file path or virtual buffer identifier.
      line: Optional 1-based source line number.
      column: Optional 1-based source column number.
      detail: Human-readable syntax diagnostic message.
  """

  source_path: str | None
  line: int | None
  column: int | None
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class SemanticLookupFault:
  """Domain fault representing a missing or ambiguous abstract operation or framework API mapping.

  Attributes:
      op_or_api: Unresolved abstract operation identifier or qualified API path.
      framework: Optional framework identifier where lookup failed.
      detail: Human-readable resolution diagnostic message.
  """

  op_or_api: str
  framework: str | None
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class DialectCapabilityFault:
  """Domain fault indicating a dialect lacks a required static or runtime capability.

  Attributes:
      framework: Dialect or framework identifier.
      required_capability: Name of the missing capability or typeclass witness.
      detail: Human-readable capability diagnostic message.
  """

  framework: str
  required_capability: str
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class PluginExecutionFault:
  """Domain fault produced when a registered plugin hook fails during rewrite execution.

  Attributes:
      plugin_name: Registered plugin identifier.
      hook_name: Lifecycle hook stage or function identifier.
      detail: Human-readable plugin failure description.
  """

  plugin_name: str
  hook_name: str
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class WeightConversionFault:
  """Domain fault produced when parameter/checkpoint conversion between dialects fails.

  Attributes:
      source_framework: Source framework identifier.
      target_framework: Target framework identifier.
      parameter_key: Optional parameter or tensor state-dict key.
      detail: Human-readable weight conversion failure description.
  """

  source_framework: str
  target_framework: str
  parameter_key: str | None
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class OnnxIngestionFault:
  """Domain fault produced when ingesting or lifting an ONNX/MLIR/StableHLO model node fails.

  Attributes:
      node_name: Optional source graph node identifier.
      op_type: Optional source operator name.
      detail: Human-readable ingestion diagnostic message.
  """

  node_name: str | None
  op_type: str | None
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class VerificationDivergenceFault:
  """Domain fault representing numerical or structural divergence during equivalence verification.

  Attributes:
      op_name: Canonical operation or test target name.
      max_abs_diff: Optional maximum absolute numerical discrepancy observed.
      detail: Human-readable divergence diagnostic message.
  """

  op_name: str
  max_abs_diff: float | None
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class CliConfigurationFault:
  """Domain fault representing an invalid CLI flag, TOML configuration, or runtime option.

  Attributes:
      field_name: Configuration key or CLI option name.
      detail: Human-readable configuration validation error message.
  """

  field_name: str
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class IsaBinaryCodecFault:
  """Domain fault representing an ISA validation, scoreboard/waitcnt, binary codec, or ELF cubin/hsaco error.

  Attributes:
      dialect: Hardware ISA dialect identifier (e.g. `'nvidia_sass'`, `'rdna'`).
      sm_arch: Target SM or GFX microarchitecture (e.g. ``'sm_80'`` .. ``'sm_100'``, ``'gfx1030'`` .. ``'gfx1200'``).
      stage: Pipeline stage (`'validation'`, `'scoreboard'`, `'waitcnt'`, `'delay_alu'`, `'vopd'`,
          `'encode_128'`, `'decode_128'`, `'encode_rdna'`, `'decode_rdna'`, `'msgpack_meta'`,
          `'cubin_elf'`, `'cubin_decode'`, `'hsaco_elf'`, `'hsaco_decode'`).
      mnemonic: Optional instruction mnemonic or ELF section name associated with the fault.
      detail: Human-readable hardware diagnostic message.
  """

  dialect: str
  sm_arch: str
  stage: str
  mnemonic: str | None
  detail: str


@dataclasses.dataclass(frozen=True, slots=True)
class BatchDomainFault:
  """Non-empty batch of `SwitcherooDomainError` values preserving applicative `Validation` errors.

  Attributes:
      errors: `NonEmpty[SwitcherooDomainError]` collection of accumulated domain faults.
  """

  errors: NonEmpty[SwitcherooDomainError]


SwitcherooDomainError: typing.TypeAlias = (
  IrDomainFault
  | SnapshotDomainFault
  | CompilerDomainFault
  | CstSyntaxFault
  | SemanticLookupFault
  | DialectCapabilityFault
  | PluginExecutionFault
  | WeightConversionFault
  | OnnxIngestionFault
  | VerificationDivergenceFault
  | CliConfigurationFault
  | IsaBinaryCodecFault
  | BatchDomainFault
)


class SwitcherooErrorHandlers(typing_extensions.TypedDict, typing.Generic[_R]):
  """Total keyword-argument eliminator dictionary for `fold_switcheroo_error`.

  Attributes:
      on_ir: Elimination branch for `IrDomainFault`.
      on_snapshot: Elimination branch for `SnapshotDomainFault`.
      on_compiler: Elimination branch for `CompilerDomainFault`.
      on_cst_syntax: Elimination branch for `CstSyntaxFault`.
      on_semantic_lookup: Elimination branch for `SemanticLookupFault`.
      on_dialect_capability: Elimination branch for `DialectCapabilityFault`.
      on_plugin_execution: Elimination branch for `PluginExecutionFault`.
      on_weight_conversion: Elimination branch for `WeightConversionFault`.
      on_onnx_ingestion: Elimination branch for `OnnxIngestionFault`.
      on_verification_divergence: Elimination branch for `VerificationDivergenceFault`.
      on_cli_configuration: Elimination branch for `CliConfigurationFault`.
      on_isa_binary_codec: Elimination branch for `IsaBinaryCodecFault`.
      on_batch: Elimination branch for `BatchDomainFault`.
  """

  on_ir: Callable[[IrDomainFault], _R]
  on_snapshot: Callable[[SnapshotDomainFault], _R]
  on_compiler: Callable[[CompilerDomainFault], _R]
  on_cst_syntax: Callable[[CstSyntaxFault], _R]
  on_semantic_lookup: Callable[[SemanticLookupFault], _R]
  on_dialect_capability: Callable[[DialectCapabilityFault], _R]
  on_plugin_execution: Callable[[PluginExecutionFault], _R]
  on_weight_conversion: Callable[[WeightConversionFault], _R]
  on_onnx_ingestion: Callable[[OnnxIngestionFault], _R]
  on_verification_divergence: Callable[[VerificationDivergenceFault], _R]
  on_cli_configuration: Callable[[CliConfigurationFault], _R]
  on_isa_binary_codec: Callable[[IsaBinaryCodecFault], _R]
  on_batch: Callable[[BatchDomainFault], _R]


def fold_switcheroo_error(
  err: SwitcherooDomainError,
  **handlers: typing_extensions.Unpack[SwitcherooErrorHandlers[_R]],
) -> _R:
  """Exhaustively fold a closed `SwitcherooDomainError` value into `_R` via total pattern matching.

  Args:
      err: Closed `SwitcherooDomainError` sum type instance.
      **handlers: Unpacked `SwitcherooErrorHandlers[_R]` eliminators for all 13 variants.

  Returns:
      Result of applying the matching variant eliminator of type `_R`.
  """
  match err:
    case IrDomainFault() as f:
      return handlers["on_ir"](f)
    case SnapshotDomainFault() as f:
      return handlers["on_snapshot"](f)
    case CompilerDomainFault() as f:
      return handlers["on_compiler"](f)
    case CstSyntaxFault() as f:
      return handlers["on_cst_syntax"](f)
    case SemanticLookupFault() as f:
      return handlers["on_semantic_lookup"](f)
    case DialectCapabilityFault() as f:
      return handlers["on_dialect_capability"](f)
    case PluginExecutionFault() as f:
      return handlers["on_plugin_execution"](f)
    case WeightConversionFault() as f:
      return handlers["on_weight_conversion"](f)
    case OnnxIngestionFault() as f:
      return handlers["on_onnx_ingestion"](f)
    case VerificationDivergenceFault() as f:
      return handlers["on_verification_divergence"](f)
    case CliConfigurationFault() as f:
      return handlers["on_cli_configuration"](f)
    case IsaBinaryCodecFault() as f:
      return handlers["on_isa_binary_codec"](f)
    case BatchDomainFault() as f:
      return handlers["on_batch"](f)
    case _ as unreachable:
      typing_extensions.assert_never(unreachable)


def _format_cst_location(fault: CstSyntaxFault) -> str:
  """Render source path and optional line/column coordinates for `CstSyntaxFault`.

  Args:
      fault: `CstSyntaxFault` value to format.

  Returns:
      Formatted location prefix string.
  """
  path_str = fault.source_path if fault.source_path is not None else "<memory>"
  if fault.line is not None and fault.column is not None:
    return f"{path_str}:{fault.line}:{fault.column}"
  if fault.line is not None:
    return f"{path_str}:{fault.line}"
  return path_str


def format_switcheroo_error(err: SwitcherooDomainError) -> str:
  """Render any `SwitcherooDomainError` variant into a deterministic diagnostic string.

  Args:
      err: Closed `SwitcherooDomainError` value.

  Returns:
      Human-readable deterministic diagnostic message.
  """
  return fold_switcheroo_error(
    err,
    on_ir=lambda f: f"[IR] {format_ir_domain_error(f.error)}",
    on_snapshot=lambda f: f"[Snapshot] {format_snapshot_error(f.error)}",
    on_compiler=lambda f: f"[Compiler] {format_compiler_domain_error(f.error)}",
    on_cst_syntax=lambda f: f"[CST Syntax @ {_format_cst_location(f)}] {f.detail}",
    on_semantic_lookup=lambda f: (
      f"[Semantics:{f.framework}] '{f.op_or_api}': {f.detail}"
      if f.framework is not None
      else f"[Semantics] '{f.op_or_api}': {f.detail}"
    ),
    on_dialect_capability=lambda f: f"[Capability:{f.framework}] missing '{f.required_capability}': {f.detail}",
    on_plugin_execution=lambda f: f"[Plugin:{f.plugin_name}@{f.hook_name}] {f.detail}",
    on_weight_conversion=lambda f: (
      f"[Weights {f.source_framework}->{f.target_framework} ({f.parameter_key})] {f.detail}"
      if f.parameter_key is not None
      else f"[Weights {f.source_framework}->{f.target_framework}] {f.detail}"
    ),
    on_onnx_ingestion=lambda f: f"[Ingestion:{f.op_type or 'unknown'}@{f.node_name or '<unnamed>'}] {f.detail}",
    on_verification_divergence=lambda f: (
      f"[Verification:{f.op_name} max_diff={f.max_abs_diff}] {f.detail}"
      if f.max_abs_diff is not None
      else f"[Verification:{f.op_name}] {f.detail}"
    ),
    on_cli_configuration=lambda f: f"[Config:{f.field_name}] {f.detail}",
    on_isa_binary_codec=lambda f: (
      f"[ISA:{f.dialect}/{f.sm_arch}:{f.stage} ({f.mnemonic})] {f.detail}"
      if f.mnemonic is not None
      else f"[ISA:{f.dialect}/{f.sm_arch}:{f.stage}] {f.detail}"
    ),
    on_batch=lambda f: (
      f"[Batch ({len(f.errors)} errors)] " + "; ".join(format_switcheroo_error(item) for item in f.errors)
    ),
  )


def _switcheroo_error_eq(lhs: SwitcherooDomainError, rhs: SwitcherooDomainError) -> bool:
  """Compare two `SwitcherooDomainError` values delegating upstream payloads to canonical `Eq` witnesses.

  Args:
      lhs: Left `SwitcherooDomainError` value.
      rhs: Right `SwitcherooDomainError` value.

  Returns:
      True when `lhs` and `rhs` represent the same algebraic variant and equal payloads.
  """
  match lhs:
    case IrDomainFault(error=l_err):
      return isinstance(rhs, IrDomainFault) and IR_DOMAIN_ERROR_EQ.eq(l_err, rhs.error)
    case SnapshotDomainFault(error=l_err):
      return isinstance(rhs, SnapshotDomainFault) and SNAPSHOT_DOMAIN_ERROR_EQ.eq(l_err, rhs.error)
    case CompilerDomainFault(error=l_err):
      return isinstance(rhs, CompilerDomainFault) and COMPILER_DOMAIN_ERROR_EQ.eq(l_err, rhs.error)
    case BatchDomainFault(errors=l_errs):
      if not isinstance(rhs, BatchDomainFault):
        return False
      l_tuple = l_errs.to_tuple()
      r_tuple = rhs.errors.to_tuple()
      return len(l_tuple) == len(r_tuple) and all(
        _switcheroo_error_eq(l_item, r_item) for l_item, r_item in zip(l_tuple, r_tuple, strict=True)
      )
    case (
      CstSyntaxFault()
      | SemanticLookupFault()
      | DialectCapabilityFault()
      | PluginExecutionFault()
      | WeightConversionFault()
      | OnnxIngestionFault()
      | VerificationDivergenceFault()
      | CliConfigurationFault()
      | IsaBinaryCodecFault()
    ):
      return lhs == rhs
    case _ as unreachable:
      typing_extensions.assert_never(unreachable)


SWITCHEROO_DOMAIN_ERROR_PRETTY: Pretty[SwitcherooDomainError] = Pretty(render=format_switcheroo_error)
SWITCHEROO_DOMAIN_ERROR_EQ: Eq[SwitcherooDomainError] = Eq(eq=_switcheroo_error_eq)

__all__ = [
  "SWITCHEROO_DOMAIN_ERROR_EQ",
  "SWITCHEROO_DOMAIN_ERROR_PRETTY",
  "BatchDomainFault",
  "CliConfigurationFault",
  "CompilerDomainFault",
  "CstSyntaxFault",
  "DialectCapabilityFault",
  "IrDomainFault",
  "IsaBinaryCodecFault",
  "OnnxIngestionFault",
  "PluginExecutionFault",
  "SemanticLookupFault",
  "SnapshotDomainFault",
  "SwitcherooDomainError",
  "VerificationDivergenceFault",
  "WeightConversionFault",
  "fold_switcheroo_error",
  "format_switcheroo_error",
]
