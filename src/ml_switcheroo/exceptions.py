"""Canonical Boundary Exception Hierarchy and Pure `SwitcherooDomainError` Projection.

`MLSwitcherooError` subclasses represent outer Python/CLI boundary exceptions carrying
`.domain_error: SwitcherooDomainError | None`. Pure internal compilation, validation,
and analysis flows operate over `Result[SwitcherooDomainError, T]` / `Validation` and
project to exceptions strictly at imperative boundaries via `to_switcheroo_exception`
and `raise_switcheroo_boundary`.
"""

from __future__ import annotations

import typing

from ml_ecosystem_snapshots.errors import (
  CExtensionParseFault,
  ComplianceThresholdFault,
  DeterminismLeakFault,
  GroundingBatchFault,
  HydrationBatchFault,
  IdentifierValidationFault,
  IntrospectionFault,
  OfflineNetworkFault,
  SnapshotDomainError,
  SnapshotEnvelopeFault,
  SnapshotNotFoundFault,
  UpstreamIrFault,
)
from ml_switcheroo_compiler.core.errors import (
  ArchiveCodecFault,
  AutodiffFault,
  BackendCapabilityFault,
  BackendEmitFault,
  CompilerDomainError,
  DistributedTopologyFault,
  FrontendLiftFault,
  InterpreterEvalFault,
  InvariantViolationFault,
  IrUpstreamFault,
  PassExecutionFault,
  ShapeDTypeFault,
  VerificationError,
)
from ml_switcheroo_ir import (
  Err,
  GraphCycleDiagnosticError,
  GroundingAuditBatchError,
  IdentifierParseError,
  IrCodecDecodeError,
  IrDomainError,
  Ok,
  Result,
  SchemaValidationBatchError,
  ShapeUnificationError,
  ShardingValidationBatchError,
  TranslationIsoError,
)
from typing_extensions import assert_never

from ml_switcheroo.errors import (
  BatchDomainFault,
  IsaBinaryCodecFault,
  SwitcherooDomainError,
  fold_switcheroo_error,
  format_switcheroo_error,
)

_T = typing.TypeVar("_T")
_ExceptionArg: typing.TypeAlias = str | int | float | bool | BaseException | tuple[str, ...] | None


class MLSwitcherooError(Exception):
  """Base boundary exception for all ML Switcheroo imperative entrypoints.

  Attributes:
      domain_error: Optional structured `SwitcherooDomainError` algebraic value.
  """

  domain_error: SwitcherooDomainError | None

  def __init__(
    self,
    *args: _ExceptionArg,
    domain_error: SwitcherooDomainError | None = None,
  ) -> None:
    """Initialize an `MLSwitcherooError` boundary exception.

    Args:
        args: Positional exception message or diagnostic payload arguments.
        domain_error: Optional structured `SwitcherooDomainError` value carried across the boundary.
    """
    super().__init__(*args)
    self.domain_error = domain_error


SwitcherooError = MLSwitcherooError


class ConfigurationError(MLSwitcherooError):
  """Raised when RuntimeConfig, CLI flags, or identifier inputs specify invalid settings."""


class UnsupportedCapabilityError(ConfigurationError):
  """Raised when a dialect or backend does not implement a required capability."""


class CSTValidationError(MLSwitcherooError, TypeError, ValueError):
  """Raised when a Concrete Syntax Tree (CST) node or structure is invalid."""


class TranslationError(MLSwitcherooError):
  """Raised when AST/CST or parameter translation between dialects fails."""


class TranspilationError(TranslationError):
  """Alias for `TranslationError` raised during code transpilation."""


class SnapshotLoadError(MLSwitcherooError, ValueError):
  """Raised when loading, certifying, or parsing a framework API snapshot fails."""


class SnapshotGroundingError(SnapshotLoadError):
  """Raised when an operator mapping, graph, or compliance audit fails snapshot grounding."""


class SemanticsResolutionError(MLSwitcherooError, ValueError):
  """Raised when resolving an abstract operation or framework variant fails."""


class SemanticLoadError(SemanticsResolutionError):
  """Raised when ODL specifications, overlays, or framework configurations fail to load."""


class MacroExpansionError(TranslationError, ValueError):
  """Raised when expanding a declarative macro template fails."""


class PreambleInjectionError(TranslationError, ValueError):
  """Raised when parsing or injecting preamble statements into a CST fails."""


class PluginLoadError(MLSwitcherooError):
  """Raised when dynamically loading or registering a plugin hook fails."""


class PluginExecutionError(TranslationError, RuntimeError):
  """Raised when a plugin hook encounters an unrecoverable transformation error."""


HookExecutionError = PluginExecutionError


class GraphExtractionError(MLSwitcherooError, ValueError):
  """Raised when extracting a `LogicalGraph` IR from source AST fails."""


class TopologicalSortError(GraphExtractionError, ValueError):
  """Raised when a `LogicalGraph` contains a dependency cycle or invalid topological order."""


class DialectLoweringError(TranslationError, ValueError):
  """Raised when lowering between IR dialects (e.g., MLIR, StableHLO, ISA) fails."""


class FrontendError(TranslationError, ValueError):
  """Raised when a compiler frontend fails to parse, lift, or schema-validate source code."""


class BackendEmissionError(DialectLoweringError):
  """Raised when a compiler backend fails to lower or emit target code."""


class CompilerPassError(MLSwitcherooError, RuntimeError):
  """Raised when a phase-indexed compiler pass, shape solver, or graph evaluator fails."""


class CompilerCodecError(MLSwitcherooError, ValueError):
  """Raised when a bidirectional compiler IR or tensor archive codec fails to decode."""


class SyntaxParseError(CSTValidationError):
  """Raised when parsing source text into a domain CST fails."""


class IngestionParseError(SyntaxParseError):
  """Raised when source code or intermediate representation fails to parse during ingestion."""


class VerificationExecutionError(MLSwitcherooError, ValueError):
  """Raised when equivalence verification or fuzzing fails during target execution."""


def _project_ir_error(
  ir_err: IrDomainError,
  message: str,
  envelope: SwitcherooDomainError,
) -> MLSwitcherooError:
  """Map any of the 8 `IrDomainError` variants onto its canonical `MLSwitcherooError` subclass.

  Args:
      ir_err: Upstream `IrDomainError` variant.
      message: Pre-rendered human-readable diagnostic string.
      envelope: Enclosing `SwitcherooDomainError` value stored on `.domain_error`.

  Returns:
      Typed `MLSwitcherooError` boundary exception instance.
  """
  match ir_err:
    case IdentifierParseError():
      return ConfigurationError(message, domain_error=envelope)
    case GraphCycleDiagnosticError():
      return TopologicalSortError(message, domain_error=envelope)
    case SchemaValidationBatchError():
      return FrontendError(message, domain_error=envelope)
    case ShardingValidationBatchError():
      return CompilerPassError(message, domain_error=envelope)
    case GroundingAuditBatchError():
      return SnapshotGroundingError(message, domain_error=envelope)
    case TranslationIsoError():
      return DialectLoweringError(message, domain_error=envelope)
    case IrCodecDecodeError():
      return CompilerCodecError(message, domain_error=envelope)
    case ShapeUnificationError():
      return CompilerPassError(message, domain_error=envelope)
    case _ as unreachable:
      assert_never(unreachable)


def _project_snapshot_error(
  snap_err: SnapshotDomainError,
  message: str,
  envelope: SwitcherooDomainError,
) -> MLSwitcherooError:
  """Map any of the 11 `SnapshotDomainError` variants onto its canonical `MLSwitcherooError` subclass.

  Args:
      snap_err: Upstream `SnapshotDomainError` variant.
      message: Pre-rendered human-readable diagnostic string.
      envelope: Enclosing `SwitcherooDomainError` value stored on `.domain_error`.

  Returns:
      Typed `MLSwitcherooError` boundary exception instance.
  """
  match snap_err:
    case GroundingBatchFault() | ComplianceThresholdFault():
      return SnapshotGroundingError(message, domain_error=envelope)
    case UpstreamIrFault(ir_error=inner_ir):
      return _project_ir_error(inner_ir, message, envelope)
    case (
      SnapshotNotFoundFault()
      | SnapshotEnvelopeFault()
      | IdentifierValidationFault()
      | HydrationBatchFault()
      | DeterminismLeakFault()
      | IntrospectionFault()
      | CExtensionParseFault()
      | OfflineNetworkFault()
    ):
      return SnapshotLoadError(message, domain_error=envelope)
    case _ as unreachable:
      assert_never(unreachable)


def _project_compiler_error(
  comp_err: CompilerDomainError,
  message: str,
  envelope: SwitcherooDomainError,
) -> MLSwitcherooError:
  """Map any of the 12 `CompilerDomainError` variants onto its canonical `MLSwitcherooError` subclass.

  Args:
      comp_err: Upstream `CompilerDomainError` variant.
      message: Pre-rendered human-readable diagnostic string.
      envelope: Enclosing `SwitcherooDomainError` value stored on `.domain_error`.

  Returns:
      Typed `MLSwitcherooError` boundary exception instance.
  """
  match comp_err:
    case IrUpstreamFault(ir_error=inner_ir):
      return _project_ir_error(inner_ir, message, envelope)
    case FrontendLiftFault():
      return FrontendError(message, domain_error=envelope)
    case BackendCapabilityFault():
      return UnsupportedCapabilityError(message, domain_error=envelope)
    case BackendEmitFault():
      return BackendEmissionError(message, domain_error=envelope)
    case ArchiveCodecFault():
      return CompilerCodecError(message, domain_error=envelope)
    case VerificationError():
      return VerificationExecutionError(message, domain_error=envelope)
    case (
      PassExecutionFault()
      | ShapeDTypeFault()
      | AutodiffFault()
      | InterpreterEvalFault()
      | DistributedTopologyFault()
      | InvariantViolationFault()
    ):
      return CompilerPassError(message, domain_error=envelope)
    case _ as unreachable:
      assert_never(unreachable)


def _project_isa_binary_codec_error(
  fault: IsaBinaryCodecFault,
  message: str,
) -> MLSwitcherooError:
  """Map `IsaBinaryCodecFault` onto `FrontendError` (decode) or `BackendEmissionError` (encode/schedule).

  Args:
      fault: `IsaBinaryCodecFault` value.
      message: Pre-rendered diagnostic message.

  Returns:
      Typed `MLSwitcherooError` boundary exception.
  """
  if fault.stage in ("decode_128", "cubin_decode"):
    return FrontendError(message, domain_error=fault)
  return BackendEmissionError(message, domain_error=fault)


def _project_batch_error(
  fault: BatchDomainFault,
  message: str,
) -> MLSwitcherooError:
  """Map `BatchDomainFault` onto the exception class of its head error.

  Args:
      fault: `BatchDomainFault` value.
      message: Pre-rendered batch diagnostic message.

  Returns:
      Typed `MLSwitcherooError` boundary exception.
  """
  head_exc = to_switcheroo_exception(fault.errors.head)
  return type(head_exc)(message, domain_error=fault)


def to_switcheroo_exception(err: SwitcherooDomainError) -> MLSwitcherooError:
  """Project any pure `SwitcherooDomainError` value into a typed `MLSwitcherooError` boundary exception.

  Args:
      err: Closed `SwitcherooDomainError` algebraic sum type instance.

  Returns:
      Specific `MLSwitcherooError` subclass carrying `.domain_error == err`.
  """
  msg = format_switcheroo_error(err)
  return fold_switcheroo_error(
    err,
    on_ir=lambda f: _project_ir_error(f.error, msg, f),
    on_snapshot=lambda f: _project_snapshot_error(f.error, msg, f),
    on_compiler=lambda f: _project_compiler_error(f.error, msg, f),
    on_cst_syntax=lambda f: SyntaxParseError(msg, domain_error=f),
    on_semantic_lookup=lambda f: SemanticsResolutionError(msg, domain_error=f),
    on_dialect_capability=lambda f: UnsupportedCapabilityError(msg, domain_error=f),
    on_plugin_execution=lambda f: PluginExecutionError(msg, domain_error=f),
    on_weight_conversion=lambda f: TranslationError(msg, domain_error=f),
    on_onnx_ingestion=lambda f: IngestionParseError(msg, domain_error=f),
    on_verification_divergence=lambda f: VerificationExecutionError(msg, domain_error=f),
    on_cli_configuration=lambda f: ConfigurationError(msg, domain_error=f),
    on_isa_binary_codec=lambda f: _project_isa_binary_codec_error(f, msg),
    on_batch=lambda f: _project_batch_error(f, msg),
  )


@typing.overload
def raise_switcheroo_boundary(res: Err[SwitcherooDomainError]) -> typing.NoReturn: ...


@typing.overload
def raise_switcheroo_boundary(res: Result[SwitcherooDomainError, _T]) -> _T: ...


def raise_switcheroo_boundary(res: Result[SwitcherooDomainError, _T]) -> _T:
  """Unwrap `Ok(_T)` or raise `to_switcheroo_exception(err)` at an outer imperative/CLI boundary.

  Args:
      res: Pure `Result[SwitcherooDomainError, _T]` computation outcome.

  Returns:
      Unwrapped value of type `_T` when `res` is `Ok`.

  Raises:
      MLSwitcherooError: Projected boundary exception when `res` is `Err`.
  """
  match res:
    case Ok(value=val):
      return val
    case Err(error=err):
      raise to_switcheroo_exception(err)
    case _ as unreachable:
      assert_never(unreachable)


__all__ = [
  "BackendEmissionError",
  "CSTValidationError",
  "CompilerCodecError",
  "CompilerPassError",
  "ConfigurationError",
  "DialectLoweringError",
  "FrontendError",
  "GraphExtractionError",
  "HookExecutionError",
  "IngestionParseError",
  "MLSwitcherooError",
  "MacroExpansionError",
  "PluginExecutionError",
  "PluginLoadError",
  "PreambleInjectionError",
  "SemanticLoadError",
  "SemanticsResolutionError",
  "SnapshotGroundingError",
  "SnapshotLoadError",
  "SwitcherooError",
  "SyntaxParseError",
  "TopologicalSortError",
  "TranslationError",
  "TranspilationError",
  "UnsupportedCapabilityError",
  "VerificationExecutionError",
  "raise_switcheroo_boundary",
  "to_switcheroo_exception",
]
