"""Strict type stubs for `ml_switcheroo_compiler.core.errors` (v0.0.6)."""

import dataclasses
import enum
import types
import typing

from ml_switcheroo_ir import (
  CodecError,
  Eq,
  Err,
  IrDomainError,
  NodeId,
  OpName,
  Pretty,
  Result,
)

_T = typing.TypeVar("_T")
_InT = typing.TypeVar("_InT")

class CapabilityKind(str, enum.Enum):
  """Static capability traits declared by registered compiler backends."""

  CODE_EMIT = "code_emit"
  CORE_EAGER = "core_eager"
  DOMAIN_EAGER = "domain_eager"
  AOT_COMPILE = "aot_compile"
  HARDWARE_KERNEL = "hardware_kernel"
  SERIALIZED_ARTIFACT = "serialized_artifact"

AutodiffMode: typing.TypeAlias = typing.Literal["jvp", "vjp", "grad", "jacobian"]

@dataclasses.dataclass(frozen=True)
class IrUpstreamFault:
  """Upstream `ml-switcheroo-ir` algebraic error variant of `CompilerDomainError`.

  Attributes:
      ir_error: Embedded `IrDomainError` variant from `ml-switcheroo-ir`.
  """

  ir_error: IrDomainError

@dataclasses.dataclass(frozen=True)
class FrontendLiftFault:
  """Frontend AST/tracing lift failure variant of `CompilerDomainError`.

  Attributes:
      source_span: Optional `(line, column)` source span tuple.
      node_type: Offending syntax or AST node kind name.
      reason: Human-readable explanation of the lift failure.
  """

  source_span: tuple[int, int] | None
  node_type: str
  reason: str

@dataclasses.dataclass(frozen=True)
class PassExecutionFault:
  """Compiler middle-end pass execution failure variant of `CompilerDomainError`.

  Attributes:
      pass_name: Name of the failing compiler pass.
      node_id: Optional `NodeId` of the offending graph node.
      op_type: Optional `OpName` of the offending operation.
      reason: Human-readable explanation of the pass failure.
  """

  pass_name: str
  node_id: NodeId | None
  op_type: OpName | None
  reason: str

@dataclasses.dataclass(frozen=True)
class ShapeDTypeFault:
  """Static shape or dtype unification failure variant of `CompilerDomainError`.

  Attributes:
      node_id: Optional `NodeId` where mismatch occurred.
      op_type: Optional `OpName` where mismatch occurred.
      expected: Expected shape or dtype specification string.
      actual: Observed shape or dtype specification string.
      reason: Detailed mismatch diagnostic message.
  """

  node_id: NodeId | None
  op_type: OpName | None
  expected: str
  actual: str
  reason: str

@dataclasses.dataclass(frozen=True)
class AutodiffFault:
  """Forward or reverse-mode automatic differentiation failure variant of `CompilerDomainError`.

  Attributes:
      mode: Differentiation mode (`"jvp"`, `"vjp"`, `"grad"`, or `"jacobian"`).
      op_type: Optional `OpName` lacking a valid rule or failing differentiation.
      node_id: Optional `NodeId` in the primal graph.
      reason: Detailed autodiff diagnostic message.
  """

  mode: AutodiffMode
  op_type: OpName | None
  node_id: NodeId | None
  reason: str

@dataclasses.dataclass(frozen=True)
class BackendCapabilityFault:
  """Missing backend capability or unsupported operation variant of `CompilerDomainError`.

  Attributes:
      backend: Registered backend identifier.
      missing_capability: Required `CapabilityKind` trait absent on the backend.
      op_type: Optional `OpName` requiring the missing capability.
      reason: Detailed capability diagnostic message.
  """

  backend: str
  missing_capability: CapabilityKind
  op_type: OpName | None
  reason: str

@dataclasses.dataclass(frozen=True)
class BackendEmitFault:
  """Target code emission or AOT compilation failure variant of `CompilerDomainError`.

  Attributes:
      backend: Target backend identifier.
      node_id: Optional `NodeId` being lowered when emission failed.
      op_type: Optional `OpName` being lowered when emission failed.
      reason: Detailed emission diagnostic message.
  """

  backend: str
  node_id: NodeId | None
  op_type: OpName | None
  reason: str

@dataclasses.dataclass(frozen=True)
class InterpreterEvalFault:
  """Graph interpreter evaluation failure variant of `CompilerDomainError`.

  Attributes:
      node_id: Optional `NodeId` under evaluation when failure occurred.
      op_type: Optional `OpName` under evaluation when failure occurred.
      reason: Detailed interpreter diagnostic message.
  """

  node_id: NodeId | None
  op_type: OpName | None
  reason: str

@dataclasses.dataclass(frozen=True)
class DistributedTopologyFault:
  """SPMD device mesh or sharding topology failure variant of `CompilerDomainError`.

  Attributes:
      mesh_axes: Tuple of mesh axis identifiers involved in the topology fault.
      reason: Detailed distributed topology diagnostic message.
  """

  mesh_axes: tuple[str, ...]
  reason: str

@dataclasses.dataclass(frozen=True)
class ArchiveCodecFault:
  """Tensor archive or IR wire codec failure variant of `CompilerDomainError`.

  Attributes:
      codec_error: Underlying `CodecError` from wire serialization or decoding.
  """

  codec_error: CodecError

class VerificationFailureKind(str, enum.Enum):
  """Categorical failure modes for Eager, AoT, and Backend IR verification pipelines.

  Attributes:
      EAGER_NON_FINITE: Eager execution produced NaN or Inf outputs.
      EAGER_ZERO_STEPS: Eager execution completed zero audited IR steps.
      SHAPE_RANK_MISMATCH: Static or runtime shape/rank mismatch during verification.
      SEMANTIC_CONTRACT_VIOLATION: Dialect or operator semantic contract violation.
      GROUNDING_HALLUCINATION: Unverified or hallucinated symbol detected during grounding.
      INTERPRETER_MISMATCH: Graph interpreter output diverged from reference output.
      CROSS_DIALECT_DRIFT: Cross-dialect numerical output exceeded tolerance.
      GRADIENT_FD_MISMATCH: Analytical gradient diverged from finite-difference estimate.
      BACKEND_AOT_MISMATCH: Compiled backend AoT execution diverged from eager reference.
      EDGE_ARTIFACT_INVALID: Emitted edge artifact failed structural or schema validation.
  """

  EAGER_NON_FINITE = "eager_non_finite"
  EAGER_ZERO_STEPS = "eager_zero_steps"
  SHAPE_RANK_MISMATCH = "shape_rank_mismatch"
  SEMANTIC_CONTRACT_VIOLATION = "semantic_contract_violation"
  GROUNDING_HALLUCINATION = "grounding_hallucination"
  INTERPRETER_MISMATCH = "interpreter_mismatch"
  CROSS_DIALECT_DRIFT = "cross_dialect_drift"
  GRADIENT_FD_MISMATCH = "gradient_fd_mismatch"
  BACKEND_AOT_MISMATCH = "backend_aot_mismatch"
  EDGE_ARTIFACT_INVALID = "edge_artifact_invalid"

@dataclasses.dataclass(frozen=True)
class InvariantViolationFault:
  """Internal compiler invariant violation variant of `CompilerDomainError`.

  Attributes:
      subsystem: Compiler subsystem name reporting the violation.
      invariant: Identifier of the violated algebraic or structural invariant.
      context: Diagnostic context describing the offending state.
  """

  subsystem: str
  invariant: str
  context: str

@dataclasses.dataclass(frozen=True)
class VerificationError:
  """End-to-end Eager, AoT, or Backend verification failure variant of `CompilerDomainError`.

  Attributes:
      kind: Categorical `VerificationFailureKind` discriminant.
      workload: Identifier of the workload or operator under verification.
      dialect_or_backend: Dialect or backend target identifier where verification failed.
      reason: Human-readable verification failure explanation.
  """

  kind: VerificationFailureKind
  workload: str
  dialect_or_backend: str
  reason: str

FrontendOrIrFault: typing.TypeAlias = IrUpstreamFault | FrontendLiftFault
MiddleEndFault: typing.TypeAlias = PassExecutionFault | ShapeDTypeFault | AutodiffFault
BackendOrRuntimeFault: typing.TypeAlias = (
  BackendCapabilityFault | BackendEmitFault | InterpreterEvalFault | DistributedTopologyFault
)
InfraOrInvariantFault: typing.TypeAlias = ArchiveCodecFault | InvariantViolationFault | VerificationError

CompilerDomainError: typing.TypeAlias = (
  IrUpstreamFault
  | FrontendLiftFault
  | PassExecutionFault
  | ShapeDTypeFault
  | AutodiffFault
  | BackendCapabilityFault
  | BackendEmitFault
  | InterpreterEvalFault
  | DistributedTopologyFault
  | ArchiveCodecFault
  | InvariantViolationFault
  | VerificationError
)

def assert_never(unreachable: typing.NoReturn) -> typing.NoReturn:
  """Witness static exhaustiveness over closed algebraic sum types.

  Args:
      unreachable: Statically uninhabited residual branch value.

  Returns:
      Never returns normally.

  Raises:
      AssertionError: If reached dynamically at runtime.
  """

def format_compiler_domain_error(err: CompilerDomainError) -> str:
  """Render any `CompilerDomainError` variant into a deterministic diagnostic string.

  Args:
      err: Closed `CompilerDomainError` sum type instance.

  Returns:
      Formatted human-readable diagnostic message.
  """

COMPILER_DOMAIN_ERROR_EQ: Eq[CompilerDomainError]
COMPILER_DOMAIN_ERROR_PRETTY: Pretty[CompilerDomainError]

def load_error_templates() -> types.MappingProxyType[str, str]:
  """Load immutable diagnostic message templates keyed by fault identifier.

  Returns:
      Read-only mapping of template keys to format strings.
  """

class CompilerError(RuntimeError):
  """Root boundary exception for imperative `ml-switcheroo-compiler` entrypoints.

  Attributes:
      node_id: Optional identifier of the offending IR node.
      op_type: Optional canonical operation name.
      backend_target: Optional target backend identifier.
      trace_context: Optional formatted source or trace context.
      domain_error: Optional structured `CompilerDomainError` algebraic value.
  """

  node_id: str | None
  op_type: str | None
  backend_target: str | None
  trace_context: str | None
  domain_error: CompilerDomainError | None

  def __init__(
    self,
    message: str = ...,
    node_id: str | None = ...,
    op_type: str | None = ...,
    backend_target: str | None = ...,
    trace_context: str | None = ...,
    *,
    domain_error: CompilerDomainError | None = ...,
    **kwargs: str | int | float | bool | None,
  ) -> None:
    """Initialize a `CompilerError` boundary exception.

    Args:
        message: Human-readable exception message.
        node_id: Optional offending node identifier.
        op_type: Optional offending operation name.
        backend_target: Optional target backend identifier.
        trace_context: Optional source trace context string.
        domain_error: Optional structured `CompilerDomainError` payload.
        kwargs: Additional scalar diagnostic metadata entries.
    """

SwitcherooError = CompilerError

class FrontendBoundaryViolationError(CompilerError):
  """Raised when frontend lifting violates pure IR boundary invariants."""

class BackendDecouplingError(CompilerError):
  """Raised when backend emission violates target decoupling invariants."""

class DependencyViolationError(CompilerError):
  """Raised when optional backend runtime dependencies are unavailable."""

class UnimplementedMathError(CompilerError):
  """Raised when a mathematical primitive is unimplemented on a target backend."""

class AutodiffError(CompilerError):
  """Base boundary exception for automatic differentiation failures."""

class ShapeInferenceError(CompilerError):
  """Raised when static shape inference fails at an imperative boundary."""

class SnapshotGroundingError(CompilerError):
  """Raised when IR snapshot grounding fails at an imperative boundary."""

class TracingError(CompilerError):
  """Raised when proxy tensor graph tracing fails at an imperative boundary."""

class CompilationError(CompilerError):
  """Raised when middle-end or backend compilation fails at an imperative boundary."""

class ShapeMismatchError(CompilerError):
  """Raised when operand shapes are incompatible for an IR operation."""

class DTypePromotionError(CompilerError):
  """Raised when operand dtypes cannot be promoted to a common dtype."""

class DTypeValidationError(CompilerError, TypeError):
  """Raised when a dtype string or enum is invalid or unsupported."""

class BackendNotSupportedError(CompilerError):
  """Raised when a requested backend or capability is unsupported."""

class MissingJVPRuleError(CompilerError):
  """Raised when no forward-mode JVP rule is registered for an IR operation."""

class EvaluationError(CompilerError):
  """Raised when eager or interpreter graph evaluation fails."""

class AutodiffLinkageError(AutodiffError):
  """Raised when primal and tangent/cotangent graph nodes fail linkage."""

class SymbolicDifferentiationError(AutodiffError):
  """Raised when symbolic graph differentiation encounters an invalid subgraph."""

def to_compiler_boundary_exception(err: CompilerDomainError) -> CompilerError:
  """Project any `CompilerDomainError` variant into a typed `CompilerError` subclass.

  Args:
      err: Structured `CompilerDomainError` value.

  Returns:
      Corresponding `CompilerError` boundary exception carrying `domain_error=err`.
  """

@typing.overload
def raise_compiler_boundary(res: Err[CompilerDomainError]) -> typing.NoReturn:
  """Raise the projected `CompilerError` boundary exception for an `Err` result.

  Args:
      res: `Err` variant carrying `CompilerDomainError`.

  Returns:
      Never returns normally.

  Raises:
      CompilerError: Always raised for `Err` input.
  """

@typing.overload
def raise_compiler_boundary(res: Result[CompilerDomainError, _T]) -> _T:
  """Unwrap an `Ok` value or raise the projected `CompilerError` boundary exception.

  Args:
      res: Algebraic `Result` parameterized over `CompilerDomainError`.

  Returns:
      Unwrapped `Ok` payload of type `_T`.

  Raises:
      CompilerError: Projected boundary exception when `res` is `Err`.
  """

def describe_type_name(val: _InT) -> str:
  """Return the unqualified runtime type name of `val` without reflection hacks.

  Args:
      val: Value whose runtime type name should be formatted.

  Returns:
      Unqualified class name string.
  """

def describe_module_name(val: _InT) -> str:
  """Return the defining module name of `val`.

  Args:
      val: Value whose defining module name should be formatted.

  Returns:
      Module path string.
  """

def describe_callable_name(fn: _InT) -> str:
  """Return a deterministic human-readable name for callable or class `fn`.

  Args:
      fn: Callable or class value to describe.

  Returns:
      Deterministic callable identifier string.
  """

def require_invariant(condition: bool, subsystem: str, invariant: str, context: str = ...) -> None:
  """Assert `condition` or raise a boundary `CompilerError` wrapping `InvariantViolationFault`.

  Args:
      condition: Boolean invariant predicate expected to hold.
      subsystem: Subsystem name checking the invariant.
      invariant: Invariant identifier.
      context: Optional diagnostic context string.

  Raises:
      CompilerError: If `condition` evaluates to `False`.
  """

def require_not_none(
  val: _T | None,
  subsystem: str,
  invariant: str = ...,
  context: str = ...,
) -> _T:
  """Narrow `val` away from `None` or raise a `CompilerError` wrapping `InvariantViolationFault`.

  Args:
      val: Optional value expected to be non-`None`.
      subsystem: Subsystem name checking non-nullity.
      invariant: Invariant identifier.
      context: Optional diagnostic context string.

  Returns:
      Non-`None` value of type `_T`.

  Raises:
      CompilerError: If `val` is `None`.
  """

def require_instance(
  val: _InT,
  target_type: type[_T],
  subsystem: str,
  context: str = ...,
) -> _T:
  """Narrow `val` to `target_type` or raise a `CompilerError` wrapping `InvariantViolationFault`.

  Args:
      val: Candidate runtime value.
      target_type: Expected concrete class or runtime-checkable type.
      subsystem: Subsystem name checking type membership.
      context: Optional diagnostic context string.

  Returns:
      Narrowed instance of `target_type`.

  Raises:
      CompilerError: If `val` is not an instance of `target_type`.
  """

__all__ = [
  "COMPILER_DOMAIN_ERROR_EQ",
  "COMPILER_DOMAIN_ERROR_PRETTY",
  "ArchiveCodecFault",
  "AutodiffError",
  "AutodiffFault",
  "AutodiffLinkageError",
  "AutodiffMode",
  "BackendCapabilityFault",
  "BackendDecouplingError",
  "BackendEmitFault",
  "BackendNotSupportedError",
  "BackendOrRuntimeFault",
  "CapabilityKind",
  "CompilationError",
  "CompilerDomainError",
  "CompilerError",
  "DTypePromotionError",
  "DTypeValidationError",
  "DependencyViolationError",
  "DistributedTopologyFault",
  "EvaluationError",
  "FrontendBoundaryViolationError",
  "FrontendLiftFault",
  "FrontendOrIrFault",
  "InfraOrInvariantFault",
  "InterpreterEvalFault",
  "InvariantViolationFault",
  "IrUpstreamFault",
  "MiddleEndFault",
  "MissingJVPRuleError",
  "PassExecutionFault",
  "ShapeDTypeFault",
  "ShapeInferenceError",
  "ShapeMismatchError",
  "SnapshotGroundingError",
  "SwitcherooError",
  "SymbolicDifferentiationError",
  "TracingError",
  "UnimplementedMathError",
  "VerificationError",
  "VerificationFailureKind",
  "assert_never",
  "describe_callable_name",
  "describe_module_name",
  "describe_type_name",
  "format_compiler_domain_error",
  "load_error_templates",
  "raise_compiler_boundary",
  "require_instance",
  "require_invariant",
  "require_not_none",
  "to_compiler_boundary_exception",
]
