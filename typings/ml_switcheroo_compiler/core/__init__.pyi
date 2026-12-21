"""Strict type stubs for `ml_switcheroo_compiler.core` (v0.0.6)."""

from ml_switcheroo_compiler.core.config import (
  EagerExecutionScope as EagerExecutionScope,
)
from ml_switcheroo_compiler.core.config import (
  EagerMode as EagerMode,
)
from ml_switcheroo_compiler.core.device import (
  COMPILER_DEVICE_EQ as COMPILER_DEVICE_EQ,
)
from ml_switcheroo_compiler.core.device import (
  Device as Device,
)
from ml_switcheroo_compiler.core.device import (
  DeviceType as DeviceType,
)
from ml_switcheroo_compiler.core.dtype import (
  COMPILER_DTYPE_EQ as COMPILER_DTYPE_EQ,
)
from ml_switcheroo_compiler.core.dtype import (
  COMPILER_DTYPE_HASH as COMPILER_DTYPE_HASH,
)
from ml_switcheroo_compiler.core.dtype import (
  COMPILER_DTYPE_ORD as COMPILER_DTYPE_ORD,
)
from ml_switcheroo_compiler.core.dtype import (
  COMPILER_DTYPE_PRETTY as COMPILER_DTYPE_PRETTY,
)
from ml_switcheroo_compiler.core.dtype import (
  COMPILER_DTYPE_PYTHON_EMIT as COMPILER_DTYPE_PYTHON_EMIT,
)
from ml_switcheroo_compiler.core.dtype import (
  COMPILER_DTYPE_STR_CODEC as COMPILER_DTYPE_STR_CODEC,
)
from ml_switcheroo_compiler.core.dtype import (
  DType as DType,
)
from ml_switcheroo_compiler.core.errors import (
  COMPILER_DOMAIN_ERROR_EQ as COMPILER_DOMAIN_ERROR_EQ,
)
from ml_switcheroo_compiler.core.errors import (
  COMPILER_DOMAIN_ERROR_PRETTY as COMPILER_DOMAIN_ERROR_PRETTY,
)
from ml_switcheroo_compiler.core.errors import (
  ArchiveCodecFault as ArchiveCodecFault,
)
from ml_switcheroo_compiler.core.errors import (
  AutodiffError as AutodiffError,
)
from ml_switcheroo_compiler.core.errors import (
  AutodiffFault as AutodiffFault,
)
from ml_switcheroo_compiler.core.errors import (
  AutodiffLinkageError as AutodiffLinkageError,
)
from ml_switcheroo_compiler.core.errors import (
  AutodiffMode as AutodiffMode,
)
from ml_switcheroo_compiler.core.errors import (
  BackendCapabilityFault as BackendCapabilityFault,
)
from ml_switcheroo_compiler.core.errors import (
  BackendDecouplingError as BackendDecouplingError,
)
from ml_switcheroo_compiler.core.errors import (
  BackendEmitFault as BackendEmitFault,
)
from ml_switcheroo_compiler.core.errors import (
  BackendNotSupportedError as BackendNotSupportedError,
)
from ml_switcheroo_compiler.core.errors import (
  CapabilityKind as CapabilityKind,
)
from ml_switcheroo_compiler.core.errors import (
  CompilationError as CompilationError,
)
from ml_switcheroo_compiler.core.errors import (
  CompilerDomainError as CompilerDomainError,
)
from ml_switcheroo_compiler.core.errors import (
  CompilerError as CompilerError,
)
from ml_switcheroo_compiler.core.errors import (
  DependencyViolationError as DependencyViolationError,
)
from ml_switcheroo_compiler.core.errors import (
  DistributedTopologyFault as DistributedTopologyFault,
)
from ml_switcheroo_compiler.core.errors import (
  DTypePromotionError as DTypePromotionError,
)
from ml_switcheroo_compiler.core.errors import (
  DTypeValidationError as DTypeValidationError,
)
from ml_switcheroo_compiler.core.errors import (
  EvaluationError as EvaluationError,
)
from ml_switcheroo_compiler.core.errors import (
  FrontendBoundaryViolationError as FrontendBoundaryViolationError,
)
from ml_switcheroo_compiler.core.errors import (
  FrontendLiftFault as FrontendLiftFault,
)
from ml_switcheroo_compiler.core.errors import (
  InterpreterEvalFault as InterpreterEvalFault,
)
from ml_switcheroo_compiler.core.errors import (
  InvariantViolationFault as InvariantViolationFault,
)
from ml_switcheroo_compiler.core.errors import (
  IrUpstreamFault as IrUpstreamFault,
)
from ml_switcheroo_compiler.core.errors import (
  MissingJVPRuleError as MissingJVPRuleError,
)
from ml_switcheroo_compiler.core.errors import (
  PassExecutionFault as PassExecutionFault,
)
from ml_switcheroo_compiler.core.errors import (
  ShapeDTypeFault as ShapeDTypeFault,
)
from ml_switcheroo_compiler.core.errors import (
  ShapeInferenceError as ShapeInferenceError,
)
from ml_switcheroo_compiler.core.errors import (
  ShapeMismatchError as ShapeMismatchError,
)
from ml_switcheroo_compiler.core.errors import (
  SnapshotGroundingError as SnapshotGroundingError,
)
from ml_switcheroo_compiler.core.errors import (
  SwitcherooError as SwitcherooError,
)
from ml_switcheroo_compiler.core.errors import (
  SymbolicDifferentiationError as SymbolicDifferentiationError,
)
from ml_switcheroo_compiler.core.errors import (
  TracingError as TracingError,
)
from ml_switcheroo_compiler.core.errors import (
  UnimplementedMathError as UnimplementedMathError,
)
from ml_switcheroo_compiler.core.errors import (
  VerificationError as VerificationError,
)
from ml_switcheroo_compiler.core.errors import (
  VerificationFailureKind as VerificationFailureKind,
)
from ml_switcheroo_compiler.core.errors import (
  assert_never as assert_never,
)
from ml_switcheroo_compiler.core.errors import (
  describe_callable_name as describe_callable_name,
)
from ml_switcheroo_compiler.core.errors import (
  describe_module_name as describe_module_name,
)
from ml_switcheroo_compiler.core.errors import (
  describe_type_name as describe_type_name,
)
from ml_switcheroo_compiler.core.errors import (
  format_compiler_domain_error as format_compiler_domain_error,
)
from ml_switcheroo_compiler.core.errors import (
  raise_compiler_boundary as raise_compiler_boundary,
)
from ml_switcheroo_compiler.core.errors import (
  require_instance as require_instance,
)
from ml_switcheroo_compiler.core.errors import (
  require_invariant as require_invariant,
)
from ml_switcheroo_compiler.core.errors import (
  require_not_none as require_not_none,
)
from ml_switcheroo_compiler.core.errors import (
  to_compiler_boundary_exception as to_compiler_boundary_exception,
)
from ml_switcheroo_compiler.core.tensor import (
  Parameter as Parameter,
)
from ml_switcheroo_compiler.core.tensor import (
  RaggedTensor as RaggedTensor,
)
from ml_switcheroo_compiler.core.tensor import (
  SparseTensor as SparseTensor,
)
from ml_switcheroo_compiler.core.tensor import (
  Tensor as Tensor,
)
from ml_switcheroo_compiler.core.tensor import (
  TensorArray as TensorArray,
)
from ml_switcheroo_compiler.core.tensor import (
  TensorConfig as TensorConfig,
)
from ml_switcheroo_compiler.core.tensor import (
  Variable as Variable,
)

__all__ = [
  "COMPILER_DEVICE_EQ",
  "COMPILER_DOMAIN_ERROR_EQ",
  "COMPILER_DOMAIN_ERROR_PRETTY",
  "COMPILER_DTYPE_EQ",
  "COMPILER_DTYPE_HASH",
  "COMPILER_DTYPE_ORD",
  "COMPILER_DTYPE_PRETTY",
  "COMPILER_DTYPE_PYTHON_EMIT",
  "COMPILER_DTYPE_STR_CODEC",
  "ArchiveCodecFault",
  "AutodiffError",
  "AutodiffFault",
  "AutodiffLinkageError",
  "AutodiffMode",
  "BackendCapabilityFault",
  "BackendDecouplingError",
  "BackendEmitFault",
  "BackendNotSupportedError",
  "CapabilityKind",
  "CompilationError",
  "CompilerDomainError",
  "CompilerError",
  "DType",
  "DTypePromotionError",
  "DTypeValidationError",
  "DependencyViolationError",
  "Device",
  "DeviceType",
  "DistributedTopologyFault",
  "EagerExecutionScope",
  "EagerMode",
  "EvaluationError",
  "FrontendBoundaryViolationError",
  "FrontendLiftFault",
  "InterpreterEvalFault",
  "InvariantViolationFault",
  "IrUpstreamFault",
  "MissingJVPRuleError",
  "Parameter",
  "PassExecutionFault",
  "RaggedTensor",
  "ShapeDTypeFault",
  "ShapeInferenceError",
  "ShapeMismatchError",
  "SnapshotGroundingError",
  "SparseTensor",
  "SwitcherooError",
  "SymbolicDifferentiationError",
  "Tensor",
  "TensorArray",
  "TensorConfig",
  "TracingError",
  "UnimplementedMathError",
  "Variable",
  "VerificationError",
  "VerificationFailureKind",
  "assert_never",
  "describe_callable_name",
  "describe_module_name",
  "describe_type_name",
  "format_compiler_domain_error",
  "raise_compiler_boundary",
  "require_instance",
  "require_invariant",
  "require_not_none",
  "to_compiler_boundary_exception",
]
