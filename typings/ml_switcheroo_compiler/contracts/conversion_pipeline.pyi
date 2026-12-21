"""Strict type stubs for `ml_switcheroo_compiler.contracts.conversion_pipeline` (v0.0.6)."""

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_compiler.backends.typeclasses import CodeEmitterTypeclass
from ml_switcheroo_compiler.contracts.frontend_dialect import FrontendDialectContract, TensorTree
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import (
  AcyclicSortedPhase,
  Eq,
  FullyVerifiedPhase,
  NonEmpty,
  ProvenGraph,
  Result,
  TensorSpec,
  Validation,
)

SrcTensorT = typing.TypeVar("SrcTensorT")
SrcDTypeT = typing.TypeVar("SrcDTypeT")
SrcDeviceT = typing.TypeVar("SrcDeviceT")
SrcModuleT = typing.TypeVar("SrcModuleT")
SrcRNGT = typing.TypeVar("SrcRNGT")
DstTensorT = typing.TypeVar("DstTensorT")
DstDTypeT = typing.TypeVar("DstDTypeT")
DstDeviceT = typing.TypeVar("DstDeviceT")
DstModuleT = typing.TypeVar("DstModuleT")
DstRNGT = typing.TypeVar("DstRNGT")

@dataclasses.dataclass(frozen=True)
class DialectConversionOutput(typing.Generic[DstModuleT]):
  """Certified result of converting a module and parameters between two `FrontendDialectContract`s.

  Attributes:
      source_dialect: Source dialect identifier.
      target_dialect: Target dialect identifier.
      target_module: Reconstructed target dialect module `DstModuleT`.
      layout_transposed: Whether 4D spatial convolution weights were transposed (`NCHW <-> NHWC`).
      proven_graph: Optional `ProvenGraph[AcyclicSortedPhase]` accompanying the conversion.
      emitted_source: Optional emitted target source code string.
  """

  source_dialect: str
  target_dialect: str
  target_module: DstModuleT
  layout_transposed: bool
  proven_graph: ProvenGraph[AcyclicSortedPhase] | None = ...
  emitted_source: str | None = ...

def convert_tensor_between_dialects(
  src_contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
  dst_contract: FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT],
  src_tensor: SrcTensorT,
  adapt_spatial_layout: bool = ...,
) -> Result[CompilerDomainError, DstTensorT]:
  """Convert `src_tensor` from `src_contract` to `dst_contract` via composed `tensor_iso` bijections.

  Args:
      src_contract: Source `FrontendDialectContract`.
      dst_contract: Destination `FrontendDialectContract`.
      src_tensor: Native source dialect tensor `SrcTensorT`.
      adapt_spatial_layout: Whether to transpose 4D tensors when `NCHW` and `NHWC` differ.

  Returns:
      `Ok(DstTensorT)` converted target tensor or `Err(CompilerDomainError)`.
  """

def convert_between_dialects(
  src_contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
  dst_contract: FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT],
  src_module: SrcModuleT,
  dst_reconstruct: Callable[[TensorTree, TensorTree], Result[CompilerDomainError, DstModuleT]],
  adapt_spatial_weights: bool = ...,
  proven_graph: ProvenGraph[AcyclicSortedPhase] | None = ...,
  code_emitter: CodeEmitterTypeclass | None = ...,
) -> Result[CompilerDomainError, DialectConversionOutput[DstModuleT]]:
  """Functionalize `src_module`, adapt spatial parameter layouts, and reconstruct `DstModuleT`.

  Args:
      src_contract: Source `FrontendDialectContract`.
      dst_contract: Target `FrontendDialectContract`.
      src_module: Source dialect module `SrcModuleT`.
      dst_reconstruct: Target module builder `(trainable_params, buffers) -> Result[..., DstModuleT]`.
      adapt_spatial_weights: Whether to transpose 4D convolution kernel weights across `NCHW <-> NHWC`.
      proven_graph: Optional proven IR graph to attach to `DialectConversionOutput`.
      code_emitter: Optional `CodeEmitterTypeclass` used to emit target source code.

  Returns:
      `Ok(DialectConversionOutput[DstModuleT])` or `Err(CompilerDomainError)`.
  """

def verify_dialect_conversion_commutativity(
  src_contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
  dst_contract: FrontendDialectContract[DstTensorT, DstDTypeT, DstDeviceT, DstModuleT, DstRNGT],
  src_module: SrcModuleT,
  dst_reconstruct: Callable[[TensorTree, TensorTree], Result[CompilerDomainError, DstModuleT]],
  sample_inputs: Sequence[Tensor],
  tensor_eq: Eq[Tensor],
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify forward evaluation commutativity between `src_module` and converted `DstModuleT`.

  Args:
      src_contract: Source `FrontendDialectContract`.
      dst_contract: Target `FrontendDialectContract`.
      src_module: Source module under test.
      dst_reconstruct: Target module reconstruction arrow.
      sample_inputs: Canonical input `Tensor` tuple passed to both functionalized forwards.
      tensor_eq: Approximate/exact `Eq[Tensor]` witness comparing outputs.

  Returns:
      `Valid(None)` when forward outputs commute, else `Invalid(NonEmpty[CompilerDomainError])`.
  """

def trace_functionalized_module_to_proven_graph(
  contract: FrontendDialectContract[SrcTensorT, SrcDTypeT, SrcDeviceT, SrcModuleT, SrcRNGT],
  module: SrcModuleT,
  input_specs: Sequence[TensorSpec],
  name: str = ...,
) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
  """Trace a functionalized frontend module into a `ProvenGraph[FullyVerifiedPhase]`.

  Args:
      contract: Frontend dialect contract owning `module`.
      module: Stateful or functional frontend module instance.
      input_specs: Ordered input tensor specifications for `pure_forward`.
      name: Name assigned to the traced `LogicalGraph`.

  Returns:
      `Ok(ProvenGraph[FullyVerifiedPhase])` or `Err(CompilerDomainError)`.
  """

__all__ = [
  "DialectConversionOutput",
  "convert_between_dialects",
  "convert_tensor_between_dialects",
  "trace_functionalized_module_to_proven_graph",
  "verify_dialect_conversion_commutativity",
]
