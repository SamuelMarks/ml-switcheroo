"""Strict type stubs for `ml_switcheroo_compiler.contracts.backend_algebra` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.backends.algebra_linalg_nn import (
  CollectivesDictionary,
  NeuralNetKernelDictionary,
  SpectralLinalgDictionary,
)
from ml_switcheroo_compiler.backends.algebra_math import (
  BufferInteropDictionary,
  ComparisonAndLogicDictionary,
  DTypeBijectionDictionary,
  ExtendedMathDictionary,
)
from ml_switcheroo_compiler.backends.algebra_shape import ShapeAndIndexingDictionary
from ml_switcheroo_compiler.backends.op_adt import CanonicalOp, OpEvalDictionaries
from ml_switcheroo_compiler.backends.typeclasses import (
  AOTCompilerTypeclass,
  CodeEmitterTypeclass,
  CoreEagerTypeclass,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import SpatialLayout
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Eq, NonEmpty, Result, Validation

TensorT = typing.TypeVar("TensorT")
DTypeT = typing.TypeVar("DTypeT")
DeviceT = typing.TypeVar("DeviceT")

@dataclasses.dataclass(frozen=True)
class BackendAlgebraBundle(typing.Generic[TensorT, DTypeT, DeviceT]):
  """Complete Haskell-inspired algebraic dictionary bundle for a compiler backend target.

  Attributes:
      backend_name: Canonical backend identifier.
      spatial_layout: Default spatial layout (`SpatialLayout.NCHW` or `SpatialLayout.NHWC`).
      core: Mandatory `CoreEagerTypeclass[TensorT]` dictionary.
      buffer: Optional host/device buffer interop dictionary.
      dtypes: Optional `DType <-> DTypeT` bijection dictionary.
      comparison: Optional comparison and boolean logic dictionary.
      math_ext: Optional extended transcendental/special math dictionary.
      shape_idx: Optional shape manipulation and indexing dictionary.
      nn: Optional neural network activation/softmax kernel dictionary.
      linalg_spectral: Optional spectral/decomposition linear algebra dictionary.
      collectives: Optional SPMD collective communication dictionary.
      code_emitter: Optional target source/artifact `CodeEmitterTypeclass` witness.
      aot_compiler: Optional ahead-of-time `AOTCompilerTypeclass` witness.
  """

  backend_name: str
  spatial_layout: SpatialLayout
  core: CoreEagerTypeclass[TensorT]
  buffer: BufferInteropDictionary[TensorT, DTypeT, DeviceT] | None = ...
  dtypes: DTypeBijectionDictionary[DTypeT] | None = ...
  comparison: ComparisonAndLogicDictionary[TensorT] | None = ...
  math_ext: ExtendedMathDictionary[TensorT] | None = ...
  shape_idx: ShapeAndIndexingDictionary[TensorT] | None = ...
  nn: NeuralNetKernelDictionary[TensorT] | None = ...
  linalg_spectral: SpectralLinalgDictionary[TensorT] | None = ...
  collectives: CollectivesDictionary[TensorT] | None = ...
  code_emitter: CodeEmitterTypeclass | None = ...
  aot_compiler: AOTCompilerTypeclass | None = ...

  def to_op_eval_dictionaries(self) -> OpEvalDictionaries[TensorT]:
    """Project this bundle's eager dictionaries into an `OpEvalDictionaries[TensorT]` record.

    Returns:
        `OpEvalDictionaries[TensorT]` suitable for `evaluate_canonical_op`.
    """

  def evaluate_op(
    self,
    op: CanonicalOp,
    inputs: Sequence[TensorT],
  ) -> Result[CompilerDomainError, TensorT]:
    """Evaluate closed algebraic `CanonicalOp` over `inputs` using this backend's dictionaries.

    Args:
        op: Closed `CanonicalOp` variant to execute.
        inputs: Ordered operand tensors of type `TensorT`.

    Returns:
        `Ok(TensorT)` output tensor or `Err(CompilerDomainError)`.
    """

def verify_backend_algebra_bundle(
  bundle: BackendAlgebraBundle[TensorT, DTypeT, DeviceT],
  approx_eq: Eq[TensorT],
) -> Validation[NonEmpty[CompilerDomainError], BackendAlgebraBundle[TensorT, DTypeT, DeviceT]]:
  """Verify core and optional domain algebraic laws across all populated dictionaries in `bundle`.

  Args:
      bundle: Candidate `BackendAlgebraBundle` under verification.
      approx_eq: Approximate tensor equality witness `Eq[TensorT]`.

  Returns:
      `Valid(bundle)` when all algebraic laws hold, else `Invalid(NonEmpty[CompilerDomainError])`.
  """

__all__ = [
  "BackendAlgebraBundle",
  "verify_backend_algebra_bundle",
]
