"""Strict type stubs for `ml_switcheroo_compiler.contracts.frontend_dialect` (v0.0.4)."""

import dataclasses
import enum
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_compiler.contracts.iso import CheckedIso
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_ir import Codec, Eq, NonEmpty, Result, Validation

FTensorT = typing.TypeVar("FTensorT")
FDTypeT = typing.TypeVar("FDTypeT")
FDeviceT = typing.TypeVar("FDeviceT")
FModuleT = typing.TypeVar("FModuleT")
FRNGT = typing.TypeVar("FRNGT")

TensorTree: typing.TypeAlias = Tensor | Sequence["TensorTree"] | Mapping[str, "TensorTree"]
PureForwardFn: typing.TypeAlias = Callable[
  [TensorTree, TensorTree, tuple[Tensor, ...]],
  Result[CompilerDomainError, tuple[TensorTree, TensorTree]],
]

class SpatialLayout(str, enum.Enum):
  """Canonical spatial tensor channel layout convention for a frontend/backend dialect."""

  NCHW = "NCHW"
  NHWC = "NHWC"

class StateParadigm(str, enum.Enum):
  """Module parameter and mutable buffer management paradigm of a frontend dialect."""

  PURE_PYTREE = "pure_pytree"
  TREE_MODULE = "tree_module"
  STATEFUL_OOP = "stateful_oop"

@dataclasses.dataclass(frozen=True)
class FunctionalizedModule(typing.Generic[FModuleT]):
  """Pure functionalized representation of a stateful or PyTree dialect module `FModuleT`.

  Attributes:
      trainable_params: Nested `TensorTree` of trainable module parameters.
      non_trainable_buffers: Nested `TensorTree` of non-trainable module buffers/state.
      pure_forward: Pure stateless forward function `(params, buffers, inputs) -> Result[..., (outputs, updated_buffers)]`.
      reconstruct: Module reconstruction arrow `(params, buffers) -> Result[CompilerDomainError, FModuleT]`.
  """

  trainable_params: TensorTree
  non_trainable_buffers: TensorTree
  pure_forward: PureForwardFn
  reconstruct: Callable[[TensorTree, TensorTree], Result[CompilerDomainError, FModuleT]]

@dataclasses.dataclass(frozen=True)
class RNGDisciplineWitness(typing.Generic[FRNGT]):
  """Explicit functional PRNG key splitting and canonical seed bijection witness for `FRNGT`.

  Attributes:
      split_key: Pure key splitter `(key, num) -> Result[CompilerDomainError, tuple[FRNGT, ...]]`.
      to_canonical_seed: Encoder mapping dialect PRNG key `FRNGT` into canonical seed `Tensor`.
      from_canonical_seed: Decoder reconstructing dialect PRNG key `FRNGT` from canonical seed `Tensor`.
  """

  split_key: Callable[[FRNGT, int], Result[CompilerDomainError, tuple[FRNGT, ...]]]
  to_canonical_seed: Callable[[FRNGT], Result[CompilerDomainError, Tensor]]
  from_canonical_seed: Callable[[Tensor], Result[CompilerDomainError, FRNGT]]

@dataclasses.dataclass(frozen=True)
class FrontendDialectContract(typing.Generic[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]):
  """Complete algebraic contract characterizing an executable ML frontend dialect.

  Attributes:
      dialect_name: Canonical dialect identifier (e.g. `"torch"`, `"jax"`, `"mlx"`).
      spatial_layout: Default convolution spatial layout (`SpatialLayout.NCHW` or `SpatialLayout.NHWC`).
      state_paradigm: Module state management paradigm (`StateParadigm`).
      tensor_iso: Bidirectional isomorphism `CheckedIso[FTensorT, Tensor]`.
      dtype_codec: Lawful `Codec[DType, FDTypeT]` between compiler `DType` and dialect `FDTypeT`.
      device_codec: Lawful `Codec[Device, FDeviceT]` between compiler `Device` and dialect `FDeviceT`.
      functionalize_module: Module functionalization witness into `FunctionalizedModule[FModuleT]`.
      rng_discipline: Explicit PRNG discipline witness `RNGDisciplineWitness[FRNGT]`.
  """

  dialect_name: str
  spatial_layout: SpatialLayout
  state_paradigm: StateParadigm
  tensor_iso: CheckedIso[FTensorT, Tensor]
  dtype_codec: Codec[DType, FDTypeT]
  device_codec: Codec[Device, FDeviceT]
  functionalize_module: Callable[[FModuleT], Result[CompilerDomainError, FunctionalizedModule[FModuleT]]]
  rng_discipline: RNGDisciplineWitness[FRNGT]

@dataclasses.dataclass(frozen=True)
class DialectEqualityWitnesses(typing.Generic[FTensorT, FDTypeT, FDeviceT, FRNGT]):
  """Explicit `Eq` witnesses used to verify `FrontendDialectContract` algebraic laws.

  Attributes:
      frontend_tensor_eq: Equality witness over dialect tensors `FTensorT`.
      compiler_tensor_eq: Equality witness over canonical compiler `Tensor`s.
      dtype_eq: Equality witness over dialect dtypes `FDTypeT`.
      device_eq: Equality witness over dialect devices `FDeviceT`.
      rng_eq: Equality witness over dialect PRNG keys `FRNGT`.
  """

  frontend_tensor_eq: Eq[FTensorT]
  compiler_tensor_eq: Eq[Tensor]
  dtype_eq: Eq[FDTypeT]
  device_eq: Eq[FDeviceT]
  rng_eq: Eq[FRNGT]

@dataclasses.dataclass(frozen=True)
class DialectLawSamples(typing.Generic[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT]):
  """Sample inhabitants for verifying `FrontendDialectContract` roundtrip and functionalization laws.

  Attributes:
      frontend_tensors: Sample native dialect tensors.
      compiler_tensors: Sample canonical compiler tensors.
      frontend_dtypes: Sample native dialect dtypes.
      compiler_dtypes: Sample canonical compiler `DType`s.
      frontend_devices: Sample native dialect devices.
      compiler_devices: Sample canonical compiler `Device`s.
      sample_modules: Sample native dialect modules.
      sample_inputs: Sample canonical input tensors for `pure_forward`.
      sample_rngs: Sample native dialect PRNG keys.
  """

  frontend_tensors: tuple[FTensorT, ...]
  compiler_tensors: tuple[Tensor, ...]
  frontend_dtypes: tuple[FDTypeT, ...]
  compiler_dtypes: tuple[DType, ...]
  frontend_devices: tuple[FDeviceT, ...]
  compiler_devices: tuple[Device, ...]
  sample_modules: tuple[FModuleT, ...]
  sample_inputs: tuple[Tensor, ...]
  sample_rngs: tuple[FRNGT, ...]

def tensor_tree_leaves(tree: TensorTree) -> tuple[Tensor, ...]:
  """Flatten all leaf `Tensor`s of `tree` in deterministic depth-first order.

  Args:
      tree: Nested `TensorTree` structure.

  Returns:
      Tuple of leaf `Tensor` values.
  """

def tensor_tree_map(fn: Callable[[Tensor], Tensor], tree: TensorTree) -> TensorTree:
  """Map `fn` over every leaf `Tensor` of `tree` preserving container structure.

  Args:
      fn: Pure `Tensor -> Tensor` transformation.
      tree: Nested `TensorTree` structure.

  Returns:
      Structure-preserving mapped `TensorTree`.
  """

def verify_frontend_dialect_laws(
  contract: FrontendDialectContract[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT],
  witnesses: DialectEqualityWitnesses[FTensorT, FDTypeT, FDeviceT, FRNGT],
  samples: DialectLawSamples[FTensorT, FDTypeT, FDeviceT, FModuleT, FRNGT],
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify tensor iso, dtype/device codec, RNG discipline, and module functionalization laws.

  Args:
      contract: `FrontendDialectContract` under test.
      witnesses: Equality witnesses for dialect and canonical types.
      samples: Sample inhabitants across tensors, dtypes, devices, modules, and RNG keys.

  Returns:
      `Valid(None)` if all dialect laws hold, else `Invalid(NonEmpty[CompilerDomainError])`.
  """

__all__ = [
  "DialectEqualityWitnesses",
  "DialectLawSamples",
  "FrontendDialectContract",
  "FunctionalizedModule",
  "PureForwardFn",
  "RNGDisciplineWitness",
  "SpatialLayout",
  "StateParadigm",
  "TensorTree",
  "tensor_tree_leaves",
  "tensor_tree_map",
  "verify_frontend_dialect_laws",
]
