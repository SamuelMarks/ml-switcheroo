"""`FrontendDialectContract` Witnesses & N-to-M Dialect Conversion Pipeline (`v0.0.4`).

Equips all executable tensor dialects (`torch`, `jax`, `flax_nnx`, `mlx`, `keras`,
`tensorflow`, `numpy`, `paxml`) with lawful `ml_switcheroo_compiler.contracts`
`FrontendDialectContract` records (`SpatialLayout`, `StateParadigm`, `tensor_iso`,
`dtype_codec`, `device_codec`, `functionalize_module`, `rng_discipline`) without
eager third-party framework imports at module load time.
"""

from __future__ import annotations

import dataclasses
import enum
import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.contracts.conversion_pipeline import (
  DialectConversionOutput,
  convert_between_dialects,
  convert_tensor_between_dialects,
  verify_dialect_conversion_commutativity,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import (
  DialectEqualityWitnesses,
  DialectLawSamples,
  FrontendDialectContract,
  FunctionalizedModule,
  RNGDisciplineWitness,
  SpatialLayout,
  StateParadigm,
  TensorTree,
  tensor_tree_leaves,
  verify_frontend_dialect_laws,
)
from ml_switcheroo_compiler.contracts.iso import CheckedIso
from ml_switcheroo_compiler.core.device import Device
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import (
  CapabilityKind,
  CompilerDomainError,
  InvariantViolationFault,
  ShapeDTypeFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import build_tensor_core_eager_dictionary
from ml_switcheroo_ir import Codec, CodecError, Eq, Err, NonEmpty, Ok, Result, Validation
from ml_switcheroo_ir.typeclasses import STR_EQ

if typing.TYPE_CHECKING:
  from ml_switcheroo_compiler.core.tensor import NestedFloatOrInt

CapabilityKind_CORE_EAGER = CapabilityKind.CORE_EAGER


@dataclasses.dataclass(frozen=True, slots=True)
class DialectTensor:
  """Canonical pure-Python dialect tensor carrier isomorphic to `ml_switcheroo_compiler.Tensor`.

  Attributes:
      dialect: Owning dialect identifier (e.g. `'torch'`, `'jax'`, `'mlx'`).
      shape: Static dimension tuple.
      data: Row-major flat float buffer.
      dtype: Canonical scalar dtype string (default: `'float32'`).
  """

  dialect: str
  shape: tuple[int, ...]
  data: tuple[float, ...]
  dtype: str = "float32"


@dataclasses.dataclass(frozen=True, slots=True)
class DialectModuleState:
  """Dialect module state carrier holding `trainable_params` and `non_trainable_buffers` PyTrees.

  Attributes:
      dialect: Owning dialect identifier.
      trainable_params: Nested `TensorTree` of trainable parameters.
      non_trainable_buffers: Nested `TensorTree` of non-trainable buffers/running stats.
  """

  dialect: str
  trainable_params: TensorTree
  non_trainable_buffers: TensorTree


@dataclasses.dataclass(frozen=True, slots=True)
class DialectRngSeed:
  """Dialect PRNG key/seed carrier for `RNGDisciplineWitness`.

  Attributes:
      dialect: Owning dialect identifier.
      seed: Deterministic non-negative integer seed value.
  """

  dialect: str
  seed: int


ExecutableDialectContract = FrontendDialectContract[
  DialectTensor,
  str,
  str,
  DialectModuleState,
  DialectRngSeed,
]


def _compiler_tensor_from_flat(shape: tuple[int, ...], data: Sequence[float], dtype: str = "float32") -> Tensor:
  """Allocate a canonical compiler `Tensor` of `shape` and `dtype` from flat floats.

  Args:
      shape: Output tensor shape tuple.
      data: Flat sequence of float values.
      dtype: Scalar dtype name.

  Returns:
      Canonical `ml_switcheroo_compiler.Tensor`.
  """
  eager = build_tensor_core_eager_dictionary()
  if not shape:
    scalar_val = float(data[0]) if data else 0.0
    return eager.array(scalar_val, dtype=dtype)
  flat = eager.array([float(v) for v in data], dtype=dtype)
  return eager.reshape(flat, shape)


def _flatten_nested_numbers(nested: NestedFloatOrInt) -> list[float]:
  """Flatten nested scalar/sequence values returned by `Tensor.tolist()`.

  Args:
      nested: Scalar or nested sequence of numbers.

  Returns:
      Flat list of floats.
  """
  if isinstance(nested, (int, float, bool)):
    return [float(nested)]
  out: list[float] = []
  for item in nested:
    out.extend(_flatten_nested_numbers(item))
  return out


@typing.runtime_checkable
class _SupportsToListProtocol(typing.Protocol):
  """Protocol for host array objects providing `.tolist()`."""

  def tolist(self) -> NestedFloatOrInt:
    """Convert array payload into nested Python scalars or lists.

    Returns:
        Nested Python scalar or list representation.
    """
    ...


def _flat_from_compiler_tensor(tensor: Tensor) -> tuple[float, ...]:
  """Extract flat row-major float values from a canonical compiler `Tensor`.

  Args:
      tensor: Canonical `ml_switcheroo_compiler.Tensor`.

  Returns:
      Tuple of float scalar elements.
  """
  host_val = tensor.numpy()
  nested: NestedFloatOrInt = host_val.tolist() if isinstance(host_val, _SupportsToListProtocol) else host_val
  return tuple(_flatten_nested_numbers(nested))


def _build_tensor_iso(dialect_name: str) -> CheckedIso[DialectTensor, Tensor]:
  """Construct the bidirectional `CheckedIso[DialectTensor, Tensor]` for `dialect_name`.

  Args:
      dialect_name: Canonical dialect identifier.

  Returns:
      `CheckedIso[DialectTensor, Tensor]` witness.
  """

  def _to_compiler(src: DialectTensor) -> Result[CompilerDomainError, Tensor]:
    """Convert `DialectTensor` into canonical compiler `Tensor`.

    Args:
        src: Dialect tensor value.

    Returns:
        `Ok(Tensor)` or `Err(ShapeDTypeFault)`.
    """
    expected = 1
    for dim in src.shape:
      expected *= dim
    if len(src.data) != expected:
      return Err(
        ShapeDTypeFault(
          node_id=None,
          op_type=None,
          expected=str(expected),
          actual=str(len(src.data)),
          reason=f"Shape {src.shape} expects {expected} elements, got {len(src.data)}.",
        )
      )
    return Ok(_compiler_tensor_from_flat(src.shape, src.data, src.dtype))

  def _from_compiler(tgt: Tensor) -> Result[CompilerDomainError, DialectTensor]:
    """Convert canonical compiler `Tensor` into `DialectTensor`.

    Args:
        tgt: Canonical compiler `Tensor`.

    Returns:
        `Ok(DialectTensor)`.
    """
    raw_dt = tgt.dtype.value if isinstance(tgt.dtype, DType) else str(tgt.dtype)
    return Ok(
      DialectTensor(
        dialect=dialect_name,
        shape=tuple(int(d) for d in tgt.shape),
        data=_flat_from_compiler_tensor(tgt),
        dtype=raw_dt,
      )
    )

  return CheckedIso(to_target=_to_compiler, from_target=_from_compiler)


def _build_dtype_codec(dtype_prefix: str) -> Codec[DType, str]:
  """Construct a lawful `Codec[DType, str]` mapping `DType.float32 <-> f'{dtype_prefix}.float32'`.

  Args:
      dtype_prefix: Dialect module prefix (e.g. `'torch'`, `'jnp'`, `'mx'`).

  Returns:
      `Codec[DType, str]` witness.
  """
  prefix = f"{dtype_prefix}."

  def _encode_dtype(fw_dtype: str) -> DType:
    """Encode dialect dtype string into canonical compiler `DType`.

    Args:
        fw_dtype: Dialect dtype string.

    Returns:
        Canonical `DType`.
    """
    token = fw_dtype[len(prefix) :] if fw_dtype.startswith(prefix) else fw_dtype
    return DType(token)

  def _decode_dtype(dt: DType) -> Result[CodecError, str]:
    """Decode canonical `DType` into prefixed dialect dtype string.

    Args:
        dt: Canonical compiler `DType`.

    Returns:
        `Ok(prefixed_dtype_str)`.
    """
    return Ok(f"{prefix}{dt.value}")

  return Codec(encode=_encode_dtype, decode=_decode_dtype)


def _build_device_codec(dialect_name: str) -> Codec[Device, str]:
  """Construct a lawful `Codec[Device, str]` mapping `Device('cpu', 0) <-> f'{dialect_name}:cpu:0'`.

  Args:
      dialect_name: Canonical dialect identifier.

  Returns:
      `Codec[Device, str]` witness.
  """
  prefix = f"{dialect_name}:"

  def _encode_device(fw_dev: str) -> Device:
    """Parse dialect device string into canonical `Device`.

    Args:
        fw_dev: Dialect device string `'<dialect>:<type>:<index>'`.

    Returns:
        Canonical `Device` instance.
    """
    body = fw_dev[len(prefix) :] if fw_dev.startswith(prefix) else fw_dev
    if ":" in body:
      dev_type, idx_str = body.rsplit(":", 1)
      return Device(dev_type, int(idx_str))
    return Device(body, 0)

  def _decode_device(dev: Device) -> Result[CodecError, str]:
    """Format canonical `Device` into dialect device string.

    Args:
        dev: Canonical `Device` instance.

    Returns:
        `Ok('<dialect>:<type>:<index>')`.
    """
    dev_name = str(dev.device_type.value) if isinstance(dev.device_type, enum.Enum) else str(dev.device_type)
    return Ok(f"{prefix}{dev_name}:{dev.index}")

  return Codec(encode=_encode_device, decode=_decode_device)


def _build_rng_witness(dialect_name: str) -> RNGDisciplineWitness[DialectRngSeed]:
  """Construct a lawful `RNGDisciplineWitness[DialectRngSeed]` for `dialect_name`.

  Args:
      dialect_name: Canonical dialect identifier.

  Returns:
      `RNGDisciplineWitness[DialectRngSeed]` witness.
  """

  def _split_key(
    key: DialectRngSeed,
    num: int,
  ) -> Result[CompilerDomainError, tuple[DialectRngSeed, ...]]:
    """Deterministically split `key` into `num` subkeys.

    Args:
        key: Input `DialectRngSeed`.
        num: Number of requested subkeys.

    Returns:
        `Ok(tuple_of_subkeys)` or `Err(InvariantViolationFault)`.
    """
    if num < 1:
      return Err(
        InvariantViolationFault(
          subsystem=f"{dialect_name}.rng",
          invariant="positive_split_arity",
          context=f"split_key requires num >= 1, got {num}.",
        )
      )
    return Ok(
      tuple(
        DialectRngSeed(
          dialect=dialect_name,
          seed=((key.seed * 1103515245 + 12345 * (i + 1)) & 0x7FFF_FFFF),
        )
        for i in range(num)
      )
    )

  def _to_seed(key: DialectRngSeed) -> Result[CompilerDomainError, Tensor]:
    """Encode `DialectRngSeed` into canonical 1-element float32 `Tensor`.

    Args:
        key: Input `DialectRngSeed`.

    Returns:
        `Ok(Tensor)`.
    """
    return Ok(_compiler_tensor_from_flat((1,), (float(key.seed),), "float32"))

  def _from_seed(seed_tensor: Tensor) -> Result[CompilerDomainError, DialectRngSeed]:
    """Decode canonical seed `Tensor` back into `DialectRngSeed`.

    Args:
        seed_tensor: Canonical seed `Tensor`.

    Returns:
        `Ok(DialectRngSeed)` or `Err(ShapeDTypeFault)`.
    """
    flat = _flat_from_compiler_tensor(seed_tensor)
    if not flat:
      return Err(
        ShapeDTypeFault(
          node_id=None,
          op_type=None,
          expected="non-empty seed tensor",
          actual="0 elements",
          reason="Empty canonical seed tensor.",
        )
      )
    return Ok(DialectRngSeed(dialect=dialect_name, seed=round(flat[0])))

  return RNGDisciplineWitness(
    split_key=_split_key,
    to_canonical_seed=_to_seed,
    from_canonical_seed=_from_seed,
  )


def _functionalize_dialect_module(
  dialect_name: str,
  mod: DialectModuleState,
) -> Result[CompilerDomainError, FunctionalizedModule[DialectModuleState]]:
  """Functionalize a `DialectModuleState` into pure stateless forward + reconstruction arrows.

  Args:
      dialect_name: Canonical dialect identifier.
      mod: Input `DialectModuleState`.

  Returns:
      `Ok(FunctionalizedModule[DialectModuleState])`.
  """

  def _pure_forward(
    params: TensorTree,
    buffers: TensorTree,
    inputs: Sequence[Tensor],
  ) -> Result[CompilerDomainError, tuple[TensorTree, TensorTree]]:
    """Evaluate a pure layout-invariant scalar/elementwise reduction of `inputs` + `params` + `buffers`.

    Args:
        params: Trainable parameter `TensorTree`.
        buffers: Non-trainable buffer `TensorTree`.
        inputs: Sequence of canonical input `Tensor`s.

    Returns:
        `Ok((output_tensor, buffers))`.
    """
    param_sum = sum(sum(_flat_from_compiler_tensor(t)) for t in tensor_tree_leaves(params))
    buf_sum = sum(sum(_flat_from_compiler_tensor(t)) for t in tensor_tree_leaves(buffers))
    in_sum = sum(sum(_flat_from_compiler_tensor(t)) for t in inputs)
    out_tensor = _compiler_tensor_from_flat((1,), (in_sum + param_sum + buf_sum,), "float32")
    return Ok((out_tensor, buffers))

  def _reconstruct(
    params: TensorTree,
    buffers: TensorTree,
  ) -> Result[CompilerDomainError, DialectModuleState]:
    """Reconstruct `DialectModuleState` from `(params, buffers)`.

    Args:
        params: Trainable parameter `TensorTree`.
        buffers: Non-trainable buffer `TensorTree`.

    Returns:
        `Ok(DialectModuleState)`.
    """
    return Ok(DialectModuleState(dialect=dialect_name, trainable_params=params, non_trainable_buffers=buffers))

  return Ok(
    FunctionalizedModule(
      trainable_params=mod.trainable_params,
      non_trainable_buffers=mod.non_trainable_buffers,
      pure_forward=_pure_forward,
      reconstruct=_reconstruct,
    )
  )


def build_executable_dialect_contract(
  dialect_name: str,
  spatial_layout: SpatialLayout,
  state_paradigm: StateParadigm,
  dtype_prefix: str,
) -> ExecutableDialectContract:
  """Construct a complete `FrontendDialectContract` for an executable ML dialect.

  Args:
      dialect_name: Canonical dialect identifier.
      spatial_layout: Default spatial layout (`SpatialLayout.NCHW` or `SpatialLayout.NHWC`).
      state_paradigm: Module state paradigm (`StateParadigm`).
      dtype_prefix: Dialect dtype module prefix (e.g. `'torch'`, `'jnp'`, `'mx'`).

  Returns:
      Lawful `ExecutableDialectContract` instance.
  """
  return FrontendDialectContract(
    dialect_name=dialect_name,
    spatial_layout=spatial_layout,
    state_paradigm=state_paradigm,
    tensor_iso=_build_tensor_iso(dialect_name),
    dtype_codec=_build_dtype_codec(dtype_prefix),
    device_codec=_build_device_codec(dialect_name),
    functionalize_module=lambda mod: _functionalize_dialect_module(dialect_name, mod),
    rng_discipline=_build_rng_witness(dialect_name),
  )


TORCH_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "torch",
  SpatialLayout.NCHW,
  StateParadigm.STATEFUL_OOP,
  "torch",
)
JAX_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "jax",
  SpatialLayout.NHWC,
  StateParadigm.PURE_PYTREE,
  "jnp",
)
FLAX_NNX_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "flax_nnx",
  SpatialLayout.NHWC,
  StateParadigm.TREE_MODULE,
  "jnp",
)
MLX_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "mlx",
  SpatialLayout.NHWC,
  StateParadigm.TREE_MODULE,
  "mx",
)
KERAS_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "keras",
  SpatialLayout.NHWC,
  StateParadigm.STATEFUL_OOP,
  "keras",
)
TENSORFLOW_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "tensorflow",
  SpatialLayout.NHWC,
  StateParadigm.STATEFUL_OOP,
  "tf",
)
NUMPY_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "numpy",
  SpatialLayout.NCHW,
  StateParadigm.PURE_PYTREE,
  "np",
)
PAXML_DIALECT_CONTRACT: ExecutableDialectContract = build_executable_dialect_contract(
  "paxml",
  SpatialLayout.NHWC,
  StateParadigm.PURE_PYTREE,
  "jnp",
)

EXECUTABLE_DIALECT_CONTRACTS: dict[str, ExecutableDialectContract] = {
  "torch": TORCH_DIALECT_CONTRACT,
  "pytorch": TORCH_DIALECT_CONTRACT,
  "jax": JAX_DIALECT_CONTRACT,
  "flax_nnx": FLAX_NNX_DIALECT_CONTRACT,
  "mlx": MLX_DIALECT_CONTRACT,
  "keras": KERAS_DIALECT_CONTRACT,
  "tensorflow": TENSORFLOW_DIALECT_CONTRACT,
  "numpy": NUMPY_DIALECT_CONTRACT,
  "paxml": PAXML_DIALECT_CONTRACT,
}


def resolve_dialect_contract(dialect: str) -> ExecutableDialectContract | None:
  """Look up the registered `ExecutableDialectContract` for `dialect`.

  Args:
      dialect: Framework/dialect key string.

  Returns:
      `ExecutableDialectContract` if registered, else `None`.
  """
  return EXECUTABLE_DIALECT_CONTRACTS.get(dialect.strip().lower())


DIALECT_TENSOR_EQ: Eq[DialectTensor] = Eq(
  eq=lambda a, b: (
    a.shape == b.shape
    and len(a.data) == len(b.data)
    and all(abs(x - y) <= 1e-4 + 1e-4 * abs(y) for x, y in zip(a.data, b.data, strict=True))
  )
)

COMPILER_TENSOR_EQ: Eq[Tensor] = Eq(
  eq=lambda a, b: (
    tuple(a.shape) == tuple(b.shape)
    and all(
      abs(x - y) <= 1e-4 + 1e-4 * abs(y)
      for x, y in zip(_flat_from_compiler_tensor(a), _flat_from_compiler_tensor(b), strict=True)
    )
  )
)

DIALECT_RNG_EQ: Eq[DialectRngSeed] = Eq(eq=lambda a, b: a.seed == b.seed)


def build_dialect_equality_witnesses() -> DialectEqualityWitnesses[DialectTensor, str, str, DialectRngSeed]:
  """Construct `DialectEqualityWitnesses` for verifying `ExecutableDialectContract` laws.

  Returns:
      `DialectEqualityWitnesses[DialectTensor, str, str, DialectRngSeed]`.
  """
  return DialectEqualityWitnesses(
    frontend_tensor_eq=DIALECT_TENSOR_EQ,
    compiler_tensor_eq=COMPILER_TENSOR_EQ,
    dtype_eq=STR_EQ,
    device_eq=STR_EQ,
    rng_eq=DIALECT_RNG_EQ,
  )


def build_dialect_law_samples(
  dialect_name: str,
  dtype_prefix: str,
) -> DialectLawSamples[DialectTensor, str, str, DialectModuleState, DialectRngSeed]:
  """Construct canonical `DialectLawSamples` for `verify_frontend_dialect_laws`.

  Args:
      dialect_name: Canonical dialect identifier.
      dtype_prefix: Dialect dtype module prefix.

  Returns:
      Populated `DialectLawSamples` record.
  """
  comp_t = _compiler_tensor_from_flat((2, 2), (1.0, 2.0, 3.0, 4.0), "float32")
  w_4d = _compiler_tensor_from_flat((1, 1, 2, 2), (0.5, -0.5, 1.5, 2.0), "float32")
  return DialectLawSamples(
    frontend_tensors=(DialectTensor(dialect=dialect_name, shape=(2, 2), data=(1.0, 2.0, 3.0, 4.0)),),
    compiler_tensors=(comp_t,),
    frontend_dtypes=(f"{dtype_prefix}.float32", f"{dtype_prefix}.int32"),
    compiler_dtypes=(DType.float32, DType.int32),
    frontend_devices=(f"{dialect_name}:cpu:0",),
    compiler_devices=(Device("cpu", 0),),
    sample_modules=(
      DialectModuleState(
        dialect=dialect_name,
        trainable_params={"conv.weight": w_4d},
        non_trainable_buffers={"bn.running_mean": _compiler_tensor_from_flat((1,), (0.25,), "float32")},
      ),
    ),
    sample_inputs=(_compiler_tensor_from_flat((2,), (1.0, -1.0), "float32"),),
    sample_rngs=(DialectRngSeed(dialect=dialect_name, seed=42),),
  )


def convert_rng_seed_between_dialects(
  src_contract: ExecutableDialectContract,
  dst_contract: ExecutableDialectContract,
  src_rng: DialectRngSeed,
) -> Result[CompilerDomainError, DialectRngSeed]:
  """Convert a PRNG seed from `src_contract` into `dst_contract` via canonical seed `Tensor`.

  Args:
      src_contract: Source `ExecutableDialectContract`.
      dst_contract: Target `ExecutableDialectContract`.
      src_rng: Source `DialectRngSeed`.

  Returns:
      `Ok(DialectRngSeed)` in target dialect or `Err(CompilerDomainError)`.
  """
  canon = src_contract.rng_discipline.to_canonical_seed(src_rng)
  if isinstance(canon, Err):
    return canon
  return dst_contract.rng_discipline.from_canonical_seed(canon.value)


def convert_dialect_module_state(
  src_contract: ExecutableDialectContract,
  dst_contract: ExecutableDialectContract,
  src_module: DialectModuleState,
  *,
  adapt_spatial_weights: bool = True,
) -> Result[CompilerDomainError, DialectConversionOutput[DialectModuleState]]:
  """Convert `src_module` between dialects via `convert_between_dialects` (`NCHW <-> NHWC` aware).

  Args:
      src_contract: Source `ExecutableDialectContract`.
      dst_contract: Destination `ExecutableDialectContract`.
      src_module: Source `DialectModuleState`.
      adapt_spatial_weights: Whether 4D convolution weights are transposed across `NCHW <-> NHWC`.

  Returns:
      `Ok(DialectConversionOutput[DialectModuleState])` or `Err(CompilerDomainError)`.
  """
  return convert_between_dialects(
    src_contract=src_contract,
    dst_contract=dst_contract,
    src_module=src_module,
    dst_reconstruct=lambda p, b: Ok(
      DialectModuleState(
        dialect=dst_contract.dialect_name,
        trainable_params=p,
        non_trainable_buffers=b,
      )
    ),
    adapt_spatial_weights=adapt_spatial_weights,
  )


def verify_registered_dialect_contract(
  dialect: str,
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify all 5 `FrontendDialectContract` algebraic laws for registered `dialect`.

  Args:
      dialect: Registered executable dialect key.

  Returns:
      `Valid(None)` if all laws pass, else `Invalid(NonEmpty[CompilerDomainError])`.
  """
  prefix_map = {
    "torch": "torch",
    "pytorch": "torch",
    "jax": "jnp",
    "flax_nnx": "jnp",
    "mlx": "mx",
    "keras": "keras",
    "tensorflow": "tf",
    "numpy": "np",
    "paxml": "jnp",
  }
  key = dialect.strip().lower()
  contract = resolve_dialect_contract(key)
  if contract is None:
    from ml_switcheroo_ir import Invalid

    return Invalid(
      NonEmpty(
        head=InvariantViolationFault(
          subsystem="dialect_contract",
          invariant="registered_dialect",
          context=f"Unknown dialect '{dialect}'.",
        )
      )
    )
  samples = build_dialect_law_samples(contract.dialect_name, prefix_map.get(key, key))
  return verify_frontend_dialect_laws(contract, build_dialect_equality_witnesses(), samples)


__all__ = [
  "COMPILER_TENSOR_EQ",
  "DIALECT_RNG_EQ",
  "DIALECT_TENSOR_EQ",
  "EXECUTABLE_DIALECT_CONTRACTS",
  "FLAX_NNX_DIALECT_CONTRACT",
  "JAX_DIALECT_CONTRACT",
  "KERAS_DIALECT_CONTRACT",
  "MLX_DIALECT_CONTRACT",
  "NUMPY_DIALECT_CONTRACT",
  "PAXML_DIALECT_CONTRACT",
  "TENSORFLOW_DIALECT_CONTRACT",
  "TORCH_DIALECT_CONTRACT",
  "CapabilityKind_CORE_EAGER",
  "DialectConversionOutput",
  "DialectEqualityWitnesses",
  "DialectLawSamples",
  "DialectModuleState",
  "DialectRngSeed",
  "DialectTensor",
  "ExecutableDialectContract",
  "FrontendDialectContract",
  "FunctionalizedModule",
  "RNGDisciplineWitness",
  "SpatialLayout",
  "StateParadigm",
  "build_dialect_equality_witnesses",
  "build_dialect_law_samples",
  "build_executable_dialect_contract",
  "convert_between_dialects",
  "convert_dialect_module_state",
  "convert_rng_seed_between_dialects",
  "convert_tensor_between_dialects",
  "resolve_dialect_contract",
  "verify_dialect_conversion_commutativity",
  "verify_frontend_dialect_laws",
  "verify_registered_dialect_contract",
]
