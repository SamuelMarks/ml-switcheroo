"""Strict type stubs for `ml_switcheroo_compiler.backends.typeclasses`."""

import dataclasses
import enum
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Eq, Validation

TensorT = typing.TypeVar("TensorT")
TensorT_co = typing.TypeVar("TensorT_co", covariant=True)

HostOperand: typing.TypeAlias = float | int | bool | str | Sequence["HostOperand"] | None

class VariadicCallableProtocol(typing.Protocol):
  """Protocol for compiled ahead-of-time executable callables."""

  def __call__(self, *args: HostOperand, **kwargs: HostOperand) -> HostOperand: ...

class CapabilityKind(str, enum.Enum):
  """Static capability traits declared by registered compiler backends."""

  CODE_EMIT = "code_emit"
  CORE_EAGER = "core_eager"
  DOMAIN_EAGER = "domain_eager"
  AOT_COMPILE = "aot_compile"
  HARDWARE_KERNEL = "hardware_kernel"
  SERIALIZED_ARTIFACT = "serialized_artifact"

CORE_EAGER_REQUIRED_OPS: frozenset[str]

@typing.runtime_checkable
class CodeEmitterTypeclass(typing.Protocol):
  """Typeclass contract for IR-to-target source or artifact code emitters."""

  def generate(self) -> str: ...

@typing.runtime_checkable
class AOTCompilerTypeclass(typing.Protocol):
  """Typeclass contract for ahead-of-time executable graph compilers."""

  def compile_aot(self) -> VariadicCallableProtocol: ...

@typing.runtime_checkable
class CoreEagerTypeclass(typing.Protocol[TensorT]):
  """Parameterized typeclass contract for dense eager tensor execution."""

  def zeros(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT: ...
  def ones(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT: ...
  def array(self, data: HostOperand, dtype: str | None = ...) -> TensorT: ...
  def asarray(self, data: HostOperand, dtype: str | None = ...) -> TensorT: ...
  def abs(self, x: TensorT) -> TensorT: ...
  def exp(self, x: TensorT) -> TensorT: ...
  def log(self, x: TensorT) -> TensorT: ...
  def sqrt(self, x: TensorT) -> TensorT: ...
  def sin(self, x: TensorT) -> TensorT: ...
  def cos(self, x: TensorT) -> TensorT: ...
  def tanh(self, x: TensorT) -> TensorT: ...
  def add(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def subtract(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def multiply(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def divide(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def matmul(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def reshape(self, x: TensorT, shape: tuple[int, ...]) -> TensorT: ...
  def transpose(self, x: TensorT, axes: Sequence[int] | None = ...) -> TensorT: ...
  def sum(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT: ...
  def mean(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT: ...

@dataclasses.dataclass(frozen=True)
class CreationDictionary(typing.Generic[TensorT]):
  """Explicit GHC-style method dictionary for tensor creation."""

  zeros_fn: Callable[[tuple[int, ...], str | None], TensorT]
  ones_fn: Callable[[tuple[int, ...], str | None], TensorT]
  array_fn: Callable[[HostOperand, str | None], TensorT]
  asarray_fn: Callable[[HostOperand, str | None], TensorT]

@dataclasses.dataclass(frozen=True)
class ElementwiseUnaryDictionary(typing.Generic[TensorT]):
  """Explicit GHC-style method dictionary for unary operations."""

  abs_fn: Callable[[TensorT], TensorT]
  exp_fn: Callable[[TensorT], TensorT]
  log_fn: Callable[[TensorT], TensorT]
  sqrt_fn: Callable[[TensorT], TensorT]
  sin_fn: Callable[[TensorT], TensorT]
  cos_fn: Callable[[TensorT], TensorT]
  tanh_fn: Callable[[TensorT], TensorT]

@dataclasses.dataclass(frozen=True)
class ElementwiseBinaryDictionary(typing.Generic[TensorT]):
  """Explicit GHC-style method dictionary for binary operations."""

  add_fn: Callable[[TensorT, TensorT], TensorT]
  subtract_fn: Callable[[TensorT, TensorT], TensorT]
  multiply_fn: Callable[[TensorT, TensorT], TensorT]
  divide_fn: Callable[[TensorT, TensorT], TensorT]

@dataclasses.dataclass(frozen=True)
class LinearAlgebraDictionary(typing.Generic[TensorT]):
  """Explicit GHC-style method dictionary for linear algebra operations."""

  matmul_fn: Callable[[TensorT, TensorT], TensorT]
  reshape_fn: Callable[[TensorT, tuple[int, ...]], TensorT]
  transpose_fn: Callable[[TensorT, Sequence[int] | None], TensorT]

@dataclasses.dataclass(frozen=True)
class ReductionDictionary(typing.Generic[TensorT]):
  """Explicit GHC-style method dictionary for reduction operations."""

  sum_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT]
  mean_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT]

@dataclasses.dataclass(frozen=True)
class CoreEagerDictionary(typing.Generic[TensorT]):
  """Composite GHC-style superclass dictionary implementing `CoreEagerTypeclass[TensorT]`."""

  creation: CreationDictionary[TensorT]
  unary: ElementwiseUnaryDictionary[TensorT]
  binary: ElementwiseBinaryDictionary[TensorT]
  linalg: LinearAlgebraDictionary[TensorT]
  reduction: ReductionDictionary[TensorT]

  def zeros(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT: ...
  def ones(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT: ...
  def array(self, data: HostOperand, dtype: str | None = ...) -> TensorT: ...
  def asarray(self, data: HostOperand, dtype: str | None = ...) -> TensorT: ...
  def abs(self, x: TensorT) -> TensorT: ...
  def exp(self, x: TensorT) -> TensorT: ...
  def log(self, x: TensorT) -> TensorT: ...
  def sqrt(self, x: TensorT) -> TensorT: ...
  def sin(self, x: TensorT) -> TensorT: ...
  def cos(self, x: TensorT) -> TensorT: ...
  def tanh(self, x: TensorT) -> TensorT: ...
  def add(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def subtract(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def multiply(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def divide(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def matmul(self, lhs: TensorT, rhs: TensorT) -> TensorT: ...
  def reshape(self, x: TensorT, shape: tuple[int, ...]) -> TensorT: ...
  def transpose(self, x: TensorT, axes: Sequence[int] | None = ...) -> TensorT: ...
  def sum(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT: ...
  def mean(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT: ...

@dataclasses.dataclass(frozen=True)
class MinimalCoreEagerPrimitives(typing.Generic[TensorT]):
  """Minimal Complete Definition (MCD) basis for `CoreEagerTypeclass`."""

  zeros_fn: Callable[[tuple[int, ...], str | None], TensorT]
  ones_fn: Callable[[tuple[int, ...], str | None], TensorT]
  array_fn: Callable[[HostOperand, str | None], TensorT]
  exp_fn: Callable[[TensorT], TensorT]
  log_fn: Callable[[TensorT], TensorT]
  sin_fn: Callable[[TensorT], TensorT]
  cos_fn: Callable[[TensorT], TensorT]
  add_fn: Callable[[TensorT, TensorT], TensorT]
  multiply_fn: Callable[[TensorT, TensorT], TensorT]
  matmul_fn: Callable[[TensorT, TensorT], TensorT]
  reshape_fn: Callable[[TensorT, tuple[int, ...]], TensorT]
  transpose_fn: Callable[[TensorT, Sequence[int] | None], TensorT]
  sum_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT]
  divide_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  reciprocal_fn: Callable[[TensorT], TensorT] | None = ...
  asarray_fn: Callable[[HostOperand, str | None], TensorT] | None = ...
  subtract_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  sqrt_fn: Callable[[TensorT], TensorT] | None = ...
  abs_fn: Callable[[TensorT], TensorT] | None = ...
  tanh_fn: Callable[[TensorT], TensorT] | None = ...
  mean_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT] | None = ...

def derive_core_eager_dictionary(
  primitives: MinimalCoreEagerPrimitives[TensorT],
) -> CoreEagerDictionary[TensorT]: ...
def verify_core_eager_typeclass(
  instance: CoreEagerTypeclass[TensorT],
) -> CoreEagerTypeclass[TensorT]: ...
def verify_core_eager_algebraic_laws(
  eager_dict: CoreEagerTypeclass[TensorT],
  approx_eq: Eq[TensorT],
  label: str = ...,
) -> Validation[tuple[str, ...], None]: ...

@dataclasses.dataclass(frozen=True)
class CodeEmitterDictionary:
  """Explicit GHC-style capability dictionary implementing `CodeEmitterTypeclass`."""

  generate_fn: Callable[[], str]

  def generate(self) -> str: ...

@dataclasses.dataclass(frozen=True)
class AOTCompilerDictionary:
  """Explicit GHC-style capability dictionary implementing `AOTCompilerTypeclass`."""

  compile_aot_fn: Callable[[], VariadicCallableProtocol]

  def compile_aot(self) -> VariadicCallableProtocol: ...

@dataclasses.dataclass(frozen=True)
class BackendCapabilityBundle(typing.Generic[TensorT]):
  """Composed dictionary-passing record bundling codegen, AOT, and eager typeclass witnesses."""

  backend_name: str
  code_emitter: CodeEmitterTypeclass | None = ...
  aot_compiler: AOTCompilerTypeclass | None = ...
  core_eager: CoreEagerTypeclass[TensorT] | None = ...

  def capabilities(self) -> frozenset[CapabilityKind]: ...

__all__ = [
  "AOTCompilerDictionary",
  "AOTCompilerTypeclass",
  "BackendCapabilityBundle",
  "CORE_EAGER_REQUIRED_OPS",
  "CapabilityKind",
  "CodeEmitterDictionary",
  "CodeEmitterTypeclass",
  "CoreEagerDictionary",
  "CoreEagerTypeclass",
  "CreationDictionary",
  "ElementwiseBinaryDictionary",
  "ElementwiseUnaryDictionary",
  "HostOperand",
  "LinearAlgebraDictionary",
  "MinimalCoreEagerPrimitives",
  "ReductionDictionary",
  "TensorT",
  "TensorT_co",
  "VariadicCallableProtocol",
  "derive_core_eager_dictionary",
  "verify_core_eager_algebraic_laws",
  "verify_core_eager_typeclass",
]
