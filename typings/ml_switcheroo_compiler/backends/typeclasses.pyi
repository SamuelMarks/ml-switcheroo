"""Strict type stubs for `ml_switcheroo_compiler.backends.typeclasses` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_compiler.core.errors import CapabilityKind as CapabilityKind
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.tree_util import PyTreeNodeTypeclass as PyTreeNodeTypeclass
from ml_switcheroo_ir import AcyclicSortedPhase, Eq, IRGraph, NonEmpty, ProvenGraph, Validation

TensorT = typing.TypeVar("TensorT")
TensorT_co = typing.TypeVar("TensorT_co", covariant=True)

HostOperand: typing.TypeAlias = Tensor | float | int | bool | str | Sequence["HostOperand"] | None
GraphInputType: typing.TypeAlias = IRGraph | ProvenGraph[AcyclicSortedPhase]

def unwrap_proven_graph(graph: GraphInputType) -> IRGraph:
  """Extract the underlying `IRGraph` from a raw or proven acyclic graph.

  Args:
      graph: Raw `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.

  Returns:
      Underlying mutable or reconstructed `IRGraph`.
  """

class VariadicCallableProtocol(typing.Protocol):
  """Protocol for compiled ahead-of-time executable callables."""

  def __call__(self, *args: HostOperand, **kwargs: HostOperand) -> HostOperand:
    """Invoke compiled AOT callable on `args` and `kwargs`.

    Args:
        args: Positional host/tensor operands.
        kwargs: Keyword host/tensor operands.

    Returns:
        Evaluated host or tensor result.
    """
    ...

EagerBoundCallable: typing.TypeAlias = VariadicCallableProtocol

CORE_EAGER_REQUIRED_OPS: frozenset[str]

@typing.runtime_checkable
class CreationTypeclass(typing.Protocol[TensorT_co]):
  """Typeclass protocol for dense tensor creation primitives."""

  def zeros(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT_co:
    """Allocate an all-zero tensor of `shape` and optional `dtype`.

    Args:
        shape: Output tensor shape tuple.
        dtype: Optional scalar dtype string.

    Returns:
        Zero-initialized `TensorT_co`.
    """
    ...

  def ones(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT_co:
    """Allocate an all-one tensor of `shape` and optional `dtype`.

    Args:
        shape: Output tensor shape tuple.
        dtype: Optional scalar dtype string.

    Returns:
        One-initialized `TensorT_co`.
    """
    ...

  def array(self, data: HostOperand, dtype: str | None = ...) -> TensorT_co:
    """Construct a tensor copying or ingesting `data`.

    Args:
        data: Nested host data or tensor operand.
        dtype: Optional scalar dtype string.

    Returns:
        Constructed `TensorT_co`.
    """
    ...

  def asarray(self, data: HostOperand, dtype: str | None = ...) -> TensorT_co:
    """Convert `data` to `TensorT_co` avoiding copies where supported.

    Args:
        data: Nested host data or tensor operand.
        dtype: Optional scalar dtype string.

    Returns:
        Converted `TensorT_co`.
    """
    ...

@typing.runtime_checkable
class ElementwiseUnaryTypeclass(typing.Protocol[TensorT]):
  """Typeclass protocol for elementwise unary math primitives."""

  def abs(self, x: TensorT) -> TensorT:
    """Compute elementwise absolute value of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `|x|`.
    """
    ...

  def exp(self, x: TensorT) -> TensorT:
    """Compute elementwise natural exponential of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `exp(x)`.
    """
    ...

  def log(self, x: TensorT) -> TensorT:
    """Compute elementwise natural logarithm of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `log(x)`.
    """
    ...

  def sqrt(self, x: TensorT) -> TensorT:
    """Compute elementwise principal square root of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `sqrt(x)`.
    """
    ...

  def sin(self, x: TensorT) -> TensorT:
    """Compute elementwise sine of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `sin(x)`.
    """
    ...

  def cos(self, x: TensorT) -> TensorT:
    """Compute elementwise cosine of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `cos(x)`.
    """
    ...

  def tanh(self, x: TensorT) -> TensorT:
    """Compute elementwise hyperbolic tangent of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `tanh(x)`.
    """
    ...

@typing.runtime_checkable
class ElementwiseBinaryTypeclass(typing.Protocol[TensorT]):
  """Typeclass protocol for elementwise binary arithmetic primitives."""

  def add(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise sum `lhs + rhs`.

    Args:
        lhs: Left operand tensor.
        rhs: Right operand tensor.

    Returns:
        Elementwise sum tensor.
    """
    ...

  def subtract(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise difference `lhs - rhs`.

    Args:
        lhs: Left operand tensor.
        rhs: Right operand tensor.

    Returns:
        Elementwise difference tensor.
    """
    ...

  def multiply(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise product `lhs * rhs`.

    Args:
        lhs: Left operand tensor.
        rhs: Right operand tensor.

    Returns:
        Elementwise product tensor.
    """
    ...

  def divide(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise quotient `lhs / rhs`.

    Args:
        lhs: Numerator tensor.
        rhs: Denominator tensor.

    Returns:
        Elementwise quotient tensor.
    """
    ...

@typing.runtime_checkable
class LinearAlgebraTypeclass(typing.Protocol[TensorT]):
  """Typeclass protocol for core matrix multiplication, reshape, and transpose."""

  def matmul(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute matrix product `lhs @ rhs`.

    Args:
        lhs: Left matrix/batched tensor.
        rhs: Right matrix/batched tensor.

    Returns:
        Matrix product tensor.
    """
    ...

  def reshape(self, x: TensorT, shape: tuple[int, ...]) -> TensorT:
    """Reshape `x` to `shape` preserving element count.

    Args:
        x: Input tensor.
        shape: Target dimension tuple.

    Returns:
        Reshaped tensor.
    """
    ...

  def transpose(self, x: TensorT, axes: Sequence[int] | None = ...) -> TensorT:
    """Permute axes of `x` according to `axes`.

    Args:
        x: Input tensor.
        axes: Optional axis permutation sequence.

    Returns:
        Transposed tensor.
    """
    ...

@typing.runtime_checkable
class ReductionTypeclass(typing.Protocol[TensorT]):
  """Typeclass protocol for axis reduction primitives."""

  def sum(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT:
    """Sum elements of `x` along `axis`.

    Args:
        x: Input tensor.
        axis: Optional axis or sequence of axes to reduce.
        keepdims: Whether reduced axes are retained with length 1.

    Returns:
        Summed tensor.
    """
    ...

  def mean(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT:
    """Average elements of `x` along `axis`.

    Args:
        x: Input tensor.
        axis: Optional axis or sequence of axes to reduce.
        keepdims: Whether reduced axes are retained with length 1.

    Returns:
        Averaged tensor.
    """
    ...

@typing.runtime_checkable
class CoreEagerTypeclass(
  CreationTypeclass[TensorT],
  ElementwiseUnaryTypeclass[TensorT],
  ElementwiseBinaryTypeclass[TensorT],
  LinearAlgebraTypeclass[TensorT],
  ReductionTypeclass[TensorT],
  typing.Protocol[TensorT],
):
  """Parameterized typeclass contract for dense eager tensor execution."""

@typing.runtime_checkable
class CodeEmitterTypeclass(typing.Protocol):
  """Typeclass contract for IR-to-target source or artifact code emitters."""

  def generate(self) -> str:
    """Emit target source code or textual artifact representation.

    Returns:
        Generated target code string.
    """
    ...

@typing.runtime_checkable
class AOTCompilerTypeclass(typing.Protocol):
  """Typeclass contract for ahead-of-time executable graph compilers."""

  def compile_aot(self) -> VariadicCallableProtocol:
    """Compile the IR graph ahead-of-time into a callable kernel.

    Returns:
        Compiled `VariadicCallableProtocol` executable.
    """
    ...

@dataclasses.dataclass(frozen=True)
class CreationDictionary(typing.Generic[TensorT]):
  """Explicit dictionary record implementing `CreationTypeclass[TensorT]`.

  Attributes:
      zeros_fn: Zero-tensor constructor `(shape, dtype) -> TensorT`.
      ones_fn: One-tensor constructor `(shape, dtype) -> TensorT`.
      array_fn: Host-to-tensor constructor `(data, dtype) -> TensorT`.
      asarray_fn: Zero-copy-preferred constructor `(data, dtype) -> TensorT`.
  """

  zeros_fn: Callable[[tuple[int, ...], str | None], TensorT]
  ones_fn: Callable[[tuple[int, ...], str | None], TensorT]
  array_fn: Callable[[HostOperand, str | None], TensorT]
  asarray_fn: Callable[[HostOperand, str | None], TensorT]

@dataclasses.dataclass(frozen=True)
class ElementwiseUnaryDictionary(typing.Generic[TensorT]):
  """Explicit dictionary record implementing `ElementwiseUnaryTypeclass[TensorT]`.

  Attributes:
      abs_fn: Absolute value function.
      exp_fn: Exponential function.
      log_fn: Natural logarithm function.
      sqrt_fn: Square root function.
      sin_fn: Sine function.
      cos_fn: Cosine function.
      tanh_fn: Hyperbolic tangent function.
  """

  abs_fn: Callable[[TensorT], TensorT]
  exp_fn: Callable[[TensorT], TensorT]
  log_fn: Callable[[TensorT], TensorT]
  sqrt_fn: Callable[[TensorT], TensorT]
  sin_fn: Callable[[TensorT], TensorT]
  cos_fn: Callable[[TensorT], TensorT]
  tanh_fn: Callable[[TensorT], TensorT]

@dataclasses.dataclass(frozen=True)
class ElementwiseBinaryDictionary(typing.Generic[TensorT]):
  """Explicit dictionary record implementing `ElementwiseBinaryTypeclass[TensorT]`.

  Attributes:
      add_fn: Elementwise addition function.
      subtract_fn: Elementwise subtraction function.
      multiply_fn: Elementwise multiplication function.
      divide_fn: Elementwise division function.
  """

  add_fn: Callable[[TensorT, TensorT], TensorT]
  subtract_fn: Callable[[TensorT, TensorT], TensorT]
  multiply_fn: Callable[[TensorT, TensorT], TensorT]
  divide_fn: Callable[[TensorT, TensorT], TensorT]

@dataclasses.dataclass(frozen=True)
class LinearAlgebraDictionary(typing.Generic[TensorT]):
  """Explicit dictionary record implementing `LinearAlgebraTypeclass[TensorT]`.

  Attributes:
      matmul_fn: Matrix multiplication function.
      reshape_fn: Tensor reshape function.
      transpose_fn: Axis permutation function.
  """

  matmul_fn: Callable[[TensorT, TensorT], TensorT]
  reshape_fn: Callable[[TensorT, tuple[int, ...]], TensorT]
  transpose_fn: Callable[[TensorT, Sequence[int] | None], TensorT]

@dataclasses.dataclass(frozen=True)
class ReductionDictionary(typing.Generic[TensorT]):
  """Explicit dictionary record implementing `ReductionTypeclass[TensorT]`.

  Attributes:
      sum_fn: Axis sum reduction function.
      mean_fn: Axis mean reduction function.
  """

  sum_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT]
  mean_fn: Callable[[TensorT, Sequence[int] | int | None, bool], TensorT]

@dataclasses.dataclass(frozen=True)
class CoreEagerDictionary(typing.Generic[TensorT]):
  """Composite dictionary record satisfying `CoreEagerTypeclass[TensorT]`.

  Attributes:
      creation: Creation sub-dictionary.
      unary: Elementwise unary sub-dictionary.
      binary: Elementwise binary sub-dictionary.
      linalg: Linear algebra sub-dictionary.
      reduction: Reduction sub-dictionary.
  """

  creation: CreationDictionary[TensorT]
  unary: ElementwiseUnaryDictionary[TensorT]
  binary: ElementwiseBinaryDictionary[TensorT]
  linalg: LinearAlgebraDictionary[TensorT]
  reduction: ReductionDictionary[TensorT]

  def zeros(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT:
    """Allocate an all-zero tensor of `shape` and optional `dtype`.

    Args:
        shape: Output tensor shape tuple.
        dtype: Optional scalar dtype string.

    Returns:
        Zero-initialized `TensorT`.
    """

  def ones(self, shape: tuple[int, ...], dtype: str | None = ...) -> TensorT:
    """Allocate an all-one tensor of `shape` and optional `dtype`.

    Args:
        shape: Output tensor shape tuple.
        dtype: Optional scalar dtype string.

    Returns:
        One-initialized `TensorT`.
    """

  def array(self, data: HostOperand, dtype: str | None = ...) -> TensorT:
    """Construct a tensor copying or ingesting `data`.

    Args:
        data: Nested host data or tensor operand.
        dtype: Optional scalar dtype string.

    Returns:
        Constructed `TensorT`.
    """

  def asarray(self, data: HostOperand, dtype: str | None = ...) -> TensorT:
    """Convert `data` to `TensorT` avoiding copies where supported.

    Args:
        data: Nested host data or tensor operand.
        dtype: Optional scalar dtype string.

    Returns:
        Converted `TensorT`.
    """

  def abs(self, x: TensorT) -> TensorT:
    """Compute elementwise absolute value of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `|x|`.
    """

  def exp(self, x: TensorT) -> TensorT:
    """Compute elementwise natural exponential of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `exp(x)`.
    """

  def log(self, x: TensorT) -> TensorT:
    """Compute elementwise natural logarithm of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `log(x)`.
    """

  def sqrt(self, x: TensorT) -> TensorT:
    """Compute elementwise principal square root of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `sqrt(x)`.
    """

  def sin(self, x: TensorT) -> TensorT:
    """Compute elementwise sine of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `sin(x)`.
    """

  def cos(self, x: TensorT) -> TensorT:
    """Compute elementwise cosine of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `cos(x)`.
    """

  def tanh(self, x: TensorT) -> TensorT:
    """Compute elementwise hyperbolic tangent of `x`.

    Args:
        x: Input tensor.

    Returns:
        Elementwise `tanh(x)`.
    """

  def add(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise sum `lhs + rhs`.

    Args:
        lhs: Left operand tensor.
        rhs: Right operand tensor.

    Returns:
        Elementwise sum tensor.
    """

  def subtract(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise difference `lhs - rhs`.

    Args:
        lhs: Left operand tensor.
        rhs: Right operand tensor.

    Returns:
        Elementwise difference tensor.
    """

  def multiply(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise product `lhs * rhs`.

    Args:
        lhs: Left operand tensor.
        rhs: Right operand tensor.

    Returns:
        Elementwise product tensor.
    """

  def divide(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute elementwise quotient `lhs / rhs`.

    Args:
        lhs: Numerator tensor.
        rhs: Denominator tensor.

    Returns:
        Elementwise quotient tensor.
    """

  def matmul(self, lhs: TensorT, rhs: TensorT) -> TensorT:
    """Compute matrix product `lhs @ rhs`.

    Args:
        lhs: Left matrix/batched tensor.
        rhs: Right matrix/batched tensor.

    Returns:
        Matrix product tensor.
    """

  def reshape(self, x: TensorT, shape: tuple[int, ...]) -> TensorT:
    """Reshape `x` to `shape` preserving element count.

    Args:
        x: Input tensor.
        shape: Target dimension tuple.

    Returns:
        Reshaped tensor.
    """

  def transpose(self, x: TensorT, axes: Sequence[int] | None = ...) -> TensorT:
    """Permute axes of `x` according to `axes`.

    Args:
        x: Input tensor.
        axes: Optional axis permutation sequence.

    Returns:
        Transposed tensor.
    """

  def sum(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT:
    """Sum elements of `x` along `axis`.

    Args:
        x: Input tensor.
        axis: Optional axis or sequence of axes to reduce.
        keepdims: Whether reduced axes are retained with length 1.

    Returns:
        Summed tensor.
    """

  def mean(self, x: TensorT, axis: Sequence[int] | int | None = ..., keepdims: bool = ...) -> TensorT:
    """Average elements of `x` along `axis`.

    Args:
        x: Input tensor.
        axis: Optional axis or sequence of axes to reduce.
        keepdims: Whether reduced axes are retained with length 1.

    Returns:
        Averaged tensor.
    """

@dataclasses.dataclass(frozen=True)
class MinimalCoreEagerPrimitives(typing.Generic[TensorT]):
  """Minimal Complete Definition (MCD) basis deriving a full `CoreEagerDictionary[TensorT]`.

  Attributes:
      zeros_fn: Zero-tensor constructor.
      ones_fn: One-tensor constructor.
      array_fn: Host-to-tensor constructor.
      exp_fn: Exponential function.
      log_fn: Natural logarithm function.
      sin_fn: Sine function.
      cos_fn: Cosine function.
      add_fn: Elementwise addition function.
      multiply_fn: Elementwise multiplication function.
      matmul_fn: Matrix multiplication function.
      reshape_fn: Tensor reshape function.
      transpose_fn: Axis permutation function.
      sum_fn: Axis sum reduction function.
      divide_fn: Optional elementwise division override.
      reciprocal_fn: Optional reciprocal override (`1 / x`).
      asarray_fn: Optional zero-copy constructor override.
      subtract_fn: Optional subtraction override.
      sqrt_fn: Optional square root override.
      abs_fn: Optional absolute value override.
      tanh_fn: Optional hyperbolic tangent override.
      mean_fn: Optional mean reduction override.
  """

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

def derive_core_eager_dictionary(primitives: MinimalCoreEagerPrimitives[TensorT]) -> CoreEagerDictionary[TensorT]:
  """Derive a complete `CoreEagerDictionary[TensorT]` from `MinimalCoreEagerPrimitives`.

  Args:
      primitives: Minimal basis functions and optional optimized overrides.

  Returns:
      Derived `CoreEagerDictionary[TensorT]`.
  """

def build_typeclass_op_table(dictionary: CoreEagerTypeclass[HostOperand]) -> dict[str, EagerBoundCallable]:
  """Project a `CoreEagerTypeclass` dictionary into a string-keyed op callable dispatch table.

  Args:
      dictionary: Verified `CoreEagerTypeclass` instance.

  Returns:
      Mapping from canonical op name to bound callable.
  """

def build_core_eager_dictionary_from_ops(ops_map: Mapping[str, EagerBoundCallable]) -> CoreEagerTypeclass[HostOperand]:
  """Construct a `CoreEagerTypeclass` witness from a mapping of bound op callables.

  Args:
      ops_map: Mapping from canonical op name to bound callable.

  Returns:
      Constructed `CoreEagerTypeclass` witness.
  """

def verify_core_eager_typeclass(
  instance: CoreEagerTypeclass[TensorT],
  backend_name: str = ...,
) -> Validation[NonEmpty[CompilerDomainError], CoreEagerTypeclass[TensorT]]:
  """Validate structural completeness of `instance` against `CORE_EAGER_REQUIRED_OPS`.

  Args:
      instance: Candidate `CoreEagerTypeclass[TensorT]` implementation.
      backend_name: Backend label included in diagnostics.

  Returns:
      `Valid(instance)` or `Invalid(NonEmpty[CompilerDomainError])`.
  """

def verify_core_eager_candidate(
  candidate: CoreEagerTypeclass[HostOperand] | HostOperand,
  backend_name: str = ...,
) -> Validation[NonEmpty[CompilerDomainError], CoreEagerTypeclass[HostOperand]]:
  """Validate an untrusted candidate against `CoreEagerTypeclass`.

  Args:
      candidate: Candidate runtime value or protocol implementation.
      backend_name: Backend label included in diagnostics.

  Returns:
      `Valid(CoreEagerTypeclass)` or `Invalid(NonEmpty[CompilerDomainError])`.
  """

def require_core_eager_typeclass(
  instance: CoreEagerTypeclass[TensorT],
  backend_name: str = ...,
) -> CoreEagerTypeclass[TensorT]:
  """Assert `instance` satisfies `CoreEagerTypeclass` or raise boundary `CompilerError`.

  Args:
      instance: Candidate `CoreEagerTypeclass[TensorT]` implementation.
      backend_name: Backend label included in diagnostics.

  Returns:
      Verified `CoreEagerTypeclass[TensorT]` instance.
  """

def verify_core_eager_algebraic_laws(
  eager_dict: CoreEagerTypeclass[TensorT],
  approx_eq: Eq[TensorT],
  label: str = ...,
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify semiring, involution, and reduction algebraic laws over `eager_dict`.

  Args:
      eager_dict: `CoreEagerTypeclass[TensorT]` dictionary under test.
      approx_eq: Approximate tensor equality witness `Eq[TensorT]`.
      label: Diagnostic subsystem label.

  Returns:
      `Valid(None)` when all laws hold, else `Invalid(NonEmpty[CompilerDomainError])`.
  """

@dataclasses.dataclass(frozen=True)
class CodeEmitterDictionary:
  """Explicit dictionary record satisfying `CodeEmitterTypeclass`.

  Attributes:
      generate_fn: Nullary code emission callable returning target source string.
  """

  generate_fn: Callable[[], str]

  def generate(self) -> str:
    """Invoke `generate_fn` to emit target code.

    Returns:
        Generated target source string.
    """

@dataclasses.dataclass(frozen=True)
class AOTCompilerDictionary:
  """Explicit dictionary record satisfying `AOTCompilerTypeclass`.

  Attributes:
      compile_aot_fn: Nullary AOT compilation callable returning `VariadicCallableProtocol`.
  """

  compile_aot_fn: Callable[[], VariadicCallableProtocol]

  def compile_aot(self) -> VariadicCallableProtocol:
    """Invoke `compile_aot_fn` to compile an executable callable.

    Returns:
        Compiled `VariadicCallableProtocol`.
    """

@dataclasses.dataclass(frozen=True)
class BackendCapabilityBundle(typing.Generic[TensorT]):
  """Bundle of optional code-emit, AOT-compile, and core-eager witnesses for a backend.

  Attributes:
      backend_name: Canonical backend identifier.
      code_emitter: Optional `CodeEmitterTypeclass` witness.
      aot_compiler: Optional `AOTCompilerTypeclass` witness.
      core_eager: Optional `CoreEagerTypeclass[TensorT]` witness.
  """

  backend_name: str
  code_emitter: CodeEmitterTypeclass | None = ...
  aot_compiler: AOTCompilerTypeclass | None = ...
  core_eager: CoreEagerTypeclass[TensorT] | None = ...

  def capabilities(self) -> frozenset[CapabilityKind]:
    """Derive the set of `CapabilityKind` traits populated on this bundle.

    Returns:
        Frozenset of active `CapabilityKind` flags.
    """

def verify_capability_bundle(
  bundle: BackendCapabilityBundle[TensorT],
  required_capabilities: frozenset[CapabilityKind] = ...,
) -> Validation[NonEmpty[CompilerDomainError], BackendCapabilityBundle[TensorT]]:
  """Validate that `bundle` satisfies `required_capabilities` and `CoreEagerTypeclass` completeness.

  Args:
      bundle: Candidate `BackendCapabilityBundle[TensorT]`.
      required_capabilities: Mandatory `CapabilityKind` traits required by caller.

  Returns:
      `Valid(bundle)` or `Invalid(NonEmpty[CompilerDomainError])`.
  """

__all__ = [
  "CORE_EAGER_REQUIRED_OPS",
  "AOTCompilerDictionary",
  "AOTCompilerTypeclass",
  "BackendCapabilityBundle",
  "CapabilityKind",
  "CodeEmitterDictionary",
  "CodeEmitterTypeclass",
  "CoreEagerDictionary",
  "CoreEagerTypeclass",
  "CreationDictionary",
  "CreationTypeclass",
  "EagerBoundCallable",
  "ElementwiseBinaryDictionary",
  "ElementwiseBinaryTypeclass",
  "ElementwiseUnaryDictionary",
  "ElementwiseUnaryTypeclass",
  "GraphInputType",
  "HostOperand",
  "LinearAlgebraDictionary",
  "LinearAlgebraTypeclass",
  "MinimalCoreEagerPrimitives",
  "PyTreeNodeTypeclass",
  "ReductionDictionary",
  "ReductionTypeclass",
  "TensorT",
  "TensorT_co",
  "VariadicCallableProtocol",
  "build_core_eager_dictionary_from_ops",
  "build_typeclass_op_table",
  "derive_core_eager_dictionary",
  "require_core_eager_typeclass",
  "unwrap_proven_graph",
  "verify_capability_bundle",
  "verify_core_eager_algebraic_laws",
  "verify_core_eager_candidate",
  "verify_core_eager_typeclass",
]
