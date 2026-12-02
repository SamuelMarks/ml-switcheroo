"""Strict type stubs for `ml_switcheroo_compiler.backends.algebra_math` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Callable

from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.dtype import DType
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Eq, NonEmpty, Result, Validation

TensorT = typing.TypeVar("TensorT")
DTypeT = typing.TypeVar("DTypeT")
DeviceT = typing.TypeVar("DeviceT")

@dataclasses.dataclass(frozen=True)
class BufferInteropDictionary(typing.Generic[TensorT, DTypeT, DeviceT]):
  """Explicit dictionary for tensor metadata inspection, scalar extraction, and raw byte serialization.

  Attributes:
      shape_of: Tensor shape query function.
      ndim_of: Tensor rank query function.
      dtype_of: Native backend dtype query function.
      device_of: Native backend device query function.
      astype_fn: Backend dtype cast function.
      to_scalar_fn: Zero-dimensional scalar extraction function.
      to_bytes_fn: Contiguous little-endian byte buffer serializer.
      from_bytes_fn: Byte buffer tensor deserializer `(raw, dtype, shape) -> TensorT`.
      clone_fn: Independent tensor buffer clone function.
  """

  shape_of: Callable[[TensorT], tuple[int, ...]]
  ndim_of: Callable[[TensorT], int]
  dtype_of: Callable[[TensorT], DTypeT]
  device_of: Callable[[TensorT], DeviceT]
  astype_fn: Callable[[TensorT, DTypeT], TensorT]
  to_scalar_fn: Callable[[TensorT], float | int | bool | complex]
  to_bytes_fn: Callable[[TensorT], bytes]
  from_bytes_fn: Callable[[bytes, DTypeT, tuple[int, ...]], TensorT]
  clone_fn: Callable[[TensorT], TensorT]

@dataclasses.dataclass(frozen=True)
class DTypeBijectionDictionary(typing.Generic[DTypeT]):
  """Checked bijection dictionary between canonical compiler `DType` and backend `DTypeT`.

  Attributes:
      to_backend_dtype: Forward mapping `DType -> Result[CompilerDomainError, DTypeT]`.
      from_backend_dtype: Inverse mapping `DTypeT -> Result[CompilerDomainError, DType]`.
  """

  to_backend_dtype: Callable[[DType], Result[CompilerDomainError, DTypeT]]
  from_backend_dtype: Callable[[DTypeT], Result[CompilerDomainError, DType]]

@dataclasses.dataclass(frozen=True)
class MinimalComparisonPrimitives(typing.Generic[TensorT]):
  """Minimal Complete Definition basis for `ComparisonAndLogicDictionary[TensorT]`.

  Attributes:
      equal_fn: Elementwise equality predicate.
      less_fn: Elementwise strict less-than predicate.
      where_fn: Ternary elementwise selection `(cond, x, y) -> TensorT`.
      logical_not_fn: Elementwise boolean negation.
      isnan_fn: Elementwise NaN predicate.
      isinf_fn: Elementwise infinity predicate.
      false_like_fn: Constant false boolean tensor constructor matching shape of input.
      true_like_fn: Constant true boolean tensor constructor matching shape of input.
      not_equal_fn: Optional inequality override.
      less_equal_fn: Optional less-or-equal override.
      greater_fn: Optional strict greater-than override.
      greater_equal_fn: Optional greater-or-equal override.
      logical_and_fn: Optional boolean conjunction override.
      logical_or_fn: Optional boolean disjunction override.
      logical_xor_fn: Optional boolean exclusive-or override.
      isfinite_fn: Optional finite-value predicate override.
  """

  equal_fn: Callable[[TensorT, TensorT], TensorT]
  less_fn: Callable[[TensorT, TensorT], TensorT]
  where_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
  logical_not_fn: Callable[[TensorT], TensorT]
  isnan_fn: Callable[[TensorT], TensorT]
  isinf_fn: Callable[[TensorT], TensorT]
  false_like_fn: Callable[[TensorT], TensorT]
  true_like_fn: Callable[[TensorT], TensorT]
  not_equal_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  less_equal_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  greater_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  greater_equal_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  logical_and_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  logical_or_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  logical_xor_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  isfinite_fn: Callable[[TensorT], TensorT] | None = ...

@dataclasses.dataclass(frozen=True)
class ComparisonAndLogicDictionary(typing.Generic[TensorT]):
  """Complete comparison, boolean algebra, and ternary `where` dictionary over `TensorT`.

  Attributes:
      equal_fn: Elementwise equality predicate.
      not_equal_fn: Elementwise inequality predicate.
      less_fn: Elementwise strict less-than predicate.
      less_equal_fn: Elementwise less-or-equal predicate.
      greater_fn: Elementwise strict greater-than predicate.
      greater_equal_fn: Elementwise greater-or-equal predicate.
      where_fn: Ternary elementwise selection `(cond, x, y) -> TensorT`.
      logical_not_fn: Elementwise boolean negation.
      logical_and_fn: Elementwise boolean conjunction.
      logical_or_fn: Elementwise boolean disjunction.
      logical_xor_fn: Elementwise boolean exclusive-or.
      isnan_fn: Elementwise NaN predicate.
      isinf_fn: Elementwise infinity predicate.
      isfinite_fn: Elementwise finite predicate.
  """

  equal_fn: Callable[[TensorT, TensorT], TensorT]
  not_equal_fn: Callable[[TensorT, TensorT], TensorT]
  less_fn: Callable[[TensorT, TensorT], TensorT]
  less_equal_fn: Callable[[TensorT, TensorT], TensorT]
  greater_fn: Callable[[TensorT, TensorT], TensorT]
  greater_equal_fn: Callable[[TensorT, TensorT], TensorT]
  where_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
  logical_not_fn: Callable[[TensorT], TensorT]
  logical_and_fn: Callable[[TensorT, TensorT], TensorT]
  logical_or_fn: Callable[[TensorT, TensorT], TensorT]
  logical_xor_fn: Callable[[TensorT, TensorT], TensorT]
  isnan_fn: Callable[[TensorT], TensorT]
  isinf_fn: Callable[[TensorT], TensorT]
  isfinite_fn: Callable[[TensorT], TensorT]

def derive_comparison_dictionary(basis: MinimalComparisonPrimitives[TensorT]) -> ComparisonAndLogicDictionary[TensorT]:
  """Derive a full `ComparisonAndLogicDictionary[TensorT]` from `MinimalComparisonPrimitives`.

  Args:
      basis: Minimal comparison and boolean basis primitives.

  Returns:
      Complete `ComparisonAndLogicDictionary[TensorT]`.
  """

@dataclasses.dataclass(frozen=True)
class MinimalExtendedMathPrimitives(typing.Generic[TensorT]):
  """Minimal Complete Definition basis for `ExtendedMathDictionary[TensorT]`.

  Attributes:
      core: Underlying `CoreEagerTypeclass[TensorT]` dictionary.
      power_fn: Elementwise exponentiation `(base, exp) -> TensorT`.
      atan2_fn: Two-argument arctangent `(y, x) -> TensorT`.
      floor_fn: Elementwise floor function.
      ceil_fn: Elementwise ceiling function.
      sign_fn: Elementwise signum function.
      erf_fn: Gauss error function.
      where_fn: Ternary selection function.
      less_fn: Strict less-than predicate.
      cbrt_fn: Optional cube root override.
      deg2rad_fn: Optional degrees-to-radians override.
      rad2deg_fn: Optional radians-to-degrees override.
      fix_fn: Optional round-toward-zero override.
      hypot_fn: Optional Euclidean hypotenuse override.
      expm1_fn: Optional `exp(x) - 1` override.
      log1p_fn: Optional `log(1 + x)` override.
      sinh_fn: Optional hyperbolic sine override.
      cosh_fn: Optional hyperbolic cosine override.
      rsqrt_fn: Optional reciprocal square root override.
      maximum_fn: Optional elementwise maximum override.
      minimum_fn: Optional elementwise minimum override.
      clip_fn: Optional elementwise clamp override.
  """

  core: CoreEagerTypeclass[TensorT]
  power_fn: Callable[[TensorT, TensorT], TensorT]
  atan2_fn: Callable[[TensorT, TensorT], TensorT]
  floor_fn: Callable[[TensorT], TensorT]
  ceil_fn: Callable[[TensorT], TensorT]
  sign_fn: Callable[[TensorT], TensorT]
  erf_fn: Callable[[TensorT], TensorT]
  where_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
  less_fn: Callable[[TensorT, TensorT], TensorT]
  cbrt_fn: Callable[[TensorT], TensorT] | None = ...
  deg2rad_fn: Callable[[TensorT], TensorT] | None = ...
  rad2deg_fn: Callable[[TensorT], TensorT] | None = ...
  fix_fn: Callable[[TensorT], TensorT] | None = ...
  hypot_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  expm1_fn: Callable[[TensorT], TensorT] | None = ...
  log1p_fn: Callable[[TensorT], TensorT] | None = ...
  sinh_fn: Callable[[TensorT], TensorT] | None = ...
  cosh_fn: Callable[[TensorT], TensorT] | None = ...
  rsqrt_fn: Callable[[TensorT], TensorT] | None = ...
  maximum_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  minimum_fn: Callable[[TensorT, TensorT], TensorT] | None = ...
  clip_fn: Callable[[TensorT, TensorT, TensorT], TensorT] | None = ...

@dataclasses.dataclass(frozen=True)
class ExtendedMathDictionary(typing.Generic[TensorT]):
  """Complete extended transcendental, rounding, and special math dictionary over `TensorT`.

  Attributes:
      power_fn: Elementwise exponentiation.
      atan2_fn: Two-argument arctangent.
      floor_fn: Elementwise floor.
      ceil_fn: Elementwise ceiling.
      sign_fn: Elementwise signum.
      erf_fn: Gauss error function.
      cbrt_fn: Cube root.
      deg2rad_fn: Degrees to radians conversion.
      rad2deg_fn: Radians to degrees conversion.
      fix_fn: Truncation toward zero.
      hypot_fn: Euclidean norm `sqrt(x^2 + y^2)`.
      expm1_fn: Numerically stable `exp(x) - 1`.
      log1p_fn: Numerically stable `log(1 + x)`.
      sinh_fn: Hyperbolic sine.
      cosh_fn: Hyperbolic cosine.
      rsqrt_fn: Reciprocal square root `1 / sqrt(x)`.
      maximum_fn: Elementwise maximum.
      minimum_fn: Elementwise minimum.
      clip_fn: Elementwise `[min, max]` clamp.
  """

  power_fn: Callable[[TensorT, TensorT], TensorT]
  atan2_fn: Callable[[TensorT, TensorT], TensorT]
  floor_fn: Callable[[TensorT], TensorT]
  ceil_fn: Callable[[TensorT], TensorT]
  sign_fn: Callable[[TensorT], TensorT]
  erf_fn: Callable[[TensorT], TensorT]
  cbrt_fn: Callable[[TensorT], TensorT]
  deg2rad_fn: Callable[[TensorT], TensorT]
  rad2deg_fn: Callable[[TensorT], TensorT]
  fix_fn: Callable[[TensorT], TensorT]
  hypot_fn: Callable[[TensorT, TensorT], TensorT]
  expm1_fn: Callable[[TensorT], TensorT]
  log1p_fn: Callable[[TensorT], TensorT]
  sinh_fn: Callable[[TensorT], TensorT]
  cosh_fn: Callable[[TensorT], TensorT]
  rsqrt_fn: Callable[[TensorT], TensorT]
  maximum_fn: Callable[[TensorT, TensorT], TensorT]
  minimum_fn: Callable[[TensorT, TensorT], TensorT]
  clip_fn: Callable[[TensorT, TensorT, TensorT], TensorT]

def derive_extended_math_dictionary(basis: MinimalExtendedMathPrimitives[TensorT]) -> ExtendedMathDictionary[TensorT]:
  """Derive a complete `ExtendedMathDictionary[TensorT]` from `MinimalExtendedMathPrimitives`.

  Args:
      basis: Minimal extended math primitives and optional overrides.

  Returns:
      Complete `ExtendedMathDictionary[TensorT]`.
  """

def verify_extended_math_laws(
  core: CoreEagerTypeclass[TensorT],
  ext: ExtendedMathDictionary[TensorT],
  approx_eq: Eq[TensorT],
  label: str = ...,
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify algebraic identities (`deg2rad`/`rad2deg`, `sinh`/`cosh`, `maximum`/`minimum`) over `ext`.

  Args:
      core: Core eager dictionary over `TensorT`.
      ext: Extended math dictionary under verification.
      approx_eq: Approximate tensor equality witness.
      label: Subsystem label included in diagnostics.

  Returns:
      `Valid(None)` when all laws hold, else `Invalid(NonEmpty[CompilerDomainError])`.
  """

__all__ = [
  "BufferInteropDictionary",
  "ComparisonAndLogicDictionary",
  "DTypeBijectionDictionary",
  "ExtendedMathDictionary",
  "MinimalComparisonPrimitives",
  "MinimalExtendedMathPrimitives",
  "derive_comparison_dictionary",
  "derive_extended_math_dictionary",
  "verify_extended_math_laws",
]
