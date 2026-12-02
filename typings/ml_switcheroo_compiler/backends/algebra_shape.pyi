"""Strict type stubs for `ml_switcheroo_compiler.backends.algebra_shape` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_compiler.backends.typeclasses import CoreEagerTypeclass
from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Eq, NonEmpty, Validation

TensorT = typing.TypeVar("TensorT")

@dataclasses.dataclass(frozen=True)
class ShapeAndIndexingDictionary(typing.Generic[TensorT]):
  """Explicit dictionary for tensor concatenation, slicing, broadcasting, gather/scatter, and flip.

  Attributes:
      concat_fn: Concatenate sequence of tensors along `axis`.
      stack_fn: Stack sequence of tensors along a new `axis`.
      split_fn: Split tensor into sections or indices along `axis`.
      squeeze_fn: Remove size-1 dimensions.
      expand_dims_fn: Insert a size-1 dimension at `axis`.
      broadcast_to_fn: Broadcast tensor to target shape tuple.
      pad_fn: Constant-pad tensor with `(before, after)` widths per axis.
      gather_fn: Gather slices along `axis` at integer indices.
      scatter_update_fn: Functional scatter update `(operand, indices, updates) -> TensorT`.
      scatter_add_fn: Functional scatter addition `(operand, indices, updates) -> TensorT`.
      argsort_fn: Return indices sorting tensor along `axis` (`descending` flag).
      flip_fn: Reverse element order along `axis`.
  """

  concat_fn: Callable[[Sequence[TensorT], int], TensorT]
  stack_fn: Callable[[Sequence[TensorT], int], TensorT]
  split_fn: Callable[[TensorT, int | Sequence[int], int], tuple[TensorT, ...]]
  squeeze_fn: Callable[[TensorT, int | Sequence[int] | None], TensorT]
  expand_dims_fn: Callable[[TensorT, int], TensorT]
  broadcast_to_fn: Callable[[TensorT, tuple[int, ...]], TensorT]
  pad_fn: Callable[[TensorT, Sequence[tuple[int, int]], float], TensorT]
  gather_fn: Callable[[TensorT, TensorT, int], TensorT]
  scatter_update_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
  scatter_add_fn: Callable[[TensorT, TensorT, TensorT], TensorT]
  argsort_fn: Callable[[TensorT, int, bool], TensorT]
  flip_fn: Callable[[TensorT, int | Sequence[int] | None], TensorT]

def verify_shape_indexing_laws(
  core: CoreEagerTypeclass[TensorT],
  shape_dict: ShapeAndIndexingDictionary[TensorT],
  approx_eq: Eq[TensorT],
  label: str = ...,
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify involution and roundtrip laws (`flip . flip == id`, `squeeze . expand_dims == id`, `split . concat`).

  Args:
      core: Core eager dictionary over `TensorT`.
      shape_dict: Shape and indexing dictionary under verification.
      approx_eq: Approximate tensor equality witness.
      label: Subsystem label included in diagnostics.

  Returns:
      `Valid(None)` when all laws hold, else `Invalid(NonEmpty[CompilerDomainError])`.
  """

__all__ = [
  "ShapeAndIndexingDictionary",
  "verify_shape_indexing_laws",
]
