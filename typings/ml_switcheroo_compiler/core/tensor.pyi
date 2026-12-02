"""Strict type stubs for `ml_switcheroo_compiler.core.tensor` (v0.0.4)."""

import typing
from collections.abc import Sequence

from ml_switcheroo_compiler.core.device import Device as Device
from ml_switcheroo_compiler.core.device import DeviceType as DeviceType
from ml_switcheroo_compiler.core.dtype import DType as DType

NestedFloatOrInt: typing.TypeAlias = float | int | bool | Sequence["NestedFloatOrInt"]
TensorDataInput: typing.TypeAlias = NestedFloatOrInt | "Tensor"

class TensorConfig:
  """Configuration record for `ml_switcheroo_compiler.core.tensor.Tensor`.

  Attributes:
      shape: Optional static shape tuple.
      dtype: Optional scalar `DType` or dtype string.
      device: Optional `Device` or device string.
      requires_grad: Whether reverse/forward autodiff tracks gradients for this tensor.
      trainable: Whether this tensor represents a trainable model parameter.
  """

  shape: tuple[int, ...] | None
  dtype: DType | str | None
  device: Device | str | None
  requires_grad: bool
  trainable: bool

  def __init__(
    self,
    shape: Sequence[int] | None = ...,
    dtype: DType | str | None = ...,
    device: Device | str | None = ...,
    requires_grad: bool = ...,
    trainable: bool = ...,
  ) -> None:
    """Initialize a `TensorConfig` metadata descriptor.

    Args:
        shape: Optional dimension sizes sequence.
        dtype: Optional `DType` or dtype string.
        device: Optional `Device` or device string.
        requires_grad: Whether gradient tracking is enabled.
        trainable: Whether parameter is trainable.
    """

class Tensor:
  """Eager multi-dimensional tensor primitive for `ml_switcheroo_compiler`.

  Attributes:
      shape: Concrete dimension tuple of the tensor.
      dtype: Canonical dtype string of the tensor.
      grad: Optional accumulated gradient `Tensor`.
  """

  shape: tuple[int, ...]
  dtype: str
  grad: Tensor | None

  def __init__(
    self,
    data: TensorDataInput,
    config: TensorConfig | None = ...,
  ) -> None:
    """Initialize a `Tensor` from nested numeric data or an existing `Tensor`.

    Args:
        data: Nested numeric host data or `Tensor`.
        config: Optional `TensorConfig` specifying shape, dtype, device, and grad flags.
    """

  @property
  def data(self) -> NestedFloatOrInt:
    """Return the underlying tensor payload.

    Returns:
        Underlying host or backend data payload.
    """

  def numpy(self) -> NestedFloatOrInt:
    """Convert the tensor payload into a host array or nested sequence representation.

    Returns:
        Host array or nested scalar/sequence representation.
    """

  def eval(self) -> Tensor:
    """Materialize any lazy computation backing this `Tensor`.

    Returns:
        Materialized `Tensor` instance.
    """

  def contiguous(self) -> Tensor:
    """Return a contiguous-memory `Tensor` view or copy.

    Returns:
        Contiguous `Tensor` instance.
    """

  def detach(self) -> Tensor:
    """Return a `Tensor` detached from the active autodiff graph.

    Returns:
        Detached `Tensor` with `requires_grad=False`.
    """

class Variable(Tensor):
  """Mutable stateful `Tensor` container supporting in-place assignment."""

  def assign(self, value: TensorDataInput) -> Variable:
    """Assign `value` into this `Variable`.

    Args:
        value: Replacement tensor or host numeric payload.

    Returns:
        Updated `Variable` instance.
    """

  def assign_add(self, value: TensorDataInput) -> Variable:
    """Accumulate `value` into this `Variable` by addition.

    Args:
        value: Increment tensor or host numeric payload.

    Returns:
        Updated `Variable` instance.
    """

  def assign_sub(self, value: TensorDataInput) -> Variable:
    """Subtract `value` from this `Variable` in place.

    Args:
        value: Decrement tensor or host numeric payload.

    Returns:
        Updated `Variable` instance.
    """

class Parameter(Variable):
  """Trainable neural network parameter `Variable`."""

class RaggedTensor:
  """Ragged tensor backed by flat `values` and `row_splits` tensors."""

  def __init__(self, values: Tensor, row_splits: Tensor) -> None:
    """Initialize a `RaggedTensor`.

    Args:
        values: Flat values `Tensor`.
        row_splits: Row split offsets `Tensor`.
    """

  @property
  def shape(self) -> Sequence[int | str | None]:
    """Return ragged tensor dimensions.

    Returns:
        Sequence of static or ragged dimension descriptors.
    """

  @property
  def dtype(self) -> DType:
    """Return element `DType`.

    Returns:
        Element `DType`.
    """

  @property
  def device(self) -> Device:
    """Return placement `Device`.

    Returns:
        Placement `Device`.
    """

  @property
  def requires_grad(self) -> bool:
    """Return whether gradients are tracked.

    Returns:
        True if gradients are tracked.
    """

class SparseTensor:
  """Sparse tensor representation storing non-zero `values` and `dense_shape`."""

  def __init__(self, values: Tensor, dense_shape: tuple[int, ...]) -> None:
    """Initialize a `SparseTensor`.

    Args:
        values: Non-zero element values `Tensor`.
        dense_shape: Logical dense shape tuple.
    """

  @property
  def shape(self) -> Sequence[int | str]:
    """Return logical dense shape.

    Returns:
        Dense dimension sequence.
    """

  @property
  def dtype(self) -> DType:
    """Return element `DType`.

    Returns:
        Element `DType`.
    """

  @property
  def device(self) -> Device:
    """Return placement `Device`.

    Returns:
        Placement `Device`.
    """

  @property
  def requires_grad(self) -> bool:
    """Return whether gradients are tracked.

    Returns:
        True if gradients are tracked.
    """

class TensorArray:
  """Indexed dynamic array of identically shaped `Tensor` elements."""

  def __init__(self, size: int, element_shape: tuple[int, ...], dtype: str) -> None:
    """Initialize a `TensorArray`.

    Args:
        size: Number of array slots.
        element_shape: Shape tuple of each element tensor.
        dtype: Element dtype string.
    """

  def read(self, index: Tensor) -> Tensor:
    """Read element `Tensor` at `index`.

    Args:
        index: Scalar integer index `Tensor`.

    Returns:
        Element `Tensor` at `index`.
    """

  def write(self, index: Tensor, value: Tensor) -> TensorArray:
    """Return an updated `TensorArray` with `value` written at `index`.

    Args:
        index: Scalar integer index `Tensor`.
        value: Element `Tensor` to store.

    Returns:
        Updated `TensorArray` instance.
    """

  def stack(self) -> Tensor:
    """Stack all elements along axis 0 into a dense `Tensor`.

    Returns:
        Stacked `Tensor`.
    """

def ensure_tensor(val: TensorDataInput) -> Tensor:
  """Coerce `val` into a `Tensor` instance.

  Args:
      val: Input `Tensor` or nested numeric sequence/scalar.

  Returns:
      Coerced `Tensor` instance.
  """

def as_opt_tensor_obj(val: TensorDataInput | None) -> Tensor | None:
  """Return `val` if it is already a `Tensor`, otherwise `None`.

  Args:
      val: Candidate `Tensor` or host scalar/sequence.

  Returns:
      `Tensor` instance when `val` is a `Tensor`, else `None`.
  """

__all__ = [
  "DType",
  "Device",
  "DeviceType",
  "NestedFloatOrInt",
  "Parameter",
  "RaggedTensor",
  "SparseTensor",
  "Tensor",
  "TensorArray",
  "TensorConfig",
  "TensorDataInput",
  "Variable",
  "as_opt_tensor_obj",
  "ensure_tensor",
]
