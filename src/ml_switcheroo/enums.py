"""Enumeration and Core Domain Type Aliases for ml-switcheroo.

This module defines standard enumerations, structural protocols, and narrow
closed domain unions (`OdlSpecValue`, `LiveRuntimeValue`, `InspectedSymbol`)
used across semantic specifications, runtime fuzzing/harnesses, and live module
introspection.
"""

from __future__ import annotations

import types
import typing
from enum import Enum

from ml_switcheroo_ir.schema.ghost import LogicOp as LogicOp
from ml_switcheroo_ir.schema.ghost import SemanticTier as SemanticTier
from pydantic import BaseModel, JsonValue


@typing.runtime_checkable
class ArrayInterfaceProtocol(typing.Protocol):
  """Protocol for array-like objects exposing the NumPy ``__array__`` method."""

  def __array__(self) -> "LiveRuntimeValue":
    """Return an array representation of the object.

    Returns:
        Array-compatible runtime value.
    """


@typing.runtime_checkable
class NumpyConvertibleProtocol(typing.Protocol):
  """Protocol for framework tensor objects exposing ``.numpy()``."""

  def numpy(self) -> "LiveRuntimeValue":
    """Convert the tensor into a NumPy array or Python collection.

    Returns:
        Converted NumPy array or Python runtime value.
    """


@typing.runtime_checkable
class CpuConvertibleProtocol(typing.Protocol):
  """Protocol for framework tensor objects exposing ``.cpu()``."""

  def cpu(self) -> NumpyConvertibleProtocol:
    """Move the tensor to CPU and return a NumPy-convertible tensor.

    Returns:
        CPU tensor exposing ``.numpy()``.
    """


@typing.runtime_checkable
class DetachableProtocol(typing.Protocol):
  """Protocol for framework tensor objects exposing ``.detach()``."""

  def detach(self) -> CpuConvertibleProtocol:
    """Return a detached tensor view without gradient tracking.

    Returns:
        Detached tensor object.
    """


@typing.runtime_checkable
class ShapeProtocol(typing.Protocol):
  """Protocol for tensor or array objects exposing a ``.shape`` attribute."""

  @property
  def shape(self) -> typing.Sequence[int | str | None]:
    """Return the tensor dimension tuple or sequence.

    Returns:
        Sequence of dimension sizes.
    """


ArrayLikeProtocol: typing.TypeAlias = (
  ArrayInterfaceProtocol | DetachableProtocol | NumpyConvertibleProtocol | ShapeProtocol
)


@typing.runtime_checkable
class _ClassProtocol(typing.Protocol):
  """Protocol for Python class objects."""

  __name__: str


@typing.runtime_checkable
class _CustomInstanceProtocol(typing.Protocol):
  """Protocol matching user-defined Python class instances (which carry ``__module__``)."""

  __module__: str


@typing.runtime_checkable
class CallableTargetProtocol(typing.Protocol):
  """Protocol for arbitrary callable runtime targets."""

  def __call__(self, *args: "LiveRuntimeValue", **kwargs: "LiveRuntimeValue") -> "LiveRuntimeValue":
    """Invoke callable target.

    Args:
        *args: Positional runtime arguments.
        **kwargs: Keyword runtime arguments.

    Returns:
        Resulting live runtime tensor or value.
    """


_CallableProtocol = CallableTargetProtocol


@typing.runtime_checkable
class _SliceProtocol(typing.Protocol):
  """Protocol for Python slice objects."""

  @property
  def start(self) -> int | None:
    """Return slice start index.

    Returns:
        Start index or None.
    """

  @property
  def stop(self) -> int | None:
    """Return slice stop index.

    Returns:
        Stop index or None.
    """

  @property
  def step(self) -> int | None:
    """Return slice step.

    Returns:
        Step or None.
    """


OdlSpecValue: typing.TypeAlias = (
  JsonValue
  | BaseModel
  | Enum
  | typing.Sequence["OdlSpecValue"]
  | typing.Collection["OdlSpecValue"]
  | typing.Mapping[str, "OdlSpecValue"]
)

InspectedSymbol: typing.TypeAlias = (
  types.ModuleType
  | _ClassProtocol
  | _CustomInstanceProtocol
  | CallableTargetProtocol
  | types.FunctionType
  | types.BuiltinFunctionType
  | types.MethodType
  | types.MethodDescriptorType
  | property
  | Enum
  | BaseModel
  | str
  | int
  | float
  | bool
  | None
)

InspectionObject: typing.TypeAlias = InspectedSymbol

LiveRuntimeValue: typing.TypeAlias = (
  ArrayLikeProtocol
  | JsonValue
  | int
  | float
  | complex
  | bool
  | str
  | _SliceProtocol
  | range
  | types.EllipsisType
  | BaseModel
  | Enum
  | _ClassProtocol
  | _CustomInstanceProtocol
  | CallableTargetProtocol
  | types.FunctionType
  | types.BuiltinFunctionType
  | types.MethodType
  | typing.Callable[[JsonValue], JsonValue]
  | typing.Sequence["LiveRuntimeValue"]
  | typing.Mapping[str, "LiveRuntimeValue"]
  | typing.Collection["LiveRuntimeValue"]
  | None
)

RuntimeTensorOrValue: typing.TypeAlias = (
  LiveRuntimeValue
  | OdlSpecValue
  | InspectedSymbol
  | BaseException
  | typing.Sequence["RuntimeTensorOrValue"]
  | typing.Mapping[str, "RuntimeTensorOrValue"]
  | typing.Collection["RuntimeTensorOrValue"]
)

FuzzValue: typing.TypeAlias = LiveRuntimeValue

__all__ = [
  "ArrayInterfaceProtocol",
  "ArrayLikeProtocol",
  "CallableTargetProtocol",
  "CpuConvertibleProtocol",
  "DetachableProtocol",
  "FuzzValue",
  "InspectedSymbol",
  "InspectionObject",
  "LiveRuntimeValue",
  "LogicOp",
  "NumpyConvertibleProtocol",
  "OdlSpecValue",
  "RuntimeTensorOrValue",
  "SemanticTier",
  "ShapeProtocol",
]
