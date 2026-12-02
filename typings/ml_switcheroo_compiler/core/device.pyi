"""Strict type stubs for `ml_switcheroo_compiler.core.device` (v0.0.4)."""

import enum
from types import TracebackType

import pydantic
from ml_switcheroo_ir import Eq

class DeviceType(enum.Enum):
  """Hardware execution device classes recognized by `ml-switcheroo-compiler`."""

  CPU = "cpu"
  GPU = "gpu"
  WEBGPU = "webgpu"

class Device(pydantic.BaseModel):
  """Immutable execution device specification `(device_type, index)`.

  Attributes:
      device_type: Canonical `DeviceType` or backend device string.
      index: Zero-based device ordinal.
  """

  device_type: DeviceType | str
  index: int

  def __init__(self, device_type: DeviceType | str, index: int = ...) -> None:
    """Initialize a `Device` descriptor.

    Args:
        device_type: Hardware device category or identifier string.
        index: Zero-based device index.
    """

  @property
  def type(self) -> str:
    """Return normalized lowercase device type string.

    Returns:
        Normalized device category name.
    """

COMPILER_DEVICE_EQ: Eq[Device]

class Stream:
  """Asynchronous execution stream bound to a `Device`."""

  def __init__(self, device: Device | None = ...) -> None:
    """Initialize an execution `Stream`.

    Args:
        device: Optional target `Device` binding.
    """

class StreamContext:
  """Context manager activating a `Stream` for enclosed operations."""

  def __init__(self, stream: Stream) -> None:
    """Initialize a `StreamContext`.

    Args:
        stream: Target `Stream` to activate.
    """

  def __enter__(self) -> StreamContext:
    """Enter the stream context.

    Returns:
        Active `StreamContext` instance.
    """

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc_val: BaseException | None,
    exc_tb: TracebackType | None,
  ) -> None:
    """Exit the stream context.

    Args:
        exc_type: Exception class if raised inside context, else `None`.
        exc_val: Exception instance if raised inside context, else `None`.
        exc_tb: Traceback if raised inside context, else `None`.
    """

def clear_cache() -> None:
  """Release cached device memory allocations."""

def get_logical_devices(device_type: str | None = ...) -> list[Device]:
  """Enumerate logical devices optionally filtered by `device_type`.

  Args:
      device_type: Optional device type filter string.

  Returns:
      List of logical `Device` descriptors.
  """

def get_physical_devices(device_type: str | None = ...) -> list[Device]:
  """Enumerate physical hardware devices optionally filtered by `device_type`.

  Args:
      device_type: Optional device type filter string.

  Returns:
      List of physical `Device` descriptors.
  """

def get_memory_info(device: str | None = ...) -> dict[str, int]:
  """Query current and peak memory statistics for `device`.

  Args:
      device: Optional target device specification string.

  Returns:
      Mapping of memory metric names to byte counts.
  """

__all__ = [
  "COMPILER_DEVICE_EQ",
  "Device",
  "DeviceType",
  "Stream",
  "StreamContext",
  "clear_cache",
  "get_logical_devices",
  "get_memory_info",
  "get_physical_devices",
]
