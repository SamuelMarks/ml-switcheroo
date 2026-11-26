"""Strict type stubs for `ml_switcheroo_compiler.serialization.codecs`."""

import dataclasses

from ml_switcheroo_ir import Codec, Eq

UTF8_BYTES_STR_CODEC: Codec[bytes, str]
TENSOR_MAP_JSON_CODEC: Codec[str, dict[str, tuple[float, ...]]]
TENSOR_MAP_BYTES_CODEC: Codec[bytes, dict[str, tuple[float, ...]]]

@dataclasses.dataclass(frozen=True)
class FrozenTensorArchive:
  """Immutable sorted tensor archive record isomorphic to `dict[str, tuple[float, ...]]`."""

  entries: tuple[tuple[str, tuple[float, ...]], ...]

  @staticmethod
  def from_dict(mapping: dict[str, tuple[float, ...]]) -> FrozenTensorArchive: ...
  def to_dict(self) -> dict[str, tuple[float, ...]]: ...

FROZEN_TENSOR_ARCHIVE_EQ: Eq[FrozenTensorArchive]
FROZEN_TENSOR_ARCHIVE_CODEC: Codec[bytes, FrozenTensorArchive]

__all__ = [
  "FROZEN_TENSOR_ARCHIVE_CODEC",
  "FROZEN_TENSOR_ARCHIVE_EQ",
  "FrozenTensorArchive",
  "TENSOR_MAP_BYTES_CODEC",
  "TENSOR_MAP_JSON_CODEC",
  "UTF8_BYTES_STR_CODEC",
]
