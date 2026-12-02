"""Strict type stubs for `ml_switcheroo_compiler.serialization.codecs` (v0.0.4)."""

import dataclasses

from ml_switcheroo_ir import Codec, Eq

UTF8_BYTES_STR_CODEC: Codec[bytes, str]
TENSOR_MAP_JSON_CODEC: Codec[str, dict[str, tuple[float, ...]]]
TENSOR_MAP_BYTES_CODEC: Codec[bytes, dict[str, tuple[float, ...]]]

@dataclasses.dataclass(frozen=True)
class FrozenTensorArchive:
  """Immutable sorted tensor archive record isomorphic to `dict[str, tuple[float, ...]]`.

  Attributes:
      entries: Deterministically sorted `(name, flat_float_tuple)` entries.
  """

  entries: tuple[tuple[str, tuple[float, ...]], ...]

  @staticmethod
  def from_dict(mapping: dict[str, tuple[float, ...]]) -> FrozenTensorArchive:
    """Construct a canonically sorted `FrozenTensorArchive` from `mapping`.

    Args:
        mapping: Parameter name to flattened float tuple dictionary.

    Returns:
        Immutable `FrozenTensorArchive`.
    """

  def to_dict(self) -> dict[str, tuple[float, ...]]:
    """Project this `FrozenTensorArchive` back into a plain `dict`.

    Returns:
        Dictionary mapping parameter names to flattened float tuples.
    """

FROZEN_TENSOR_ARCHIVE_EQ: Eq[FrozenTensorArchive]
FROZEN_TENSOR_ARCHIVE_CODEC: Codec[bytes, FrozenTensorArchive]

__all__ = [
  "FROZEN_TENSOR_ARCHIVE_CODEC",
  "FROZEN_TENSOR_ARCHIVE_EQ",
  "TENSOR_MAP_BYTES_CODEC",
  "TENSOR_MAP_JSON_CODEC",
  "UTF8_BYTES_STR_CODEC",
  "FrozenTensorArchive",
]
