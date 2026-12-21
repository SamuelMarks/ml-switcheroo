"""Strict type stubs for `ml_ecosystem_snapshots.serialization.io` (v0.0.10)."""

import typing

from ml_ecosystem_snapshots.errors import SnapshotDomainError, SnapshotEnvelopeFault
from ml_ecosystem_snapshots.models import (
  JsonValue,
  ScalarValue,
  SnapshotEnvelope,
  WireSerializableProtocol,
)
from ml_ecosystem_snapshots.network_env import CompressionFormat as CompressionFormat
from ml_ecosystem_snapshots.network_env import load_json_data as load_json_data
from ml_ecosystem_snapshots.network_env import parse_compression_format as parse_compression_format
from ml_ecosystem_snapshots.network_env import stream_snapshot_items as stream_snapshot_items
from ml_switcheroo_ir.typeclasses.outcome import Result

def write_snapshot(
  framework_name: str,
  snapshot_data: SnapshotEnvelope | WireSerializableProtocol | typing.Mapping[str, JsonValue],
  output_dir: str,
  compress: str | CompressionFormat | None = ...,
) -> Result[SnapshotDomainError, str]:
  """Write a snapshot dictionary or envelope to disk totally into `Result[SnapshotDomainError, str]`.

  Args:
      framework_name: Framework identifier used in the output filename.
      snapshot_data: `SnapshotEnvelope`, `ProvenSnapshot`, or raw snapshot mapping.
      output_dir: Directory path where the output file should be written.
      compress: Optional compression algorithm (`'none'`, `'gzip'`, `'gz'`, `'zstd'`, `'zst'`).

  Returns:
      `Ok(written_file_path)` on success, or `Err(SnapshotDomainError)` on invalid compression or I/O failure.
  """

def validate_snapshot_envelope(
  snapshot_dict: SnapshotEnvelope | typing.Mapping[str, JsonValue] | ScalarValue,
) -> Result[SnapshotEnvelopeFault, SnapshotEnvelope]:
  """Validate and normalize a snapshot payload totally into `Result[SnapshotEnvelopeFault, SnapshotEnvelope]`.

  Args:
      snapshot_dict: Candidate `SnapshotEnvelope` or raw snapshot dictionary.

  Returns:
      `Ok(SnapshotEnvelope)` if valid, else `Err(SnapshotEnvelopeFault)`.
  """

__all__ = [
  "CompressionFormat",
  "load_json_data",
  "parse_compression_format",
  "stream_snapshot_items",
  "validate_snapshot_envelope",
  "write_snapshot",
]
