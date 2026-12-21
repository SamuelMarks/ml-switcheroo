"""Strict type stubs for `ml_ecosystem_snapshots.network_env` (v0.0.10)."""

import enum
import typing
from pathlib import Path

from ml_ecosystem_snapshots.errors import SnapshotDomainError
from ml_ecosystem_snapshots.models import JsonValue
from ml_switcheroo_ir.typeclasses.outcome import Result

ZSTD_MAGIC_HEADER: bytes

class CompressionFormat(str, enum.Enum):
  """Closed enumeration of supported snapshot compression codecs.

  Attributes:
      NONE: Uncompressed UTF-8 JSON format.
      GZIP: Gzip-compressed `.json.gz` format.
      ZSTD: Zstandard-compressed `.json.zst` format.
  """

  NONE = "none"
  GZIP = "gzip"
  ZSTD = "zstd"

def parse_compression_format(
  raw: str | CompressionFormat | None,
) -> Result[SnapshotDomainError, CompressionFormat]:
  """Parse an optional compression label into a closed `CompressionFormat` variant.

  Args:
      raw: Optional compression format string or `CompressionFormat` enum.

  Returns:
      `Ok(CompressionFormat)` if recognized, else `Err(SnapshotEnvelopeFault)`.
  """

@typing.runtime_checkable
class ZstdCompressorProtocol(typing.Protocol):
  """Protocol for a Zstandard compressor instance."""

  def compress(self, data: bytes) -> bytes:
    """Compress raw bytes.

    Args:
        data: Uncompressed byte buffer.

    Returns:
        Compressed byte buffer.
    """

@typing.runtime_checkable
class ZstdDecompressorProtocol(typing.Protocol):
  """Protocol for a Zstandard decompressor instance."""

  def decompress(self, data: bytes) -> bytes:
    """Decompress zstd-compressed bytes.

    Args:
        data: Compressed byte buffer.

    Returns:
        Decompressed byte buffer.
    """

@typing.runtime_checkable
class ZstdModuleProtocol(typing.Protocol):
  """Protocol for the `zstandard` compression module.

  Attributes:
      ZstdCompressor: Zero-argument callable constructing a `ZstdCompressorProtocol`.
      ZstdDecompressor: Zero-argument callable constructing a `ZstdDecompressorProtocol`.
  """

  ZstdCompressor: typing.Callable[[], ZstdCompressorProtocol]
  ZstdDecompressor: typing.Callable[[], ZstdDecompressorProtocol]

def is_offline_mode() -> bool:
  """Check if offline mode is explicitly enabled via environment variable.

  Returns:
      True if `ML_SNAPSHOTS_OFFLINE` is set to a truthy value.
  """

def get_custom_snapshots_paths() -> tuple[str, ...]:
  """Retrieve custom snapshot directory paths configured via environment variables.

  Returns:
      Immutable tuple of directory paths specified in `ML_SNAPSHOTS_PATH`.
  """

def load_zstandard_module() -> Result[SnapshotDomainError, ZstdModuleProtocol]:
  """Import and validate the optional `zstandard` compression module without raising.

  Returns:
      `Ok(ZstdModuleProtocol)` if available and valid, else `Err(SnapshotEnvelopeFault)`.
  """

def load_json_data(file_path: str | Path) -> Result[SnapshotDomainError, JsonValue]:
  """Load JSON data totally from a plain `.json`, `.json.gz`, or `.json.zst` file.

  Args:
      file_path: Absolute or relative path to the snapshot file.

  Returns:
      `Ok(JsonValue)` on success, or `Err(SnapshotDomainError)` on I/O, compression, or decode failure.
  """

def stream_snapshot_items(
  file_path: str | Path,
) -> typing.Iterator[dict[str, JsonValue]]:
  """Iteratively yield items from a snapshot manifest to minimize memory overhead.

  Args:
      file_path: Absolute or relative path to the snapshot file.

  Returns:
      Iterator yielding individual item dictionaries from `categories` or `items`.
  """

def fetch_url(url: str, timeout: int = ..., strict_offline: bool = ...) -> Result[SnapshotDomainError, str]:
  """Fetch UTF-8 content from a URL totally into a `Result[SnapshotDomainError, str]`.

  Args:
      url: Target HTTP/HTTPS URL to fetch.
      timeout: Timeout in seconds.
      strict_offline: Preserved offline enforcement flag.

  Returns:
      `Ok(decoded_text)` on success, or `Err(OfflineNetworkFault)` when offline or failed.
  """

__all__ = [
  "ZSTD_MAGIC_HEADER",
  "CompressionFormat",
  "ZstdCompressorProtocol",
  "ZstdDecompressorProtocol",
  "ZstdModuleProtocol",
  "fetch_url",
  "get_custom_snapshots_paths",
  "is_offline_mode",
  "load_json_data",
  "load_zstandard_module",
  "parse_compression_format",
  "stream_snapshot_items",
]
