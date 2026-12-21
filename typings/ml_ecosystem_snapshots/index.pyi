"""Strict type stubs for `ml_ecosystem_snapshots.index` (v0.0.10)."""

import sqlite3
import typing

import pydantic
from ml_ecosystem_snapshots.models import JsonValue

class IndexedSymbolRecord(pydantic.BaseModel):
  """Immutable record for an indexed symbol returned by `search_index` or `lookup_symbol`.

  Attributes:
      api_path: Canonical API path or mnemonic string.
      framework: Framework identifier string.
      kind: Symbol kind string.
      category: Snapshot category key.
      data: Raw symbol payload dictionary.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  api_path: str = ...
  framework: str = ...
  kind: str = ...
  category: str = ...
  data: dict[str, JsonValue] = ...

  @classmethod
  def from_raw_dict(cls, raw: typing.Mapping[str, JsonValue], framework: str = ...) -> IndexedSymbolRecord:
    """Construct an `IndexedSymbolRecord` from a raw JSON symbol dictionary.

    Args:
        raw: Deserialized JSON symbol dictionary.
        framework: Optional framework identifier.

    Returns:
        Populated `IndexedSymbolRecord` instance.
    """

def get_cache_dir() -> str:
  """Retrieve the platform-specific cache directory for `ml_ecosystem_snapshots`.

  Returns:
      Absolute path to the local cache directory.
  """

def get_index_db_path() -> str:
  """Retrieve the path to the ephemeral SQLite index database.

  Returns:
      Absolute path to the index database file.
  """

def compute_file_sha256(file_path: str) -> str:
  """Compute the SHA256 checksum of a file.

  Args:
      file_path: Path to the target file.

  Returns:
      Hexadecimal SHA256 checksum string.
  """

def init_db(db_path: str | None = ...) -> sqlite3.Connection:
  """Initialize the SQLite index database connection and schema.

  Args:
      db_path: Optional path to the database file.

  Returns:
      Open `sqlite3.Connection` with schema initialized.
  """

def get_readonly_connection(db_path: str | None = ...) -> sqlite3.Connection:
  """Open a read-only SQLite connection to the index database with concurrency timeout.

  Args:
      db_path: Optional path to SQLite database.

  Returns:
      Configured read-only `sqlite3.Connection`.
  """

def clean_index_cache(db_path: str | None = ...) -> int:
  """Remove local ephemeral index database and auxiliary journal/WAL files.

  Args:
      db_path: Optional path to SQLite database file.

  Returns:
      Number of removed cache files.
  """

def extract_framework_and_version(file_name: str) -> tuple[str, str]:
  """Extract framework identifier and version string from snapshot filename.

  Args:
      file_name: Filename of the snapshot.

  Returns:
      Tuple of `(framework, version)`.
  """

def index_snapshot_file(json_path: str, conn: sqlite3.Connection) -> int:
  """Index a single snapshot JSON file into the database.

  Args:
      json_path: Path to the snapshot JSON file.
      conn: Open SQLite connection.

  Returns:
      Number of symbols indexed.
  """

def get_available_snapshot_files() -> list[str]:
  """Discover all bundled and locally cached snapshot JSON files.

  Returns:
      List of absolute file paths to discovered JSON files.
  """

def ensure_index(db_path: str | None = ...) -> sqlite3.Connection:
  """Ensure the local SQLite index is initialized and up to date.

  Args:
      db_path: Optional path to the database file.

  Returns:
      Active `sqlite3.Connection` ready for querying.
  """

def search_index(
  query: str,
  framework: str | None = ...,
  version: str | None = ...,
  limit: int = ...,
  db_path: str | None = ...,
) -> list[IndexedSymbolRecord]:
  """Search for operations using the SQLite FTS5 index.

  Args:
      query: Full-text search term or mnemonic.
      framework: Optional framework filter.
      version: Optional version filter.
      limit: Maximum results to return.
      db_path: Optional custom database path.

  Returns:
      List of `IndexedSymbolRecord` instances.
  """

def lookup_symbol(
  framework: str,
  api_path: str,
  version: str | None = ...,
  db_path: str | None = ...,
) -> IndexedSymbolRecord | None:
  """Look up exact symbol definition by framework and API path.

  Args:
      framework: Target framework name.
      api_path: Canonical API path or mnemonic.
      version: Optional framework version.
      db_path: Optional database path.

  Returns:
      `IndexedSymbolRecord` instance, or `None` if not found.
  """

def clear_index(db_path: str | None = ...) -> bool:
  """Clear and delete the local ephemeral index database file.

  Args:
      db_path: Optional database path.

  Returns:
      True if cleared or absent, False if removal failed.
  """
