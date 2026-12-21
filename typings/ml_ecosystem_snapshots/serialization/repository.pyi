"""Strict type stubs for `ml_ecosystem_snapshots.serialization.repository` (v0.0.10)."""

import enum
import logging
import typing

import pydantic
import typing_extensions
from ml_ecosystem_snapshots.errors import SnapshotDomainError, SnapshotNotFoundFault
from ml_ecosystem_snapshots.models import JsonValue, WireSerializableProtocol
from ml_switcheroo_ir.schema.ghost import GhostRef, SemanticTier
from ml_switcheroo_ir.typeclasses.outcome import Result

class _CollectorCallableProtocol(typing.Protocol):
  """Protocol for Python framework snapshot collector callables."""

  def __call__(self, category: SemanticTier, include_nonpublic: bool = ...) -> list[GhostRef]:
    """Collect API symbols for a given semantic tier.

    Args:
        category: Semantic category tier to collect.
        include_nonpublic: Whether to include non-public symbols.

    Returns:
        List of collected `GhostRef` items.
    """

class SnapshotSource(str, enum.Enum):
  """Closed enumeration of snapshot resolution origins.

  Attributes:
      BUNDLED_PACKAGE: Snapshot loaded from bundled wheel JSON data.
      CUSTOM_PATH: Snapshot loaded from `ML_SNAPSHOTS_PATH`.
      LOCAL_CACHE: Snapshot loaded from user local cache directory.
      RUNTIME_INTROSPECTION: Snapshot extracted via live runtime introspection.
      NOT_FOUND: Snapshot could not be located.
  """

  BUNDLED_PACKAGE = "bundled_package"
  CUSTOM_PATH = "custom_path"
  LOCAL_CACHE = "local_cache"
  RUNTIME_INTROSPECTION = "runtime_introspection"
  NOT_FOUND = "not_found"

class ResolvedSnapshot(pydantic.BaseModel):
  """Immutable resolved snapshot payload paired with its `SnapshotSource` and version.

  Attributes:
      payload: Categorized snapshot dictionary.
      source: Origin `SnapshotSource` variant.
      version: Resolved snapshot version string (or `'unknown'`).
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  payload: dict[str, JsonValue]
  source: SnapshotSource
  version: str

ExtractedSnapshotPayload: typing_extensions.TypeAlias = (
  Result[SnapshotDomainError, WireSerializableProtocol | dict[str, JsonValue]]
  | WireSerializableProtocol
  | dict[str, JsonValue]
)

class ExtractSnapshotFn(typing.Protocol):
  """Protocol for framework snapshot extraction callables."""

  def __call__(
    self,
    framework_name: str,
    include_nonpublic: bool = ...,
  ) -> ExtractedSnapshotPayload:
    """Extract a framework snapshot dictionary or `Result` of `ProvenSnapshot`.

    Args:
        framework_name: Target framework identifier.
        include_nonpublic: Whether to include non-public symbols.

    Returns:
        Extracted snapshot payload or `Result`.
    """

class SnapshotRuntimeContext:
  """Runtime hooks passed into `load_or_extract_snapshot`.

  Attributes:
      active_extract: Active framework snapshot extractor callable.
      active_collectors: Optional collector registry mapping.
      default_extract_ref: Reference to the default extractor callable.
      anchor_file: Optional anchor file path for bundled snapshot discovery.
      offline_fn: Zero-argument callable returning True in offline mode.
      logger: Optional logger instance for diagnostic logging.
  """

  active_extract: ExtractSnapshotFn | None
  active_collectors: dict[str, _CollectorCallableProtocol] | None
  default_extract_ref: ExtractSnapshotFn | None
  anchor_file: str | None
  offline_fn: typing.Callable[[], bool]
  logger: logging.Logger | None

  def __init__(
    self,
    active_extract: ExtractSnapshotFn | None = ...,
    active_collectors: dict[str, _CollectorCallableProtocol] | None = ...,
    default_extract_ref: ExtractSnapshotFn | None = ...,
    anchor_file: str | None = ...,
    offline_fn: typing.Callable[[], bool] = ...,
    logger: logging.Logger | None = ...,
  ) -> None:
    """Initialize runtime hooks for snapshot loading and extraction.

    Args:
        active_extract: Active framework snapshot extractor callable.
        active_collectors: Optional collector registry mapping.
        default_extract_ref: Reference to the default extractor callable.
        anchor_file: Optional anchor file path for bundled snapshot discovery.
        offline_fn: Zero-argument callable returning True in offline mode.
        logger: Optional logger instance for diagnostic logging.
    """

def clear_snapshot_cache() -> None:
  """Thread-safely clear all entries in the default snapshot cache."""

def get_cached_snapshot(cache_key: str) -> dict[str, JsonValue] | None:
  """Thread-safely retrieve a cached snapshot dictionary by key.

  Args:
      cache_key: Cache key (e.g. `'torch'` or `'torch@2.4.0'`).

  Returns:
      Cached snapshot dictionary or `None` if not present.
  """

def load_or_extract_snapshot(
  framework: str,
  version: str | None = ...,
  prefer_bundled: bool | None = ...,
  active_cache: dict[str, dict[str, JsonValue]] | None = ...,
  runtime_ctx: SnapshotRuntimeContext | None = ...,
) -> dict[str, JsonValue]:
  """Retrieve or build a cached snapshot for a target framework without mutating loaded dicts.

  Args:
      framework: Name of the framework.
      version: Optional framework version.
      prefer_bundled: Optional flag controlling whether bundled on-disk snapshots are checked first.
      active_cache: Optional backing store dictionary.
      runtime_ctx: Optional `SnapshotRuntimeContext` specifying runtime hooks.

  Returns:
      Categorized snapshot dictionary.
  """

class SnapshotLoaderFn(typing.Protocol):
  """Protocol for custom snapshot repository loader callables."""

  def __call__(
    self,
    framework: str,
    version: str | None = ...,
    prefer_bundled: bool | None = ...,
  ) -> dict[str, JsonValue]:
    """Load a categorized snapshot dictionary for `framework`.

    Args:
        framework: Framework name.
        version: Optional version constraint.
        prefer_bundled: Optional bundled-first preference.

    Returns:
        Categorized snapshot dictionary.
    """

class SnapshotRepository:
  """Thread-safe repository managing in-memory framework snapshot caches."""

  def __init__(
    self,
    backing_store: dict[str, dict[str, JsonValue]] | None = ...,
    loader_fn: SnapshotLoaderFn | None = ...,
  ) -> None:
    """Initialize the snapshot repository with a thread lock and backing dictionary.

    Args:
        backing_store: Optional dictionary to store cached snapshots.
        loader_fn: Optional snapshot loader callback.
    """

  @property
  def store(self) -> dict[str, dict[str, JsonValue]]:
    """Return the underlying snapshot dictionary store.

    Returns:
        Mapping from cache key to snapshot dictionary.
    """

  def clear(self) -> None:
    """Clear all cached framework snapshots."""

  def pop(
    self,
    cache_key: str,
    default: dict[str, JsonValue] | None = ...,
  ) -> dict[str, JsonValue] | None:
    """Remove and return a cached snapshot entry by key if present.

    Args:
        cache_key: Cache key.
        default: Optional fallback value when `cache_key` is absent.

    Returns:
        Removed snapshot dictionary or `default`.
    """

  def get(
    self,
    framework: str,
    version: str | None = ...,
    prefer_bundled: bool | None = ...,
  ) -> dict[str, JsonValue]:
    """Retrieve or load a snapshot for a target framework.

    Args:
        framework: Framework name.
        version: Optional version constraint.
        prefer_bundled: Optional flag to prefer bundled snapshots over live introspection.

    Returns:
        Categorized snapshot dictionary.
    """

  def resolve_result(
    self,
    framework: str,
    version: str | None = ...,
    prefer_bundled: bool | None = ...,
  ) -> Result[SnapshotNotFoundFault, ResolvedSnapshot]:
    """Resolve a framework snapshot totally into `Result[SnapshotNotFoundFault, ResolvedSnapshot]`.

    Args:
        framework: Framework name.
        version: Optional version constraint.
        prefer_bundled: Optional flag to prefer bundled snapshots.

    Returns:
        `Ok(ResolvedSnapshot)` when categories are non-empty, else `Err(SnapshotNotFoundFault)`.
    """

  def put(
    self,
    framework: str,
    data: dict[str, JsonValue],
    version: str | None = ...,
  ) -> None:
    """Explicitly insert a snapshot dictionary into the repository cache.

    Args:
        framework: Framework name.
        data: Categorized snapshot dictionary.
        version: Optional version string.
    """

  def preload(
    self,
    framework: str,
    data: dict[str, JsonValue],
    version: str | None = ...,
  ) -> None:
    """Preload a snapshot dictionary into the repository cache for testing or warming.

    Args:
        framework: Framework name.
        data: Categorized snapshot dictionary.
        version: Optional version string.
    """

DEFAULT_SNAPSHOT_REPOSITORY: SnapshotRepository

def resolve_repository_snapshot(
  framework: str,
  version: str | None = ...,
  prefer_bundled: bool | None = ...,
  repository: SnapshotRepository | None = ...,
) -> dict[str, JsonValue]:
  """Resolve a framework snapshot via an explicit `SnapshotRepository` or `DEFAULT_SNAPSHOT_REPOSITORY`.

  Args:
      framework: Target framework identifier.
      version: Optional framework version constraint.
      prefer_bundled: Optional flag to prefer bundled snapshots.
      repository: Optional injected `SnapshotRepository` instance.

  Returns:
      Categorized snapshot dictionary.
  """

__all__ = [
  "DEFAULT_SNAPSHOT_REPOSITORY",
  "ExtractSnapshotFn",
  "ExtractedSnapshotPayload",
  "ResolvedSnapshot",
  "SnapshotLoaderFn",
  "SnapshotRepository",
  "SnapshotRuntimeContext",
  "SnapshotSource",
  "clear_snapshot_cache",
  "get_cached_snapshot",
  "load_or_extract_snapshot",
  "resolve_repository_snapshot",
]
