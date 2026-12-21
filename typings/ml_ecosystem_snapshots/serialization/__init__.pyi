"""Strict type stubs for `ml_ecosystem_snapshots.serialization` (v0.0.10)."""

from ml_ecosystem_snapshots.network_env import CompressionFormat as CompressionFormat
from ml_ecosystem_snapshots.network_env import parse_compression_format as parse_compression_format
from ml_ecosystem_snapshots.serialization.hydration import HydratableInput as HydratableInput
from ml_ecosystem_snapshots.serialization.hydration import hydrate_ghost_ref as hydrate_ghost_ref
from ml_ecosystem_snapshots.serialization.hydration import hydrate_ghost_refs as hydrate_ghost_refs
from ml_ecosystem_snapshots.serialization.io import load_json_data as load_json_data
from ml_ecosystem_snapshots.serialization.io import stream_snapshot_items as stream_snapshot_items
from ml_ecosystem_snapshots.serialization.io import validate_snapshot_envelope as validate_snapshot_envelope
from ml_ecosystem_snapshots.serialization.io import write_snapshot as write_snapshot
from ml_ecosystem_snapshots.serialization.repository import ResolvedSnapshot as ResolvedSnapshot
from ml_ecosystem_snapshots.serialization.repository import SnapshotRepository as SnapshotRepository
from ml_ecosystem_snapshots.serialization.repository import SnapshotSource as SnapshotSource

__all__ = [
  "CompressionFormat",
  "HydratableInput",
  "ResolvedSnapshot",
  "SnapshotRepository",
  "SnapshotSource",
  "hydrate_ghost_ref",
  "hydrate_ghost_refs",
  "load_json_data",
  "parse_compression_format",
  "stream_snapshot_items",
  "validate_snapshot_envelope",
  "write_snapshot",
]
