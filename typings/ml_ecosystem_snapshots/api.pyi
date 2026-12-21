"""Strict type stubs for `ml_ecosystem_snapshots.api` (v0.0.10)."""

import typing
from pathlib import Path

from ml_ecosystem_snapshots.errors import SnapshotDomainError
from ml_ecosystem_snapshots.network_env import CompressionFormat
from ml_ecosystem_snapshots.proofs import EnvelopeValidPhase, ProvenSnapshot
from ml_ecosystem_snapshots.registry import COLLECTOR_REGISTRY as COLLECTOR_REGISTRY
from ml_ecosystem_snapshots.registry import FRAMEWORK_COLLECTORS as FRAMEWORK_COLLECTORS
from ml_ecosystem_snapshots.registry import FRAMEWORK_PROVENANCE_METADATA as FRAMEWORK_PROVENANCE_METADATA
from ml_ecosystem_snapshots.registry import CollectorFn as CollectorFn
from ml_ecosystem_snapshots.registry import ProvenanceMetadata as ProvenanceMetadata
from ml_ecosystem_snapshots.registry import get_available_frameworks as get_available_frameworks
from ml_ecosystem_snapshots.registry import make_lazy_collector as make_lazy_collector
from ml_ecosystem_snapshots.serialization.io import validate_snapshot_envelope as validate_snapshot_envelope
from ml_ecosystem_snapshots.serialization.io import write_snapshot as write_snapshot
from ml_switcheroo_ir.schema.ghost import GhostRef
from ml_switcheroo_ir.typeclasses.algebra import NonEmpty
from ml_switcheroo_ir.typeclasses.outcome import Result, Validation

def extract_version_with_griffe(module_name: str) -> str | None:
  """Extract `__version__` statically from a module using Griffe.

  Args:
      module_name: Dotted module name to inspect.

  Returns:
      Extracted version string with quotes stripped, or `None` if unavailable.
  """

def get_pkg_version(package_name: str) -> str:
  """Safely retrieve the installed or pinned version of a framework package.

  Args:
      package_name: Name of the framework or pip package.

  Returns:
      Version string, or `'unknown'` if not installed.
  """

def consolidate_aliases(refs: typing.Sequence[GhostRef]) -> tuple[GhostRef, ...]:
  """Purely consolidate structurally identical `GhostRef`s via `GHOST_REF_CONSOLIDATION_SEMIGROUP`.

  Args:
      refs: Sequence of `GhostRef` objects.

  Returns:
      Immutable tuple of consolidated `GhostRef` clones.
  """

def extract_snapshot(
  framework_name: str,
  include_nonpublic: bool = ...,
) -> Result[SnapshotDomainError, ProvenSnapshot[EnvelopeValidPhase]]:
  """Extract and prove an envelope-valid snapshot for `framework_name` totally into `Result`.

  Args:
      framework_name: Framework identifier.
      include_nonpublic: Whether to include non-public APIs.

  Returns:
      `Ok(ProvenSnapshot[EnvelopeValidPhase])` on success, else `Err(SnapshotDomainError)`.
  """

def extract_snapshot_isolated(
  framework: str,
  include_nonpublic: bool = ...,
  timeout: int = ...,
) -> Result[SnapshotDomainError, ProvenSnapshot[EnvelopeValidPhase]]:
  """Extract a framework snapshot in an isolated child subprocess totally into `Result`.

  Args:
      framework: Name of the framework to extract.
      include_nonpublic: Whether to include non-public APIs.
      timeout: Subprocess timeout in seconds.

  Returns:
      `Ok(ProvenSnapshot[EnvelopeValidPhase])` on success, else `Err(SnapshotDomainError)`.
  """

def extract_all_snapshots(
  include_nonpublic: bool = ...,
  isolated: bool = ...,
  output_dir: str | None = ...,
  frameworks: typing.Sequence[str] | None = ...,
  compress: str | CompressionFormat | None = ...,
) -> Validation[NonEmpty[SnapshotDomainError], dict[str, ProvenSnapshot[EnvelopeValidPhase]]]:
  """Extract snapshots across frameworks, accumulating errors into `NonEmpty`.

  Args:
      include_nonpublic: Whether to include non-public APIs.
      isolated: Whether to execute each framework extraction in an isolated subprocess.
      output_dir: Optional directory to write extracted snapshots to disk.
      frameworks: Optional explicit subset of framework identifiers to extract.
      compress: Optional compression format when `output_dir` is set.

  Returns:
      `Valid(dict[framework, ProvenSnapshot[EnvelopeValidPhase]])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def load_framework_aliases(path: Path | None = ...) -> Result[SnapshotDomainError, dict[str, str]]:
  """Load canonical short framework import aliases (`jnp -> jax.numpy`, `nn -> torch.nn`, etc.).

  Args:
      path: Optional explicit path override; defaults to bundled `snapshots/aliases.json`.

  Returns:
      `Ok(dict[str, str])` mapping short alias names to canonical module paths, or `Err(SnapshotDomainError)`.
  """

def load_priority_scores(path: Path | None = ...) -> Result[SnapshotDomainError, dict[str, int]]:
  """Load base abstract-operation priority overrides from bundled `snapshots/priority_scores.json`.

  Args:
      path: Optional explicit path override; defaults to bundled `snapshots/priority_scores.json`.

  Returns:
      `Ok(dict[str, int])` mapping abstract operation IDs to score adjustments, or `Err(SnapshotDomainError)`.
  """

__all__ = [
  "COLLECTOR_REGISTRY",
  "FRAMEWORK_COLLECTORS",
  "FRAMEWORK_PROVENANCE_METADATA",
  "CollectorFn",
  "ProvenanceMetadata",
  "consolidate_aliases",
  "extract_all_snapshots",
  "extract_snapshot",
  "extract_snapshot_isolated",
  "extract_version_with_griffe",
  "get_available_frameworks",
  "get_pkg_version",
  "load_framework_aliases",
  "load_priority_scores",
  "make_lazy_collector",
  "validate_snapshot_envelope",
  "write_snapshot",
]
