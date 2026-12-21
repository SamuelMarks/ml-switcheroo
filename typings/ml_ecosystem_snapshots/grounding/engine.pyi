"""Strict type stubs for `ml_ecosystem_snapshots.grounding.engine` (v0.0.10)."""

import typing_extensions
from ml_ecosystem_snapshots.models import ExtendedGhostRef
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot
from ml_ecosystem_snapshots.serialization.repository import SnapshotRepository
from ml_switcheroo_ir.proofs import AcyclicSortedPhase, GroundedPhase, ProvenGraph
from ml_switcheroo_ir.typeclasses.algebra import NonEmpty
from ml_switcheroo_ir.typeclasses.outcome import Validation
from ml_switcheroo_ir.validation.core import compute_levenshtein as compute_levenshtein
from ml_switcheroo_ir.validation.grounding import GroundingDiagnostic

class GroundingEngine:
  """Thread-safe in-memory cache and symbol resolution engine for anti-hallucination verification.

  Attributes:
      search_dirs: Ordered list of snapshot search directory paths.
  """

  search_dirs: list[str]

  def __init__(
    self,
    base_dirs: list[str] | None = ...,
    repository: SnapshotRepository | None = ...,
    snapshots_dir: str | None = ...,
  ) -> None:
    """Initialize the `GroundingEngine`.

    Args:
        base_dirs: Optional explicit directory paths to search for snapshots.
        repository: Optional shared `SnapshotRepository` instance for cache integration.
        snapshots_dir: Optional single snapshots directory path override.
    """

  @property
  def snapshots_dir(self) -> str | None:
    """Return the configured custom snapshots directory if set.

    Returns:
        Custom snapshots directory path or `None`.
    """

  def has_proven_target(self, target: str) -> bool:
    """Return `True` when `target` was registered from a `ProvenSnapshot`.

    Args:
        target: Framework, dialect, or ISA identifier.

    Returns:
        `True` if `register_proven_snapshot` populated `target`.
    """

  def register_proven_snapshot(
    self,
    snapshot: ProvenSnapshot[EnvelopeAndHydratedPhase],
  ) -> dict[str, ExtendedGhostRef]:
    """Index a hydrated `ProvenSnapshot` into memory without disk I/O or re-hydration.

    Args:
        snapshot: `ProvenSnapshot[EnvelopeAndHydratedPhase]` (or covariant subtype).

    Returns:
        Populated symbol lookup dictionary for `snapshot.target`.
    """

  @classmethod
  def from_proven_snapshot(
    cls,
    snapshot: ProvenSnapshot[EnvelopeAndHydratedPhase],
  ) -> GroundingEngine:
    """Construct an in-memory `GroundingEngine` pre-populated from `snapshot`.

    Args:
        snapshot: `ProvenSnapshot[EnvelopeAndHydratedPhase]` (or covariant subtype).

    Returns:
        Ready-to-query `GroundingEngine` instance.
    """

  def get_loaded_targets(self) -> list[str]:
    """Retrieve the names of all currently loaded targets.

    Returns:
        List of target names.
    """

  def load_target(self, target: str) -> dict[str, ExtendedGhostRef]:
    """Lazily load and index all symbols for a target framework or ISA.

    Args:
        target: Target framework, dialect, or hardware architecture.

    Returns:
        Dictionary mapping symbol keys to hydrated `ExtendedGhostRef` objects.
    """

  def has_symbol(self, target: str, symbol: str) -> bool:
    """Check if a symbol exists within the target ground-truth dataset.

    Args:
        target: Framework, dialect, or ISA identifier.
        symbol: Fully qualified path, mnemonic, or short name.

    Returns:
        True if symbol is present, False otherwise.
    """

  def get_symbol(self, target: str, symbol: str) -> ExtendedGhostRef | None:
    """Retrieve the canonical `ExtendedGhostRef` for a symbol.

    Args:
        target: Framework, dialect, or ISA identifier.
        symbol: Fully qualified path, mnemonic, or short name.

    Returns:
        Matched `ExtendedGhostRef` if found, else `None`.
    """

  def suggest_closest_symbol(
    self,
    target: str,
    typo_candidate: str,
    max_distance: int = ...,
  ) -> str | None:
    """Suggest the closest valid symbol using Levenshtein distance matching.

    Args:
        target: Framework, dialect, or ISA identifier.
        typo_candidate: Ungrounded candidate string.
        max_distance: Maximum allowable edit distance for a suggestion.

    Returns:
        Suggested symbol name, or `None` if no close candidate exists.
    """

  def fuzzy_search_symbol(self, target: str, query: str, top_k: int = ...) -> list[str]:
    """Search symbols in target using fuzzy substring and Levenshtein ranking.

    Args:
        target: Framework, dialect, or ISA identifier.
        query: Substring or partial token to search for.
        top_k: Maximum number of ranked suggestions to return.

    Returns:
        Ranked list of matching symbol identifiers.
    """

GroundingEngineInput: typing_extensions.TypeAlias = GroundingEngine | ProvenSnapshot[EnvelopeAndHydratedPhase] | None

def coerce_grounding_engine(engine: GroundingEngineInput) -> GroundingEngine:
  """Normalize a `GroundingEngineInput` into a concrete `GroundingEngine`.

  Args:
      engine: `GroundingEngine`, `ProvenSnapshot[EnvelopeAndHydratedPhase]`, or `None`.

  Returns:
      Concrete `GroundingEngine` instance.
  """

def ground_proven_graph(
  proven_graph: ProvenGraph[AcyclicSortedPhase],
  snapshot: ProvenSnapshot[EnvelopeAndHydratedPhase],
) -> Validation[NonEmpty[GroundingDiagnostic], ProvenGraph[GroundedPhase]]:
  """Ground every operation in `proven_graph` against `snapshot`, accumulating all diagnostics.

  Args:
      proven_graph: Acyclic topologically sorted `ProvenGraph[AcyclicSortedPhase]` (or covariant subtype).
      snapshot: Hydrated `ProvenSnapshot[EnvelopeAndHydratedPhase]` (or covariant subtype).

  Returns:
      `Valid(ProvenGraph[GroundedPhase])` when all operations are grounded, or
      `Invalid(NonEmpty[GroundingDiagnostic])` accumulating every error diagnostic.
  """

__all__ = [
  "GroundingEngine",
  "GroundingEngineInput",
  "coerce_grounding_engine",
  "compute_levenshtein",
  "ground_proven_graph",
]
