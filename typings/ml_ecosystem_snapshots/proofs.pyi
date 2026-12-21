"""Strict type stubs for `ml_ecosystem_snapshots.proofs` (v0.0.10)."""

import typing
from pathlib import Path

import pydantic
from ml_ecosystem_snapshots.compliance.models import NamespaceAlignmentRule
from ml_ecosystem_snapshots.errors import SnapshotDomainError
from ml_ecosystem_snapshots.errors import SnapshotEnvelopeFault as SnapshotEnvelopeFault
from ml_ecosystem_snapshots.identifiers import CategoryName, FrameworkId, SnapshotVersion
from ml_ecosystem_snapshots.models import JsonValue, ScalarValue
from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef, GhostRef, SnapshotEnvelope
from ml_switcheroo_ir.typeclasses.algebra import NonEmpty
from ml_switcheroo_ir.typeclasses.outcome import Validation
from ml_switcheroo_ir.typeclasses.outcome import from_error_sequence as from_error_sequence

class EnvelopeValidPhase:
  """Phantom phase tag witnessing a validated v2.0.0 `SnapshotEnvelope`."""

class HydratedRefsPhase:
  """Phantom phase tag witnessing full `ExtendedGhostRef` hydration across every category."""

class DeterminismVerifiedPhase:
  """Phantom phase tag witnessing zero memory-address leaks and valid `.pyi` stub syntax."""

class ComplianceVerifiedPhase:
  """Phantom phase tag witnessing compliance score at or above a required threshold."""

class EnvelopeAndHydratedPhase(EnvelopeValidPhase, HydratedRefsPhase):
  """Cumulative phase witnessing both `EnvelopeValidPhase` and `HydratedRefsPhase`."""

class DeterministicSnapshotPhase(EnvelopeAndHydratedPhase, DeterminismVerifiedPhase):
  """Cumulative phase witnessing envelope validity, hydrated refs, and determinism."""

class FullyCertifiedSnapshotPhase(DeterministicSnapshotPhase, ComplianceVerifiedPhase):
  """Cumulative phase witnessing envelope, hydration, determinism, and compliance certification."""

_SnapshotPhaseT_co = typing.TypeVar("_SnapshotPhaseT_co", covariant=True)

class ProvenSnapshot(pydantic.BaseModel, typing.Generic[_SnapshotPhaseT_co]):
  """Deeply immutable proof-carrying wrapper around a `SnapshotEnvelope`.

  Attributes:
      target: Validated `FrameworkId` target identifier.
      version: Validated `SnapshotVersion` tag.
      envelope: Deep-copied `SnapshotEnvelope` payload.
      hydrated_categories: Deterministically ordered tuple of `(CategoryName, tuple[ExtendedGhostRef, ...])`.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  target: FrameworkId
  version: SnapshotVersion
  envelope: SnapshotEnvelope
  hydrated_categories: tuple[tuple[CategoryName, tuple[ExtendedGhostRef, ...]], ...] = ...

  def category_dict(self) -> dict[str, tuple[ExtendedGhostRef, ...]]:
    """Project hydrated categories into a fresh dictionary keyed by category string.

    Returns:
        Fresh mapping of category name to immutable tuple of `ExtendedGhostRef`.
    """

  def all_refs(self) -> tuple[ExtendedGhostRef, ...]:
    """Flatten all hydrated `ExtendedGhostRef` entries in deterministic category order.

    Returns:
        Immutable tuple of every hydrated `ExtendedGhostRef` in the snapshot.
    """

  def to_wire_dict(self) -> dict[str, JsonValue]:
    """Project the underlying `SnapshotEnvelope` into a JSON-serializable wire dict.

    Returns:
        JSON-serializable dictionary omitting `None` optional metadata fields.
    """

def prove_envelope_valid(
  raw: SnapshotEnvelope | typing.Mapping[str, JsonValue] | ScalarValue,
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[EnvelopeValidPhase]]:
  """Validate `raw` and mint a `ProvenSnapshot[EnvelopeValidPhase]` witness on success.

  Args:
      raw: Candidate `SnapshotEnvelope` or raw snapshot dictionary.

  Returns:
      `Valid(ProvenSnapshot[EnvelopeValidPhase])` if valid, else `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def upgrade_to_hydrated(
  proven: ProvenSnapshot[EnvelopeValidPhase],
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[EnvelopeAndHydratedPhase]]:
  """Upgrade `ProvenSnapshot[EnvelopeValidPhase]` to cumulative `EnvelopeAndHydratedPhase`.

  Args:
      proven: Envelope-validated snapshot witness.

  Returns:
      `Valid(ProvenSnapshot[EnvelopeAndHydratedPhase])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def prove_hydrated_refs(
  proven: ProvenSnapshot[EnvelopeValidPhase],
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[EnvelopeAndHydratedPhase]]:
  """Hydrate every category in `proven`, returning cumulative `EnvelopeAndHydratedPhase`.

  Args:
      proven: Envelope-validated snapshot witness.

  Returns:
      `Valid(ProvenSnapshot[EnvelopeAndHydratedPhase])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def upgrade_to_deterministic(
  proven: ProvenSnapshot[EnvelopeAndHydratedPhase],
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[DeterministicSnapshotPhase]]:
  """Upgrade `ProvenSnapshot[EnvelopeAndHydratedPhase]` to cumulative `DeterministicSnapshotPhase`.

  Args:
      proven: Envelope-valid and hydrated snapshot witness.

  Returns:
      `Valid(ProvenSnapshot[DeterministicSnapshotPhase])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def prove_determinism_verified(
  proven: ProvenSnapshot[HydratedRefsPhase],
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[DeterministicSnapshotPhase]]:
  """Verify determinism on a hydrated snapshot, returning cumulative `DeterministicSnapshotPhase`.

  Args:
      proven: Hydrated snapshot witness.

  Returns:
      `Valid(ProvenSnapshot[DeterministicSnapshotPhase])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def prove_compliance_verified(
  proven: ProvenSnapshot[HydratedRefsPhase],
  target_refs: typing.Sequence[GhostRef],
  min_score: float = ...,
  strict_c_extensions: bool = ...,
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[FullyCertifiedSnapshotPhase]]:
  """Verify compliance against `target_refs` at or above `min_score`.

  Args:
      proven: Hydrated snapshot witness serving as the reference contract.
      target_refs: Extracted target `GhostRef` sequence under audit.
      min_score: Minimum acceptable compliance percentage (`0.0` to `100.0`).
      strict_c_extensions: Whether opaque C-extension signatures fail signature checks.

  Returns:
      `Valid(ProvenSnapshot[FullyCertifiedSnapshotPhase])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def upgrade_to_compliance_certified(
  proven: ProvenSnapshot[DeterministicSnapshotPhase],
  source_dir: Path,
  min_score: float = ...,
  *,
  target_prefix: str = ...,
  alignment_rule: NamespaceAlignmentRule | None = ...,
  strict_c_extensions: bool = ...,
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[FullyCertifiedSnapshotPhase]]:
  """Upgrade `ProvenSnapshot[DeterministicSnapshotPhase]` to `FullyCertifiedSnapshotPhase`.

  Args:
      proven: Deterministic snapshot witness serving as the reference contract.
      source_dir: Filesystem path to the target Python package directory or `.py` file.
      min_score: Minimum acceptable compliance percentage (`0.0` to `100.0`).
      target_prefix: Optional explicit target module prefix.
      alignment_rule: Optional explicit `NamespaceAlignmentRule`.
      strict_c_extensions: Whether opaque C-extension signatures fail signature checks.

  Returns:
      `Valid(ProvenSnapshot[FullyCertifiedSnapshotPhase])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

def certify_snapshot_pipeline(
  raw: SnapshotEnvelope | typing.Mapping[str, JsonValue] | ScalarValue,
  source_dir: Path,
  min_score: float = ...,
  *,
  target_prefix: str = ...,
  alignment_rule: NamespaceAlignmentRule | None = ...,
  strict_c_extensions: bool = ...,
) -> Validation[NonEmpty[SnapshotDomainError], ProvenSnapshot[FullyCertifiedSnapshotPhase]]:
  """Execute the full 4-stage snapshot certification pipeline from raw input to `FullyCertifiedSnapshotPhase`.

  Args:
      raw: Candidate `SnapshotEnvelope` or raw snapshot dictionary.
      source_dir: Filesystem path to the target Python package directory or `.py` file.
      min_score: Minimum acceptable compliance percentage (`0.0` to `100.0`).
      target_prefix: Optional explicit target module prefix.
      alignment_rule: Optional explicit `NamespaceAlignmentRule`.
      strict_c_extensions: Whether opaque C-extension signatures fail signature checks.

  Returns:
      `Valid(ProvenSnapshot[FullyCertifiedSnapshotPhase])` or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

__all__ = [
  "ComplianceVerifiedPhase",
  "DeterminismVerifiedPhase",
  "DeterministicSnapshotPhase",
  "EnvelopeAndHydratedPhase",
  "EnvelopeValidPhase",
  "FullyCertifiedSnapshotPhase",
  "HydratedRefsPhase",
  "ProvenSnapshot",
  "SnapshotEnvelopeFault",
  "certify_snapshot_pipeline",
  "from_error_sequence",
  "prove_compliance_verified",
  "prove_determinism_verified",
  "prove_envelope_valid",
  "prove_hydrated_refs",
  "upgrade_to_compliance_certified",
  "upgrade_to_deterministic",
  "upgrade_to_hydrated",
]
