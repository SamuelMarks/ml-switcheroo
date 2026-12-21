"""Strict type stubs for `ml_ecosystem_snapshots.diff` (v0.0.10)."""

import enum
import typing

import pydantic
import typing_extensions
from ml_ecosystem_snapshots.models import JsonValue, ScalarValue, WireSerializableProtocol
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot
from ml_switcheroo_ir.schema.ghost import SnapshotEnvelope

class SignatureChangeKind(str, enum.Enum):
  """Closed classification of symbol signature evolution between two snapshots.

  Attributes:
      UNCHANGED: No signature or metadata changes detected.
      NON_BREAKING: Backwards-compatible signature evolution.
      BREAKING: Backwards-incompatible signature or metadata change.
  """

  UNCHANGED = "unchanged"
  NON_BREAKING = "non_breaking"
  BREAKING = "breaking"

class DiffResult(pydantic.BaseModel):
  """Deeply immutable result of diffing two snapshots.

  Attributes:
      added: Tuple of added `api_path` strings.
      removed: Tuple of removed `api_path` strings.
      signature_changed: Tuple of `api_path` strings with changed signatures.
      breaking_signature_changed: Tuple of `api_path` strings with breaking signature changes.
      non_breaking_signature_changed: Tuple of `api_path` strings with non-breaking signature changes.
      metadata_changed: Mapping of top-level metadata differences `(old_value, new_value)`.
      deprecated_capabilities: Tuple of deprecated or removed microarchitecture capabilities.
      overloads_changed: Tuple of `api_path` strings with modified, added, or removed overloads.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  added: tuple[str, ...] = ...
  removed: tuple[str, ...] = ...
  signature_changed: tuple[str, ...] = ...
  breaking_signature_changed: tuple[str, ...] = ...
  non_breaking_signature_changed: tuple[str, ...] = ...
  metadata_changed: dict[str, tuple[str | None, str | None]] = ...
  deprecated_capabilities: tuple[str, ...] = ...
  overloads_changed: tuple[str, ...] = ...

DiffableSnapshotInput: typing_extensions.TypeAlias = (
  ProvenSnapshot[EnvelopeAndHydratedPhase]
  | SnapshotEnvelope
  | WireSerializableProtocol
  | typing.Mapping[str, JsonValue]
  | typing.Sequence[typing.Mapping[str, JsonValue]]
  | ScalarValue
)

def diff_snapshots(
  snap1: DiffableSnapshotInput,
  snap2: DiffableSnapshotInput,
) -> DiffResult:
  """Purely diff two snapshots into a frozen `DiffResult`.

  Args:
      snap1: Older snapshot envelope, `ProvenSnapshot`, dict, or list.
      snap2: Newer snapshot envelope, `ProvenSnapshot`, dict, or list.

  Returns:
      Frozen `DiffResult` containing sorted immutable change tuples.
  """

def generate_changelog(diff: DiffResult) -> str:
  """Purely render a markdown changelog string from a `DiffResult`.

  Args:
      diff: Frozen `DiffResult` instance to format.

  Returns:
      Markdown-formatted changelog report.
  """

__all__ = [
  "DiffResult",
  "DiffableSnapshotInput",
  "SignatureChangeKind",
  "diff_snapshots",
  "generate_changelog",
]
