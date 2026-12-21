"""Strict type stubs for `ml_ecosystem_snapshots.errors` (v0.0.10)."""

from dataclasses import dataclass

import typing_extensions
from ml_switcheroo_ir.errors import IrDomainError as IrDomainError
from ml_switcheroo_ir.typeclasses import Pretty as Pretty
from ml_switcheroo_ir.typeclasses.algebra import Eq as Eq
from ml_switcheroo_ir.typeclasses.algebra import NonEmpty as NonEmpty

@dataclass(frozen=True)
class SnapshotNotFoundFault:
  """Missing snapshot file or empty repository lookup variant of `SnapshotDomainError`.

  Attributes:
      target: Requested framework, path, or snapshot identifier.
      version: Optional version tag requested by the caller.
      searched_paths: Ordered tuple of candidate directories inspected.
  """

  target: str
  version: str | None = ...
  searched_paths: tuple[str, ...] = ...

@dataclass(frozen=True)
class SnapshotEnvelopeFault:
  """Envelope, JSON codec, compression, or wire schema failure variant of `SnapshotDomainError`.

  Attributes:
      reason: Human-readable explanation of the envelope or codec failure.
      schema_version: Optional encountered schema version tag.
      details: Optional tuple of structured sub-error detail strings.
  """

  reason: str
  schema_version: str | None = ...
  details: tuple[str, ...] = ...

@dataclass(frozen=True)
class IdentifierValidationFault:
  """Domain `NewType` identifier smart-constructor failure variant of `SnapshotDomainError`.

  Attributes:
      field: Domain identifier type or field name (`FrameworkId`, `SnapshotVersion`, etc.).
      raw_value: Raw unvalidated string rejected by the smart constructor.
      reason: Human-readable validation failure description.
  """

  field: str
  raw_value: str
  reason: str

@dataclass(frozen=True)
class HydrationBatchFault:
  """Accumulated `GhostRef` hydration failure batch variant of `SnapshotDomainError`.

  Attributes:
      category: Category key under which hydration failed.
      reasons: Non-empty batch of individual hydration error messages.
  """

  category: str
  reasons: NonEmpty[str]

@dataclass(frozen=True)
class DeterminismLeakFault:
  """Memory-address leak or `.pyi` stub syntax failure variant of `SnapshotDomainError`.

  Attributes:
      leaked_addresses: Tuple of leaked hex memory address diagnostics.
      stub_syntax_errors: Tuple of `.pyi` stub AST syntax diagnostics.
  """

  leaked_addresses: tuple[str, ...]
  stub_syntax_errors: tuple[str, ...]

@dataclass(frozen=True)
class IntrospectionFault:
  """Live or static Python AST/module introspection failure variant of `SnapshotDomainError`.

  Attributes:
      module_path: Module path, file path, or target representation inspected.
      symbol_name: Optional unqualified or dotted symbol name being inspected.
      reason: Human-readable introspection failure reason.
  """

  module_path: str
  symbol_name: str | None
  reason: str

@dataclass(frozen=True)
class CExtensionParseFault:
  """C-extension, PyBind11, or ATen docstring signature parse failure variant of `SnapshotDomainError`.

  Attributes:
      signature_text: Raw docstring or signature line that failed parsing.
      offset: Optional character offset where parsing failed.
      reason: Human-readable parse failure reason.
  """

  signature_text: str
  offset: int | None
  reason: str

@dataclass(frozen=True)
class ComplianceThresholdFault:
  """Snapshot compliance threshold shortfall variant of `SnapshotDomainError`.

  Attributes:
      actual_score: Computed compliance percentage (`0.0` to `100.0`).
      required_score: Minimum required compliance percentage threshold.
      missing_symbols: Tuple of missing or mismatched API paths.
  """

  actual_score: float
  required_score: float
  missing_symbols: tuple[str, ...] = ...

@dataclass(frozen=True)
class GroundingBatchFault:
  """Accumulated anti-hallucination grounding failure batch variant of `SnapshotDomainError`.

  Attributes:
      ungrounded_ops: Non-empty batch of ungrounded operation diagnostic strings.
  """

  ungrounded_ops: NonEmpty[str]

@dataclass(frozen=True)
class OfflineNetworkFault:
  """Blocked or failed network I/O variant of `SnapshotDomainError`.

  Attributes:
      url: Target URL for the network operation.
      operation: Network operation label or failure reason (`offline_blocked`, `fetch`, etc.).
  """

  url: str
  operation: str

@dataclass(frozen=True)
class UpstreamIrFault:
  """Compositionally embedded Tier-0 `IrDomainError` variant of `SnapshotDomainError`.

  Attributes:
      ir_error: Underlying `ml_switcheroo_ir.errors.IrDomainError` variant.
  """

  ir_error: IrDomainError

SnapshotDomainError: typing_extensions.TypeAlias = (
  SnapshotNotFoundFault
  | SnapshotEnvelopeFault
  | IdentifierValidationFault
  | HydrationBatchFault
  | DeterminismLeakFault
  | IntrospectionFault
  | CExtensionParseFault
  | ComplianceThresholdFault
  | GroundingBatchFault
  | OfflineNetworkFault
  | UpstreamIrFault
)

def format_snapshot_error(err: SnapshotDomainError) -> str:
  """Render any `SnapshotDomainError` variant into a deterministic diagnostic string.

  Args:
      err: Closed `SnapshotDomainError` variant instance.

  Returns:
      Deterministic human-readable error diagnostic message.
  """

SNAPSHOT_DOMAIN_ERROR_EQ: Eq[SnapshotDomainError]
SNAPSHOT_DOMAIN_ERROR_PRETTY: Pretty[SnapshotDomainError]

__all__ = [
  "SNAPSHOT_DOMAIN_ERROR_EQ",
  "SNAPSHOT_DOMAIN_ERROR_PRETTY",
  "CExtensionParseFault",
  "ComplianceThresholdFault",
  "DeterminismLeakFault",
  "GroundingBatchFault",
  "HydrationBatchFault",
  "IdentifierValidationFault",
  "IntrospectionFault",
  "OfflineNetworkFault",
  "SnapshotDomainError",
  "SnapshotEnvelopeFault",
  "SnapshotNotFoundFault",
  "UpstreamIrFault",
  "format_snapshot_error",
]
