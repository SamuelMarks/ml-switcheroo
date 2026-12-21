"""Strict type stubs for `ml_ecosystem_snapshots.serialization.hydration` (v0.0.10)."""

import typing

import typing_extensions
from ml_ecosystem_snapshots.errors import SnapshotDomainError, SnapshotEnvelopeFault
from ml_ecosystem_snapshots.models import JsonValue, ScalarValue
from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef, GhostParam
from ml_switcheroo_ir.typeclasses.algebra import NonEmpty
from ml_switcheroo_ir.typeclasses.outcome import Result, Validation

HydratableInput: typing_extensions.TypeAlias = (
  typing.Mapping[str, JsonValue | typing.Sequence[JsonValue | GhostParam]] | ScalarValue
)

def hydrate_ghost_ref(
  data: HydratableInput,
) -> Result[SnapshotEnvelopeFault, ExtendedGhostRef]:
  """Hydrate a dictionary payload totally into `Result[SnapshotEnvelopeFault, ExtendedGhostRef]`.

  Args:
      data: Dictionary representation of a ghost reference.

  Returns:
      `Ok(ExtendedGhostRef)` on valid schema, else `Err(SnapshotEnvelopeFault)`.
  """

def hydrate_ghost_refs(
  items: typing.Sequence[HydratableInput],
) -> Validation[NonEmpty[SnapshotDomainError], tuple[ExtendedGhostRef, ...]]:
  """Hydrate a sequence of raw payloads, accumulating all schema errors into `NonEmpty`.

  Args:
      items: Sequence of raw `GhostRef` dictionary payloads.

  Returns:
      `Valid(tuple[ExtendedGhostRef, ...])` when every item succeeds, or `Invalid(NonEmpty[SnapshotDomainError])`.
  """

__all__ = [
  "HydratableInput",
  "hydrate_ghost_ref",
  "hydrate_ghost_refs",
]
