"""Strict type stubs for `ml_ecosystem_snapshots.exceptions` (v0.0.10)."""

import typing

from ml_ecosystem_snapshots.errors import SnapshotDomainError
from ml_switcheroo_ir.typeclasses.algebra import NonEmpty
from ml_switcheroo_ir.typeclasses.outcome import Result, Validation

_T = typing.TypeVar("_T")

class SnapshotError(Exception):
  """Imperative boundary exception wrapping a typed `SnapshotDomainError` value.

  Attributes:
      domain_error: Structured closed `SnapshotDomainError` ADT payload.
  """

  domain_error: SnapshotDomainError

  def __init__(self, domain_error: SnapshotDomainError) -> None:
    """Initialize `SnapshotError` from a `SnapshotDomainError` variant.

    Args:
        domain_error: Closed `SnapshotDomainError` ADT instance describing the failure.
    """

def to_snapshot_exception(domain_error: SnapshotDomainError) -> SnapshotError:
  """Wrap a pure `SnapshotDomainError` value inside an imperative `SnapshotError`.

  Args:
      domain_error: Closed `SnapshotDomainError` variant.

  Returns:
      Constructed `SnapshotError` carrying `domain_error`.
  """

def raise_snapshot_boundary(res: Result[SnapshotDomainError, _T]) -> _T:
  """Unwrap `Ok(value)` or raise `SnapshotError(res.error)` at an imperative boundary.

  Args:
      res: Total `Result[SnapshotDomainError, _T]` computation outcome.

  Returns:
      Unwrapped success value of type `_T`.

  Raises:
      SnapshotError: When `res` is `Err(domain_error)`.
  """

def raise_validation_boundary(val: Validation[NonEmpty[SnapshotDomainError], _T]) -> _T:
  """Unwrap `Valid(value)` or raise `SnapshotError(val.errors.head)` at an imperative boundary.

  Args:
      val: Applicative `Validation[NonEmpty[SnapshotDomainError], _T]` outcome.

  Returns:
      Unwrapped validated value of type `_T`.

  Raises:
      SnapshotError: When `val` is `Invalid(errors)`, wrapping `errors.head`.
  """

__all__ = [
  "SnapshotError",
  "raise_snapshot_boundary",
  "raise_validation_boundary",
  "to_snapshot_exception",
]
