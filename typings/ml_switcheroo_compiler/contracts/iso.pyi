"""Strict type stubs for `ml_switcheroo_compiler.contracts.iso` (v0.0.4)."""

import dataclasses
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_ir import Codec, Eq, NonEmpty, Result, Validation

A = typing.TypeVar("A")
B = typing.TypeVar("B")
C = typing.TypeVar("C")
WireT = typing.TypeVar("WireT")

@dataclasses.dataclass(frozen=True)
class CheckedIso(typing.Generic[A, B]):
  """Fallible bidirectional isomorphism between `A` and `B` in the `Result` Kleisli category.

  Attributes:
      to_target: Forward arrow `A -> Result[CompilerDomainError, B]`.
      from_target: Inverse arrow `B -> Result[CompilerDomainError, A]`.
  """

  to_target: Callable[[A], Result[CompilerDomainError, B]]
  from_target: Callable[[B], Result[CompilerDomainError, A]]

def identity_checked_iso() -> CheckedIso[A, A]:
  """Return the identity `CheckedIso[A, A]` mapping values to `Ok` unchanged.

  Returns:
      Identity `CheckedIso[A, A]`.
  """

def invert_checked_iso(iso: CheckedIso[A, B]) -> CheckedIso[B, A]:
  """Swap `to_target` and `from_target` of `iso` to form `CheckedIso[B, A]`.

  Args:
      iso: Bidirectional isomorphism from `A` to `B`.

  Returns:
      Inverted `CheckedIso[B, A]`.
  """

def compose_checked_iso(first: CheckedIso[A, B], second: CheckedIso[B, C]) -> CheckedIso[A, C]:
  """Compose `CheckedIso[A, B]` with `CheckedIso[B, C]` into `CheckedIso[A, C]`.

  Args:
      first: First isomorphism `A <-> B`.
      second: Second isomorphism `B <-> C`.

  Returns:
      Composed `CheckedIso[A, C]`.
  """

def codec_to_checked_iso(codec: Codec[WireT, A]) -> CheckedIso[A, WireT]:
  """Lift an `ml-switcheroo-ir` `Codec[WireT, A]` into a `CheckedIso[A, WireT]`.

  Args:
      codec: Wire/domain `Codec[WireT, A]` where `encode: A -> WireT` and `decode: WireT -> Result[CodecError, A]`.

  Returns:
      `CheckedIso[A, WireT]` wrapping decode `CodecError` into `ArchiveCodecFault`.
  """

def verify_checked_iso_laws(
  iso: CheckedIso[A, B],
  eq_a: Eq[A],
  eq_b: Eq[B],
  samples_a: Sequence[A],
  samples_b: Sequence[B],
  label: str = ...,
) -> Validation[NonEmpty[CompilerDomainError], None]:
  """Verify roundtrip isomorphism laws (`from_target . to_target == id_A`, `to_target . from_target == id_B`).

  Args:
      iso: Candidate `CheckedIso[A, B]` under test.
      eq_a: Equivalence witness for domain `A`.
      eq_b: Equivalence witness for codomain `B`.
      samples_a: Representative sample values in `A`.
      samples_b: Representative sample values in `B`.
      label: Subsystem label included in violation diagnostics.

  Returns:
      `Valid(None)` when all roundtrip laws hold, or `Invalid(NonEmpty[CompilerDomainError])`.
  """

__all__ = [
  "CheckedIso",
  "codec_to_checked_iso",
  "compose_checked_iso",
  "identity_checked_iso",
  "invert_checked_iso",
  "verify_checked_iso_laws",
]
