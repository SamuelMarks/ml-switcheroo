"""Strict type stubs for `ml_ecosystem_snapshots.typeclasses` (v0.0.10)."""

import typing

from ml_ecosystem_snapshots.compliance.models import (
  ComplianceScoreReport,
  NamespaceAlignmentRule,
  SnippetComplianceReport,
)
from ml_ecosystem_snapshots.diff import DiffResult
from ml_ecosystem_snapshots.grounding.models import CodeBlockCheckResult
from ml_switcheroo_ir.compliance import FILE_COMPLIANCE_MONOID as FILE_COMPLIANCE_MONOID
from ml_switcheroo_ir.compliance import FileComplianceResult as FileComplianceResult
from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef, GhostRef, SnapshotEnvelope
from ml_switcheroo_ir.typeclasses import BOOL_ALL_MONOID as BOOL_ALL_MONOID
from ml_switcheroo_ir.typeclasses import BOOL_ANY_MONOID as BOOL_ANY_MONOID
from ml_switcheroo_ir.typeclasses import INT_SUM_MONOID as INT_SUM_MONOID
from ml_switcheroo_ir.typeclasses import BoundedLattice as BoundedLattice
from ml_switcheroo_ir.typeclasses import Codec as Codec
from ml_switcheroo_ir.typeclasses import CodecError as CodecError
from ml_switcheroo_ir.typeclasses import Endo as Endo
from ml_switcheroo_ir.typeclasses import EndoRewrite as EndoRewrite
from ml_switcheroo_ir.typeclasses import Eq as Eq
from ml_switcheroo_ir.typeclasses import Err as Err
from ml_switcheroo_ir.typeclasses import HashableWitness as HashableWitness
from ml_switcheroo_ir.typeclasses import Invalid as Invalid
from ml_switcheroo_ir.typeclasses import JsonCodec as JsonCodec
from ml_switcheroo_ir.typeclasses import Monoid as Monoid
from ml_switcheroo_ir.typeclasses import NonEmpty as NonEmpty
from ml_switcheroo_ir.typeclasses import Ok as Ok
from ml_switcheroo_ir.typeclasses import Ord as Ord
from ml_switcheroo_ir.typeclasses import Ordering as Ordering
from ml_switcheroo_ir.typeclasses import Pretty as Pretty
from ml_switcheroo_ir.typeclasses import RecursiveFold as RecursiveFold
from ml_switcheroo_ir.typeclasses import Result as Result
from ml_switcheroo_ir.typeclasses import Semigroup as Semigroup
from ml_switcheroo_ir.typeclasses import Valid as Valid
from ml_switcheroo_ir.typeclasses import Validation as Validation
from ml_switcheroo_ir.typeclasses import and_then as and_then
from ml_switcheroo_ir.typeclasses import ap_validation as ap_validation
from ml_switcheroo_ir.typeclasses import collect_unit_validations_ne as collect_unit_validations_ne
from ml_switcheroo_ir.typeclasses import endo_monoid as endo_monoid
from ml_switcheroo_ir.typeclasses import fold_result as fold_result
from ml_switcheroo_ir.typeclasses import fold_validation as fold_validation
from ml_switcheroo_ir.typeclasses import from_error_sequence as from_error_sequence
from ml_switcheroo_ir.typeclasses import frozenset_union_monoid as frozenset_union_monoid
from ml_switcheroo_ir.typeclasses import invalid_one as invalid_one
from ml_switcheroo_ir.typeclasses import map_err as map_err
from ml_switcheroo_ir.typeclasses import map_result as map_result
from ml_switcheroo_ir.typeclasses import map_validation as map_validation
from ml_switcheroo_ir.typeclasses import map_validation_err as map_validation_err
from ml_switcheroo_ir.typeclasses import nonempty_eq as nonempty_eq
from ml_switcheroo_ir.typeclasses import nonempty_hash as nonempty_hash
from ml_switcheroo_ir.typeclasses import nonempty_ord as nonempty_ord
from ml_switcheroo_ir.typeclasses import nonempty_pretty as nonempty_pretty
from ml_switcheroo_ir.typeclasses import nonempty_semigroup as nonempty_semigroup
from ml_switcheroo_ir.typeclasses import partition_results as partition_results
from ml_switcheroo_ir.typeclasses import raise_on_err as raise_on_err
from ml_switcheroo_ir.typeclasses import result_to_validation as result_to_validation
from ml_switcheroo_ir.typeclasses import traverse_result as traverse_result
from ml_switcheroo_ir.typeclasses import traverse_validation as traverse_validation
from ml_switcheroo_ir.typeclasses import traverse_validation_ne as traverse_validation_ne
from ml_switcheroo_ir.typeclasses import tuple_monoid as tuple_monoid
from ml_switcheroo_ir.typeclasses import validation_ne_to_tuple as validation_ne_to_tuple
from ml_switcheroo_ir.typeclasses import validation_to_result as validation_to_result
from ml_switcheroo_ir.typeclasses import validation_tuple_to_ne as validation_tuple_to_ne
from ml_switcheroo_ir.typeclasses import value_or as value_or

DIFF_RESULT_EQ: typing.Final[Eq[DiffResult]]
DIFF_RESULT_SEMIGROUP: typing.Final[Semigroup[DiffResult]]
DIFF_RESULT_MONOID: typing.Final[Monoid[DiffResult]]

COMPLIANCE_REPORT_EQ: typing.Final[Eq[ComplianceScoreReport]]
COMPLIANCE_REPORT_MONOID: typing.Final[Monoid[ComplianceScoreReport]]

SNIPPET_REPORT_EQ: typing.Final[Eq[SnippetComplianceReport]]
SNIPPET_REPORT_MONOID: typing.Final[Monoid[SnippetComplianceReport]]

CODE_BLOCK_RESULT_EQ: typing.Final[Eq[CodeBlockCheckResult]]
CODE_BLOCK_RESULT_MONOID: typing.Final[Monoid[CodeBlockCheckResult]]

def ghost_ref_canonical_key(ref: GhostRef) -> tuple[str, ...]:
  """Compute a pure structural signature key for `GhostRef` alias consolidation.

  Args:
      ref: `GhostRef` or `ExtendedGhostRef` instance.

  Returns:
      Deterministic hashable key tuple ignoring `api_path`, `aliases`, and `is_public`.
  """

GHOST_REF_CANONICAL_EQ: typing.Final[Eq[GhostRef]]
GHOST_REF_CANONICAL_HASH: typing.Final[HashableWitness[GhostRef]]
GHOST_REF_CONSOLIDATION_SEMIGROUP: typing.Final[Semigroup[GhostRef]]

SNAPSHOT_ENVELOPE_JSON_CODEC: typing.Final[JsonCodec[SnapshotEnvelope]]
GHOST_REF_JSON_CODEC: typing.Final[JsonCodec[ExtendedGhostRef]]

DIFF_CHANGELOG_PRETTY: typing.Final[Pretty[DiffResult]]
STUB_MODULE_PRETTY: typing.Final[Pretty[SnapshotEnvelope]]
TYPE_STR_SANITIZE_ENDO: typing.Final[Endo[str]]

def make_namespace_align_endo(
  target_prefix: str,
  reference_prefix: str,
  alignment_rule: NamespaceAlignmentRule | None = ...,
) -> Endo[str]:
  """Construct a composable `Endo[str]` rewriting target symbol paths to reference paths.

  Args:
      target_prefix: Target package prefix (e.g. `'zero_jax'`).
      reference_prefix: Canonical reference prefix (e.g. `'jax'`).
      alignment_rule: Optional `NamespaceAlignmentRule` table.

  Returns:
      Pure `Endo[str]` path normalizer.
  """

__all__ = [
  "BOOL_ALL_MONOID",
  "BOOL_ANY_MONOID",
  "CODE_BLOCK_RESULT_EQ",
  "CODE_BLOCK_RESULT_MONOID",
  "COMPLIANCE_REPORT_EQ",
  "COMPLIANCE_REPORT_MONOID",
  "DIFF_CHANGELOG_PRETTY",
  "DIFF_RESULT_EQ",
  "DIFF_RESULT_MONOID",
  "DIFF_RESULT_SEMIGROUP",
  "FILE_COMPLIANCE_MONOID",
  "GHOST_REF_CANONICAL_EQ",
  "GHOST_REF_CANONICAL_HASH",
  "GHOST_REF_CONSOLIDATION_SEMIGROUP",
  "GHOST_REF_JSON_CODEC",
  "INT_SUM_MONOID",
  "SNAPSHOT_ENVELOPE_JSON_CODEC",
  "SNIPPET_REPORT_EQ",
  "SNIPPET_REPORT_MONOID",
  "STUB_MODULE_PRETTY",
  "TYPE_STR_SANITIZE_ENDO",
  "BoundedLattice",
  "Codec",
  "CodecError",
  "Endo",
  "EndoRewrite",
  "Eq",
  "Err",
  "FileComplianceResult",
  "HashableWitness",
  "Invalid",
  "JsonCodec",
  "Monoid",
  "NonEmpty",
  "Ok",
  "Ord",
  "Ordering",
  "Pretty",
  "RecursiveFold",
  "Result",
  "Semigroup",
  "Valid",
  "Validation",
  "and_then",
  "ap_validation",
  "collect_unit_validations_ne",
  "endo_monoid",
  "fold_result",
  "fold_validation",
  "from_error_sequence",
  "frozenset_union_monoid",
  "ghost_ref_canonical_key",
  "invalid_one",
  "make_namespace_align_endo",
  "map_err",
  "map_result",
  "map_validation",
  "map_validation_err",
  "nonempty_eq",
  "nonempty_hash",
  "nonempty_ord",
  "nonempty_pretty",
  "nonempty_semigroup",
  "partition_results",
  "raise_on_err",
  "result_to_validation",
  "traverse_result",
  "traverse_validation",
  "traverse_validation_ne",
  "tuple_monoid",
  "validation_ne_to_tuple",
  "validation_to_result",
  "validation_tuple_to_ne",
  "value_or",
]
