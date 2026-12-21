"""Strict type stubs for `ml_ecosystem_snapshots` (v0.0.10)."""

from ml_ecosystem_snapshots.api import consolidate_aliases as consolidate_aliases
from ml_ecosystem_snapshots.api import extract_all_snapshots as extract_all_snapshots
from ml_ecosystem_snapshots.api import extract_snapshot as extract_snapshot
from ml_ecosystem_snapshots.api import extract_snapshot_isolated as extract_snapshot_isolated
from ml_ecosystem_snapshots.api import load_framework_aliases as load_framework_aliases
from ml_ecosystem_snapshots.api import load_priority_scores as load_priority_scores
from ml_ecosystem_snapshots.api import write_snapshot as write_snapshot
from ml_ecosystem_snapshots.compliance import ComplianceReport as ComplianceReport
from ml_ecosystem_snapshots.compliance import audit_module_sources as audit_module_sources
from ml_ecosystem_snapshots.errors import SNAPSHOT_DOMAIN_ERROR_EQ as SNAPSHOT_DOMAIN_ERROR_EQ
from ml_ecosystem_snapshots.errors import SNAPSHOT_DOMAIN_ERROR_PRETTY as SNAPSHOT_DOMAIN_ERROR_PRETTY
from ml_ecosystem_snapshots.errors import CExtensionParseFault as CExtensionParseFault
from ml_ecosystem_snapshots.errors import ComplianceThresholdFault as ComplianceThresholdFault
from ml_ecosystem_snapshots.errors import DeterminismLeakFault as DeterminismLeakFault
from ml_ecosystem_snapshots.errors import GroundingBatchFault as GroundingBatchFault
from ml_ecosystem_snapshots.errors import HydrationBatchFault as HydrationBatchFault
from ml_ecosystem_snapshots.errors import IdentifierValidationFault as IdentifierValidationFault
from ml_ecosystem_snapshots.errors import IntrospectionFault as IntrospectionFault
from ml_ecosystem_snapshots.errors import OfflineNetworkFault as OfflineNetworkFault
from ml_ecosystem_snapshots.errors import SnapshotDomainError as SnapshotDomainError
from ml_ecosystem_snapshots.errors import SnapshotEnvelopeFault as SnapshotEnvelopeFault
from ml_ecosystem_snapshots.errors import SnapshotNotFoundFault as SnapshotNotFoundFault
from ml_ecosystem_snapshots.errors import UpstreamIrFault as UpstreamIrFault
from ml_ecosystem_snapshots.errors import format_snapshot_error as format_snapshot_error
from ml_ecosystem_snapshots.exceptions import SnapshotError as SnapshotError
from ml_ecosystem_snapshots.exceptions import raise_snapshot_boundary as raise_snapshot_boundary
from ml_ecosystem_snapshots.exceptions import raise_validation_boundary as raise_validation_boundary
from ml_ecosystem_snapshots.exceptions import to_snapshot_exception as to_snapshot_exception
from ml_ecosystem_snapshots.grounding import ground_proven_graph as ground_proven_graph
from ml_ecosystem_snapshots.identifiers import ApiPath as ApiPath
from ml_ecosystem_snapshots.identifiers import CategoryName as CategoryName
from ml_ecosystem_snapshots.identifiers import FrameworkId as FrameworkId
from ml_ecosystem_snapshots.identifiers import Sha256Hex as Sha256Hex
from ml_ecosystem_snapshots.identifiers import SnapshotVersion as SnapshotVersion
from ml_ecosystem_snapshots.identifiers import SymbolPath as SymbolPath
from ml_ecosystem_snapshots.identifiers import compute_sha256_hex as compute_sha256_hex
from ml_ecosystem_snapshots.identifiers import parse_api_path as parse_api_path
from ml_ecosystem_snapshots.identifiers import parse_category_name as parse_category_name
from ml_ecosystem_snapshots.identifiers import parse_framework_id as parse_framework_id
from ml_ecosystem_snapshots.identifiers import parse_sha256_hex as parse_sha256_hex
from ml_ecosystem_snapshots.identifiers import parse_snapshot_version as parse_snapshot_version
from ml_ecosystem_snapshots.identifiers import parse_symbol_path as parse_symbol_path
from ml_ecosystem_snapshots.proofs import ComplianceVerifiedPhase as ComplianceVerifiedPhase
from ml_ecosystem_snapshots.proofs import DeterminismVerifiedPhase as DeterminismVerifiedPhase
from ml_ecosystem_snapshots.proofs import DeterministicSnapshotPhase as DeterministicSnapshotPhase
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase as EnvelopeAndHydratedPhase
from ml_ecosystem_snapshots.proofs import EnvelopeValidPhase as EnvelopeValidPhase
from ml_ecosystem_snapshots.proofs import FullyCertifiedSnapshotPhase as FullyCertifiedSnapshotPhase
from ml_ecosystem_snapshots.proofs import HydratedRefsPhase as HydratedRefsPhase
from ml_ecosystem_snapshots.proofs import ProvenSnapshot as ProvenSnapshot
from ml_ecosystem_snapshots.proofs import certify_snapshot_pipeline as certify_snapshot_pipeline
from ml_ecosystem_snapshots.proofs import prove_compliance_verified as prove_compliance_verified
from ml_ecosystem_snapshots.proofs import prove_determinism_verified as prove_determinism_verified
from ml_ecosystem_snapshots.proofs import prove_envelope_valid as prove_envelope_valid
from ml_ecosystem_snapshots.proofs import prove_hydrated_refs as prove_hydrated_refs
from ml_ecosystem_snapshots.proofs import upgrade_to_compliance_certified as upgrade_to_compliance_certified
from ml_ecosystem_snapshots.proofs import upgrade_to_deterministic as upgrade_to_deterministic
from ml_ecosystem_snapshots.proofs import upgrade_to_hydrated as upgrade_to_hydrated
from ml_ecosystem_snapshots.typeclasses import CODE_BLOCK_RESULT_MONOID as CODE_BLOCK_RESULT_MONOID
from ml_ecosystem_snapshots.typeclasses import COMPLIANCE_REPORT_MONOID as COMPLIANCE_REPORT_MONOID
from ml_ecosystem_snapshots.typeclasses import DIFF_CHANGELOG_PRETTY as DIFF_CHANGELOG_PRETTY
from ml_ecosystem_snapshots.typeclasses import DIFF_RESULT_MONOID as DIFF_RESULT_MONOID
from ml_ecosystem_snapshots.typeclasses import DIFF_RESULT_SEMIGROUP as DIFF_RESULT_SEMIGROUP
from ml_ecosystem_snapshots.typeclasses import FILE_COMPLIANCE_MONOID as FILE_COMPLIANCE_MONOID
from ml_ecosystem_snapshots.typeclasses import GHOST_REF_CONSOLIDATION_SEMIGROUP as GHOST_REF_CONSOLIDATION_SEMIGROUP
from ml_ecosystem_snapshots.typeclasses import GHOST_REF_JSON_CODEC as GHOST_REF_JSON_CODEC
from ml_ecosystem_snapshots.typeclasses import SNAPSHOT_ENVELOPE_JSON_CODEC as SNAPSHOT_ENVELOPE_JSON_CODEC
from ml_ecosystem_snapshots.typeclasses import SNIPPET_REPORT_MONOID as SNIPPET_REPORT_MONOID
from ml_ecosystem_snapshots.typeclasses import STUB_MODULE_PRETTY as STUB_MODULE_PRETTY
from ml_ecosystem_snapshots.typeclasses import TYPE_STR_SANITIZE_ENDO as TYPE_STR_SANITIZE_ENDO
from ml_ecosystem_snapshots.typeclasses import Codec as Codec
from ml_ecosystem_snapshots.typeclasses import CodecError as CodecError
from ml_ecosystem_snapshots.typeclasses import Endo as Endo
from ml_ecosystem_snapshots.typeclasses import Eq as Eq
from ml_ecosystem_snapshots.typeclasses import Err as Err
from ml_ecosystem_snapshots.typeclasses import Invalid as Invalid
from ml_ecosystem_snapshots.typeclasses import JsonCodec as JsonCodec
from ml_ecosystem_snapshots.typeclasses import Monoid as Monoid
from ml_ecosystem_snapshots.typeclasses import NonEmpty as NonEmpty
from ml_ecosystem_snapshots.typeclasses import Ok as Ok
from ml_ecosystem_snapshots.typeclasses import Ord as Ord
from ml_ecosystem_snapshots.typeclasses import Ordering as Ordering
from ml_ecosystem_snapshots.typeclasses import Pretty as Pretty
from ml_ecosystem_snapshots.typeclasses import Result as Result
from ml_ecosystem_snapshots.typeclasses import Semigroup as Semigroup
from ml_ecosystem_snapshots.typeclasses import Valid as Valid
from ml_ecosystem_snapshots.typeclasses import Validation as Validation

__version__: str

__all__ = [
  "CODE_BLOCK_RESULT_MONOID",
  "COMPLIANCE_REPORT_MONOID",
  "DIFF_CHANGELOG_PRETTY",
  "DIFF_RESULT_MONOID",
  "DIFF_RESULT_SEMIGROUP",
  "FILE_COMPLIANCE_MONOID",
  "GHOST_REF_CONSOLIDATION_SEMIGROUP",
  "GHOST_REF_JSON_CODEC",
  "SNAPSHOT_DOMAIN_ERROR_EQ",
  "SNAPSHOT_DOMAIN_ERROR_PRETTY",
  "SNAPSHOT_ENVELOPE_JSON_CODEC",
  "SNIPPET_REPORT_MONOID",
  "STUB_MODULE_PRETTY",
  "TYPE_STR_SANITIZE_ENDO",
  "ApiPath",
  "CExtensionParseFault",
  "CategoryName",
  "Codec",
  "CodecError",
  "ComplianceReport",
  "ComplianceThresholdFault",
  "ComplianceVerifiedPhase",
  "DeterminismLeakFault",
  "DeterminismVerifiedPhase",
  "DeterministicSnapshotPhase",
  "Endo",
  "EnvelopeAndHydratedPhase",
  "EnvelopeValidPhase",
  "Eq",
  "Err",
  "FrameworkId",
  "FullyCertifiedSnapshotPhase",
  "GroundingBatchFault",
  "HydratedRefsPhase",
  "HydrationBatchFault",
  "IdentifierValidationFault",
  "IntrospectionFault",
  "Invalid",
  "JsonCodec",
  "Monoid",
  "NonEmpty",
  "OfflineNetworkFault",
  "Ok",
  "Ord",
  "Ordering",
  "Pretty",
  "ProvenSnapshot",
  "Result",
  "Semigroup",
  "Sha256Hex",
  "SnapshotDomainError",
  "SnapshotEnvelopeFault",
  "SnapshotError",
  "SnapshotNotFoundFault",
  "SnapshotVersion",
  "SymbolPath",
  "UpstreamIrFault",
  "Valid",
  "Validation",
  "__version__",
  "audit_module_sources",
  "certify_snapshot_pipeline",
  "compute_sha256_hex",
  "consolidate_aliases",
  "extract_all_snapshots",
  "extract_snapshot",
  "extract_snapshot_isolated",
  "format_snapshot_error",
  "ground_proven_graph",
  "load_framework_aliases",
  "load_priority_scores",
  "parse_api_path",
  "parse_category_name",
  "parse_framework_id",
  "parse_sha256_hex",
  "parse_snapshot_version",
  "parse_symbol_path",
  "prove_compliance_verified",
  "prove_determinism_verified",
  "prove_envelope_valid",
  "prove_hydrated_refs",
  "raise_snapshot_boundary",
  "raise_validation_boundary",
  "to_snapshot_exception",
  "upgrade_to_compliance_certified",
  "upgrade_to_deterministic",
  "upgrade_to_hydrated",
  "write_snapshot",
]
