"""Strict type stubs for `ml_ecosystem_snapshots.identifiers` (v0.0.10)."""

import typing

from ml_ecosystem_snapshots.errors import IdentifierValidationFault as IdentifierValidationFault
from ml_switcheroo_ir.identifiers import DIALECT_DOMAIN_EQ as DIALECT_DOMAIN_EQ
from ml_switcheroo_ir.identifiers import DIALECT_DOMAIN_HASH as DIALECT_DOMAIN_HASH
from ml_switcheroo_ir.identifiers import DIALECT_DOMAIN_ORD as DIALECT_DOMAIN_ORD
from ml_switcheroo_ir.identifiers import OP_NAME_EQ as OP_NAME_EQ
from ml_switcheroo_ir.identifiers import OP_NAME_HASH as OP_NAME_HASH
from ml_switcheroo_ir.identifiers import OP_NAME_ORD as OP_NAME_ORD
from ml_switcheroo_ir.identifiers import DialectDomain as DialectDomain
from ml_switcheroo_ir.identifiers import IdentifierKind as IdentifierKind
from ml_switcheroo_ir.identifiers import IdentifierParseError as IdentifierParseError
from ml_switcheroo_ir.identifiers import NonBoolInt as NonBoolInt
from ml_switcheroo_ir.identifiers import NonNegativeInt as NonNegativeInt
from ml_switcheroo_ir.identifiers import OpName as OpName
from ml_switcheroo_ir.identifiers import PositiveInt as PositiveInt
from ml_switcheroo_ir.identifiers import is_non_bool_int as is_non_bool_int
from ml_switcheroo_ir.identifiers import parse_dialect_domain as parse_dialect_domain
from ml_switcheroo_ir.identifiers import parse_non_negative_int as parse_non_negative_int
from ml_switcheroo_ir.identifiers import parse_op_name as parse_op_name
from ml_switcheroo_ir.identifiers import parse_positive_int as parse_positive_int
from ml_switcheroo_ir.typeclasses.algebra import Eq, HashableWitness, Ord
from ml_switcheroo_ir.typeclasses.outcome import Result

FrameworkId = typing.NewType("FrameworkId", str)
SnapshotVersion = typing.NewType("SnapshotVersion", str)
ApiPath = typing.NewType("ApiPath", str)
SymbolPath = typing.NewType("SymbolPath", str)
CategoryName = typing.NewType("CategoryName", str)
Sha256Hex = typing.NewType("Sha256Hex", str)

def parse_framework_id(raw: str) -> Result[IdentifierValidationFault, FrameworkId]:
  """Validate and normalize a raw framework name into a canonical `FrameworkId`.

  Args:
      raw: Candidate framework name string.

  Returns:
      `Ok(FrameworkId)` if non-empty and valid, else `Err(IdentifierValidationFault)`.
  """

def parse_snapshot_version(raw: str) -> Result[IdentifierValidationFault, SnapshotVersion]:
  """Validate and trim a raw version string into a `SnapshotVersion`.

  Args:
      raw: Candidate version tag.

  Returns:
      `Ok(SnapshotVersion)` if non-empty and free of path separators, else `Err(IdentifierValidationFault)`.
  """

def parse_api_path(raw: str) -> Result[IdentifierValidationFault, ApiPath]:
  """Validate and trim a dotted or qualified symbol path into an `ApiPath`.

  Args:
      raw: Candidate API path.

  Returns:
      `Ok(ApiPath)` if non-empty and free of whitespace, else `Err(IdentifierValidationFault)`.
  """

def parse_symbol_path(raw: str) -> Result[IdentifierValidationFault, SymbolPath]:
  """Validate and trim a dotted Python/IR identifier path into a `SymbolPath`.

  Args:
      raw: Candidate dotted Python or dialect symbol path.

  Returns:
      `Ok(SymbolPath)` if every segment is a valid identifier, else `Err(IdentifierValidationFault)`.
  """

def parse_category_name(raw: str) -> Result[IdentifierValidationFault, CategoryName]:
  """Validate a snapshot category key into a `CategoryName`.

  Args:
      raw: Candidate category key.

  Returns:
      `Ok(CategoryName)` if non-empty and valid, else `Err(IdentifierValidationFault)`.
  """

def parse_sha256_hex(raw: str) -> Result[IdentifierValidationFault, Sha256Hex]:
  """Validate and normalize a 64-character SHA-256 hex digest into `Sha256Hex`.

  Args:
      raw: Candidate 64-character hex string.

  Returns:
      `Ok(Sha256Hex)` if valid 64-char hex, else `Err(IdentifierValidationFault)`.
  """

def compute_sha256_hex(payload: bytes) -> Sha256Hex:
  """Compute a guaranteed-valid `Sha256Hex` digest from raw bytes.

  Args:
      payload: Byte buffer to hash.

  Returns:
      Validated 64-character lowercase `Sha256Hex`.
  """

FRAMEWORK_ID_EQ: Eq[FrameworkId]
FRAMEWORK_ID_ORD: Ord[FrameworkId]
FRAMEWORK_ID_HASH: HashableWitness[FrameworkId]

SNAPSHOT_VERSION_EQ: Eq[SnapshotVersion]
SNAPSHOT_VERSION_ORD: Ord[SnapshotVersion]
SNAPSHOT_VERSION_HASH: HashableWitness[SnapshotVersion]

API_PATH_EQ: Eq[ApiPath]
API_PATH_ORD: Ord[ApiPath]
API_PATH_LEN_LEX_ORD: Ord[ApiPath]
API_PATH_HASH: HashableWitness[ApiPath]

SYMBOL_PATH_EQ: Eq[SymbolPath]
SYMBOL_PATH_ORD: Ord[SymbolPath]
SYMBOL_PATH_HASH: HashableWitness[SymbolPath]

CATEGORY_NAME_EQ: Eq[CategoryName]
CATEGORY_NAME_ORD: Ord[CategoryName]
CATEGORY_NAME_HASH: HashableWitness[CategoryName]

SHA256_HEX_EQ: Eq[Sha256Hex]
SHA256_HEX_ORD: Ord[Sha256Hex]
SHA256_HEX_HASH: HashableWitness[Sha256Hex]

POSITIVE_INT_EQ: Eq[PositiveInt]
POSITIVE_INT_ORD: Ord[PositiveInt]
POSITIVE_INT_HASH: HashableWitness[PositiveInt]

NON_NEGATIVE_INT_EQ: Eq[NonNegativeInt]
NON_NEGATIVE_INT_ORD: Ord[NonNegativeInt]
NON_NEGATIVE_INT_HASH: HashableWitness[NonNegativeInt]

__all__ = [
  "API_PATH_EQ",
  "API_PATH_HASH",
  "API_PATH_LEN_LEX_ORD",
  "API_PATH_ORD",
  "CATEGORY_NAME_EQ",
  "CATEGORY_NAME_HASH",
  "CATEGORY_NAME_ORD",
  "DIALECT_DOMAIN_EQ",
  "DIALECT_DOMAIN_HASH",
  "DIALECT_DOMAIN_ORD",
  "FRAMEWORK_ID_EQ",
  "FRAMEWORK_ID_HASH",
  "FRAMEWORK_ID_ORD",
  "NON_NEGATIVE_INT_EQ",
  "NON_NEGATIVE_INT_HASH",
  "NON_NEGATIVE_INT_ORD",
  "OP_NAME_EQ",
  "OP_NAME_HASH",
  "OP_NAME_ORD",
  "POSITIVE_INT_EQ",
  "POSITIVE_INT_HASH",
  "POSITIVE_INT_ORD",
  "SHA256_HEX_EQ",
  "SHA256_HEX_HASH",
  "SHA256_HEX_ORD",
  "SNAPSHOT_VERSION_EQ",
  "SNAPSHOT_VERSION_HASH",
  "SNAPSHOT_VERSION_ORD",
  "SYMBOL_PATH_EQ",
  "SYMBOL_PATH_HASH",
  "SYMBOL_PATH_ORD",
  "ApiPath",
  "CategoryName",
  "DialectDomain",
  "FrameworkId",
  "IdentifierKind",
  "IdentifierParseError",
  "IdentifierValidationFault",
  "NonBoolInt",
  "NonNegativeInt",
  "OpName",
  "PositiveInt",
  "Sha256Hex",
  "SnapshotVersion",
  "SymbolPath",
  "compute_sha256_hex",
  "is_non_bool_int",
  "parse_api_path",
  "parse_category_name",
  "parse_dialect_domain",
  "parse_framework_id",
  "parse_non_negative_int",
  "parse_op_name",
  "parse_positive_int",
  "parse_sha256_hex",
  "parse_snapshot_version",
  "parse_symbol_path",
]
