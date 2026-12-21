"""Validated Nominal Domain NewTypes, Typeclass Witnesses, and Pure Smart Constructors for ml-switcheroo.

Re-exports unified Tier-0 nominal identifiers, algebraic ``{Eq, Ord, HashableWitness}``
instances, and mock-safe protocol helpers from ``ml_switcheroo_types`` alongside
``ml_ecosystem_snapshots.identifiers`` smart constructors returning
``Result[IdentifierValidationFault, ...]`` without raising exceptions inside pure pipelines.
"""

from __future__ import annotations

from ml_ecosystem_snapshots.identifiers import API_PATH_EQ as API_PATH_EQ
from ml_ecosystem_snapshots.identifiers import API_PATH_HASH as API_PATH_HASH
from ml_ecosystem_snapshots.identifiers import API_PATH_ORD as API_PATH_ORD
from ml_ecosystem_snapshots.identifiers import FRAMEWORK_ID_EQ as FRAMEWORK_ID_EQ
from ml_ecosystem_snapshots.identifiers import FRAMEWORK_ID_HASH as FRAMEWORK_ID_HASH
from ml_ecosystem_snapshots.identifiers import FRAMEWORK_ID_ORD as FRAMEWORK_ID_ORD
from ml_ecosystem_snapshots.identifiers import SYMBOL_PATH_EQ as SYMBOL_PATH_EQ
from ml_ecosystem_snapshots.identifiers import SYMBOL_PATH_HASH as SYMBOL_PATH_HASH
from ml_ecosystem_snapshots.identifiers import SYMBOL_PATH_ORD as SYMBOL_PATH_ORD
from ml_ecosystem_snapshots.identifiers import ApiPath as ApiPath
from ml_ecosystem_snapshots.identifiers import CategoryName as CategoryName
from ml_ecosystem_snapshots.identifiers import FrameworkId as FrameworkId
from ml_ecosystem_snapshots.identifiers import IdentifierValidationFault as IdentifierValidationFault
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
from ml_switcheroo_types import ABSTRACT_OP_ID_EQ as ABSTRACT_OP_ID_EQ
from ml_switcheroo_types import ABSTRACT_OP_ID_HASH as ABSTRACT_OP_ID_HASH
from ml_switcheroo_types import ABSTRACT_OP_ID_ORD as ABSTRACT_OP_ID_ORD
from ml_switcheroo_types import CATEGORY_NAME_EQ as CATEGORY_NAME_EQ
from ml_switcheroo_types import CATEGORY_NAME_HASH as CATEGORY_NAME_HASH
from ml_switcheroo_types import CATEGORY_NAME_ORD as CATEGORY_NAME_ORD
from ml_switcheroo_types import COMPILER_BACKEND_KEY_EQ as COMPILER_BACKEND_KEY_EQ
from ml_switcheroo_types import COMPILER_BACKEND_KEY_HASH as COMPILER_BACKEND_KEY_HASH
from ml_switcheroo_types import COMPILER_BACKEND_KEY_ORD as COMPILER_BACKEND_KEY_ORD
from ml_switcheroo_types import DIALECT_DOMAIN_EQ as DIALECT_DOMAIN_EQ
from ml_switcheroo_types import DIALECT_DOMAIN_HASH as DIALECT_DOMAIN_HASH
from ml_switcheroo_types import DIALECT_DOMAIN_ORD as DIALECT_DOMAIN_ORD
from ml_switcheroo_types import DOMAIN_NAME_EQ as DOMAIN_NAME_EQ
from ml_switcheroo_types import DOMAIN_NAME_HASH as DOMAIN_NAME_HASH
from ml_switcheroo_types import DOMAIN_NAME_ORD as DOMAIN_NAME_ORD
from ml_switcheroo_types import MESH_AXIS_NAME_EQ as MESH_AXIS_NAME_EQ
from ml_switcheroo_types import MESH_AXIS_NAME_HASH as MESH_AXIS_NAME_HASH
from ml_switcheroo_types import MESH_AXIS_NAME_ORD as MESH_AXIS_NAME_ORD
from ml_switcheroo_types import NODE_ID_EQ as NODE_ID_EQ
from ml_switcheroo_types import NODE_ID_HASH as NODE_ID_HASH
from ml_switcheroo_types import NODE_ID_ORD as NODE_ID_ORD
from ml_switcheroo_types import OP_NAME_EQ as OP_NAME_EQ
from ml_switcheroo_types import OP_NAME_HASH as OP_NAME_HASH
from ml_switcheroo_types import OP_NAME_ORD as OP_NAME_ORD
from ml_switcheroo_types import PASS_NAME_EQ as PASS_NAME_EQ
from ml_switcheroo_types import PASS_NAME_HASH as PASS_NAME_HASH
from ml_switcheroo_types import PASS_NAME_ORD as PASS_NAME_ORD
from ml_switcheroo_types import PLUGIN_NAME_EQ as PLUGIN_NAME_EQ
from ml_switcheroo_types import PLUGIN_NAME_HASH as PLUGIN_NAME_HASH
from ml_switcheroo_types import PLUGIN_NAME_ORD as PLUGIN_NAME_ORD
from ml_switcheroo_types import SHA256_HEX_EQ as SHA256_HEX_EQ
from ml_switcheroo_types import SHA256_HEX_HASH as SHA256_HEX_HASH
from ml_switcheroo_types import SHA256_HEX_ORD as SHA256_HEX_ORD
from ml_switcheroo_types import SNAPSHOT_VERSION_EQ as SNAPSHOT_VERSION_EQ
from ml_switcheroo_types import SNAPSHOT_VERSION_HASH as SNAPSHOT_VERSION_HASH
from ml_switcheroo_types import SNAPSHOT_VERSION_ORD as SNAPSHOT_VERSION_ORD
from ml_switcheroo_types import SSA_VALUE_NAME_EQ as SSA_VALUE_NAME_EQ
from ml_switcheroo_types import SSA_VALUE_NAME_HASH as SSA_VALUE_NAME_HASH
from ml_switcheroo_types import SSA_VALUE_NAME_ORD as SSA_VALUE_NAME_ORD
from ml_switcheroo_types import AbstractOpId as AbstractOpId
from ml_switcheroo_types import CompilerBackendKey as CompilerBackendKey
from ml_switcheroo_types import DialectDomain as DialectDomain
from ml_switcheroo_types import DomainName as DomainName
from ml_switcheroo_types import IdentifierKind as IdentifierKind
from ml_switcheroo_types import IdentifierParseError as IdentifierParseError
from ml_switcheroo_types import MeshAxisName as MeshAxisName
from ml_switcheroo_types import NodeId as NodeId
from ml_switcheroo_types import OpName as OpName
from ml_switcheroo_types import PartialProtocol as PartialProtocol
from ml_switcheroo_types import PassName as PassName
from ml_switcheroo_types import PluginName as PluginName
from ml_switcheroo_types import SsaValueName as SsaValueName
from ml_switcheroo_types import is_mock_with_attrs as is_mock_with_attrs
from ml_switcheroo_types import parse_abstract_op_id as parse_abstract_op_id
from ml_switcheroo_types import parse_compiler_backend_key as parse_compiler_backend_key
from ml_switcheroo_types import parse_dialect_domain as parse_dialect_domain
from ml_switcheroo_types import parse_domain_name as parse_domain_name
from ml_switcheroo_types import parse_mesh_axis_name as parse_mesh_axis_name
from ml_switcheroo_types import parse_node_id as parse_node_id
from ml_switcheroo_types import parse_op_name as parse_op_name
from ml_switcheroo_types import parse_pass_name as parse_pass_name
from ml_switcheroo_types import parse_plugin_name as parse_plugin_name
from ml_switcheroo_types import parse_ssa_name as parse_ssa_name


def is_mock_with_attr(
  obj: PartialProtocol | None,
  required_attr: str | None = None,
) -> bool:
  """Check whether ``obj`` is a ``unittest.mock`` test double permitting ``required_attr``.

  Delegates directly to Tier-0 ``ml_switcheroo_types.is_mock_with_attrs``.

  Args:
      obj: Candidate runtime instance or test double.
      required_attr: Optional single attribute name verified on the mock spec and children.

  Returns:
      ``True`` if ``obj`` is a ``unittest.mock`` instance permitting ``required_attr``.
  """
  if required_attr is None:
    return is_mock_with_attrs(obj)
  return is_mock_with_attrs(obj, required_attr)


def has_protocol_attrs(
  obj: PartialProtocol,
  *required_attrs: str,
) -> bool:
  """Check that ``obj`` is either a non-mock instance or a mock with ``required_attrs`` configured.

  Prevents Python 3.10/3.11 ``@runtime_checkable`` ``Protocol`` ``isinstance`` checks from
  fabricating unconfigured child ``MagicMock`` attributes via dynamic attribute synthesis.

  Args:
      obj: Candidate runtime instance or ``unittest.mock`` test double.
      required_attrs: Attribute names that must be present in ``dir(obj)`` when ``obj`` is a mock.

  Returns:
      ``True`` if ``obj`` is not a ``unittest.mock`` instance or every ``required_attr`` is in ``dir(obj)``.
  """
  if not is_mock_with_attrs(obj):
    return type(obj).__module__ != "unittest.mock"
  configured = frozenset(dir(obj))
  return all(attr in configured for attr in required_attrs)


__all__ = [
  "ABSTRACT_OP_ID_EQ",
  "ABSTRACT_OP_ID_HASH",
  "ABSTRACT_OP_ID_ORD",
  "API_PATH_EQ",
  "API_PATH_HASH",
  "API_PATH_ORD",
  "CATEGORY_NAME_EQ",
  "CATEGORY_NAME_HASH",
  "CATEGORY_NAME_ORD",
  "COMPILER_BACKEND_KEY_EQ",
  "COMPILER_BACKEND_KEY_HASH",
  "COMPILER_BACKEND_KEY_ORD",
  "DIALECT_DOMAIN_EQ",
  "DIALECT_DOMAIN_HASH",
  "DIALECT_DOMAIN_ORD",
  "DOMAIN_NAME_EQ",
  "DOMAIN_NAME_HASH",
  "DOMAIN_NAME_ORD",
  "FRAMEWORK_ID_EQ",
  "FRAMEWORK_ID_HASH",
  "FRAMEWORK_ID_ORD",
  "MESH_AXIS_NAME_EQ",
  "MESH_AXIS_NAME_HASH",
  "MESH_AXIS_NAME_ORD",
  "NODE_ID_EQ",
  "NODE_ID_HASH",
  "NODE_ID_ORD",
  "OP_NAME_EQ",
  "OP_NAME_HASH",
  "OP_NAME_ORD",
  "PASS_NAME_EQ",
  "PASS_NAME_HASH",
  "PASS_NAME_ORD",
  "PLUGIN_NAME_EQ",
  "PLUGIN_NAME_HASH",
  "PLUGIN_NAME_ORD",
  "SHA256_HEX_EQ",
  "SHA256_HEX_HASH",
  "SHA256_HEX_ORD",
  "SNAPSHOT_VERSION_EQ",
  "SNAPSHOT_VERSION_HASH",
  "SNAPSHOT_VERSION_ORD",
  "SSA_VALUE_NAME_EQ",
  "SSA_VALUE_NAME_HASH",
  "SSA_VALUE_NAME_ORD",
  "SYMBOL_PATH_EQ",
  "SYMBOL_PATH_HASH",
  "SYMBOL_PATH_ORD",
  "AbstractOpId",
  "ApiPath",
  "CategoryName",
  "CompilerBackendKey",
  "DialectDomain",
  "DomainName",
  "FrameworkId",
  "IdentifierKind",
  "IdentifierParseError",
  "IdentifierValidationFault",
  "MeshAxisName",
  "NodeId",
  "OpName",
  "PartialProtocol",
  "PassName",
  "PluginName",
  "Sha256Hex",
  "SnapshotVersion",
  "SsaValueName",
  "SymbolPath",
  "compute_sha256_hex",
  "has_protocol_attrs",
  "is_mock_with_attr",
  "is_mock_with_attrs",
  "parse_abstract_op_id",
  "parse_api_path",
  "parse_category_name",
  "parse_compiler_backend_key",
  "parse_dialect_domain",
  "parse_domain_name",
  "parse_framework_id",
  "parse_mesh_axis_name",
  "parse_node_id",
  "parse_op_name",
  "parse_pass_name",
  "parse_plugin_name",
  "parse_sha256_hex",
  "parse_snapshot_version",
  "parse_ssa_name",
  "parse_symbol_path",
]
