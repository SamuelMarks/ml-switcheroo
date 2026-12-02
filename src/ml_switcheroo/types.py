"""Validated Nominal Domain NewTypes and Pure Smart Constructors for ml-switcheroo.

Unifies nominal identifier types across the three upstream algebraic foundations:

- ``ml_switcheroo_ir.identifiers``: ``NodeId``, ``OpName``, ``DialectDomain`` (``DomainName``),
  ``SsaValueName``, ``MeshAxisName`` (``Result[IdentifierParseError, ...]``)
- ``ml_ecosystem_snapshots.identifiers``: ``FrameworkId``, ``ApiPath``, ``CategoryName``,
  ``Sha256Hex``, ``SnapshotVersion``, ``SymbolPath`` (``Result[IdentifierValidationFault, ...]``)
- Native ``ml-switcheroo`` identifiers: ``AbstractOpId``, ``PluginName``, ``CompilerBackendKey``,
  ``PassName`` (``Result[IdentifierParseError, ...]``)

without raising exceptions inside pure compilation or validation pipelines.
"""

from __future__ import annotations

import typing
from collections.abc import Callable

from ml_ecosystem_snapshots.identifiers import (
  API_PATH_EQ as API_PATH_EQ,
)
from ml_ecosystem_snapshots.identifiers import (
  API_PATH_HASH as API_PATH_HASH,
)
from ml_ecosystem_snapshots.identifiers import (
  API_PATH_ORD as API_PATH_ORD,
)
from ml_ecosystem_snapshots.identifiers import (
  FRAMEWORK_ID_EQ as FRAMEWORK_ID_EQ,
)
from ml_ecosystem_snapshots.identifiers import (
  FRAMEWORK_ID_HASH as FRAMEWORK_ID_HASH,
)
from ml_ecosystem_snapshots.identifiers import (
  FRAMEWORK_ID_ORD as FRAMEWORK_ID_ORD,
)
from ml_ecosystem_snapshots.identifiers import (
  SYMBOL_PATH_EQ as SYMBOL_PATH_EQ,
)
from ml_ecosystem_snapshots.identifiers import (
  SYMBOL_PATH_HASH as SYMBOL_PATH_HASH,
)
from ml_ecosystem_snapshots.identifiers import (
  SYMBOL_PATH_ORD as SYMBOL_PATH_ORD,
)
from ml_ecosystem_snapshots.identifiers import (
  ApiPath as ApiPath,
)
from ml_ecosystem_snapshots.identifiers import (
  CategoryName as CategoryName,
)
from ml_ecosystem_snapshots.identifiers import (
  FrameworkId as FrameworkId,
)
from ml_ecosystem_snapshots.identifiers import (
  IdentifierValidationFault as IdentifierValidationFault,
)
from ml_ecosystem_snapshots.identifiers import (
  Sha256Hex as Sha256Hex,
)
from ml_ecosystem_snapshots.identifiers import (
  SnapshotVersion as SnapshotVersion,
)
from ml_ecosystem_snapshots.identifiers import (
  SymbolPath as SymbolPath,
)
from ml_ecosystem_snapshots.identifiers import (
  compute_sha256_hex as compute_sha256_hex,
)
from ml_ecosystem_snapshots.identifiers import (
  parse_api_path as parse_api_path,
)
from ml_ecosystem_snapshots.identifiers import (
  parse_category_name as parse_category_name,
)
from ml_ecosystem_snapshots.identifiers import (
  parse_framework_id as parse_framework_id,
)
from ml_ecosystem_snapshots.identifiers import (
  parse_sha256_hex as parse_sha256_hex,
)
from ml_ecosystem_snapshots.identifiers import (
  parse_snapshot_version as parse_snapshot_version,
)
from ml_ecosystem_snapshots.identifiers import (
  parse_symbol_path as parse_symbol_path,
)
from ml_switcheroo_ir import Err, Ok, Result
from ml_switcheroo_ir.identifiers import (
  DIALECT_DOMAIN_EQ as DIALECT_DOMAIN_EQ,
)
from ml_switcheroo_ir.identifiers import (
  DIALECT_DOMAIN_HASH as DIALECT_DOMAIN_HASH,
)
from ml_switcheroo_ir.identifiers import (
  DIALECT_DOMAIN_ORD as DIALECT_DOMAIN_ORD,
)
from ml_switcheroo_ir.identifiers import (
  MESH_AXIS_NAME_EQ as MESH_AXIS_NAME_EQ,
)
from ml_switcheroo_ir.identifiers import (
  MESH_AXIS_NAME_HASH as MESH_AXIS_NAME_HASH,
)
from ml_switcheroo_ir.identifiers import (
  MESH_AXIS_NAME_ORD as MESH_AXIS_NAME_ORD,
)
from ml_switcheroo_ir.identifiers import (
  NODE_ID_EQ as NODE_ID_EQ,
)
from ml_switcheroo_ir.identifiers import (
  NODE_ID_HASH as NODE_ID_HASH,
)
from ml_switcheroo_ir.identifiers import (
  NODE_ID_ORD as NODE_ID_ORD,
)
from ml_switcheroo_ir.identifiers import (
  OP_NAME_EQ as OP_NAME_EQ,
)
from ml_switcheroo_ir.identifiers import (
  OP_NAME_HASH as OP_NAME_HASH,
)
from ml_switcheroo_ir.identifiers import (
  OP_NAME_ORD as OP_NAME_ORD,
)
from ml_switcheroo_ir.identifiers import (
  SSA_VALUE_NAME_EQ as SSA_VALUE_NAME_EQ,
)
from ml_switcheroo_ir.identifiers import (
  SSA_VALUE_NAME_HASH as SSA_VALUE_NAME_HASH,
)
from ml_switcheroo_ir.identifiers import (
  SSA_VALUE_NAME_ORD as SSA_VALUE_NAME_ORD,
)
from ml_switcheroo_ir.identifiers import (
  DialectDomain as DialectDomain,
)
from ml_switcheroo_ir.identifiers import (
  IdentifierKind as IdentifierKind,
)
from ml_switcheroo_ir.identifiers import (
  IdentifierParseError as IdentifierParseError,
)
from ml_switcheroo_ir.identifiers import (
  MeshAxisName as MeshAxisName,
)
from ml_switcheroo_ir.identifiers import (
  NodeId as NodeId,
)
from ml_switcheroo_ir.identifiers import (
  OpName as OpName,
)
from ml_switcheroo_ir.identifiers import (
  SsaValueName as SsaValueName,
)
from ml_switcheroo_ir.identifiers import (
  parse_dialect_domain as parse_dialect_domain,
)
from ml_switcheroo_ir.identifiers import (
  parse_mesh_axis_name as parse_mesh_axis_name,
)
from ml_switcheroo_ir.identifiers import (
  parse_node_id as parse_node_id,
)
from ml_switcheroo_ir.identifiers import (
  parse_op_name as parse_op_name,
)
from ml_switcheroo_ir.identifiers import (
  parse_ssa_name as parse_ssa_name,
)

DomainName: typing.TypeAlias = DialectDomain
parse_domain_name = parse_dialect_domain

AbstractOpId = typing.NewType("AbstractOpId", str)
PluginName = typing.NewType("PluginName", str)
CompilerBackendKey = typing.NewType("CompilerBackendKey", str)
PassName = typing.NewType("PassName", str)

_NewTypeT = typing.TypeVar("_NewTypeT")


@typing.runtime_checkable
class PartialProtocol(typing.Protocol):
  """Base structural marker protocol satisfied by full or partial capability providers."""


@typing.runtime_checkable
class _MockSpecProtocol(typing.Protocol):
  """Internal structural protocol matching `unittest.mock` instances exposing `_mock_methods` and `_mock_children`.

  Attributes:
      _mock_methods: Optional allowed attribute list when `spec=` is configured.
      _mock_children: Child mock and deletion-sentinel dictionary.
  """

  _mock_methods: list[str] | None
  _mock_children: typing.Mapping[str, PartialProtocol]


def is_mock_with_attr(
  obj: PartialProtocol | None,
  required_attr: str | None = None,
) -> bool:
  """Check whether `obj` is a `unittest.mock` test double permitting `required_attr`.

  Args:
      obj: Candidate runtime instance or test double.
      required_attr: Optional attribute name verified against `_mock_children` and `_mock_methods`.

  Returns:
      `True` if `obj` is a `unittest.mock` instance and `required_attr` is permitted and undeleted.
  """
  if obj is None or type(obj).__module__ != "unittest.mock":
    return False
  if required_attr is not None and isinstance(obj, _MockSpecProtocol):
    if repr(obj._mock_children.get(required_attr)) == "sentinel.DELETED":
      return False
    if obj._mock_methods is not None:
      return required_attr in obj._mock_methods
  return True


def has_protocol_attrs(
  obj: PartialProtocol,
  *required_attrs: str,
) -> bool:
  """Check that `obj` is either a non-mock instance or a mock with `required_attrs` configured.

  Prevents Python 3.10/3.11 `@runtime_checkable` `Protocol` `isinstance` checks from
  fabricating unconfigured child `MagicMock` attributes via dynamic `hasattr(...)`.

  Args:
      obj: Candidate runtime instance or `unittest.mock` test double.
      required_attrs: Attribute names that must be present in `dir(obj)` when `obj` is a mock.

  Returns:
      `True` if `obj` is not a `unittest.mock` instance or every `required_attr` is in `dir(obj)`.
  """
  if type(obj).__module__ != "unittest.mock":
    return True
  configured = frozenset(dir(obj))
  return all(attr in configured for attr in required_attrs)


def _parse_token_identifier(
  raw: str,
  kind: IdentifierKind,
  label: str,
  ctor: Callable[[str], _NewTypeT],
) -> Result[IdentifierParseError, _NewTypeT]:
  """Strip and validate `raw` as a non-empty whitespace-free identifier token.

  Args:
      raw: Candidate identifier string.
      kind: Upstream `IdentifierKind` tag attached on failure.
      label: Nominal `NewType` name included in error messages.
      ctor: `NewType` constructor function.

  Returns:
      `Ok(_NewTypeT)` when valid or `Err(IdentifierParseError)` when empty or whitespace-containing.
  """
  cleaned = raw.strip()
  if not cleaned:
    return Err(
      IdentifierParseError(
        kind=kind,
        raw_value=raw,
        reason=f"{label} must be a non-empty identifier.",
      )
    )
  if any(ch.isspace() for ch in cleaned):
    return Err(
      IdentifierParseError(
        kind=kind,
        raw_value=raw,
        reason=f"{label} must not contain internal whitespace.",
      )
    )
  return Ok(ctor(cleaned))


def parse_abstract_op_id(raw: str) -> Result[IdentifierParseError, AbstractOpId]:
  """Validate `raw` into an `AbstractOpId` without raising exceptions.

  Args:
      raw: Candidate canonical abstract operation identifier (e.g., `'Add'`, `'Linear'`).

  Returns:
      `Ok(AbstractOpId)` or `Err(IdentifierParseError)`.
  """
  return _parse_token_identifier(raw, IdentifierKind.OP_NAME, "AbstractOpId", AbstractOpId)


def parse_plugin_name(raw: str) -> Result[IdentifierParseError, PluginName]:
  """Validate `raw` into a `PluginName` without raising exceptions.

  Args:
      raw: Candidate plugin hook identifier (e.g., `'topk_rewriter'`).

  Returns:
      `Ok(PluginName)` or `Err(IdentifierParseError)`.
  """
  return _parse_token_identifier(raw, IdentifierKind.OP_NAME, "PluginName", PluginName)


def parse_compiler_backend_key(raw: str) -> Result[IdentifierParseError, CompilerBackendKey]:
  """Validate `raw` into a `CompilerBackendKey` without raising exceptions.

  Args:
      raw: Candidate compiler backend registry key (e.g., `'webgpu'`, `'edge_wasm_simd'`).

  Returns:
      `Ok(CompilerBackendKey)` or `Err(IdentifierParseError)`.
  """
  return _parse_token_identifier(raw, IdentifierKind.DIALECT_DOMAIN, "CompilerBackendKey", CompilerBackendKey)


def parse_pass_name(raw: str) -> Result[IdentifierParseError, PassName]:
  """Validate `raw` into a `PassName` without raising exceptions.

  Args:
      raw: Candidate compiler pass identifier (e.g., `'constant_folding_pass'`).

  Returns:
      `Ok(PassName)` or `Err(IdentifierParseError)`.
  """
  return _parse_token_identifier(raw, IdentifierKind.OP_NAME, "PassName", PassName)


__all__ = [
  "API_PATH_EQ",
  "API_PATH_HASH",
  "API_PATH_ORD",
  "DIALECT_DOMAIN_EQ",
  "DIALECT_DOMAIN_HASH",
  "DIALECT_DOMAIN_ORD",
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
