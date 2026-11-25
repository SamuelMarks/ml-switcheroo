"""Zero-Cost Domain NewTypes and Smart Constructors for ml-switcheroo.

Defines phantom-like nominal string identifiers (`FrameworkKey`, `AbstractOpId`,
`QualifiedApiPath`, `NodeId`, and `PluginName`) and validated smart constructors
to prevent primitive-obsession bugs across compiler, semantics, and plugin layers.
"""

from __future__ import annotations

import typing

from ml_switcheroo.exceptions import ConfigurationError

FrameworkKey = typing.NewType("FrameworkKey", str)
AbstractOpId = typing.NewType("AbstractOpId", str)
QualifiedApiPath = typing.NewType("QualifiedApiPath", str)
NodeId = typing.NewType("NodeId", str)
PluginName = typing.NewType("PluginName", str)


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


def _require_non_empty(raw: str, label: str) -> str:
  """Normalize and validate that `raw` is a non-empty identifier string.

  Args:
      raw: Candidate identifier string to strip and validate.
      label: Human-readable domain type name for error reporting.

  Returns:
      Stripped non-empty identifier string.

  Raises:
      ConfigurationError: If `raw` is empty or whitespace-only.
  """
  cleaned = raw.strip()
  if not cleaned:
    raise ConfigurationError(f"{label} must be a non-empty string.")
  return cleaned


def make_framework_key(raw: str) -> FrameworkKey:
  """Construct a validated `FrameworkKey` from a raw dialect identifier.

  Args:
      raw: Raw framework or dialect key (e.g., `'torch'`, `'jax'`).

  Returns:
      Validated `FrameworkKey` value.

  Raises:
      ConfigurationError: If `raw` is empty or whitespace-only.
  """
  return FrameworkKey(_require_non_empty(raw, "FrameworkKey"))


def make_abstract_op_id(raw: str) -> AbstractOpId:
  """Construct a validated `AbstractOpId` from a raw canonical operation name.

  Args:
      raw: Raw abstract operation name (e.g., `'Add'`, `'Linear'`).

  Returns:
      Validated `AbstractOpId` value.

  Raises:
      ConfigurationError: If `raw` is empty or whitespace-only.
  """
  return AbstractOpId(_require_non_empty(raw, "AbstractOpId"))


def make_qualified_api_path(raw: str) -> QualifiedApiPath:
  """Construct a validated `QualifiedApiPath` from a dotted API path string.

  Args:
      raw: Dotted module/symbol API path (e.g., `'torch.nn.functional.relu'`).

  Returns:
      Validated `QualifiedApiPath` value.

  Raises:
      ConfigurationError: If `raw` is empty or whitespace-only.
  """
  return QualifiedApiPath(_require_non_empty(raw, "QualifiedApiPath"))


def make_node_id(raw: str) -> NodeId:
  """Construct a validated `NodeId` for a `LogicalGraph` node identifier.

  Args:
      raw: Raw logical graph node identifier string.

  Returns:
      Validated `NodeId` value.

  Raises:
      ConfigurationError: If `raw` is empty or whitespace-only.
  """
  return NodeId(_require_non_empty(raw, "NodeId"))


def make_plugin_name(raw: str) -> PluginName:
  """Construct a validated `PluginName` for a registered hook identifier.

  Args:
      raw: Raw plugin hook registration key (e.g., `'topk_rewriter'`).

  Returns:
      Validated `PluginName` value.

  Raises:
      ConfigurationError: If `raw` is empty or whitespace-only.
  """
  return PluginName(_require_non_empty(raw, "PluginName"))


__all__ = [
  "AbstractOpId",
  "FrameworkKey",
  "NodeId",
  "PartialProtocol",
  "PluginName",
  "QualifiedApiPath",
  "is_mock_with_attr",
  "make_abstract_op_id",
  "make_framework_key",
  "make_node_id",
  "make_plugin_name",
  "make_qualified_api_path",
]
