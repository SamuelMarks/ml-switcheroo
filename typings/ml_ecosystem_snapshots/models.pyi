"""Strict type stubs for `ml_ecosystem_snapshots.models` (v0.0.10)."""

import enum
import typing

import pydantic
import typing_extensions
from ml_ecosystem_snapshots.errors import SnapshotEnvelopeFault
from ml_switcheroo_ir.schema.ghost import ExtendedGhostParam as ExtendedGhostParam
from ml_switcheroo_ir.schema.ghost import ExtendedGhostRef as ExtendedGhostRef
from ml_switcheroo_ir.schema.ghost import GhostInstructionRef as GhostInstructionRef
from ml_switcheroo_ir.schema.ghost import GhostIsaRef as GhostIsaRef
from ml_switcheroo_ir.schema.ghost import GhostMlirRef as GhostMlirRef
from ml_switcheroo_ir.schema.ghost import GhostOperationRef as GhostOperationRef
from ml_switcheroo_ir.schema.ghost import GhostOverload as GhostOverload
from ml_switcheroo_ir.schema.ghost import GhostParam as GhostParam
from ml_switcheroo_ir.schema.ghost import GhostPythonRef as GhostPythonRef
from ml_switcheroo_ir.schema.ghost import GhostRef as GhostRef
from ml_switcheroo_ir.schema.ghost import GhostResult as GhostResult
from ml_switcheroo_ir.schema.ghost import IRParameterRole as IRParameterRole
from ml_switcheroo_ir.schema.ghost import OperandDirection as OperandDirection
from ml_switcheroo_ir.schema.ghost import ParameterKind as ParameterKind
from ml_switcheroo_ir.schema.ghost import SnapshotEnvelope as SnapshotEnvelope
from ml_switcheroo_ir.typeclasses.outcome import Result
from ml_switcheroo_ir.types import JsonScalar as ScalarValue

JsonValue: typing_extensions.TypeAlias = pydantic.JsonValue

SCHEMA_VERSION: typing.Final[str]

@typing.runtime_checkable
class WireSerializableProtocol(typing.Protocol):
  """Protocol for verified snapshot wrappers exposing a deterministic wire dictionary."""

  def to_wire_dict(self) -> dict[str, JsonValue]:
    """Project this verified snapshot wrapper into a JSON-serializable wire dictionary.

    Returns:
        JSON-serializable snapshot dictionary.
    """

class SymbolKind(str, enum.Enum):
  """Canonical symbol kind enumeration for `GhostRef.kind` across Python, IR, ISA, runtime, and DSL domains.

  Attributes:
      FUNCTION: Standalone Python or runtime function symbol.
      CLASS: Python class or type symbol.
      METHOD: Bound or unbound class method symbol.
      OPERATION: Compiler IR or SSA dialect operation symbol.
      INSTRUCTION: Hardware ISA instruction mnemonic symbol.
      COLLECTIVE: Distributed collective communication primitive.
      ELEMENT: Document DSL element symbol.
  """

  FUNCTION = "function"
  CLASS = "class"
  METHOD = "method"
  OPERATION = "operation"
  INSTRUCTION = "instruction"
  COLLECTIVE = "collective"
  ELEMENT = "element"

class RawParamSpec(pydantic.BaseModel):
  """Typed specification for a raw canonical parameter entry.

  Attributes:
      name: Parameter identifier name.
      kind: Parameter calling convention kind string.
      default: Optional stringified default value.
      annotation: Optional type annotation string.
      type: Optional domain type string.
      description: Optional parameter documentation text.
      direction: Optional operand read/write direction string.
      role: Optional IR parameter role string.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  name: str
  kind: str = ...
  default: str | None = ...
  annotation: str | None = ...
  type: str | None = ...
  description: str | None = ...
  direction: str | None = ...
  role: str | None = ...

class CanonicalAttrSpec(pydantic.BaseModel):
  """Typed specification for an attribute inside a canonical operation.

  Attributes:
      name: Attribute identifier name.
      type: Expected attribute value type label.
      required: Whether the attribute is required.
      default: Default scalar or tuple value.
      options: Optional tuple of permitted scalar values.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  name: str
  type: str = ...
  required: bool = ...
  default: ScalarValue | tuple[ScalarValue, ...] = ...
  options: tuple[ScalarValue, ...] | None = ...

class CanonicalOpSpec(pydantic.BaseModel):
  """Typed specification for a canonical fallback operation or instruction.

  Attributes:
      name: Unqualified operation name.
      mnemonic: Hardware instruction mnemonic string.
      api_path: Qualified API path string.
      kind: Symbol kind string.
      params: Tuple of raw parameter specifications.
      inputs: Tuple of input operand names.
      outputs: Tuple of output result names.
      attributes: Tuple of attribute specifications.
      docstring: Optional docstring text.
      description: Optional summary description text.
      category: Optional category key.
      submodule: Optional submodule identifier.
      address_space: Optional memory address space qualifier.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  name: str = ...
  mnemonic: str = ...
  api_path: str = ...
  kind: str = ...
  params: tuple[RawParamSpec, ...] = ...
  inputs: tuple[str, ...] = ...
  outputs: tuple[str, ...] = ...
  attributes: tuple[CanonicalAttrSpec, ...] = ...
  docstring: str | None = ...
  description: str | None = ...
  category: str | None = ...
  submodule: str | None = ...
  address_space: str | None = ...

class SnapshotSymbolModel(ExtendedGhostRef):
  """Immutable runtime-validated snapshot symbol model extending `ExtendedGhostRef`.

  Attributes:
      kwargs: Tuple of accepted keyword parameter names.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  kwargs: tuple[str, ...] = ...

class IsaInstructionRecordModel(pydantic.BaseModel):
  """Immutable runtime-validated hardware ISA instruction record (NVIDIA SASS, PTX, AMD RDNA).

  Attributes:
      mnemonic: Instruction mnemonic string.
      category: Instruction category label.
      description: Human-readable instruction description.
      encoding: Optional instruction encoding format.
      architecture: Optional architecture string or tuple of architecture tags.
      min_sm: Optional minimum NVIDIA SM architecture tag.
      modifiers: Tuple of supported instruction modifier strings.
      operands: Tuple of operand signature payloads.
      supported_types: Tuple of supported PTX/ISA data type qualifiers.
      vector_widths: Tuple of supported vector width qualifiers.
      state_spaces: Tuple of supported memory state space qualifiers.
      scopes: Tuple of supported memory scope qualifiers.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  mnemonic: str = ...
  category: str = ...
  description: str = ...
  encoding: str | None = ...
  architecture: str | tuple[str, ...] | None = ...
  min_sm: str | None = ...
  modifiers: tuple[str, ...] = ...
  operands: tuple[JsonValue, ...] = ...
  supported_types: tuple[str, ...] = ...
  vector_widths: tuple[str, ...] = ...
  state_spaces: tuple[str, ...] = ...
  scopes: tuple[str, ...] = ...

class TableGenRecordModel(pydantic.BaseModel):
  """Immutable runtime-validated MLIR / StableHLO TableGen operation record.

  Attributes:
      api_path: Qualified dialect operation path.
      name: Unqualified operation mnemonic.
      class_name: TableGen C++ class name.
      dialect: Dialect prefix name.
      kind: Symbol kind string.
      is_public: Whether the operation is publicly exported.
      has_varargs: Whether the operation accepts variadic operands.
      environment_tags: Tuple of environment/dialect tags.
      aliases: Tuple of alternative operation paths.
      overloads: Tuple of overload signature dictionaries.
      params: Tuple of parameter dictionaries.
      operands: Tuple of SSA operand dictionaries.
      attributes: Tuple of attribute dictionaries.
      results: Tuple of SSA result dictionaries.
      returns_type: Optional return type annotation string.
      returns_description: Optional return value description.
      raises: Tuple of raised exception names.
      docstring: Optional full docstring text.
      description: Optional TableGen description text.
      summary: Optional single-line TableGen summary.
      traits: Tuple of TableGen trait identifiers.
      regions: Tuple of region specifications.
      verification_rules: Structured verification rule metadata dictionary.
      region_signatures: Structured region signature metadata dictionary.
      assembly_format: Optional declarative MLIR assembly format string.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  api_path: str = ...
  name: str = ...
  class_name: str = ...
  dialect: str = ...
  kind: str = ...
  is_public: bool = ...
  has_varargs: bool = ...
  environment_tags: tuple[str, ...] = ...
  aliases: tuple[str, ...] = ...
  overloads: tuple[dict[str, JsonValue], ...] = ...
  params: tuple[dict[str, JsonValue], ...] = ...
  operands: tuple[dict[str, JsonValue], ...] = ...
  attributes: tuple[dict[str, JsonValue], ...] = ...
  results: tuple[dict[str, JsonValue], ...] = ...
  returns_type: str | None = ...
  returns_description: str | None = ...
  raises: tuple[str, ...] = ...
  docstring: str | None = ...
  description: str | None = ...
  summary: str | None = ...
  traits: tuple[str, ...] = ...
  regions: tuple[dict[str, JsonValue] | str, ...] = ...
  verification_rules: dict[str, JsonValue] = ...
  region_signatures: dict[str, JsonValue] = ...
  assembly_format: str | None = ...

def ensure_json_dict(
  value: JsonValue,
  context: str = ...,
) -> Result[SnapshotEnvelopeFault, dict[str, JsonValue]]:
  """Validate totally at runtime that `value` is a JSON dictionary.

  Args:
      value: Parsed JSON value to validate.
      context: Human-readable context included in error diagnostics.

  Returns:
      `Ok(dict)` if `value` is a `dict`, else `Err(SnapshotEnvelopeFault)`.
  """

def ensure_json_list(
  value: JsonValue,
  context: str = ...,
) -> Result[SnapshotEnvelopeFault, tuple[JsonValue, ...]]:
  """Validate totally at runtime that `value` is a JSON array, returning an immutable `tuple`.

  Args:
      value: Parsed JSON value to validate.
      context: Human-readable context included in error diagnostics.

  Returns:
      `Ok(tuple)` if `value` is a `list`, else `Err(SnapshotEnvelopeFault)`.
  """

_PresentT = typing.TypeVar("_PresentT")

def ensure_present(
  value: _PresentT | None,
  context: str = ...,
) -> Result[SnapshotEnvelopeFault, _PresentT]:
  """Validate totally at runtime that `value` is not `None`.

  Args:
      value: Optional value expected to be populated.
      context: Human-readable context included in error diagnostics.

  Returns:
      `Ok(value)` if non-`None`, else `Err(SnapshotEnvelopeFault)`.
  """

def json_dict_or_empty(value: JsonValue) -> dict[str, JsonValue]:
  """Fold `ensure_json_dict(value)` to a dictionary or `{}` when `value` is non-dict.

  Args:
      value: Candidate JSON value.

  Returns:
      Shallow copy of `value` when a `dict`, otherwise an empty dictionary `{}`.
  """

def json_tuple_or_empty(value: JsonValue) -> tuple[JsonValue, ...]:
  """Fold `ensure_json_list(value)` to an immutable `tuple` or `()` when `value` is non-list.

  Args:
      value: Candidate JSON value.

  Returns:
      Immutable tuple of `JsonValue` items when `value` is a `list`, otherwise `()`.
  """

__all__ = [
  "SCHEMA_VERSION",
  "CanonicalAttrSpec",
  "CanonicalOpSpec",
  "ExtendedGhostParam",
  "ExtendedGhostRef",
  "GhostInstructionRef",
  "GhostIsaRef",
  "GhostMlirRef",
  "GhostOperationRef",
  "GhostOverload",
  "GhostParam",
  "GhostPythonRef",
  "GhostRef",
  "GhostResult",
  "IRParameterRole",
  "IsaInstructionRecordModel",
  "JsonValue",
  "OperandDirection",
  "ParameterKind",
  "RawParamSpec",
  "ScalarValue",
  "SnapshotEnvelope",
  "SnapshotSymbolModel",
  "SymbolKind",
  "TableGenRecordModel",
  "WireSerializableProtocol",
  "ensure_json_dict",
  "ensure_json_list",
  "ensure_present",
  "json_dict_or_empty",
  "json_tuple_or_empty",
]
