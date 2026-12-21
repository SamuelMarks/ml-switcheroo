"""Strict type stubs for `ml_ecosystem_snapshots.frameworks._base` (v0.0.10)."""

import enum
import typing

import pydantic
import typing_extensions
from ml_ecosystem_snapshots.models import ScalarValue
from ml_ecosystem_snapshots.models import SymbolKind as SymbolKind
from ml_switcheroo_ir.schema.ghost import GhostRef

class CollectorDomain(str, enum.Enum):
  """Domain classification for snapshot collectors across Python, compiler IR, hardware ISA, C++, and DSL targets.

  Attributes:
      PYTHON_FRAMEWORK: Python ML framework collector domain.
      COMPILER_IR: Compiler IR dialect collector domain.
      HARDWARE_ISA: Hardware ISA instruction collector domain.
      CPP_RUNTIME: C++ runtime collector domain.
      DOCUMENT_DSL: Document DSL collector domain.
  """

  PYTHON_FRAMEWORK = "python_framework"
  COMPILER_IR = "compiler_ir"
  HARDWARE_ISA = "hardware_isa"
  CPP_RUNTIME = "cpp_runtime"
  DOCUMENT_DSL = "document_dsl"

@typing.runtime_checkable
class DomainSnapshotCollector(typing.Protocol):
  """Protocol for non-Python domain collectors (`COMPILER_IR`, `HARDWARE_ISA`, `CPP_RUNTIME`, `DOCUMENT_DSL`).

  Attributes:
      collector_domain: Target `CollectorDomain` classification.
      category_key: Snapshot category key emitted for this domain.
  """

  collector_domain: CollectorDomain
  category_key: str

  def collect_domain(self, include_nonpublic: bool = ...) -> list[GhostRef]:
    """Collect domain-native `GhostRef` symbols without `SemanticTier` shoehorning.

    Args:
        include_nonpublic: Whether to include non-public symbols.

    Returns:
        List of collected domain `GhostRef` items.
    """

class CanonicalParamSpec(pydantic.BaseModel):
  """Pydantic specification for a parameter inside a canonical Python op.

  Attributes:
      name: Parameter name.
      kind: Parameter kind string.
      default: Optional default value string.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  name: str
  kind: str = ...
  default: str | None = ...

class CanonicalPythonOpSpec(pydantic.BaseModel):
  """Pydantic specification for a canonical Python operation entry.

  Attributes:
      name: Unqualified operation name.
      api_path: Qualified API path string.
      kind: Symbol kind string.
      params: List of `CanonicalParamSpec` items.
      docstring: Optional docstring text.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  name: str
  api_path: str
  kind: str = ...
  params: list[CanonicalParamSpec] = ...
  docstring: str | None = ...

class CanonicalSubmoduleOpSpec(CanonicalPythonOpSpec):
  """Pydantic specification for a submodule-backed canonical Python operation entry.

  Attributes:
      submodule: Submodule name string.
  """

  submodule: str = ...

class CanonicalSsaAttrSpec(pydantic.BaseModel):
  """Pydantic specification for an attribute inside a canonical SSA op.

  Attributes:
      name: Attribute identifier name.
      type: Expected attribute value type string.
      default: Default scalar or list value.
      required: Whether the attribute is required.
      description: Optional attribute description text.
      options: Optional list of permitted scalar values.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  name: str
  type: str = ...
  default: ScalarValue | list[ScalarValue] = ...
  required: bool = ...
  description: str | None = ...
  options: list[ScalarValue] | None = ...

class CanonicalSsaOpSpec(pydantic.BaseModel):
  """Pydantic specification for a canonical SSA / hardware operation entry.

  Attributes:
      name: Operation name string.
      mnemonic: Hardware instruction mnemonic string.
      domain: Operator domain string.
      category: Category identifier string.
      address_space: Memory address space qualifier string.
      since_version: Optional operator schema version integer.
      inputs: List of positional input operand names.
      outputs: List of output result names.
      attributes: List of `CanonicalSsaAttrSpec` specifications.
      description: Human-readable operation description.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  name: str = ...
  mnemonic: str = ...
  domain: str = ...
  category: str = ...
  address_space: str = ...
  since_version: int | None = ...
  inputs: list[str] = ...
  outputs: list[str] = ...
  attributes: list[CanonicalSsaAttrSpec] = ...
  description: str = ...

CanonicalParamTuple: typing_extensions.TypeAlias = tuple[str, str, str | None]
CanonicalPythonOpTuple: typing_extensions.TypeAlias = tuple[str, str, str, list[CanonicalParamTuple], str]
CanonicalSubmoduleOpTuple: typing_extensions.TypeAlias = tuple[str, str, str, str, list[CanonicalParamTuple], str]

__all__ = [
  "CanonicalParamSpec",
  "CanonicalParamTuple",
  "CanonicalPythonOpSpec",
  "CanonicalPythonOpTuple",
  "CanonicalSsaAttrSpec",
  "CanonicalSsaOpSpec",
  "CanonicalSubmoduleOpSpec",
  "CanonicalSubmoduleOpTuple",
  "CollectorDomain",
  "DomainSnapshotCollector",
  "SymbolKind",
]
