"""Orthogonal Typeclass Protocols and Capability Witness Dictionaries for Framework Dialects.

Decomposes monolithic framework adapters into fine-grained, composable typeclasses
(`DialectIdentity`, `SemanticSpecProvider`, `PythonImportable`, `ExplicitRng`,
`DevicePlaceable`, `SerializationCapable`, `Checkpointable`, `HarnessExecutable`,
`SnapshotWirable`, and `CustomSyntaxDialect`) alongside an immutable witness
dictionary (`DialectCapabilities`).
"""

from __future__ import annotations

import dataclasses
import typing

import libcst as cst
from ml_switcheroo_ir.schema.ghost import SemanticTier, StandardMap
from pydantic import BaseModel, Field, JsonValue

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.enums import LiveRuntimeValue
from ml_switcheroo.frameworks.dialect_contracts import (
  ExecutableDialectContract as ExecutableDialectContract,
)
from ml_switcheroo.frameworks.dialect_contracts import (
  FrontendDialectContract as FrontendDialectContract,
)
from ml_switcheroo.frameworks.dialect_contracts import (
  SpatialLayout as SpatialLayout,
)
from ml_switcheroo.frameworks.dialect_contracts import (
  StateParadigm as StateParadigm,
)
from ml_switcheroo.frameworks.dialect_contracts import (
  resolve_dialect_contract as resolve_dialect_contract,
)
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits
from ml_switcheroo.types import has_protocol_attrs


class ImportConfig(BaseModel):
  """Configuration for an exposed Python namespace."""

  tier: SemanticTier = Field(description="The semantic category of this namespace.")
  recommended_alias: str | None = Field(default=None, description="Preferred alias (e.g., 'nn').")


@typing.runtime_checkable
class CustomParserProtocol(typing.Protocol):
  """Protocol for custom DSL parsers that emit a Python LibCST Module."""

  def parse(self) -> cst.Module:
    """Parse raw DSL source into a Python LibCST Module.

    Returns:
        Parsed Python LibCST `Module`.
    """
    ...


@typing.runtime_checkable
class RegisteredAdapterObject(typing.Protocol):
  """Base marker protocol satisfied by any full or partial adapter object."""


@typing.runtime_checkable
class DisplayNameBearing(typing.Protocol):
  """Atomic superclass typeclass for dialects exposing a human-readable `display_name`."""

  @property
  def display_name(self) -> str:
    """Return user-facing display label for the dialect.

    Returns:
        Human-readable framework or dialect name.
    """
    ...


@typing.runtime_checkable
class PriorityBearing(typing.Protocol):
  """Atomic superclass typeclass for dialects exposing `ui_priority` ordering."""

  @property
  def ui_priority(self) -> int:
    """Return integer UI sorting priority (lower values sort earlier).

    Returns:
        Integer priority value.
    """
    ...


@typing.runtime_checkable
class InheritanceBearing(typing.Protocol):
  """Atomic superclass typeclass for dialects declaring optional `inherits_from` lineage."""

  @property
  def inherits_from(self) -> str | None:
    """Return parent dialect key if this dialect is a flavour/child, else `None`.

    Returns:
        Parent framework key or `None`.
    """
    ...


@typing.runtime_checkable
class SupportedTiersBearing(typing.Protocol):
  """Atomic superclass typeclass for dialects exposing `supported_tiers`."""

  @property
  def supported_tiers(self) -> typing.Sequence[SemanticTier]:
    """Return semantic tiers supported by this dialect.

    Returns:
        Sequence of `SemanticTier` values.
    """
    ...


@typing.runtime_checkable
class StructuralTraitsBearing(typing.Protocol):
  """Atomic superclass typeclass for dialects exposing `structural_traits`."""

  @property
  def structural_traits(self) -> StructuralTraits:
    """Return `StructuralTraits` for this dialect.

    Returns:
        `StructuralTraits` model instance.
    """
    ...


@typing.runtime_checkable
class DialectIdentity(
  DisplayNameBearing,
  PriorityBearing,
  InheritanceBearing,
  SupportedTiersBearing,
  typing.Protocol,
):
  """Typeclass describing core identity, hierarchy, and tier metadata of a dialect."""


@typing.runtime_checkable
class SemanticSpecProvider(typing.Protocol):
  """Typeclass for dialects providing semantic mappings, ODL definitions, and traits."""

  @property
  def definitions(self) -> typing.Mapping[str, StandardMap]:
    """Return static spoke mappings from abstract operation IDs to `StandardMap` entries.

    Returns:
        Mapping of operation definitions.
    """
    ...

  @property
  def specifications(self) -> typing.Mapping[str, OperationDef]:
    """Return hub `OperationDef` specifications declared directly by this dialect.

    Returns:
        Mapping of canonical `OperationDef` models.
    """
    ...

  @property
  def structural_traits(self) -> StructuralTraits:
    """Return structural rewriting traits for classes, methods, and module bases.

    Returns:
        `StructuralTraits` model for this dialect.
    """
    ...

  @property
  def plugin_traits(self) -> PluginTraits:
    """Return plugin capability flags controlling functional/purity passes.

    Returns:
        `PluginTraits` model for this dialect.
    """
    ...

  def get_tiered_examples(self) -> dict[str, str]:
    """Return tiered sample code snippets keyed by tier identifier.

    Returns:
        Mapping of tier identifier to example snippet string.
    """
    ...

  def get_doc_url(self, api_name: str) -> str | None:
    """Resolve official API documentation URL for `api_name` if available.

    Args:
        api_name: Fully qualified API name.

    Returns:
        Documentation URL string or `None`.
    """
    ...


@typing.runtime_checkable
class PythonImportable(typing.Protocol):
  """Typeclass for dialects backed by importable Python module namespaces."""

  @property
  def import_alias(self) -> tuple[str, str]:
    """Return `(package_name, recommended_alias)` tuple for import synthesis.

    Returns:
        Tuple of canonical root package and recommended local alias.
    """
    ...

  @property
  def import_namespaces(self) -> typing.Mapping[str, dict[str, str] | ImportConfig]:
    """Return mapping of Python namespace paths to tier/alias `ImportConfig` metadata.

    Returns:
        Mapping of namespace strings to `ImportConfig` or raw config dicts.
    """
    ...

  @property
  def declared_magic_args(self) -> list[str]:
    """Return framework-injected magic parameter names (e.g., `'rngs'`).

    Returns:
        List of magic parameter names.
    """
    ...


@typing.runtime_checkable
class ExplicitRng(typing.Protocol):
  """Typeclass for dialects supporting PRNG seeding and explicit key splitting."""

  @property
  def rng_seed_methods(self) -> list[str]:
    """Return method names recognized as global RNG seed initializers.

    Returns:
        List of seed method names.
    """
    ...

  def get_rng_split_syntax(self, rng_var: str, key_var: str) -> str:
    """Return Python statement splitting `rng_var` into `(rng_var, key_var)`.

    Args:
        rng_var: Mutable/threaded RNG state variable name.
        key_var: Newly split per-call key variable name.

    Returns:
        Python source statement performing PRNG key splitting.
    """
    ...


@typing.runtime_checkable
class DevicePlaceable(typing.Protocol):
  """Typeclass for dialects supporting device allocation and availability expressions."""

  def get_device_syntax(self, device_type: str, device_index: str | None = None) -> str:
    """Return target expression constructing a device handle.

    Args:
        device_type: Device family expression string (e.g., `'cuda'`, `'cpu'`).
        device_index: Optional device ordinal expression string.

    Returns:
        Target Python expression representing the device.
    """
    ...

  def get_device_check_syntax(self) -> str:
    """Return target boolean expression checking accelerator availability.

    Returns:
        Target Python expression evaluating to a boolean.
    """
    ...


@typing.runtime_checkable
class SerializationCapable(typing.Protocol):
  """Typeclass for dialects supporting artifact save/load call translation."""

  def get_serialization_imports(self) -> list[str]:
    """Return import statements required for generated save/load expressions.

    Returns:
        List of Python import statement strings.
    """
    ...

  def get_serialization_syntax(
    self,
    op: str,
    file_arg: str,
    object_arg: str | None = None,
  ) -> str:
    """Return target save or load expression for `op`.

    Args:
        op: Operation kind (`'save'` or `'load'`).
        file_arg: Source expression for target file path.
        object_arg: Optional source expression for object being saved.

    Returns:
        Target Python serialization call expression.
    """
    ...


@typing.runtime_checkable
class Checkpointable(SerializationCapable, typing.Protocol):
  """Typeclass for dialects supporting standalone model weight checkpoint migration."""

  def get_weight_conversion_imports(self) -> list[str]:
    """Return import lines needed by generated standalone weight migration scripts.

    Returns:
        List of Python import statements.
    """
    ...

  def get_weight_load_code(self, path_var: str) -> str:
    """Return Python block loading raw weights from `path_var` into `raw_state`.

    Args:
        path_var: Variable name holding input checkpoint path.

    Returns:
        Multi-line Python source snippet loading `raw_state`.
    """
    ...

  def get_weight_save_code(self, state_var: str, path_var: str) -> str:
    """Return Python block saving `state_var` weights to `path_var`.

    Args:
        state_var: Variable name holding converted state dictionary.
        path_var: Variable name holding output checkpoint path.

    Returns:
        Multi-line Python source snippet persisting `state_var`.
    """
    ...

  def get_tensor_to_numpy_expr(self, tensor_var: str) -> str:
    """Return Python expression converting `tensor_var` into a NumPy `ndarray`.

    Args:
        tensor_var: Variable name holding a framework tensor.

    Returns:
        Python expression evaluating to a NumPy array.
    """
    ...


@typing.runtime_checkable
class LiveTensorConvertible(typing.Protocol):
  """Minimal runtime typeclass for converting fuzzed inputs into framework tensors."""

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert NumPy/Python input `data` into the dialect's live runtime representation.

    Args:
        data: Input value to convert.

    Returns:
        Converted framework tensor or passthrough value.
    """
    ...


@typing.runtime_checkable
class HarnessExecutable(LiveTensorConvertible, typing.Protocol):
  """Typeclass for dialects executable in equivalence verification harnesses."""

  @property
  def test_config(self) -> dict[str, str]:
    """Return codegen templates (`import`, `convert_input`, `to_numpy`) for test files.

    Returns:
        Dictionary of test template strings.
    """
    ...

  @property
  def harness_imports(self) -> list[str]:
    """Return import statements required by standalone verification harnesses.

    Returns:
        List of import statement strings.
    """
    ...

  def get_harness_init_code(self) -> str:
    """Return helper initialization code injected into standalone harnesses.

    Returns:
        Python source block defining harness initialization helpers.
    """
    ...

  def get_to_numpy_code(self) -> str:
    """Return Python snippet converting runtime object `obj` to a NumPy array.

    Returns:
        Python statement(s) returning a NumPy representation if matched.
    """
    ...


@typing.runtime_checkable
class SnapshotWirable(typing.Protocol):
  """Typeclass for dialects dynamically wiring entries into semantic snapshots."""

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """Mutate/populate dynamic framework wiring entries in `snapshot`.

    Args:
        snapshot: Mutable snapshot dictionary being assembled.
    """
    ...


@typing.runtime_checkable
class CustomSyntaxDialect(typing.Protocol):
  """Typeclass for non-Python dialects providing a custom CST parser factory."""

  def create_parser(self, code: str) -> CustomParserProtocol:
    """Create a custom DSL parser for `code`.

    Args:
        code: Raw source text in the custom dialect.

    Returns:
        Parser instance implementing `CustomParserProtocol`.
    """
    ...


@typing.runtime_checkable
class DialectContractBearing(typing.Protocol):
  """Protocol for executable tensor dialects providing a `v0.0.4` `FrontendDialectContract`."""

  @property
  def dialect_contract(self) -> ExecutableDialectContract:
    """Return the algebraic `FrontendDialectContract` for this dialect.

    Returns:
        `ExecutableDialectContract` witness.
    """
    ...


@dataclasses.dataclass(frozen=True, slots=True)
class DialectCapabilities:
  """Immutable dictionary of optional typeclass witnesses supported by a dialect.

  Attributes:
      python_imports: Witness for Python module/alias import resolution, if supported.
      rng: Witness for PRNG seed discovery and key splitting, if supported.
      device: Witness for device placement and availability syntax, if supported.
      serialization: Witness for `save`/`load` expression rewriting, if supported.
      checkpoint: Witness for standalone checkpoint weight migration, if supported.
      harness: Witness for equivalence test harness generation/execution, if supported.
      wiring: Witness for dynamic snapshot wiring hooks, if supported.
      custom_syntax: Witness for custom non-Python DSL parsing, if supported.
      dialect_contract: Algebraic `FrontendDialectContract` witness, if supported.
  """

  python_imports: PythonImportable | None = None
  rng: ExplicitRng | None = None
  device: DevicePlaceable | None = None
  serialization: SerializationCapable | None = None
  checkpoint: Checkpointable | None = None
  harness: HarnessExecutable | None = None
  wiring: SnapshotWirable | None = None
  custom_syntax: CustomSyntaxDialect | None = None
  dialect_contract: ExecutableDialectContract | None = None


@typing.runtime_checkable
class CapabilityBearingDialect(typing.Protocol):
  """Protocol for adapters exposing an explicit `DialectCapabilities` witness bundle."""

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return explicit `DialectCapabilities` witness bundle for this adapter.

    Returns:
        Frozen `DialectCapabilities` record.
    """
    ...


class FullRuntimeFrameworkAdapter(
  DialectIdentity,
  SemanticSpecProvider,
  PythonImportable,
  ExplicitRng,
  DevicePlaceable,
  Checkpointable,
  HarnessExecutable,
  SnapshotWirable,
  DialectContractBearing,
  typing.Protocol,
):
  """Composite protocol satisfied by full-featured Python ML runtime adapters."""


def resolve_dialect_capabilities(
  adapter: DialectIdentity | SemanticSpecProvider | CapabilityBearingDialect | RegisteredAdapterObject,
) -> DialectCapabilities:
  """Extract or structurally derive the `DialectCapabilities` witness dictionary for `adapter`.

  If `adapter` explicitly implements `CapabilityBearingDialect`, its declared
  `.capabilities` witness dictionary is returned directly; otherwise capabilities
  are derived structurally from runtime-checkable typeclass protocols.

  Args:
      adapter: Registered dialect adapter instance.

  Returns:
      Frozen `DialectCapabilities` bundle describing supported typeclasses.
  """
  if has_protocol_attrs(adapter, "capabilities") and isinstance(adapter, CapabilityBearingDialect):
    declared = adapter.capabilities
    if isinstance(declared, DialectCapabilities):
      return declared

  return DialectCapabilities(
    python_imports=(
      adapter
      if has_protocol_attrs(adapter, "import_alias", "import_namespaces", "declared_magic_args")
      and isinstance(adapter, PythonImportable)
      else None
    ),
    rng=(
      adapter
      if has_protocol_attrs(adapter, "rng_seed_methods", "get_rng_split_syntax") and isinstance(adapter, ExplicitRng)
      else None
    ),
    device=(
      adapter
      if has_protocol_attrs(adapter, "get_device_syntax", "get_device_check_syntax")
      and isinstance(adapter, DevicePlaceable)
      else None
    ),
    serialization=(
      adapter
      if has_protocol_attrs(adapter, "get_serialization_imports", "get_serialization_syntax")
      and isinstance(adapter, SerializationCapable)
      else None
    ),
    checkpoint=(
      adapter
      if has_protocol_attrs(
        adapter,
        "get_serialization_imports",
        "get_serialization_syntax",
        "get_weight_conversion_imports",
        "get_weight_load_code",
        "get_weight_save_code",
        "get_tensor_to_numpy_expr",
      )
      and isinstance(adapter, Checkpointable)
      else None
    ),
    harness=(
      adapter
      if has_protocol_attrs(
        adapter,
        "convert",
        "test_config",
        "harness_imports",
        "get_harness_init_code",
        "get_to_numpy_code",
      )
      and isinstance(adapter, HarnessExecutable)
      else None
    ),
    wiring=(adapter if has_protocol_attrs(adapter, "apply_wiring") and isinstance(adapter, SnapshotWirable) else None),
    custom_syntax=(
      adapter if has_protocol_attrs(adapter, "create_parser") and isinstance(adapter, CustomSyntaxDialect) else None
    ),
    dialect_contract=(
      adapter.dialect_contract
      if has_protocol_attrs(adapter, "dialect_contract") and isinstance(adapter, DialectContractBearing)
      else None
    ),
  )


__all__ = [
  "CapabilityBearingDialect",
  "Checkpointable",
  "CustomParserProtocol",
  "CustomSyntaxDialect",
  "DevicePlaceable",
  "DialectCapabilities",
  "DialectContractBearing",
  "DialectIdentity",
  "DisplayNameBearing",
  "ExecutableDialectContract",
  "ExplicitRng",
  "FrontendDialectContract",
  "FullRuntimeFrameworkAdapter",
  "HarnessExecutable",
  "ImportConfig",
  "InheritanceBearing",
  "LiveTensorConvertible",
  "PriorityBearing",
  "PythonImportable",
  "RegisteredAdapterObject",
  "SemanticSpecProvider",
  "SerializationCapable",
  "SnapshotWirable",
  "SpatialLayout",
  "StateParadigm",
  "SupportedTiersBearing",
  "resolve_dialect_capabilities",
  "resolve_dialect_contract",
]
