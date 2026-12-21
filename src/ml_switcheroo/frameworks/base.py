"""Base Protocol, Capability Registry, and Snapshot Helpers for Framework Adapters.

Defines `FrameworkAdapter` as the minimal composition of `DialectIdentity` and
`SemanticSpecProvider`, while exposing orthogonal typeclass lookup helpers
(`get_checkpointable`, `require_checkpointable`, `get_harness_executable`,
`get_device_placeable`, `get_explicit_rng`, `get_python_importable`, and
`get_capabilities`) via `AdapterRegistry`.
"""

from __future__ import annotations

import json
import logging
import os
import typing
from enum import Enum
from functools import lru_cache
from pathlib import Path

from ml_ecosystem_snapshots.models import GhostIsaRef, GhostMlirRef
from ml_ecosystem_snapshots.serialization import hydrate_ghost_ref
from ml_switcheroo_ir import Err, Ok, Result
from ml_switcheroo_ir.schema.ghost import GhostRef as GhostRef
from ml_switcheroo_ir.schema.ghost import SemanticTier as SemanticTier
from ml_switcheroo_ir.schema.ghost import StandardMap as StandardMap
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ml_switcheroo.core.dsl import OperationDef as OperationDef
from ml_switcheroo.exceptions import (
  ConfigurationError,
  SnapshotLoadError,
  UnsupportedCapabilityError,
)
from ml_switcheroo.frameworks.typeclasses import (
  CapabilityBearingDialect as CapabilityBearingDialect,
)
from ml_switcheroo.frameworks.typeclasses import (
  Checkpointable as Checkpointable,
)
from ml_switcheroo.frameworks.typeclasses import (
  CustomParserProtocol as CustomParserProtocol,
)
from ml_switcheroo.frameworks.typeclasses import (
  CustomSyntaxDialect as CustomSyntaxDialect,
)
from ml_switcheroo.frameworks.typeclasses import (
  DevicePlaceable as DevicePlaceable,
)
from ml_switcheroo.frameworks.typeclasses import (
  DialectCapabilities as DialectCapabilities,
)
from ml_switcheroo.frameworks.typeclasses import (
  DialectContractBearing as DialectContractBearing,
)
from ml_switcheroo.frameworks.typeclasses import (
  DialectIdentity as DialectIdentity,
)
from ml_switcheroo.frameworks.typeclasses import (
  DisplayNameBearing as DisplayNameBearing,
)
from ml_switcheroo.frameworks.typeclasses import (
  ExecutableDialectContract as ExecutableDialectContract,
)
from ml_switcheroo.frameworks.typeclasses import (
  ExplicitRng as ExplicitRng,
)
from ml_switcheroo.frameworks.typeclasses import (
  FrontendDialectContract as FrontendDialectContract,
)
from ml_switcheroo.frameworks.typeclasses import (
  FullRuntimeFrameworkAdapter as FullRuntimeFrameworkAdapter,
)
from ml_switcheroo.frameworks.typeclasses import (
  HarnessExecutable as HarnessExecutable,
)
from ml_switcheroo.frameworks.typeclasses import (
  ImportConfig as ImportConfig,
)
from ml_switcheroo.frameworks.typeclasses import (
  InheritanceBearing as InheritanceBearing,
)
from ml_switcheroo.frameworks.typeclasses import (
  LiveTensorConvertible as LiveTensorConvertible,
)
from ml_switcheroo.frameworks.typeclasses import (
  PriorityBearing as PriorityBearing,
)
from ml_switcheroo.frameworks.typeclasses import (
  PythonImportable as PythonImportable,
)
from ml_switcheroo.frameworks.typeclasses import (
  RegisteredAdapterObject as RegisteredAdapterObject,
)
from ml_switcheroo.frameworks.typeclasses import (
  SemanticSpecProvider as SemanticSpecProvider,
)
from ml_switcheroo.frameworks.typeclasses import (
  SerializationCapable as SerializationCapable,
)
from ml_switcheroo.frameworks.typeclasses import (
  SnapshotWirable as SnapshotWirable,
)
from ml_switcheroo.frameworks.typeclasses import (
  SpatialLayout as SpatialLayout,
)
from ml_switcheroo.frameworks.typeclasses import (
  StateParadigm as StateParadigm,
)
from ml_switcheroo.frameworks.typeclasses import (
  StructuralTraitsBearing as StructuralTraitsBearing,
)
from ml_switcheroo.frameworks.typeclasses import (
  SupportedTiersBearing as SupportedTiersBearing,
)
from ml_switcheroo.frameworks.typeclasses import (
  resolve_dialect_capabilities as resolve_dialect_capabilities,
)
from ml_switcheroo.frameworks.typeclasses import (
  resolve_dialect_contract as resolve_dialect_contract,
)
from ml_switcheroo.semantics.schema import PluginTraits as PluginTraits
from ml_switcheroo.semantics.schema import StructuralTraits as StructuralTraits

SNAPSHOT_DIR: Path | None = None

_ADAPTER_SNAPSHOT_PREFIXES: typing.Final[dict[str, tuple[str, ...]]] = {
  "cpp": ("cpp", "cpp_runtime"),
  "html": ("html", "html_dsl"),
  "ml_switcheroo_ir": ("ml_switcheroo_ir", "ir"),
  "paxml": ("paxml", "pax"),
  "ptx": ("ptx", "nvidia_ptx"),
  "rdna": ("rdna", "amd_rdna"),
  "wasm": ("wasm", "wasm_simd"),
  "webgpu": ("webgpu", "wgsl"),
}


def _snapshot_version_sort_key(path: Path) -> tuple[tuple[int, int | str], ...]:
  """Compute a natural semantic-version sort key for `<prefix>_v<version>.json` filenames.

  Args:
      path: Candidate snapshot JSON file path.

  Returns:
      Tuple of `(tag, value)` pairs ordering numeric version segments numerically.
  """
  stem = path.stem
  ver_part = stem.rsplit("_v", 1)[-1] if "_v" in stem else stem
  normalized = ver_part.replace("-", ".").replace("_", ".")
  tokens: list[tuple[int, int | str]] = []
  for part in normalized.split("."):
    if part.isdigit():
      tokens.append((1, int(part)))
    else:
      tokens.append((0, part))
  return tuple(tokens)


def _normalize_raw_ghost_item(cat_key: str, item: typing.Mapping[str, JsonValue]) -> dict[str, JsonValue]:
  """Normalize raw Ghost Protocol v2 envelope fields before `hydrate_ghost_ref`.

  Args:
      cat_key: Envelope category name containing `item`.
      item: Raw JSON dictionary entry from the snapshot envelope.

  Returns:
      Normalized copy with `api_path`, inferred `domain_type`, and lifted ISA `operand_signatures`.
  """
  norm_item: dict[str, JsonValue] = dict(item)
  if "api_path" not in norm_item and isinstance(norm_item.get("name"), str):
    norm_item["api_path"] = norm_item["name"]
  if norm_item.get("domain_type") is None:
    raw_kind = norm_item.get("kind")
    kind_lower = raw_kind.lower() if isinstance(raw_kind, str) else ""
    cat_lower = cat_key.lower()
    if kind_lower == "instruction" or cat_lower in ("instructions", "isa"):
      norm_item["domain_type"] = "instruction"
    elif kind_lower == "operation" or cat_lower in ("operations", "mlir"):
      norm_item["domain_type"] = "operation"
  if norm_item.get("domain_type") in ("isa", "instruction") and norm_item.get("operand_signatures") is None:
    dom_meta = norm_item.get("domain_metadata")
    if isinstance(dom_meta, dict) and isinstance(dom_meta.get("operand_signatures"), list):
      norm_item["operand_signatures"] = dom_meta["operand_signatures"]
  return norm_item


def resolve_snapshot_dir(snapshot_dir: Path | None = None) -> Path | None:
  """Resolve the snapshot directory from explicit argument, override, env var, or installed package.

  Args:
      snapshot_dir: Optional explicit snapshot directory path.

  Returns:
      Resolved directory path if configured or installed, otherwise `None`.
  """
  if snapshot_dir is not None:
    return snapshot_dir
  if SNAPSHOT_DIR is not None:
    return SNAPSHOT_DIR
  env_dir = os.environ.get("ML_SWITCHEROO_SNAPSHOT_DIR", "").strip()
  if env_dir:
    return Path(env_dir)
  import ml_ecosystem_snapshots

  pkg_file = ml_ecosystem_snapshots.__file__
  if pkg_file:
    return Path(pkg_file).resolve().parent
  return None


class InitMode(str, Enum):
  """Initialization mode for framework adapters."""

  LIVE = "live"
  GHOST = "ghost"


class FrameworkAdapter(DialectIdentity, SemanticSpecProvider, typing.Protocol):
  """Minimal base protocol for any dialect or framework registered in `ml-switcheroo`.

  Combines `DialectIdentity` and `SemanticSpecProvider` without forcing non-runtime
  dialects (TikZ, LaTeX, HTML, MLIR, RDNA, SASS) to stub Python imports, RNG
  splitting, weight checkpointing, or NumPy tensor conversion.
  """

  def __init__(self) -> None:
    """Initialize the framework adapter instance."""
    ...


def try_load_snapshot_for_adapter(
  fw_key: str,
  snapshot_dir: Path | None = None,
) -> Result[SnapshotLoadError, dict[str, JsonValue]]:
  """Load the most recent snapshot JSON for `fw_key`, returning an explicit `Result`.

  Args:
      fw_key: Canonical framework identifier key.
      snapshot_dir: Optional explicit directory containing `<fw_key>_v*.json` files.

  Returns:
      `Ok(dict)` when parsed cleanly, or `Err(SnapshotLoadError)` when missing or malformed.
  """
  resolved_dir = resolve_snapshot_dir(snapshot_dir)
  if resolved_dir is None or not resolved_dir.exists():
    return Err(SnapshotLoadError(f"Snapshot directory unavailable for '{fw_key}'."))
  prefixes = _ADAPTER_SNAPSHOT_PREFIXES.get(fw_key, (fw_key,))
  search_dirs: list[Path] = [resolved_dir]
  nested_dir = resolved_dir / "snapshots"
  if nested_dir.is_dir():
    search_dirs.append(nested_dir)
  matched: list[Path] = []
  for candidate_dir in search_dirs:
    for prefix in prefixes:
      matched.extend(candidate_dir.glob(f"{prefix}_v*.json"))
  candidates = sorted(matched, key=_snapshot_version_sort_key)
  if not candidates:
    return Err(SnapshotLoadError(f"No snapshot files matching '{fw_key}_v*.json' in {resolved_dir}."))
  target = candidates[-1]
  try:
    with open(target, encoding="utf-8") as handle:
      data: JsonValue = json.load(handle)
  except (json.JSONDecodeError, OSError) as exc:
    logging.error(f"Failed to load snapshot {target}: {exc}")
    return Err(SnapshotLoadError(f"Failed to load snapshot {target}: {exc}"))
  if not isinstance(data, dict):
    return Err(SnapshotLoadError(f"Snapshot {target} root must be a JSON object."))
  return Ok(data)


def load_snapshot_for_adapter(fw_key: str, snapshot_dir: Path | None = None) -> dict[str, JsonValue]:
  """Load the most recent snapshot JSON data for `fw_key`, falling back to `{}` on error.

  Args:
      fw_key: Identifier key representing the framework adapter.
      snapshot_dir: Optional explicit directory containing `<fw_key>_v*.json` files.

  Returns:
      Parsed JSON snapshot dictionary, or `{}` if unavailable or malformed.
  """
  loaded = try_load_snapshot_for_adapter(fw_key, snapshot_dir=snapshot_dir)
  if isinstance(loaded, Ok):
    return loaded.value
  return {}


class FrameworkSnapshot(BaseModel):
  """Typed Ghost Protocol snapshot container wrapping validated `GhostRef` entries.

  Attributes:
      version: Framework version string recorded in the snapshot envelope, if any.
      categories: Mapping from semantic tier key to validated `GhostRef` definitions.
  """

  model_config = ConfigDict(extra="ignore")

  version: str = ""
  categories: dict[str, list[GhostRef]] = Field(default_factory=dict)

  def is_empty(self) -> bool:
    """Check whether the snapshot holds neither categorized entries nor version metadata.

    Returns:
        `True` when both `categories` and `version` are empty.
    """
    return not self.categories and not self.version

  @classmethod
  def from_raw(
    cls,
    raw: "FrameworkSnapshot | typing.Mapping[str, JsonValue] | None",
  ) -> "FrameworkSnapshot":
    """Validate an arbitrary snapshot mapping or `FrameworkSnapshot` into a typed model.

    Args:
        raw: Optional `FrameworkSnapshot` instance or raw JSON mapping.

    Returns:
        Validated `FrameworkSnapshot` wrapping `GhostRef` entries.
    """
    if isinstance(raw, cls):
      return raw
    if not isinstance(raw, typing.Mapping) or not raw:
      return cls()
    raw_version = raw.get("version")
    version_str = (
      str(raw_version) if isinstance(raw_version, (str, int, float)) and not isinstance(raw_version, bool) else ""
    )
    parsed_cats: dict[str, list[GhostRef]] = {}
    raw_cats = raw.get("categories")
    if isinstance(raw_cats, typing.Mapping):
      for cat_key, raw_list in raw_cats.items():
        if isinstance(raw_list, list):
          cat_refs: list[GhostRef] = []
          for item in raw_list:
            if isinstance(item, dict):
              norm_item = _normalize_raw_ghost_item(str(cat_key), item)
              hyd = hydrate_ghost_ref(norm_item)
              if isinstance(hyd, Ok):
                cat_refs.append(hyd.value)
              else:
                cat_refs.append(GhostRef.model_validate(item))
          parsed_cats[str(cat_key)] = cat_refs
    return cls(version=version_str, categories=parsed_cats)

  def get_category(self, category: SemanticTier) -> list[GhostRef]:
    """Retrieve validated `GhostRef` entries for `category`.

    Args:
        category: Semantic tier category to extract.

    Returns:
        List of `GhostRef` entries for `category`.
    """
    return list(self.categories.get(category.value, []))

  def isa_instructions(self) -> list[GhostIsaRef]:
    """Return all hydrated Ghost Protocol v2 `GhostIsaRef` entries across all categories.

    Returns:
        List of `GhostIsaRef` instruction models.
    """
    return [ref for refs in self.categories.values() for ref in refs if isinstance(ref, GhostIsaRef)]

  def mlir_operations(self) -> list[GhostMlirRef]:
    """Return all hydrated Ghost Protocol v2 `GhostMlirRef` entries across all categories.

    Returns:
        List of `GhostMlirRef` operation models.
    """
    return [ref for refs in self.categories.values() for ref in refs if isinstance(ref, GhostMlirRef)]

  def elements(self) -> list[GhostRef]:
    """Return all hydrated Ghost Protocol v2 document DSL entries (`categories['elements']` or `kind == 'element'`).

    Returns:
        List of `GhostRef` element and macro models.
    """
    return [
      ref
      for cat_key, refs in self.categories.items()
      for ref in refs
      if cat_key == "elements" or ref.kind.lower() == "element"
    ]


class SnapshotBackedAdapter:
  """Composition helper managing live/ghost initialization mode and typed snapshot lookup.

  Attributes:
      framework_key: Canonical framework key used when loading fallback snapshots.
      mode: Active initialization mode (`InitMode.LIVE` or `InitMode.GHOST`).
      snapshot: Validated `FrameworkSnapshot` model loaded in ghost mode.
      snapshot_data: Alias to `snapshot` holding the typed `FrameworkSnapshot` model.
  """

  def __init__(
    self,
    framework_key: str,
    *,
    is_live_available: bool = True,
    loader: typing.Callable[[str], FrameworkSnapshot | dict[str, JsonValue] | None] | None = None,
    missing_message: str | None = None,
  ) -> None:
    """Initialize snapshot-backed state for a framework adapter.

    Args:
        framework_key: Canonical framework identifier (e.g., `'torch'`, `'jax'`).
        is_live_available: Whether the live Python framework package is importable.
        loader: Optional snapshot loader override (defaults to `load_snapshot_for_adapter`).
        missing_message: Optional debug log message emitted when ghost snapshot data is absent.
    """
    self.framework_key: str = framework_key
    if is_live_available:
      self.mode: InitMode = InitMode.LIVE
      self.snapshot: FrameworkSnapshot = FrameworkSnapshot()
    else:
      self.mode = InitMode.GHOST
      active_loader = loader if loader is not None else load_snapshot_for_adapter
      loaded = active_loader(framework_key)
      self.snapshot = FrameworkSnapshot.from_raw(loaded)
      if (
        loaded is None or loaded == {} or (isinstance(loaded, FrameworkSnapshot) and loaded.is_empty())
      ) and missing_message:
        logging.debug(missing_message)
    self.snapshot_data: FrameworkSnapshot = self.snapshot

  @staticmethod
  def collect_ghost_from(
    snapshot_data: FrameworkSnapshot | typing.Mapping[str, JsonValue] | None,
    category: SemanticTier,
  ) -> list[GhostRef]:
    """Hydrate `GhostRef` entries for `category` from a `FrameworkSnapshot` or mapping.

    Args:
        snapshot_data: Typed `FrameworkSnapshot`, raw snapshot mapping, or `None`.
        category: Semantic tier category to extract.

    Returns:
        Validated list of `GhostRef` models for `category`.
    """
    if snapshot_data is None:
      return []
    return FrameworkSnapshot.from_raw(snapshot_data).get_category(category)

  def collect_ghost(self, category: SemanticTier) -> list[GhostRef]:
    """Hydrate `GhostRef` entries for `category` from `self.snapshot`.

    Args:
        category: Semantic tier category to extract.

    Returns:
        Validated list of `GhostRef` models for `category`.
    """
    return self.snapshot.get_category(category)


AdapterT = typing.TypeVar("AdapterT")


def _is_adapter_class(
  cls: AdapterT | type[FrameworkAdapter],
) -> typing.TypeGuard[type[FrameworkAdapter]]:
  """Verify whether a decorated object is a valid framework adapter class.

  Args:
      cls: Candidate class being registered in the adapter registry.

  Returns:
      `True` if `cls` is a class type, narrowing it to `type[FrameworkAdapter]`.
  """
  return isinstance(cls, type)


class AdapterRegistry:
  """Explicit registry encapsulating `FrameworkAdapter` classes and capability resolution.

  Attributes:
      adapters: Mapping from canonical framework identifiers to `FrameworkAdapter` classes.
  """

  def __init__(self) -> None:
    """Initialize an empty framework adapter registry."""
    self.adapters: dict[str, type[FrameworkAdapter]] = {}
    self._instances: dict[str, FrameworkAdapter] = {}

  def register_class(self, name: str, cls: type[FrameworkAdapter]) -> None:
    """Register an adapter class under `name` and invalidate any cached instance.

    Args:
        name: Canonical framework identifier.
        cls: Concrete `FrameworkAdapter` implementation class.
    """
    self.adapters[name] = cls
    self._instances.pop(name, None)

  def register(self, name: str) -> typing.Callable[[AdapterT], AdapterT]:
    """Create a class decorator registering a `FrameworkAdapter` implementation under `name`.

    Args:
        name: Canonical framework identifier.

    Returns:
        Decorator returning the registered class unchanged.
    """

    def wrapper(cls: AdapterT) -> AdapterT:
      """Validate and register `cls` in this `AdapterRegistry`.

      Args:
          cls: Concrete `FrameworkAdapter` implementation class.

      Returns:
          Unchanged `cls`.

      Raises:
          ConfigurationError: If `cls` is not a class object.
      """
      reg_cls: AdapterT | type[FrameworkAdapter] = cls
      if not _is_adapter_class(reg_cls):
        raise ConfigurationError(f"Adapter registered for '{name}' must be a class.")
      self.register_class(name, reg_cls)
      return cls

    return wrapper

  def available_frameworks(self) -> list[str]:
    """Return all registered framework identifiers.

    Returns:
        List of registered framework names.
    """
    return list(self.adapters.keys())

  def get_adapter_class(self, name: str) -> type[FrameworkAdapter] | None:
    """Look up the registered adapter class for `name` (or `{name}_nnx` fallback).

    Args:
        name: Registered framework name.

    Returns:
        Registered `FrameworkAdapter` class if found, else `None`.
    """
    return self.adapters.get(name) or self.adapters.get(f"{name}_nnx")

  def get_adapter(self, name: str) -> FrameworkAdapter | None:
    """Return a cached `FrameworkAdapter` instance for `name`, instantiating lazily on first request.

    Args:
        name: Registered framework name.

    Returns:
        Cached `FrameworkAdapter` instance if registered, otherwise `None`.
    """
    if name in self._instances:
      return self._instances[name]
    cls = self.get_adapter_class(name)
    if cls is not None:
      instance: FrameworkAdapter = cls()
      self._instances[name] = instance
      return instance
    return None

  def get_capabilities(self, name: str) -> DialectCapabilities | None:
    """Resolve the `DialectCapabilities` witness bundle for registered dialect `name`.

    Args:
        name: Registered dialect identifier.

    Returns:
        Frozen `DialectCapabilities` bundle if `name` is registered, else `None`.
    """
    adapter = self.get_adapter(name)
    if adapter is None:
      return None
    return resolve_dialect_capabilities(adapter)

  def clear_cache(self) -> None:
    """Clear all cached `FrameworkAdapter` instances."""
    self._instances.clear()

  def snapshot(self) -> dict[str, type[FrameworkAdapter]]:
    """Return a shallow copy of the registered adapter classes mapping.

    Returns:
        Copy of `self.adapters`.
    """
    return self.adapters.copy()

  def restore(self, state: typing.Mapping[str, type[FrameworkAdapter]]) -> None:
    """Restore registered adapter classes from `state` and clear cached instances.

    Args:
        state: Saved mapping of framework names to adapter classes.
    """
    self.adapters.clear()
    self.adapters.update(state)
    self._instances.clear()


@lru_cache(maxsize=1)
def get_default_adapter_registry() -> AdapterRegistry:
  """Return the lazily instantiated default `AdapterRegistry`.

  Returns:
      Default `AdapterRegistry` instance.
  """
  return AdapterRegistry()


def register_framework(name: str) -> typing.Callable[[AdapterT], AdapterT]:
  """Get a decorator to register concrete `FrameworkAdapter` classes under a specific name.

  Args:
      name: Global registration key/name for the framework.

  Returns:
      Decorator mapping the decorated class to `name` in the default `AdapterRegistry`.
  """
  return get_default_adapter_registry().register(name)


def available_frameworks() -> list[str]:
  """Retrieve the names of all currently registered framework adapters.

  Returns:
      List of registered framework adapter keys.
  """
  return get_default_adapter_registry().available_frameworks()


def get_adapter_class(name: str) -> type[FrameworkAdapter] | None:
  """Return the registered `FrameworkAdapter` class for `name` without instantiating it.

  Args:
      name: Registered name of the framework adapter.

  Returns:
      Registered `FrameworkAdapter` class if found, else `None`.
  """
  return get_default_adapter_registry().get_adapter_class(name)


def get_adapter(name: str) -> FrameworkAdapter | None:
  """Instantiate and return the registered `FrameworkAdapter` for `name`.

  Args:
      name: Registered name of the framework adapter.

  Returns:
      Instance of `FrameworkAdapter` if registered, otherwise `None`.
  """
  return get_default_adapter_registry().get_adapter(name)


def get_capabilities(name: str) -> DialectCapabilities | None:
  """Return the `DialectCapabilities` witness dictionary for dialect `name`.

  Args:
      name: Registered dialect key.

  Returns:
      `DialectCapabilities` if `name` is registered, else `None`.
  """
  return get_default_adapter_registry().get_capabilities(name)


def get_python_importable(name: str) -> PythonImportable | None:
  """Return the `PythonImportable` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `PythonImportable` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.python_imports if caps is not None else None


def get_explicit_rng(name: str) -> ExplicitRng | None:
  """Return the `ExplicitRng` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `ExplicitRng` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.rng if caps is not None else None


def get_device_placeable(name: str) -> DevicePlaceable | None:
  """Return the `DevicePlaceable` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `DevicePlaceable` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.device if caps is not None else None


def get_serialization_capable(name: str) -> SerializationCapable | None:
  """Return the `SerializationCapable` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `SerializationCapable` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.serialization if caps is not None else None


def get_checkpointable(name: str) -> Checkpointable | None:
  """Return the `Checkpointable` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `Checkpointable` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.checkpoint if caps is not None else None


def require_checkpointable(name: str) -> Result[UnsupportedCapabilityError, Checkpointable]:
  """Require a `Checkpointable` witness for `name`, returning an explicit `Result`.

  Args:
      name: Registered dialect key.

  Returns:
      `Ok(Checkpointable)` if supported, else `Err(UnsupportedCapabilityError)`.
  """
  witness = get_checkpointable(name)
  if witness is None:
    return Err(UnsupportedCapabilityError(f"Dialect '{name}' does not implement Checkpointable weight migration."))
  return Ok(witness)


def get_harness_executable(name: str) -> HarnessExecutable | None:
  """Return the `HarnessExecutable` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `HarnessExecutable` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.harness if caps is not None else None


def get_snapshot_wirable(name: str) -> SnapshotWirable | None:
  """Return the `SnapshotWirable` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `SnapshotWirable` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.wiring if caps is not None else None


def get_custom_syntax_dialect(name: str) -> CustomSyntaxDialect | None:
  """Return the `CustomSyntaxDialect` witness for dialect `name` if supported.

  Args:
      name: Registered dialect key.

  Returns:
      `CustomSyntaxDialect` witness or `None`.
  """
  caps = get_capabilities(name)
  return caps.custom_syntax if caps is not None else None


__all__ = [
  "AdapterRegistry",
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
  "FrameworkAdapter",
  "FrameworkSnapshot",
  "FrontendDialectContract",
  "FullRuntimeFrameworkAdapter",
  "GhostRef",
  "HarnessExecutable",
  "ImportConfig",
  "InheritanceBearing",
  "InitMode",
  "LiveTensorConvertible",
  "OperationDef",
  "PluginTraits",
  "PriorityBearing",
  "PythonImportable",
  "RegisteredAdapterObject",
  "SemanticSpecProvider",
  "SemanticTier",
  "SerializationCapable",
  "SnapshotBackedAdapter",
  "SnapshotWirable",
  "SpatialLayout",
  "StandardMap",
  "StateParadigm",
  "StructuralTraits",
  "SupportedTiersBearing",
  "available_frameworks",
  "get_adapter",
  "get_adapter_class",
  "get_capabilities",
  "get_checkpointable",
  "get_custom_syntax_dialect",
  "get_default_adapter_registry",
  "get_device_placeable",
  "get_explicit_rng",
  "get_harness_executable",
  "get_python_importable",
  "get_serialization_capable",
  "get_snapshot_wirable",
  "load_snapshot_for_adapter",
  "register_framework",
  "require_checkpointable",
  "resolve_dialect_capabilities",
  "resolve_dialect_contract",
  "resolve_snapshot_dir",
  "try_load_snapshot_for_adapter",
]
