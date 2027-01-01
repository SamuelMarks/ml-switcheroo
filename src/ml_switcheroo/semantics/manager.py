"""SemanticsManager for Knowledge Base Loading and Updating.

This module acts as the central database and coordinator for the Semantic
Knowledge Base. It delegates file loading and registry introspection to helper
modules, serving as the primary API for querying operation definitions.

Core Responsibilities:
1.  **State Management**: Holds the merged view of operations, traits, and aliases.
2.  **Querying**: Resolves Abstract Operations to Framework-Specific Variants.
3.  **Coordination**: Triggers file loaders and code hydrators on initialization.
"""

import copy
import json
import logging
import types
import typing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ml_ecosystem_snapshots.diff import DiffableSnapshotInput, DiffResult
from ml_ecosystem_snapshots.errors import (
  GroundingBatchFault,
  IntrospectionFault,
  SnapshotDomainError,
  SnapshotEnvelopeFault,
  SnapshotNotFoundFault,
)
from ml_ecosystem_snapshots.grounding.models import GroundingReport
from ml_ecosystem_snapshots.odl import dump_odl_yaml_str
from ml_ecosystem_snapshots.typeclasses import DIFF_CHANGELOG_PRETTY
from ml_switcheroo_ir import Err, NonEmpty, Ok, Result
from ml_switcheroo_types import SemanticTier as SemanticTier
from pydantic import JsonValue

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, PatternDef
from ml_switcheroo.enums import OdlSpecValue

# Use base directly to avoid cycle
from ml_switcheroo.frameworks.base import FrameworkAdapter, get_adapter

# New modular loaders
from ml_switcheroo.semantics.file_loader import KnowledgeBaseLoader
from ml_switcheroo.semantics.overlay_monoid import JSON_OBJECT_CODEC, decode_json_path
from ml_switcheroo.semantics.paths import resolve_odl_operations_dir, resolve_semantics_dir
from ml_switcheroo.semantics.registry_loader import RegistryLoader
from ml_switcheroo.semantics.schema import FrameworkTraits
from ml_switcheroo.types import (
  AbstractOpId,
  ApiPath,
  FrameworkId,
  PartialProtocol,
  SymbolPath,
  parse_abstract_op_id,
  parse_api_path,
  parse_framework_id,
  parse_symbol_path,
)

logger = logging.getLogger(__name__)


@typing.runtime_checkable
class _ValidationStatusBearing(typing.Protocol):
  """Protocol for manager instances exposing ``_validation_status``."""

  @property
  def _validation_status(self) -> typing.Mapping[str, bool]:
    """Return operation verification map.

    Returns:
        Operation verification map.
    """
    ...


@dataclass
class _ManagerStateSnapshot:
  """Cached state snapshot for ``SemanticsManager``.

  Attributes:
      data: The data (`dict[str, dict[str, JsonValue]]`).
      operations: Validated ``OperationDef`` models keyed by abstract operation ID.
      framework_configs: The framework configs (`dict[str, dict[str, JsonValue]]`).
      framework_traits: Validated ``FrameworkTraits`` models keyed by framework ID.
      test_templates: The test templates (`dict[str, dict[str, str]]`).
      known_rng_methods: The known rng methods (`set[str]`).
      known_magic_args: The known magic args (`set[str]`).
      patterns: The patterns (`list[PatternDef]`).
      reverse_index: The reverse index (`dict[str, tuple[str, dict[str, JsonValue]]]`).
      typed_reverse_index: Reverse index mapping concrete APIs directly to ``(abstract_id, OperationDef)``.
      variant_cache: The variant cache (`dict[tuple[str, str], dict[str, JsonValue] | None]`).
      typed_variant_cache: Typed cache mapping ``(abstract_id, framework)`` to ``FrameworkVariant | None``.
      key_origins: The key origins (`dict[str, str]`).
      validation_status: The validation status (`dict[str, bool]`).
      providers: The providers (`dict[str, dict[SemanticTier | str, dict[str, str | None]]]`).
      source_registry: The source registry (`dict[str, tuple[str, SemanticTier | str]]`).
  """

  data: dict[str, dict[str, JsonValue]]
  operations: dict[str, OperationDef]
  framework_configs: dict[str, dict[str, JsonValue]]
  framework_traits: dict[str, FrameworkTraits]
  test_templates: dict[str, dict[str, str]]
  known_rng_methods: set[str]
  known_magic_args: set[str]
  patterns: list[PatternDef]
  reverse_index: dict[str, tuple[str, dict[str, JsonValue]]]
  typed_reverse_index: dict[str, tuple[str, OperationDef]]
  variant_cache: dict[tuple[str, str], dict[str, JsonValue] | None]
  typed_variant_cache: dict[tuple[str, str], FrameworkVariant | None]
  key_origins: dict[str, str]
  validation_status: dict[str, bool]
  providers: dict[str, dict[SemanticTier | str, dict[str, str | None]]]
  source_registry: dict[str, tuple[str, SemanticTier | str]]


@lru_cache(maxsize=1)
def _get_cached_default_snapshot() -> _ManagerStateSnapshot:
  """Build and cache the default ``SemanticsManager`` state snapshot via ``functools.lru_cache``.

  Returns:
      Cached ``_ManagerStateSnapshot`` populated from knowledge graph files and active registries.
  """
  mgr = SemanticsManager(load_defaults=False)
  mgr._load_from_sources()
  return mgr._save_to_cache()


def clear_semantics_cache() -> None:
  """Clear the ``lru_cache`` holding the default ``SemanticsManager`` state snapshot."""
  _get_cached_default_snapshot.cache_clear()


@typing.runtime_checkable
class _InheritsFromProtocol(typing.Protocol):
  """Protocol for adapters exposing `inherits_from`.

  Attributes:
      inherits_from: The inherits from (`str | None`).
  """

  inherits_from: str | None


@typing.runtime_checkable
class _OperationsStoreBearing(typing.Protocol):
  """Protocol for managers exposing ``operations``.

  Attributes:
      operations: Canonical ``OperationDef`` dictionary.
  """

  operations: dict[str, OperationDef]


@typing.runtime_checkable
class _FrameworkTraitsStoreBearing(typing.Protocol):
  """Protocol for managers exposing ``framework_traits``.

  Attributes:
      framework_traits: Canonical ``FrameworkTraits`` dictionary.
  """

  framework_traits: dict[str, FrameworkTraits]


class SemanticsManager:
  """Central database for semantic mappings and configuration.

  It aggregates data from sources:
  1.  **File System**: JSON Specs (`semantics/`) and Overlays (`snapshots/`).
  2.  **Code Registry**: Python classes (`FrameworkAdapter`, `Plugin`).
  """

  def __init__(self, *, load_defaults: bool = True) -> None:
    """Initialize the manager and optionally hydrate from cached knowledge sources.

    Args:
        load_defaults: When True (default), restores knowledge graph and registry definitions
            from the ``lru_cache``-backed default snapshot. When False, initializes an empty manager.
    """
    # Core Data Stores
    self.data: dict[str, dict[str, JsonValue]] = {}
    self.operations: dict[str, OperationDef] = {}
    self.framework_configs: dict[str, dict[str, JsonValue]] = {}
    self.framework_traits: dict[str, FrameworkTraits] = {}
    self.test_templates: dict[str, dict[str, str]] = {}
    self._known_rng_methods: set[str] = set()
    self.known_magic_args: set[str] = set()
    self.patterns: list[PatternDef] = []

    # Indexes
    self._reverse_index: dict[str, tuple[str, dict[str, JsonValue]]] = {}
    self._typed_reverse_index: dict[str, tuple[str, OperationDef]] = {}
    self._variant_cache: dict[tuple[str, str], dict[str, JsonValue] | None] = {}
    self._typed_variant_cache: dict[tuple[str, str], FrameworkVariant | None] = {}
    self._key_origins: dict[str, str] = {}
    self._validation_status: dict[str, bool] = {}
    self._synced_data_ids: dict[str, int] = {}
    self._synced_rev_ids: dict[str, int] = {}

    # Import Abstraction
    # Map[Framework, Map[Tier, NamespaceConfig]]
    self._providers: dict[str, dict[SemanticTier | str, dict[str, str | None]]] = {}
    # Map[ImportPath, Tuple[Framework, Tier]]
    self._source_registry: dict[str, tuple[str, SemanticTier | str]] = {}

    if load_defaults:
      self._restore_from_cache(_get_cached_default_snapshot())

  @classmethod
  def empty(cls) -> "SemanticsManager":
    """Construct an empty ``SemanticsManager`` without performing disk or registry hydration.

    Returns:
        Empty ``SemanticsManager`` instance.
    """
    return cls(load_defaults=False)

  def _load_from_sources(self) -> None:
    """Populate semantic tables from file loaders, registry hydration, and reverse indexing."""
    # --- Phase 1: File System Loading (Hub & Spokes) ---
    file_loader = KnowledgeBaseLoader(self)
    file_loader.load_knowledge_graph()

    # --- Phase 2: Registry Hydration ---
    registry_loader = RegistryLoader(self)
    registry_loader.hydrate()

    # --- Phase 3: Indexing ---
    self._build_index()

  def _save_to_cache(self) -> _ManagerStateSnapshot:
    """Create a shallow-copied snapshot of the manager's state for caching.

    Returns:
        Snapshot containing copies of all semantic tables and indexes.
    """
    return _ManagerStateSnapshot(
      data=copy.copy(self.data),
      operations=copy.copy(self.operations),
      framework_configs=copy.copy(self.framework_configs),
      framework_traits=copy.copy(self.framework_traits),
      test_templates=copy.copy(self.test_templates),
      known_rng_methods=copy.copy(self._known_rng_methods),
      known_magic_args=copy.copy(self.known_magic_args),
      patterns=copy.copy(self.patterns),
      reverse_index=copy.copy(self._reverse_index),
      typed_reverse_index=copy.copy(self._typed_reverse_index),
      variant_cache=copy.copy(self._variant_cache),
      typed_variant_cache=copy.copy(self._typed_variant_cache),
      key_origins=copy.copy(self._key_origins),
      validation_status=copy.copy(self._validation_status),
      providers=copy.copy(self._providers),
      source_registry=copy.copy(self._source_registry),
    )

  def _restore_from_cache(self, cached: _ManagerStateSnapshot) -> None:
    """Restore manager fields from a cached ``_ManagerStateSnapshot``.

    Args:
        cached: Previously saved ``_ManagerStateSnapshot``.
    """
    self.data = copy.copy(cached.data)
    self.operations = copy.copy(cached.operations)
    self.framework_configs = copy.copy(cached.framework_configs)
    self.framework_traits = copy.copy(cached.framework_traits)
    self.test_templates = copy.copy(cached.test_templates)
    self._known_rng_methods = copy.copy(cached.known_rng_methods)
    self.known_magic_args = copy.copy(cached.known_magic_args)
    self.patterns = copy.copy(cached.patterns)
    self._reverse_index = copy.copy(cached.reverse_index)
    self._typed_reverse_index = copy.copy(cached.typed_reverse_index)
    self._variant_cache = copy.copy(cached.variant_cache)
    self._typed_variant_cache = copy.copy(cached.typed_variant_cache)
    self._key_origins = copy.copy(cached.key_origins)
    self._validation_status = copy.copy(cached.validation_status)
    self._providers = copy.copy(cached.providers)
    self._source_registry = copy.copy(cached.source_registry)
    self._synced_data_ids = {k: id(v) for k, v in self.data.items()}
    self._synced_rev_ids = {k: id(v[1]) for k, v in self._reverse_index.items()}

  def _build_index(self) -> None:
    """Construct the reverse index mapping from concrete API endpoints back to their abstract definitions."""
    from ml_switcheroo.semantics.index_builder import IndexBuilder

    IndexBuilder.build_index(self)

  def get_import_map(self, target_framework: str) -> dict[str, tuple[str, str | None, str | None]]:
    """Generate the import mapping for the ImportFixer based on Tier linking.

    Args:
        target_framework: The framework being targeted.

    Returns:
        Dict mapping source import paths to (root, sub, alias) tuples.
    """
    result = {}
    target_providers = self._providers.get(target_framework, {})

    parent = self._resolve_inheritance(target_framework)
    parent_providers = self._providers.get(parent, {}) if parent else {}

    for src_path, (_, tier) in self._source_registry.items():
      target_config = target_providers.get(tier)

      if not target_config:
        target_config = parent_providers.get(tier)

      if target_config:
        root = target_config.get("root")
        sub = target_config.get("sub")
        alias = target_config.get("alias")

        if root:
          result[src_path] = (root, sub, alias)

    return result

  @property
  def operations_catalog(self) -> typing.Mapping[AbstractOpId, OperationDef]:
    """Return a read-only ``Mapping[AbstractOpId, OperationDef]`` view of canonical operations.

    Returns:
        Read-only mapping from ``AbstractOpId`` to validated ``OperationDef``.
    """
    typed_ops: dict[AbstractOpId, OperationDef] = {}
    for k, v in self.operations.items():
      parsed = parse_abstract_op_id(k)
      if isinstance(parsed, Ok):
        typed_ops[parsed.value] = v
    return types.MappingProxyType(typed_ops)

  @property
  def traits_catalog(self) -> typing.Mapping[FrameworkId, FrameworkTraits]:
    """Return a read-only ``Mapping[FrameworkId, FrameworkTraits]`` view of canonical framework traits.

    Returns:
        Read-only mapping from ``FrameworkId`` to validated ``FrameworkTraits``.
    """
    typed_traits: dict[FrameworkId, FrameworkTraits] = {}
    for k, v in self.framework_traits.items():
      parsed = parse_framework_id(k)
      if isinstance(parsed, Ok):
        typed_traits[parsed.value] = v
    return types.MappingProxyType(typed_traits)

  @property
  def data_projection(self) -> typing.Mapping[str, dict[str, JsonValue]]:
    """Return a read-only dictionary projection over all canonical and raw operation definitions.

    Returns:
        Read-only ``MappingProxyType`` projecting ``operations`` and ``data``.
    """
    merged: dict[str, dict[str, JsonValue]] = dict(self.data)
    for op_id, op_def in self.operations.items():
      if op_id not in merged:
        merged[op_id] = op_def.model_dump(by_alias=True, exclude_none=True)
    return types.MappingProxyType(merged)

  def _resolve_inheritance(self, fw: str) -> str | None:
    """Find parent framework key if exists.

    Args:
        fw: The framework name/key to check.

    Returns:
        The parent framework key as a string, or None if no inheritance exists.
    """
    conf = self.framework_configs.get(fw, {})
    if "extends" in conf:
      return str(conf["extends"])

    self_cand: SemanticsManager | PartialProtocol = self
    if isinstance(self_cand, _FrameworkTraitsStoreBearing):
      traits = self_cand.framework_traits.get(fw)
      if traits is not None and traits.extends:
        return traits.extends

    adapter_obj: FrameworkAdapter | _InheritsFromProtocol | None = get_adapter(fw)
    if isinstance(adapter_obj, _InheritsFromProtocol):
      return adapter_obj.inherits_from
    return None

  def get_framework_ecosystem(self, fw: str) -> set[str]:
    """Recursively collect the framework and all its ancestors' root module aliases.

    Args:
        fw: The framework name (e.g. 'flax_nnx').

    Returns:
        A set of root module names (e.g. {'flax_nnx', 'flax', 'jax'}).
    """
    ecosystem = {fw}
    current: str | None = fw

    while current:
      traits = self.get_framework_traits(current)
      if traits.alias is not None and traits.alias.module:
        ecosystem.add(traits.alias.module.split(".")[0])
      for src_path, (owner_fw, _) in self._source_registry.items():
        if owner_fw == current:
          ecosystem.add(src_path.split(".")[0])

      current = self._resolve_inheritance(current)
      if current:
        ecosystem.add(current)

    return ecosystem - {""}

  def get_operation(self, op_name: str) -> OperationDef | None:
    """Return the validated ``OperationDef`` model for an operation ID or concrete API path.

    Args:
        op_name: Canonical abstract operation identifier or concrete API string.

    Returns:
        Validated ``OperationDef`` instance if resolved, else ``None``.
    """
    from ml_switcheroo.semantics.resolution import ResolutionEngine

    return ResolutionEngine.get_operation(self, op_name)

  def resolve_operation(self, api_name: str) -> tuple[str, OperationDef] | None:
    """Resolve a concrete API path or abstract ID to ``(abstract_id, OperationDef)``.

    Args:
        api_name: Concrete API path (e.g., ``'torch.abs'``) or abstract operation ID.

    Returns:
        Tuple of ``(abstract_id, OperationDef)`` if resolved, else ``None``.
    """
    from ml_switcheroo.semantics.resolution import ResolutionEngine

    return ResolutionEngine.resolve_operation(self, api_name)

  def get_variant(self, op_name: str, framework: str) -> FrameworkVariant | None:
    """Return the validated ``FrameworkVariant`` for ``op_name`` in ``framework``.

    Args:
        op_name: Canonical abstract operation identifier.
        framework: Target framework key.

    Returns:
        Validated ``FrameworkVariant`` instance if mapped, else ``None``.
    """
    from ml_switcheroo.semantics.resolution import ResolutionEngine

    return ResolutionEngine.get_variant(self, op_name, framework)

  def get_framework_traits(self, framework: str) -> FrameworkTraits:
    """Return the validated ``FrameworkTraits`` model for ``framework``.

    Args:
        framework: Target framework identifier.

    Returns:
        Validated ``FrameworkTraits`` instance (default empty model if unconfigured).
    """
    from ml_switcheroo.semantics.resolution import ResolutionEngine

    return ResolutionEngine.get_framework_traits(self, framework)

  def resolve_variant(self, abstract_id: str, target_framework: str) -> dict[str, JsonValue] | None:
    """Resolve the implementation of an abstract operation.

    Args:
        abstract_id: Canonical abstract operation identifier.
        target_framework: Target framework key.

    Returns:
        Target variant dictionary if found, else None.
    """
    from ml_switcheroo.semantics.resolution import ResolutionEngine

    return ResolutionEngine.resolve_variant(self, abstract_id, target_framework)

  def is_verified(self, abstract_id: str) -> bool:
    """Return True if the operation is marked verified (or untracked).

    Args:
        abstract_id: The unique identifier of the abstract operation.

    Returns:
        True if the operation is verified or untracked, False otherwise.
    """
    self_cand: SemanticsManager | PartialProtocol = self
    status_map = self_cand._validation_status if isinstance(self_cand, _ValidationStatusBearing) else {}
    return bool(status_map.get(abstract_id, True))

  def get_definition_by_id(self, abstract_id: str) -> dict[str, JsonValue] | None:
    """Direct dictionary access, projecting from canonical ``operations`` when ``data`` is unpopulated.

    Args:
        abstract_id: The unique identifier of the abstract operation.

    Returns:
        The dictionary containing the definition of the abstract operation, or
        None if not found.
    """
    if abstract_id in self.data:
      return self.data[abstract_id]
    self_cand: SemanticsManager | PartialProtocol = self
    op_def = self_cand.operations.get(abstract_id) if isinstance(self_cand, _OperationsStoreBearing) else None
    if op_def is not None:
      projected: dict[str, JsonValue] = op_def.model_dump(by_alias=True, exclude_none=True)
      self.data[abstract_id] = projected
      return projected
    return None

  def get_definition(self, api_name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Reverse lookup from concrete API string or Abstract ID fallback.

    Args:
        api_name: Concrete API path or abstract operation ID.

    Returns:
        Tuple of `(abstract_id, details)` if found, else None.
    """
    from ml_switcheroo.semantics.resolution import ResolutionEngine

    return ResolutionEngine.get_definition(self, api_name)

  def get_known_apis(self) -> dict[str, dict[str, JsonValue]]:
    """Return full knowledge graph.

    Returns:
        A dictionary mapping abstract IDs to their full operation definitions.
    """
    self_cand: SemanticsManager | PartialProtocol = self
    if isinstance(self_cand, _OperationsStoreBearing):
      for op_id, op_def in self_cand.operations.items():
        if op_id not in self.data and op_id not in self._synced_data_ids:
          self.data[op_id] = op_def.model_dump(by_alias=True, exclude_none=True)
    return self.data

  def get_framework_config(self, framework: str) -> dict[str, JsonValue]:
    """Return definition of framework traits.

    Args:
        framework: The name of the target framework.

    Returns:
        A dictionary representing the framework configuration and traits.
    """
    if framework in self.framework_configs:
      return self.framework_configs[framework]
    self_cand: SemanticsManager | PartialProtocol = self
    traits = self_cand.framework_traits.get(framework) if isinstance(self_cand, _FrameworkTraitsStoreBearing) else None
    if traits is not None:
      projected: dict[str, JsonValue] = traits.model_dump(exclude_none=True)
      self.framework_configs[framework] = projected
      return projected
    return {}

  def get_test_template(self, framework: str) -> dict[str, str] | None:
    """Return testing codegen templates.

    Args:
        framework: The name of the target framework.

    Returns:
        A dictionary mapping template names to template strings if available,
        or None.
    """
    return self.test_templates.get(framework)

  def get_framework_aliases(self) -> dict[str, tuple[str, str]]:
    """Return a map of {fw: (module, alias)}.

    Returns:
        A dictionary mapping framework identifiers to a tuple containing the
        importable module path and its designated import alias.
    """
    result: dict[str, tuple[str, str]] = {}
    self_cand: SemanticsManager | PartialProtocol = self
    if isinstance(self_cand, _FrameworkTraitsStoreBearing):
      for fw, traits in self_cand.framework_traits.items():
        if fw not in self.framework_configs and traits.alias is not None and traits.alias.module and traits.alias.name:
          result[fw] = (traits.alias.module, traits.alias.name)
    for fw, config in self.framework_configs.items():
      alias_conf = config.get("alias")
      if alias_conf and isinstance(alias_conf, dict):
        mod = alias_conf.get("module")
        alias = alias_conf.get("name")
        if isinstance(mod, str) and mod and isinstance(alias, str) and alias:
          result[fw] = (mod, alias)
    return result

  def get_all_rng_methods(self) -> set[str]:
    """Return aggregate list of random seeding methods.

    Returns:
        A set of random number generator method names.
    """
    return self._known_rng_methods

  def get_patterns(self) -> list[PatternDef]:
    """Return the list of loaded fusion patterns.

    Returns:
        A list of PatternDef objects defining fusion patterns.
    """
    return self.patterns

  def load_validation_report(self, report_path: Path) -> None:
    """Load a CI verification report via ``JSON_OBJECT_CODEC`` to gate unavailable operations.

    Args:
        report_path: The filesystem path to the validation report JSON file.
    """
    if not report_path.exists():
      print(f"⚠️ Validation report not found at {report_path}. Skipping gating.")
      return
    decoded = decode_json_path(JSON_OBJECT_CODEC, report_path)
    if isinstance(decoded, Err):
      print(f"❌ Error loading validation report: {decoded.error.codec_error}")
      return
    status_updates = {k: bool(v) for k, v in decoded.value.items() if isinstance(v, bool)}
    self._validation_status.update(status_updates)
    print(f"🔒 Loaded {len(status_updates)} verification statuses.")

  def update_definition(self, abstract_id: str, new_data: typing.Mapping[str, OdlSpecValue]) -> None:
    """Update an operation definition in memory and persists to disk.

    Args:
        abstract_id: Abstract operation identifier to update.
        new_data: New operation definition dictionary to validate and persist.
    """
    from ml_switcheroo.semantics.validator import SemanticsValidator

    validated_model = SemanticsValidator.validate_model(abstract_id, new_data)
    if validated_model is None:
      return
    final_data: dict[str, JsonValue] = validated_model.model_dump(by_alias=True, exclude_unset=True)

    self.data[abstract_id] = final_data
    self.operations[abstract_id] = validated_model
    for impl in validated_model.variants.values():
      if impl is not None and impl.api:
        self._reverse_index[impl.api] = (abstract_id, final_data)
        self._typed_reverse_index[impl.api] = (abstract_id, validated_model)

    safe_name = abstract_id.replace("/", "_")
    filename = f"{safe_name}.yaml"
    odl_dir = resolve_odl_operations_dir(resolve_semantics_dir())
    odl_dir.mkdir(parents=True, exist_ok=True)
    file_path = odl_dir / filename

    try:
      file_path.write_text(dump_odl_yaml_str(final_data), encoding="utf-8")
    except (OSError, KeyError, ValueError, TypeError) as e:
      print(f"❌ Failed to write update for {abstract_id} to {filename}: {e}")

  def lookup_snapshot_symbol(
    self,
    framework: FrameworkId | str,
    symbol: SymbolPath | str,
  ) -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Look up a grounded symbol from indexed framework snapshots returning `Result[SnapshotDomainError, dict]`.

    Args:
        framework: Validated `FrameworkId` or raw framework identifier string.
        symbol: Validated `SymbolPath` or raw symbol path string.

    Returns:
        `Ok(symbol_dict)` if found, or `Err(SnapshotDomainError)`.
    """
    fw_res = parse_framework_id(str(framework))
    if isinstance(fw_res, Err):
      return fw_res
    sym_res = parse_symbol_path(str(symbol))
    if isinstance(sym_res, Err):
      return sym_res
    from ml_ecosystem_snapshots.index import lookup_symbol

    try:
      res = lookup_symbol(str(fw_res.value), str(sym_res.value))
    except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError, TypeError) as exc:
      logger.debug("Snapshot symbol lookup failed for %s.%s: %s", fw_res.value, sym_res.value, exc)
      return Err(SnapshotEnvelopeFault(reason=f"Snapshot symbol lookup failed for {fw_res.value}.{sym_res.value}: {exc}"))
    if res is not None:
      return Ok(dict(res.data))
    return Err(SnapshotNotFoundFault(target=f"{fw_res.value}:{sym_res.value}", searched_paths=()))

  def search_snapshot_symbols(
    self,
    query: str,
    framework: FrameworkId | str | None = None,
    limit: int = 10,
  ) -> Result[SnapshotDomainError, tuple[dict[str, JsonValue], ...]]:
    """Search indexed framework snapshots returning `Result[SnapshotDomainError, tuple[dict, ...]]`.

    Args:
        query: Search query or symbol prefix.
        framework: Optional `FrameworkId` or raw framework identifier to restrict the search.
        limit: Maximum number of search results to return.

    Returns:
        `Ok(tuple_of_symbol_dicts)` or `Err(SnapshotDomainError)`.
    """
    fw_arg: str | None = None
    if framework is not None:
      fw_res = parse_framework_id(str(framework))
      if isinstance(fw_res, Err):
        return fw_res
      fw_arg = str(fw_res.value)
    from ml_ecosystem_snapshots.index import search_index

    try:
      res = search_index(query, framework=fw_arg, limit=limit)
    except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError, TypeError) as exc:
      logger.debug("Snapshot symbol search failed for query '%s': %s", query, exc)
      return Err(SnapshotEnvelopeFault(reason=f"Snapshot symbol search failed for query '{query}': {exc}"))
    return Ok(tuple(dict(item.data) for item in res))

  def validate_python_call(
    self,
    framework: FrameworkId | str,
    api_path: ApiPath | str,
    args: typing.Sequence[JsonValue] | None = None,
    kwargs: typing.Mapping[str, JsonValue] | None = None,
  ) -> Result[SnapshotDomainError, GroundingReport]:
    """Validate a Python call against grounded snapshots returning `Result[SnapshotDomainError, GroundingReport]`.

    Args:
        framework: Validated `FrameworkId` or raw framework identifier.
        api_path: Validated `ApiPath` or raw API path string.
        args: Optional sequence of positional argument representations.
        kwargs: Optional mapping of keyword argument representations.

    Returns:
        `Ok(GroundingReport)` or `Err(SnapshotDomainError)`.
    """
    fw_res = parse_framework_id(str(framework))
    if isinstance(fw_res, Err):
      return fw_res
    api_res = parse_api_path(str(api_path))
    if isinstance(api_res, Err):
      return api_res
    from ml_ecosystem_snapshots.grounding.python_fw import validate_python_call

    try:
      report: GroundingReport = validate_python_call(
        framework=str(fw_res.value),
        api_path=str(api_res.value),
        args=list(args) if args else [],
        kwargs=dict(kwargs) if kwargs else {},
      )
      return Ok(report)
    except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError, TypeError) as exc:
      logger.debug("Snapshot Python call validation failed for %s.%s: %s", fw_res.value, api_res.value, exc)
      return Err(GroundingBatchFault(ungrounded_ops=NonEmpty(head=f"{fw_res.value}.{api_res.value}: {exc}")))

  def diff_snapshot_versions(
    self,
    snap1: DiffableSnapshotInput,
    snap2: DiffableSnapshotInput,
  ) -> Result[SnapshotDomainError, DiffResult]:
    """Diff two snapshots returning `Result[SnapshotDomainError, DiffResult]`.

    Args:
        snap1: Older snapshot data structure, envelope, or `ProvenSnapshot`.
        snap2: Newer snapshot data structure, envelope, or `ProvenSnapshot`.

    Returns:
        `Ok(DiffResult)` or `Err(SnapshotDomainError)`.
    """
    from ml_ecosystem_snapshots.diff import diff_snapshots

    try:
      diff_res: DiffResult = diff_snapshots(snap1, snap2)
      return Ok(diff_res)
    except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError, TypeError) as exc:
      logger.debug("Snapshot diff failed: %s", exc)
      return Err(SnapshotEnvelopeFault(reason=f"Snapshot diff failed: {exc}"))

  def generate_snapshot_changelog(self, diff: DiffResult) -> Result[SnapshotDomainError, str]:
    """Render a Markdown changelog from `diff` via `DIFF_CHANGELOG_PRETTY`.

    Args:
        diff: A `DiffResult` object describing snapshot differences.

    Returns:
        `Ok(markdown_str)` or `Err(SnapshotDomainError)`.
    """
    try:
      return Ok(str(DIFF_CHANGELOG_PRETTY.render(diff)))
    except (OSError, KeyError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
      logger.debug("Snapshot changelog generation failed: %s", exc)
      return Err(SnapshotEnvelopeFault(reason=f"Snapshot changelog generation failed: {exc}"))

  def extract_framework_isolated(
    self,
    framework: FrameworkId | str,
    include_nonpublic: bool = False,
    timeout: int = 300,
  ) -> Result[SnapshotDomainError, dict[str, JsonValue]]:
    """Extract a framework snapshot in an isolated subprocess returning `Result[SnapshotDomainError, dict]`.

    Args:
        framework: Validated `FrameworkId` or raw framework target name.
        include_nonpublic: Whether to include non-public APIs in extraction.
        timeout: Maximum duration in seconds to wait for child process.

    Returns:
        `Ok(wire_dict)` or `Err(SnapshotDomainError)`.
    """
    fw_res = parse_framework_id(str(framework))
    if isinstance(fw_res, Err):
      return fw_res
    from ml_ecosystem_snapshots.api import extract_snapshot_isolated
    from ml_ecosystem_snapshots.proofs import EnvelopeValidPhase, ProvenSnapshot

    try:
      res: Result[SnapshotDomainError, ProvenSnapshot[EnvelopeValidPhase]] = extract_snapshot_isolated(
        framework=str(fw_res.value),
        include_nonpublic=include_nonpublic,
        timeout=timeout,
      )
    except (OSError, json.JSONDecodeError, KeyError, ValueError, RuntimeError, TypeError) as exc:
      logger.debug("Isolated snapshot extraction failed for %s: %s", fw_res.value, exc)
      return Err(IntrospectionFault(module_path=str(fw_res.value), symbol_name=None, reason=str(exc)))
    if isinstance(res, Err):
      return res
    wire_out: dict[str, JsonValue] = res.value.to_wire_dict()
    return Ok(wire_out)
