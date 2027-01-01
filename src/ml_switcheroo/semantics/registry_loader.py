"""Registry Hydration Logic.

This module introspects the active Python environment to extract semantic definitions
from registered Framework Adapters and Plugin Hooks. This enables "Code-First"
definitions alongside "Config-First" JSONs.
"""

import dataclasses
import functools
import logging
import typing

from pydantic import JsonValue

import ml_switcheroo

if typing.TYPE_CHECKING:
  import ml_switcheroo.semantics.manager

from ml_switcheroo_ir.schema.ghost import SemanticTier, StandardMap

from ml_switcheroo.core import hooks_registry as _hooks_registry
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef
from ml_switcheroo.enums import OdlSpecValue
from ml_switcheroo.frameworks.base import (
  FrameworkAdapter,
  ImportConfig,
  InheritanceBearing,
  RegisteredAdapterObject,
  SnapshotWirable,
  SupportedTiersBearing,
  available_frameworks,
  get_adapter,
  resolve_dialect_capabilities,
)
from ml_switcheroo.semantics.merging import (
  JsonValueLike,
  TypedSemanticsStore,
  merge_overlay_data,
  merge_tier_data,
  merge_tier_with_models,
)
from ml_switcheroo.semantics.overlay_monoid import (
  KNOWLEDGE_OVERLAY_MONOID,
  KnowledgeOverlay,
  OverlayRank,
  make_knowledge_overlay,
  merge_plugin_traits,
  merge_structural_traits,
)
from ml_switcheroo.semantics.schema import FrameworkAlias, FrameworkTraits, PluginTraits, StructuralTraits
from ml_switcheroo.types import PartialProtocol, is_mock_with_attr

hooks = _hooks_registry

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class ProviderNamespaceRecord:
  """Immutable namespace provider entry registered for a framework semantic tier.

  Attributes:
      root: Root package path.
      sub: Optional submodule segment when ``alias`` matches terminal segment.
      alias: Optional recommended import alias.
  """

  root: str | None
  sub: str | None
  alias: str | None

  def to_provider_dict(self) -> dict[str, str | None]:
    """Project this frozen record into ``_providers`` dictionary representation.

    Returns:
        Dictionary with ``'root'``, ``'sub'``, and ``'alias'`` keys.
    """
    return {"root": self.root, "sub": self.sub, "alias": self.alias}


@dataclasses.dataclass(frozen=True, slots=True)
class DynamicWiringRecord:
  """Immutable snapshot overlay record produced by ``SnapshotWirable.apply_wiring``.

  Attributes:
      framework: Target framework identifier.
      entries: Immutable tuple of ``(section_key, section_mapping)`` pairs.
  """

  framework: str
  entries: tuple[tuple[str, dict[str, JsonValue]], ...]

  def to_overlay_payload(self) -> dict[str, OdlSpecValue]:
    """Project this frozen record into an overlay payload dictionary.

    Returns:
        Dictionary keyed by ``'__framework__'`` and wired overlay sections.
    """
    out: dict[str, OdlSpecValue] = {"__framework__": self.framework}
    for key, section in self.entries:
      out[key] = dict(section)
    return out


@typing.runtime_checkable
class _TypedStoresBearing(typing.Protocol):
  """Protocol for managers exposing ``operations`` and ``framework_traits``."""

  @property
  def operations(self) -> dict[str, OperationDef]:
    """Return typed operations map.

    Returns:
        Operations dictionary.
    """
    ...

  @property
  def framework_traits(self) -> dict[str, FrameworkTraits]:
    """Return typed framework traits map.

    Returns:
        Framework traits dictionary.
    """
    ...


@typing.runtime_checkable
class _RawVariantCacheBearing(typing.Protocol):
  """Protocol for managers exposing ``_variant_cache`` and ``data``."""

  @property
  def _variant_cache(self) -> dict[tuple[str, str], dict[str, JsonValue] | None]:
    """Return raw variant cache.

    Returns:
        Variant cache dictionary.
    """
    ...

  @property
  def data(self) -> dict[str, dict[str, JsonValue]]:
    """Return raw operation data dictionary.

    Returns:
        Raw operation data dictionary.
    """
    ...


@typing.runtime_checkable
class _TypedVariantIndexBearing(typing.Protocol):
  """Protocol for managers exposing ``_typed_variant_cache`` and ``operations``."""

  @property
  def _typed_variant_cache(self) -> dict[tuple[str, str], FrameworkVariant | None]:
    """Return typed variant cache.

    Returns:
        Typed variant cache dictionary.
    """
    ...

  @property
  def operations(self) -> dict[str, OperationDef]:
    """Return typed operations dictionary.

    Returns:
        Operations dictionary.
    """
    ...


def _has_typed_stores(obj: PartialProtocol) -> typing.TypeGuard[_TypedStoresBearing]:
  """Return whether ``obj`` exposes ``operations`` and ``framework_traits``.

  Args:
      obj: Candidate manager object.

  Returns:
      ``True`` if typed store attributes are available.
  """
  return isinstance(obj, _TypedStoresBearing) or (
    is_mock_with_attr(obj, "operations") and is_mock_with_attr(obj, "framework_traits")
  )


def _has_raw_variant_cache(obj: PartialProtocol) -> typing.TypeGuard[_RawVariantCacheBearing]:
  """Return whether ``obj`` exposes ``_variant_cache`` and ``data``.

  Args:
      obj: Candidate manager object.

  Returns:
      ``True`` if ``_variant_cache`` and ``data`` are available.
  """
  return isinstance(obj, _RawVariantCacheBearing) or (
    is_mock_with_attr(obj, "_variant_cache") and is_mock_with_attr(obj, "data")
  )


def _has_typed_variant_index(obj: PartialProtocol) -> typing.TypeGuard[_TypedVariantIndexBearing]:
  """Return whether ``obj`` exposes ``_typed_variant_cache`` and ``operations``.

  Args:
      obj: Candidate manager object.

  Returns:
      ``True`` if ``_typed_variant_cache`` and ``operations`` are available.
  """
  return isinstance(obj, _TypedVariantIndexBearing) or (
    is_mock_with_attr(obj, "_typed_variant_cache") and is_mock_with_attr(obj, "operations")
  )


@typing.runtime_checkable
class _TestConfigBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `test_config`."""

  @property
  def test_config(self) -> dict[str, str]:
    """Return test template mapping.

    Returns:
        Dictionary of test configuration templates.
    """
    ...


@typing.runtime_checkable
class _StructuralTraitsBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `structural_traits`."""

  @property
  def structural_traits(self) -> StructuralTraits | None:
    """Return structural traits model.

    Returns:
        `StructuralTraits` instance or `None`.
    """
    ...


@typing.runtime_checkable
class _PluginTraitsBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `plugin_traits`."""

  @property
  def plugin_traits(self) -> PluginTraits | None:
    """Return plugin traits model.

    Returns:
        `PluginTraits` instance or `None`.
    """
    ...


@typing.runtime_checkable
class _ImportAliasBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `import_alias`."""

  @property
  def import_alias(self) -> tuple[str, str] | None:
    """Return `(module, alias)` tuple.

    Returns:
        Import alias tuple or `None`.
    """
    ...


@typing.runtime_checkable
class _RngSeedMethodsBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `rng_seed_methods`."""

  @property
  def rng_seed_methods(self) -> list[str]:
    """Return RNG seed method names.

    Returns:
        List of RNG seed method names.
    """
    ...


@typing.runtime_checkable
class _MagicArgsBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `declared_magic_args`."""

  @property
  def declared_magic_args(self) -> list[str]:
    """Return declared magic parameter names.

    Returns:
        List of magic parameter names.
    """
    ...


@typing.runtime_checkable
class _SpecsBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `specifications`."""

  @property
  def specifications(self) -> typing.Mapping[str, OperationDef]:
    """Return hub `OperationDef` specifications.

    Returns:
        Mapping of operation names to `OperationDef` models.
    """
    ...


@typing.runtime_checkable
class _DefsBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `definitions`."""

  @property
  def definitions(self) -> typing.Mapping[str, StandardMap]:
    """Return spoke `StandardMap` definitions.

    Returns:
        Mapping of operation names to `StandardMap` models.
    """
    ...


@typing.runtime_checkable
class _ImportNamespacesBearing(typing.Protocol):
  """Atomic protocol for adapters exposing `import_namespaces`."""

  @property
  def import_namespaces(self) -> typing.Mapping[str, dict[str, str] | ImportConfig]:
    """Return Python namespace configuration map.

    Returns:
        Mapping of namespace strings to `ImportConfig` or dicts.
    """
    ...


class RegistryLoader:
  """Hydrate the SemanticsManager from python objects (Adapters/Plugins)."""

  def __init__(self, manager: "ml_switcheroo.semantics.manager.SemanticsManager") -> None:
    """Initialize the loader.

    Args:
        manager: The parent SemanticsManager instance.
    """
    self.mgr = manager

  def hydrate(self) -> None:
    """Execute entry point. Scans adapters and plugins.

    Returns:
        None
    """
    self._hydrate_adapters()
    self._hydrate_plugins()
    self.index_variants()

  def _typed_store(self) -> TypedSemanticsStore | None:
    """Return a ``TypedSemanticsStore`` bound to ``self.mgr`` when typed dictionaries exist.

    Returns:
        ``TypedSemanticsStore`` instance if ``self.mgr`` exposes typed stores, else ``None``.
    """
    mgr_cand: ml_switcheroo.semantics.manager.SemanticsManager | PartialProtocol = self.mgr
    if not _has_typed_stores(mgr_cand):
      return None
    ops = mgr_cand.operations
    fw_traits = mgr_cand.framework_traits
    if type(ops) is not dict or type(fw_traits) is not dict:
      return None
    return TypedSemanticsStore(operations=ops, framework_traits=fw_traits)

  def index_variants(self) -> None:
    """Index operation variants into hash maps for O(1) lookups.

    Returns:
        None
    """
    mgr_cand: ml_switcheroo.semantics.manager.SemanticsManager | PartialProtocol = self.mgr
    if _has_raw_variant_cache(mgr_cand) and type(mgr_cand._variant_cache) is dict and type(mgr_cand.data) is dict:
      mgr_cand._variant_cache.clear()
      for abstract_id, details in mgr_cand.data.items():
        if isinstance(details, dict):
          variants = details.get("variants", {})
          if isinstance(variants, dict):
            for fw_name, variant in variants.items():
              if isinstance(variant, dict):
                mgr_cand._variant_cache[(abstract_id, fw_name)] = variant

    if _has_typed_variant_index(mgr_cand):
      typed_cache = mgr_cand._typed_variant_cache
      ops = mgr_cand.operations
      if type(typed_cache) is dict and type(ops) is dict:
        typed_cache.clear()
        for abstract_id, op_model in ops.items():
          for fw_name, variant_model in op_model.variants.items():
            if variant_model is not None:
              typed_cache[(abstract_id, fw_name)] = variant_model

  def _hydrate_adapters(self) -> None:
    """Iterate over registered FrameworkAdapters to extract Traits and Mappings.

    Returns:
        None
    """
    for fw_name in available_frameworks():
      adapter = get_adapter(fw_name)
      if not adapter:
        continue

      # Ensure config dict exists
      if fw_name not in self.mgr.framework_configs:
        self.mgr.framework_configs[fw_name] = {}

      # 1. Load Structural Traits & Metadata
      self._load_adapter_traits(fw_name, adapter)

      # 2. Load Test Templates (for gen-tests)
      caps = resolve_dialect_capabilities(adapter)
      test_cfg = (
        caps.harness.test_config
        if caps.harness is not None
        else (adapter.test_config if isinstance(adapter, _TestConfigBearing) else None)
      )
      if test_cfg:
        self.mgr.test_templates[fw_name] = test_cfg

      # 3. Load Specifications (Hub)
      self._load_adapter_specs(adapter)

      # 4. Load Mappings (Spoke)
      self._load_adapter_definitions(fw_name, adapter)

      # 5. Load Import Namespaces
      self._load_import_namespaces(fw_name, adapter)

      # 6. Apply Dynamic Wiring logic
      self._apply_wiring(fw_name, adapter)

  @staticmethod
  def _load_trait_models(
    fw_name: str,
    adapter: FrameworkAdapter | RegisteredAdapterObject,
    config: dict[str, JsonValue],
    typed_fw: FrameworkTraits | None = None,
  ) -> None:
    """Attach structural and plugin Pydantic trait models from ``adapter`` onto ``typed_fw`` and ``config``.

    Args:
        fw_name: Framework identifier for warning diagnostics.
        adapter: Active framework adapter instance.
        config: Mutable framework configuration dictionary.
        typed_fw: Optional ``FrameworkTraits`` model updated directly without dict roundtrip.
    """
    if isinstance(adapter, _StructuralTraitsBearing):
      try:
        traits = adapter.structural_traits
        if traits is not None:
          config["traits"] = traits.model_dump(exclude_unset=True)
          if typed_fw is not None and isinstance(traits, StructuralTraits):
            typed_fw.traits = merge_structural_traits(typed_fw.traits, traits)
      except (TypeError, ValueError) as e:
        logger.warning("⚠️ Failed to load structural traits for %s: %s", fw_name, e)

    if isinstance(adapter, _PluginTraitsBearing):
      try:
        ptraits = adapter.plugin_traits
        if ptraits is not None:
          config["plugin_traits"] = ptraits.model_dump(exclude_unset=True)
          if typed_fw is not None and isinstance(ptraits, PluginTraits):
            typed_fw.plugin_traits = merge_plugin_traits(typed_fw.plugin_traits, ptraits)
      except (TypeError, ValueError) as e:
        logger.warning("⚠️ Failed to load plugin traits for %s: %s", fw_name, e)

  def _ensure_typed_framework_traits(self, fw_name: str) -> FrameworkTraits | None:
    """Return or create the ``FrameworkTraits`` entry for ``fw_name`` on ``self.mgr`` if supported.

    Args:
        fw_name: Framework identifier key.

    Returns:
        ``FrameworkTraits`` model stored in ``self.mgr.framework_traits``, or ``None``.
    """
    store = self._typed_store()
    if store is None:
      return None
    existing = store.framework_traits.get(fw_name)
    if existing is None:
      existing = FrameworkTraits()
      store.framework_traits[fw_name] = existing
    return existing

  def _load_adapter_traits(self, fw_name: str, adapter: FrameworkAdapter | RegisteredAdapterObject) -> None:
    """Extract import aliases, supported tiers, and structural traits.

    Args:
        fw_name: The name of the framework.
        adapter: The active framework adapter instance.

    Returns:
        None
    """
    config = self.mgr.framework_configs[fw_name]
    typed_fw = self._ensure_typed_framework_traits(fw_name)
    caps = resolve_dialect_capabilities(adapter)

    imp_alias = (
      caps.python_imports.import_alias
      if caps.python_imports is not None
      else (adapter.import_alias if isinstance(adapter, _ImportAliasBearing) else None)
    )
    if imp_alias:
      mod_path, alias_name = imp_alias
      config["alias"] = {"module": mod_path, "name": alias_name}
      if typed_fw is not None:
        typed_fw.alias = FrameworkAlias(module=mod_path, name=alias_name)

    inh = adapter.inherits_from if isinstance(adapter, InheritanceBearing) else None
    if inh:
      config["extends"] = inh
      if typed_fw is not None:
        typed_fw.extends = inh

    self._load_trait_models(fw_name, adapter, config, typed_fw=typed_fw)

    if isinstance(adapter, SupportedTiersBearing):
      tiers = list(adapter.supported_tiers)
      if tiers:
        config["tiers"] = [t.value for t in tiers]
        if typed_fw is not None:
          typed_fw.tiers = tiers
      else:
        config.pop("tiers", None)
        if typed_fw is not None:
          typed_fw.tiers = []

    seed_methods = (
      caps.rng.rng_seed_methods
      if caps.rng is not None
      else (adapter.rng_seed_methods if isinstance(adapter, _RngSeedMethodsBearing) else [])
    )
    if seed_methods:
      self.mgr._known_rng_methods.update(seed_methods)

    magic_args = (
      caps.python_imports.declared_magic_args
      if caps.python_imports is not None
      else (adapter.declared_magic_args if isinstance(adapter, _MagicArgsBearing) else [])
    )
    if magic_args:
      self.mgr.known_magic_args.update(magic_args)

  def _load_adapter_specs(self, adapter: FrameworkAdapter | RegisteredAdapterObject) -> None:
    """Load abstract operations defined by the adapter.

    Args:
        adapter: The active framework adapter instance.

    Returns:
        None
    """
    specs = adapter.specifications if isinstance(adapter, _SpecsBearing) else {}
    if specs:
      tier = SemanticTier.EXTRAS
      for op_key in specs:
        if op_key[0].isupper():
          tier = SemanticTier.NEURAL

      store = self._typed_store()
      if store is not None:
        typed_spec_content: dict[str, JsonValueLike] = dict(specs)
        merge_tier_with_models(
          typed_store=store,
          data=self.mgr.data,
          key_origins=self.mgr._key_origins,
          framework_configs=self.mgr.framework_configs,
          new_content=typed_spec_content,
          tier=tier,
        )
      else:
        spec_content: dict[str, JsonValue] = {
          op_key: op_model.model_dump(by_alias=True, exclude_unset=True) for op_key, op_model in specs.items()
        }
        merge_tier_data(
          data=self.mgr.data,
          key_origins=self.mgr._key_origins,
          framework_configs=self.mgr.framework_configs,
          new_content=spec_content,
          tier=tier,
        )

  def _load_adapter_definitions(self, fw_name: str, adapter: FrameworkAdapter | RegisteredAdapterObject) -> None:
    """Load concrete implementations defined by the adapter.

    Args:
        fw_name: The name of the framework.
        adapter: The active framework adapter instance.

    Returns:
        None
    """
    defs = adapter.definitions if isinstance(adapter, _DefsBearing) else {}
    if defs:
      for op_key in defs:
        if op_key not in self.mgr._key_origins:
          if op_key and op_key[0].isupper():
            self.mgr._key_origins[op_key] = SemanticTier.NEURAL.value
          else:
            self.mgr._key_origins[op_key] = SemanticTier.ARRAY_API.value

      store = self._typed_store()
      if store is not None:
        typed_mappings: dict[str, OdlSpecValue] = dict(defs)
        virtual_typed_snap: dict[str, OdlSpecValue] = {"__framework__": fw_name, "mappings": typed_mappings}
        merge_overlay_data(
          data=self.mgr.data,
          key_origins=self.mgr._key_origins,
          framework_configs=self.mgr.framework_configs,
          test_templates=self.mgr.test_templates,
          content=virtual_typed_snap,
          filename=f"{fw_name}_code_defs",
          typed_store=store,
        )
      else:
        mappings: dict[str, JsonValue] = {k: v.model_dump(exclude_unset=True) for k, v in defs.items()}
        virtual_snap: dict[str, JsonValue] = {"__framework__": fw_name, "mappings": mappings}
        merge_overlay_data(
          data=self.mgr.data,
          key_origins=self.mgr._key_origins,
          framework_configs=self.mgr.framework_configs,
          test_templates=self.mgr.test_templates,
          content=virtual_snap,
          filename=f"{fw_name}_code_defs",
        )

  def _load_import_namespaces(self, fw_name: str, adapter: FrameworkAdapter | RegisteredAdapterObject) -> None:
    """Register framework namespaces for import abstraction.

    Args:
        fw_name: The name of the framework.
        adapter: The active framework adapter instance.

    Returns:
        None
    """
    caps = resolve_dialect_capabilities(adapter)
    ns_map = (
      caps.python_imports.import_namespaces
      if caps.python_imports is not None
      else (adapter.import_namespaces if isinstance(adapter, _ImportNamespacesBearing) else None)
    )
    if not ns_map:
      return

    for path, config_obj in ns_map.items():
      tier = None
      alias = None

      # Only accept structured ImportConfig objects
      if isinstance(config_obj, ImportConfig):
        tier = config_obj.tier
        alias = config_obj.recommended_alias

      if tier:
        # 1. Register PROVIDER capabilities
        if fw_name not in self.mgr._providers:
          self.mgr._providers[fw_name] = {}

        root: str | None = path
        sub: str | None = None

        if alias and "." in path:
          parts = path.rsplit(".", 1)
          if len(parts) == 2 and alias == parts[1]:
            root = parts[0]
            sub = parts[1]

        provider_rec = ProviderNamespaceRecord(root=root, sub=sub, alias=alias)
        if tier not in self.mgr._providers[fw_name]:
          self.mgr._providers[fw_name][tier] = provider_rec.to_provider_dict()

        # 2. Register SOURCE identification (do not steal root namespace of another registered framework)
        path_root = path.split(".")[0]
        if path_root == fw_name or path_root not in available_frameworks():
          self.mgr._source_registry[path] = (fw_name, tier)

  def _apply_wiring(self, fw_name: str, adapter: FrameworkAdapter | RegisteredAdapterObject) -> None:
    """Execute manual wiring callback on the adapter.

    Args:
        fw_name: The name of the framework.
        adapter: The active framework adapter instance.

    Returns:
        None
    """
    caps = resolve_dialect_capabilities(adapter)
    wirable = caps.wiring if caps.wiring is not None else (adapter if isinstance(adapter, SnapshotWirable) else None)
    if wirable is None:
      return
    wired_entries: dict[str, dict[str, JsonValue]] = {}
    try:
      wirable.apply_wiring(wired_entries)
      wiring_record = DynamicWiringRecord(
        framework=fw_name,
        entries=tuple((str(k), dict(v)) for k, v in wired_entries.items()),
      )
      merge_overlay_data(
        data=self.mgr.data,
        key_origins=self.mgr._key_origins,
        framework_configs=self.mgr.framework_configs,
        test_templates=self.mgr.test_templates,
        content=wiring_record.to_overlay_payload(),
        filename=f"{fw_name}_dynamic_wiring",
        typed_store=self._typed_store(),
      )
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as e:
      logger.warning("⚠️ Failed to apply wiring for %s: %s", fw_name, e)

  def _hydrate_plugins(self) -> None:
    """Load definitions from plugins that utilize auto-wire metadata.

    Returns:
        None
    """
    plugin_metadata = hooks.get_all_hook_metadata()
    store = self._typed_store()
    for spec in plugin_metadata.values():
      ops_dict: typing.Mapping[str, OdlSpecValue] = spec.ops or {}
      for op_name, op_details in ops_dict.items():
        if store is not None:
          merge_tier_with_models(
            typed_store=store,
            data=self.mgr.data,
            key_origins=self.mgr._key_origins,
            framework_configs=self.mgr.framework_configs,
            new_content={op_name: op_details},
            tier=SemanticTier.EXTRAS,
          )
        else:
          merge_tier_data(
            data=self.mgr.data,
            key_origins=self.mgr._key_origins,
            framework_configs=self.mgr.framework_configs,
            new_content={op_name: op_details},
            tier=SemanticTier.EXTRAS,
          )

  def build_registry_overlay(self) -> KnowledgeOverlay:
    """Construct and reduce `KnowledgeOverlay` instances across all registered framework adapters.

    Returns:
        Combined `KnowledgeOverlay` reduced via `KNOWLEDGE_OVERLAY_MONOID`.
    """
    overlays: list[KnowledgeOverlay] = []
    for fw_name in sorted(available_frameworks()):
      adapter = get_adapter(fw_name)
      if adapter is None:
        continue
      caps = resolve_dialect_capabilities(adapter)
      alias_model: FrameworkAlias | None = None
      if caps.python_imports is not None and caps.python_imports.import_alias is not None:
        mod_path, alias_name = caps.python_imports.import_alias
        alias_model = FrameworkAlias(module=mod_path, name=alias_name)
      fw_trait = FrameworkTraits(
        extends=adapter.inherits_from,
        alias=alias_model,
        tiers=list(adapter.supported_tiers),
        traits=adapter.structural_traits,
        plugin_traits=adapter.plugin_traits,
      )

      adapter_cand: FrameworkAdapter | RegisteredAdapterObject = adapter
      spec_map = adapter_cand.specifications if isinstance(adapter_cand, _SpecsBearing) else {}
      spec_ops: dict[str, OperationDef] = {}
      spec_ranks: dict[str, OverlayRank] = {}
      for op_key, op_def in spec_map.items():
        tier = SemanticTier.NEURAL if op_key[:1].isupper() else SemanticTier.EXTRAS
        spec_ops[op_key] = op_def if op_def.operation else op_def.model_copy(update={"operation": op_key})
        spec_ranks[op_key] = OverlayRank(tier=tier, explicit_overlay=True, arity=len(op_def.std_args))
      overlays.append(
        make_knowledge_overlay(
          operations=spec_ops,
          tier_ranks=spec_ranks,
          framework_traits={fw_name: fw_trait},
        )
      )

      defs_map = adapter_cand.definitions if isinstance(adapter_cand, _DefsBearing) else {}
      if defs_map:
        def_ops: dict[str, OperationDef] = {}
        def_ranks: dict[str, OverlayRank] = {}
        for op_key, variant in defs_map.items():
          tier = SemanticTier.NEURAL if op_key[:1].isupper() else SemanticTier.ARRAY_API
          fv = FrameworkVariant.model_validate(variant.model_dump(exclude_unset=True))
          def_ops[op_key] = OperationDef(
            operation=op_key,
            description=f"Adapter definition from {fw_name}",
            std_args=[],
            variants={fw_name: fv},
          )
          def_ranks[op_key] = OverlayRank(tier=tier, explicit_overlay=False, arity=0)
        overlays.append(make_knowledge_overlay(operations=def_ops, tier_ranks=def_ranks))

    return functools.reduce(
      KNOWLEDGE_OVERLAY_MONOID.combine,
      overlays,
      KNOWLEDGE_OVERLAY_MONOID.empty(),
    )
