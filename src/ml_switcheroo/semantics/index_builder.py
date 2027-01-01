"""Reverse index building logic for the Semantic Knowledge Base."""

import typing

from ml_ecosystem_snapshots import load_framework_aliases, load_priority_scores
from ml_switcheroo_types import Ok, SemanticTier
from pydantic import JsonValue

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef
from ml_switcheroo.enums import OdlSpecValue
from ml_switcheroo.semantics.schema import FrameworkTraits
from ml_switcheroo.types import PartialProtocol

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

_TIER_SCORE_OFFSETS: dict[str, int] = {
  SemanticTier.ARRAY_API.value: 50,
  SemanticTier.NEURAL.value: -50,
  SemanticTier.EXTRAS.value: -100,
}

_TF_MATH_TOPLEVEL_ALIASES: frozenset[str] = frozenset(
  {
    "abs",
    "add",
    "cos",
    "divide",
    "exp",
    "log",
    "maximum",
    "minimum",
    "multiply",
    "negative",
    "pow",
    "reduce_all",
    "reduce_any",
    "reduce_max",
    "reduce_mean",
    "reduce_min",
    "reduce_prod",
    "reduce_sum",
    "sigmoid",
    "sin",
    "sqrt",
    "square",
    "subtract",
    "tanh",
  }
)

_SUPPLEMENTAL_MODULE_ALIASES: tuple[tuple[str, str], ...] = (
  ("keras.ops.", "ops."),
  ("jax.nn.", "jnn."),
  ("praxis.layers.", "pl."),
)


@typing.runtime_checkable
class _ReverseIndexBearing(typing.Protocol):
  """Protocol for managers exposing ``_reverse_index``.

  Attributes:
      _reverse_index: Reverse API-to-operation dictionary.
  """

  _reverse_index: dict[str, tuple[str, dict[str, JsonValue]]]


@typing.runtime_checkable
class _VariantCacheBearing(typing.Protocol):
  """Protocol for managers exposing ``_variant_cache``.

  Attributes:
      _variant_cache: Variant lookup cache dictionary.
  """

  _variant_cache: dict[tuple[str, str], dict[str, JsonValue] | None]


@typing.runtime_checkable
class _TypedReverseIndexBearing(typing.Protocol):
  """Protocol for managers exposing ``_typed_reverse_index``.

  Attributes:
      _typed_reverse_index: Typed reverse API-to-operation dictionary.
  """

  _typed_reverse_index: dict[str, tuple[str, OperationDef]]


@typing.runtime_checkable
class _TypedVariantCacheBearing(typing.Protocol):
  """Protocol for managers exposing ``_typed_variant_cache``.

  Attributes:
      _typed_variant_cache: Typed variant lookup cache dictionary.
  """

  _typed_variant_cache: dict[tuple[str, str], FrameworkVariant | None]


@typing.runtime_checkable
class _OperationsMapBearing(typing.Protocol):
  """Protocol for managers exposing ``operations``.

  Attributes:
      operations: Canonical ``OperationDef`` dictionary.
  """

  operations: dict[str, OperationDef]


@typing.runtime_checkable
class _SyncedIdsBearing(typing.Protocol):
  """Protocol for managers exposing ``_synced_data_ids`` and ``_synced_rev_ids``.

  Attributes:
      _synced_data_ids: Mapping from operation ID to synced raw dictionary ``id()``.
      _synced_rev_ids: Mapping from API string to synced reverse-index dictionary ``id()``.
  """

  _synced_data_ids: dict[str, int]
  _synced_rev_ids: dict[str, int]


@typing.runtime_checkable
class _FrameworkTraitsMapBearing(typing.Protocol):
  """Protocol for managers exposing ``framework_traits``."""

  @property
  def framework_traits(self) -> typing.Mapping[str, FrameworkTraits]:
    """Return typed framework traits mapping.

    Returns:
        Framework traits mapping.
    """
    ...


class IndexBuilder:
  """Modular reverse-index builder mapping concrete framework APIs to abstract operations."""

  @staticmethod
  def _reset_caches(manager: "SemanticsManager") -> None:
    """Clear or initialize reverse-index and variant caches on ``manager``.

    Args:
        manager: Target ``SemanticsManager`` instance.
    """
    mgr_cand: SemanticsManager | PartialProtocol = manager
    if isinstance(mgr_cand, _ReverseIndexBearing):
      mgr_cand._reverse_index.clear()
    else:
      manager._reverse_index = {}

    if isinstance(mgr_cand, _VariantCacheBearing):
      mgr_cand._variant_cache.clear()
    else:
      manager._variant_cache = {}

    if isinstance(mgr_cand, _TypedReverseIndexBearing):
      mgr_cand._typed_reverse_index.clear()
    else:
      manager._typed_reverse_index = {}

    if isinstance(mgr_cand, _TypedVariantCacheBearing):
      mgr_cand._typed_variant_cache.clear()
    else:
      manager._typed_variant_cache = {}

  @staticmethod
  def _load_alias_map(
    framework_configs: typing.Mapping[str, dict[str, JsonValue]],
    framework_traits: typing.Mapping[str, FrameworkTraits] | None = None,
  ) -> dict[str, str]:
    """Build alias-to-module mapping from snapshot resources, typed ``FrameworkTraits``, and legacy configs.

    Args:
        framework_configs: Per-framework raw configuration dictionaries on ``SemanticsManager``.
        framework_traits: Optional canonical ``FrameworkTraits`` store keyed by framework ID.

    Returns:
        Dictionary mapping short alias prefixes (e.g. ``'jnp'``) to full module paths (e.g. ``'jax.numpy'``).
    """
    alias_map: dict[str, str] = {}
    aliases_res = load_framework_aliases()
    if isinstance(aliases_res, Ok):
      alias_map.update(aliases_res.value)

    if framework_traits is not None:
      for traits in framework_traits.values():
        if traits.alias is not None and traits.alias.module and traits.alias.name:
          alias_map[traits.alias.name] = traits.alias.module

    for config in framework_configs.values():
      alias_conf = config.get("alias")
      if isinstance(alias_conf, dict):
        mod = alias_conf.get("module")
        name = alias_conf.get("name")
        if isinstance(mod, str) and mod and isinstance(name, str) and name:
          alias_map[name] = mod
    return alias_map

  @staticmethod
  def _load_priority_scores() -> dict[str, int]:
    """Load base abstract-operation priority overrides via ``ml_ecosystem_snapshots.load_priority_scores``.

    Returns:
        Dictionary mapping abstract operation IDs to integer score adjustments.
    """
    scores_res = load_priority_scores()
    if isinstance(scores_res, Ok):
      return scores_res.value
    return {}

  @staticmethod
  def _get_priority(
    abs_id: str,
    details: OperationDef | typing.Mapping[str, OdlSpecValue],
    tier: str | None,
    priority_scores: typing.Mapping[str, int],
  ) -> int:
    """Calculate the disambiguation priority score for an abstract operation definition.

    Args:
        abs_id: Abstract operation identifier string.
        details: Typed ``OperationDef`` or raw operation definition dictionary.
        tier: Semantic tier value string (``'array'``, ``'neural'``, ``'extras'``).
        priority_scores: Static base score overrides keyed by ``abs_id``.

    Returns:
        Integer priority score (higher wins collisions in ``_typed_reverse_index`` and ``_reverse_index``).
    """
    score = priority_scores.get(abs_id, 0) + (_TIER_SCORE_OFFSETS.get(tier, 0) if tier is not None else 0)
    if isinstance(details, OperationDef):
      has_init_api = any(
        v is not None and isinstance(v.api, str) and ".initializers." in v.api for v in details.variants.values()
      )
      if has_init_api and tier != SemanticTier.ARRAY_API.value:
        score -= 250
      return int(score + len(details.variants))
    raw_vars_val = details.get("variants")
    raw_vars = raw_vars_val if isinstance(raw_vars_val, dict) else {}
    has_raw_init = any(
      isinstance(v, dict) and isinstance(v.get("api"), str) and ".initializers." in str(v.get("api"))
      for v in raw_vars.values()
    )
    if has_raw_init and tier != SemanticTier.ARRAY_API.value:
      score -= 250
    return int(score + len(raw_vars))

  @staticmethod
  def _should_index_variant_api(api_name: str, abstract_id: str, macro_template: str | None) -> bool:
    """Return whether ``api_name`` should be registered as a reverse-lookup key for ``abstract_id``.

    Variants backed by a composite ``macro_template`` whose helper ``api_name`` leaf differs
    from ``abstract_id`` (such as ``relu -> numpy.maximum`` or ``Addcdiv -> tf.math.add``)
    must not hijack reverse lookup for the helper function itself.

    Args:
        api_name: Concrete variant API path string.
        abstract_id: Canonical abstract operation identifier.
        macro_template: Optional macro expansion template string on the variant.

    Returns:
        ``True`` if ``api_name`` is a valid reverse-lookup key for ``abstract_id``.
    """
    if not macro_template:
      return True
    return api_name.rsplit(".", 1)[-1].lower() == abstract_id.lower()

  @staticmethod
  def _score_for_candidate(cand: str, abs_id: str, base_score: int) -> int:
    """Adjust ``base_score`` for a specific reverse-index candidate ``cand`` against ``abs_id``.

    Penalizes trailing-underscore in-place operation IDs (e.g. ``Sigmoid_``, ``Cos_``)
    when ``cand`` itself is not an in-place ``*_`` method.

    Args:
        cand: Candidate reverse-index API string.
        abs_id: Abstract operation identifier string.
        base_score: Operation-level base priority score from ``_get_priority``.

    Returns:
        Candidate-specific disambiguation score.
    """
    api_leaf = cand.rsplit(".", 1)[-1].lstrip("; ").removeprefix("Macro.")
    if abs_id.endswith("_") and not api_leaf.endswith("_"):
      return base_score - 500
    return base_score

  @staticmethod
  def _expand_alias_candidates(api_name: str, alias_map: typing.Mapping[str, str]) -> list[str]:
    """Expand ``api_name`` across bidirectional module/alias and canonical submodule rewrites.

    Args:
        api_name: Concrete API path string.
        alias_map: Mapping from short import aliases to canonical module paths.

    Returns:
        Deduplicated ordered list of candidate API lookup strings.
    """
    candidates = [api_name]
    parts = api_name.split(".")
    if parts[0] in alias_map:
      candidates.append(alias_map[parts[0]] + "." + ".".join(parts[1:]))
    for alias_name, module_path in alias_map.items():
      if api_name.startswith(module_path + "."):
        candidates.append(alias_name + api_name[len(module_path) :])

    for full_prefix, short_prefix in _SUPPLEMENTAL_MODULE_ALIASES:
      for item in list(candidates):
        if item.startswith(full_prefix):
          candidates.append(short_prefix + item[len(full_prefix) :])
        elif item.startswith(short_prefix):
          candidates.append(full_prefix + item[len(short_prefix) :])

    for item in list(candidates):
      if item in ("tf.linalg.matmul", "tensorflow.linalg.matmul"):
        candidates.extend(("tf.matmul", "tensorflow.matmul"))
      elif item == "torch.nn.functional.relu":
        candidates.append("torch.relu")
      else:
        for tf_root in ("tf.", "tensorflow."):
          if item.startswith(tf_root):
            suffix = item[len(tf_root) :]
            if suffix in _TF_MATH_TOPLEVEL_ALIASES:
              candidates.append(f"{tf_root}math.{suffix}")
            elif suffix.startswith("math.") and suffix[5:] in _TF_MATH_TOPLEVEL_ALIASES:
              candidates.append(f"{tf_root}{suffix[5:]}")

    return list(dict.fromkeys(candidates))

  @classmethod
  def _register_typed_operation_api(
    cls,
    manager: "SemanticsManager",
    api_name: str,
    abstract_id: str,
    op_def: OperationDef,
    score: int,
    alias_map: typing.Mapping[str, str],
    priority_scores: typing.Mapping[str, int],
  ) -> None:
    """Register ``api_name`` from a canonical ``OperationDef`` into typed and projected reverse indexes.

    Args:
        manager: Target ``SemanticsManager`` instance.
        api_name: Concrete API path string from a ``FrameworkVariant``.
        abstract_id: Canonical abstract operation identifier.
        op_def: Validated ``OperationDef`` model.
        score: Precomputed priority score for ``abstract_id``.
        alias_map: Mapping from short import aliases to canonical module paths.
        priority_scores: Static base score overrides.
    """
    projected_details = manager.data[abstract_id]
    for cand in cls._expand_alias_candidates(api_name, alias_map):
      cand_score = cls._score_for_candidate(cand, abstract_id, score)
      if cand in manager._typed_reverse_index:
        existing_id, existing_op = manager._typed_reverse_index[cand]
        existing_tier = manager._key_origins.get(existing_id)
        existing_base = cls._get_priority(existing_id, existing_op, existing_tier, priority_scores)
        existing_score = cls._score_for_candidate(cand, existing_id, existing_base)
        if cand_score > existing_score:
          manager._typed_reverse_index[cand] = (abstract_id, op_def)
          manager._reverse_index[cand] = (abstract_id, projected_details)
      else:
        manager._typed_reverse_index[cand] = (abstract_id, op_def)
        manager._reverse_index[cand] = (abstract_id, projected_details)

  @classmethod
  def _register_api_candidates(
    cls,
    manager: "SemanticsManager",
    api_name: str,
    abstract_id: str,
    details: dict[str, JsonValue],
    score: int,
    alias_map: typing.Mapping[str, str],
    priority_scores: typing.Mapping[str, int],
  ) -> None:
    """Register ``api_name`` from raw ``manager.data`` entries lacking a canonical ``OperationDef``.

    Args:
        manager: Target ``SemanticsManager`` instance.
        api_name: Concrete API path string from a variant entry.
        abstract_id: Abstract operation identifier.
        details: Operation definition dictionary.
        score: Precomputed priority score for ``abstract_id``.
        alias_map: Mapping from short import aliases to canonical module paths.
        priority_scores: Static base score overrides.
    """
    mgr_cand: SemanticsManager | PartialProtocol = manager
    op_model: OperationDef | None = (
      mgr_cand.operations.get(abstract_id) if isinstance(mgr_cand, _OperationsMapBearing) else None
    )

    for cand in cls._expand_alias_candidates(api_name, alias_map):
      cand_score = cls._score_for_candidate(cand, abstract_id, score)
      if cand in manager._reverse_index:
        existing_id, existing_details = manager._reverse_index[cand]
        existing_tier = manager._key_origins.get(existing_id)
        existing_base = cls._get_priority(existing_id, existing_details, existing_tier, priority_scores)
        existing_score = cls._score_for_candidate(cand, existing_id, existing_base)
        if cand_score > existing_score:
          manager._reverse_index[cand] = (abstract_id, details)
          if op_model is not None:
            manager._typed_reverse_index[cand] = (abstract_id, op_model)
      else:
        manager._reverse_index[cand] = (abstract_id, details)
        if op_model is not None:
          manager._typed_reverse_index[cand] = (abstract_id, op_model)

  @staticmethod
  def _is_canonical_op_stale(
    abstract_id: str,
    op_def: OperationDef,
    raw_data: typing.Mapping[str, dict[str, JsonValue]],
    synced_data: typing.Mapping[str, int],
  ) -> bool:
    """Return ``True`` if ``raw_data[abstract_id]`` was removed, replaced, or mutated in place since sync.

    Args:
        abstract_id: Canonical operation identifier.
        op_def: Currently stored ``OperationDef``.
        raw_data: Manager ``data`` dictionary.
        synced_data: Previously synced dictionary object IDs.

    Returns:
        ``True`` when ``op_def`` must be invalidated and re-indexed from ``raw_data``.
    """
    if abstract_id not in synced_data:
      return False
    raw_entry = raw_data.get(abstract_id)
    if raw_entry is None or id(raw_entry) != synced_data[abstract_id]:
      return True
    raw_vars = raw_entry.get("variants")
    return bool(isinstance(raw_vars, dict) and set(raw_vars.keys()) != set(op_def.variants.keys()))

  @classmethod
  def _index_raw_only_operations(
    cls,
    manager: "SemanticsManager",
    ops_map: dict[str, OperationDef] | None,
    indexed_canonical: set[str],
    alias_map: typing.Mapping[str, str],
    priority_scores: typing.Mapping[str, int],
  ) -> None:
    """Index operations present or mutated in ``manager.data`` that were not indexed canonically.

    Args:
        manager: Target ``SemanticsManager`` instance.
        ops_map: Mutable ``manager.operations`` store if available, else ``None``.
        indexed_canonical: Set of operation IDs already indexed from canonical ``OperationDef`` models.
        alias_map: Mapping from short import aliases to canonical module paths.
        priority_scores: Static base score overrides.
    """
    for abstract_id, details in manager.data.items():
      if abstract_id in indexed_canonical:
        continue
      variants = details.get("variants", {})
      if not isinstance(variants, dict):
        continue
      if ops_map is not None and abstract_id not in ops_map:
        try:
          payload = dict(details)
          payload.setdefault("operation", abstract_id)
          ops_map[abstract_id] = OperationDef.model_validate(payload)
        except ValueError:
          pass
      tier = manager._key_origins.get(abstract_id)
      score = cls._get_priority(abstract_id, details, tier, priority_scores)
      for impl in variants.values():
        if isinstance(impl, dict):
          api_name = impl.get("api")
          raw_macro = impl.get("macro_template")
          macro_str = raw_macro if isinstance(raw_macro, str) else None
          if isinstance(api_name, str) and api_name and cls._should_index_variant_api(api_name, abstract_id, macro_str):
            cls._register_api_candidates(manager, api_name, abstract_id, details, score, alias_map, priority_scores)

  @classmethod
  def build_index(cls, manager: "SemanticsManager") -> None:
    """Construct reverse indexes directly from canonical ``OperationDef`` models and raw projections.

    Args:
        manager: The ``SemanticsManager`` instance whose ``_typed_reverse_index`` and ``_reverse_index`` will be built.
    """
    cls._reset_caches(manager)
    mgr_cand: SemanticsManager | PartialProtocol = manager
    ops_map_opt: dict[str, OperationDef] | None = (
      mgr_cand.operations if isinstance(mgr_cand, _OperationsMapBearing) else None
    )
    ops_map: dict[str, OperationDef] = ops_map_opt if ops_map_opt is not None else {}
    synced_data: dict[str, int] = mgr_cand._synced_data_ids if isinstance(mgr_cand, _SyncedIdsBearing) else {}
    traits_map: typing.Mapping[str, FrameworkTraits] | None = (
      mgr_cand.framework_traits if isinstance(mgr_cand, _FrameworkTraitsMapBearing) else None
    )
    alias_map = cls._load_alias_map(manager.framework_configs, traits_map)
    priority_scores = cls._load_priority_scores()

    indexed_canonical: set[str] = set()
    for abstract_id, op_def in list(ops_map.items()):
      if cls._is_canonical_op_stale(abstract_id, op_def, manager.data, synced_data):
        ops_map.pop(abstract_id, None)
        continue

      tier = manager._key_origins.get(abstract_id)
      score = cls._get_priority(abstract_id, op_def, tier, priority_scores)
      if abstract_id not in manager.data:
        manager.data[abstract_id] = op_def.model_dump(by_alias=True, exclude_none=True)

      indexed_canonical.add(abstract_id)
      for variant in op_def.variants.values():
        if (
          variant is not None
          and variant.api
          and cls._should_index_variant_api(variant.api, abstract_id, variant.macro_template)
        ):
          cls._register_typed_operation_api(
            manager,
            variant.api,
            abstract_id,
            op_def,
            score,
            alias_map,
            priority_scores,
          )

    cls._index_raw_only_operations(manager, ops_map_opt, indexed_canonical, alias_map, priority_scores)

    if isinstance(mgr_cand, _SyncedIdsBearing):
      mgr_cand._synced_data_ids = {k: id(v) for k, v in manager.data.items()}
      mgr_cand._synced_rev_ids = {k: id(v[1]) for k, v in manager._reverse_index.items()}
