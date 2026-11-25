"""Lawful `Semigroup` and `Monoid` Algebra for Semantic Knowledge Overlays.

Replaces ad-hoc in-place dictionary clobbering with purely functional,
associative, and unital knowledge-base composition:
- `TRAIT_OVERLAY_SEMIGROUP`: Granular `Semigroup[FrameworkTraits]` combining
  `structural_traits`, `plugin_traits`, `tiers`, `stateful_call`, `rng_seed_methods`,
  and `magic_args` without clobbering sibling fields.
- `KNOWLEDGE_OVERLAY_MONOID`: Associative `Monoid[KnowledgeOverlay]` resolving
  operation envelope conflicts deterministically via `(ORD_SEMANTIC_TIER, explicit_flag, arity)`
  while uniting per-framework `variants` maps left-to-right.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import types
from collections.abc import Iterable, Mapping, Sequence

from ml_switcheroo_ir import Monoid, Ord, Ordering, Semigroup
from ml_switcheroo_ir.schema.ghost import SemanticTier
from ml_switcheroo_ir.typeclasses import INT_ORD, contramap_ord, lexical_pair_ord
from pydantic import JsonValue, ValidationError

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, PatternDef
from ml_switcheroo.core.typeclass_instances import ORD_SEMANTIC_TIER
from ml_switcheroo.semantics.schema import (
  FrameworkAlias,
  FrameworkTraits,
  PluginTraits,
  StructuralTraits,
)
from ml_switcheroo.types import (
  AbstractOpId,
  FrameworkKey,
  make_abstract_op_id,
  make_framework_key,
)


def _dedup_preserve_order_str(items: Sequence[str]) -> list[JsonValue]:
  """Deduplicate strings while preserving first-seen left-to-right order as a `JsonValue` list.

  Args:
      items: Input string sequence.

  Returns:
      Order-preserving deduplicated list of strings typed as `list[JsonValue]`.
  """
  res: list[JsonValue] = [*dict.fromkeys(items)]
  return res


def _dedup_preserve_order_tiers(items: Sequence[SemanticTier]) -> list[SemanticTier]:
  """Deduplicate `SemanticTier` values while preserving first-seen left-to-right order.

  Args:
      items: Input `SemanticTier` sequence.

  Returns:
      Order-preserving deduplicated list of `SemanticTier` values.
  """
  return list(dict.fromkeys(items))


def _dedup_patterns(patterns: Iterable[PatternDef]) -> tuple[PatternDef, ...]:
  """Deduplicate `PatternDef` records by `name` while preserving first-seen order.

  Args:
      patterns: Iterable of `PatternDef` objects.

  Returns:
      Immutable tuple of unique `PatternDef` entries.
  """
  seen: set[str] = set()
  unique: list[PatternDef] = []
  for pat in patterns:
    if pat.name not in seen:
      seen.add(pat.name)
      unique.append(pat)
  return tuple(unique)


_STRUCTURAL_LIST_FIELDS: frozenset[str] = frozenset(
  {
    "lifecycle_warn_methods",
    "impurity_methods",
    "implicit_method_roots",
    "jit_static_args",
  }
)
_STRUCTURAL_DICT_FIELDS: frozenset[str] = frozenset(
  {
    "layer_name_rewrites",
    "zero_module_aliases",
    "lazy_layer_dim_arg_map",
  }
)
_EXTRA_DEDUP_LIST_KEYS: frozenset[str] = frozenset({"rng_seed_methods", "magic_args"})


def _merge_extra_maps(
  lhs_extra: Mapping[str, JsonValue] | None,
  rhs_extra: Mapping[str, JsonValue] | None,
) -> dict[str, JsonValue]:
  """Associatively merge Pydantic `model_extra` dictionaries with granular list/dict rules.

  Args:
      lhs_extra: Left extra attributes mapping or `None`.
      rhs_extra: Right extra attributes mapping or `None`.

  Returns:
      Fresh merged extra attributes dictionary.
  """
  merged: dict[str, JsonValue] = dict(lhs_extra) if lhs_extra else {}
  if not rhs_extra:
    return merged
  for key, rhs_val in rhs_extra.items():
    if key in _EXTRA_DEDUP_LIST_KEYS and key in merged:
      lhs_val = merged[key]
      if isinstance(lhs_val, list) and isinstance(rhs_val, list):
        str_items = [x for x in (*lhs_val, *rhs_val) if isinstance(x, str)]
        if len(str_items) == len(lhs_val) + len(rhs_val):
          merged[key] = list(dict.fromkeys(str_items))
          continue
    if key in merged:
      lhs_dict = merged[key]
      if isinstance(lhs_dict, dict) and isinstance(rhs_val, dict):
        merged[key] = {**lhs_dict, **rhs_val}
        continue
    merged[key] = rhs_val
  return merged


def _canonicalize_structural_traits(traits: StructuralTraits) -> StructuralTraits:
  """Normalize list fields inside `StructuralTraits` so `Semigroup` combination is idempotent on singletons.

  Args:
      traits: Input `StructuralTraits` instance.

  Returns:
      Canonicalized `StructuralTraits` preserving `model_fields_set`.
  """
  payload: dict[str, JsonValue] = {}
  raw_set = traits.model_dump(include=traits.model_fields_set)
  for field_name, val in raw_set.items():
    if field_name in _STRUCTURAL_LIST_FIELDS and isinstance(val, list):
      str_items = [x for x in val if isinstance(x, str)]
      payload[field_name] = _dedup_preserve_order_str(str_items)
    else:
      payload[field_name] = val
  extra = _merge_extra_maps(None, traits.model_extra)
  payload.update(extra)
  return StructuralTraits.model_validate(payload)


def merge_structural_traits(
  left: StructuralTraits | None,
  right: StructuralTraits | None,
) -> StructuralTraits | None:
  """Granularly merge two optional `StructuralTraits` models associatively.

  Scalar fields follow right-biased `model_fields_set` override, dictionary fields
  combine via right-biased map union, and method-list fields combine via
  order-preserving deduplicated concatenation.

  Args:
      left: Left `StructuralTraits` or `None`.
      right: Right `StructuralTraits` or `None`.

  Returns:
      Merged `StructuralTraits` or `None` when both inputs are `None`.
  """
  if left is None:
    return _canonicalize_structural_traits(right) if right is not None else None
  if right is None:
    return _canonicalize_structural_traits(left)

  lhs_dump = left.model_dump(include=left.model_fields_set)
  rhs_dump = right.model_dump(include=right.model_fields_set)
  active_fields = left.model_fields_set | right.model_fields_set
  merged_payload: dict[str, JsonValue] = {}

  for field_name in active_fields:
    if field_name not in StructuralTraits.model_fields:
      continue
    if field_name in _STRUCTURAL_DICT_FIELDS:
      l_map = lhs_dump.get(field_name)
      r_map = rhs_dump.get(field_name)
      comb_map: dict[str, JsonValue] = {}
      if isinstance(l_map, dict):
        comb_map.update(l_map)
      if isinstance(r_map, dict):
        comb_map.update(r_map)
      merged_payload[field_name] = comb_map
    elif field_name in _STRUCTURAL_LIST_FIELDS:
      l_seq = lhs_dump.get(field_name)
      r_seq = rhs_dump.get(field_name)
      comb_list: list[str] = []
      if isinstance(l_seq, list):
        comb_list.extend(x for x in l_seq if isinstance(x, str))
      if isinstance(r_seq, list):
        comb_list.extend(x for x in r_seq if isinstance(x, str))
      merged_payload[field_name] = _dedup_preserve_order_str(comb_list)
    elif field_name in right.model_fields_set:
      merged_payload[field_name] = rhs_dump[field_name]
    else:
      merged_payload[field_name] = lhs_dump[field_name]

  merged_payload.update(_merge_extra_maps(left.model_extra, right.model_extra))
  return StructuralTraits.model_validate(merged_payload)


def merge_plugin_traits(
  left: PluginTraits | None,
  right: PluginTraits | None,
) -> PluginTraits | None:
  """Granularly merge two optional `PluginTraits` models associatively.

  Args:
      left: Left `PluginTraits` or `None`.
      right: Right `PluginTraits` or `None`.

  Returns:
      Merged `PluginTraits` or `None` when both inputs are `None`.
  """
  if left is None:
    return right.model_copy(deep=True) if right is not None else None
  if right is None:
    return left.model_copy(deep=True)

  lhs_dump = left.model_dump(include=left.model_fields_set)
  rhs_dump = right.model_dump(include=right.model_fields_set)
  merged_payload: dict[str, JsonValue] = {}
  for field_name in left.model_fields_set | right.model_fields_set:
    if field_name not in PluginTraits.model_fields:
      continue
    if field_name in right.model_fields_set:
      merged_payload[field_name] = rhs_dump[field_name]
    else:
      merged_payload[field_name] = lhs_dump[field_name]

  merged_payload.update(_merge_extra_maps(left.model_extra, right.model_extra))
  return PluginTraits.model_validate(merged_payload)


def canonicalize_framework_traits(traits: FrameworkTraits) -> FrameworkTraits:
  """Canonicalize `FrameworkTraits` sequences and nested trait models.

  Args:
      traits: Input `FrameworkTraits` model.

  Returns:
      Canonicalized `FrameworkTraits` instance.
  """
  payload: dict[str, JsonValue] = {}
  if traits.extends is not None:
    payload["extends"] = traits.extends
  if traits.alias is not None:
    payload["alias"] = traits.alias.model_dump()
  if traits.stateful_call is not None:
    payload["stateful_call"] = dict(traits.stateful_call)
  if traits.tiers is not None:
    payload["tiers"] = [t.value for t in _dedup_preserve_order_tiers(traits.tiers)]
  if traits.traits is not None:
    canon_struct = _canonicalize_structural_traits(traits.traits)
    payload["traits"] = canon_struct.model_dump(include=canon_struct.model_fields_set) | dict(
      canon_struct.model_extra or {}
    )
  else:
    payload["traits"] = None
  if traits.plugin_traits is not None:
    payload["plugin_traits"] = traits.plugin_traits.model_dump(include=traits.plugin_traits.model_fields_set) | dict(
      traits.plugin_traits.model_extra or {}
    )
  else:
    payload["plugin_traits"] = None

  extra_clean: dict[str, JsonValue] = {}
  if traits.model_extra:
    for k, v in traits.model_extra.items():
      if k in _EXTRA_DEDUP_LIST_KEYS and isinstance(v, list):
        str_items = [x for x in v if isinstance(x, str)]
        if len(str_items) == len(v):
          extra_clean[k] = _dedup_preserve_order_str(str_items)
        else:
          copied_list: list[JsonValue] = list(v)
          extra_clean[k] = copied_list
      else:
        extra_clean[k] = v
  payload.update(extra_clean)
  return FrameworkTraits.model_validate(payload)


def _combine_framework_traits(left: FrameworkTraits, right: FrameworkTraits) -> FrameworkTraits:
  """Combine two `FrameworkTraits` records granularly and associatively.

  Args:
      left: Base `FrameworkTraits`.
      right: Overlay `FrameworkTraits`.

  Returns:
      Merged canonical `FrameworkTraits`.
  """
  lhs = canonicalize_framework_traits(left)
  rhs = canonicalize_framework_traits(right)

  merged_extends = rhs.extends if rhs.extends is not None else lhs.extends
  merged_alias = (
    rhs.alias.model_copy(deep=True)
    if rhs.alias is not None
    else (lhs.alias.model_copy(deep=True) if lhs.alias is not None else None)
  )

  merged_stateful: dict[str, str] | None
  if lhs.stateful_call is None and rhs.stateful_call is None:
    merged_stateful = None
  else:
    merged_stateful = {**(lhs.stateful_call or {}), **(rhs.stateful_call or {})}

  merged_tiers: list[SemanticTier] | None
  if lhs.tiers is None and rhs.tiers is None:
    merged_tiers = None
  else:
    merged_tiers = _dedup_preserve_order_tiers([*(lhs.tiers or ()), *(rhs.tiers or ())])

  merged_struct = merge_structural_traits(lhs.traits, rhs.traits)
  merged_plugins = merge_plugin_traits(lhs.plugin_traits, rhs.plugin_traits)
  merged_extra = _merge_extra_maps(lhs.model_extra, rhs.model_extra)

  payload: dict[str, JsonValue] = {}
  if merged_extends is not None:
    payload["extends"] = merged_extends
  if merged_alias is not None:
    payload["alias"] = merged_alias.model_dump()
  if merged_stateful is not None:
    payload["stateful_call"] = dict(merged_stateful)
  if merged_tiers is not None:
    payload["tiers"] = [t.value for t in merged_tiers]
  if merged_struct is not None:
    payload["traits"] = merged_struct.model_dump(include=merged_struct.model_fields_set) | dict(
      merged_struct.model_extra or {}
    )
  else:
    payload["traits"] = None
  if merged_plugins is not None:
    payload["plugin_traits"] = merged_plugins.model_dump(include=merged_plugins.model_fields_set) | dict(
      merged_plugins.model_extra or {}
    )
  else:
    payload["plugin_traits"] = None
  payload.update(merged_extra)
  return FrameworkTraits.model_validate(payload)


TRAIT_OVERLAY_SEMIGROUP: Semigroup[FrameworkTraits] = Semigroup(combine=_combine_framework_traits)


@dataclasses.dataclass(frozen=True, slots=True)
class OverlayRank:
  """Total-preorder precedence witness for an operation definition in a `KnowledgeOverlay`.

  Attributes:
      tier: `SemanticTier` tag of the specification source.
      explicit_overlay: `True` for explicit hub/user specs, `False` for synthesized spoke stubs.
      arity: Number of standardized `std_args` parameters on the operation envelope.
  """

  tier: SemanticTier = SemanticTier.EXTRAS
  explicit_overlay: bool = True
  arity: int = 0


ORD_OVERLAY_RANK: Ord[OverlayRank] = contramap_ord(
  lexical_pair_ord(lexical_pair_ord(ORD_SEMANTIC_TIER, INT_ORD), INT_ORD),
  lambda rank: ((rank.tier, 1 if rank.explicit_overlay else 0), rank.arity),
)


@dataclasses.dataclass(frozen=True, slots=True)
class KnowledgeOverlay:
  """Immutable algebraic representation of a semantic specification or snapshot overlay.

  Attributes:
      operations: Read-only mapping from `AbstractOpId` to `OperationDef`.
      tier_ranks: Read-only mapping from `AbstractOpId` to `OverlayRank`.
      framework_traits: Read-only mapping from `FrameworkKey` to `FrameworkTraits`.
      aliases: Read-only mapping from `FrameworkKey` to `FrameworkAlias`.
      patterns: Deduplicated tuple of fusion `PatternDef` records.
      test_templates: Read-only mapping from `FrameworkKey` to read-only template dicts.
      key_origins: Read-only mapping from `AbstractOpId` to canonical tier value string.
  """

  operations: Mapping[AbstractOpId, OperationDef] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))
  tier_ranks: Mapping[AbstractOpId, OverlayRank] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))
  framework_traits: Mapping[FrameworkKey, FrameworkTraits] = dataclasses.field(
    default_factory=lambda: types.MappingProxyType({})
  )
  aliases: Mapping[FrameworkKey, FrameworkAlias] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))
  patterns: tuple[PatternDef, ...] = ()
  test_templates: Mapping[FrameworkKey, Mapping[str, str]] = dataclasses.field(
    default_factory=lambda: types.MappingProxyType({})
  )
  key_origins: Mapping[AbstractOpId, str] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))


def make_knowledge_overlay(
  *,
  operations: Mapping[AbstractOpId, OperationDef] | Mapping[str, OperationDef] | None = None,
  tier_ranks: Mapping[AbstractOpId, OverlayRank] | Mapping[str, OverlayRank] | None = None,
  framework_traits: Mapping[FrameworkKey, FrameworkTraits] | Mapping[str, FrameworkTraits] | None = None,
  aliases: Mapping[FrameworkKey, FrameworkAlias] | Mapping[str, FrameworkAlias] | None = None,
  patterns: Iterable[PatternDef] = (),
  test_templates: Mapping[FrameworkKey, Mapping[str, str]] | Mapping[str, Mapping[str, str]] | None = None,
  key_origins: Mapping[AbstractOpId, str] | Mapping[str, str] | None = None,
) -> KnowledgeOverlay:
  """Smart constructor producing a canonical, deeply immutable `KnowledgeOverlay`.

  Args:
      operations: Optional mapping from operation ID to `OperationDef`.
      tier_ranks: Optional mapping from operation ID to `OverlayRank`.
      framework_traits: Optional mapping from framework key to `FrameworkTraits`.
      aliases: Optional mapping from framework key to `FrameworkAlias`.
      patterns: Optional iterable of `PatternDef` records.
      test_templates: Optional mapping from framework key to template dictionary.
      key_origins: Optional mapping from operation ID to canonical tier string.

  Returns:
      Canonical `KnowledgeOverlay` satisfying `Monoid` identity invariants.
  """
  raw_ops = operations or {}
  raw_ranks: dict[AbstractOpId, OverlayRank] = {make_abstract_op_id(str(k)): v for k, v in (tier_ranks or {}).items()}
  raw_origins: dict[AbstractOpId, str] = {make_abstract_op_id(str(k)): v for k, v in (key_origins or {}).items()}

  canon_ops: dict[AbstractOpId, OperationDef] = {
    make_abstract_op_id(str(k)): v.model_copy(deep=True) for k, v in sorted(raw_ops.items())
  }
  canon_ranks: dict[AbstractOpId, OverlayRank] = {}
  canon_origins: dict[AbstractOpId, str] = {}

  for op_id, op_def in canon_ops.items():
    supplied_rank = raw_ranks.get(op_id)
    tier = supplied_rank.tier if supplied_rank is not None else SemanticTier.EXTRAS
    explicit_flag = supplied_rank.explicit_overlay if supplied_rank is not None else True
    canon_ranks[op_id] = OverlayRank(
      tier=tier,
      explicit_overlay=explicit_flag,
      arity=len(op_def.std_args),
    )
    canon_origins[op_id] = raw_origins.get(op_id, tier.value)

  canon_traits: dict[FrameworkKey, FrameworkTraits] = {
    make_framework_key(str(k)): canonicalize_framework_traits(v) for k, v in sorted((framework_traits or {}).items())
  }
  canon_aliases: dict[FrameworkKey, FrameworkAlias] = {}
  for fw_key, trait_val in canon_traits.items():
    if trait_val.alias is not None:
      canon_aliases[fw_key] = trait_val.alias.model_copy(deep=True)
  for k, alias_val in sorted((aliases or {}).items()):
    canon_aliases[make_framework_key(str(k))] = alias_val.model_copy(deep=True)

  canon_templates: dict[FrameworkKey, Mapping[str, str]] = {
    make_framework_key(str(k)): types.MappingProxyType(dict(sorted(v.items())))
    for k, v in sorted((test_templates or {}).items())
  }

  return KnowledgeOverlay(
    operations=types.MappingProxyType(canon_ops),
    tier_ranks=types.MappingProxyType(canon_ranks),
    framework_traits=types.MappingProxyType(canon_traits),
    aliases=types.MappingProxyType(canon_aliases),
    patterns=_dedup_patterns(patterns),
    test_templates=types.MappingProxyType(canon_templates),
    key_origins=types.MappingProxyType(canon_origins),
  )


def _combine_knowledge_overlays(left: KnowledgeOverlay, right: KnowledgeOverlay) -> KnowledgeOverlay:
  """Combine two `KnowledgeOverlay` values associatively.

  Args:
      left: Left `KnowledgeOverlay`.
      right: Right `KnowledgeOverlay`.

  Returns:
      Combined `KnowledgeOverlay`.
  """
  merged_ops: dict[AbstractOpId, OperationDef] = {}
  merged_ranks: dict[AbstractOpId, OverlayRank] = {}
  merged_origins: dict[AbstractOpId, str] = {}

  all_op_ids = sorted(set(left.operations.keys()) | set(right.operations.keys()))
  for op_id in all_op_ids:
    in_left = op_id in left.operations
    in_right = op_id in right.operations
    if in_left and not in_right:
      merged_ops[op_id] = left.operations[op_id]
      merged_ranks[op_id] = left.tier_ranks[op_id]
      merged_origins[op_id] = left.key_origins[op_id]
    elif in_right and not in_left:
      merged_ops[op_id] = right.operations[op_id]
      merged_ranks[op_id] = right.tier_ranks[op_id]
      merged_origins[op_id] = right.key_origins[op_id]
    else:
      lhs_op = left.operations[op_id]
      rhs_op = right.operations[op_id]
      lhs_rank = left.tier_ranks[op_id]
      rhs_rank = right.tier_ranks[op_id]

      merged_variants: dict[str, FrameworkVariant | None] = {
        **lhs_op.variants,
        **rhs_op.variants,
      }
      cmp = ORD_OVERLAY_RANK.compare(rhs_rank, lhs_rank)
      if cmp in (Ordering.GT, Ordering.EQ):
        winner_op = rhs_op
        winner_rank = rhs_rank
        winner_origin = right.key_origins[op_id]
      else:
        winner_op = lhs_op
        winner_rank = lhs_rank
        winner_origin = left.key_origins[op_id]

      merged_ops[op_id] = winner_op.model_copy(update={"variants": merged_variants})
      merged_ranks[op_id] = winner_rank
      merged_origins[op_id] = winner_origin

  merged_traits: dict[FrameworkKey, FrameworkTraits] = {}
  all_fw_keys = sorted(set(left.framework_traits.keys()) | set(right.framework_traits.keys()))
  for fw_key in all_fw_keys:
    if fw_key in left.framework_traits and fw_key in right.framework_traits:
      merged_traits[fw_key] = TRAIT_OVERLAY_SEMIGROUP.combine(
        left.framework_traits[fw_key],
        right.framework_traits[fw_key],
      )
    elif fw_key in right.framework_traits:
      merged_traits[fw_key] = right.framework_traits[fw_key]
    else:
      merged_traits[fw_key] = left.framework_traits[fw_key]

  merged_aliases: dict[FrameworkKey, FrameworkAlias] = {
    **dict(left.aliases),
    **dict(right.aliases),
  }
  for fw_key, trait_model in merged_traits.items():
    if trait_model.alias is not None:
      merged_aliases[fw_key] = trait_model.alias

  merged_templates: dict[FrameworkKey, Mapping[str, str]] = {}
  all_tpl_keys = sorted(set(left.test_templates.keys()) | set(right.test_templates.keys()))
  for fw_key in all_tpl_keys:
    merged_templates[fw_key] = {
      **dict(left.test_templates.get(fw_key, {})),
      **dict(right.test_templates.get(fw_key, {})),
    }

  return make_knowledge_overlay(
    operations=merged_ops,
    tier_ranks=merged_ranks,
    framework_traits=merged_traits,
    aliases=merged_aliases,
    patterns=_dedup_patterns((*left.patterns, *right.patterns)),
    test_templates=merged_templates,
    key_origins=merged_origins,
  )


KNOWLEDGE_OVERLAY_SEMIGROUP: Semigroup[KnowledgeOverlay] = Semigroup(combine=_combine_knowledge_overlays)

KNOWLEDGE_OVERLAY_MONOID: Monoid[KnowledgeOverlay] = Monoid(
  semigroup=KNOWLEDGE_OVERLAY_SEMIGROUP,
  empty=make_knowledge_overlay,
)


def fold_overlays(overlays: Iterable[KnowledgeOverlay]) -> KnowledgeOverlay:
  """Reduce an iterable of `KnowledgeOverlay` values via `KNOWLEDGE_OVERLAY_MONOID`.

  Args:
      overlays: Sequence or iterable of `KnowledgeOverlay` values in precedence order.

  Returns:
      Combined `KnowledgeOverlay` starting from `KNOWLEDGE_OVERLAY_MONOID.empty()`.
  """
  return functools.reduce(
    KNOWLEDGE_OVERLAY_MONOID.combine,
    overlays,
    KNOWLEDGE_OVERLAY_MONOID.empty(),
  )


def overlay_from_tier_dict(
  content: Mapping[str, JsonValue | OperationDef],
  tier: SemanticTier,
  explicit_overlay: bool = True,
) -> KnowledgeOverlay:
  """Parse a hub specification dictionary into a validated `KnowledgeOverlay`.

  Args:
      content: Specification mapping containing operations and optional `__frameworks__` / `__patterns__`.
      tier: `SemanticTier` of this specification.
      explicit_overlay: Whether this overlay originates from an explicit specification rather than internal stub.

  Returns:
      Parsed `KnowledgeOverlay` (skipping entries that fail Pydantic validation).
  """
  ops: dict[AbstractOpId, OperationDef] = {}
  ranks: dict[AbstractOpId, OverlayRank] = {}
  origins: dict[AbstractOpId, str] = {}
  traits: dict[FrameworkKey, FrameworkTraits] = {}
  patterns: list[PatternDef] = []

  for key, raw_val in content.items():
    if key == "__frameworks__":
      if isinstance(raw_val, Mapping):
        for fw_name, fw_cfg in raw_val.items():
          if isinstance(fw_cfg, Mapping):
            try:
              traits[make_framework_key(str(fw_name))] = FrameworkTraits.model_validate(dict(fw_cfg))
            except ValidationError:
              continue
      continue

    if key == "__patterns__":
      if isinstance(raw_val, list):
        for pat_raw in raw_val:
          if isinstance(pat_raw, Mapping):
            try:
              patterns.append(PatternDef.model_validate(dict(pat_raw)))
            except ValidationError:
              continue
      continue

    op_id = make_abstract_op_id(key)
    if isinstance(raw_val, OperationDef):
      op_model = raw_val if raw_val.operation else raw_val.model_copy(update={"operation": key})
    elif isinstance(raw_val, Mapping):
      entry = dict(raw_val)
      entry.setdefault("operation", key)
      entry.setdefault("description", f"Autogenerated definition for {key}")
      entry.setdefault("std_args", [])
      entry.setdefault("variants", {})
      try:
        op_model = OperationDef.model_validate(entry)
      except ValidationError:
        continue
    else:
      continue

    ops[op_id] = op_model
    ranks[op_id] = OverlayRank(tier=tier, explicit_overlay=explicit_overlay, arity=len(op_model.std_args))
    origins[op_id] = tier.value

  return make_knowledge_overlay(
    operations=ops,
    tier_ranks=ranks,
    framework_traits=traits,
    patterns=tuple(patterns),
    key_origins=origins,
  )


def overlay_from_spoke_dict(
  content: Mapping[str, JsonValue],
  filename: str = "",
) -> KnowledgeOverlay:
  """Parse a spoke snapshot overlay JSON dictionary into a validated `KnowledgeOverlay`.

  Args:
      content: Spoke JSON dictionary (`__framework__`, `framework`, `templates`, `mappings`).
      filename: Fallback filename (`<fw>_v*.json`) when `__framework__` is absent.

  Returns:
      Parsed `KnowledgeOverlay`.
  """
  raw_fw = content.get("__framework__")
  if isinstance(raw_fw, str) and raw_fw:
    target_fw = raw_fw
  elif "_v" in filename:
    target_fw = filename.split("_v")[0]
  else:
    return KNOWLEDGE_OVERLAY_MONOID.empty()

  fw_key = make_framework_key(target_fw)
  traits: dict[FrameworkKey, FrameworkTraits] = {}
  raw_fw_cfg = content.get("framework")
  if isinstance(raw_fw_cfg, Mapping):
    with contextlib.suppress(ValidationError):
      traits[fw_key] = FrameworkTraits.model_validate(dict(raw_fw_cfg))

  templates: dict[FrameworkKey, Mapping[str, str]] = {}
  raw_tmps = content.get("templates")
  if isinstance(raw_tmps, Mapping):
    str_tmps = {str(k): str(v) for k, v in raw_tmps.items() if isinstance(v, str)}
    if str_tmps:
      templates[fw_key] = str_tmps

  ops: dict[AbstractOpId, OperationDef] = {}
  ranks: dict[AbstractOpId, OverlayRank] = {}
  origins: dict[AbstractOpId, str] = {}
  raw_mappings = content.get("mappings")
  if isinstance(raw_mappings, Mapping):
    for op_name, variant_data in raw_mappings.items():
      op_id = make_abstract_op_id(str(op_name))
      inferred_tier = SemanticTier.NEURAL if op_name[:1].isupper() else SemanticTier.EXTRAS
      try:
        variant_obj = FrameworkVariant.model_validate(variant_data) if isinstance(variant_data, Mapping) else None
      except ValidationError:
        continue
      if variant_data is not None and not isinstance(variant_data, Mapping):
        continue
      op_model = OperationDef(
        operation=str(op_name),
        description=f"Stub from {target_fw} overlay",
        std_args=[],
        variants={target_fw: variant_obj},
      )
      ops[op_id] = op_model
      ranks[op_id] = OverlayRank(tier=inferred_tier, explicit_overlay=False, arity=0)
      origins[op_id] = inferred_tier.value

  return make_knowledge_overlay(
    operations=ops,
    tier_ranks=ranks,
    framework_traits=traits,
    test_templates=templates,
    key_origins=origins,
  )


__all__ = [
  "KNOWLEDGE_OVERLAY_MONOID",
  "KNOWLEDGE_OVERLAY_SEMIGROUP",
  "ORD_OVERLAY_RANK",
  "TRAIT_OVERLAY_SEMIGROUP",
  "KnowledgeOverlay",
  "OverlayRank",
  "canonicalize_framework_traits",
  "fold_overlays",
  "make_knowledge_overlay",
  "merge_plugin_traits",
  "merge_structural_traits",
  "overlay_from_spoke_dict",
  "overlay_from_tier_dict",
]
