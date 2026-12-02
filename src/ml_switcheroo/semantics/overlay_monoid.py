"""Lawful `Semigroup` and `Monoid` Algebra for Semantic Knowledge Overlays.

Replaces ad-hoc in-place dictionary clobbering with purely functional,
associative, and unital knowledge-base composition:

- ``TRAIT_OVERLAY_SEMIGROUP``: Granular ``Semigroup[FrameworkTraits]`` combining
  ``structural_traits``, ``plugin_traits``, ``tiers``, ``stateful_call``, ``rng_seed_methods``,
  and ``magic_args`` without clobbering sibling fields.
- ``KNOWLEDGE_OVERLAY_MONOID``: Associative ``Monoid[KnowledgeOverlay]`` resolving
  operation envelope conflicts deterministically via ``(ORD_SEMANTIC_TIER, explicit_flag, arity)``
  while uniting per-framework ``variants`` maps left-to-right.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import types
import typing
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pydantic
from ml_switcheroo_ir import (
  Codec,
  CodecError,
  Err,
  IrCodecDecodeError,
  JsonCodec,
  Monoid,
  Ok,
  Ord,
  Ordering,
  Result,
  Semigroup,
)
from ml_switcheroo_ir.schema.ghost import SemanticTier
from ml_switcheroo_ir.typeclasses import INT_ORD, contramap_ord, dict_str_codec, lexical_pair_ord
from pydantic import JsonValue, ValidationError

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, PatternDef
from ml_switcheroo.core.typeclass_instances import ORD_SEMANTIC_TIER
from ml_switcheroo.errors import IrDomainFault, SnapshotDomainFault
from ml_switcheroo.exceptions import to_switcheroo_exception
from ml_switcheroo.semantics.schema import (
  FrameworkAlias,
  FrameworkTraits,
  PluginTraits,
  SemanticsFile,
  StructuralTraits,
)
from ml_switcheroo.types import (
  AbstractOpId,
  FrameworkId,
  parse_abstract_op_id,
  parse_framework_id,
)


def _require_op_id(raw: str) -> AbstractOpId:
  """Validate `raw` via `parse_abstract_op_id` or raise projected boundary `ConfigurationError`.

  Args:
      raw: Raw abstract operation identifier string.

  Returns:
      Validated `AbstractOpId`.

  Raises:
      MLSwitcherooError: If `raw` fails `parse_abstract_op_id` validation.
  """
  res = parse_abstract_op_id(raw)
  if isinstance(res, Ok):
    return res.value
  raise to_switcheroo_exception(IrDomainFault(res.error))


def _require_framework_id(raw: str) -> FrameworkId:
  """Validate `raw` via `parse_framework_id` or raise projected boundary `SnapshotLoadError`.

  Args:
      raw: Raw framework identifier string.

  Returns:
      Validated `FrameworkId`.

  Raises:
      MLSwitcherooError: If `raw` fails `parse_framework_id` validation.
  """
  res = parse_framework_id(raw)
  if isinstance(res, Ok):
    return res.value
  raise to_switcheroo_exception(SnapshotDomainFault(res.error))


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
      framework_traits: Read-only mapping from `FrameworkId` to `FrameworkTraits`.
      aliases: Read-only mapping from `FrameworkId` to `FrameworkAlias`.
      patterns: Deduplicated tuple of fusion `PatternDef` records.
      test_templates: Read-only mapping from `FrameworkId` to read-only template dicts.
      key_origins: Read-only mapping from `AbstractOpId` to canonical tier value string.
  """

  operations: Mapping[AbstractOpId, OperationDef] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))
  tier_ranks: Mapping[AbstractOpId, OverlayRank] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))
  framework_traits: Mapping[FrameworkId, FrameworkTraits] = dataclasses.field(
    default_factory=lambda: types.MappingProxyType({})
  )
  aliases: Mapping[FrameworkId, FrameworkAlias] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))
  patterns: tuple[PatternDef, ...] = ()
  test_templates: Mapping[FrameworkId, Mapping[str, str]] = dataclasses.field(
    default_factory=lambda: types.MappingProxyType({})
  )
  key_origins: Mapping[AbstractOpId, str] = dataclasses.field(default_factory=lambda: types.MappingProxyType({}))


def make_knowledge_overlay(
  *,
  operations: Mapping[AbstractOpId, OperationDef] | Mapping[str, OperationDef] | None = None,
  tier_ranks: Mapping[AbstractOpId, OverlayRank] | Mapping[str, OverlayRank] | None = None,
  framework_traits: Mapping[FrameworkId, FrameworkTraits] | Mapping[str, FrameworkTraits] | None = None,
  aliases: Mapping[FrameworkId, FrameworkAlias] | Mapping[str, FrameworkAlias] | None = None,
  patterns: Iterable[PatternDef] = (),
  test_templates: Mapping[FrameworkId, Mapping[str, str]] | Mapping[str, Mapping[str, str]] | None = None,
  key_origins: Mapping[AbstractOpId, str] | Mapping[str, str] | None = None,
) -> KnowledgeOverlay:
  """Smart constructor producing a canonical, deeply immutable `KnowledgeOverlay`.

  Args:
      operations: Optional mapping from operation ID to `OperationDef`.
      tier_ranks: Optional mapping from operation ID to `OverlayRank`.
      framework_traits: Optional mapping from framework ID to `FrameworkTraits`.
      aliases: Optional mapping from framework ID to `FrameworkAlias`.
      patterns: Optional iterable of `PatternDef` records.
      test_templates: Optional mapping from framework ID to template dictionary.
      key_origins: Optional mapping from operation ID to canonical tier string.

  Returns:
      Canonical `KnowledgeOverlay` satisfying `Monoid` identity invariants.
  """
  raw_ops = operations or {}
  raw_ranks: dict[AbstractOpId, OverlayRank] = {_require_op_id(str(k)): v for k, v in (tier_ranks or {}).items()}
  raw_origins: dict[AbstractOpId, str] = {_require_op_id(str(k)): v for k, v in (key_origins or {}).items()}

  canon_ops: dict[AbstractOpId, OperationDef] = {
    _require_op_id(str(k)): v.model_copy(deep=True) for k, v in sorted(raw_ops.items())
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

  canon_traits: dict[FrameworkId, FrameworkTraits] = {
    _require_framework_id(str(k)): canonicalize_framework_traits(v) for k, v in sorted((framework_traits or {}).items())
  }
  canon_aliases: dict[FrameworkId, FrameworkAlias] = {}
  for fw_key, trait_val in canon_traits.items():
    if trait_val.alias is not None:
      canon_aliases[fw_key] = trait_val.alias.model_copy(deep=True)
  for k, alias_val in sorted((aliases or {}).items()):
    canon_aliases[_require_framework_id(str(k))] = alias_val.model_copy(deep=True)

  canon_templates: dict[FrameworkId, Mapping[str, str]] = {
    _require_framework_id(str(k)): types.MappingProxyType(dict(sorted(v.items())))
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

  merged_traits: dict[FrameworkId, FrameworkTraits] = {}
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

  merged_aliases: dict[FrameworkId, FrameworkAlias] = {
    **dict(left.aliases),
    **dict(right.aliases),
  }
  for fw_key, trait_model in merged_traits.items():
    if trait_model.alias is not None:
      merged_aliases[fw_key] = trait_model.alias

  merged_templates: dict[FrameworkId, Mapping[str, str]] = {}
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


def _parse_tier_frameworks_section(raw_val: JsonValue | OperationDef) -> dict[FrameworkId, FrameworkTraits]:
  """Parse a hub ``__frameworks__`` mapping into validated ``FrameworkTraits`` entries.

  Args:
      raw_val: Raw ``__frameworks__`` section value.

  Returns:
      Validated ``dict[FrameworkId, FrameworkTraits]`` mapping.
  """
  if not isinstance(raw_val, Mapping):
    return {}
  out: dict[FrameworkId, FrameworkTraits] = {}
  for fw_name, fw_cfg in raw_val.items():
    if not isinstance(fw_cfg, Mapping):
      continue
    fw_parsed = parse_framework_id(str(fw_name))
    if not isinstance(fw_parsed, Ok):
      continue
    dec = FRAMEWORK_TRAITS_JSON_CODEC.decode(dict(fw_cfg))
    if isinstance(dec, Ok):
      out[fw_parsed.value] = dec.value
  return out


def _parse_tier_patterns_section(raw_val: JsonValue | OperationDef) -> list[PatternDef]:
  """Parse a hub ``__patterns__`` sequence into validated ``PatternDef`` models.

  Args:
      raw_val: Raw ``__patterns__`` section value.

  Returns:
      List of validated ``PatternDef`` instances.
  """
  if not isinstance(raw_val, list):
    return []
  out: list[PatternDef] = []
  for pat_raw in raw_val:
    if isinstance(pat_raw, Mapping):
      dec = PATTERN_DEF_JSON_CODEC.decode(dict(pat_raw))
      if isinstance(dec, Ok):
        out.append(dec.value)
  return out


def _parse_tier_operation_entry(
  key: str,
  raw_val: JsonValue | OperationDef,
) -> tuple[AbstractOpId, OperationDef] | None:
  """Parse a single operation entry from a hub tier mapping.

  Args:
      key: Operation key string.
      raw_val: Raw ``OperationDef`` or specification mapping.

  Returns:
      ``(AbstractOpId, OperationDef)`` pair or ``None`` if invalid.
  """
  op_parsed = parse_abstract_op_id(key)
  if not isinstance(op_parsed, Ok):
    return None
  if isinstance(raw_val, OperationDef):
    op_model = raw_val if raw_val.operation else raw_val.model_copy(update={"operation": key})
    return (op_parsed.value, op_model)
  if isinstance(raw_val, Mapping):
    entry = dict(raw_val)
    entry.setdefault("operation", key)
    entry.setdefault("description", f"Autogenerated definition for {key}")
    entry.setdefault("std_args", [])
    entry.setdefault("variants", {})
    dec = OPERATION_DEF_JSON_CODEC.decode(entry)
    if isinstance(dec, Ok):
      return (op_parsed.value, dec.value)
  return None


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
      Parsed `KnowledgeOverlay` (skipping entries that fail validation).
  """
  ops: dict[AbstractOpId, OperationDef] = {}
  ranks: dict[AbstractOpId, OverlayRank] = {}
  origins: dict[AbstractOpId, str] = {}
  traits: dict[FrameworkId, FrameworkTraits] = {}
  patterns: list[PatternDef] = []

  for key, raw_val in content.items():
    if key == "__frameworks__":
      traits.update(_parse_tier_frameworks_section(raw_val))
      continue
    if key == "__patterns__":
      patterns.extend(_parse_tier_patterns_section(raw_val))
      continue
    parsed_entry = _parse_tier_operation_entry(key, raw_val)
    if parsed_entry is None:
      continue
    op_id, op_model = parsed_entry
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

  fw_parsed = parse_framework_id(target_fw)
  if not isinstance(fw_parsed, Ok):
    return KNOWLEDGE_OVERLAY_MONOID.empty()
  fw_key = fw_parsed.value
  traits: dict[FrameworkId, FrameworkTraits] = {}
  raw_fw_cfg = content.get("framework")
  if isinstance(raw_fw_cfg, Mapping):
    with contextlib.suppress(ValidationError):
      traits[fw_key] = FrameworkTraits.model_validate(dict(raw_fw_cfg))

  templates: dict[FrameworkId, Mapping[str, str]] = {}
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
      op_parsed = parse_abstract_op_id(str(op_name))
      if not isinstance(op_parsed, Ok):
        continue
      op_id = op_parsed.value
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


_CodecValT = typing.TypeVar("_CodecValT")
_ModelT = typing.TypeVar("_ModelT", bound=pydantic.BaseModel)

JSON_VALUE_IDENTITY_CODEC: JsonCodec[JsonValue] = Codec(
  encode=lambda val: val,
  decode=lambda wire: Ok(wire),
)

JSON_OBJECT_CODEC: JsonCodec[dict[str, JsonValue]] = dict_str_codec(JSON_VALUE_IDENTITY_CODEC)

ODL_CATALOG_JSON_CODEC: JsonCodec[dict[str, dict[str, JsonValue]]] = dict_str_codec(JSON_OBJECT_CODEC)


def pydantic_model_json_codec(model_cls: type[_ModelT]) -> JsonCodec[_ModelT]:
  """Construct a lawful ``JsonCodec[_ModelT]`` backed by Pydantic v2 validation and JSON dump.

  Args:
      model_cls: Concrete ``pydantic.BaseModel`` subclass.

  Returns:
      ``JsonCodec[_ModelT]`` witness returning ``Result[CodecError, _ModelT]`` on decode.
  """

  def _encode_model(instance: _ModelT) -> JsonValue:
    """Serialize ``instance`` to JSON-compatible primitives.

    Args:
        instance: Validated ``_ModelT`` model.

    Returns:
        JSON-serializable representation.
    """
    dumped: JsonValue = instance.model_dump(mode="json", exclude_none=True)
    return dumped

  def _decode_model(wire: JsonValue) -> Result[CodecError, _ModelT]:
    """Validate ``wire`` into ``_ModelT`` or return a structured ``CodecError``.

    Args:
        wire: Raw JSON wire value.

    Returns:
        ``Ok(_ModelT)`` or ``Err(CodecError)``.
    """
    try:
      return Ok(model_cls.model_validate(wire))
    except (ValidationError, ValueError, TypeError) as exc:
      return Err(
        CodecError(
          path=(),
          expected=model_cls.__name__,
          actual_description=type(wire).__name__,
          message=str(exc),
        )
      )

  return Codec(encode=_encode_model, decode=_decode_model)


OPERATION_DEF_JSON_CODEC: JsonCodec[OperationDef] = pydantic_model_json_codec(OperationDef)
FRAMEWORK_TRAITS_JSON_CODEC: JsonCodec[FrameworkTraits] = pydantic_model_json_codec(FrameworkTraits)
FRAMEWORK_ALIAS_JSON_CODEC: JsonCodec[FrameworkAlias] = pydantic_model_json_codec(FrameworkAlias)
PATTERN_DEF_JSON_CODEC: JsonCodec[PatternDef] = pydantic_model_json_codec(PatternDef)
SEMANTICS_FILE_JSON_CODEC: JsonCodec[SemanticsFile] = pydantic_model_json_codec(SemanticsFile)


def _encode_knowledge_overlay(overlay: KnowledgeOverlay) -> JsonValue:
  """Encode a ``KnowledgeOverlay`` into a canonical JSON dictionary.

  Args:
      overlay: Immutable ``KnowledgeOverlay`` instance.

  Returns:
      Canonical JSON object wire representation.
  """
  ops_wire: dict[str, JsonValue] = {str(k): OPERATION_DEF_JSON_CODEC.encode(v) for k, v in overlay.operations.items()}
  ranks_wire: dict[str, JsonValue] = {
    str(k): {
      "tier": r.tier.value,
      "explicit_overlay": r.explicit_overlay,
      "arity": r.arity,
    }
    for k, r in overlay.tier_ranks.items()
  }
  traits_wire: dict[str, JsonValue] = {
    str(k): FRAMEWORK_TRAITS_JSON_CODEC.encode(v) for k, v in overlay.framework_traits.items()
  }
  aliases_wire: dict[str, JsonValue] = {str(k): FRAMEWORK_ALIAS_JSON_CODEC.encode(v) for k, v in overlay.aliases.items()}
  patterns_wire: list[JsonValue] = [PATTERN_DEF_JSON_CODEC.encode(p) for p in overlay.patterns]
  templates_wire: dict[str, JsonValue] = {
    str(k): {tk: tv for tk, tv in tmap.items()} for k, tmap in overlay.test_templates.items()
  }
  origins_wire: dict[str, JsonValue] = {str(k): v for k, v in overlay.key_origins.items()}
  return {
    "operations": ops_wire,
    "tier_ranks": ranks_wire,
    "framework_traits": traits_wire,
    "aliases": aliases_wire,
    "patterns": patterns_wire,
    "test_templates": templates_wire,
    "key_origins": origins_wire,
  }


def _decode_overlay_ops(raw_ops: dict[str, JsonValue]) -> Result[CodecError, dict[AbstractOpId, OperationDef]]:
  """Decode the ``operations`` wire dictionary of a ``KnowledgeOverlay``.

  Args:
      raw_ops: Wire ``operations`` mapping.

  Returns:
      ``Ok(dict[AbstractOpId, OperationDef])`` or ``Err(CodecError)``.
  """
  ops: dict[AbstractOpId, OperationDef] = {}
  for k, v in raw_ops.items():
    op_id_res = parse_abstract_op_id(k)
    if not isinstance(op_id_res, Ok):
      return Err(
        CodecError(
          path=("operations", k),
          expected="AbstractOpId",
          actual_description="str",
          message=op_id_res.error.reason,
        )
      )
    op_dec = OPERATION_DEF_JSON_CODEC.decode(v)
    if isinstance(op_dec, Err):
      return Err(op_dec.error.prepend_path(k).prepend_path("operations"))
    ops[op_id_res.value] = op_dec.value
  return Ok(ops)


def _parse_semantic_tier_wire(key: str, raw_tier: JsonValue) -> Result[CodecError, SemanticTier]:
  """Parse a single ``SemanticTier`` wire string without raising.

  Args:
      key: Operation key breadcrumb.
      raw_tier: Raw JSON tier value.

  Returns:
      ``Ok(SemanticTier)`` or ``Err(CodecError)``.
  """
  try:
    return Ok(SemanticTier(str(raw_tier)))
  except ValueError as exc:
    return Err(
      CodecError(
        path=("tier_ranks", key, "tier"),
        expected="SemanticTier",
        actual_description=str(raw_tier),
        message=str(exc),
      )
    )


def _decode_overlay_ranks(raw_ranks: dict[str, JsonValue]) -> Result[CodecError, dict[AbstractOpId, OverlayRank]]:
  """Decode the ``tier_ranks`` wire dictionary of a ``KnowledgeOverlay``.

  Args:
      raw_ranks: Wire ``tier_ranks`` mapping.

  Returns:
      ``Ok(dict[AbstractOpId, OverlayRank])`` or ``Err(CodecError)``.
  """
  ranks: dict[AbstractOpId, OverlayRank] = {}
  for k, r_val in raw_ranks.items():
    op_id_res = parse_abstract_op_id(k)
    if not isinstance(op_id_res, Ok) or not isinstance(r_val, dict):
      return Err(
        CodecError(
          path=("tier_ranks", k),
          expected="OverlayRank",
          actual_description=type(r_val).__name__,
          message="Invalid tier rank entry.",
        )
      )
    tier_res = _parse_semantic_tier_wire(k, r_val.get("tier"))
    if isinstance(tier_res, Err):
      return tier_res
    raw_exp = r_val.get("explicit_overlay", True)
    raw_arity = r_val.get("arity", 0)
    if not isinstance(raw_exp, bool) or not isinstance(raw_arity, int) or isinstance(raw_arity, bool):
      return Err(
        CodecError(
          path=("tier_ranks", k),
          expected="(bool, int)",
          actual_description="invalid rank scalars",
          message="explicit_overlay must be bool and arity int.",
        )
      )
    ranks[op_id_res.value] = OverlayRank(tier=tier_res.value, explicit_overlay=raw_exp, arity=raw_arity)
  return Ok(ranks)


def _decode_overlay_fw_map(
  section_name: str,
  raw_map: dict[str, JsonValue],
  val_codec: JsonCodec[_CodecValT],
) -> Result[CodecError, dict[FrameworkId, _CodecValT]]:
  """Decode a ``FrameworkId``-keyed wire dictionary using ``val_codec``.

  Args:
      section_name: Top-level JSON field breadcrumb.
      raw_map: Wire dictionary keyed by framework strings.
      val_codec: ``JsonCodec`` for section values.

  Returns:
      ``Ok(dict[FrameworkId, _CodecValT])`` or ``Err(CodecError)``.
  """
  out: dict[FrameworkId, _CodecValT] = {}
  for k, v in raw_map.items():
    fw_res = parse_framework_id(k)
    if not isinstance(fw_res, Ok):
      return Err(
        CodecError(
          path=(section_name, k),
          expected="FrameworkId",
          actual_description="str",
          message=fw_res.error.reason,
        )
      )
    v_dec = val_codec.decode(v)
    if isinstance(v_dec, Err):
      return Err(v_dec.error.prepend_path(k).prepend_path(section_name))
    out[fw_res.value] = v_dec.value
  return Ok(out)


def _decode_overlay_patterns(raw_patterns: list[JsonValue]) -> Result[CodecError, tuple[PatternDef, ...]]:
  """Decode the ``patterns`` wire array of a ``KnowledgeOverlay``.

  Args:
      raw_patterns: Wire ``patterns`` list.

  Returns:
      ``Ok(tuple[PatternDef, ...])`` or ``Err(CodecError)``.
  """
  patterns: list[PatternDef] = []
  for idx, p_val in enumerate(raw_patterns):
    p_dec = PATTERN_DEF_JSON_CODEC.decode(p_val)
    if isinstance(p_dec, Err):
      return Err(p_dec.error.prepend_path(idx).prepend_path("patterns"))
    patterns.append(p_dec.value)
  return Ok(tuple(patterns))


def _decode_overlay_templates(
  raw_templates: dict[str, JsonValue],
) -> Result[CodecError, dict[FrameworkId, dict[str, str]]]:
  """Decode the ``test_templates`` wire dictionary of a ``KnowledgeOverlay``.

  Args:
      raw_templates: Wire ``test_templates`` mapping.

  Returns:
      ``Ok(dict[FrameworkId, dict[str, str]])`` or ``Err(CodecError)``.
  """
  templates: dict[FrameworkId, dict[str, str]] = {}
  for k, t_val in raw_templates.items():
    fw_res = parse_framework_id(k)
    if not isinstance(fw_res, Ok) or not isinstance(t_val, dict):
      return Err(
        CodecError(
          path=("test_templates", k),
          expected="dict[str, str]",
          actual_description=type(t_val).__name__,
          message="Invalid template entry.",
        )
      )
    templates[fw_res.value] = {str(tk): str(tv) for tk, tv in t_val.items() if isinstance(tv, str)}
  return Ok(templates)


def _decode_overlay_origins(raw_origins: dict[str, JsonValue]) -> Result[CodecError, dict[AbstractOpId, str]]:
  """Decode the ``key_origins`` wire dictionary of a ``KnowledgeOverlay``.

  Args:
      raw_origins: Wire ``key_origins`` mapping.

  Returns:
      ``Ok(dict[AbstractOpId, str])`` or ``Err(CodecError)``.
  """
  origins: dict[AbstractOpId, str] = {}
  for k, o_val in raw_origins.items():
    op_id_res = parse_abstract_op_id(k)
    if not isinstance(op_id_res, Ok) or not isinstance(o_val, str):
      return Err(
        CodecError(
          path=("key_origins", k),
          expected="str",
          actual_description=type(o_val).__name__,
          message="Invalid key_origins entry.",
        )
      )
    origins[op_id_res.value] = o_val
  return Ok(origins)


def _extract_overlay_wire_sections(
  wire: JsonValue,
) -> Result[
  CodecError,
  tuple[
    dict[str, JsonValue],
    dict[str, JsonValue],
    dict[str, JsonValue],
    dict[str, JsonValue],
    list[JsonValue],
    dict[str, JsonValue],
    dict[str, JsonValue],
  ],
]:
  """Validate and extract the 7 top-level container sections of a ``KnowledgeOverlay`` wire dict.

  Args:
      wire: Raw JSON wire value.

  Returns:
      ``Ok`` 7-tuple of typed container sections or ``Err(CodecError)``.
  """
  if not isinstance(wire, dict):
    return Err(
      CodecError(
        path=(),
        expected="KnowledgeOverlay object",
        actual_description=type(wire).__name__,
        message="Expected top-level JSON object for KnowledgeOverlay.",
      )
    )
  raw_ops = wire.get("operations", {})
  raw_ranks = wire.get("tier_ranks", {})
  raw_traits = wire.get("framework_traits", {})
  raw_aliases = wire.get("aliases", {})
  raw_patterns = wire.get("patterns", [])
  raw_templates = wire.get("test_templates", {})
  raw_origins = wire.get("key_origins", {})
  valid_dicts = all(
    isinstance(sec, dict) for sec in (raw_ops, raw_ranks, raw_traits, raw_aliases, raw_templates, raw_origins)
  )
  if (
    not valid_dicts
    or not isinstance(raw_ops, dict)
    or not isinstance(raw_ranks, dict)
    or not isinstance(raw_traits, dict)
    or not isinstance(raw_aliases, dict)
    or not isinstance(raw_patterns, list)
    or not isinstance(raw_templates, dict)
    or not isinstance(raw_origins, dict)
  ):
    return Err(
      CodecError(
        path=(),
        expected="KnowledgeOverlay fields",
        actual_description="mismatched container types",
        message="One or more KnowledgeOverlay sections have invalid container types.",
      )
    )
  return Ok((raw_ops, raw_ranks, raw_traits, raw_aliases, raw_patterns, raw_templates, raw_origins))


def _decode_knowledge_overlay(wire: JsonValue) -> Result[CodecError, KnowledgeOverlay]:
  """Decode a canonical JSON wire dictionary back into an immutable ``KnowledgeOverlay``.

  Args:
      wire: Raw JSON wire value.

  Returns:
      ``Ok(KnowledgeOverlay)`` or ``Err(CodecError)``.
  """
  sections_res = _extract_overlay_wire_sections(wire)
  if isinstance(sections_res, Err):
    return sections_res
  raw_ops, raw_ranks, raw_traits, raw_aliases, raw_patterns, raw_templates, raw_origins = sections_res.value

  ops_res = _decode_overlay_ops(raw_ops)
  if isinstance(ops_res, Err):
    return ops_res
  ranks_res = _decode_overlay_ranks(raw_ranks)
  if isinstance(ranks_res, Err):
    return ranks_res
  traits_res = _decode_overlay_fw_map("framework_traits", raw_traits, FRAMEWORK_TRAITS_JSON_CODEC)
  if isinstance(traits_res, Err):
    return traits_res
  aliases_res = _decode_overlay_fw_map("aliases", raw_aliases, FRAMEWORK_ALIAS_JSON_CODEC)
  if isinstance(aliases_res, Err):
    return aliases_res
  patterns_res = _decode_overlay_patterns(raw_patterns)
  if isinstance(patterns_res, Err):
    return patterns_res
  templates_res = _decode_overlay_templates(raw_templates)
  if isinstance(templates_res, Err):
    return templates_res
  origins_res = _decode_overlay_origins(raw_origins)
  if isinstance(origins_res, Err):
    return origins_res

  return Ok(
    make_knowledge_overlay(
      operations=ops_res.value,
      tier_ranks=ranks_res.value,
      framework_traits=traits_res.value,
      aliases=aliases_res.value,
      patterns=patterns_res.value,
      test_templates=templates_res.value,
      key_origins=origins_res.value,
    )
  )


KNOWLEDGE_OVERLAY_JSON_CODEC: JsonCodec[KnowledgeOverlay] = Codec(
  encode=_encode_knowledge_overlay,
  decode=_decode_knowledge_overlay,
)


def decode_json_text(
  codec: JsonCodec[_CodecValT],
  raw_text: str,
) -> Result[IrCodecDecodeError, _CodecValT]:
  """Parse ``raw_text`` as JSON and decode via ``codec`` into ``Result[IrCodecDecodeError, _CodecValT]``.

  Args:
      codec: Lawful ``JsonCodec[_CodecValT]`` witness.
      raw_text: Raw UTF-8 JSON string.

  Returns:
      ``Ok(_CodecValT)`` on success or ``Err(IrCodecDecodeError)`` on syntax/schema failure.
  """
  try:
    wire: JsonValue = json.loads(raw_text)
  except (json.JSONDecodeError, ValueError, TypeError) as exc:
    return Err(
      IrCodecDecodeError(
        codec_error=CodecError(
          path=(),
          expected="valid JSON text",
          actual_description="malformed JSON",
          message=str(exc),
        )
      )
    )
  decoded = codec.decode(wire)
  if isinstance(decoded, Err):
    return Err(IrCodecDecodeError(codec_error=decoded.error))
  return decoded


def decode_json_path(
  codec: JsonCodec[_CodecValT],
  path: Path,
) -> Result[IrCodecDecodeError, _CodecValT]:
  """Read UTF-8 JSON file ``path`` and decode via ``codec`` into ``Result[IrCodecDecodeError, _CodecValT]``.

  Args:
      codec: Lawful ``JsonCodec[_CodecValT]`` witness.
      path: Filesystem path to read.

  Returns:
      ``Ok(_CodecValT)`` on success or ``Err(IrCodecDecodeError)`` on I/O, syntax, or schema failure.
  """
  try:
    with open(path, "r", encoding="utf-8") as handle:
      raw_text = handle.read()
  except OSError as exc:
    return Err(
      IrCodecDecodeError(
        codec_error=CodecError(
          path=(str(path),),
          expected="readable JSON file",
          actual_description="OSError",
          message=str(exc),
        )
      )
    )
  res = decode_json_text(codec, raw_text)
  if isinstance(res, Err):
    return Err(IrCodecDecodeError(codec_error=res.error.codec_error.prepend_path(path.name)))
  return res


def encode_json_text(
  codec: JsonCodec[_CodecValT],
  value: _CodecValT,
  *,
  indent: int | None = 2,
  sort_keys: bool = True,
) -> str:
  """Encode ``value`` through ``codec`` and serialize to deterministic JSON text.

  Args:
      codec: Lawful ``JsonCodec[_CodecValT]`` witness.
      value: Domain value to encode.
      indent: Optional JSON indentation spaces (default: ``2``).
      sort_keys: Whether object keys are lexicographically sorted (default: ``True``).

  Returns:
      Serialized JSON string.
  """
  wire = codec.encode(value)
  return json.dumps(wire, indent=indent, sort_keys=sort_keys)


def encode_json_path(
  codec: JsonCodec[_CodecValT],
  path: Path,
  value: _CodecValT,
  *,
  indent: int | None = 2,
  sort_keys: bool = True,
) -> Result[IrCodecDecodeError, None]:
  """Encode ``value`` through ``codec`` and write deterministic UTF-8 JSON to ``path``.

  Args:
      codec: Lawful ``JsonCodec[_CodecValT]`` witness.
      path: Destination filesystem path.
      value: Domain value to encode.
      indent: Optional JSON indentation spaces (default: ``2``).
      sort_keys: Whether object keys are lexicographically sorted (default: ``True``).

  Returns:
      ``Ok(None)`` on write success or ``Err(IrCodecDecodeError)`` on I/O failure.
  """
  rendered = encode_json_text(codec, value, indent=indent, sort_keys=sort_keys) + "\n"
  try:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered, encoding="utf-8")
  except OSError as exc:
    return Err(
      IrCodecDecodeError(
        codec_error=CodecError(
          path=(str(path),),
          expected="writable JSON file",
          actual_description="OSError",
          message=str(exc),
        )
      )
    )
  return Ok(None)


__all__ = [
  "FRAMEWORK_TRAITS_JSON_CODEC",
  "JSON_OBJECT_CODEC",
  "JSON_VALUE_IDENTITY_CODEC",
  "KNOWLEDGE_OVERLAY_JSON_CODEC",
  "KNOWLEDGE_OVERLAY_MONOID",
  "KNOWLEDGE_OVERLAY_SEMIGROUP",
  "ODL_CATALOG_JSON_CODEC",
  "OPERATION_DEF_JSON_CODEC",
  "ORD_OVERLAY_RANK",
  "SEMANTICS_FILE_JSON_CODEC",
  "TRAIT_OVERLAY_SEMIGROUP",
  "KnowledgeOverlay",
  "OverlayRank",
  "canonicalize_framework_traits",
  "decode_json_path",
  "decode_json_text",
  "encode_json_path",
  "encode_json_text",
  "fold_overlays",
  "make_knowledge_overlay",
  "merge_plugin_traits",
  "merge_structural_traits",
  "overlay_from_spoke_dict",
  "overlay_from_tier_dict",
  "pydantic_model_json_codec",
]
