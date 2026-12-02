"""Unit tests for `KnowledgeOverlay`, `TRAIT_OVERLAY_SEMIGROUP`, and `KNOWLEDGE_OVERLAY_MONOID`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from ml_switcheroo_ir import Err, Ok
from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, PatternDef
from ml_switcheroo.exceptions import ConfigurationError, SnapshotLoadError
from ml_switcheroo.semantics.file_loader import KnowledgeBaseLoader
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.merging import merge_frameworks, reduce_knowledge_overlays
from ml_switcheroo.semantics.overlay_monoid import (
  JSON_OBJECT_CODEC,
  KNOWLEDGE_OVERLAY_JSON_CODEC,
  KNOWLEDGE_OVERLAY_MONOID,
  ODL_CATALOG_JSON_CODEC,
  SEMANTICS_FILE_JSON_CODEC,
  TRAIT_OVERLAY_SEMIGROUP,
  OverlayRank,
  canonicalize_framework_traits,
  decode_json_path,
  decode_json_text,
  encode_json_path,
  encode_json_text,
  fold_overlays,
  make_knowledge_overlay,
  merge_plugin_traits,
  merge_structural_traits,
  overlay_from_spoke_dict,
  overlay_from_tier_dict,
)
from ml_switcheroo.semantics.registry_loader import RegistryLoader
from ml_switcheroo.semantics.schema import (
  FrameworkAlias,
  FrameworkTraits,
  PluginTraits,
  StructuralTraits,
)
from ml_switcheroo.types import (
  AbstractOpId,
  FrameworkId,
  parse_abstract_op_id,
  parse_framework_id,
)


def _op_id(raw: str) -> AbstractOpId:
  """Unwrap `parse_abstract_op_id(raw)` in unit tests.

  Args:
      raw: Valid operation identifier string.

  Returns:
      Validated `AbstractOpId`.
  """
  res = parse_abstract_op_id(raw)
  assert isinstance(res, Ok)
  return res.value


def _fw_id(raw: str) -> FrameworkId:
  """Unwrap `parse_framework_id(raw)` in unit tests.

  Args:
      raw: Valid framework identifier string.

  Returns:
      Validated `FrameworkId`.
  """
  res = parse_framework_id(raw)
  assert isinstance(res, Ok)
  return res.value


def test_structural_and_plugin_traits_granular_merge() -> None:
  """Verify `merge_structural_traits`, `merge_plugin_traits`, and `TRAIT_OVERLAY_SEMIGROUP` merge granularly."""
  assert merge_structural_traits(None, None) is None
  assert merge_plugin_traits(None, None) is None

  st_left = StructuralTraits.model_validate(
    {
      "module_base": "torch.nn.Module",
      "layer_name_rewrites": {"Conv2d": "Conv"},
      "zero_module_aliases": {"a": "b"},
      "impurity_methods": ["add_", "mul_", "add_"],
      "jit_static_args": ["training"],
      "custom_extra": {"a": 1},
    }
  )
  st_right = StructuralTraits.model_validate(
    {
      "forward_method": "__call__",
      "layer_name_rewrites": {"Linear": "Dense"},
      "lazy_layer_dim_arg_map": {"LazyLinear": "in_features"},
      "impurity_methods": ["mul_", "sub_"],
      "lifecycle_warn_methods": ["eval"],
      "custom_extra": {"b": 2},
    }
  )
  assert merge_structural_traits(None, st_left) is not None
  assert merge_structural_traits(st_left, None) is not None

  merged_st = merge_structural_traits(st_left, st_right)
  assert merged_st is not None
  assert merged_st.module_base == "torch.nn.Module"
  assert merged_st.forward_method == "__call__"
  assert merged_st.layer_name_rewrites == {"Conv2d": "Conv", "Linear": "Dense"}
  assert merged_st.impurity_methods == ["add_", "mul_", "sub_"]
  assert merged_st.model_extra == {"custom_extra": {"a": 1, "b": 2}}

  pt_left = PluginTraits.model_validate({"has_numpy_compatible_arrays": True, "extra_flag": "lhs"})
  pt_right = PluginTraits.model_validate({"requires_functional_state": True, "extra_flag": "rhs"})
  assert merge_plugin_traits(None, pt_left) is not None
  assert merge_plugin_traits(pt_left, None) is not None
  merged_pt = merge_plugin_traits(pt_left, pt_right)
  assert merged_pt is not None
  assert merged_pt.has_numpy_compatible_arrays is True
  assert merged_pt.requires_functional_state is True
  assert merged_pt.model_extra == {"extra_flag": "rhs"}

  fw_left = FrameworkTraits.model_validate(
    {
      "extends": "numpy",
      "alias": {"module": "jax.numpy", "name": "jnp"},
      "stateful_call": {"method": "apply"},
      "tiers": ["array", "array"],
      "traits": {"module_base": "flax.linen.Module"},
      "plugin_traits": {"has_numpy_compatible_arrays": True},
      "rng_seed_methods": ["seed", "manual_seed", "seed"],
      "magic_args": ["rngs", 1],
    }
  )
  fw_right = FrameworkTraits.model_validate(
    {
      "alias": {"module": "jax", "name": "jax"},
      "stateful_call": {"param": "variables"},
      "tiers": ["neural"],
      "traits": {"forward_method": "__call__"},
      "plugin_traits": {"requires_functional_control_flow": True},
      "rng_seed_methods": "not_a_list_override",
      "magic_args": ["mutable"],
    }
  )
  comb_fw = TRAIT_OVERLAY_SEMIGROUP.combine(fw_left, fw_right)
  assert comb_fw.extends == "numpy"
  assert comb_fw.alias == FrameworkAlias(module="jax", name="jax")
  assert comb_fw.stateful_call == {"method": "apply", "param": "variables"}
  assert comb_fw.tiers == [SemanticTier.ARRAY_API, SemanticTier.NEURAL]
  assert comb_fw.traits is not None
  assert comb_fw.traits.module_base == "flax.linen.Module"
  assert comb_fw.traits.forward_method == "__call__"
  assert comb_fw.plugin_traits is not None
  assert comb_fw.plugin_traits.has_numpy_compatible_arrays is True
  assert comb_fw.plugin_traits.requires_functional_control_flow is True
  assert comb_fw.model_extra is not None
  assert comb_fw.model_extra["rng_seed_methods"] == "not_a_list_override"
  assert comb_fw.model_extra["magic_args"] == ["mutable"]

  # Also verify left-only alias preservation and list[str] + list[str] deduplicating extra merge
  comb_left_alias = TRAIT_OVERLAY_SEMIGROUP.combine(
    fw_left,
    FrameworkTraits.model_validate({"rng_seed_methods": ["manual_seed", "PRNGKey"]}),
  )
  assert comb_left_alias.alias == FrameworkAlias(module="jax.numpy", name="jnp")
  assert comb_left_alias.model_extra is not None
  assert comb_left_alias.model_extra["rng_seed_methods"] == ["seed", "manual_seed", "PRNGKey"]

  fw_empty = canonicalize_framework_traits(FrameworkTraits(traits=None, plugin_traits=None))
  comb_empty = TRAIT_OVERLAY_SEMIGROUP.combine(
    FrameworkTraits(traits=None, plugin_traits=None),
    FrameworkTraits(traits=None, plugin_traits=None),
  )
  assert fw_empty.stateful_call is None
  assert comb_empty.stateful_call is None
  assert comb_empty.tiers is None

  # Verify merge_frameworks delegates typed traits to TRAIT_OVERLAY_SEMIGROUP without clobbering
  raw_master: dict[str, dict[str, JsonValue]] = {}
  typed_store_map: dict[str, FrameworkTraits] = {}
  merge_frameworks(
    raw_master,
    {"jax": {"traits": {"module_base": "flax.linen.Module"}}},
    typed_configs=typed_store_map,
  )
  merge_frameworks(
    raw_master,
    {
      "jax": {"traits": {"forward_method": "__call__"}},
      "bad_fw": {"tiers": ["invalid_tier_xyz"]},
    },
    typed_configs=typed_store_map,
  )
  assert typed_store_map["jax"].traits is not None
  assert typed_store_map["jax"].traits.module_base == "flax.linen.Module"
  assert typed_store_map["jax"].traits.forward_method == "__call__"
  assert "bad_fw" not in typed_store_map


def test_knowledge_overlay_monoid_conflict_and_identity() -> None:
  """Verify `KNOWLEDGE_OVERLAY_MONOID` identity, associativity, and `(tier, explicit, arity)` precedence."""
  empty = KNOWLEDGE_OVERLAY_MONOID.empty()

  op_math = OperationDef(
    operation="Sigmoid",
    description="Math sigmoid",
    std_args=["x"],
    variants={"numpy": FrameworkVariant(api="np.sigmoid")},
  )
  op_neural = OperationDef(
    operation="Sigmoid",
    description="Neural sigmoid",
    std_args=["x"],
    variants={"torch": FrameworkVariant(api="torch.nn.Sigmoid")},
  )
  op_spoke = OperationDef(
    operation="Sigmoid",
    description="Spoke stub",
    std_args=[],
    variants={"jax": FrameworkVariant(api="jax.nn.sigmoid")},
  )

  ov_math = make_knowledge_overlay(
    operations={"Sigmoid": op_math, "OnlyMath": op_math.model_copy(update={"operation": "OnlyMath"})},
    tier_ranks={
      "Sigmoid": OverlayRank(tier=SemanticTier.ARRAY_API, explicit_overlay=True, arity=1),
      "OnlyMath": OverlayRank(tier=SemanticTier.ARRAY_API, explicit_overlay=True, arity=1),
    },
    framework_traits={"numpy": FrameworkTraits(alias=FrameworkAlias(module="numpy", name="np"))},
    patterns=(
      PatternDef(name="P1", sequence=["A", "B"], replace_with="AB"),
      PatternDef(name="P1", sequence=["A", "B"], replace_with="AB"),
    ),
    test_templates={"numpy": {"import": "import numpy as np"}},
  )
  ov_neural = make_knowledge_overlay(
    operations={"Sigmoid": op_neural, "OnlyNeural": op_neural.model_copy(update={"operation": "OnlyNeural"})},
    tier_ranks={"Sigmoid": OverlayRank(tier=SemanticTier.NEURAL, explicit_overlay=True, arity=1)},
    framework_traits={"numpy": FrameworkTraits(extends="array_api")},
    aliases={"torch": FrameworkAlias(module="torch", name="torch")},
    patterns=(PatternDef(name="P2", sequence=["C", "D"], replace_with="CD"),),
    test_templates={"torch": {"import": "import torch"}},
  )
  ov_spoke = make_knowledge_overlay(
    operations={"Sigmoid": op_spoke},
    tier_ranks={"Sigmoid": OverlayRank(tier=SemanticTier.EXTRAS, explicit_overlay=False, arity=0)},
    framework_traits={"jax": FrameworkTraits(extends="numpy")},
  )

  assert KNOWLEDGE_OVERLAY_MONOID.combine(empty, ov_math) == ov_math
  assert KNOWLEDGE_OVERLAY_MONOID.combine(ov_math, empty) == ov_math

  lhs_assoc = KNOWLEDGE_OVERLAY_MONOID.combine(KNOWLEDGE_OVERLAY_MONOID.combine(ov_math, ov_neural), ov_spoke)
  rhs_assoc = KNOWLEDGE_OVERLAY_MONOID.combine(ov_math, KNOWLEDGE_OVERLAY_MONOID.combine(ov_neural, ov_spoke))
  assert lhs_assoc == rhs_assoc
  assert fold_overlays([ov_math, ov_neural, ov_spoke]) == lhs_assoc
  assert reduce_knowledge_overlays([ov_math, ov_neural, ov_spoke]) == lhs_assoc

  sig_id = _op_id("Sigmoid")
  assert lhs_assoc.key_origins[sig_id] == SemanticTier.NEURAL.value
  assert lhs_assoc.operations[sig_id].description == "Neural sigmoid"
  assert set(lhs_assoc.operations[sig_id].variants.keys()) == {"numpy", "torch", "jax"}
  assert len(lhs_assoc.patterns) == 2
  assert _fw_id("numpy") in lhs_assoc.aliases
  assert _fw_id("torch") in lhs_assoc.aliases

  with pytest.raises(ConfigurationError):
    make_knowledge_overlay(operations={"": op_math})
  with pytest.raises(SnapshotLoadError):
    make_knowledge_overlay(framework_traits={"bad fw!": FrameworkTraits()})


def test_overlay_parsers_and_loader_reductions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `overlay_from_tier_dict`, `overlay_from_spoke_dict`, `load_reduced_overlay`, and `build_registry_overlay`.

  Args:
      tmp_path: Temporary directory fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  tier_ov = overlay_from_tier_dict(
    {
      "__frameworks__": {
        "torch": {"alias": {"module": "torch", "name": "torch"}},
        "bad_fw": {"tiers": ["invalid_tier_xyz"]},
        "bad fw!": {"alias": {"module": "x", "name": "x"}},
        "non_map": 123,
      },
      "__patterns__": [
        {"name": "P1", "sequence": ["A", "B"], "replace_with": "AB"},
        {"bad_pattern": True},
        "not_a_map",
      ],
      "ValidOp": {"std_args": ["x"], "variants": {"torch": {"api": "torch.abs"}}},
      "DirectModel": OperationDef(operation="", std_args=["x"], variants={}),
      "InvalidOp": {"op_type": "not_valid_op_type"},
      "   ": {"std_args": ["x"], "variants": {}},
      "NonMapOp": 42,
    },
    SemanticTier.ARRAY_API,
  )
  assert _op_id("ValidOp") in tier_ov.operations
  assert _op_id("DirectModel") in tier_ov.operations
  assert len(tier_ov.patterns) == 1

  assert (
    overlay_from_tier_dict(
      {"__frameworks__": "bad", "__patterns__": "bad"},
      SemanticTier.EXTRAS,
    )
    == KNOWLEDGE_OVERLAY_MONOID.empty()
  )

  assert overlay_from_spoke_dict({"mappings": {}}, "unparseable.json") == KNOWLEDGE_OVERLAY_MONOID.empty()
  assert overlay_from_spoke_dict({"__framework__": "bad fw!"}, "ignored.json") == KNOWLEDGE_OVERLAY_MONOID.empty()
  assert (
    overlay_from_spoke_dict({"__framework__": "jax", "templates": {}, "mappings": "bad"}, "ignored.json")
    == KNOWLEDGE_OVERLAY_MONOID.empty()
  )

  spoke_ov = overlay_from_spoke_dict(
    {
      "framework": {"extends": "numpy"},
      "templates": {"t1": "code"},
      "mappings": {
        "abs": {"api": "jnp.abs"},
        "Conv2d": None,
        "   ": {"api": "jnp.bad"},
        "BadVariant": {"transformation_type": "infix", "operator": None},
        "ScalarBad": 99,
      },
    },
    "jax_v0.4.json",
  )
  assert _op_id("abs") in spoke_ov.operations
  assert _op_id("Conv2d") in spoke_ov.operations

  spoke_bad_fw = overlay_from_spoke_dict(
    {"__framework__": "mlx", "framework": {"tiers": ["invalid_tier_xyz"]}, "mappings": {}},
    "ignored.json",
  )
  assert spoke_bad_fw.framework_traits == {}

  # Test KnowledgeBaseLoader.load_reduced_overlay on isolated temp hub + spoke directories
  sem_dir = tmp_path / "semantics"
  snap_dir = tmp_path / "snapshots"
  sem_dir.mkdir()
  snap_dir.mkdir()
  (sem_dir / "schema.yaml").write_text("""ignored: true\n""", encoding="utf-8")
  (sem_dir / "array_ops.yaml").write_text(
    """operation: Abs
std_args:
  - x
variants:
  torch:
    api: torch.abs
""",
    encoding="utf-8",
  )
  (sem_dir / "neural_ops.yaml").write_text(
    """Linear:
  std_args:
    - x
  variants:
    torch:
      api: torch.nn.Linear
""",
    encoding="utf-8",
  )
  (sem_dir / "scalar.yaml").write_text("""- 1\n- 2\n""", encoding="utf-8")
  (sem_dir / "broken.yaml").write_text(""":::invalid_yaml: [\n""", encoding="utf-8")
  (snap_dir / "jax_v1_map.json").write_text(
    json.dumps({"__framework__": "jax", "mappings": {"Abs": {"api": "jnp.abs"}}}),
    encoding="utf-8",
  )
  (snap_dir / "list_map.json").write_text("[1, 2]", encoding="utf-8")
  (snap_dir / "broken_map.json").write_text("{not_json", encoding="utf-8")

  monkeypatch.setattr("ml_switcheroo.semantics.file_loader.resolve_semantics_dir", lambda: sem_dir)
  monkeypatch.setattr("ml_switcheroo.semantics.file_loader.resolve_snapshots_dir", lambda: snap_dir)

  mgr = SemanticsManager.empty()
  reduced_file_ov = KnowledgeBaseLoader(mgr).load_reduced_overlay()
  abs_id = _op_id("Abs")
  assert abs_id in reduced_file_ov.operations
  assert set(reduced_file_ov.operations[abs_id].variants.keys()) == {"torch", "jax"}

  # Test missing directories branch in load_reduced_overlay
  monkeypatch.setattr("ml_switcheroo.semantics.file_loader.resolve_semantics_dir", lambda: tmp_path / "missing_sem")
  monkeypatch.setattr("ml_switcheroo.semantics.file_loader.resolve_snapshots_dir", lambda: tmp_path / "missing_snap")
  assert KnowledgeBaseLoader(mgr).load_reduced_overlay() == KNOWLEDGE_OVERLAY_MONOID.empty()

  # Test RegistryLoader.build_registry_overlay across active adapters (and missing adapter branch)
  reg_ov = RegistryLoader(mgr).build_registry_overlay()
  assert len(reg_ov.framework_traits) >= 1

  monkeypatch.setattr("ml_switcheroo.semantics.registry_loader.available_frameworks", lambda: ["ghost_missing_fw"])
  monkeypatch.setattr("ml_switcheroo.semantics.registry_loader.get_adapter", lambda _name: None)
  assert RegistryLoader(mgr).build_registry_overlay() == KNOWLEDGE_OVERLAY_MONOID.empty()


def test_overlay_and_semantics_json_codecs_roundtrip_and_errors(tmp_path: Path) -> None:
  """Verify `KNOWLEDGE_OVERLAY_JSON_CODEC`, `SEMANTICS_FILE_JSON_CODEC`, and file/text codec helpers.

  Args:
      tmp_path: Temporary directory fixture.
  """
  ov = make_knowledge_overlay(
    operations={
      "Abs": OperationDef(operation="Abs", std_args=["x"], variants={"torch": FrameworkVariant(api="torch.abs")})
    },
    tier_ranks={"Abs": OverlayRank(tier=SemanticTier.ARRAY_API, explicit_overlay=True, arity=1)},
    framework_traits={"torch": FrameworkTraits(alias=FrameworkAlias(module="torch", name="torch"))},
    aliases={"jax": FrameworkAlias(module="jax.numpy", name="jnp")},
    patterns=(PatternDef(name="P", sequence=["A", "B"], replace_with="AB"),),
    test_templates={"torch": {"import": "import torch"}},
    key_origins={"Abs": "array"},
  )
  ov_text = encode_json_text(KNOWLEDGE_OVERLAY_JSON_CODEC, ov)
  ov_roundtrip = decode_json_text(KNOWLEDGE_OVERLAY_JSON_CODEC, ov_text)
  assert ov_roundtrip == Ok(ov)

  ov_file = tmp_path / "sub" / "overlay.json"
  assert encode_json_path(KNOWLEDGE_OVERLAY_JSON_CODEC, ov_file, ov) == Ok(None)
  assert decode_json_path(KNOWLEDGE_OVERLAY_JSON_CODEC, ov_file) == Ok(ov)

  # I/O failure on directory path for both decode_json_path and encode_json_path
  dir_target = tmp_path / "is_a_dir"
  dir_target.mkdir()
  sample_obj: dict[str, JsonValue] = {"a": 1}
  assert isinstance(decode_json_path(JSON_OBJECT_CODEC, dir_target), Err)
  assert isinstance(encode_json_path(JSON_OBJECT_CODEC, dir_target, sample_obj), Err)
  assert isinstance(decode_json_text(JSON_OBJECT_CODEC, "{bad"), Err)

  # Exhaustively exercise error branches in KNOWLEDGE_OVERLAY_JSON_CODEC.decode
  bad_cases: list[JsonValue] = [
    [],
    {"operations": []},
    {"operations": {"": {}}},
    {"operations": {"Abs": "not_an_op"}},
    {"tier_ranks": {"": {}}},
    {"tier_ranks": {"Abs": {"tier": "not_a_tier"}}},
    {"tier_ranks": {"Abs": {"tier": "array", "explicit_overlay": "no", "arity": 1}}},
    {"framework_traits": {"bad fw!": {}}},
    {"framework_traits": {"torch": {"tiers": ["not_a_tier"]}}},
    {"aliases": {"bad fw!": {}}},
    {"aliases": {"torch": "not_an_alias"}},
    {"patterns": ["not_a_pattern"]},
    {"test_templates": {"bad fw!": {}}},
    {"key_origins": {"": "array"}},
    {"key_origins": {"Abs": 123}},
  ]
  for bad_wire in bad_cases:
    assert isinstance(KNOWLEDGE_OVERLAY_JSON_CODEC.decode(bad_wire), Err)

  assert isinstance(SEMANTICS_FILE_JSON_CODEC.decode([]), Err)
  assert isinstance(ODL_CATALOG_JSON_CODEC.decode({"Abs": {"operation": "Abs"}}), Ok)
