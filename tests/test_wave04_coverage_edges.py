"""Exhaustive Wave 04 branch and line coverage tests for centralized ODL, ISA, and Tier-0 adapters."""

from __future__ import annotations

import importlib.resources as importlib_resources
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import libcst as cst
import pytest
from ml_ecosystem_snapshots.errors import SnapshotNotFoundFault
from ml_switcheroo_types import Err, Ok
from pydantic import JsonValue, ValidationError
from typing_extensions import override

import ml_switcheroo.core.compiler.isa as isa_pkg
import ml_switcheroo.semantics.file_loader as file_loader_mod
import scripts.audit_stablehlo_spec as shlo_audit_mod
import scripts.compile_odl_catalog as compile_odl_mod
import scripts.expand_variant_parity as expand_parity_mod
from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.compiler.isa.synthesizer import IsaSynthesizer
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, OpType, ParameterDef
from ml_switcheroo.core.ghost import GhostInspector, GhostRef
from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.core.rewriter.calls.strategy import _resolve_variant_and_mapping
from ml_switcheroo.core.rewriter.normalization_utils import (
  _resolve_variant_inject_defaults,
  validate_call_arguments,
)
from ml_switcheroo.plugins.casting import transform_casting
from ml_switcheroo.semantics.casting import TypeCaster
from ml_switcheroo.semantics.file_loader import (
  KnowledgeBaseLoader,
  _load_bundled_odl_tiers,
  _operation_data_to_dict,
  _restore_variant_meta_from_yaml,
)
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.merging import _prepare_validated_op
from ml_switcheroo.semantics.overlay_monoid import overlay_from_spoke_dict
from ml_switcheroo.semantics.resolution import ResolutionEngine
from ml_switcheroo.semantics.schema import FrameworkTraits, OperationDataModel, PluginTraits
from ml_switcheroo.sphinx_ext.autogen_ops import _write_yaml_update
from ml_switcheroo.tools.injector_spec import StandardsInjector, _to_json_value


class _DummyResourceFile:
  """In-memory `Traversable`-like text resource stub for snapshot loader branch tests."""

  def __init__(self, text: str) -> None:
    """Initialize resource stub with static JSON text.

    Args:
        text: Raw JSON payload string.
    """
    self._text = text

  def read_text(self, encoding: str = "utf-8") -> str:
    """Return stored JSON text.

    Args:
        encoding: Text encoding name.

    Returns:
        Stored JSON text.
    """
    _ = encoding
    return self._text

  def open(self, mode: str = "r", encoding: str = "utf-8") -> _DummyTextStream:
    """Open an in-memory text stream over `self._text`.

    Args:
        mode: File open mode.
        encoding: Text encoding name.

    Returns:
        Context-manager stream yielding `self._text`.
    """
    _ = (mode, encoding)
    return _DummyTextStream(self._text)


class _DummyTextStream:
  """Minimal context-managed read stream for `json.load` tests."""

  def __init__(self, text: str) -> None:
    """Initialize stream with static payload.

    Args:
        text: Stream text content.
    """
    self._text = text

  def read(self) -> str:
    """Return full stream text.

    Returns:
        Full text string.
    """
    return self._text

  def __enter__(self) -> _DummyTextStream:
    """Enter stream context.

    Returns:
        Self stream instance.
    """
    return self

  def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: None) -> None:
    """Exit stream context cleanly.

    Args:
        exc_type: Optional exception class.
        exc: Optional exception instance.
        tb: Optional traceback placeholder.
    """
    _ = (exc_type, exc, tb)


class _DummyResourcePackage:
  """In-memory `resources.files(...)` package stub mapping filenames to `_DummyResourceFile`."""

  def __init__(self, text: str) -> None:
    """Initialize package stub with a single payload returned by `joinpath`.

    Args:
        text: JSON text returned for any joined filename.
    """
    self._text = text

  def joinpath(self, name: str) -> _DummyResourceFile:
    """Return a `_DummyResourceFile` wrapping `self._text`.

    Args:
        name: Joined resource filename.

    Returns:
        In-memory `_DummyResourceFile`.
    """
    _ = name
    return _DummyResourceFile(self._text)


class _TupleEnum(Enum):
  """Enum fixture whose `.value` is a non-primitive tuple for `_to_json_value` coverage."""

  PAIR = (1, 2)


def test_wave04_stablehlo_and_catalog_script_branches(tmp_path: Path) -> None:
  """Cover all branches of `audit_stablehlo_spec`, `compile_odl_catalog`, and `expand_variant_parity`.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  ops = shlo_audit_mod.load_snapshot_stablehlo_ops()
  assert "add" in ops

  for payload in (
    "[]",
    '{"categories": []}',
    '{"categories": {"operations": "bad"}}',
    '{"categories": {"operations": ["bad", {"api_path": "other.op"}, {"api_path": "stablehlo.abs"}]}}',
  ):
    with patch.object(importlib_resources, "files", return_value=_DummyResourcePackage(payload)):
      res_ops = shlo_audit_mod.load_snapshot_stablehlo_ops()
      if "stablehlo.abs" in payload:
        assert res_ops == ["abs"]
      else:
        assert res_ops == []

  assert shlo_audit_mod._extract_stablehlo_op_from_file(tmp_path / "does_not_exist.yaml") is None

  odl_dir = tmp_path / "odl_ops"
  odl_dir.mkdir()
  (odl_dir / "Add.yaml").write_text(
    "operation: Add\nvariants:\n  stablehlo:\n    api: stablehlo.add\n",
    encoding="utf-8",
  )
  rc = shlo_audit_mod.main(
    spec_url="snapshot",
    odl_dir=odl_dir,
    json_output=tmp_path / "shlo.json",
    md_output=tmp_path / "shlo.md",
    content=None,
  )
  assert rc in (0, 1)

  docs_yaml = tmp_path / "operations.yaml"
  assert compile_odl_mod.main(["--odl-dir", str(odl_dir), "--docs-yaml", str(docs_yaml)]) == 0
  assert docs_yaml.is_file()

  with patch.object(Path, "read_text", side_effect=OSError("io failure")):
    assert compile_odl_mod._load_odl_directory(odl_dir) == {}
    assert compile_odl_mod.verify_docs_catalog(odl_dir, docs_yaml) is False

  fault = Err(SnapshotNotFoundFault(target="odl"))
  with patch.object(expand_parity_mod, "load_all_odl_operations", return_value=fault):
    assert expand_parity_mod._read_raw_odl_catalog(None) == {}


def test_wave04_isa_and_synthesizer_macro_loader_branches(tmp_path: Path) -> None:
  """Cover `_parse_isa_snapshot_file` and `IsaSynthesizer._load_macro_mapping` edge branches.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  sass_cat = isa_pkg.load_nvidia_sass_isa_catalog()
  assert "FFMA" in sass_cat
  assert "ACQBULK" in sass_cat
  assert "nvidia_sass.at_function" not in sass_cat
  rdna_cat = isa_pkg.load_amd_rdna_isa_catalog()
  assert "v_add_f32_e32" in rdna_cat
  assert "s_branch" in rdna_cat

  for payload in (
    "[]",
    '{"categories": []}',
    '{"categories": {"instructions": "bad"}}',
    '{"categories": {"instructions": ["bad", {"name": ""}, {"name": "INST_PLAIN"}, {"name": "INST_A", "instruction_modifiers": ["_E32", "clamp", 1]}]}}',
  ):
    with patch.object(importlib_resources, "files", return_value=_DummyResourcePackage(payload)):
      parsed = isa_pkg._parse_isa_snapshot_file("dummy.json", lowercase_keys=False)
      if "INST_A" in payload:
        assert "INST_A" in parsed
        assert "INST_A_E32" in parsed
      else:
        assert parsed == {}

  odl_fault = Err(SnapshotNotFoundFault(target="odl"))
  with patch("ml_ecosystem_snapshots.odl.load_all_odl_operations", return_value=odl_fault):
    assert isa_pkg._collect_odl_isa_entries("rdna") == {}

  yaml_list = tmp_path / "list_macros.yaml"
  yaml_list.write_text("- item1\n- item2\n", encoding="utf-8")
  json_list = tmp_path / "list_macros.json"
  json_list.write_text("[1, 2]", encoding="utf-8")
  assert IsaSynthesizer._load_macro_mapping(str(yaml_list), str(json_list), None) == {}


def test_wave04_strategy_normalization_casting_and_injector_branches(tmp_path: Path) -> None:
  """Cover strategy, normalization, casting, ghost, manager, merging, overlay, autogen, and injector edges.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  _, fv_casts = _resolve_variant_and_mapping({"api": "jnp.abs", "casts": {"x": "jnp.float16"}})
  assert fv_casts.type_cast_map == {"x": "jnp.float16"}

  fv_no_defaults = FrameworkVariant.model_validate({"api": "torch.add", "inject_defaults": False})
  assert _resolve_variant_inject_defaults(fv_no_defaults) is False

  op_tup = OperationDef(operation="TupOp", std_args=[("x", "Tensor")], variants={})
  call_expr = cst.ensure_type(cst.parse_expression("f(a)"), cst.Call)
  assert validate_call_arguments(call_expr.args, op_tup).is_valid()

  caster = TypeCaster()
  fv_extra_casts = FrameworkVariant.model_validate({"api": "jnp.abs"})
  if fv_extra_casts.model_extra is not None:
    fv_extra_casts.model_extra["casts"] = {"x": "jnp.bfloat16"}
  assert caster.cast_for_variant("float32", "torch", "jax", fv_extra_casts, arg_name="x") == "jnp.bfloat16"

  # plugins/casting.py metadata dict vs non-dict fallback
  class _StubCastingSem(SemanticsManager):
    """Lightweight `SemanticsManager` double returning pre-validated `OperationDef`s with `metadata`."""

    def __init__(self) -> None:
      """Initialize empty `SemanticsManager` and populate test operations."""
      super().__init__(load_defaults=False)
      self.framework_traits["jax"] = FrameworkTraits(plugin_traits=PluginTraits(has_numpy_compatible_arrays=True))
      self.ops: dict[str, OperationDef] = {
        "CastFloat": OperationDef.model_validate(
          {"operation": "CastFloat", "variants": {"jax": {"api": "astype"}}, "metadata": "not_a_dict"}
        ),
        "CustomCast": OperationDef.model_validate(
          {"operation": "CustomCast", "variants": {"jax": {"api": "astype"}}, "metadata": {"target_type": "Float32"}}
        ),
        "ExtrasCast": OperationDef(
          operation="ExtrasCast",
          extras={"target_type": "Float32"},
          variants={"jax": FrameworkVariant(api="astype")},
        ),
        "Float32": OperationDef(
          operation="Float32",
          variants={"jax": FrameworkVariant(api="jnp.float32")},
        ),
      }

    @override
    def get_operation(self, op_name: str) -> OperationDef | None:
      """Return stored `OperationDef` for `op_name`.

      Args:
          op_name: Operation identifier.

      Returns:
          `OperationDef` or `None`.
      """
      return self.ops.get(op_name)

    @override
    def get_variant(self, op_name: str, framework: str) -> FrameworkVariant | None:
      """Return stored `FrameworkVariant` for `(op_name, framework)`.

      Args:
          op_name: Operation identifier.
          framework: Target framework key.

      Returns:
          `FrameworkVariant` or `None`.
      """
      op = self.ops.get(op_name)
      return op.variants.get(framework) if op is not None else None

  stub_sem = _StubCastingSem()
  hctx = HookContext(stub_sem, RuntimeConfig(source_framework="torch", target_framework="jax"))
  hctx.current_op_id = "CastFloat"
  method_call = cst.ensure_type(cst.parse_expression("x.float()"), cst.Call)
  casted = transform_casting(method_call, hctx)
  assert "jnp.float32" in cst.Module(body=[cst.SimpleStatementLine(body=[cst.Expr(value=casted)])]).code

  hctx.current_op_id = "CustomCast"
  casted2 = transform_casting(method_call, hctx)
  assert "jnp.float32" in cst.Module(body=[cst.SimpleStatementLine(body=[cst.Expr(value=casted2)])]).code

  hctx.current_op_id = "ExtrasCast"
  casted3 = transform_casting(method_call, hctx)
  assert "jnp.float32" in cst.Module(body=[cst.SimpleStatementLine(body=[cst.Expr(value=casted3)])]).code

  sem = SemanticsManager.empty()

  # GhostInspector.hydrate passthrough on existing GhostRef
  gref = GhostRef(name="fn", api_path="pkg.fn", kind="function")
  assert GhostInspector.hydrate(gref) is gref

  # merging._prepare_validated_op & ResolutionEngine._coerce_operation_def branches
  _, stored_m = _prepare_validated_op(
    "OpM",
    {"variants": {"torch": {"api": "torch.m", "dispatch_rules": [], "casts": {"x": "int32"}}, "jax": None}},
    is_internal=False,
  )
  stored_vars = stored_m["variants"]
  assert isinstance(stored_vars, dict)
  assert "torch" in stored_vars
  with pytest.raises(ValidationError):
    _prepare_validated_op("BadM", {"variants": "not_a_mapping"}, is_internal=False)

  coerced_ok = ResolutionEngine._coerce_operation_def(
    "OpR",
    {"variants": {"jax": {"api": "jnp.r", "casts": {"x": "float32"}}, "torch": None}},
  )
  assert coerced_ok is not None
  assert ResolutionEngine._coerce_operation_def("BadR", {"variants": "not_a_mapping"}) is None

  # overlay_monoid ValidationError branch
  spoke_ov = overlay_from_spoke_dict({"mappings": {"BadOp": {"pack_as": "InvalidContainer"}}}, "jax_v0.12.1_map.json")
  assert "BadOp" not in spoke_ov.operations

  # manager.update_definition write_text OSError branch
  with (
    patch("ml_switcheroo.semantics.manager.resolve_semantics_dir", return_value=tmp_path),
    patch.object(Path, "write_text", side_effect=OSError("disk full")),
  ):
    sem.update_definition("WriteFailOp", {"variants": {"torch": {"api": "torch.wf"}}})

  # autogen_ops._write_yaml_update read_text OSError branch
  existing_yaml = tmp_path / "existing_ops.yaml"
  existing_yaml.write_text("- operation: OldOp\n", encoding="utf-8")
  orig_read_text = Path.read_text

  def _fail_first_read(self_path: Path, encoding: str = "utf-8") -> str:
    """Raise `OSError` when reading `existing_ops.yaml`.

    Args:
        self_path: Path being read.
        encoding: Text encoding.

    Returns:
        File contents for other paths.

    Raises:
        OSError: When `self_path == existing_yaml`.
    """
    if self_path == existing_yaml:
      raise OSError("unreadable")
    return orig_read_text(self_path, encoding=encoding)

  with patch.object(Path, "read_text", _fail_first_read):
    _write_yaml_update(existing_yaml, [{"operation": "NewOp", "description": "ok"}])

  # injector_spec._to_json_value & _serialize_args default Tensor stripping
  assert _to_json_value(OpType.CLASS) == "class"
  assert _to_json_value(_TupleEnum.PAIR) == "(1, 2)"
  assert _to_json_value(Path("some/file")) == "some/file"
  serialized_params = StandardsInjector(op_tup)._serialize_args([ParameterDef(name="x")])
  assert serialized_params == [{"name": "x", "is_variadic": False, "kind": "positional_or_keyword"}]


def test_wave04_file_loader_all_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Cover every remaining branch in `ml_switcheroo.semantics.file_loader`.

  Args:
      tmp_path: Pytest temporary directory fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  # 1. _operation_data_to_dict with extras and empty op_key
  op_data = OperationDataModel(operation="ExtraOp", extras={"custom_meta": "yes"})
  dumped = _operation_data_to_dict(op_data, op_key="")
  assert dumped["custom_meta"] == "yes"

  # 2. _restore_variant_meta_from_yaml edge cases
  ops_dir = tmp_path / "ops"
  ops_dir.mkdir()
  monkeypatch.setattr(file_loader_mod, "get_odl_operations_dir", lambda: ops_dir)

  _restore_variant_meta_from_yaml("MissingFile", {"variants": {}})

  (ops_dir / "BrokenMeta.yaml").write_text("inject_defaults: [unclosed\n", encoding="utf-8")
  _restore_variant_meta_from_yaml("BrokenMeta", {"variants": {}})

  (ops_dir / "NonDictVars.yaml").write_text("inject_defaults: false\nvariants: bad\n", encoding="utf-8")
  _restore_variant_meta_from_yaml("NonDictVars", {"variants": {}})

  (ops_dir / "MixedVars.yaml").write_text(
    "operation: MixedVars\nvariants:\n  torch:\n    api: torch.m\n    inject_defaults: false\n  jax: null\n",
    encoding="utf-8",
  )
  target_dumped: dict[str, JsonValue] = {"variants": {"torch": {"api": "torch.m", "other": 1}, "jax": None}}
  _restore_variant_meta_from_yaml("MixedVars", target_dumped)
  torch_dumped = target_dumped["variants"]
  assert isinstance(torch_dumped, dict)
  assert torch_dumped["torch"] == {"api": "torch.m", "other": 1, "inject_defaults": False}

  # 3. _load_bundled_odl_tiers with Err results and __frameworks__ block
  fault = Err(SnapshotNotFoundFault(target="odl"))
  with (
    patch.object(file_loader_mod, "load_all_odl_operations", return_value=fault),
    patch.object(file_loader_mod, "load_odl_pending_standards", return_value=fault),
    patch.object(file_loader_mod, "load_odl_quarantine", return_value=fault),
    patch.object(file_loader_mod, "_build_isa_tier_entries", return_value={}),
  ):
    assert _load_bundled_odl_tiers() == []

  fw_op = OperationDataModel(operation="__frameworks__", extras={"__frameworks__": {"demo": {}}})
  with (
    patch.object(file_loader_mod, "load_all_odl_operations", return_value=Ok({"fw_stub": fw_op})),
    patch.object(file_loader_mod, "load_odl_pending_standards", return_value=fault),
    patch.object(file_loader_mod, "load_odl_quarantine", return_value=fault),
    patch.object(file_loader_mod, "_build_isa_tier_entries", return_value={}),
  ):
    tiers = _load_bundled_odl_tiers()
    assert any(isinstance(d, dict) and "__frameworks__" in d for _, d in tiers)

  # 4. KnowledgeBaseLoader._load_prioritized_spec_file JSON ok + exception branch, _read_yaml_overlay OSError,
  #    and load_reduced_overlay bundled path (cached, uncached, and non-dict cache item)
  sem = SemanticsManager.empty()
  loader = KnowledgeBaseLoader(sem)

  valid_json_spec = tmp_path / "spec.json"
  valid_json_spec.write_text('{"JsonOp": {"description": "ok", "variants": {}}}', encoding="utf-8")
  cache_acc: list[tuple[int, JsonValue]] = []
  loader._load_prioritized_spec_file(30, valid_json_spec, cache_acc)
  assert len(cache_acc) == 1

  with patch.object(loader, "_load_tier_content", side_effect=TypeError("boom")):
    loader._load_prioritized_spec_file(30, valid_json_spec, cache_acc)

  assert KnowledgeBaseLoader._read_yaml_overlay(30, tmp_path / "missing_overlay.yaml") is None

  monkeypatch.setattr(file_loader_mod, "_PARSED_YAML_CACHE", None)
  reduced_uncached = loader.load_reduced_overlay()
  assert len(reduced_uncached.operations) > 0

  monkeypatch.setattr(
    file_loader_mod,
    "_PARSED_YAML_CACHE",
    [(30, "non_dict_skip"), (30, {"CachedOp": {"description": "cached", "variants": {"jax": {"api": "jnp.c"}}}})],
  )
  reduced_cached = loader.load_reduced_overlay()
  assert "CachedOp" in reduced_cached.operations
