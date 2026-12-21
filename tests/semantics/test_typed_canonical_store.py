"""Unit tests for Phase 3.1 canonical typed stores in ``SemanticsManager`` and direct variant dispatch."""

from __future__ import annotations

import typing

import libcst as cst
import pytest
from ml_switcheroo_ir import Ok
from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.analysis.symbol_table import SymbolTable
from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.dsl import FrameworkVariant, ImportReq, OperationDef, ParameterDef
from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.core.rewriter.calls.guards import apply_strict_guards
from ml_switcheroo.core.rewriter.calls.strategy import execute_strategy
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.passes.api import ApiTransformer
from ml_switcheroo.core.rewriter.passes.api_attr_mixin import AttributeRewriteHandler
from ml_switcheroo.core.rewriter.passes.api_call_mixin import CallRewriteHandler
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.arguments import ArgumentPacker, ArgumentUnpacker
from ml_switcheroo.semantics.casting import TypeCaster
from ml_switcheroo.semantics.index_builder import IndexBuilder
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.schema import FrameworkAlias, FrameworkTraits, StructuralTraits
from ml_switcheroo.types import parse_abstract_op_id, parse_framework_id


class _BareSemantics(SemanticsManager):
  """Minimal ``SemanticsManager`` test double omitting ``super().__init__`` so ``operations`` is absent."""

  def __init__(self) -> None:
    """Initialize bare ``data``, ``_key_origins``, and ``framework_configs`` without canonical ``operations``."""
    self.data = {}
    self._key_origins = {"NeuralStub": SemanticTier.NEURAL.value}
    self.framework_configs = {}

  @override
  def get_definition(self, api_name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Return raw definition for ``torch.stub`` or ``torch.invalid_raw``, else ``None``.

    Args:
        api_name: Lookup API path.

    Returns:
        Tuple ``(abstract_id, details)`` or ``None``.
    """
    if api_name == "torch.stub":
      return ("NeuralStub", {"std_args": ["x"], "variants": {"jax": {"api": "jnp.stub"}}})
    if api_name == "torch.invalid_raw":
      return ("NeuralStub", {"std_args": "not_a_list"})
    return None


class _UnsyncedSubclassSemantics(SemanticsManager):
  """``SemanticsManager`` subclass without ``_synced_data_ids`` / ``_synced_rev_ids`` attributes."""

  def __init__(self) -> None:
    """Initialize ``data``, ``_reverse_index``, and ``framework_configs`` without ``_synced_*`` tracking."""
    self.data = {"SubOp": {"variants": {"torch": {"api": "torch.sub_op"}}}}
    self._reverse_index = {"torch.sub_rev": ("SubRev", {"variants": {"torch": {"api": "torch.sub_rev"}}})}
    self.framework_configs = {}


def _build_dotted_cst(name_str: str) -> cst.Name | cst.Attribute:
  """Build a ``cst.Name`` or ``cst.Attribute`` chain from ``name_str``.

  Args:
      name_str: Dotted identifier path.

  Returns:
      Constructed ``cst.Name`` or ``cst.Attribute``.
  """
  parts = name_str.split(".")
  cur: cst.Name | cst.Attribute = cst.Name(parts[0])
  for part in parts[1:]:
    cur = cst.Attribute(value=cur, attr=cst.Name(part))
  return cur


def test_semantics_manager_typed_catalogs_and_projections() -> None:
  """Verify read-only typed catalog views and on-demand dictionary projections on ``SemanticsManager``."""
  mgr = SemanticsManager.empty()
  op_typed = OperationDef(
    operation="TypedAdd",
    std_args=[ParameterDef(name="x"), "y"],
    variants={
      "torch": FrameworkVariant(api="torch.typed_add"),
      "jax": FrameworkVariant(api="jnp.typed_add"),
    },
  )
  mgr.operations["TypedAdd"] = op_typed
  mgr.operations["BothStores"] = OperationDef(operation="BothStores", variants={})
  mgr.data["BothStores"] = {"operation": "BothStores", "variants": {}}
  mgr.data["AlreadyInData"] = {"std_args": ["x"], "variants": {}}

  mgr.framework_traits["torch"] = FrameworkTraits(
    alias=FrameworkAlias(module="torch", name="th"),
    traits=StructuralTraits(module_base="torch.nn.Module"),
  )
  mgr.framework_traits["sub_fw"] = FrameworkTraits(
    extends="torch",
    alias=FrameworkAlias(module="sub_fw.core", name="sf"),
  )

  mgr.operations["   "] = op_typed
  mgr.framework_traits["bad fw!"] = FrameworkTraits()

  ops_view = mgr.operations_catalog
  typed_add_id = parse_abstract_op_id("TypedAdd")
  assert isinstance(typed_add_id, Ok)
  assert ops_view[typed_add_id.value] is op_typed

  traits_view = mgr.traits_catalog
  torch_fw_id = parse_framework_id("torch")
  assert isinstance(torch_fw_id, Ok)
  assert traits_view[torch_fw_id.value].alias == FrameworkAlias(module="torch", name="th")

  proj = mgr.data_projection
  assert "TypedAdd" in proj
  assert "BothStores" in proj
  assert "AlreadyInData" in proj

  assert mgr._resolve_inheritance("sub_fw") == "torch"

  aliases = mgr.get_framework_aliases()
  assert aliases["torch"] == ("torch", "th")
  assert aliases["sub_fw"] == ("sub_fw.core", "sf")

  cfg = mgr.get_framework_config("torch")
  assert cfg["alias"] == {"module": "torch", "name": "th"}
  assert mgr.get_framework_config("missing_fw") == {}

  dumped = mgr.get_definition_by_id("TypedAdd")
  assert dumped is not None
  assert dumped["operation"] == "TypedAdd"
  assert mgr.get_definition_by_id("MissingOp") is None

  mgr.operations["TypedMul"] = OperationDef(
    operation="TypedMul",
    variants={"torch": FrameworkVariant(api="torch.typed_mul")},
  )
  mgr._synced_data_ids["SyncedDeleted"] = 12345
  mgr.operations["SyncedDeleted"] = OperationDef(operation="SyncedDeleted", variants={})
  known = mgr.get_known_apis()
  assert "TypedMul" in known
  assert "SyncedDeleted" not in known


def test_resolution_and_index_builder_typed_sync_and_projections() -> None:
  """Verify ``IndexBuilder`` and ``ResolutionEngine`` canonical indexing, cache invalidation, and projections."""
  mgr = SemanticsManager.empty()
  mgr.operations["OnlyTyped"] = OperationDef(
    operation="OnlyTyped",
    variants={
      "torch": FrameworkVariant(api="torch.only_typed"),
      "jax": FrameworkVariant(api="jnp.only_typed"),
      "unmapped": FrameworkVariant(),
    },
  )

  proj_var = mgr.resolve_variant("OnlyTyped", "jax")
  assert proj_var is not None
  assert proj_var["api"] == "jnp.only_typed"
  assert mgr.resolve_variant("OnlyTyped", "missing_target") is None

  proj_def = mgr.get_definition("OnlyTyped")
  assert proj_def is not None
  assert proj_def[0] == "OnlyTyped"

  mgr.operations["OnlyTyped2"] = OperationDef(
    operation="OnlyTyped2",
    variants={"torch": FrameworkVariant(api="torch.only_typed2")},
  )
  mgr.data["BadRawSchema"] = {"std_args": "invalid", "variants": {"torch": {"api": "torch.bad_raw"}}}
  mgr.data["BadRawHigh"] = {
    "std_args": "invalid",
    "variants": {"torch": {"api": "torch.bad_raw"}, "jax": {"api": "jnp.bad_raw"}},
  }
  mgr.data["BadRawLow"] = {
    "std_args": "invalid",
    "variants": {"torch": {"api": "torch.bad_raw"}},
  }
  IndexBuilder.build_index(mgr)
  assert "OnlyTyped2" in mgr.data
  assert mgr._reverse_index["torch.bad_raw"][0] == "BadRawHigh"

  assert mgr.get_variant("OnlyTyped2", "torch") is not None
  mgr.data["OnlyTyped2"] = {"variants": {"torch": {"api": "torch.mutated_typed2"}}}
  mutated_op = mgr.get_operation("OnlyTyped2")
  assert mutated_op is not None
  assert mutated_op.variants["torch"] is not None
  assert mutated_op.variants["torch"].api == "torch.mutated_typed2"

  assert mgr.get_variant("OnlyTyped2", "torch") is not None
  mgr.data["OnlyTyped2"] = {"std_args": "not_a_list"}
  assert mgr.get_operation("OnlyTyped2") is None

  mgr.data["FreshBad"] = {"std_args": "not_a_list"}
  assert mgr.get_operation("FreshBad") is None

  mgr.operations["SyncedDel"] = OperationDef(
    operation="SyncedDel",
    variants={"torch": FrameworkVariant(api="torch.synced_del")},
  )
  mgr.data["SyncedDel"] = {"variants": {"torch": {"api": "torch.synced_del"}}}
  mgr._synced_data_ids["SyncedDel"] = id(mgr.data["SyncedDel"])
  mgr._typed_variant_cache[("SyncedDel", "torch")] = FrameworkVariant(api="torch.synced_del")
  del mgr.data["SyncedDel"]
  assert mgr.get_operation("SyncedDel") is None
  assert ("SyncedDel", "torch") not in mgr._typed_variant_cache

  new_rev_dict: dict[str, JsonValue] = {"variants": {"torch": {"api": "torch.rev_mut"}}}
  mgr.data["OnlyTyped"] = new_rev_dict
  mgr._typed_variant_cache[("OnlyTyped", "jax")] = FrameworkVariant(api="jnp.only_typed")
  mgr._reverse_index["torch.only_typed"] = ("OnlyTyped", new_rev_dict)
  rev_hit = mgr.resolve_operation("torch.only_typed")
  assert rev_hit is not None
  assert rev_hit[0] == "OnlyTyped"
  assert ("OnlyTyped", "jax") not in mgr._typed_variant_cache

  other_rev_dict: dict[str, JsonValue] = {"variants": {"torch": {"api": "torch.other_rev"}}}
  mgr._reverse_index["torch.only_typed"] = ("OnlyTyped", other_rev_dict)
  assert mgr.resolve_operation("torch.only_typed") is not None

  del mgr._reverse_index["torch.only_typed"]
  assert mgr.resolve_operation("torch.only_typed") is None

  sub_mgr = _UnsyncedSubclassSemantics()
  assert sub_mgr.get_operation("SubOp") is not None
  assert sub_mgr.resolve_operation("torch.sub_rev") is not None


def test_argument_packer_unpacker_and_type_caster_typed_models() -> None:
  """Verify ``ArgumentPacker``, ``ArgumentUnpacker``, and ``TypeCaster`` over ``OperationDef`` and ``FrameworkVariant``."""
  op = OperationDef(
    operation="Permute",
    return_type="float32",
    std_args=[ParameterDef(name="x"), ParameterDef(name="dims", is_variadic=True), "keep"],
    variants={
      "torch": FrameworkVariant(
        api="torch.permute",
        args={"x": "input", "dims": "dims", "drop": None},
        pack_to_tuple="dims",
      ),
      "jax": FrameworkVariant(
        api="jnp.transpose",
        args={"x": "a", "dims": "axes"},
        type_cast_map={"x": "jnp.bfloat16"},
        output_cast="jnp.float16",
      ),
      "bare": FrameworkVariant(api="bare.permute"),
    },
  )

  packer = ArgumentPacker()
  jax_var = op.variants["jax"]
  torch_var = op.variants["torch"]
  bare_var = op.variants["bare"]
  assert jax_var is not None
  assert torch_var is not None
  assert bare_var is not None

  assert packer.pack({"x": 1}, bare_var) == {}
  packed_direct = packer.pack({"input": "t", "dims": 1}, torch_var)
  assert packed_direct == {"x": "t", "dims": (1,)}

  packed_op = packer.pack_operation({"input": "t", "keep": True, "ignored": 9}, op, "torch")
  assert packed_op == {"x": "t", "keep": True}

  packed_missing_fw = packer.pack_operation({"x": "t", "keep": False, "extra": 0}, op, "unknown_fw")
  assert packed_missing_fw == {"x": "t", "keep": False}

  unpacker = ArgumentUnpacker()
  unpacked_jax = unpacker.unpack_operation({"x": "t", "dims": (1, 0)}, op, "jax")
  assert unpacked_jax == {"a": "t", "axes": (1, 0)}

  unpacked_pack = unpacker.unpack({"x": "t", "dims": (1, 0)}, torch_var)
  assert unpacked_pack == {"input": "t", "dims": (1, 0)}

  assert unpacker.unpack_operation({"x": "t"}, op, "bare") == {"x": "t"}
  assert unpacker.unpack_operation({"x": "t"}, op, "unknown_fw") == {"x": "t"}

  caster = TypeCaster()
  assert caster.cast_for_variant("torch.float32", "torch", "jax", jax_var, op, arg_name="x") == "jnp.bfloat16"
  assert caster.cast_for_variant("torch.float32", "torch", "jax", jax_var, op, arg_name="other") == "jnp.float16"

  no_cast_var = FrameworkVariant(api="custom.op")
  assert caster.cast_for_variant("custom_dtype", "custom", "other", no_cast_var, op) == "float32"
  assert caster.cast_for_variant("torch.float32", "torch", "jax", None, op) == "jnp.float32"


def test_typed_rewriter_guards_and_imports() -> None:
  """Verify typed ``OperationDef`` and ``FrameworkVariant`` branches in strict guards, strategy, and import helpers."""
  sem = SemanticsManager.empty()
  op_guard = OperationDef(
    operation="GuardOp",
    std_args=[ParameterDef(name="x", rank=2), "unranked"],
    variants={
      "torch": FrameworkVariant(api="torch.guard_op"),
      "jax": FrameworkVariant(
        api="jnp.guard_op",
        args={"x": "arr"},
        required_imports=[
          "import math",
          "functools",
          ImportReq(module="jax.numpy", alias="jnp"),
          ImportReq(module="jax"),
        ],
      ),
    },
  )
  sem.operations["GuardOp"] = op_guard
  IndexBuilder.build_index(sem)

  cfg = RuntimeConfig(source_framework="torch", target_framework="jax", strict_mode=True)
  rw_ctx = RewriterContext(semantics=sem, config=cfg, symbol_table=SymbolTable())
  transformer = ApiTransformer(rw_ctx)

  jax_var = op_guard.variants["jax"]
  assert jax_var is not None
  guarded_args = apply_strict_guards(
    transformer,
    [cst.Arg(keyword=cst.Name("arr"), value=cst.Name("tensor_x"))],
    op_guard,
    jax_var,
  )
  assert len(guarded_args) == 1

  empty_imp_var = FrameworkVariant(api="jnp.guard_op", required_imports=["   ", "from os import path"])
  transformer._inject_typed_variant_imports(jax_var)
  transformer._inject_typed_variant_imports(empty_imp_var)

  captured_imports: list[typing.Mapping[str, RuntimeTensorOrValue]] = []

  class _LegacyImportHost:
    """Minimal strategy host implementing ``ImportMutationHost`` without ``TypedImportMutationHost``.

    Attributes:
        source_framework: Source framework identifier.
        target_framework: Target framework identifier.
        strict_mode: Strict validation flag.
        semantics: Active ``SemanticsManager``.
        ctx: Active ``HookContext``.
    """

    source_framework: str = "torch"
    target_framework: str = "jax"
    strict_mode: bool = False
    semantics: SemanticsManager = sem
    ctx: HookContext = rw_ctx.hook_context

    def _handle_variant_imports(self, variant: typing.Mapping[str, RuntimeTensorOrValue]) -> None:
      """Record serialized variant mapping passed to legacy import injector.

      Args:
          variant: Serialized variant mapping dictionary.
      """
      captured_imports.append(variant)

    def _is_module_alias(self, _node: cst.CSTNode) -> bool:
      """Return ``False`` for all candidate nodes.

      Args:
          _node: Candidate CST node.

      Returns:
          Always ``False``.
      """
      return False

    def _create_name_node(self, api_str: str) -> cst.BaseExpression:
      """Construct a ``cst.Name`` node for ``api_str``.

      Args:
          api_str: Target API name.

      Returns:
          Parsed CST expression.
      """
      return cst.parse_expression(api_str)

    def _create_dotted_name(self, name_str: str) -> cst.Name | cst.Attribute:
      """Construct a dotted ``cst.Name`` or ``cst.Attribute`` node.

      Args:
          name_str: Dotted name string.

      Returns:
          Constructed CST expression.
      """
      return _build_dotted_cst(name_str)

    def _report_failure(self, _msg: str) -> None:
      """No-op failure reporter.

      Args:
          _msg: Diagnostic message.
      """

  call_expr = cst.Call(func=cst.Name("f"), args=[cst.Arg(value=cst.Name("a"))])
  execute_strategy(_LegacyImportHost(), call_expr, call_expr, jax_var, op_guard, "GuardOp")
  assert len(captured_imports) == 1


def test_typed_attribute_rewrite_handler_branches() -> None:
  """Verify ``AttributeRewriteHandler`` typed lookup and bare-semantics fallback branches."""
  cfg = RuntimeConfig(source_framework="torch", target_framework="jax", strict_mode=True)
  bare_sem = _BareSemantics()
  assert bare_sem.get_known_apis() == {}

  rw_ctx = RewriterContext(semantics=bare_sem, config=cfg, symbol_table=SymbolTable())
  captured_imports: list[typing.Mapping[str, RuntimeTensorOrValue]] = []

  class _TypedAttrHostWithoutTypedImports:
    """Attribute host implementing ``TypedMappingLookupHost`` without ``TypedImportMutationHost``.

    Attributes:
        source_framework: Source framework identifier.
        target_framework: Target framework identifier.
        strict_mode: Strict validation flag.
        semantics: Bare ``SemanticsManager`` stub.
        context: Active ``RewriterContext``.
        source_traits: Source ``StructuralTraits``.
    """

    source_framework: str = "torch"
    target_framework: str = "jax"
    strict_mode: bool = False
    semantics: SemanticsManager = bare_sem
    context: RewriterContext = rw_ctx
    source_traits: StructuralTraits = StructuralTraits()

    def _get_mapping(self, name: str, silent: bool = False) -> dict[str, JsonValue] | None:
      """Bound method stub satisfying ``types.MethodType`` check.

      Args:
          name: API name.
          silent: Quiet flag.

      Returns:
          Raw mapping or ``None``.
      """
      _ = silent
      return {"api": "jnp.stub"} if name == "torch.stub" else None

    def _resolve_typed_mapping(
      self,
      name: str,
      silent: bool = False,
    ) -> tuple[str, OperationDef, FrameworkVariant] | None:
      """Return typed constant/macro/unsupported variants for attribute rewrite tests.

      Args:
          name: Qualified attribute name.
          silent: Quiet flag.

      Returns:
          Typed resolution triple or ``None``.
      """
      _ = silent
      variants_map = {
        "torch.pi": ("Pi", FrameworkVariant(api="jnp.pi")),
        "torch.good_macro": ("GoodMacro", FrameworkVariant(macro_template="1 + 1")),
        "torch.bad_macro": ("BadMacro", FrameworkVariant(macro_template="1 +")),
        "torch.unsup_const": ("UnsupConst", FrameworkVariant.model_validate({"missing_message": "nope"})),
      }
      hit = variants_map.get(name)
      return (hit[0], OperationDef(operation=hit[0], variants={}), hit[1]) if hit is not None else None

    def _get_qualified_name(self, node: cst.CSTNode) -> str | None:
      """Resolve simple ``torch.<attr>`` names.

      Args:
          node: CST node.

      Returns:
          Dotted string or ``None``.
      """
      if isinstance(node, cst.Attribute) and isinstance(node.value, cst.Name):
        return f"{node.value.value}.{node.attr.value}"
      if isinstance(node, cst.Name):
        return node.value
      return None

    def _handle_variant_imports(self, variant: typing.Mapping[str, RuntimeTensorOrValue]) -> None:
      """Record legacy variant imports.

      Args:
          variant: Serialized variant dict.
      """
      captured_imports.append(variant)

    def _create_dotted_name(self, name_str: str) -> cst.Name | cst.Attribute:
      """Build dotted ``cst.Name`` or ``cst.Attribute`` expression for ``name_str``.

      Args:
          name_str: Dotted name string.

      Returns:
          Constructed ``cst.Name`` or ``cst.Attribute``.
      """
      return _build_dotted_cst(name_str)

    def _mark_stateful(self, var_name: str) -> None:
      """No-op stateful marker.

      Args:
          var_name: Variable name.
      """
      _ = var_name

  attr_handler = AttributeRewriteHandler(_TypedAttrHostWithoutTypedImports())

  for fn_attr in ("unknown_op", "stub", "invalid_raw"):
    assign_stmt = cst.Assign(
      targets=[cst.AssignTarget(target=cst.Name("layer"))],
      value=cst.Call(func=cst.Attribute(value=cst.Name("torch"), attr=cst.Name(fn_attr))),
    )
    attr_handler.rewrite_assign(assign_stmt, assign_stmt)

  for attr_name, expected in (
    ("pi", "jnp.pi"),
    ("good_macro", "1 + 1"),
    ("bad_macro", "torch.bad_macro"),
    ("unsup_const", "torch.unsup_const"),
    ("miss", "torch.miss"),
  ):
    attr_node = cst.Attribute(value=cst.Name("torch"), attr=cst.Name(attr_name))
    assert cst.Module([]).code_for_node(attr_handler.rewrite_attribute(attr_node, attr_node)) == expected
  assert len(captured_imports) == 1


def test_patched_call_and_attribute_fallback_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify ``CallRewriteHandler`` and ``AttributeRewriteHandler`` fallbacks when ``_get_mapping`` is patched.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  cfg = RuntimeConfig(source_framework="torch", target_framework="jax", strict_mode=True)
  bare_sem = _BareSemantics()
  rw_ctx = RewriterContext(semantics=bare_sem, config=cfg, symbol_table=SymbolTable())
  transformer_patched = ApiTransformer(rw_ctx)

  def _patched_map(name: str, silent: bool = False) -> dict[str, JsonValue] | None:
    """Return mock mapping for ``torch.stub``, ``torch.invalid_raw``, ``torch.missing_def``, and ``torch.non_macro``.

    Args:
        name: API lookup string.
        silent: Quiet flag.

    Returns:
        Mapping dict or ``None``.
    """
    _ = silent
    if name in ("torch.stub", "torch.invalid_raw", "torch.missing_def"):
      return {"api": "jnp.stub"}
    if name == "torch.non_macro":
      return {"missing_message": "unmapped"}
    return None

  monkeypatch.setattr(transformer_patched, "_get_mapping", _patched_map)
  call_handler = CallRewriteHandler(transformer_patched)
  stub_call = cst.Call(func=cst.Attribute(value=cst.Name("torch"), attr=cst.Name("stub")))
  _, hit_stub = call_handler._resolve_call_target(stub_call, "torch.stub")
  assert hit_stub is not None
  raw_call = cst.Call(func=cst.Attribute(value=cst.Name("torch"), attr=cst.Name("invalid_raw")))
  _, hit_raw = call_handler._resolve_call_target(raw_call, "torch.invalid_raw")
  assert hit_raw is not None
  miss_def_call = cst.Call(func=cst.Attribute(value=cst.Name("torch"), attr=cst.Name("missing_def")))
  _, miss_stub = call_handler._resolve_call_target(miss_def_call, "torch.missing_def")
  assert miss_stub is None

  attr_handler = AttributeRewriteHandler(transformer_patched)
  non_macro = cst.Attribute(value=cst.Name("torch"), attr=cst.Name("non_macro"))
  assert attr_handler.rewrite_attribute(non_macro, non_macro) is non_macro
