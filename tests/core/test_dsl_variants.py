"""Exhaustive unit tests for the closed ``VariantRewrite`` ADT and ``execute_strategy`` dispatch."""

from __future__ import annotations

import types

import libcst as cst
import pytest
from pydantic import JsonValue, ValidationError

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.dsl import (
  ContainerType,
  DirectCallRewrite,
  FrameworkVariant,
  ImportReq,
  InfixOpRewrite,
  InlineLambdaRewrite,
  MacroTemplateRewrite,
  PluginHookRewrite,
  Rule,
  SubgraphMacroRewrite,
  UnsupportedRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  RawVariantFields,
  fold_variant_rewrite_to_fields,
  parse_variant_rewrite,
)
from ml_switcheroo.core.rewriter.calls.strategy import execute_strategy
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.passes.api import ApiTransformer
from ml_switcheroo.semantics.manager import SemanticsManager


def _make_transformer() -> ApiTransformer:
  """Construct an ``ApiTransformer`` test fixture for ``execute_strategy`` checks.

  Returns:
      Configured ``ApiTransformer`` instance.
  """
  sem = SemanticsManager()
  cfg = RuntimeConfig(source_framework="torch", target_framework="jax")
  return ApiTransformer(RewriterContext(sem, cfg))


def test_variant_rewrite_post_init_rejects_empty_required_fields() -> None:
  """Assert all ``VariantRewrite`` dataclasses reject empty mandatory fields at construction."""
  with pytest.raises(ValueError, match="DirectCallRewrite"):
    DirectCallRewrite(api="")

  with pytest.raises(ValueError, match="InfixOpRewrite"):
    InfixOpRewrite(operator="")

  with pytest.raises(ValueError, match="InlineLambdaRewrite"):
    InlineLambdaRewrite(lambda_source="")

  with pytest.raises(ValueError, match="MacroTemplateRewrite"):
    MacroTemplateRewrite(macro_template="")

  with pytest.raises(ValueError, match="PluginHookRewrite"):
    PluginHookRewrite(plugin_name="")

  with pytest.raises(ValueError, match="SubgraphMacroRewrite"):
    SubgraphMacroRewrite(graph_nodes=())


def test_rule_legacy_val_alias_and_passthrough() -> None:
  """Assert ``Rule`` normalizes legacy ``val`` keys and preserves existing ``Rule`` instances."""
  rule = Rule.model_validate({"if_arg": "axis", "val": 1, "use_api": "backend.sum"})
  assert rule.is_val == 1
  same = Rule.model_validate(rule)
  assert same.is_val == 1


def test_framework_variant_legacy_alias_normalization() -> None:
  """Assert ``FrameworkVariant`` normalizes legacy snapshot/overlay alias keys and passes instances through."""
  fv_legacy = FrameworkVariant.model_validate(
    {
      "api": "backend.topk",
      "imports": ["import backend"],
      "output_select": 1,
      "rule": [{"if_arg": "k", "is_val": 1, "use_api": "backend.max"}],
    }
  )
  assert isinstance(fv_legacy.rewrite, DirectCallRewrite)
  assert fv_legacy.rewrite.required_imports == ("import backend",)
  assert fv_legacy.rewrite.output_select == 1
  assert len(fv_legacy.rewrite.dispatch_rules) == 1

  fv_graph = FrameworkVariant.model_validate({"replace_With_graph": [{"id": "n0", "op": "Relu"}]})
  assert isinstance(fv_graph.rewrite, SubgraphMacroRewrite)

  fv_passthrough = FrameworkVariant.model_validate(types.MappingProxyType({"api": "backend.abs"}))
  assert isinstance(fv_passthrough.rewrite, DirectCallRewrite)


def test_parse_and_fold_all_seven_variant_rewrite_arms() -> None:
  """Test parsing and folding all 7 ``VariantRewrite`` sum-type arms with full field coverage."""
  rule = Rule(if_arg="dim", is_val=0, use_api="backend.sum0")
  imp = ImportReq(module="backend.math", alias="bm")

  direct_full = DirectCallRewrite(
    api="backend.ops.conv",
    args={"x": "inputs"},
    arg_values={"mode": {"nearest": "'nearest'"}},
    kwargs_map={"bias": None},
    pack_to_tuple="axes",
    pack_as=ContainerType.LIST,
    layout_map={"x": "NCHW->NHWC"},
    output_select=0,
    output_cast="bm.float32",
    type_cast_map={"x": "float32"},
    dispatch_rules=(rule,),
    required_imports=("import math", imp),
    min_version="1.0",
    max_version="2.0",
    inject_args={"keepdims": True},
    inject_defaults=False,
  )
  fv_direct = FrameworkVariant.from_rewrite(direct_full)
  assert isinstance(fv_direct.rewrite, DirectCallRewrite)
  assert fv_direct.rewrite.api == "backend.ops.conv"
  assert fv_direct.rewrite.pack_as == ContainerType.LIST
  assert fv_direct.rewrite.inject_defaults is False

  direct_minimal = DirectCallRewrite(api="backend.ops.abs")
  assert fold_variant_rewrite_to_fields(direct_minimal) == {"api": "backend.ops.abs"}

  infix_full = InfixOpRewrite(operator="+", args={"a": "lhs"}, required_imports=("import operator", imp))
  fv_infix = FrameworkVariant.from_rewrite(infix_full)
  assert fv_infix.rewrite == infix_full
  assert fold_variant_rewrite_to_fields(InfixOpRewrite(operator="-")) == {
    "transformation_type": "infix",
    "operator": "-",
  }

  lam_full = InlineLambdaRewrite(
    lambda_source="lambda x: x + 1",
    args={"x": "val"},
    required_imports=("import math", imp),
  )
  fv_lam = FrameworkVariant.from_rewrite(lam_full)
  assert fv_lam.rewrite == lam_full
  assert fold_variant_rewrite_to_fields(InlineLambdaRewrite(lambda_source="lambda x: x")) == {
    "transformation_type": "inline_lambda",
    "api": "lambda x: x",
  }

  macro_full = MacroTemplateRewrite(
    macro_template="{x} * 2",
    args={"x": "inp"},
    required_imports=("import math", imp),
  )
  fv_macro = FrameworkVariant.from_rewrite(macro_full)
  assert fv_macro.rewrite == macro_full
  assert fold_variant_rewrite_to_fields(MacroTemplateRewrite(macro_template="{x}")) == {
    "macro_template": "{x}",
  }

  macro_explicit = parse_variant_rewrite(
    RawVariantFields(transformation_type="macro", macro_template="{x} + 1", args={"x": "a"})
  )
  assert isinstance(macro_explicit, MacroTemplateRewrite)
  assert macro_explicit.args == {"x": "a"}

  macro_implicit_with_args = parse_variant_rewrite(RawVariantFields(macro_template="{x} - 1", args={"x": "b"}))
  assert isinstance(macro_implicit_with_args, MacroTemplateRewrite)
  assert macro_implicit_with_args.args == {"x": "b"}

  plugin_full = PluginHookRewrite(
    plugin_name="custom_hook",
    api="backend.ops.hooked",
    args={"x": "inp"},
    plugin_kwargs={"flag": True},
    required_imports=("import math", imp),
  )
  fv_plugin = FrameworkVariant.from_rewrite(plugin_full)
  assert fv_plugin.rewrite == plugin_full
  assert fold_variant_rewrite_to_fields(PluginHookRewrite(plugin_name="minimal_hook")) == {
    "requires_plugin": "minimal_hook",
  }

  subgraph_full = SubgraphMacroRewrite(
    graph_nodes=({"id": "out0", "op": "Add"},),
    output_node="out0",
    required_imports=("import math", imp),
  )
  fv_sub = FrameworkVariant.from_rewrite(subgraph_full)
  assert fv_sub.rewrite == subgraph_full
  subgraph_nameless = parse_variant_rewrite(RawVariantFields(replace_with_graph=[{"op": "Relu"}]))
  assert isinstance(subgraph_nameless, SubgraphMacroRewrite)
  assert subgraph_nameless.output_node is None
  assert fold_variant_rewrite_to_fields(SubgraphMacroRewrite(graph_nodes=({"op": "Relu"},))) == {
    "replace_with_graph": [{"op": "Relu"}],
  }

  unsup_msg = UnsupportedRewrite(missing_message="Not available")
  fv_unsup = FrameworkVariant.from_rewrite(unsup_msg)
  assert fv_unsup.rewrite == unsup_msg
  assert fold_variant_rewrite_to_fields(UnsupportedRewrite()) == {}


@pytest.mark.parametrize(
  ("bad_payload", "expected_substr"),
  [
    ({"transformation_type": "unknown_mode"}, "Unsupported transformation_type"),
    ({"macro_template": "{x}", "replace_with_graph": [{"id": "n0"}]}, "macro_template"),
    ({"requires_plugin": "plug", "replace_with_graph": [{"id": "n0"}]}, "requires_plugin"),
    ({"operator": "+"}, "requires transformation_type='infix'"),
    ({"transformation_type": "infix"}, "'operator' must be set"),
    ({"transformation_type": "infix", "operator": "+", "macro_template": "{x}"}, "Ambiguous infix"),
    ({"transformation_type": "inline_lambda"}, "'api' lambda expression must be set"),
    ({"transformation_type": "inline_lambda", "api": "lambda x: x", "requires_plugin": "p"}, "Ambiguous inline_lambda"),
    ({"transformation_type": "macro"}, "'macro_template' must be set"),
    ({"transformation_type": "macro", "macro_template": "{x}", "requires_plugin": "p"}, "Ambiguous macro"),
    ({"replace_with_graph": []}, "'replace_with_graph' must be non-empty"),
  ],
)
def test_framework_variant_rejects_ambiguous_mixed_modes(
  bad_payload: dict[str, JsonValue],
  expected_substr: str,
) -> None:
  """Assert ``FrameworkVariant`` rejects illegal and mixed-mode variant definitions at load time.

  Args:
      bad_payload: Invalid raw variant configuration dictionary.
      expected_substr: Substring expected inside the raised ``ValidationError``.
  """
  with pytest.raises(ValidationError, match=expected_substr):
    FrameworkVariant.model_validate(bad_payload)


def test_execute_strategy_handles_typed_variant_subgraph_and_invalid_mapping() -> None:
  """Test ``execute_strategy`` with typed ``FrameworkVariant``, ``SubgraphMacroRewrite``, and invalid dicts."""
  tr = _make_transformer()
  call = cst.ensure_type(cst.parse_expression("foo(x)"), cst.Call)

  typed_variant = FrameworkVariant(api="jnp.abs")
  rewritten = execute_strategy(tr, call, call, typed_variant, {"std_args": ["x"]}, "Abs")
  assert cst.Module(body=[cst.SimpleStatementLine(body=[cst.Expr(value=rewritten)])]).code.strip() == "jnp.abs(x)"

  subgraph_variant = FrameworkVariant(replace_with_graph=[{"id": "n0", "op": "Abs"}])
  unchanged_sub = execute_strategy(tr, call, call, subgraph_variant, {"std_args": ["x"]}, "MacroAbs")
  assert unchanged_sub is call
  assert any("Subgraph macro 'MacroAbs'" in err for err in tr.context.current_stmt_errors)

  tr.context.current_stmt_errors.clear()
  unchanged_bad = execute_strategy(
    tr,
    call,
    call,
    {"transformation_type": "infix"},
    {"std_args": ["x"]},
    "BrokenInfix",
  )
  assert unchanged_bad is call
  assert any("Invalid variant configuration for 'BrokenInfix'" in err for err in tr.context.current_stmt_errors)
