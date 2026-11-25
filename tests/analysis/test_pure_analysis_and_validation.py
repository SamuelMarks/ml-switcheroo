"""Unit tests for pure functional static analysis entry points and applicative `Validation` helpers."""

from __future__ import annotations

import textwrap

import libcst as cst
from ml_switcheroo_ir import Invalid, Valid

from ml_switcheroo.analysis.audit import analyze_coverage
from ml_switcheroo.analysis.cfg import ControlFlowGraph, freeze_cfg
from ml_switcheroo.analysis.dependencies import analyze_dependencies
from ml_switcheroo.analysis.dominators import analyze_dominators
from ml_switcheroo.analysis.lifecycle import analyze_lifecycle
from ml_switcheroo.analysis.linter import lint_structure
from ml_switcheroo.analysis.purity import PurityEnv, analyze_purity
from ml_switcheroo.analysis.static_safety import analyze_static_safety
from ml_switcheroo.analysis.symbol_table import analyze_symbol_table
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, ParameterDef
from ml_switcheroo.core.rewriter.calls.guards import validate_strict_guard_args
from ml_switcheroo.core.rewriter.normalization_utils import validate_call_arguments
from ml_switcheroo.ingestion.snapshot_parser import validate_ghost_refs
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.validator import SemanticsValidator
from ml_switcheroo.types import make_framework_key
from scripts.validate_snapshot_grounding import validate_grounding_applicative


def test_pure_analysis_scanners_and_frozen_reports() -> None:
  """Verify pure functional static analysis entry points return immutable reports across all branches."""
  sem = SemanticsManager.empty()

  # 1. analyze_static_safety
  safety_mod = cst.parse_module("y = x[a > 0]")
  safety_diags = analyze_static_safety(safety_mod)
  assert len(safety_diags) == 1

  # 2. analyze_purity (default env=None and explicit PurityEnv)
  impure_mod = cst.parse_module(
    textwrap.dedent(
      """
      def f(x):
        print(x)
        return x
      """
    ).lstrip()
  )
  transformed_default, diags_default = analyze_purity(impure_mod)
  assert isinstance(transformed_default, cst.Module)
  assert len(diags_default) >= 1

  transformed_env, diags_env = analyze_purity(
    impure_mod,
    PurityEnv(semantics=sem, source_framework="torch", symbol_table=None),
  )
  assert isinstance(transformed_env, cst.Module)
  assert len(diags_env) == len(diags_default)

  # 3. lint_structure across targets and explicit forbidden_roots
  polluted_mod = cst.parse_module(
    textwrap.dedent(
      """
      import torch
      import flax
      import praxis
      import tf
      x = torch.ones(1)
      """
    ).lstrip()
  )
  diags_nnx = lint_structure(polluted_mod, make_framework_key("flax_nnx"))
  assert any("torch" in d.message for d in diags_nnx)
  assert not any("'flax'" in d.message for d in diags_nnx)

  diags_pax = lint_structure(polluted_mod, "paxml")
  assert not any("'praxis'" in d.message for d in diags_pax)

  diags_tf = lint_structure(polluted_mod, "tensorflow")
  assert not any("'tf'" in d.message for d in diags_tf)

  diags_jax = lint_structure(polluted_mod, "jax")
  assert len(diags_jax) >= 2

  diags_custom = lint_structure(polluted_mod, "jax", forbidden_roots={"torch"})
  assert all("torch" in d.message for d in diags_custom)

  # 4. analyze_coverage
  cov_mod = cst.parse_module(
    textwrap.dedent(
      """
      import torch
      y = torch.unknown_fn(x)
      """
    ).lstrip()
  )
  cov_report = analyze_coverage(cov_mod, sem, {"torch"})
  assert len(cov_report.findings) == 1
  assert cov_report.findings[0].fqn == "torch.unknown_fn"
  assert cov_report.findings[0].is_supported is False

  # 5. freeze_cfg (empty CFG and populated CFG with loop back-edge) and analyze_dominators
  empty_cfg = ControlFlowGraph()
  frozen_empty = freeze_cfg(empty_cfg)
  assert frozen_empty.entry_block_id is None
  assert frozen_empty.blocks == ()

  built_cfg = ControlFlowGraph()
  b_entry = built_cfg.get_or_create_block("entry")
  b_loop = built_cfg.get_or_create_block("loop")
  b_entry.add_instruction("v_add_f32")
  b_entry.add_successor(b_loop)
  b_loop.add_successor(b_loop)
  frozen_built = freeze_cfg(built_cfg)
  assert frozen_built.entry_block_id == "entry"
  assert len(frozen_built.blocks) == 2

  dom_report = analyze_dominators(built_cfg)
  assert len(dom_report.dominators) == 2
  assert len(dom_report.immediate_dominators) == 2
  assert dom_report.back_edges == (("loop", "loop"),)

  # 6. analyze_dependencies
  dep_mod = cst.parse_module(
    textwrap.dedent(
      """
      import os
      import torch
      import third_party_pkg
      """
    ).lstrip()
  )
  dep_report = analyze_dependencies(dep_mod, sem, "torch")
  assert dep_report.unknown_imports == ("third_party_pkg",)

  # 7. analyze_lifecycle
  life_mod = cst.parse_module(
    textwrap.dedent(
      """
      class Net:
        def __init__(self):
          self.a = 1
        def forward(self, x):
          return self.a + self.missing
      """
    ).lstrip()
  )
  life_report = analyze_lifecycle(life_mod)
  assert len(life_report.records) == 1
  assert life_report.records[0].missing_members == ("missing",)
  assert len(life_report.warnings) == 1

  # 8. analyze_symbol_table and FrozenSymbolTable.get_type
  full_sem = SemanticsManager()
  sym_mod = cst.parse_module(
    textwrap.dedent(
      """
      import torch
      x = torch.abs(a)
      """
    ).lstrip()
  )
  frozen_sym = analyze_symbol_table(sym_mod, full_sem)
  assert len(frozen_sym.bindings) >= 1
  bound_node, expected_type = frozen_sym.bindings[0]
  assert frozen_sym.get_type(bound_node) == expected_type
  cloned_node = cst.Name("torch")
  assert frozen_sym.get_type(cloned_node) is not None
  assert frozen_sym.get_type(cst.Name("never_bound_symbol_xyz")) is None


def test_applicative_validation_accumulators() -> None:
  """Verify applicative `Validation` multi-error accumulation across catalog, snapshots, calls, and guards."""
  # 1. SemanticsValidator.validate_catalog
  valid_cat = SemanticsValidator.validate_catalog(
    {
      "MyAdd": {
        "std_args": ["x", "y"],
        "variants": {"torch": {"api": "torch.add"}},
      }
    }
  )
  assert isinstance(valid_cat, Valid)
  assert "MyAdd" in valid_cat.value

  invalid_cat = SemanticsValidator.validate_catalog(
    {
      "BadOp1": {"op_type": "not_an_op_type", "variants": {}},
      "GoodOp": {"std_args": ["x"], "variants": {}},
      "BadOp2": {"verification_mode": "not_a_mode", "variants": {}},
    }
  )
  assert isinstance(invalid_cat, Invalid)
  assert len(invalid_cat.errors) == 2

  # 2. validate_ghost_refs
  valid_refs = validate_ghost_refs([{"name": "torch.add", "kind": "function"}])
  assert isinstance(valid_refs, Valid)
  assert len(valid_refs.value) == 1

  invalid_refs = validate_ghost_refs(
    [
      {"kind": "function"},
      {"name": "torch.sub", "kind": "function"},
      {"name": "torch.mul"},
    ]
  )
  assert isinstance(invalid_refs, Invalid)
  assert len(invalid_refs.errors) == 2

  # 3. validate_call_arguments
  op_fixed = OperationDef(
    operation="SampleOp",
    std_args=["x", ParameterDef(name="axis", is_variadic=False)],
    variants={},
  )
  valid_call = cst.ensure_type(cst.parse_expression("f(a, axis=1, *extra)"), cst.Call)
  valid_args_res = validate_call_arguments(valid_call.args, op_fixed)
  assert isinstance(valid_args_res, Valid)
  assert len(valid_args_res.value) == 3

  invalid_call = cst.ensure_type(cst.parse_expression("f(a, b, c, axis=1, axis=2, bogus=3)"), cst.Call)
  invalid_args_res = validate_call_arguments(invalid_call.args, op_fixed)
  assert isinstance(invalid_args_res, Invalid)
  assert len(invalid_args_res.errors) == 3

  op_variadic = OperationDef(
    operation="VarOp",
    std_args=[ParameterDef(name="xs", is_variadic=True)],
    variants={},
  )
  var_call = cst.ensure_type(cst.parse_expression("f(a, b, c, custom_kw=1)"), cst.Call)
  assert isinstance(validate_call_arguments(var_call.args, op_variadic), Valid)

  # 4. validate_strict_guard_args
  guarded_op = OperationDef(
    operation="ConvOp",
    std_args=[
      ParameterDef(name="x", rank=2),
      ParameterDef(name="bias", rank=1),
      ParameterDef(name="scale", rank=0),
    ],
    variants={"jax": FrameworkVariant(api="jnp.conv", args={"x": "inputs"})},
  )
  target_variant = guarded_op.variants["jax"]
  assert target_variant is not None

  ok_guard_call = cst.ensure_type(
    cst.parse_expression("f(pos_arg, inputs=[[1, 2], [3, 4]], bias=[], scale=1.5, unguarded=9)"),
    cst.Call,
  )
  ok_guard_res = validate_strict_guard_args(ok_guard_call.args, guarded_op, target_variant)
  assert isinstance(ok_guard_res, Valid)

  dyn_guard_call = cst.ensure_type(
    cst.parse_expression("f(inputs=[dyn_row], bias=dyn_vec)"),
    cst.Call,
  )
  assert isinstance(validate_strict_guard_args(dyn_guard_call.args, guarded_op, target_variant), Valid)

  bad_guard_call = cst.ensure_type(
    cst.parse_expression("f(inputs=[1, 2], bias=[[1, 2]])"),
    cst.Call,
  )
  bad_guard_res = validate_strict_guard_args(bad_guard_call.args, guarded_op, target_variant)
  assert isinstance(bad_guard_res, Invalid)
  assert len(bad_guard_res.errors) == 2

  # 5. validate_grounding_applicative
  clean_grounding = validate_grounding_applicative({"jax": [], "torch": []})
  assert clean_grounding == Valid(("jax", "torch"))

  dirty_grounding = validate_grounding_applicative({"jax": ["missing foo"], "torch": [], "mlx": ["missing bar"]})
  assert isinstance(dirty_grounding, Invalid)
  assert len(dirty_grounding.errors) == 2
