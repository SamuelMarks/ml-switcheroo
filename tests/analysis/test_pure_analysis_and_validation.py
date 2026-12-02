"""Unit tests for pure functional static analysis entry points and applicative `Validation` helpers."""

from __future__ import annotations

import textwrap

import libcst as cst
from ml_switcheroo_ir import Invalid, Ok, Valid

from ml_switcheroo.analysis.audit import CoverageScanner, analyze_coverage, analyze_coverage_result
from ml_switcheroo.analysis.cfg import ControlFlowGraph, freeze_cfg
from ml_switcheroo.analysis.dependencies import analyze_dependencies
from ml_switcheroo.analysis.dominators import analyze_dominators
from ml_switcheroo.analysis.lifecycle import InitializationTracker, analyze_lifecycle
from ml_switcheroo.analysis.linter import StructuralLinter, lint_structure
from ml_switcheroo.analysis.purity import PurityEnv, PurityScanner, analyze_purity
from ml_switcheroo.analysis.static_safety import StaticSafetyCategory, StaticSafetyScanner, analyze_static_safety
from ml_switcheroo.analysis.symbol_table import (
  SymbolTableAnalyzer,
  analyze_symbol_table,
  analyze_symbol_table_result,
)
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, ParameterDef
from ml_switcheroo.core.rewriter.calls.guards import validate_strict_guard_args
from ml_switcheroo.core.rewriter.normalization_utils import validate_call_arguments
from ml_switcheroo.exceptions import SnapshotGroundingError, SyntaxParseError
from ml_switcheroo.ingestion.snapshot_parser import validate_ghost_refs
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.validator import SemanticsValidator
from ml_switcheroo.types import parse_framework_id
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
  flax_fw = parse_framework_id("flax_nnx")
  assert isinstance(flax_fw, Ok)
  diags_nnx = lint_structure(polluted_mod, flax_fw.value)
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


def test_analysis_edge_branches_full_coverage() -> None:
  """Verify all remaining edge branches across `analysis/` reach 100% standalone coverage."""
  import pytest

  # 1. InitializationTracker.diagnostics property
  tracker = InitializationTracker()
  cst.parse_module(
    textwrap.dedent(
      """
      class Layer:
        def __init__(self):
          self.w = 1
        def forward(self, x):
          return self.w + self.b
      """
    ).lstrip()
  ).visit(tracker)
  assert len(tracker.diagnostics) == 1
  assert tracker.diagnostics[0].missing_members == ("b",)

  # 2. PurityScanner.emitted_diagnostics property
  purity_scanner = PurityScanner()
  cst.parse_module("print(1)\n").visit(purity_scanner)
  assert len(purity_scanner.emitted_diagnostics) == 1

  # 3. StructuralLinter branches (str, parse error, wildcard, aliases, attributes, keras target)
  linter = StructuralLinter({"torch", "flax"})
  assert linter.check("def broken(:\n") != []
  assert any("Linter Parse Error" in msg for msg in linter.violations)

  rich_code = textwrap.dedent(
    """
    import numpy as np
    import torch as t
    import torch.nn as nn
    from . import local_mod
    from os import path
    from torch import *
    from flax.linen import Dense as FDense, Conv
    a = t
    b = t.abs(x)
    c = torch
    d = torch.ones(2)
    e = FDense(4)
    f = other.attr
    g = (1).bit_length
    """
  ).lstrip()
  rich_errs = linter.check(rich_code)
  assert any("Forbidden Wildcard Import" in e for e in rich_errs)
  assert any("Alias 't'" in e for e in rich_errs)
  assert any("Direct access 'torch'" in e for e in rich_errs)
  assert any("Direct root 'torch.ones'" in e for e in rich_errs)
  assert linter._get_root_name(cst.Integer("1")) == ""
  assert linter._get_full_name_from_node(cst.Integer("1")) == ""

  keras_diags = lint_structure(cst.parse_module("import keras\nimport tf\n"), "keras")
  assert any("'tf'" in d.message for d in keras_diags)
  assert not any("'keras'" in d.message for d in keras_diags)

  # 4. StaticSafetyScanner full branch coverage
  safety_code = textwrap.dedent(
    """
    y1 = x[1:3]
    y2 = x[0]
    y3 = x[a > 0]
    if plain_fn(x) and obj.other_method():
      pass
    if x.item() > 0:
      pass
    while 0 < n:
      n -= 1
    while i < 10:
      i += 1
    while cond_tensor:
      break
    torch.autograd.grad(loss, x)
    autograd.backward(loss)
    loss.backward()
    model.forward(x)
    plain_call(x)
    """
  ).lstrip()
  scanned = StaticSafetyScanner.scan(safety_code)
  scanned_mod = StaticSafetyScanner.scan(cst.parse_module(safety_code))
  assert scanned == scanned_mod
  categories = {d.category for d in scanned}
  assert categories == {
    StaticSafetyCategory.DYNAMIC_SHAPE,
    StaticSafetyCategory.VALUE_DEPENDENT_CONTROL_FLOW,
    StaticSafetyCategory.DATA_DEPENDENT_LOOP,
    StaticSafetyCategory.DYNAMIC_AUTOGRAD,
  }

  # 5. SymbolTableAnalyzer unbalanced root leave_ClassDef / leave_FunctionDef faults (boundary & pure)
  from unittest.mock import patch

  sym_analyzer = SymbolTableAnalyzer(SemanticsManager.empty())
  fn_node = cst.ensure_type(cst.parse_statement("def f():\n  pass\n"), cst.FunctionDef)
  cls_node = cst.ensure_type(cst.parse_statement("class C:\n  pass\n"), cst.ClassDef)
  with pytest.raises(SyntaxParseError):
    sym_analyzer.leave_ClassDef(cls_node)
  with pytest.raises(SyntaxParseError):
    sym_analyzer.leave_FunctionDef(fn_node)

  pure_sym_analyzer = SymbolTableAnalyzer(SemanticsManager.empty(), raise_on_fault=False)
  pure_sym_analyzer.leave_ClassDef(cls_node)
  assert pure_sym_analyzer._fault is not None
  pure_sym_analyzer.leave_FunctionDef(fn_node)

  def _inject_unbalanced_leave(self: SymbolTableAnalyzer, _node: cst.Pass) -> None:
    """Trigger unbalanced root leave_FunctionDef during `analyze_symbol_table_result`.

    Args:
        self: Active `SymbolTableAnalyzer` instance.
        _node: Visited `Pass` statement node.
    """
    self.leave_FunctionDef(fn_node)

  with patch.object(SymbolTableAnalyzer, "visit_Pass", _inject_unbalanced_leave):
    err_sym_res = analyze_symbol_table_result(cst.parse_module("pass\n"), SemanticsManager.empty())
  assert not isinstance(err_sym_res, Ok)

  # 6. CoverageScanner boundary & pure multi-fault branches
  bad_sem = SemanticsManager.empty()
  bad_sem.data["BadOp"] = {"variants": ["not_a_dict"]}
  bad_sem._reverse_index["torch.bad"] = ("BadOp", bad_sem.data["BadOp"])
  bad_cov_mod = cst.parse_module("import torch\nx = torch.bad()\ny = torch.bad()\n")
  cov_err_res = analyze_coverage_result(bad_cov_mod, bad_sem, {"torch"})
  assert not isinstance(cov_err_res, Ok)
  with pytest.raises(SnapshotGroundingError):
    analyze_coverage(bad_cov_mod, bad_sem, {"torch"})
  with pytest.raises(SnapshotGroundingError):
    bad_cov_mod.visit(CoverageScanner(bad_sem, {"torch"}))
  cov_pure = CoverageScanner(bad_sem, {"torch"}, raise_on_fault=False)
  bad_cov_mod.visit(cov_pure)
  assert cov_pure._fault is not None
