"""Regression tests for lexical `Reader.local` scoping across nested `nn.Module` classes and closures."""

from __future__ import annotations

import dataclasses

import libcst as cst

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.diagnostics import DiagnosticSeverity
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.passes.auxiliary import AuxiliaryPass
from ml_switcheroo.core.rewriter.passes.mutation import FunctionalMutationPass
from ml_switcheroo.core.rewriter.passes.runtime_annotations import RuntimeAnnotationPass
from ml_switcheroo.core.rewriter.passes.structure import StructuralTransformer
from ml_switcheroo.core.runtime_models import NodeRuntimeTelemetry, RuntimeTraceReport
from ml_switcheroo.semantics.manager import SemanticsManager


def test_nested_non_module_and_module_classes_inside_nn_module() -> None:
  """Verify nested `class Config:` and `class SubBlock(nn.Module):` never clobber outer `OuterNet(nn.Module)`."""
  code = """
import torch
import torch.nn as nn

class OuterNet(nn.Module):
    class Config:
        dim: int = 8
        def forward(self, x):
            return x

    class SubBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub_fc = nn.Linear(8, 8)

        def forward(self, x):
            return self.sub_fc(x)

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def __init__(val):
            return val
        y = __init__(x)
        return self.fc(y)
"""
  cfg = RuntimeConfig(source_framework="torch", target_framework="flax_nnx")
  res = ASTEngine(config=cfg).run(code)
  assert res.success is True
  # OuterNet and SubBlock both become nnx.Module, while Config stays a plain class!
  assert "class OuterNet(nnx.Module):" in res.code
  assert "class SubBlock(nnx.Module):" in res.code
  assert "class Config:" in res.code
  # OuterNet.forward becomes __call__, while Config.forward stays forward!
  assert "def __call__(self, x:" in res.code
  assert "def forward(self, x):" in res.code


def test_nested_functions_in_mutation_and_runtime_annotation_passes() -> None:
  """Verify nested helper functions do not clobber outer RNG or `_in_forward` lexical state."""
  sem = SemanticsManager()
  jax_cfg = RuntimeConfig(
    source_framework="torch",
    target_framework="jax",
    inject_runtime_annotations=True,
  )
  ctx = RewriterContext(semantics=sem, config=jax_cfg)

  # 1. FunctionalMutationPass: nested pure helper inside stochastic outer function
  mut_code = """
def sample_outer(x):
    y = torch.randn(4)
    def pure_inner(z):
        return z + 1
    return pure_inner(y) + x
"""
  mut_mod = FunctionalMutationPass().transform(cst.parse_module(mut_code), ctx)
  assert "PRNGKey(0)" in mut_mod.code

  # 2. RuntimeAnnotationPass: nested __init__-named closure inside forward does not disable _in_forward
  trace = RuntimeTraceReport(
    executed=True,
    node_telemetry={
      "n0": NodeRuntimeTelemetry(
        node_id="n0",
        var_name="out",
        op_type="add",
        output_shape=[2, 4],
        dtype="float32",
      )
    },
  )
  ann_ctx = RewriterContext(semantics=sem, config=jax_cfg, runtime_trace=trace)
  ann_code = """
def forward(x):
    def __init__():
        return 1
    out = x + __init__()
    return out
"""
  ann_mod = RuntimeAnnotationPass().transform(cst.parse_module(ann_code), ann_ctx)
  assert "[2, 4]" in ann_mod.code or "(2, 4)" in ann_mod.code

  # 3. AuxiliaryPass class lexical push/pop
  aux_mod = AuxiliaryPass().transform(
    cst.parse_module("""class Helper:
    x = 1
"""),
    ctx,
  )
  assert "class Helper:" in aux_mod.code


def test_rewriter_context_lexical_and_writer_api_edges() -> None:
  """Verify `RewriterContext` root lexical/statement pops, setters, and `DiagnosticLog` writer API."""
  sem = SemanticsManager()
  ctx = RewriterContext(semantics=sem)

  # Root pop_lexical_env preserves root frame
  root_env = ctx.pop_lexical_env()
  assert root_env.in_module_class is False
  assert ctx.enclosing_class_name is None

  # Push/pop lexical env
  ctx_scoped = RewriterContext(semantics=sem)
  pushed = ctx_scoped.push_lexical_env(
    lambda e: dataclasses.replace(e, in_module_class=True, enclosing_class_name="MyNet")
  )
  assert pushed.in_module_class is True
  assert ctx_scoped.enclosing_class_name == "MyNet"
  ctx_scoped.in_module_class = False
  assert ctx_scoped.lexical_env.in_module_class is False
  ctx_scoped.pop_lexical_env()

  # Root leave_statement_scope and setters
  ctx.current_stmt_errors = ["e1"]
  ctx.current_stmt_warnings = ["w1"]
  errs, warns = ctx.leave_statement_scope()
  assert errs == ["e1"]
  assert warns == ["w1"]
  assert ctx.current_stmt_errors == []

  # Writer diagnostic_log + preamble_statements
  ctx.emit_diagnostic("watch out", code="TEST_W", severity=DiagnosticSeverity.WARNING)
  assert ctx.diagnostic_log.warning_messages() == ["[TEST_W] watch out"]
  ctx.hook_context.inject_preamble("import math")
  assert ctx.preamble_statements == ("import math",)

  # FunctionalMutationTransformer._has_rng_param setter
  from ml_switcheroo.core.rewriter.passes.mutation import FunctionalMutationTransformer

  ctx_mut = RewriterContext(semantics=sem)
  fmt = FunctionalMutationTransformer(ctx_mut)
  fmt._has_rng_param = True
  assert fmt._has_rng_param is True
  ctx_mut2 = RewriterContext(semantics=sem)
  fmt2 = FunctionalMutationTransformer(ctx_mut2)
  fmt2._has_rng_param = False
  assert fmt2._has_rng_param is False

  # StructuralTransformer._in_annotation setter compatibility
  ctx_st = RewriterContext(semantics=sem)
  st = StructuralTransformer(ctx_st)
  st._in_annotation = True
  assert st._in_annotation is True
  ctx_st2 = RewriterContext(semantics=sem)
  st2 = StructuralTransformer(ctx_st2)
  st2._in_annotation = False
  assert st2._in_annotation is False
