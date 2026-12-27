"""Comprehensive unit tests for multi-dialect `EscapeHatch`, `HookContext` failure bubbling, and compound scopes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import libcst as cst
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, LogicalGraph, LogicalNode, ProvenGraph
from ml_switcheroo.core.conversion_result import ConversionResult, DegradedWithEscapeHatches
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.escape_hatch import (
  DIALECT_COMMENT_SYNTAX,
  RAW_END_TAG,
  RAW_START_TAG,
  BlockCommentSyntax,
  EscapeHatch,
  EscapeHatchNotice,
  LineCommentSyntax,
  format_comment_line,
  resolve_dialect_comment_syntax,
)
from ml_switcheroo.core.hooks import HookContext, HookRegistry
from ml_switcheroo.core.rewriter.context import EscapeHatchEntry, RewriterContext
from ml_switcheroo.core.rewriter.passes.api import ApiPass
from ml_switcheroo.core.rewriter.passes.auxiliary import AuxiliaryPass
from ml_switcheroo.semantics.manager import SemanticsManager


class _HatchMockSemantics(SemanticsManager):
  """Minimal `SemanticsManager` test double mapping `torch.good` and leaving `torch.bad` unmapped."""

  def __init__(self) -> None:
    """Initialize test semantics with `good`, `bad`, and `hook_op` operations."""
    super().__init__(load_defaults=False)
    self.data: dict[str, dict[str, JsonValue]] = {
      "good": {"std_args": ["x"], "variants": {"torch": {"api": "torch.good"}, "jax": {"api": "jnp.good"}}},
      "bad": {"std_args": ["x"], "variants": {"torch": {"api": "torch.bad"}, "jax": None}},
      "hook_fail": {
        "std_args": ["x"],
        "variants": {"torch": {"api": "torch.hook_fail"}, "jax": {"requires_plugin": "test_hatch_fail_hook"}},
      },
      "hook_warn": {
        "std_args": ["x"],
        "variants": {"torch": {"api": "torch.hook_warn"}, "jax": {"requires_plugin": "test_hatch_warn_hook"}},
      },
    }
    self._reverse_index = {
      "torch.good": ("good", self.data["good"]),
      "torch.bad": ("bad", self.data["bad"]),
      "torch.hook_fail": ("hook_fail", self.data["hook_fail"]),
      "torch.hook_warn": ("hook_warn", self.data["hook_warn"]),
    }

  @override
  def get_definition(self, api_name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Look up test operation definition by `api_name`.

    Args:
        api_name: Concrete API path string.

    Returns:
        Tuple of `(abstract_id, op_dict)` or `None`.
    """
    return self._reverse_index.get(api_name)

  @override
  def resolve_variant(self, abstract_id: str, target_framework: str) -> dict[str, JsonValue] | None:
    """Resolve target variant dictionary for `abstract_id` and `target_framework`.

    Args:
        abstract_id: Canonical abstract operation ID.
        target_framework: Target framework identifier.

    Returns:
        Variant dictionary or `None`.
    """
    entry = self.data.get(abstract_id, {})
    variants = entry.get("variants")
    if isinstance(variants, dict):
      var = variants.get(target_framework)
      if isinstance(var, dict):
        return var
    return None

  @override
  def is_verified(self, _id: str) -> bool:
    """Treat all operations in `_HatchMockSemantics` as verified.

    Args:
        _id: Operation identifier.

    Returns:
        Always `True`.
    """
    return True


def test_dialect_comment_syntax_and_rendering() -> None:
  """Verify `resolve_dialect_comment_syntax`, `format_comment_line`, and `render_dialect_block` across dialects."""
  assert resolve_dialect_comment_syntax("JAX") == LineCommentSyntax("#")
  assert resolve_dialect_comment_syntax("nvidia_sass") == LineCommentSyntax("//")
  assert resolve_dialect_comment_syntax("rdna") == LineCommentSyntax(";")
  assert resolve_dialect_comment_syntax("wasm_simd") == LineCommentSyntax(";;")
  assert resolve_dialect_comment_syntax("tikz") == LineCommentSyntax("%")
  assert resolve_dialect_comment_syntax("html") == BlockCommentSyntax("<!--", "-->")
  assert resolve_dialect_comment_syntax("unknown_custom_fw") == LineCommentSyntax("#")
  assert resolve_dialect_comment_syntax("cpp") == LineCommentSyntax("//")
  assert "wat" in DIALECT_COMMENT_SYNTAX

  assert format_comment_line("", LineCommentSyntax("//")) == "//"
  assert format_comment_line("hello\nworld", LineCommentSyntax(";")) == "; hello world"
  assert format_comment_line("", BlockCommentSyntax("<!--", "-->")) == "<!-- -->"
  assert format_comment_line("bad --> tag", BlockCommentSyntax("<!--", "-->")) == "<!-- bad  tag -->"

  rdna_notice = EscapeHatchNotice(
    source_construct="LayerNorm",
    target_dialect="rdna",
    reason="Multi-pass wave reduction required.\nSecond detail line.",
    hint="Use ds_swizzle_b32 or DPP wave reduction.",
  )
  rdna_block = EscapeHatch.render_dialect_block(
    rdna_notice,
    preserved_code="; placeholder_op v0, v1\n",
    extra_comment_lines=("Unmapped Op: LayerNorm (ln1)", "   "),
  )
  assert f"; {RAW_START_TAG}" in rdna_block
  assert "; Unmapped Op: LayerNorm (ln1)" in rdna_block
  assert "; Untranslated construct: 'LayerNorm' -> target 'rdna'" in rdna_block
  assert "; Reason: Multi-pass wave reduction required." in rdna_block
  assert "; Reason: Second detail line." in rdna_block
  assert "; Hint: Use ds_swizzle_b32 or DPP wave reduction." in rdna_block
  assert "; placeholder_op v0, v1" in rdna_block
  assert f"; {RAW_END_TAG}" in rdna_block
  assert EscapeHatch.count_hatches_any_dialect(rdna_block) == 1
  assert EscapeHatch.count_hatches(rdna_block) == 0

  # Blank reason and blank source_construct fallback
  html_notice = EscapeHatchNotice(
    source_construct="   ",
    target_dialect="html",
    reason="   ",
    hint=None,
  )
  html_block = EscapeHatch.render_dialect_block(html_notice, syntax=BlockCommentSyntax("<!--", "-->"))
  assert f"<!-- {RAW_START_TAG} -->" in html_block
  assert "<!-- Reason: Unspecified translation failure. -->" in html_block
  assert f"<!-- {RAW_END_TAG} -->" in html_block

  # Non-Python escape hatch derives DegradedWithEscapeHatches on ConversionResult
  conv = ConversionResult(code=rdna_block)
  assert isinstance(conv.outcome, DegradedWithEscapeHatches)
  assert conv.outcome.hatch_count == 1


def test_attach_note_and_mark_failure_with_hints() -> None:
  """Verify `EscapeHatch.attach_note` and `EscapeHatch.mark_failure` with multi-line hints and edge cases."""
  stmt = cst.parse_statement("x = y + 1")
  noted = EscapeHatch.attach_note(stmt, "First note\nSecond note")
  mod_code = cst.Module(body=[noted]).code
  assert "# [Switcheroo Note]: First note" in mod_code
  assert "# [Switcheroo Note]: Second note" in mod_code

  expr = cst.Name("x")
  assert EscapeHatch.attach_note(expr, "ignored") is expr

  broken_stmt = MagicMock(spec=cst.SimpleStatementLine)
  broken_stmt.leading_lines = []
  broken_stmt.with_changes.side_effect = AttributeError("no leading_lines")
  assert EscapeHatch.attach_note(broken_stmt, "note") is broken_stmt

  marked = EscapeHatch.mark_failure(stmt, "Line1\nLine2", hint="Refactor into params dict.")
  assert isinstance(marked, cst.FlattenSentinel)
  marked_stmts = [n for n in marked.nodes if isinstance(n, (cst.SimpleStatementLine, cst.BaseCompoundStatement))]
  marked_code = cst.Module(body=marked_stmts).code
  assert "# Reason: Line1" in marked_code
  assert "# Reason: Line2" in marked_code
  assert "# Hint: Refactor into params dict." in marked_code


def test_hook_context_and_rewriter_context_failure_and_warning_bubbling() -> None:
  """Verify `HookContext.report_failure` / `report_warning` and `RewriterContext` root & nested frames."""
  bare_hook_ctx = HookContext(semantics=None, config=RuntimeConfig(target_framework="jax"))
  # Calling unbound reporters is a safe no-op
  bare_hook_ctx.report_failure("unbound reason", hint="unbound hint")
  bare_hook_ctx.report_warning("unbound warning")

  sem = _HatchMockSemantics()
  cfg = RuntimeConfig(source_framework="torch", target_framework="jax", strict_mode=True)
  rw_ctx = RewriterContext(semantics=sem, config=cfg)

  entry = EscapeHatchEntry(reason="r", hint="h")
  assert entry.reason == "r"
  assert entry.hint == "h"

  # Root-frame leave_statement_scope_full resets root frame cleanly
  rw_ctx.report_failure("root err", hint="root hint")
  rw_ctx.report_failure("root err no hint")
  rw_ctx.report_warning("root warn")
  assert rw_ctx.current_stmt_hints == ["root hint"]
  errs, warns, hints = rw_ctx.leave_statement_scope_full()
  assert errs == ["root err", "root err no hint"]
  assert warns == ["root warn"]
  assert hints == ["root hint"]
  assert rw_ctx.current_stmt_errors == []
  assert rw_ctx.current_stmt_warnings == []
  assert rw_ctx.current_stmt_hints == []

  # HookContext bound reporters route into active nested statement scope
  reg = HookRegistry()

  def _fail_plugin(node: cst.Call, ctx: HookContext) -> cst.Call:
    """Report failure with hint from an expression plugin hook.

    Args:
        node: Call CST node.
        ctx: Bound `HookContext`.

    Returns:
        Original call node.
    """
    ctx.report_failure("Optimizer step requires explicit functional state", hint="Use optax.apply_updates")
    return node

  def _warn_plugin(node: cst.Call, ctx: HookContext) -> cst.Call:
    """Report warning from an expression plugin hook.

    Args:
        node: Call CST node.
        ctx: Bound `HookContext`.

    Returns:
        Rewritten call node.
    """
    ctx.report_warning("Advisory plugin note")
    return node.with_changes(func=cst.Name("warned_fn"))

  reg.register("test_hatch_fail_hook")(_fail_plugin)
  reg.register("test_hatch_warn_hook")(_warn_plugin)

  pass_ctx = RewriterContext(semantics=sem, config=cfg, hook_registry=reg)
  from ml_switcheroo.core.hooks import bind_hook_registry

  src = "\n".join(
    [
      "a = torch.good(x) + torch.hook_fail(y)",
      "b = torch.hook_warn(x)",
      "",
    ]
  )
  with bind_hook_registry(reg):
    out_mod = ApiPass().transform(cst.parse_module(src), pass_ctx)
  out_code = out_mod.code
  # First statement preserves original `torch.good(x)` verbatim and emits Hint
  assert "torch.good(x) + torch.hook_fail(y)" in out_code
  assert "# Reason: Optimizer step requires explicit functional state" in out_code
  assert "# Hint: Use optax.apply_updates" in out_code
  # Second statement wraps updated `warned_fn(x)`
  assert "warned_fn(x)" in out_code
  assert "# Reason: Advisory plugin note" in out_code


def test_compound_statement_header_scopes_in_api_and_auxiliary_passes() -> None:
  """Verify `If`/`elif`, `For`, `While`, `With`, `Try`, `FunctionDef`, and `ClassDef` scopes in Api & Auxiliary."""
  sem = _HatchMockSemantics()
  reg = HookRegistry()

  def _warn_plugin(node: cst.Call, ctx: HookContext) -> cst.Call:
    """Emit a compound-header warning without failing.

    Args:
        node: Call CST node.
        ctx: Bound `HookContext`.

    Returns:
        Updated call node.
    """
    ctx.report_warning("Compound header note")
    return node.with_changes(func=cst.Name("ok_cond"))

  reg.register("test_hatch_warn_hook")(_warn_plugin)
  cfg = RuntimeConfig(source_framework="torch", target_framework="jax", strict_mode=True)

  compound_src = "\n".join(
    [
      "if torch.good(a):",
      "    y = torch.good(a)",
      "elif torch.bad(b):",
      "    y = torch.good(b)",
      "",
      "if torch.hook_warn(a):",
      "    y = torch.good(a)",
      "",
      "for item in torch.bad(seq):",
      "    y = torch.good(item)",
      "",
      "while torch.bad(flag):",
      "    break",
      "",
      "with torch.bad(ctx_mgr):",
      "    y = torch.good(a)",
      "",
      "try:",
      "    y = torch.good(a)",
      "except torch.bad(ErrType):",
      "    pass",
      "",
      "def fn_default(p=torch.bad(1)):",
      "    return torch.good(p)",
      "",
      "class BadMetaClass(torch.bad(Base)):",
      "    pass",
      "",
    ]
  )
  from ml_switcheroo.core.hooks import bind_hook_registry

  api_ctx = RewriterContext(semantics=sem, config=cfg, hook_registry=reg)
  with bind_hook_registry(reg):
    api_tree = ApiPass().transform(cst.parse_module(compound_src), api_ctx)
  api_code = api_tree.code
  # 7 compound blocks had `torch.bad(...)` in their headers (`if/elif`, `for`, `while`, `with`, `try`, `def`, `class`)
  assert EscapeHatch.count_hatches(api_code) == 7
  # And 1 `if` block had a compound header warning -> recorded in context.diagnostic_log
  assert any("Compound header note" in d.message for d in api_ctx.diagnostic_log.diagnostics)

  # Exercise AuxiliaryPass across clean & warning/error compound statements too
  aux_src = "\n".join(
    [
      "class CleanCls:",
      "    def clean_fn(self, x):",
      "        if x:",
      "            pass",
      "        elif not x:",
      "            pass",
      "        while False:",
      "            break",
      "        with ctx():",
      "            pass",
      "        try:",
      "            for i in range(1):",
      "                pass",
      "        except RuntimeError:",
      "            pass",
      "",
    ]
  )
  aux_ctx = RewriterContext(semantics=sem, config=cfg, hook_registry=reg)
  aux_out = AuxiliaryPass().transform(cst.parse_module(aux_src), aux_ctx)
  assert "class CleanCls:" in aux_out.code

  # Also verify AuxiliaryTransformer prioritizes errors over warnings on SimpleStatementLine & compound notes
  from ml_switcheroo.core.rewriter.passes.auxiliary import AuxiliaryTransformer

  aux_t = AuxiliaryTransformer(aux_ctx)
  orig_stmt = cst.ensure_type(cst.parse_statement("orig_call()"), cst.SimpleStatementLine)
  upd_stmt = cst.ensure_type(cst.parse_statement("mutated_call()"), cst.SimpleStatementLine)
  aux_ctx.enter_statement_scope()
  aux_ctx.report_warning("minor warn")
  aux_ctx.report_failure("fatal err", hint="fix me")
  res_err_first = aux_t.leave_SimpleStatementLine(orig_stmt, upd_stmt)
  assert isinstance(res_err_first, cst.FlattenSentinel)
  err_first_stmts = [
    n for n in res_err_first.nodes if isinstance(n, (cst.SimpleStatementLine, cst.BaseCompoundStatement))
  ]
  err_first_code = cst.Module(body=err_first_stmts).code
  assert "orig_call()" in err_first_code
  assert "mutated_call()" not in err_first_code
  assert "# Hint: fix me" in err_first_code

  comp_while = cst.ensure_type(cst.parse_statement("while True:\n    pass\n"), cst.While)
  # Direct leave without enter returns updated_node cleanly
  assert aux_t.leave_While(comp_while, comp_while) is comp_while
  aux_ctx.enter_statement_scope()
  aux_ctx.report_warning("while advisory")
  noted_while = aux_t.leave_While(comp_while, comp_while)
  assert noted_while is comp_while
  assert any("while advisory" in d.message for d in aux_ctx.diagnostic_log.diagnostics)

  # Direct TopSymbolType & to_compile_m coverage
  from ml_switcheroo.analysis.symbol_table import SymbolTable
  from ml_switcheroo.analysis.symbol_types import TopSymbolType

  sym_tbl = SymbolTable()
  x_name = cst.Name("x")
  sym_tbl.record_type(x_name, TopSymbolType())
  top_ctx = HookContext(semantics=None, config=cfg, symbol_table=sym_tbl)
  assert top_ctx.resolve_type(x_name) is not None
  assert ConversionResult(code="x = 1").to_compile_m() is not None


def test_compiler_pipeline_detects_non_python_escape_hatch() -> None:
  """Verify `ASTEngine._run_compiler_pipeline` detects multi-dialect `<SWITCHEROO_FAILED_TO_TRANS>` blocks."""

  class _HatchBackend(CompilerBackend):
    """Stub compiler backend emitting a `// <SWITCHEROO_FAILED_TO_TRANS>` block."""

    def __init__(self, semantics: SemanticsManager | None = None) -> None:
      """Initialize stub backend.

      Args:
          semantics: Optional `SemanticsManager`.
      """
      _ = semantics

    @override
    def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
      """Emit a SASS-style escape-hatch comment block.

      Args:
          proven: Acyclic proven graph.

      Returns:
          Rendered SASS escape-hatch text.
      """
      _ = proven
      return EscapeHatch.render_dialect_block(
        EscapeHatchNotice(
          source_construct="CustomKernel",
          target_dialect="nvidia_sass",
          reason="Unsupported custom kernel",
          hint="Lower to PTX",
        )
      )

  g = LogicalGraph(nodes={"x": LogicalNode(id="x", op_type="Input")})
  eng = ASTEngine.from_options(source="torch", target="nvidia_sass")
  with (
    patch("ml_switcheroo.core.engine.PythonFrontend.parse_to_graph", return_value=g),
    patch("ml_switcheroo.core.engine.get_backend_class", return_value=_HatchBackend),
  ):
    res = eng.run("def f(x):\n    return x\n")
  assert isinstance(res.outcome, DegradedWithEscapeHatches)
  assert any("Escape Hatches Detected" in err for err in res.errors)
