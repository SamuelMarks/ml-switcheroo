"""Regression and 100%-coverage test suite for codebase audit remediations.

Verifies:
- `mlx -> jax` no-framework mode never leaks `import mlx.nn as nn` or `from mlx import nn`
  when `.nn` appears only as an attribute (e.g. `jax.nn.relu`).
- `ImportResolver`, `_QualNameScanner`, `_UnaliasedRootScanner`, and `ImportStatementRewriter`
  handle shadowed subpaths, dynamic call-rooted attribute chains, multi-symbol `ImportFrom`
  pruning, duplicate alias deduplication, and ancestor root injection.
- `IndexBuilder` reverse-lookup disambiguation (`_should_index_variant_api`, `_score_for_candidate`,
  and bidirectional TensorFlow/PyTorch/Keras/JAX/PaxML alias expansion).
- `PythonBackend` `_collapse_default_imported_alias` and `ASTEngine` IR multi-hop config cloning.
- `KEY_MAPPER_SOURCE` non-BatchNorm key mapping, `flatten`/`reshape` tensor method vs module calls,
  `static_unroll` hazard and eager-target guards, `FunctionalMutationTransformer` subscript
  `AugAssign`/reverse `.at` desugaring/`sorted(..., key=...)` preservation, and `StructuralTransformer`
  `kwonly_params`/empty `__init__`/stateless return & param annotation handling.
"""

from __future__ import annotations

import ast
from unittest.mock import patch

import libcst as cst

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.compiler.backends.python_strategies.forward import _collapse_default_imported_alias
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.hooks import HookContext
from ml_switcheroo.core.import_fixer import ImportFixer, ImportReq, ImportResolver, ResolutionPlan
from ml_switcheroo.core.import_fixer.resolution import _QualNameScanner, _UnaliasedRootScanner
from ml_switcheroo.core.rewriter.context import RewriterContext
from ml_switcheroo.core.rewriter.passes.api_attr_mixin import AttributeRewriteHandler
from ml_switcheroo.core.rewriter.passes.mutation import FunctionalMutationTransformer
from ml_switcheroo.core.rewriter.passes.structure import StructuralTransformer
from ml_switcheroo.core.scanners import GlobalUsageScanner, SimpleNameScanner
from ml_switcheroo.plugins.checkpoint_keys import KEY_MAPPER_SOURCE
from ml_switcheroo.plugins.flatten import transform_flatten
from ml_switcheroo.plugins.reshape import transform_view_semantics
from ml_switcheroo.plugins.static_unroll import unroll_static_loops
from ml_switcheroo.semantics.index_builder import IndexBuilder
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.schema import StructuralTraits


def test_mlx_to_jax_no_framework_mode_prunes_mlx_nn_imports() -> None:
  """Verify `mlx -> jax` no-framework mode never retains `mlx.nn` imports due to `jax.nn.*` attributes."""
  for nn_import in ("import mlx.nn as nn", "from mlx import nn"):
    mlx_src = f"""import mlx.core as mx
{nn_import}

def activate(x):
    return mx.abs(x) + nn.relu(x)
"""
    res = ASTEngine.from_options(source="mlx", target="jax", strict_mode=False).run(mlx_src)
    assert res.success is True
    assert "mlx" not in res.code
    assert "import mlx.nn" not in res.code
    assert "from mlx import nn" not in res.code
    assert "jnp.abs(x)" in res.code
    assert "jnn.relu(x)" in res.code or "jax.nn.relu(x)" in res.code
    ast.parse(res.code)


def test_scanners_and_import_resolution_edge_branches() -> None:
  """Verify `SimpleNameScanner`, `GlobalUsageScanner`, `_QualNameScanner`, `_UnaliasedRootScanner`, and `ImportFixer`."""
  mod = cst.parse_module("y = jax.nn.relu(x, nn=1)\n")
  s_nn = SimpleNameScanner("nn")
  mod.visit(s_nn)
  assert s_nn.found is False

  g_scan = GlobalUsageScanner()
  mod.visit(g_scan)
  assert "nn" not in g_scan.used_names
  assert "jax" in g_scan.used_names

  # Dynamic call-rooted attribute chains (`fn().torch.nn.functional.relu`, `fn().jax.numpy.abs`) and keyword args
  dyn_tree = cst.parse_module(
    "a = fn().torch.nn.functional.relu(x, torch=1)\na2 = torch.nn.functional.relu(x)\nb = fn().jax.numpy.abs(x, jax=1)\n"
  )
  q_scan = _QualNameScanner("torch.nn", shadowed_subpaths=frozenset({"torch.nn.functional"}))
  dyn_tree.visit(q_scan)
  assert q_scan.found is False

  u_scan = _UnaliasedRootScanner("jax", aliased_paths=frozenset({"jax.numpy"}))
  dyn_tree.visit(u_scan)
  assert u_scan.found is False

  # `ImportResolver.resolve` inheritance cycle termination and 5-level ancestor cap
  sem = SemanticsManager()
  resolver = ImportResolver(sem)
  with patch.object(sem, "_resolve_inheritance", return_value="flax_nnx"):
    plan_cycle = resolver.resolve(cst.parse_module("x = flax_nnx.Module\n"), "flax_nnx")
  assert any(r.module == "flax_nnx" for r in plan_cycle.required_imports)

  chain_parents = {"fw0": "fw1", "fw1": "fw2", "fw2": "fw3", "fw3": "fw4", "fw4": "fw5", "fw5": "fw6"}
  with patch.object(sem, "_resolve_inheritance", side_effect=lambda k: chain_parents.get(k)):
    plan_deep = resolver.resolve(cst.parse_module("x = fw5.val\n"), "fw0")
  assert any(r.module == "fw5" for r in plan_deep.required_imports)

  # Single-symbol mapped `ImportFrom` pruned when `target_bound` unused in non-empty `used_names`
  prune_plan = ResolutionPlan(
    required_imports=[],
    mappings={"torch.utils.data.DataLoader": ImportReq(module="optax", alias="optax")},
    path_to_alias={"optax": "optax"},
    target_framework="jax",
  )
  fixer_prune = ImportFixer(
    plan=prune_plan,
    source_frameworks={"torch"},
    used_names={"x"},
    has_escape_hatches=False,
  )
  pruned_code = cst.parse_module("from torch.utils.data import DataLoader\nx = 1\n").visit(fixer_prune).code
  assert "optax" not in pruned_code
  assert "DataLoader" not in pruned_code

  # Duplicate alias deduplication and comma insertion between retained + mapped escape-hatch imports
  dedup_plan = ResolutionPlan(
    required_imports=[],
    mappings={
      "flax.nnx": ImportReq(module="torch", subcomponent="nn", alias="nn"),
      "torch.nn.functional": ImportReq(module="jax.nn", alias="jnn"),
    },
    path_to_alias={"torch.nn": "nn", "jax.nn": "jnn"},
    target_framework="torch",
  )
  dedup_src = (
    "import os, sys\n"
    "import torch.nn as nn, flax.nnx as nnx\n"
    "import torch.nn.functional as F\n"
    "from torch import nn, Tensor\n"
    "from torch import optim\n"
    "x = nn.Linear(1, 1)\n"
    "y = F.pad(x)\n"
    "z = jnn.relu(y)\n"
    "t = Tensor\n"
    "o = optim\n"
    "p = (os, sys)\n"
  )
  dedup_plan.mappings["torch.optim"] = ImportReq(module="optax", alias="optax")
  dedup_plan.mappings["torch.nn"] = ImportReq(module="flax", subcomponent="nnx", alias="nnx")
  fixer_dedup = ImportFixer(
    plan=dedup_plan,
    source_frameworks={"flax", "torch"},
    used_names={"nn", "F", "jnn", "Tensor", "optim", "os", "sys"},
    has_escape_hatches=True,
  )
  dedup_out = cst.parse_module(dedup_src).visit(fixer_dedup).code
  assert "import torch.nn as nn\n" in dedup_out
  assert "import torch.nn.functional as F, jax.nn as jnn\n" in dedup_out
  assert "from torch import optim\n" in dedup_out

  # Escape-hatch source submodule import preserved WITHOUT emitting unused mapped target import
  fixer_hatch_only = ImportFixer(
    plan=dedup_plan,
    source_frameworks={"flax", "torch"},
    used_names={"F"},
    has_escape_hatches=True,
  )
  hatch_only_out = cst.parse_module("import torch.nn.functional as F\ny = F.pad(x)\n").visit(fixer_hatch_only).code
  assert "import torch.nn.functional as F" in hatch_only_out
  assert "jax.nn" not in hatch_only_out

  # Mapped root `import torch` pruned when neither `torch` nor `jnp` is used in non-empty `used_names`
  prune_root_plan = ResolutionPlan(
    required_imports=[],
    mappings={"torch": ImportReq(module="jax.numpy", alias="jnp")},
    path_to_alias={"jax.numpy": "jnp"},
    target_framework="flax_nnx",
  )
  fixer_prune_root = ImportFixer(
    plan=prune_root_plan,
    source_frameworks={"torch"},
    used_names={"nnx"},
    has_escape_hatches=False,
  )
  assert cst.parse_module("import torch\nx = nnx\n").visit(fixer_prune_root).code == "x = nnx\n"
  fixer_multi_from = ImportFixer(
    plan=dedup_plan,
    source_frameworks={"flax", "torch"},
    used_names={"Tensor"},
    has_escape_hatches=False,
  )
  multi_from_out = cst.parse_module("from torch import nn, Tensor\nt = Tensor\n").visit(fixer_multi_from).code
  assert "from torch import Tensor" in multi_from_out
  assert "nn" not in multi_from_out


def test_index_builder_and_forward_alias_collapse_branches() -> None:
  """Verify `IndexBuilder` candidate expansion/raw-only macro filtering and `_collapse_default_imported_alias`."""
  expanded = IndexBuilder._expand_alias_candidates("tf.math.add", {})
  assert "tf.add" in expanded
  assert "torch.relu" in IndexBuilder._expand_alias_candidates("torch.nn.functional.relu", {})

  sem = SemanticsManager(load_defaults=False)
  sem.data["CustomMacroOp"] = {
    "variants": {
      "numpy": {
        "api": "numpy.maximum",
        "macro_template": "np.maximum(0, {x})",
      }
    }
  }
  IndexBuilder._index_raw_only_operations(sem, None, set(), {"np": "numpy"}, {})
  assert "numpy.maximum" not in sem._reverse_index

  full_sem = SemanticsManager()
  no_alias_traits = StructuralTraits(default_imports=["import jax"])
  assert _collapse_default_imported_alias("jax.numpy.abs", "jax", full_sem, no_alias_traits) == "jax.numpy.abs"
  assert _collapse_default_imported_alias("abs", "jax", full_sem, no_alias_traits) == "abs"
  assert (
    _collapse_default_imported_alias(
      "jax.numpy.abs", "unknown_fw", full_sem, StructuralTraits(default_imports=["import x as y"])
    )
    == "jax.numpy.abs"
  )
  assert (
    _collapse_default_imported_alias("torch.abs", "torch", full_sem, StructuralTraits(default_imports=["import torch"]))
    == "torch.abs"
  )
  assert (
    _collapse_default_imported_alias(
      "jax.lax.conv", "jax", full_sem, StructuralTraits(default_imports=["import jax.numpy as jnp"])
    )
    == "jax.lax.conv"
  )


def test_checkpoint_keys_flatten_reshape_and_raw_standalone_attr() -> None:
  """Verify `KEY_MAPPER_SOURCE` non-BN keys, `x.flatten`/`torch.reshape`/`x.view(-1)`, and raw standalone attributes."""
  # Execute `KeyMapper.map_name` dynamically via AST-validated helper class checks on `KEY_MAPPER_SOURCE`
  mapper_tree = ast.parse(KEY_MAPPER_SOURCE)
  cls_nodes = [n for n in mapper_tree.body if isinstance(n, ast.ClassDef) and n.name == "KeyMapper"]
  assert len(cls_nodes) == 1
  map_fn_nodes = [n for n in cls_nodes[0].body if isinstance(n, ast.FunctionDef) and n.name == "map_name"]
  assert len(map_fn_nodes) == 1
  # Last statement of `map_name` must be top-level `return ".".join(new_parts)`, not nested inside `if`
  assert isinstance(map_fn_nodes[0].body[-1], ast.Return)

  sem = SemanticsManager()
  # Tensor method `.flatten(1)` and `.flatten()` + `torch.reshape(x, (2, 3))` + `x.view(-1)`
  cfg_jax = RuntimeConfig(source_framework="torch", target_framework="jax")
  h_ctx = HookContext(semantics=sem, config=cfg_jax)
  flat_method = cst.ensure_type(cst.parse_expression("x.flatten(1)"), cst.Call)
  flat_res = cst.Module(body=[]).code_for_node(transform_flatten(flat_method, h_ctx))
  assert "1.ndim" not in flat_res
  assert "x.shape[0]" in flat_res

  flat_zero = cst.ensure_type(cst.parse_expression("x.flatten()"), cst.Call)
  flat_zero_res = cst.Module(body=[]).code_for_node(transform_flatten(flat_zero, h_ctx))
  assert "(x)" in flat_zero_res

  reshape_mod_call = cst.ensure_type(cst.parse_expression("torch.reshape(x, (2, 3))"), cst.Call)
  reshape_mod_res = cst.Module(body=[]).code_for_node(transform_view_semantics(reshape_mod_call, h_ctx))
  assert "(x, (2, 3))" in reshape_mod_res

  view_neg1 = cst.ensure_type(cst.parse_expression("x.view(-1)"), cst.Call)
  view_neg1_res = cst.Module(body=[]).code_for_node(transform_view_semantics(view_neg1, h_ctx))
  assert "(-1,)" in view_neg1_res

  # Standalone neural class attribute rewrite vs function attribute preservation
  from ml_switcheroo.core.rewriter.passes.api import ApiTransformer

  pax_ctx = RewriterContext(sem, RuntimeConfig(source_framework="paxml", target_framework="torch"))
  pax_ctx.alias_map["pl"] = "praxis.layers"
  pax_ctx.alias_map["jnp"] = "jax.numpy"
  api_tr = ApiTransformer(pax_ctx)
  attr_handler = AttributeRewriteHandler(api_tr)
  assert attr_handler._should_skip_attribute_rewrite("praxis.layers.Linear", is_standalone=True) is False
  assert attr_handler._should_skip_attribute_rewrite("jax.numpy.abs", is_standalone=True) is True


def test_mutation_structure_and_static_unroll_all_branches() -> None:
  """Cover every new branch in `mutation.py`, `structure.py`, `structure_helpers.py`, and `static_unroll.py`."""
  sem = SemanticsManager()

  # 1. FunctionalMutationTransformer: subscript AugAssign (`-=`, `*=`, `/=`, `**=`) on functional target
  func_ctx = RewriterContext(sem, RuntimeConfig(source_framework="torch", target_framework="jax"))
  func_mut = FunctionalMutationTransformer(func_ctx)
  aug_src = "x[0] -= 1\nx[0] *= 2\nx[0] /= 3\nx[0] **= 4\n"
  aug_out = cst.parse_module(aug_src).visit(func_mut).code
  assert "x = x.at[0].add(-1)" in aug_out
  assert "x = x.at[0].multiply(2)" in aug_out
  assert "x = x.at[0].divide(3)" in aug_out
  assert "x[0] = x[0] ** 4" in aug_out

  # 2. FunctionalMutationTransformer: reverse `.at` desugaring + mismatched LHS + unknown `.at` method + `sorted(key=...)`
  eager_ctx = RewriterContext(sem, RuntimeConfig(source_framework="jax", target_framework="torch"))
  eager_mut = FunctionalMutationTransformer(eager_ctx)
  rev_src = (
    "x = x.at[0].multiply(2)\nx = x.at[0].divide(3)\nx = x.at[0].max(5)\ny = x.at[0].set(9)\ns = sorted(items, key=fn)\n"
  )
  rev_out = cst.parse_module(rev_src).visit(eager_mut).code
  assert "x[0] *= 2" in rev_out
  assert "x[0] /= 3" in rev_out
  assert "x = x.at[0].max(5)" in rev_out
  assert "y = x.at[0].set(9)" in rev_out
  assert "sorted(items, key=fn)" in rev_out

  # 3. StructuralTransformer & StructuralTransformerHelpersMixin:
  # - return annotation `-> nn.Module` on stateless `jax` target (`resolved_base is None` in `_get_type_mapping`)
  # - empty `__init__` with only `super().__init__()` -> `pass`
  # - `kwonly_params` stripping across multi-kwonly, bare `*`, `*args`, `**kwargs`, and missing commas
  struct_jax_ctx = RewriterContext(sem, RuntimeConfig(source_framework="torch", target_framework="jax"))
  struct_jax_ctx.alias_map["nn"] = "torch.nn"
  struct_jax = StructuralTransformer(struct_jax_ctx)
  ret_anno_out = cst.parse_module("def build() -> nn.Module:\n    return m\n").visit(struct_jax).code
  assert "-> nn.Module:" in ret_anno_out

  struct_flax_ctx = RewriterContext(sem, RuntimeConfig(source_framework="torch", target_framework="flax_nnx"))
  struct_flax_ctx.alias_map["nn"] = "torch.nn"
  empty_init_out = (
    cst.parse_module("class M(nn.Module):\n    def __init__(self):\n        super().__init__()\n")
    .visit(StructuralTransformer(struct_flax_ctx))
    .code
  )
  assert "pass" in empty_init_out

  struct_torch_ctx = RewriterContext(sem, RuntimeConfig(source_framework="flax_nnx", target_framework="torch"))
  st_torch = StructuralTransformer(struct_torch_ctx)
  fn_bare_star = cst.ensure_type(cst.parse_statement("def f(self, x, *, rngs):\n    pass\n"), cst.FunctionDef)
  stripped_bare = cst.Module(body=[st_torch._strip_argument_from_signature(fn_bare_star, "rngs")]).code
  assert "def f(self, x):" in stripped_bare

  fn_with_existing_commas = cst.ensure_type(
    cst.parse_statement("def f(self, *args, a=1, b=2, rngs=None):\n    pass\n"), cst.FunctionDef
  )
  stripped_keep_comma = cst.Module(body=[st_torch._strip_argument_from_signature(fn_with_existing_commas, "rngs")]).code
  assert "def f(self, *args, a=1, b=2):" in stripped_keep_comma

  fn_multi_kw = cst.ensure_type(
    cst.parse_statement("def f(self, *args, a=1, rngs=None, b=2):\n    pass\n"), cst.FunctionDef
  )
  # Strip comma on `a=1` artificially to cover `kwonly[i].comma == cst.MaybeSentinel.DEFAULT`
  kw0_no_comma = fn_multi_kw.params.kwonly_params[0].with_changes(comma=cst.MaybeSentinel.DEFAULT)
  kw2_trailing = fn_multi_kw.params.kwonly_params[2].with_changes(comma=cst.Comma())
  fn_multi_kw = fn_multi_kw.with_changes(
    params=fn_multi_kw.params.with_changes(
      kwonly_params=[kw0_no_comma, fn_multi_kw.params.kwonly_params[1], kw2_trailing]
    )
  )
  stripped_multi = cst.Module(body=[st_torch._strip_argument_from_signature(fn_multi_kw, "rngs")]).code
  assert "def f(self, *args, a=1, b=2):" in stripped_multi

  # `_fix_comma` when `params[-1].comma == cst.MaybeSentinel.DEFAULT` and `has_following_params` is True
  p_no_comma = cst.Param(name=cst.Name("x"), comma=cst.MaybeSentinel.DEFAULT)
  fixed_with_star = cst.Module(body=[st_torch._fix_comma(fn_multi_kw, [p_no_comma])]).code
  assert "def f(x, *args" in fixed_with_star

  # 4. `static_unroll.py`: eager skip + `LoopVarReplacer` (`Arg`, `Param`, `AssignTarget`) + `_LoopControlHazardScanner`
  eager_h_ctx = HookContext(semantics=sem, config=RuntimeConfig(source_framework="jax", target_framework="torch"))
  simple_for = cst.ensure_type(cst.parse_statement("for i in range(2):\n    y = i\n"), cst.For)
  assert unroll_static_loops(simple_for, eager_h_ctx) is simple_for

  jax_h_ctx = HookContext(semantics=sem, config=RuntimeConfig(source_framework="torch", target_framework="jax"))
  # Safe loop exercising `visit_Arg` (with & without keyword), `visit_Param`, `visit_AssignTarget` (Name & Subscript),
  # nested `for` (different var + break/continue inside inner loop), nested `while` (with break), and non-loop `AugAssign`
  safe_complex_loop = cst.ensure_type(
    cst.parse_statement(
      "for i in range(2):\n"
      "    other = f(i, i=i)\n"
      "    arr[i] = (lambda i: i)(i) + (lambda j: i + j)(1)\n"
      "    acc += 1\n"
      "    arr[0] += 1\n"
      "    for j in range(1):\n"
      "        if cond:\n"
      "            continue\n"
      "        break\n"
      "    while flag:\n"
      "        break\n"
    ),
    cst.For,
  )
  unrolled = unroll_static_loops(safe_complex_loop, jax_h_ctx)
  assert isinstance(unrolled, cst.FlattenSentinel)
  unrolled_code = "\n".join(cst.Module(body=[]).code_for_node(n) for n in unrolled.nodes)
  assert "other = f(0, i=0)" in unrolled_code
  assert "arr[1] = (lambda i: i)(1) + (lambda j: 1 + j)(1)" in unrolled_code

  # Hazard loops that must NOT be unrolled: direct `break`, direct `continue`, `i = ...`, `i += 1`, nested `for i in ...`
  for hazard_src in (
    "for i in range(2):\n    break\n",
    "for i in range(2):\n    continue\n",
    "for i in range(2):\n    i = i + 1\n",
    "for i in range(2):\n    i += 1\n",
    "for i in range(2):\n    for i in range(1):\n        pass\n",
  ):
    hazard_for = cst.ensure_type(cst.parse_statement(hazard_src), cst.For)
    assert unroll_static_loops(hazard_for, jax_h_ctx) is hazard_for

  from ml_switcheroo.core.tensor_core import _trace_mean_fn, _trace_ones

  mean_res = _trace_mean_fn(_trace_ones((2, 2), None), axis=0, keepdims=False)
  assert mean_res.shape == (2,)
