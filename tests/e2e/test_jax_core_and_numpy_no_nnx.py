"""End-to-end regression tests verifying pure ``jax`` and ``numpy`` never synthesize Flax NNX code.

Covers CST Rewriter, Graph/IR ``PythonBackend``, ``RuntimeConfig`` flavour validation, CLI flavour
flags, ``ImportFixer`` escape-hatch import preservation, and Sphinx/WASM UI flavour dropdowns.
"""

from __future__ import annotations

import ast
from pathlib import Path

import libcst as cst
import pytest

from ml_switcheroo.cli.__main__ import main as cli_main
from ml_switcheroo.config import RuntimeConfig, RuntimeConfigOverrides
from ml_switcheroo.core.compiler.backends.python import PythonBackend
from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.core.conversion_result import DegradedWithEscapeHatches
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.semantics.manager import SemanticsManager, clear_semantics_cache
from ml_switcheroo.sphinx_ext.registry import scan_registry
from ml_switcheroo.sphinx_ext.rendering import _render_flavour_dropdown


@pytest.fixture(scope="module", autouse=True)
def _fresh_semantics() -> None:
  """Clear cached semantics singleton so adapter tier updates are reflected cleanly."""
  clear_semantics_cache()


def test_torch_neural_to_jax_and_numpy_emits_zero_flax_nnx() -> None:
  """Verify ``torch -> jax`` and ``torch -> numpy`` emit zero ``flax``/``nnx`` and preserve math ops."""
  torch_code = """import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.abs(x)
        return F.relu(h)
"""
  for target_fw, expected_math, expected_type in (
    ("jax", "jnp.abs", "jax.Array"),
    ("numpy", "np.abs", "np.ndarray"),
  ):
    engine = ASTEngine.from_options(source="torch", target=target_fw, strict_mode=False)
    res = engine.run(torch_code)
    assert "flax" not in res.code
    assert "nnx" not in res.code
    assert EscapeHatch.START_MARKER in res.code
    assert "# Hint:" in res.code
    assert expected_math in res.code
    assert expected_type in res.code
    assert "import torch.nn as nn" in res.code
    assert isinstance(res.outcome, DegradedWithEscapeHatches)
    assert res.outcome.hatch_count >= 2
    ast.parse(res.code)


def test_flax_nnx_to_jax_and_numpy_wraps_stateful_and_keeps_rngs_defined() -> None:
  """Verify ``flax_nnx -> jax/numpy`` strips ``nnx.Module`` base, preserves ``rngs`` param, and wraps layers."""
  flax_code = """from flax import nnx
import jax.numpy as jnp

class FlaxBlock(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(10, 5, rngs=rngs)

    def __call__(self, x):
        return jnp.abs(x)
"""
  for target_fw, expected_math in (("jax", "jnp.abs"), ("numpy", "np.abs")):
    engine = ASTEngine.from_options(source="flax_nnx", target=target_fw, strict_mode=False)
    res = engine.run(flax_code)
    assert "class FlaxBlock:" in res.code
    assert "class FlaxBlock(nnx.Module)" not in res.code
    assert "def __init__(self, rngs):" in res.code
    assert "nnx.Rngs" not in res.code
    assert EscapeHatch.START_MARKER in res.code
    assert expected_math in res.code
    ast.parse(res.code)


def test_rdna_and_ir_to_jax_and_numpy_emit_zero_flax_nnx() -> None:
  """Verify ISA (``rdna``) and ``ir`` compilation to ``jax`` and ``numpy`` emit zero ``flax.nnx``."""
  rdna_code = """; RDNA Code Generation Initialized (Arch: gfx1030)
; Input x -> v0
; BEGIN Linear (fc1)
v_mov_b32 v1, 0
s_mov_b32 s0, 0
L_GEMM_fc1:
global_load_dword v2, [v4], off
global_load_dword v3, [v5], off
s_waitcnt vmcnt(0)
v_fmac_f32 v1, v2, v3
s_add_i32 s0, s0, 1
s_cmp_lt_i32 s0, 8
s_cbranch_scc1 L_GEMM_fc1
; END Linear (fc1)
; Return: v1
"""
  for target_fw in ("jax", "numpy"):
    res = ASTEngine.from_options(source="rdna", target=target_fw).run(rdna_code)
    assert "flax" not in res.code
    assert "nnx" not in res.code
    assert EscapeHatch.START_MARKER in res.code
    ast.parse(res.code)

  # Pure-math LogicalGraph -> pure top-level `def forward(x):` without OOP class wrapper
  math_graph = LogicalGraph(
    name="PureMath",
    nodes={
      "x": LogicalNode(id="x", op_type="Input", attributes={"name": "x"}),
      "a1": LogicalNode(id="a1", op_type="abs"),
      "out": LogicalNode(id="out", op_type="Output"),
    },
    edges=[LogicalEdge("x", "a1"), LogicalEdge("a1", "out")],
  )
  sem = SemanticsManager()
  for target_fw, expected_calls in (("jax", ("jnp.abs", "jax.lax.abs")), ("numpy", ("np.abs", "numpy.abs"))):
    py_code = PythonBackend(framework=target_fw, semantics=sem).compile(math_graph)
    assert "class " not in py_code
    assert "flax" not in py_code
    assert "nnx" not in py_code
    assert "def forward(x):" in py_code
    assert any(call in py_code for call in expected_calls)
    ast.parse(py_code)


def test_runtime_config_flavour_parent_validation_and_cli_flags(tmp_path: Path) -> None:
  """Verify stale ``flax_nnx`` flavour cannot override ``numpy``/``torch`` and CLI ``--target-flavour`` works.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  cfg_mismatch = RuntimeConfig(
    source_framework="torch",
    target_framework="numpy",
    source_flavour="flax_nnx",
    target_flavour="flax_nnx",
  )
  assert cfg_mismatch.source_flavour is None
  assert cfg_mismatch.target_flavour is None
  assert cfg_mismatch.effective_source == "torch"
  assert cfg_mismatch.effective_target == "numpy"

  cfg_root_as_flavour = RuntimeConfig(
    source_framework="jax",
    target_framework="jax",
    source_flavour="torch",
    target_flavour="   ",
  )
  assert cfg_root_as_flavour.source_flavour is None
  assert cfg_root_as_flavour.target_flavour is None

  loaded_mismatch = RuntimeConfig.load(
    RuntimeConfigOverrides(source="torch", target="numpy", target_flavour="flax_nnx", search_path=tmp_path)
  )
  assert loaded_mismatch.effective_target == "numpy"

  src_file = tmp_path / "math_fn.py"
  out_jax = tmp_path / "out_jax.py"
  out_nnx = tmp_path / "out_nnx.py"
  src_file.write_text(
    "import torch\nimport torch.nn as nn\nclass M(nn.Module):\n    def forward(self, x):\n        return torch.abs(x)\n",
    encoding="utf-8",
  )
  rc_jax = cli_main(["convert", str(src_file), "--source", "torch", "--target", "jax", "--out", str(out_jax)])
  assert rc_jax == 0
  assert "flax" not in out_jax.read_text(encoding="utf-8")

  rc_nnx = cli_main(
    [
      "convert",
      str(src_file),
      "--source",
      "torch",
      "--target",
      "jax",
      "--target-flavour",
      "flax_nnx",
      "--out",
      str(out_nnx),
    ]
  )
  assert rc_nnx == 0
  assert "nnx.Module" in out_nnx.read_text(encoding="utf-8")


def test_sphinx_ui_jax_flavour_dropdown_defaults_to_pure_jax_core() -> None:
  """Verify ``_render_flavour_dropdown`` prepends pure JAX option and ``scan_registry`` pairs neural presets."""
  hierarchy, examples_json, _tiers_json = scan_registry()
  assert "jax" in hierarchy

  dropdown_html = _render_flavour_dropdown("tgt", hierarchy, "jax")
  assert '<option value="" data-parent="jax" selected>None (JAX Core' in dropdown_html

  import json

  examples = json.loads(examples_json)
  if "flax_nnx_tier2_neural" in examples:
    assert examples["flax_nnx_tier2_neural"]["tgtFw"] != "numpy"


def test_remaining_coverage_edges_for_100_percent() -> None:
  """Cover remaining edge branches across `init.py`, `engine.py`, `hooks.py`, `structure.py`, and `registry.py`."""
  from unittest.mock import patch

  from ml_switcheroo_ir.schema.ghost import SemanticTier

  from ml_switcheroo.core.compiler.backends.python_strategies.init import _remap_layer_init_attrs
  from ml_switcheroo.core.hooks import HookContext
  from ml_switcheroo.core.rewriter.context import RewriterContext
  from ml_switcheroo.core.rewriter.passes.api import ApiTransformer
  from ml_switcheroo.core.rewriter.passes.structure import StructuralTransformer
  from ml_switcheroo.frameworks.base import RegisteredAdapterObject
  from ml_switcheroo.semantics.index_builder import IndexBuilder
  from ml_switcheroo.semantics.registry_loader import RegistryLoader
  from ml_switcheroo.sphinx_ext.registry import _framework_supports_neural, _resolve_default_target

  # 1. `python_strategies/init.py` branch `230->238` (`std_key not in arg_map`)
  remapped = _remap_layer_init_attrs({"arg_0": 16, "arg_1": 32}, {"out_f": "units"}, ["in_f", "out_f"])
  assert remapped == {"arg_0": 16, "units": 32}

  # 2. `engine.py` exception guards on `InitializationTracker` and `analyze_purity`
  with (
    patch("ml_switcheroo.analysis.lifecycle.InitializationTracker", side_effect=RuntimeError("tracker boom")),
    patch("ml_switcheroo.analysis.purity.analyze_purity", side_effect=RuntimeError("purity boom")),
  ):
    res_eng = ASTEngine.from_options(source="torch", target="jax").run("x = 1\n")
    assert res_eng.success is True

  # 3. `hooks.py` lazy `_metadata is None` initialization
  h_ctx = HookContext(semantics=None, config=RuntimeConfig())
  h_ctx._metadata = None
  assert h_ctx.metadata == {}

  # 4. `api_helpers.py` `MappingResolver.get_mapping` unqualified local identifier guard
  sem = SemanticsManager()
  api_tr = ApiTransformer(RewriterContext(sem, RuntimeConfig(source_framework="torch", target_framework="jax")))
  assert api_tr.resolver.get_mapping("local_var") is None

  # 5. `structure.py` `target_base is None` with `"neural"` tier (`607`) and `fallback_magic_injection` (`735`)
  from ml_switcheroo.semantics.schema import StructuralTraits

  custom_sem = SemanticsManager()
  custom_sem.framework_configs["ir"] = {
    "tiers": ["neural"],
    "traits": {
      "module_base": None,
      "fallback_magic_injection": ["rngs", "Rngs"],
    },
  }
  if "ir" in custom_sem.framework_traits:
    custom_sem.framework_traits["ir"].tiers = [SemanticTier.NEURAL]
    custom_sem.framework_traits["ir"].traits = StructuralTraits(
      module_base=None,
      fallback_magic_injection=("rngs", "Rngs"),
    )
  st_ctx = RewriterContext(
    custom_sem,
    RuntimeConfig(source_framework="torch", target_framework="ir"),
  )
  st_ctx.alias_map["nn"] = "torch.nn"
  st_out = cst.parse_module("class M(nn.Module):\n    def __init__(self):\n        pass\n").visit(
    StructuralTransformer(st_ctx)
  )
  assert "class M(nn.Module):" in st_out.code
  assert "rngs: Rngs" in st_out.code

  multi_base_res = ASTEngine.from_options(source="torch", target="jax").run(
    "import torch.nn as nn\nclass Multi(OtherBase, nn.Module):\n    pass\n"
  )
  assert "class Multi(OtherBase):" in multi_base_res.code

  # 6. `index_builder.py` raw dict `.initializers.` priority penalty
  raw_prio = IndexBuilder._get_priority(
    "zeros",
    {"variants": {"flax_nnx": {"api": "jax.nn.initializers.zeros"}}},
    "neural",
    {},
  )
  assert raw_prio < 0

  # 7. `registry_loader.py` empty `supported_tiers` (`tiers == []`) with `typed_fw` present and `None`
  class _EmptyTiersAdapter(RegisteredAdapterObject):
    """Minimal adapter stub exposing empty `supported_tiers`."""

    @property
    def supported_tiers(self) -> list[SemanticTier]:
      """Return empty tier list.

      Returns:
          Empty list.
      """
      return []

  empty_mgr = SemanticsManager(load_defaults=False)
  empty_mgr.framework_configs["empty_fw"] = {"tiers": ["array"]}
  loader = RegistryLoader(empty_mgr)
  loader._load_adapter_traits("empty_fw", _EmptyTiersAdapter())
  assert "tiers" not in empty_mgr.framework_configs["empty_fw"]
  with patch.object(loader, "_ensure_typed_framework_traits", return_value=None):
    loader._load_adapter_traits("empty_fw", _EmptyTiersAdapter())

  # 8. `sphinx_ext/registry.py` `_framework_supports_neural` and `_resolve_default_target` branches
  assert _framework_supports_neural("jax", {}, None) is True
  assert (
    _framework_supports_neural(
      "jax",
      {"jax": [{"key": "pure_sub", "name": "Pure"}]},
      {"jax": ["array"], "pure_sub": ["array"]},
    )
    is False
  )
  hier = {"parent_fw": [{"key": "", "name": "Blank"}, {"key": "sub_a", "name": "Sub A"}]}
  assert _resolve_default_target(
    "torch",
    None,
    None,
    ["torch", "parent_fw"],
    hier,
    required_tier="neural",
    tier_metadata={"parent_fw": ["neural"], "sub_a": ["neural"]},
  ) == ("parent_fw", "sub_a")
  assert _resolve_default_target(
    "torch",
    None,
    None,
    ["torch", "parent_fw"],
    {"parent_fw": [{"key": "sub_ext", "name": "Sub Ext"}]},
    required_tier="extras",
    tier_metadata={"parent_fw": ["extras"], "sub_ext": ["extras"]},
  ) == ("parent_fw", "sub_ext")
  assert _resolve_default_target(
    "torch",
    None,
    None,
    ["torch", "parent_fw"],
    {"parent_fw": [{"key": "sub_math", "name": "Sub Math"}]},
    required_tier="neural",
    tier_metadata={"parent_fw": ["neural"], "sub_math": ["array"]},
  ) == ("parent_fw", "sub_math")
