"""Phase 7 verification tests across CLI harvest, ingestion grounding, live scanners, weights, tracing, and harnesses."""

from __future__ import annotations

import ast
import importlib
import json
import subprocess
import sys
import types
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import libcst as cst
import pytest
from ml_switcheroo_ir import LogicalNode, Ok
from pydantic import JsonValue

import ml_switcheroo.frameworks.torch as torch_fw_mod
from ml_switcheroo.cli.__main__ import _build_parser
from ml_switcheroo.cli.handlers.completion import (
  generate_bash_completion,
  generate_fish_completion,
  generate_zsh_completion,
)
from ml_switcheroo.cli.handlers.convert_weights import WeightScriptGenerator
from ml_switcheroo.cli.handlers.harvest import (
  handle_harvest,
  harvest_mappings_from_paths,
  harvest_monadic,
  render_harvested_odl_yaml,
)
from ml_switcheroo.cli.handlers.suggest import _build_header
from ml_switcheroo.config import VALID_INTERMEDIATE_FORMATS, ExecutionBackend, RuntimeConfig
from ml_switcheroo.core.compiler.ir import LogicalGraph
from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.core.ir_bridge.lowering import _build_fallback_vjp_graph
from ml_switcheroo.core.ir_bridge.proxy_tracing import _eval_proxy_ast_expr, _ProxyTensorProtocol
from ml_switcheroo.core.monad import run_unit_compile_m
from ml_switcheroo.core.runtime_tensor import OnDeviceTraceTensor
from ml_switcheroo.core.runtime_tracing.autodiff import _synthesize_fallback_kernels
from ml_switcheroo.core.runtime_tracing.symbolic_executor import _ForwardSymbolicExecutor
from ml_switcheroo.exceptions import GraphExtractionError
from ml_switcheroo.frameworks.flax_nnx import FlaxNNXAdapter
from ml_switcheroo.frameworks.jax import JaxCoreAdapter
from ml_switcheroo.frameworks.keras import KerasAdapter
from ml_switcheroo.frameworks.mlx_io import MlxIOMixin
from ml_switcheroo.frameworks.paxml import PaxmlAdapter
from ml_switcheroo.frameworks.tensorflow import TensorFlowAdapter
from ml_switcheroo.frameworks.torch import TorchAdapter, _scan_torch_module_classes
from ml_switcheroo.generated_tests.generator import _build_comparison_section
from ml_switcheroo.importers.stablehlo_reader import StableHloSpecImporter
from ml_switcheroo.ingestion.verified_pipeline import run_verified_pipeline
from ml_switcheroo.ingestion.visitors import ASTNormalizer
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.testing.fuzzer.generators import generate_symbolic_callable
from ml_switcheroo.testing.harness_generator import HarnessGenerator
from ml_switcheroo.testing.patcher import patch_json_spec
from ml_switcheroo.testing.runner import EquivalenceRunner


def test_harvest_ast_overlay_dry_run_and_cli_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  """Verify `harvest.py` extracts real AST cross-framework comparisons, writes YAML, and honors `dry_run`.

  Args:
      tmp_path: Temporary test workspace path.
      capsys: Pytest stdout/stderr capture fixture.
  """
  missing_res = run_unit_compile_m(harvest_monadic(str(tmp_path / "does_not_exist")))
  assert missing_res.outcome.is_err()

  test_py = tmp_path / "test_manual_ops.py"
  test_py.write_text(
    "import numpy as np\n"
    "import torch\n"
    "import jax.numpy as jnp\n"
    "import tensorflow as tf\n"
    "import unknown_third_party\n"
    "from flax import nnx\n"
    "from unknown_pkg import foo\n"
    "from torch.nn import functional as F\n"
    "\n"
    "TOP_CONST = 1\n"
    "\n"
    "def test_sin_and_relu():\n"
    "    x_t = torch.tensor([1.0, 2.0])\n"
    "    x_j = jnp.array([1.0, 2.0])\n"
    "    y_t = torch.sin(x_t + 1, out=None, **kw)\n"
    "    y_j = jnp.sin(x_j)\n"
    "    np.testing.assert_allclose(np.asarray(y_t.detach().cpu().numpy()), np.asarray(y_j))\n"
    "    np.testing.assert_allclose(np.asarray(123), np.asarray(456))\n"
    "    assert F.relu(1.0) == tf.nn.relu(1.0)\n"
    "    assert bare_call(1.0) == other_pkg.fn(1.0)\n"
    "    assert (1)() == (2)()\n"
    "    assert 1 == 2\n"
    "    assert torch.cos(1.0) == torch.sin(1.0)\n"
    "    assert torch.cos() == jnp.cos()\n",
    encoding="utf-8",
  )
  bad_py = tmp_path / "test_malformed.py"
  bad_py.write_text("def broken(:\n", encoding="utf-8")

  mappings = harvest_mappings_from_paths(tmp_path)
  op_names = {m.operation for m in mappings}
  assert {"Sin", "Relu", "Cos"} <= op_names
  yaml_str = render_harvested_odl_yaml(mappings)
  assert 'api: "torch.sin"' in yaml_str
  assert 'api: "jax.numpy.sin"' in yaml_str
  assert render_harvested_odl_yaml([]) == "{}\n"

  out_yaml = tmp_path / "out" / "harvested.yaml"
  assert handle_harvest(Namespace(path=test_py, out=str(out_yaml), dry_run=True)) == 0
  assert not out_yaml.exists()
  assert "[dry-run]" in capsys.readouterr().out

  assert handle_harvest(Namespace(path=test_py, out=out_yaml, dry_run=False)) == 0
  assert out_yaml.exists()
  assert "Sin:" in out_yaml.read_text(encoding="utf-8")
  assert handle_harvest(Namespace(path=test_py, out="", dry_run=False)) == 0
  assert handle_harvest(Namespace(path=test_py)) == 0


def test_verified_pipeline_odl_grounding_visitors_and_cli_metadata() -> None:
  """Verify `verified_pipeline` ODL grounding, `ASTNormalizer`, `StableHloSpecImporter`, and CLI metadata."""
  res = run_verified_pipeline("import torch\ny = jnp.abs(x)\nz = custom_lib.unmapped_op(y)\nbare_fn(z)\n1().attr()\n")
  assert isinstance(res, Ok)
  assert "jax.numpy.abs" in res.value.grounded_symbols
  assert "custom_lib.unmapped_op" in res.value.unmatched_symbols
  assert res.value.structural_normalized is True

  with patch("libcst.parse_module", side_effect=cst.ParserSyntaxError("bad", lines=[""], raw_line=1, raw_column=1)):
    res_cst_err = run_verified_pipeline("x = 1")
  assert isinstance(res_cst_err, Ok)
  assert res_cst_err.value.structural_normalized is False

  norm = ASTNormalizer(alias_map={"jnp": "jax_numpy", "same": "same"})
  rewritten = cst.parse_module("y = jnp.abs(same)\n").visit(norm).code
  assert "jax_numpy.abs(same)" in rewritten

  imp = StableHloSpecImporter()
  acc: dict[str, dict[str, JsonValue]] = {}
  for legacy_name, expected_api in (
    ("Add", "stablehlo.add"),
    ("Sub", "stablehlo.subtract"),
    ("Mul", "stablehlo.multiply"),
    ("Div", "stablehlo.divide"),
    ("Pow", "stablehlo.power"),
    ("Abs", "stablehlo.abs"),
  ):
    imp._finalize_op(acc, legacy_name, {"description": ["d"]})
    variants_val = acc[legacy_name]["variants"]
    assert isinstance(variants_val, dict)
    shlo_val = variants_val["stablehlo"]
    assert isinstance(shlo_val, dict)
    assert shlo_val["api"] == expected_api

  parser = _build_parser()
  parsed = parser.parse_args(["convert", "in.py", "--intermediate", "stablehlo"])
  assert parsed.intermediate in VALID_INTERMEDIATE_FORMATS
  for script in (generate_bash_completion(), generate_zsh_completion(), generate_fish_completion()):
    assert "gen-weight-script" in script
  bash_comp = generate_bash_completion()
  assert "stablehlo" in bash_comp
  assert "tikz" not in bash_comp
  header = _build_header("{}")
  assert 'numpy:\n    api: "numpy.abs"' in header
  assert "NumPy.abs" not in header


def test_live_scanners_harness_rng_and_weight_layout_composition(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify live `_scan_*` scanners, harness RNG error paths, MLX/TF IO fixes, and 2-hop NHWC->NHWC identity.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  assert _scan_torch_module_classes(None, "torch.nn", lambda _n: True) == []

  class _FakeLinear:
    """Stub `Linear` layer class for live module scanner verification."""

  class _FakeOther:
    """Stub `Other` class for live module scanner filter verification."""

  class _FakePrivate:
    """Stub `_Private` class for live module scanner private-name skip verification."""

  fake_torch_nn = types.ModuleType("fake_torch_nn")
  monkeypatch.setattr(fake_torch_nn, "Linear", _FakeLinear, raising=False)
  monkeypatch.setattr(fake_torch_nn, "Other", _FakeOther, raising=False)
  monkeypatch.setattr(fake_torch_nn, "_Private", _FakePrivate, raising=False)
  monkeypatch.setattr(fake_torch_nn, "not_a_type", 123, raising=False)
  scanned_torch = _scan_torch_module_classes(fake_torch_nn, "torch.nn", lambda n: n == "Linear")
  assert [g.api_path for g in scanned_torch] == ["torch.nn.Linear"]
  with patch("ml_switcheroo.frameworks.torch.inspect.getmembers", side_effect=RuntimeError("boom")):
    assert _scan_torch_module_classes(torch_fw_mod, "torch.nn", lambda _n: True) == []

  jax_adp = JaxCoreAdapter()
  assert "mock_jax_key" not in jax_adp.get_harness_init_code()
  assert "mock_flax_rngs" not in FlaxNNXAdapter().get_harness_init_code()
  assert "mock_jax_key" not in PaxmlAdapter().get_harness_init_code()

  fake_optax = types.ModuleType("fake_optax")
  monkeypatch.setattr(fake_optax, "l2_loss", lambda x: x, raising=False)
  monkeypatch.setattr(fake_optax, "adam", lambda lr: lr, raising=False)
  monkeypatch.setattr(fake_optax, "_priv_loss", lambda x: x, raising=False)
  fake_jnn = types.ModuleType("fake_jnn")
  monkeypatch.setattr(fake_jnn, "relu", lambda x: x, raising=False)
  with patch(
    "ml_switcheroo.frameworks.jax.importlib.import_module",
    side_effect=lambda name: fake_optax if name == "optax" else fake_jnn,
  ):
    assert [g.api_path for g in jax_adp._scan_optax_losses()] == ["optax.l2_loss"]
    assert [g.api_path for g in jax_adp._scan_optax_optimizers()] == ["optax.adam"]
    assert [g.api_path for g in jax_adp._scan_jax_activations()] == ["jax.nn.relu"]

  with patch("ml_switcheroo.frameworks.jax.importlib.import_module", side_effect=ImportError("no optax")):
    assert jax_adp._scan_optax_losses() == []
    assert jax_adp._scan_optax_optimizers() == []
    assert jax_adp._scan_jax_activations() == []

  keras_adp = KerasAdapter()
  assert keras_adp._scan_module(None, "keras.ops") == []
  fake_k_mod = types.ModuleType("fake_keras_sub")

  class _FakeLayer:
    """Stub layer class."""

  def fake_fn() -> int:
    """Return 1.

    Returns:
        Integer 1.
    """
    return 1

  monkeypatch.setattr(fake_k_mod, "Dense", _FakeLayer, raising=False)
  monkeypatch.setattr(fake_k_mod, "Blocked", _FakeLayer, raising=False)
  monkeypatch.setattr(fake_k_mod, "_private", fake_fn, raising=False)
  monkeypatch.setattr(fake_k_mod, "relu", fake_fn, raising=False)
  cls_refs = keras_adp._scan_module(fake_k_mod, "keras.layers", kind="class", block_list={"Blocked"})
  assert [r.api_path for r in cls_refs] == ["keras.layers.Dense"]
  fn_refs = keras_adp._scan_module(fake_k_mod, "", kind="function")
  assert [r.api_path for r in fn_refs] == ["relu"]
  with patch("ml_switcheroo.frameworks.keras.inspect.getmembers", side_effect=RuntimeError("boom")):
    assert keras_adp._scan_module(fake_k_mod, "keras.ops") == []

  # MLX single-array `.npy` wrapping & TensorFlow `.npz` weight save code
  assert '{"array": loaded}' in MlxIOMixin().get_weight_load_code("p")
  tf_save = TensorFlowAdapter().get_weight_save_code("my_weights", "out_npz")
  assert "WARNING: Saving raw dictionary" in tf_save
  assert "np.savez(out_npz" in tf_save
  assert "my_weights.items()" in tf_save

  # 2-hop WeightScriptGenerator layout composition: NHWC (`flax_nnx`) -> NHWC (`keras`) MUST be identity (`perm=None`)!
  sem = SemanticsManager(load_defaults=False)
  conv_raw: dict[str, JsonValue] = {
    "operation": "Conv2d",
    "std_args": ["weight"],
    "variants": {
      "flax_nnx": {"api": "flax.nnx.Conv", "args": {"weight": "kernel"}, "layout_map": {"weight": "OIHW->HWIO"}},
      "keras": {"api": "keras.layers.Conv2D", "args": {"weight": "kernel"}, "layout_map": {"weight": "OIHW->HWIO"}},
      "torch": {"api": "torch.nn.Conv2d", "args": {"weight": "weight"}},
    },
  }
  sem.data["Conv2d"] = conv_raw
  sem.operations["Conv2d"] = OperationDef.model_validate(conv_raw)
  sem._reverse_index["Conv2d"] = ("Conv2d", conv_raw)
  sem._typed_reverse_index["Conv2d"] = ("Conv2d", sem.operations["Conv2d"])

  nhwc_to_nhwc = WeightScriptGenerator(
    sem, RuntimeConfig(source_framework="jax", source_flavour="flax_nnx", target_framework="keras")
  )
  rules_same = nhwc_to_nhwc._flatten_mapping_rules({"conv": LogicalNode("conv", "Conv2d")})
  weight_rule_same = next(r for r in rules_same if r["src_suffix"] == "kernel")
  assert weight_rule_same["perm"] is None

  nhwc_to_nchw = WeightScriptGenerator(
    sem, RuntimeConfig(source_framework="jax", source_flavour="flax_nnx", target_framework="torch")
  )
  rules_flip = nhwc_to_nchw._flatten_mapping_rules({"conv": LogicalNode("conv", "Conv2d")})
  weight_rule_flip = next(r for r in rules_flip if r["src_suffix"] == "kernel")
  assert weight_rule_flip["perm"] == (3, 2, 0, 1)

  # Non-4D fallback canonical branch in `_resolve_physical_param_layout`
  assert WeightScriptGenerator._resolve_physical_param_layout(None, "unknown_fw", fallback_canonical="IO") == "IO"
  assert TorchAdapter() is not None


def test_symbolic_executor_proxy_tracing_and_fallback_diagnostics() -> None:
  """Verify `-=`, `*=`, `/=`, `@=`, `gelu`/`silu`/`elu`, comparisons, slicing, and proxy `BinOp` dispatch."""
  x_in = OnDeviceTraceTensor(shape=(2, 2), data=[-1.0, 2.0, 3.0, -4.0])
  mod = cst.parse_module(
    "def forward(x):\n"
    "    a = gelu(x)\n"
    "    b = silu(x)\n"
    "    c = elu(x)\n"
    "    y = x\n"
    "    y -= x\n"
    "    y += x\n"
    "    y *= x\n"
    "    y /= x\n"
    "    y @= x\n"
    "    y //= x\n"
    "    m1 = x >= 0.0\n"
    "    m2 = x <= 0.0\n"
    "    m3 = x == x\n"
    "    m4 = x != 0.0\n"
    "    row = y[-1]\n"
    "    sl = y[0:1]\n"
    "    return sl\n"
  )
  exec_inst = _ForwardSymbolicExecutor(declared_layers={}, input_tensors=[x_in], seed=7)
  out_t = exec_inst.execute_module(mod)
  assert out_t.shape == (1, 2)
  # Unlike ReLU, GELU(-1.0) < 0, SiLU(-1.0) < 0, ELU(-1.0) < 0!
  assert exec_inst.env["a"].data[0] < 0.0
  assert exec_inst.env["b"].data[0] < 0.0
  assert exec_inst.env["c"].data[0] < 0.0
  assert exec_inst.env["m3"].data == [1.0, 1.0, 1.0, 1.0]

  # Proxy AST BinOp dispatch
  env: dict[str, _ProxyTensorProtocol | int | float | str | bool | None] = {"a": 10, "b": 2}
  assert _eval_proxy_ast_expr(ast.parse("a - b", mode="eval").body, env) == 8
  assert _eval_proxy_ast_expr(ast.parse("a * b", mode="eval").body, env) == 20
  assert _eval_proxy_ast_expr(ast.parse("a / b", mode="eval").body, env) == 5.0
  assert _eval_proxy_ast_expr(ast.parse("a ** 3", mode="eval").body, env) == 1000
  with pytest.raises(GraphExtractionError):
    _eval_proxy_ast_expr(ast.parse("a << b", mode="eval").body, env)
  with pytest.raises(GraphExtractionError):
    _eval_proxy_ast_expr(ast.parse("foo()", mode="eval").body, env)

  # Symbolic executor scalar slice, shape[idx], chained tensor method, creation, and functional reshape branches
  exec_inst.env["scalar_t"] = OnDeviceTraceTensor(shape=(), data=[1.0])
  val_sh, op_sh = exec_inst._eval_expr(cst.parse_expression("a.shape[0]"))
  assert op_sh == "ShapeDim"
  assert val_sh.data == [2.0]
  val_sc_sl, op_sc_sl = exec_inst._eval_expr(cst.parse_expression("scalar_t[0:1]"))
  assert op_sc_sl == "Slice"
  assert val_sc_sl.shape == ()
  _, op_chain = exec_inst._eval_expr(cst.parse_expression("a.sub_attr.relu()"))
  assert op_chain == "relu"
  val_z, op_z = exec_inst._eval_expr(cst.parse_expression("zeros(2, 2)"))
  assert op_z == "zeros"
  assert val_z.shape == (2, 2)
  val_rs, op_rs = exec_inst._eval_expr(cst.parse_expression("reshape(a, 4)"))
  assert op_rs == "reshape"
  assert val_rs.shape == (4,)

  from ml_switcheroo.core.runtime_tracing.autodiff import (
    _execute_autodiff_strategy,
    _try_compiler_codegen,
  )

  probe_mod = types.ModuleType("probe_mod")
  assert (
    _execute_autodiff_strategy(
      "gradient_tape",
      OnDeviceTraceTensor(shape=(), data=[1.0]),
      {"tf_key": probe_mod},
      autodiff_module_key="tf_key",
    )
    == "gradient_tape"
  )
  empty_ad_mod = types.ModuleType("empty_ad")
  _real_imp_ad = importlib.import_module
  with patch(
    "importlib.import_module",
    side_effect=lambda name, *a, **kw: (
      empty_ad_mod
      if name in ("ml_switcheroo_compiler.transforms.autodiff", "ml_switcheroo_compiler.diagnostics.shape_debugger")
      else _real_imp_ad(name, *a, **kw)
    ),
  ):
    k_fwd, _, _ = _try_compiler_codegen(
      "def f(x):\n    return x + 1.0\n",
      RuntimeConfig(execution_backend=ExecutionBackend.WASM_SIMD),
      {"x": [2]},
    )
    assert k_fwd is not None
    assert "wasm_simd128.h" in k_fwd

  # Fallback diagnostic annotations in `autodiff.py` and `lowering.py`
  wat_fwd, _ = _synthesize_fallback_kernels(ExecutionBackend.WASM_SIMD, [2, 2], 0.5)
  wgsl_fwd, _ = _synthesize_fallback_kernels(ExecutionBackend.WEBGPU, [2, 2], 0.5)
  assert "[Switcheroo Diagnostic]" in wat_fwd
  assert "[Switcheroo Diagnostic]" in wgsl_fwd

  from ml_switcheroo_ir import DType

  fb_g = LogicalGraph(nodes={"x": LogicalNode("x", "Input", shape_metadata=(2,))})
  bwd_fb = _build_fallback_vjp_graph(fb_g, ["x"], DType.float32)
  assert bwd_fb.nodes["grad_loss"].attributes["fallback_vjp"] is True
  assert bwd_fb.nodes["grad_x"].attributes["fallback_vjp"] is True


def test_harness_module_classes_patcher_and_fuzzer_callable(tmp_path: Path) -> None:
  """Verify `< 2` framework `pytest.skip`, `Module` class harness verification, per-fw patcher, and fuzzer callables.

  Args:
      tmp_path: Temporary test workspace path.
  """
  # 1. `generated_tests/generator.py` emits `else: pytest.skip(...)` when `< 2` frameworks execute
  cmp_stmts = _build_comparison_section(
    return_type="Tensor",
    is_void=False,
    test_rtol=1e-3,
    test_atol=1e-4,
    exact_kw="exact=False",
    check_grads=False,
  )
  rendered_cmp = cst.Module(body=cmp_stmts).code
  assert "pytest.skip" in rendered_cmp

  # 2. `EquivalenceRunner`: 0 executed results when `_execute_api` crashes / produces nothing
  runner = EquivalenceRunner()
  ok_flag, msg = runner.verify({"numpy": {"api": "numpy.nonexistent_fn_xyz"}}, ["x"])
  assert ok_flag is False
  assert "Crash" in msg or "Failures" in msg

  # 3. `HarnessGenerator` verifies `Module` classes AND rejects `<SWITCHEROO_FAILED_TO_TRANS>` target files!
  src_cls_py = tmp_path / "src_mod.py"
  src_cls_py.write_text(
    "class Doubler:\n    def forward(self, x):\n        return x * 2\n",
    encoding="utf-8",
  )
  tgt_cls_py = tmp_path / "tgt_mod.py"
  tgt_cls_py.write_text(
    "class Doubler:\n    def __call__(self, x):\n        return x + x\n",
    encoding="utf-8",
  )
  harness_py = tmp_path / "verify_cls.py"
  HarnessGenerator().generate(src_cls_py, tgt_cls_py, harness_py, "numpy", "numpy")
  proc = subprocess.run([sys.executable, str(harness_py)], capture_output=True, text=True, check=False)
  assert proc.returncode == 0
  assert "✅ Doubler: Match" in proc.stdout

  escaped_tgt = tmp_path / "tgt_escaped.py"
  escaped_tgt.write_text("# <SWITCHEROO_FAILED_TO_TRANS>\nx = 1\n# </SWITCHEROO_FAILED_TO_TRANS>\n", encoding="utf-8")
  harness_esc = tmp_path / "verify_esc.py"
  HarnessGenerator().generate(src_cls_py, escaped_tgt, harness_esc, "numpy", "numpy")
  proc_esc = subprocess.run([sys.executable, str(harness_esc)], capture_output=True, text=True, check=False)
  assert proc_esc.returncode == 1
  assert "SWITCHEROO_FAILED_TO_TRANS" in proc_esc.stdout

  # 4. `patch_json_spec` writes per-framework variant tolerances
  spec_json = tmp_path / "spec.json"
  spec_json.write_text(json.dumps({"Sin": {"variants": {"jax": {"api": "jax.numpy.sin"}}}}), encoding="utf-8")
  assert patch_json_spec(spec_json, "Sin", "jax", 0.05) is True
  assert patch_json_spec(spec_json, "Sin", "unlisted_fw", 0.05) is True
  patched = json.loads(spec_json.read_text(encoding="utf-8"))
  assert patched["Sin"]["variants"]["jax"]["test_rtol"] == 0.05
  assert patched["Sin"]["variants"]["jax"]["test_atol"] == 0.05

  # 5. `generate_symbolic_callable` honors `return_type` constraints
  assert generate_symbolic_callable({"return_type": "bool"})(5) is True
  assert generate_symbolic_callable({"return_type": "int"})(3.9) == 3
  assert generate_symbolic_callable({"return_type": "int"})("non_num") == 0
  assert generate_symbolic_callable({"return_type": "float"})(3) == 3.0
  assert generate_symbolic_callable({"return_type": "float"})("keep") == "keep"
  assert generate_symbolic_callable({"return_type": "str"})(99) == "99"
  assert generate_symbolic_callable({"return_type": "custom"})(7) == 7

  # 6. `adapt_dialect_tensor` Err fallback & `cli.__main__.main` verified-ingest without griffe_note
  import numpy as np
  from ml_switcheroo_ir import Err as IrErr

  from ml_switcheroo.cli.__main__ import main as cli_main
  from ml_switcheroo.ingestion.verified_pipeline import VerifiedIngestionSummary

  arr2d = np.ones((2, 3), dtype=np.float32)
  with patch(
    "ml_switcheroo.frameworks.dialect_contracts.convert_tensor_between_dialects",
    return_value=IrErr("bad"),
  ):
    out_arr = runner.align_dialect_tensor("torch", "flax_nnx", arr2d)
    assert out_arr is arr2d

  ing_py = tmp_path / "ing.py"
  ing_py.write_text("x = 1\n", encoding="utf-8")
  with patch(
    "ml_switcheroo.ingestion.verified_pipeline.run_verified_pipeline",
    return_value=Ok(VerifiedIngestionSummary(ast_nodes=1, griffe_analysis=True, griffe_note=None)),
  ):
    assert cli_main(["verified-pipeline", str(ing_py)]) == 0
