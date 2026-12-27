"""Phase 3 regression tests for Python rewriter, ODL parity, and SymbolTable method resolution."""

from __future__ import annotations

import ast

import libcst as cst
import pytest

from ml_switcheroo.core.compiler.backends.python import PythonBackend
from ml_switcheroo.core.compiler.backends.python_strategies.forward import build_forward
from ml_switcheroo.core.compiler.ir import LogicalEdge, LogicalGraph, LogicalNode
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.semantics.manager import SemanticsManager, clear_semantics_cache
from scripts.hydrate_odl_signatures import clean_variant_args


@pytest.fixture(scope="module", autouse=True)
def _clear_cache() -> None:
  """Reset semantics cache before each test."""
  clear_semantics_cache()


def test_local_model_variable_never_collides_with_odl_model() -> None:
  """Verify bare local variable calls ``model(x)``, ``layer(x)``, ``add(x)`` never collide with ODL keys."""
  code = """import torch

def run_inference(model, layer, step, x):
    h = layer(x)
    out = model(h)
    return step(torch.abs(out))
"""
  for target_fw in ("jax", "flax_nnx", "keras", "numpy"):
    res = ASTEngine.from_options(source="torch", target=target_fw).run(code)
    assert "dump_patches" not in res.code
    assert "nnx.Module(" not in res.code
    assert "h = layer(x)" in res.code
    assert "out = model(h)" in res.code
    assert "step(" in res.code
    ast.parse(res.code)


def test_relu_does_not_inject_pytorch_inplace_false() -> None:
  """Verify ``F.relu(x)`` never injects unsupported ``inplace=False`` on target frameworks."""
  code = """import torch.nn.functional as F

def act(x):
    return F.relu(x)
"""
  for target_fw in ("jax", "flax_nnx", "keras", "tensorflow", "mlx", "numpy"):
    res = ASTEngine.from_options(source="torch", target=target_fw).run(code)
    assert "inplace" not in res.code
    ast.parse(res.code)


def test_linear_to_keras_and_tensorflow_dense_emits_units_keyword() -> None:
  """Verify ``nn.Linear(10, 5)`` becomes ``Dense(units=5)`` on Keras and TensorFlow."""
  code = """import torch
import torch.nn as nn

class TinyLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 5)

    def forward(self, x):
        return self.fc(x)
"""
  keras_res = ASTEngine.from_options(source="torch", target="keras").run(code)
  assert "Dense(units=5)" in keras_res.code
  assert "Dense(10, 5)" not in keras_res.code
  ast.parse(keras_res.code)

  tf_res = ASTEngine.from_options(source="torch", target="tensorflow").run(code)
  assert "class TinyLinear(tf.keras.layers.Layer):" in tf_res.code or "class TinyLinear(layers.Layer):" in tf_res.code
  assert "Dense(units=5)" in tf_res.code
  assert "Dense(10, 5)" not in tf_res.code
  ast.parse(tf_res.code)


def test_torch_zeros_and_ones_resolve_to_array_api_not_initializers() -> None:
  """Verify ``torch.zeros(5)`` and ``torch.ones(5)`` map to Array API ops rather than ``initializers.*``."""
  code = """import torch

def alloc():
    a = torch.zeros(5)
    b = torch.ones(5)
    return a + b
"""
  for target_fw, expected_token in (
    ("jax", "jnp.zeros(5)"),
    ("numpy", "np.zeros(5)"),
    ("keras", "ops.zeros(5)"),
    ("tensorflow", "tf.zeros(5)"),
  ):
    res = ASTEngine.from_options(source="torch", target=target_fw).run(code)
    assert "initializers" not in res.code
    assert expected_token in res.code
    ast.parse(res.code)


def test_flax_nnx_to_paxml_setup_strips_rngs() -> None:
  """Verify ``flax_nnx -> paxml`` strips ``rngs=rngs`` inside renamed ``def setup(self):``."""
  flax_code = """from flax import nnx

class Block(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.fc = nnx.Linear(8, 4, rngs=rngs)

    def __call__(self, x):
        return self.fc(x)
"""
  res = ASTEngine.from_options(source="flax_nnx", target="paxml").run(flax_code)
  assert "def setup(self" in res.code
  assert "rngs=rngs" not in res.code
  ast.parse(res.code)


def test_symbol_table_method_resolution_backward_step_and_register_buffer() -> None:
  """Verify ``SymbolTable`` resolves ``loss.backward()``, ``optimizer.step()``, and ``self.register_buffer()``."""
  buf_code = """import torch
import torch.nn as nn

class BufNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.zeros(4))

    def forward(self, x):
        return x
"""
  nnx_res = ASTEngine.from_options(source="torch", target="flax_nnx").run(buf_code)
  assert "BatchStat" in nnx_res.code
  ast.parse(nnx_res.code)

  train_code = """import torch
import torch.optim as optim

def train_step(params, x: torch.Tensor):
    optimizer = optim.Adam(params, lr=0.001)
    optimizer.zero_grad()
    loss = torch.abs(x)
    loss.backward()
    optimizer.step()
    optimizer.state_dict()
"""
  jax_res = ASTEngine.from_options(source="torch", target="jax").run(train_code)
  assert EscapeHatch.START_MARKER in jax_res.code
  assert jax_res.code.count(EscapeHatch.START_MARKER) >= 1
  ast.parse(jax_res.code)


def test_python_backend_forward_dedups_arg0_and_remaps_layer_init_keywords() -> None:
  """Verify ``PythonBackend`` avoids ``relu(x, x)`` and remaps ``Linear`` init keywords on Keras."""
  backend = PythonBackend("keras", semantics=SemanticsManager())
  nodes = [
    LogicalNode(id="x", op_type="Input", attributes={"name": "x"}),
    LogicalNode(id="r1", op_type="relu", attributes={"arg_0": "x"}),
    LogicalNode(id="out", op_type="Output"),
  ]
  fwd = build_forward(nodes, backend.framework, backend.semantics, backend.traits, backend)
  fwd_code = cst.Module(body=[fwd]).code
  assert "(x, x)" not in fwd_code

  graph = LogicalGraph(
    name="KerasDense",
    nodes={
      "x": LogicalNode(id="x", op_type="Input", attributes={"name": "x"}),
      "fc": LogicalNode(id="fc", op_type="Linear", attributes={"arg_0": "10", "arg_1": "5"}),
      "out": LogicalNode(id="out", op_type="Output"),
    },
    edges=[LogicalEdge("x", "fc"), LogicalEdge("fc", "out")],
  )
  compiled = backend.compile(graph)
  assert "units=5" in compiled


def test_clean_variant_args_filters_unrecognized_target_names() -> None:
  """Verify ``clean_variant_args`` drops target parameter names absent from snapshot parameters."""
  cleaned = clean_variant_args(
    {"input": "x", "hallucinated": "not_in_sig"},
    [{"name": "x"}],
  )
  assert cleaned == {"input": "x"}
