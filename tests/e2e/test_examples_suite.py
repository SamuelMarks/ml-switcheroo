"""Test suite for the Examples Suite module."""

import ast
import pathlib
from pathlib import Path

import pytest
from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.manager import SemanticsManager

EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


def _load_files() -> list[Path]:
  """Execute `EXAMPLES_DIR.exists` to support load files in examples suite tests.

  Returns:
      Resulting `list[Path]` from load files.
  """
  if not EXAMPLES_DIR.exists():
    return []
  return sorted(list(EXAMPLES_DIR.glob("*.py")))


class MockBidirectionalSemantics(SemanticsManager):
  """Test double `MockBidirectionalSemantics` used in examples suite tests."""

  def __init__(self) -> None:
    """Initializes the MockBidirectionalSemantics instance."""
    super().__init__(load_defaults=False)
    self.import_data: dict[str, RuntimeTensorOrValue] = {}
    self.framework_configs = {
      "jax": {
        "traits": {
          "module_base": "flax.nnx.Module",
          "forward_method": "__call__",
          "inject_magic_args": [["rngs", "flax.nnx.Rngs"]],
          "requires_super_init": False,
        },
        "stateful_call": {"method": "apply", "prepend_arg": "variables"},
      },
      "torch": {
        "traits": {
          "module_base": "torch.nn.Module",
          "forward_method": "forward",
          "strip_magic_args": ["rngs"],
          "requires_super_init": True,
          "lifecycle_strip_methods": ["to", "cuda", "cpu", "detach"],
        }
      },
      "keras": {"traits": {"module_base": "keras.Model", "forward_method": "call", "requires_super_init": True}},
    }
    self._add_op("abs", ["x"], torch="torch.abs", jax="jax.numpy.abs", keras="keras.ops.abs")
    self._add_op("mean", ["x"], torch="torch.mean", jax="jax.numpy.mean", keras="keras.ops.mean")
    self._add_op("sum", ["x"], torch="torch.sum", jax="jax.numpy.sum", keras="keras.ops.sum")
    self._add_op("exp", ["x"], torch="torch.exp", jax="jax.numpy.exp", keras="keras.ops.exp")
    self._add_op("log", ["x"], torch="torch.log", jax="jax.numpy.log", keras="keras.ops.log")
    self._add_op("square", ["x"], torch="torch.square", jax="jax.numpy.square", keras="keras.ops.square")
    self._add_op("randn", ["shape"], torch="torch.randn", jax="jax.random.normal", keras="keras.random.normal")
    self._add_op(
      "transpose", ["x", "axes"], torch="torch.permute", jax="jax.numpy.transpose", keras="keras.ops.transpose"
    )
    self._add_op(
      "flatten_func", ["x", "start_dim"], torch="torch.flatten", jax="jax.numpy.ravel", keras="keras.ops.ravel"
    )
    self._add_op("Linear", ["in", "out"], torch="torch.nn.Linear", jax="flax.nnx.Linear", keras="keras.layers.Dense")
    self._add_op("Conv2d", ["in", "out", "k"], torch="torch.nn.Conv2d", jax="flax.nnx.Conv", keras="keras.layers.Conv2D")
    self._add_op("Dropout", ["p"], torch="torch.nn.Dropout", jax="flax.nnx.Dropout", keras="keras.layers.Dropout")
    self._add_op("Flatten", [], torch="torch.nn.Flatten", jax="flax.nnx.Flatten", keras="keras.layers.Flatten")
    self._add_op(
      "MaxPool2d", ["k"], torch="torch.nn.MaxPool2d", jax="flax.nnx.max_pool", keras="keras.layers.MaxPooling2D"
    )
    self._add_op("Module", [], torch="torch.nn.Module", jax="flax.nnx.Module", keras="keras.Model")
    self._add_op("Input", ["shape"], torch="torch.empty", jax="jax.numpy.empty", keras="keras.Input")
    self._add_op("relu", ["x"], torch="torch.nn.functional.relu", jax="jax.nn.relu")
    self._add_op("relu_f", ["x"], torch="torch.relu", jax="jax.nn.relu")
    self._add_op("log_softmax", ["x"], torch="torch.nn.functional.log_softmax", jax="jax.nn.log_softmax")
    self._add_op("max_pool2d_func", ["x"], torch="torch.nn.functional.max_pool2d", jax="jax.lax.reduce_window")
    self._alias("jnp.abs", "abs")
    self._alias("jnp.mean", "mean")
    self._alias("jnp.sum", "sum")
    self._alias("jnp.exp", "exp")
    self._alias("jnp.log", "log")
    self._alias("jnp.square", "square")
    self._alias("jnp.transpose", "transpose")
    self._alias("jax.random.normal", "randn")
    self._alias("nn.Linear", "Linear")
    self._alias("nn.Conv2d", "Conv2d")
    self._alias("nn.Dropout", "Dropout")
    self._alias("nn.Module", "Module")
    self._alias("nn.Flatten", "Flatten")
    self._alias("F.relu", "relu")
    self._alias("F.log_softmax", "log_softmax")
    self._alias("F.max_pool2d", "max_pool2d_func")
    self._alias("keras.layers.Conv2D", "Conv2d")
    self._alias("keras.layers.MaxPooling2D", "MaxPool2d")
    self._alias("keras.layers.Flatten", "Flatten")
    self._alias("keras.layers.Dropout", "Dropout")
    self._alias("keras.layers.Dense", "Linear")
    self._alias("keras.ops.mean", "mean")
    self._alias("keras.ops.square", "square")
    self._alias("keras.Input", "Input")
    self._alias("keras.Model", "Module")
    self._alias("layers.Conv2D", "Conv2d")
    self._alias("layers.MaxPooling2D", "MaxPool2d")
    self._alias("layers.Flatten", "Flatten")
    self._alias("layers.Dropout", "Dropout")
    self._alias("layers.Dense", "Linear")
    self._alias("ops.mean", "mean")
    self._alias("ops.square", "square")

  @override
  def get_all_rng_methods(self) -> set[str]:
    """Mock implementation of get all rng methods.

    Returns:
        Resulting `set[str]` from get all rng methods.
    """
    return self._known_rng_methods

  @override
  def get_framework_config(self, framework: str) -> dict[str, JsonValue]:
    """Mock implementation of get framework configuration.

    Args:
        framework: Framework identifier string.

    Returns:
        Configuration dictionary for the specified framework.
    """
    return self.framework_configs.get(framework, {})

  def _add_op(self, name: str, args: list[str], **variants: str) -> None:
    """Execute `variants.items` to support add operation in examples suite tests.

    Args:
        name: Identifier or operation name string.
        args: Positional arguments tuple or list.
        variants: Per-framework operation variant mappings (`str`).
    """
    variant_data: dict[str, JsonValue] = {}
    for fw, api in variants.items():
      variant_data[fw] = {"api": api}
      self._alias(api, name)
    self.data[name] = {
      "std_args": [str(a) for a in args],
      "variants": variant_data,
    }
    if name[0].isupper():
      self._key_origins[name] = SemanticTier.NEURAL.value
    else:
      self._key_origins[name] = SemanticTier.ARRAY_API.value

  def _alias(self, api_str: str, abstract_name: str) -> None:
    """Execute `_alias` on `MockBidirectionalSemantics` for examples suite tests.

    Args:
        api_str: Input `api_str` parameter value (`str`).
        abstract_name: Input `abstract_name` parameter value (`str`).
    """
    if abstract_name in self.data:
      self._reverse_index[api_str] = (abstract_name, self.data[abstract_name])


@pytest.mark.parametrize("example_file", _load_files())
def test_transpile_generates_valid_code(example_file: pathlib.Path) -> None:
  """Verify `filename.endswith` handles transpile generates valid code as expected.

  Args:
      example_file: Input `example_file` parameter value (`pathlib.Path`).
  """
  filename = example_file.name
  assert filename.endswith(".py")
  if filename.endswith(".torch.py"):
    (source_framework, target_framework) = ("torch", "jax")
    target_indicators = ["jax", "jnp", "flax"]
  elif filename.endswith(".flax_nnx.py"):
    (source_framework, target_framework) = ("flax_nnx", "torch")
    target_indicators = ["torch", "nn"]
  elif filename.endswith(".jax.py"):
    (source_framework, target_framework) = ("jax", "torch")
    target_indicators = ["torch", "nn"]
    if "neural_net" in filename:
      pytest.skip("Reversing NNX classes to Torch classes is WIP.")
  elif filename.endswith(".keras.py"):
    (source_framework, target_framework) = ("keras", "torch")
    target_indicators = ["torch", "nn"]
  else:
    return
  print(f"\n⚡️ Translating {filename}: {source_framework} -> {target_framework}")
  code = example_file.read_text("utf-8")
  semantics = MockBidirectionalSemantics()
  config = RuntimeConfig(source_framework=source_framework, target_framework=target_framework, strict_mode=False)
  engine = ASTEngine(semantics=semantics, config=config)
  result = engine.run(code)
  assert result.success is True, f"Engine crashed: {result.errors}"
  assert result.errors == []
  assert len(result.code.strip()) >= 1
  try:
    parsed = ast.parse(result.code)
  except SyntaxError as e:
    pytest.fail(f"Transpilation produced invalid syntax:\n{e}\n\nCode:\n{result.code}")
  assert len(parsed.body) >= 1
  has_target = any((ind in result.code for ind in target_indicators))
  if not has_target:
    if "mixed" in filename or "checkpointing" in filename:
      print(f"⚠️ Allowing {filename} despite missing target imports (Partial Failure Expected).")
      return
    pytest.fail(
      f"Output does not contain expected {target_framework} imports/modules.\nExpected one of: {target_indicators}\nGenerated:\n{result.code}"
    )
  assert has_target is True
  print("✅ Verified.")
