"""Test suite for the Sass E2E module."""

from unittest.mock import MagicMock

import pytest
from pydantic import JsonValue

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.engine import ASTEngine, ConversionResult
from ml_switcheroo.frameworks import register_framework
from ml_switcheroo.frameworks.nvidia_sass import NvidiaSassAdapter
from ml_switcheroo.semantics.manager import SemanticsManager


@pytest.fixture
def semantics() -> MagicMock:
  """Create a configured `MagicMock` fixture for nvidia SASS e2e tests.

  Returns:
      Configured `semantics` fixture value (MagicMock).
  """
  mgr = MagicMock(spec=SemanticsManager)
  add_def: dict[str, JsonValue] = {"variants": {"torch": {"api": "torch.add"}, "nvidia_sass": {"api": "FADD"}}}
  mul_def: dict[str, JsonValue] = {"variants": {"torch": {"api": "torch.mul"}, "nvidia_sass": {"api": "FMUL"}}}

  def get_def(name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Gets def.

    Args:
        name: Identifier or operation name string.

    Returns:
        Resulting `tuple[str, dict[str, JsonValue]] | None` from get def.
    """
    if "add" in name:
      _ret_v_1: tuple[str, dict[str, JsonValue]] | None = ("Add", add_def)
      return _ret_v_1
    if "mul" in name:
      _ret_v_2: tuple[str, dict[str, JsonValue]] | None = ("Mul", mul_def)
      return _ret_v_2
    return None

  mgr.get_definition.side_effect = get_def

  def resolve_variant(aid: str, fw: str) -> dict[str, JsonValue] | None:
    """Resolves variant.

    Args:
        aid: Abstract operation identifier string.
        fw: Framework identifier string (e.g., torch, jax, mlx).

    Returns:
        Resulting `dict[str, JsonValue] | None` from resolve variant.
    """
    if aid == "Add" and fw == "nvidia_sass":
      return {"api": "FADD"}
    if aid == "Mul" and fw == "nvidia_sass":
      return {"api": "FMUL"}
    return None

  mgr.resolve_variant.side_effect = resolve_variant
  mgr.get_framework_config.return_value = {}
  mgr.get_import_map.return_value = {}
  mgr.get_framework_aliases.return_value = {}
  mgr.get_all_rng_methods.return_value = set()
  return mgr


@pytest.fixture
def sass_engine(semantics: MagicMock) -> ASTEngine:
  """Create a configured `ASTEngine` fixture for nvidia SASS e2e tests.

  Args:
      semantics: SemanticsManager instance or mock providing operation mappings.

  Returns:
      Configured `sass_engine` fixture value (ASTEngine).
  """
  register_framework("nvidia_sass")(NvidiaSassAdapter)
  config = RuntimeConfig(source_framework="torch", target_framework="nvidia_sass", strict_mode=False)
  return ASTEngine(semantics=semantics, config=config)


@pytest.fixture
def python_engine(semantics: MagicMock) -> ASTEngine:
  """Create a configured `ASTEngine` fixture for nvidia SASS e2e tests.

  Args:
      semantics: SemanticsManager instance or mock providing operation mappings.

  Returns:
      Configured `python_engine` fixture value (ASTEngine).
  """
  register_framework("nvidia_sass")(NvidiaSassAdapter)
  config = RuntimeConfig(source_framework="nvidia_sass", target_framework="jax")
  config.strict_mode = False
  return ASTEngine(semantics=semantics, config=config)


def test_python_to_sass_compilation(sass_engine: ASTEngine) -> None:
  """Verify `sass_engine.run` emits `// Input x -> R4` for python to SASS compilation.

  Args:
      sass_engine: Input `sass_engine` parameter value (`ASTEngine`).
  """
  source_code: str = "\nimport torch\ndef kernel(x, y):\n    z = torch.add(x, y)\n    return z\n"
  result: ConversionResult = sass_engine.run(source_code)
  assert result.success, f"Compilation failed: {result.errors}"
  output: str = result.code
  assert "// Input x -> R4" in output
  assert "// Input y -> R6" in output
  assert "FADD" in output
  assert "// Return: R8" in output
  assert "EXIT;" in output


def test_python_to_sass_unmapped_op_fallback(sass_engine: ASTEngine) -> None:
  """Verify `sass_engine.run` handles python to SASS unmapped operation fallback as expected.

  Args:
      sass_engine: Input `sass_engine` parameter value (`ASTEngine`).
  """
  source_code: str = "z = torch.unknown(x)"
  result: ConversionResult = sass_engine.run(source_code)
  assert result.success
  output: str = result.code
  assert "// Unmapped Op:" in output
  assert "unknown" in output


def test_nvidia_sass_to_python_decompilation(python_engine: ASTEngine) -> None:
  """Verify `python_engine.run` handles nvidia SASS to python decompilation as expected.

  Args:
      python_engine: Input `python_engine` parameter value (`ASTEngine`).
  """
  sass_source: str = "FADD R0, R1, R2;"
  result: ConversionResult = python_engine.run(sass_source)
  assert result.success, f"Decompilation failed: {result.errors}"
  py_code: str = result.code
  assert "asm.FADD" in py_code or "nvidia_sass.FADD" in py_code
  assert "=" in py_code


def test_full_chain_math(sass_engine: ASTEngine) -> None:
  """Verify `sass_engine.run` emits `fadd` for full chain math.

  Args:
      sass_engine: Input `sass_engine` parameter value (`ASTEngine`).
  """
  source_code: str = "\nimport torch\ndef f(x, y):\n    t = torch.add(x, y)\n    return torch.mul(t, x)\n"
  result: ConversionResult = sass_engine.run(source_code)
  output: str = result.code
  assert "fadd" in output.lower()
  assert "fmul" in output.lower()
