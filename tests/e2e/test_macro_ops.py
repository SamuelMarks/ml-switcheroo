"""Test suite for the Macro Ops module."""

import pytest
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.engine import ASTEngine, ConversionResult
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.manager import SemanticsManager

SOURCE_CODE: str = (
  "\nimport torch\n\ndef activation(x):\n    s = torch.swish(x)\n    m = torch.mish(x)\n    return s, m\n"
)
EXPECTED_JAX: str = "\nimport jax.numpy as jnp\nimport jax.nn as nn\n\ndef activation(x):\n    s = x * nn.sigmoid(x)\n    m = x * jnp.tanh(nn.softplus(x))\n    return s, m\n"


class MacroSemantics(SemanticsManager):
  """Test double `MacroSemantics` used in macro operations tests."""

  def __init__(self) -> None:
    """Initializes the MacroSemantics instance."""
    self.data = {}
    self._providers = {}
    self._source_registry = {}
    self.framework_configs = {}
    self._reverse_index = {}
    self._key_origins: dict[str, str] = {}
    self._validation_status = {}
    self._known_rng_methods: set[str] = set()
    self.import_data: dict[str, RuntimeTensorOrValue] = {}
    self._inject("Swish", ["x"], source="torch.swish", target_macro="{x} * jax.nn.sigmoid({x})")
    self._inject("Mish", ["x"], source="torch.mish", target_macro="{x} * jax.numpy.tanh(jax.nn.softplus({x}))")

  @override
  def get_all_rng_methods(self) -> set[str]:
    """Gets all rng methods.

    Returns:
        Resulting `set[str]` from get all rng methods.
    """
    return set()

  @override
  def get_framework_config(self, framework: str) -> dict[str, JsonValue]:
    """Gets framework configuration.

    Args:
        framework: Framework identifier string.

    Returns:
        Resulting `dict[str, JsonValue]` from get framework config.
    """
    return {}

  def _inject(self, name: str, args: list[str], source: str, target_macro: str) -> None:
    """Execute `_inject` on `MacroSemantics` for macro operations tests.

    Args:
        name: Identifier or operation name string.
        args: Positional argument specifications (`list[str]`).
        source: Source framework or dialect identifier string.
        target_macro: Input `target_macro` parameter value (`str`).
    """
    variants: dict[str, JsonValue] = {"torch": {"api": source}, "jax": {"macro_template": target_macro}}
    std_args: list[JsonValue] = [*args]
    self.data[name] = {
      "std_args": std_args,
      "variants": variants,
    }
    self._reverse_index[source] = (name, self.data[name])

  @override
  def get_definition(self, name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Mock get definition.

    Args:
        name: Identifier or operation name string.

    Returns:
        Resulting `tuple[str, dict[str, JsonValue]] | None` from get definition.
    """
    return self._reverse_index.get(name)

  @override
  def resolve_variant(self, aid: str, fw: str) -> dict[str, JsonValue] | None:
    """Mock resolve_variant.

    Args:
        aid: Abstract operation identifier string.
        fw: Framework identifier string (e.g., torch, jax, mlx).

    Returns:
        Resulting `dict[str, JsonValue] | None` from resolve variant.
    """
    variants = self.data.get(aid, {}).get("variants")
    if not isinstance(variants, dict):
      return None
    variant = variants.get(fw)
    return variant if isinstance(variant, dict) else None


def test_macro_expansion() -> None:
  """Verify `MacroSemantics` emits `tanh(jax.nn.softplus(x))` for macro expansion."""
  semantics = MacroSemantics()
  config = RuntimeConfig(source_framework="torch", target_framework="jax", strict_mode=True)
  engine = ASTEngine(semantics=semantics, config=config)
  result: ConversionResult = engine.run(SOURCE_CODE)
  assert result.success, f"Failed: {result.errors}"
  code: str = result.code
  assert "x * jax.nn.sigmoid(x)" in code or "x*jax.nn.sigmoid(x)" in code.replace(" ", "")
  assert "tanh(jax.nn.softplus(x))" in code


def test_macro_argument_rename(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `SemanticsManager` emits `val * sigmoid(val)` for macro argument rename.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  mgr = SemanticsManager()
  mgr.data = {
    "Swish": {
      "std_args": ["x"],
      "variants": {
        "torch": {"api": "torch.swish", "args": {"x": "input"}},
        "jax": {"macro_template": "{x} * sigmoid({x})"},
      },
    }
  }
  mgr._reverse_index = {"torch.swish": ("Swish", mgr.data["Swish"])}
  mgr._key_origins = {}
  mgr._providers = {}
  mgr._source_registry = {}
  mgr.framework_configs = {}
  mgr._known_rng_methods = set()
  monkeypatch.setattr(mgr, "get_all_rng_methods", lambda: set(), raising=False)
  monkeypatch.setattr(mgr, "get_framework_config", lambda f: {}, raising=False)
  code: str = "y = torch.swish(input=val)"
  config = RuntimeConfig(source_framework="torch", target_framework="jax")
  engine = ASTEngine(semantics=mgr, config=config)
  result: ConversionResult = engine.run(code)
  assert result.success
  assert "val * sigmoid(val)" in result.code
