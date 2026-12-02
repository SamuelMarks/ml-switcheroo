"""Test suite for the Generator Shape module."""

import typing

import libcst as cst
import pytest
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.semantics.manager import SemanticsManager
from tests.conftest import TestRewriter as PivotRewriter


class MockShapeSemantics(SemanticsManager):
  """Test double `MockShapeSemantics` used in generator shape tests."""

  def __init__(self) -> None:
    """Initializes the MockShapeSemantics instance."""
    self.data = {}
    self._reverse_index = {}
    self.framework_configs = {}
    self._key_origins = {}
    self.import_data: dict[str, RuntimeTensorOrValue] = {}
    self._known_rng_methods: set[str] = set()
    self.data["Conv2d"] = {
      "std_args": [{"name": "input", "rank": 4}, {"name": "weight", "rank": 4}],
      "variants": {
        "torch": {"api": "torch.nn.functional.conv2d", "args": {"input": "input"}},
        "jax": {"api": "jax.lax.conv", "args": {"input": "lhs", "weight": "rhs"}},
      },
    }
    self._reverse_index["torch.nn.functional.conv2d"] = ("Conv2d", self.data["Conv2d"])
    self.data["Linear"] = {
      "std_args": ["x", "w"],
      "variants": {"torch": {"api": "torch.nn.functional.linear"}, "jax": {"api": "jax.nn.linear"}},
    }
    self._reverse_index["torch.nn.functional.linear"] = ("Linear", self.data["Linear"])
    self.data["torch_nn"] = {"variants": {"jax": {"api": "jax.nn"}}}
    self._reverse_index["torch.nn"] = ("torch_nn", self.data["torch_nn"])
    self.data["torch_nn_functional"] = {"variants": {"jax": {"api": "jax.nn"}}}
    self._reverse_index["torch.nn.functional"] = ("torch_nn_functional", self.data["torch_nn_functional"])

  @override
  def get_definition(self, name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Mock implementation of get definition.

    Args:
        name: Identifier or operation name string.

    Returns:
        Tuple of abstract operation ID and definition metadata, or None.
    """
    if name in self._reverse_index:
      return self._reverse_index[name]
    return None

  @override
  def get_framework_config(self, fw: str) -> dict[str, JsonValue]:
    """Mock implementation of get framework configuration.

    Args:
        fw: Framework identifier string (e.g., torch, jax, mlx).

    Returns:
        Configuration dictionary for the specified framework.
    """
    return {}


class RewriterFactoryProtocol(typing.Protocol):
  """Protocol for rewriter_factory fixture."""

  def __call__(self, strict: bool = False) -> PivotRewriter:
    """Create PivotRewriter with strict mode.

    Args:
        strict: Whether strict mode is enabled.

    Returns:
        Configured PivotRewriter instance.
    """
    ...


@pytest.fixture
def rewriter_factory() -> RewriterFactoryProtocol:
  """Create a configured `RewriterFactoryProtocol` fixture for generator shape tests.

  Returns:
      Configured `rewriter_factory` fixture value (RewriterFactoryProtocol).
  """
  semantics = MockShapeSemantics()

  def create(strict: bool = False) -> PivotRewriter:
    """Execute `RuntimeConfig` to support create in generator shape tests.

    Args:
        strict: Input `strict` parameter value (`bool`).

    Returns:
        Resulting `PivotRewriter` from create.
    """
    config = RuntimeConfig(source_framework="torch", target_framework="jax", strict_mode=strict)
    return PivotRewriter(semantics, config)

  return create


def rewrite(rewriter: PivotRewriter, code: str) -> str:
  """Execute `rewriter.convert` to support rewrite in generator shape tests.

  Args:
      rewriter: Configured CST rewriter test helper instance.
      code: Python or DSL source code string to parse or transpile.

  Returns:
      Transpiled source code string or rewritten CST module.
  """
  tree = cst.parse_module(code)
  new_tree = rewriter.convert(tree)
  return new_tree.code


def test_strict_guard_injection(rewriter_factory: RewriterFactoryProtocol) -> None:
  """Verify `rewriter_factory` emits `def _check_rank(x, rank):` for strict guard injection.

  Args:
      rewriter_factory: Factory callable producing configured rewriter instances.
  """
  rewriter = rewriter_factory(strict=True)
  code = "y = torch.nn.functional.conv2d(input=x, weight=w)"
  res = rewrite(rewriter, code)
  assert "def _check_rank(x, rank):" in res
  assert "_check_rank(x, 4)" in res
  assert "_check_rank(w, 4)" in res
  assert "jax.lax.conv(lhs=_check_rank(" in res.replace(" ", "")


def test_lax_mode_no_injection(rewriter_factory: RewriterFactoryProtocol) -> None:
  """Verify `rewriter_factory` emits `jax.lax.conv` for lax mode no injection.

  Args:
      rewriter_factory: Factory callable producing configured rewriter instances.
  """
  rewriter = rewriter_factory(strict=False)
  code = "y = torch.nn.functional.conv2d(input=x, weight=w)"
  res = rewrite(rewriter, code)
  assert "_check_rank" not in res
  assert "jax.lax.conv" in res


def test_guard_ignore_no_constraint(rewriter_factory: RewriterFactoryProtocol) -> None:
  """Verify `rewriter_factory` emits `jax.nn.linear` for guard ignore no constraint.

  Args:
      rewriter_factory: Factory callable producing configured rewriter instances.
  """
  rewriter = rewriter_factory(strict=True)
  code = "y = torch.nn.functional.linear(x, w)"
  res = rewrite(rewriter, code)
  assert "_check_rank" not in res
  assert "jax.nn.linear" in res
