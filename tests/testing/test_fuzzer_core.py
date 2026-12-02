"""Test suite for the Fuzzer Core module."""

from unittest import mock

from pydantic import JsonValue


def test_fuzzer_core_coverage() -> None:
  """Verify `InputFuzzer` returns `1` for fuzzer core coverage."""
  from ml_switcheroo.testing.fuzzer.core import InputFuzzer

  ig: InputFuzzer = InputFuzzer()
  ig.build_strategies(["shape", "axis", "mask", "indices", "alpha", "inputs"])

  class FailingAdapter:
    """Test double `FailingAdapter` implementing `convert` for fuzzer core tests."""

    def convert(self, x: JsonValue) -> JsonValue:
      """Convert input payload in test stub.

      Args:
          x: Primary input tensor or array operand.

      Returns:
          Transpiled source code string or rewritten CST module.

      Raises:
          ValueError: Raised intentionally during `convert` test execution.
      """
      raise ValueError("fail")

  with mock.patch("ml_switcheroo.testing.fuzzer.core.get_adapter", return_value=FailingAdapter()):
    res = ig.adapt_to_framework({"a": 1}, "jax")
    assert res["a"] == 1
  with mock.patch("ml_switcheroo.testing.fuzzer.core.get_adapter", return_value=None):
    res2 = ig.adapt_to_framework({"a": 1}, "jax")
    assert res2["a"] == 1


def test_fuzzer_core_inferred_type_not_float() -> None:
  """Verifies the behavior when inferred type is not float."""
  from unittest.mock import patch

  from ml_switcheroo.testing.fuzzer.core import InputFuzzer

  ig: InputFuzzer = InputFuzzer()
  # Explicit hint to cover branch 51->81
  strategies_explicit = ig.build_strategies(["x"], hints={"x": "float"})
  assert "x" in strategies_explicit

  with patch("ml_switcheroo.testing.fuzzer.core.guess_dtype_by_name", return_value="custom_type"):
    strategies = ig.build_strategies(["unknown_param"])
    assert "unknown_param" in strategies
