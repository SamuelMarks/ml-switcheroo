"""Test suite for the Generated Tests Missing module."""

from pathlib import Path

from typing_extensions import override


def test_generator_empty_semantics(tmp_path: Path) -> None:
  """Verify TestCaseGenerator does not emit an output file when given empty semantics.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  from ml_switcheroo.generated_tests.generator import TestCaseGenerator

  out_file = tmp_path / "foo.py"
  gen = TestCaseGenerator(None)
  gen.generate({}, out_file)
  assert gen.semantics_mgr is None
  assert not out_file.exists()


def test_templates_exception() -> None:
  """Verify `get_template` handles templates exception as expected."""
  from ml_switcheroo.generated_tests.templates import get_template
  from ml_switcheroo.semantics.manager import SemanticsManager

  class FaultyManager(SemanticsManager):
    """Stub `SemanticsManager` subclass implementing `get_test_template` for generated tests tests."""

    def __init__(self) -> None:
      """Initialize test helper."""

    @override
    def get_test_template(self, fw: str) -> dict[str, str] | None:
      """Execute `ValueError` to support get test template in generated tests tests.

      Args:
          fw: Framework identifier string (e.g., torch, jax, mlx).

      Returns:
          Resulting `dict[str, str] | None` from get test template.

      Raises:
          ValueError: Raised intentionally during `get_test_template` test execution.
      """
      raise ValueError("fail")

  assert get_template(FaultyManager(), "torch") != {}


def test_inputs_parse_arg_def() -> None:
  """Verify `parse_arg_def` handles inputs parse arg def as expected."""
  from ml_switcheroo.generated_tests.inputs import parse_arg_def

  assert parse_arg_def({"name": "foo", "type": "Any", "default": True})["type"] == "bool"
  assert parse_arg_def({"name": "foo", "type": "Any", "default": 1})["type"] == "int"
  assert parse_arg_def({"name": "foo", "type": "Any", "default": 1.0})["type"] == "float"
  assert parse_arg_def({"name": "foo", "type": "Any", "default": []})["type"] == "Array"
  assert parse_arg_def("just_a_string") == {"name": "just_a_string", "type": "Array"}


def test_infer_type_from_default() -> None:
  """Infers type from default."""
  from ml_switcheroo.generated_tests.inputs import _infer_type_from_default

  assert _infer_type_from_default(True) == "bool"
  assert _infer_type_from_default(1) == "int"
  assert _infer_type_from_default(1.0) == "float"
  assert _infer_type_from_default([1, 2]) == "List[int]"
  assert _infer_type_from_default([1.0, 2.0]) == "List[Any]"


def test_inputs_generate_input_value_code() -> None:
  """Verify inputs generate input value code works as expected."""
  from ml_switcheroo.generated_tests.inputs import generate_input_value_code

  assert "random.choice([1, 2])" in generate_input_value_code("foo", {"options": [1, 2]})
  assert "random.randint" in generate_input_value_code("foo", {"type": "int", "min": 5, "max": 10})
  assert "random.randint" in generate_input_value_code("foo", {"type": "int"})
  assert "random.randint(5," in generate_input_value_code("foo", {"type": "int", "min": 5})
  assert "random.randint(" in generate_input_value_code("foo", {"type": "int", "max": 10})
  assert "random.uniform" in generate_input_value_code("foo", {"type": "float", "min": 0.5, "max": 1.5})
  assert "random.uniform(0.5," in generate_input_value_code("foo", {"type": "float", "min": 0.5})
  assert "random.uniform(" in generate_input_value_code("foo", {"type": "float", "max": 1.5})
  assert generate_input_value_code("foo", {"type": "List[int]", "default": [1, 2]}) == "[1, 2]"
  assert generate_input_value_code("foo", {"type": "Tuple[int]", "default": (1, 2)}) == "(1, 2)"
  assert "bool(random.getrandbits(1))" in generate_input_value_code("foo", "bool")
  assert "np.random.uniform" in generate_input_value_code("foo", {"type": "Array", "dtype": "int", "min": 5, "max": 10})
  assert "np.random.randn" in generate_input_value_code("foo", {"type": "Array", "dtype": "bool"})
  assert "bool(random.getrandbits(1))" in generate_input_value_code("foo", {"type": "Any", "default": True})
  assert "random.randint" in generate_input_value_code("foo", {"type": "Any", "min": 1, "max": 2})
  assert "random.uniform" in generate_input_value_code("foo", {"type": "Any", "min": 1.0, "max": 2.0})
  assert "None" in generate_input_value_code("foo", {"type": "Callable"})
  assert generate_input_value_code("foo", {"type": "List[int]"}) == "[1, 2]"
  assert generate_input_value_code("foo", {"type": "Tuple[int]"}) == "(1, 2)"


def test_generate_dim_heuristic() -> None:
  """Generates dim heuristic."""
  from ml_switcheroo.generated_tests.inputs import _generate_dim_heuristic

  assert _generate_dim_heuristic("axis") == "1"
  assert _generate_dim_heuristic("keepdims") == "bool(random.getrandbits(1))"
  assert _generate_dim_heuristic("foo") == "1"


def test_inputs_parse_arg_def_more() -> None:
  """Verify `parse_arg_def` handles inputs parse arg def more as expected."""
  from ml_switcheroo.generated_tests.inputs import parse_arg_def

  class _DummyDefault:
    """Dummy non-primitive default value."""

  assert parse_arg_def(("foo", "int")) == {"name": "foo", "type": "int"}
  assert parse_arg_def({"name": "foo", "type": "Any", "default": _DummyDefault()})["type"] == "Array"
  assert parse_arg_def({"name": "foo", "type": "Any"})["type"] == "Array"
  assert parse_arg_def(123) == {"name": "unknown", "type": "Array"}


def test_infer_type_from_default_more() -> None:
  """Infers type from default more."""
  from ml_switcheroo.generated_tests.inputs import _infer_type_from_default

  assert _infer_type_from_default(["abc"]) == "List[Any]"


def test_inputs_generate_input_value_code_more() -> None:
  """Verify `generate_input_value_code` handles inputs generate input value code more as expected."""
  from ml_switcheroo.generated_tests.inputs import generate_input_value_code

  assert "random.randint" in generate_input_value_code("foo", {"type": "Any", "min": 1})
  assert "random.randint" in generate_input_value_code("foo", {"type": "Any", "max": 10})
  assert "+ 1" in generate_input_value_code("foo", {"type": "Array", "min": 1})
  assert "astype(np.float32)" in generate_input_value_code("foo", {"type": "Array"})


def test_inputs_infer_type_from_default_any() -> None:
  """Verify `_infer_type_from_default` handles inputs infer type from default any as expected."""
  from ml_switcheroo.generated_tests.inputs import _infer_type_from_default

  assert _infer_type_from_default("abc") == "Any"


def test_inputs_generate_dim_heuristic_fallback() -> None:
  """Verify `generate_input_value_code` handles inputs generate dim heuristic fallback as expected."""
  from ml_switcheroo.generated_tests.inputs import generate_input_value_code

  assert "1" in generate_input_value_code("axis", {"type": "Any"})


def test_inputs_generate_dim_heuristic_fallback_2() -> None:
  """Verify `generate_input_value_code` handles inputs generate dim heuristic fallback 2 as expected."""
  from ml_switcheroo.generated_tests.inputs import generate_input_value_code

  assert "np.random.randn" in generate_input_value_code("foo_bar", {"type": "Any"})


def test_templates_is_static_arg() -> None:
  """Verify `is_static_arg` handles templates is static arg as expected."""
  from ml_switcheroo.generated_tests.templates import get_template, is_static_arg

  assert is_static_arg({"type": "int"}) is True
  assert is_static_arg({"type": "bool"}) is True
  assert is_static_arg({"type": "str"}) is True
  assert is_static_arg({"type": "list[int]"}) is True
  assert is_static_arg({"type": "tuple[int]"}) is True
  assert is_static_arg({"type": "Array", "name": "axis"}) is True
  assert is_static_arg({"type": "Array", "name": "dim"}) is True
  assert is_static_arg({"type": "Array", "name": "keepdims"}) is True
  assert is_static_arg({"type": "Array", "name": "foo"}) is False

  from ml_switcheroo.semantics.manager import SemanticsManager

  class GoodManager(SemanticsManager):
    """Stub `SemanticsManager` subclass implementing `get_test_template` for generated tests tests."""

    def __init__(self) -> None:
      """Initialize test helper."""

    @override
    def get_test_template(self, fw: str) -> dict[str, str] | None:
      """Execute `get_test_template` on `GoodManager` for generated tests tests.

      Args:
          fw: Framework identifier string (e.g., torch, jax, mlx).

      Returns:
          Resulting `dict[str, str] | None` from get test template.
      """
      return {"import": "foo"}

  assert get_template(GoodManager(), "jax") == {"import": "foo"}
