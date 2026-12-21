"""Test suite for the Autogen Ops module."""

import pathlib
import typing
from unittest import mock
from unittest.mock import MagicMock

import yaml
from pydantic import JsonValue

from ml_switcheroo.sphinx_ext.autogen_ops import (
  _build_yaml_entry,
  _group_letter_for_stem,
  _resolve_op_filename,
  _write_index_file,
  _write_yaml_update,
  generate_op_docs,
)


class MockEnum:
  """Sentinel `MockEnum` fixture class used in autogen operations tests."""

  def __init__(self, value: str) -> None:
    """Initializes the MockEnum instance.

    Args:
        value: Input `value` parameter value (`str`).
    """
    self.value = value


def test_resolve_op_filename_and_grouping() -> None:
  """Verify `_resolve_op_filename` disambiguates case collisions and special stems."""
  seen: set[str] = set()
  assert _resolve_op_filename("Conv2d", seen) == "Conv2d"
  assert _resolve_op_filename("conv2d", seen) == "conv2d_func"
  assert _resolve_op_filename("CONV2D", seen) == "CONV2D_func_2"
  assert _resolve_op_filename("!!!", seen) == "unnamed_op"
  assert _resolve_op_filename("INDEX", seen) == "INDEX_op"
  assert _resolve_op_filename("letter_a", seen) == "letter_a_op"

  assert _group_letter_for_stem("Conv2d") == "C"
  assert _group_letter_for_stem("_private_op") == "P"
  assert _group_letter_for_stem("123_456") == "Other"


def test_build_yaml_entry() -> None:
  """Builds normalized ODL YAML entry."""
  definition = {
    "std_args": [
      "arg_str",
      ["arg_tuple_name", "arg_tuple_type"],
      {"name": "arg_dict_name", "type": "arg_dict_type", "optional": None},
      {"name": "arg_dict_2", "type": "arg_dict_type_2"},
    ],
    "op_type": MockEnum("test_enum_val"),
    "variants": {"jax": {"b": 2, "a": 1}, "torch": None, "numpy": {"c": 3}},
    "description": " Test desc `with` backticks ",
  }
  entry = _build_yaml_entry("test_op", definition)
  assert entry["operation"] == "test_op"
  assert entry["description"] == "Test desc `with` backticks"
  assert entry["op_type"] == "test_enum_val"
  std_args = entry["std_args"]
  assert isinstance(std_args, list)
  assert len(std_args) == 4
  assert std_args[0] == {"name": "arg_str", "type": "Any"}
  assert std_args[1] == {"name": "arg_tuple_name", "type": "arg_tuple_type"}
  assert std_args[2] == {"name": "arg_dict_name", "type": "arg_dict_type"}
  assert std_args[3] == {"name": "arg_dict_2", "type": "arg_dict_type_2"}
  variants = entry["variants"]
  assert isinstance(variants, dict)
  assert "jax" in variants
  jax_var = variants["jax"]
  assert isinstance(jax_var, dict)
  assert list(jax_var.keys()) == ["a", "b"]
  assert "torch" not in variants
  assert "numpy" in variants


def test_build_yaml_entry_minimal() -> None:
  """Builds YAML entry with minimal or malformed inputs."""
  entry = _build_yaml_entry("test_op", {})
  assert entry["operation"] == "test_op"
  assert entry["description"] == ""
  assert entry["op_type"] == "function"
  assert entry["std_args"] == []
  assert entry["variants"] == {}
  entry = _build_yaml_entry("test_op", {"std_args": [123]})
  assert entry["std_args"] == []
  entry = _build_yaml_entry("test_op", {"std_args": [["short"]]})
  assert entry["std_args"] == []


def test_write_yaml_update(tmp_path: pathlib.Path) -> None:
  """Verify `_write_yaml_update` upserts and sorts entries alphabetically.

  Args:
      tmp_path: Tmp path pytest fixture.
  """
  out_path = tmp_path / "operations.yaml"
  new_entries: list[dict[str, JsonValue]] = [{"operation": "OpB", "val": 2}, {"operation": "OpA", "val": 1}]
  _write_yaml_update(out_path, new_entries)
  assert out_path.exists()
  content = out_path.read_text()
  assert "OpA" in content
  assert "OpB" in content
  new_entries_2: list[dict[str, JsonValue]] = [{"operation": "OpA", "val": 99}, {"operation": "OpC", "val": 3}]
  _write_yaml_update(out_path, new_entries_2)
  loaded = yaml.safe_load(out_path.read_text())
  assert len(loaded) == 3
  assert loaded[0]["operation"] == "OpA"
  assert loaded[0]["val"] == 99
  assert loaded[1]["operation"] == "OpB"
  assert loaded[2]["operation"] == "OpC"


def test_write_yaml_update_corrupt_existing(tmp_path: pathlib.Path) -> None:
  """Verify `_write_yaml_update` overwrites corrupt existing YAML cleanly.

  Args:
      tmp_path: Tmp path pytest fixture.
  """
  out_path = tmp_path / "operations.yaml"
  out_path.write_text("invalid: yaml: [")
  new_entries: list[dict[str, JsonValue]] = [{"operation": "OpA", "val": 1}]
  _write_yaml_update(out_path, new_entries)
  loaded = yaml.safe_load(out_path.read_text())
  assert len(loaded) == 1
  assert loaded[0]["operation"] == "OpA"


def test_write_yaml_update_existing_not_list(tmp_path: pathlib.Path) -> None:
  """Verify `_write_yaml_update` handles non-list root YAML documents.

  Args:
      tmp_path: Tmp path pytest fixture.
  """
  out_path = tmp_path / "operations.yaml"
  out_path.write_text("not_a_list: true")
  new_entries: list[dict[str, JsonValue]] = [{"operation": "OpA", "val": 1}]
  _write_yaml_update(out_path, new_entries)
  loaded = yaml.safe_load(out_path.read_text())
  assert len(loaded) == 1
  assert loaded[0]["operation"] == "OpA"


def test_write_yaml_update_ioerror(tmp_path: pathlib.Path) -> None:
  """Verify `_write_yaml_update` logs a warning on `IOError` when parent directory is missing.

  Args:
      tmp_path: Tmp path pytest fixture.
  """
  out_path = tmp_path / "not_exist_dir" / "operations.yaml"
  new_entries: list[dict[str, JsonValue]] = [{"operation": "OpA", "val": 1}]
  _write_yaml_update(out_path, new_entries)
  assert not out_path.exists()


def test_write_index_file(tmp_path: pathlib.Path) -> None:
  """Verify `_write_index_file` generates alphabetical `letter_<x>.rst` sub-index pages.

  Args:
      tmp_path: Tmp path pytest fixture.
  """
  out_dir = tmp_path / "out"
  out_dir.mkdir()
  _write_index_file(out_dir, ["Abs", "op1", "op2", "123"])
  index_path = out_dir / "index.rst"
  assert index_path.exists()
  content = index_path.read_text()
  assert "Operation Reference" in content
  assert ".. toctree::" in content
  assert "   letter_a" in content
  assert "   letter_o" in content
  assert "   letter_other" in content

  letter_o = (out_dir / "letter_o.rst").read_text()
  assert "Operations: O" in letter_o
  assert "   op1" in letter_o
  assert "   op2" in letter_o


class MockApp:
  """Sentinel `MockApp` fixture class used in autogen operations tests."""

  def __init__(self, srcdir: str) -> None:
    """Initializes the MockApp instance.

    Args:
        srcdir: Input `srcdir` parameter value (`str`).
    """
    self.srcdir = srcdir


def test_generate_op_docs(tmp_path: pathlib.Path) -> None:
  """Verify `generate_op_docs` emits all colliding ops via `_func` and alphabetical sub-indexes.

  Args:
      tmp_path: Tmp path pytest fixture.
  """

  def _impl(
    mock_renderer_cls: MagicMock, mock_builder_cls: MagicMock, mock_manager_cls: MagicMock, tmp_path: pathlib.Path
  ) -> None:
    """Inner patched test body for `generate_op_docs`.

    Args:
        mock_renderer_cls: Mock `OpPageRenderer` class.
        mock_builder_cls: Mock `DocContextBuilder` class.
        mock_manager_cls: Mock `SemanticsManager` class.
        tmp_path: Tmp path pytest fixture.
    """
    mock_manager = mock.Mock()
    mock_manager_cls.return_value = mock_manager
    mock_manager.get_known_apis.return_value = {
      "ValidOp": {"variants": {"jax": {}, "torch": {}}},
      "SkipMeOp": {"variants": {"jax": {}}},
      "validop": {"variants": {"jax": {}, "torch": {}}},
      "INDEX": {"variants": {"jax": {}, "torch": {}}},
      "Op/With!Special": {"variants": {"jax": {}, "torch": {}}},
    }
    mock_builder = mock.Mock()
    mock_builder_cls.return_value = mock_builder
    mock_builder.build.return_value = "mock_context"
    mock_renderer = mock.Mock()
    mock_renderer_cls.return_value = mock_renderer
    mock_renderer.render_rst.return_value = "mock_rst_content"
    srcdir = tmp_path / "docs"
    srcdir.mkdir()
    out_dir = srcdir / "ops"
    out_dir.mkdir()
    (out_dir / "stale.rst").write_text("stale")
    app = MockApp(str(srcdir))
    generate_op_docs(app)
    assert not (out_dir / "stale.rst").exists()
    assert (out_dir / "ValidOp.rst").exists()
    assert (out_dir / "validop_func.rst").exists()
    assert not (out_dir / "SkipMeOp.rst").exists()
    assert (out_dir / "INDEX_op.rst").exists()
    assert (out_dir / "OpWithSpecial.rst").exists()

    index_content = (out_dir / "index.rst").read_text()
    assert "   letter_v" in index_content
    letter_v_content = (out_dir / "letter_v.rst").read_text()
    assert "   ValidOp" in letter_v_content
    assert "   validop_func" in letter_v_content
    assert (srcdir / "operations.yaml").exists()

  (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.SemanticsManager"))(
    (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.DocContextBuilder"))(
      (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.OpPageRenderer"))(_impl)
    )
  )(tmp_path=tmp_path)


def test_generate_op_docs_ioerror(tmp_path: pathlib.Path) -> None:
  """Verify `generate_op_docs` tolerates `IOError` when writing individual `.rst` files.

  Args:
      tmp_path: Tmp path pytest fixture.
  """

  def _impl(
    mock_renderer_cls: MagicMock, mock_builder_cls: MagicMock, mock_manager_cls: MagicMock, tmp_path: pathlib.Path
  ) -> None:
    """Inner patched test body for `IOError` handling.

    Args:
        mock_renderer_cls: Mock `OpPageRenderer` class.
        mock_builder_cls: Mock `DocContextBuilder` class.
        mock_manager_cls: Mock `SemanticsManager` class.
        tmp_path: Tmp path pytest fixture.
    """
    mock_manager = mock.Mock()
    mock_manager_cls.return_value = mock_manager
    mock_manager.get_known_apis.return_value = {"ValidOp": {"variants": {"jax": {}, "torch": {}}}}
    mock_builder = mock.Mock()
    mock_builder_cls.return_value = mock_builder
    mock_renderer = mock.Mock()
    mock_renderer_cls.return_value = mock_renderer
    srcdir = tmp_path / "docs"
    srcdir.mkdir()
    app = MockApp(str(srcdir))
    original_open = open

    def mock_open(
      path: str | pathlib.Path,
      mode: str = "r",
      buffering: int = -1,
      encoding: str | None = None,
    ) -> typing.IO[str]:
      """Raise `IOError` when opening `ValidOp.rst`.

      Args:
          path: Target file path.
          mode: Open mode string.
          buffering: Buffering policy integer.
          encoding: Optional text encoding name.

      Raises:
          IOError: Raised for `ValidOp.rst`.

      Returns:
          Opened file stream.
      """
      if "ValidOp.rst" in str(path):
        raise IOError("mock error")
      if "r" in mode:
        return original_open(path, mode="r", buffering=buffering, encoding=encoding)
      return original_open(path, mode="w", buffering=buffering, encoding=encoding)

    with mock.patch("builtins.open", mock_open):
      generate_op_docs(app)
    out_dir = srcdir / "ops"
    assert not (out_dir / "ValidOp.rst").exists()

  (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.SemanticsManager"))(
    (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.DocContextBuilder"))(
      (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.OpPageRenderer"))(_impl)
    )
  )(tmp_path=tmp_path)


def test_generate_op_docs_empty(tmp_path: pathlib.Path) -> None:
  """Verify `generate_op_docs` handles an empty operation catalog cleanly.

  Args:
      tmp_path: Tmp path pytest fixture.
  """

  def _impl(
    mock_renderer_cls: MagicMock, mock_builder_cls: MagicMock, mock_manager_cls: MagicMock, tmp_path: pathlib.Path
  ) -> None:
    """Inner patched test body for empty operation catalog.

    Args:
        mock_renderer_cls: Mock `OpPageRenderer` class.
        mock_builder_cls: Mock `DocContextBuilder` class.
        mock_manager_cls: Mock `SemanticsManager` class.
        tmp_path: Tmp path pytest fixture.
    """
    mock_manager = mock.Mock()
    mock_manager_cls.return_value = mock_manager
    mock_manager.get_known_apis.return_value = {}
    srcdir = tmp_path / "docs"
    srcdir.mkdir()
    app = MockApp(str(srcdir))
    generate_op_docs(app)
    out_dir = srcdir / "ops"
    assert (out_dir / "index.rst").exists()

  (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.SemanticsManager"))(
    (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.DocContextBuilder"))(
      (mock.patch("ml_switcheroo.sphinx_ext.autogen_ops.OpPageRenderer"))(_impl)
    )
  )(tmp_path=tmp_path)


def test_autogen_ops_variant_with_enum() -> None:
  """Verify `_build_yaml_entry` unwraps enum-valued variant fields."""

  class DummyEnum:
    """Test double `DummyEnum` implementing `value`."""

    @property
    def value(self) -> str:
      """Return underlying enum string value.

      Returns:
          Enum value string.
      """
      return "enum_val"

  definition = {"variants": {"jax": {"some_field": DummyEnum()}}}

  res = _build_yaml_entry("TestOp", definition)
  variants = res["variants"]
  assert isinstance(variants, dict)
  jax_var = variants["jax"]
  assert isinstance(jax_var, dict)
  assert jax_var["some_field"] == "enum_val"


def test_write_yaml_update_item_without_operation(tmp_path: pathlib.Path) -> None:
  """Test YAML update when existing file contains an item without 'operation' key.

  Args:
      tmp_path: Tmp path pytest fixture.
  """
  out_path = tmp_path / "operations.yaml"
  out_path.write_text(yaml.dump([{"foo": "bar"}, {"operation": "Op1"}]))
  _write_yaml_update(out_path, [{"operation": "Op2"}])
  loaded = yaml.safe_load(out_path.read_text())
  assert len(loaded) == 2


def test_generate_op_docs_invalid_app() -> None:
  """Verify `generate_op_docs` raises `ConfigurationError` when `app` lacks `srcdir`."""
  import pytest

  from ml_switcheroo.exceptions import ConfigurationError

  with pytest.raises(ConfigurationError, match="srcdir"):
    generate_op_docs("not_a_sphinx_app")
