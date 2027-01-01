"""Tests for docs/conf.py."""

import inspect
import os
import runpy
import sys
import types
from pathlib import Path

import pytest

docs_dir = Path(__file__).parent.parent.parent / "docs"


def test_conf_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `conf.py` configures `sphinx_immaterial` and conditional `autoapi.extension`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  monkeypatch.delenv("BUILD_ALL_DOCS", raising=False)
  namespace = runpy.run_path(str(docs_dir / "conf.py"))

  assert "sphinx.ext.autodoc" in namespace["extensions"]
  assert "sphinx_immaterial" in namespace["extensions"]
  assert "sphinx_copybutton" not in namespace["extensions"]
  assert "sphinxcontrib.mermaid" not in namespace["extensions"]
  assert namespace["html_theme"] == "sphinx_immaterial"
  assert "content.code.copy" in namespace["html_theme_options"]["features"]
  assert namespace["html_theme_options"]["font"] == {"text": "Roboto", "code": "JetBrains Mono"}
  assert namespace["napoleon_use_ivar"] is False
  assert ("Attributes", "params_style") in namespace["napoleon_custom_sections"]
  assert "autoapi.extension" not in namespace["extensions"]

  monkeypatch.setenv("BUILD_ALL_DOCS", "1")
  namespace2 = runpy.run_path(str(docs_dir / "conf.py"))

  assert "autoapi.extension" in namespace2["extensions"]


def test_linkcode_resolve_non_py_domain() -> None:
  """Verify `linkcode_resolve` returns `None` for non-Python domains."""
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  assert linkcode_resolve("cpp", {"module": "test"}) is None


def test_linkcode_resolve_no_module() -> None:
  """Verify `linkcode_resolve` returns `None` when module is empty."""
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  assert linkcode_resolve("py", {"module": ""}) is None


def test_linkcode_resolve_module_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` handles missing modules in `sys.modules` and `importlib`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  monkeypatch.setitem(sys.modules, "missing_module", None)
  assert linkcode_resolve("py", {"module": "missing_module"}) is None

  # Also test dynamic importlib failure when module is absent from sys.modules
  monkeypatch.delitem(sys.modules, "definitely_nonexistent_pkg_xyz_999", raising=False)
  assert linkcode_resolve("py", {"module": "definitely_nonexistent_pkg_xyz_999", "fullname": "Foo"}) is None


def test_linkcode_resolve_dynamic_import_success(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` dynamically imports an unloaded module via `importlib`.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  target_mod = "ml_switcheroo.sphinx_ext.types"
  monkeypatch.delitem(sys.modules, target_mod, raising=False)
  # HierarchyMap is a type alias (not inspectable function/class), exercising dynamic import + _is_inspectable/TypeError
  assert linkcode_resolve("py", {"module": target_mod, "fullname": "HierarchyMap"}) is None


def test_linkcode_resolve_attribute_error(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` returns `None` when target attribute is missing.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  mock_mod = types.ModuleType("test_mod")
  monkeypatch.setitem(sys.modules, "test_mod", mock_mod)

  assert linkcode_resolve("py", {"module": "test_mod", "fullname": "missing_attr"}) is None


def test_linkcode_resolve_unwrap_and_inspect_error(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` unwraps `__wrapped__` and catches `TypeError` on `inspect`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  mock_mod = types.ModuleType("test_mod")

  class DummyObj:
    """Sentinel wrapper target class."""

  inner_obj = DummyObj()
  outer_obj = DummyObj()
  monkeypatch.setattr(outer_obj, "__wrapped__", inner_obj, raising=False)

  monkeypatch.setattr(mock_mod, "my_attr", outer_obj, raising=False)
  monkeypatch.setitem(sys.modules, "test_mod", mock_mod)

  def mock_getsourcefile(obj: DummyObj) -> None:
    """Raise `TypeError` during source lookup.

    Args:
        obj: Candidate object.

    Raises:
        TypeError: Always raised for test coverage.
    """
    raise TypeError()

  monkeypatch.setattr(inspect, "getsourcefile", mock_getsourcefile)

  assert linkcode_resolve("py", {"module": "test_mod", "fullname": "my_attr"}) is None


def test_linkcode_resolve_no_source_file(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` returns `None` when `getsourcefile` returns `None`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  def _no_src_target() -> None:
    """Stub callable used to verify `linkcode_resolve` when `getsourcefile` returns `None`."""

  mock_mod = types.ModuleType("test_mod")
  monkeypatch.setattr(mock_mod, "my_attr", _no_src_target, raising=False)
  monkeypatch.setitem(sys.modules, "test_mod", mock_mod)

  monkeypatch.setattr(inspect, "getsourcefile", lambda o: None)
  monkeypatch.setattr(inspect, "getsourcelines", lambda o: (["line"], 1))

  assert linkcode_resolve("py", {"module": "test_mod", "fullname": "my_attr"}) is None


def test_linkcode_resolve_outside_repo(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` ignores source files outside the repository root.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  def _sample_ext_target() -> None:
    """Stub callable used to verify `linkcode_resolve` on external file paths."""

  mock_mod = types.ModuleType("test_mod")
  monkeypatch.setattr(mock_mod, "my_attr", _sample_ext_target, raising=False)
  monkeypatch.setitem(sys.modules, "test_mod", mock_mod)

  monkeypatch.setattr(inspect, "getsourcefile", lambda o: "/usr/lib/python3.10/os.py")
  monkeypatch.setattr(inspect, "getsourcelines", lambda o: (["line"], 1))

  assert linkcode_resolve("py", {"module": "test_mod", "fullname": "my_attr"}) is None
  monkeypatch.setattr(mock_mod, "str_attr", "some_val", raising=False)
  assert linkcode_resolve("py", {"module": "test_mod", "fullname": "str_attr"}) is None


def test_linkcode_resolve_success(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` constructs a valid GitHub line-range URL.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  def _sample_ok_target() -> None:
    """Stub callable used to verify `linkcode_resolve` URL formatting."""

  mock_mod = types.ModuleType("test_mod")
  monkeypatch.setattr(mock_mod, "my_attr", _sample_ok_target, raising=False)
  monkeypatch.setitem(sys.modules, "test_mod", mock_mod)

  project_root = docs_dir.parent
  mock_file = project_root / "src" / "test_mod.py"

  monkeypatch.setattr(inspect, "getsourcefile", lambda o: str(mock_file))
  monkeypatch.setattr(inspect, "getsourcelines", lambda o: (["line1", "line2"], 10))

  url = linkcode_resolve("py", {"module": "test_mod", "fullname": "my_attr"})

  assert url == "https://github.com/SamuelMarks/ml-switcheroo/blob/master/src/test_mod.py#L10-L11"


def test_linkcode_resolve_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `linkcode_resolve` catches `ValueError` from `os.path.relpath` and rejects `None`.

  Args:
      monkeypatch: Pytest monkeypatch fixture for patching attributes and environment.
  """
  namespace = runpy.run_path(str(docs_dir / "conf.py"))
  linkcode_resolve = namespace["linkcode_resolve"]

  def _sample_err_target() -> None:
    """Stub callable used to verify `linkcode_resolve` cross-drive handling."""

  mock_mod = types.ModuleType("test_mod")
  monkeypatch.setattr(mock_mod, "my_attr", _sample_err_target, raising=False)
  monkeypatch.setitem(sys.modules, "test_mod", mock_mod)

  monkeypatch.setattr(inspect, "getsourcefile", lambda o: "C:\\Windows\\System32")
  monkeypatch.setattr(inspect, "getsourcelines", lambda o: (["line"], 1))

  def mock_relpath(path: str, start: str) -> str:
    """Raise `ValueError` simulating cross-drive paths.

    Args:
        path: Target path.
        start: Base directory path.

    Returns:
        Never returns.

    Raises:
        ValueError: Always raised for test coverage.
    """
    raise ValueError("Paths on different drives")

  monkeypatch.setattr(os.path, "relpath", mock_relpath)

  assert linkcode_resolve("py", {"module": "test_mod", "fullname": "my_attr"}) is None
  monkeypatch.setattr(mock_mod, "none_attr", None, raising=False)
  assert linkcode_resolve("py", {"module": "test_mod", "fullname": "none_attr"}) is None
