"""Unit tests for Sphinx static-asset and wheel-packaging hooks (`ml_switcheroo.sphinx_ext.hooks`)."""

import importlib.util
import io
import os
import typing
from pathlib import Path
from types import TracebackType
from unittest import mock

import pytest
from typing_extensions import override

import ml_switcheroo.sphinx_ext.hooks as hooks_mod
from ml_switcheroo.sphinx_ext.hooks import add_static_path, copy_wheel_and_reqs

_NL = chr(10)


class _SphinxConfigStub:
  """Typed Sphinx config stub carrying `html_static_path`."""

  def __init__(self) -> None:
    """Initialize empty `html_static_path` list."""
    self.html_static_path: list[str] = []


class _SphinxBuilderStub:
  """Typed Sphinx builder stub carrying `outdir`."""

  def __init__(self, outdir: str | Path) -> None:
    """Initialize builder output directory path.

    Args:
        outdir: Output directory path for Sphinx HTML build artifacts.
    """
    self.outdir = str(outdir)


class _SphinxAppStub:
  """Typed Sphinx application stub exposing `config` and `builder`."""

  def __init__(self, outdir: str | Path = "mock_outdir") -> None:
    """Initialize Sphinx application stub with config and builder.

    Args:
        outdir: Builder output directory path.
    """
    self.config = _SphinxConfigStub()
    self.builder = _SphinxBuilderStub(outdir)


class _NoConfigAppStub:
  """Typed Sphinx application stub lacking a `config` attribute."""

  def __init__(self) -> None:
    """Initialize builder without `config`."""
    self.builder = _SphinxBuilderStub("mock_outdir")


class _NoBuilderAppStub:
  """Typed Sphinx application stub lacking a `builder` attribute."""

  def __init__(self) -> None:
    """Initialize config without `builder`."""
    self.config = _SphinxConfigStub()


def test_add_static_path_variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `add_static_path` registers existing static directories and ignores missing ones or configless apps.

  Args:
      tmp_path: Pytest temporary directory fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  mock_file = tmp_path / "hooks.py"
  mock_file.touch()
  monkeypatch.setattr(hooks_mod, "__file__", str(mock_file))

  # Missing static directory -> no path appended
  app_missing = _SphinxAppStub()
  add_static_path(app_missing)
  assert app_missing.config.html_static_path == []

  # Existing static directory -> resolved path appended
  static_dir = tmp_path / "static"
  static_dir.mkdir()
  app_present = _SphinxAppStub()
  add_static_path(app_present)
  assert str(static_dir.resolve()) in app_present.config.html_static_path

  # App without `config` -> no-op without raising
  no_cfg = _NoConfigAppStub()
  add_static_path(no_cfg)
  assert no_cfg.builder.outdir == "mock_outdir"


def test_copy_wheel_and_reqs_early_exits_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `copy_wheel_and_reqs` handles build exceptions, missing builders, and copy failures.

  Args:
      tmp_path: Pytest temporary directory fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  outdir = tmp_path / "early_out"
  app = _SphinxAppStub(outdir)
  copy_wheel_and_reqs(app, RuntimeError("sphinx build failed"))
  assert not (outdir / "_static").exists()

  no_builder = _NoBuilderAppStub()
  copy_wheel_and_reqs(no_builder, None)
  assert no_builder.config.html_static_path == []

  dummy_file = tmp_path / "src" / "ml_switcheroo" / "sphinx_ext" / "hooks.py"
  dummy_file.parent.mkdir(parents=True)
  dummy_file.touch()
  monkeypatch.setattr(hooks_mod, "__file__", str(dummy_file))

  dist_dir = tmp_path / "dist"
  dist_dir.mkdir()
  (dist_dir / "switcheroo-0.1.0.whl").write_text("wheel", encoding="utf-8")

  err_app = _SphinxAppStub(tmp_path / "err_out")
  with (
    mock.patch("ml_switcheroo.sphinx_ext.hooks.shutil.copy2", side_effect=RuntimeError("Copy failed")),
    pytest.raises(RuntimeError, match="Copy failed"),
  ):
    copy_wheel_and_reqs(err_app, None)


def test_copy_wheel_and_reqs_dist_selection_and_mtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify latest wheel selection, mtime skip when target is newer, and empty/missing dist handling.

  Args:
      tmp_path: Pytest temporary directory fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  root_dir = tmp_path / "repo"
  mock_file = root_dir / "src" / "ml_switcheroo" / "sphinx_ext" / "hooks.py"
  mock_file.parent.mkdir(parents=True)
  mock_file.touch()
  monkeypatch.setattr(hooks_mod, "__file__", str(mock_file))

  # Missing dist directory
  out_no_dist = tmp_path / "out_no_dist"
  copy_wheel_and_reqs(_SphinxAppStub(out_no_dist), None)
  assert (out_no_dist / "_static").exists()
  assert list((out_no_dist / "_static").glob("*.whl")) == []

  # Empty dist directory
  dist_dir = root_dir / "dist"
  dist_dir.mkdir()
  out_empty_dist = tmp_path / "out_empty_dist"
  copy_wheel_and_reqs(_SphinxAppStub(out_empty_dist), None)
  assert list((out_empty_dist / "_static").glob("*.whl")) == []

  # Multiple wheels + requirements.txt -> newest wheel copied
  (root_dir / "requirements.txt").write_text("numpy", encoding="utf-8")
  wheel_old = dist_dir / "old-1.0-py3-none-any.whl"
  wheel_old.write_text("old", encoding="utf-8")
  os.utime(wheel_old, (100, 100))
  wheel_new = dist_dir / "new-2.0-py3-none-any.whl"
  wheel_new.write_text("new", encoding="utf-8")
  os.utime(wheel_new, (200, 200))

  out_success = tmp_path / "out_success"
  copy_wheel_and_reqs(_SphinxAppStub(out_success), None)
  static_dst = out_success / "_static"
  assert (static_dst / "requirements.txt").read_text(encoding="utf-8") == "numpy"
  assert (static_dst / "new-2.0-py3-none-any.whl").read_text(encoding="utf-8") == "new"
  assert not (static_dst / "old-1.0-py3-none-any.whl").exists()

  # Existing destination wheel with newer mtime is preserved
  out_newer = tmp_path / "out_newer"
  newer_static = out_newer / "_static"
  newer_static.mkdir(parents=True)
  target_wheel = newer_static / "new-2.0-py3-none-any.whl"
  target_wheel.write_text("newer content", encoding="utf-8")
  os.utime(target_wheel, (300, 300))
  copy_wheel_and_reqs(_SphinxAppStub(out_newer), None)
  assert target_wheel.read_text(encoding="utf-8") == "newer content"


def test_copy_wheel_and_reqs_url_dependencies_and_local_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify URL wheel dependencies in `requirements.txt` resolve from local `docs/_static` or `urlopen`.

  Args:
      tmp_path: Pytest temporary directory fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  dummy_file = tmp_path / "src" / "ml_switcheroo" / "sphinx_ext" / "hooks.py"
  dummy_file.parent.mkdir(parents=True)
  dummy_file.touch()
  monkeypatch.setattr(hooks_mod, "__file__", str(dummy_file))

  reqs = tmp_path / "requirements.txt"
  reqs.write_text(_NL.join(["foo @ https://github.com/foo/foo.whl", "bar", "# comment", ""]), encoding="utf-8")

  class _BytesUrlResponse(io.BytesIO):
    """In-memory context-managed HTTP response stream."""

    @override
    def __enter__(self) -> "_BytesUrlResponse":
      """Return self upon context entry.

      Returns:
          Active `_BytesUrlResponse` stream.
      """
      return self

    @override
    def __exit__(
      self,
      exc_type: type[BaseException] | None,
      exc: BaseException | None,
      tb: TracebackType | None,
    ) -> None:
      """Close the underlying `BytesIO` stream upon exit.

      Args:
          exc_type: Exception class if raised.
          exc: Exception instance if raised.
          tb: Traceback if raised.
      """
      self.close()

  outdir = tmp_path / "out_url"
  app = _SphinxAppStub(outdir)

  # 1. Downloaded via urlopen
  with mock.patch("urllib.request.urlopen", return_value=_BytesUrlResponse(b"remote-wheel")):
    copy_wheel_and_reqs(app, None)
  assert (outdir / "_static" / "foo.whl").read_bytes() == b"remote-wheel"

  # 2. Target already exists -> skipped without network call
  with mock.patch("urllib.request.urlopen", side_effect=AssertionError("should not fetch")):
    copy_wheel_and_reqs(app, None)
  assert (outdir / "_static" / "foo.whl").read_bytes() == b"remote-wheel"

  # 3. Network failure when uncached -> handled gracefully
  (outdir / "_static" / "foo.whl").unlink()
  with mock.patch("urllib.request.urlopen", side_effect=OSError("Offline")):
    copy_wheel_and_reqs(app, None)
  assert not (outdir / "_static" / "foo.whl").exists()

  # 4. Cached in docs/_static -> copied locally without network call
  docs_static = tmp_path / "docs" / "_static"
  docs_static.mkdir(parents=True)
  (docs_static / "foo.whl").write_text("cached-local-wheel", encoding="utf-8")
  copy_wheel_and_reqs(app, None)
  assert (outdir / "_static" / "foo.whl").read_text(encoding="utf-8") == "cached-local-wheel"


def test_sanitize_and_stage_mermaid_bundle_branches(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  """Verify `sanitize_mermaid_bundle` and `stage_mermaid_bundle` cover cache, existing, and download branches.

  Args:
      tmp_path: Pytest temporary directory fixture.
      capsys: Pytest stdout/stderr capture fixture.
  """
  raw_js = (
    'switch(k){case 6:return this.begin("a"),24;break;case 7:if(!p())return;return "ID";break;default:break}'
    "function w(){return f();var h}function fast(t){return a(),t;(0,eval)(t)}"
  )
  clean_js = hooks_mod.sanitize_mermaid_bundle(raw_js)
  assert ";break;case 7:" not in clean_js
  assert ";break;default:" not in clean_js
  assert ";var h" not in clean_js
  assert ";(0,eval)(t)" not in clean_js
  assert clean_js.endswith("function fast(t){return a(),t}")

  root_dir = tmp_path / "repo"
  root_dir.mkdir()
  static_dst = tmp_path / "out_static"

  # 1. Neither target nor cache exists, allow_download=False -> returns False
  assert hooks_mod.stage_mermaid_bundle(root_dir, static_dst, allow_download=False) is False

  # 2. Download failure when allow_download=True -> prints warning and returns False
  with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
    assert hooks_mod.stage_mermaid_bundle(root_dir, static_dst, allow_download=True) is False
  out_err, _ = capsys.readouterr()
  assert "Warning: Failed to download" in out_err

  # 3. Download success when allow_download=True -> writes sanitized mermaid.min.js and returns True
  class _JsStream(io.BytesIO):
    """Context-managed byte stream returning raw Mermaid JavaScript."""

    @override
    def __enter__(self) -> "_JsStream":
      """Enter stream context.

      Returns:
          Self stream instance.
      """
      return self

    @override
    def __exit__(
      self,
      exc_type: type[BaseException] | None,
      exc: BaseException | None,
      tb: TracebackType | None,
    ) -> None:
      """Exit stream context.

      Args:
          exc_type: Exception class if raised.
          exc: Exception instance if raised.
          tb: Traceback if raised.
      """
      self.close()

  with mock.patch("urllib.request.urlopen", return_value=_JsStream(raw_js.encode("utf-8"))):
    assert hooks_mod.stage_mermaid_bundle(root_dir, static_dst, allow_download=True) is True
  staged = static_dst / "mermaid.min.js"
  assert staged.read_text(encoding="utf-8") == clean_js

  # 4. Target already exists and is already clean -> preserved without rewrite
  assert hooks_mod.stage_mermaid_bundle(root_dir, static_dst, allow_download=False) is True
  assert staged.read_text(encoding="utf-8") == clean_js

  # 5. Target already exists with unsanitized JS -> sanitized in place
  staged.write_text(raw_js, encoding="utf-8")
  assert hooks_mod.stage_mermaid_bundle(root_dir, static_dst, allow_download=False) is True
  assert staged.read_text(encoding="utf-8") == clean_js

  # 6. Cache exists in root_dir/docs/_static/mermaid.min.js -> copied and sanitized into fresh static_dst
  cache_dir = root_dir / "docs" / "_static"
  cache_dir.mkdir(parents=True)
  (cache_dir / "mermaid.min.js").write_text(raw_js, encoding="utf-8")
  fresh_dst = tmp_path / "fresh_static"
  assert hooks_mod.stage_mermaid_bundle(root_dir, fresh_dst, allow_download=False) is True
  assert (fresh_dst / "mermaid.min.js").read_text(encoding="utf-8") == clean_js


@typing.runtime_checkable
class _ExceptionsModuleProtocol(typing.Protocol):
  """Structural protocol exposing boundary exception types on an isolated `exceptions` module.

  Attributes:
      MLSwitcherooError: Base boundary exception class.
      SnapshotLoadError: Snapshot loading boundary exception class.
  """

  MLSwitcherooError: type[Exception]
  SnapshotLoadError: type[Exception]


def test_pyodide_minimal_snapshots_submodule_imports(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `ml_switcheroo` imports and runs PyTorch-to-JAX conversion without `ml_ecosystem_snapshots` root re-exports.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  import sys
  import types

  import ml_ecosystem_snapshots

  import ml_switcheroo.exceptions as exc_mod
  from ml_switcheroo.config import RuntimeConfig
  from ml_switcheroo.core.engine import ASTEngine
  from ml_switcheroo.semantics.manager import SemanticsManager

  minimal_root = types.ModuleType("ml_ecosystem_snapshots")
  minimal_root.__file__ = ml_ecosystem_snapshots.__file__
  minimal_root.__path__ = ml_ecosystem_snapshots.__path__
  monkeypatch.setitem(sys.modules, "ml_ecosystem_snapshots", minimal_root)

  assert exc_mod.__file__ is not None
  spec = importlib.util.spec_from_file_location("_isolated_ml_switcheroo_exceptions", exc_mod.__file__)
  assert spec is not None
  assert spec.loader is not None
  isolated_exc = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, "_isolated_ml_switcheroo_exceptions", isolated_exc)
  spec.loader.exec_module(isolated_exc)
  assert isinstance(isolated_exc, _ExceptionsModuleProtocol)
  assert issubclass(isolated_exc.SnapshotLoadError, isolated_exc.MLSwitcherooError)

  semantics = SemanticsManager()
  cfg = RuntimeConfig(source_framework="torch", target_framework="jax", target_flavour="flax_nnx")
  res = ASTEngine(semantics=semantics, config=cfg).run("import torch\nx = torch.abs(y)\n")
  assert res.success is True
