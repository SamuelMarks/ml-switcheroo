"""Tests for local wheel resolution and requirements hooks."""

import os
from pathlib import Path
from unittest.mock import patch

from pydantic import JsonValue

from ml_switcheroo.sphinx_ext.hooks import (
  bundle_on_device_wheels,
  copy_wheel_and_reqs,
  find_local_wheel,
)


def test_find_local_wheel_cdd_python(tmp_path: Path) -> None:
  """Verifies finding cdd wheel in cdd-python/dist.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()
  cdd_dir = tmp_path / "cdd-python"
  cdd_dist = cdd_dir / "dist"
  cdd_dist.mkdir(parents=True)
  whl = cdd_dist / "cdd-0.0.99rc46-py3-none-any.whl"
  whl.write_text("whl content")

  res = find_local_wheel(root_dir, "cdd")
  assert res is not None
  assert res.name == "cdd-0.0.99rc46-py3-none-any.whl"


def test_find_local_wheel_python_cdd(tmp_path: Path) -> None:
  """Verifies finding cdd wheel in python-cdd root.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()
  cdd_dir = tmp_path / "python-cdd"
  cdd_dir.mkdir()
  whl = cdd_dir / "python_cdd-0.1.0-py3-none-any.whl"
  whl.write_text("whl content")

  res = find_local_wheel(root_dir, "cdd")
  assert res is not None
  assert res.name == "python_cdd-0.1.0-py3-none-any.whl"


def test_find_local_wheel_generic_package(tmp_path: Path) -> None:
  """Verifies finding generic package wheel with exact match priority.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()
  pkg_dir = tmp_path / "my-pkg"
  pkg_dist = pkg_dir / "dist"
  pkg_dist.mkdir(parents=True)

  whl1 = pkg_dist / "my_pkg_cli-1.0.0-py3-none-any.whl"
  whl1.write_text("content1")
  os.utime(whl1, (200, 200))

  whl2 = pkg_dist / "my_pkg-1.0.0-py3-none-any.whl"
  whl2.write_text("content2")
  os.utime(whl2, (100, 100))

  res = find_local_wheel(root_dir, "my-pkg")
  assert res is not None
  assert res.name == "my_pkg-1.0.0-py3-none-any.whl"

  # Now test when only inexact matching wheel is present
  whl2.unlink()
  res_inexact = find_local_wheel(root_dir, "my-pkg")
  assert res_inexact is not None
  assert res_inexact.name == "my_pkg_cli-1.0.0-py3-none-any.whl"


def test_find_local_wheel_build_fallback(tmp_path: Path) -> None:
  """Verifies building wheel when repo exists without pre-built wheels.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()
  cdd_dir = tmp_path / "cdd-python"
  cdd_dir.mkdir()
  (cdd_dir / "pyproject.toml").write_text("[project]" + chr(10) + "name='cdd'")

  def mock_run(*args: list[JsonValue], **kwargs: dict[str, JsonValue]) -> None:
    """Execute mock_run test helper.

    Args:
        args: Positional arguments tuple or list.
        kwargs: Keyword arguments mapping.
    """
    dist = cdd_dir / "dist"
    dist.mkdir(parents=True, exist_ok=True)
    (dist / "cdd-1.0.0-py3-none-any.whl").write_text("built")

  with patch("subprocess.run", side_effect=mock_run):
    res = find_local_wheel(root_dir, "cdd")
    assert res is not None
    assert res.name == "cdd-1.0.0-py3-none-any.whl"


def test_find_local_wheel_build_error(tmp_path: Path) -> None:
  """Verifies build failure handling in find_local_wheel.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()
  cdd_dir = tmp_path / "cdd-python"
  cdd_dir.mkdir()
  (cdd_dir / "setup.py").write_text("setup()")

  with patch("subprocess.run", side_effect=RuntimeError("Build failed")):
    res = find_local_wheel(root_dir, "cdd")
    assert res is None


def test_copy_wheel_and_reqs_local_grab(tmp_path: Path) -> None:
  """Verifies copy_wheel_and_reqs copies local sibling wheels and handles git+ lines.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  src_dir = root_dir / "src" / "ml_switcheroo" / "sphinx_ext"
  src_dir.mkdir(parents=True)
  mock_file = src_dir / "hooks.py"
  mock_file.touch()

  cdd_dir = tmp_path / "cdd-python"
  cdd_dist = cdd_dir / "dist"
  cdd_dist.mkdir(parents=True)
  cdd_whl = cdd_dist / "cdd-0.0.99-py3-none-any.whl"
  cdd_whl.write_text("cdd wheel")

  nl = chr(10)
  reqs_content = (
    nl.join(
      [
        "cdd @ git+https://github.com/offscale/cdd-python.git@master ; platform_system!='Emscripten'",
        "cdd @ https://github.com/offscale/cdd-python/releases/download/v0.0.99/cdd-0.0.99-py3-none-any.whl ; platform_system=='Emscripten'",
        "griffe @ git+https://github.com/SamuelMarks/griffe.git@rest",
        "ml-ir @ git+https://github.com/SamuelMarks/ml-switcheroo-ir.git",
        "custom @ local_path",
        "numpy",
      ]
    )
    + nl
  )

  reqs_file = root_dir / "requirements.txt"
  reqs_file.write_text(reqs_content)

  class _BuilderStub:
    """Typed Sphinx builder stub carrying `outdir`."""

    def __init__(self, d: Path) -> None:
      """Initialize builder output directory.

      Args:
          d: Output directory path.
      """
      self.outdir = str(d)

  class _AppStub:
    """Typed Sphinx app stub carrying `builder`."""

    def __init__(self, d: Path) -> None:
      """Initialize Sphinx app stub.

      Args:
          d: Output directory path.
      """
      self.builder = _BuilderStub(d)

  outdir = tmp_path / "out"
  app = _AppStub(outdir)

  import ml_switcheroo.sphinx_ext.hooks

  with patch.object(ml_switcheroo.sphinx_ext.hooks, "__file__", str(mock_file)):
    copy_wheel_and_reqs(app, None)

    static_dst = outdir / "_static"
    assert (static_dst / "cdd-0.0.99-py3-none-any.whl").exists()
    saved_reqs = (static_dst / "requirements.txt").read_text().splitlines()
    assert saved_reqs.count("cdd @ cdd-0.0.99-py3-none-any.whl") == 1
    assert "griffe" in saved_reqs
    assert not any("git+" in line for line in saved_reqs)
    assert "custom @ local_path" in saved_reqs
    assert "numpy" in saved_reqs

    # Re-run when target exists and is up to date (hits 144->146 branch)
    copy_wheel_and_reqs(app, None)
    assert (static_dst / "cdd-0.0.99-py3-none-any.whl").exists()


def test_find_local_wheel_unrelated_wheels(tmp_path: Path) -> None:
  """Verifies find_local_wheel skips non-matching wheels for both cdd and generic packages.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()

  # cdd with unrelated wheel
  cdd_dir = tmp_path / "cdd"
  cdd_dir.mkdir()
  (cdd_dir / "unrelated-1.0.whl").write_text("x")
  (cdd_dir / "cdd-1.0.0-py3-none-any.whl").write_text("cdd")

  res = find_local_wheel(root_dir, "cdd")
  assert res is not None
  assert res.name == "cdd-1.0.0-py3-none-any.whl"

  # generic pkg with unrelated wheel
  pkg_dir = tmp_path / "my-pkg"
  pkg_dir.mkdir()
  (pkg_dir / "other-1.0.whl").write_text("x")
  (pkg_dir / "my_pkg-1.0.whl").write_text("y")

  res_pkg = find_local_wheel(root_dir, "my-pkg")
  assert res_pkg is not None
  assert res_pkg.name == "my_pkg-1.0.whl"


def test_find_local_wheel_fallback_across_candidates(tmp_path: Path) -> None:
  """Verifies candidate iteration when first candidate has no wheels and no build file.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()

  # Candidate 1 exists but is empty
  p1_dir = tmp_path / "multi-name"
  p1_dir.mkdir()

  # Candidate 2 exists and has a wheel
  p2_dir = tmp_path / "multi_name"
  p2_dir.mkdir()
  (p2_dir / "multi_name-1.0.whl").write_text("wheel")

  res = find_local_wheel(root_dir, "multi-name")
  assert res is not None
  assert res.name == "multi_name-1.0.whl"


def test_find_local_wheel_build_no_dist_or_no_wheels(tmp_path: Path) -> None:
  """Verifies fallback across candidates when build produces no wheels or fails.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()

  # Candidate 1 has setup.py and dist dir, but build produces no .whl files
  b1_dir = tmp_path / "build-empty"
  b1_dir.mkdir()
  (b1_dir / "setup.py").write_text("setup()")
  (b1_dir / "dist").mkdir()

  # Candidate 2 has pre-built wheel
  b2_dir = tmp_path / "build_empty"
  b2_dir.mkdir()
  (b2_dir / "build_empty-1.0.whl").write_text("built")

  with patch("subprocess.run", return_value=None):
    res = find_local_wheel(root_dir, "build-empty")
    assert res is not None
    assert res.name == "build_empty-1.0.whl"


def test_find_local_wheel_build_no_dist_dir(tmp_path: Path) -> None:
  """Verifies candidate fallback when build completes but dist directory is not created.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()

  # Candidate 1 has setup.py, but no dist directory after build
  b1_dir = tmp_path / "nodist-pkg"
  b1_dir.mkdir()
  (b1_dir / "setup.py").write_text("setup()")

  # Candidate 2 has pre-built wheel
  b2_dir = tmp_path / "nodist_pkg"
  b2_dir.mkdir()
  (b2_dir / "nodist_pkg-1.0.whl").write_text("built")

  with patch("subprocess.run", return_value=None):
    res = find_local_wheel(root_dir, "nodist-pkg")
    assert res is not None
    assert res.name == "nodist_pkg-1.0.whl"


def test_copy_wheel_and_reqs_http_non_github_or_non_whl(tmp_path: Path) -> None:
  """Verifies copy_wheel_and_reqs handles http requirements not from github or not wheels.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  src_dir = root_dir / "src" / "ml_switcheroo" / "sphinx_ext"
  src_dir.mkdir(parents=True)
  mock_file = src_dir / "hooks.py"
  mock_file.touch()

  nl = chr(10)
  reqs_content = (
    nl.join(
      [
        "pkg1 @ http://gitlab.com/repo/pkg1.whl",
        "pkg2 @ https://github.com/repo/pkg2.tar.gz",
      ]
    )
    + nl
  )
  reqs_file = root_dir / "requirements.txt"
  reqs_file.write_text(reqs_content)

  class _BuilderStub:
    """Typed Sphinx builder stub carrying `outdir`."""

    def __init__(self, d: Path) -> None:
      """Initialize builder output directory.

      Args:
          d: Output directory path.
      """
      self.outdir = str(d)

  class _AppStub:
    """Typed Sphinx app stub carrying `builder`."""

    def __init__(self, d: Path) -> None:
      """Initialize Sphinx app stub.

      Args:
          d: Output directory path.
      """
      self.builder = _BuilderStub(d)

  outdir = tmp_path / "out"
  app = _AppStub(outdir)

  import ml_switcheroo.sphinx_ext.hooks

  with patch.object(ml_switcheroo.sphinx_ext.hooks, "__file__", str(mock_file)):
    copy_wheel_and_reqs(app, None)

  static_dst = outdir / "_static"
  saved_reqs = (static_dst / "requirements.txt").read_text().splitlines()
  assert "pkg1 @ http://gitlab.com/repo/pkg1.whl" in saved_reqs
  assert "pkg2 @ https://github.com/repo/pkg2.tar.gz" in saved_reqs


def test_bundle_on_device_wheels_and_zero_pytorch(tmp_path: Path) -> None:
  """Verify zero_pytorch wheel discovery and wheels.json manifest generation.

  Args:
      tmp_path (Path): Temporary test directory.
  """
  import json

  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()

  zp_dir = tmp_path / "zero-pytorch" / "dist"
  zp_dir.mkdir(parents=True)
  (zp_dir / "unrelated-0.1.0-py3-none-any.whl").write_text("unrelated")
  zp_whl = zp_dir / "zero_torch-2.10.0-py3-none-any.whl"
  zp_whl.write_text("zero_torch wheel")

  zj_dir = tmp_path / "zero-jax" / "dist"
  zj_dir.mkdir(parents=True)
  zj_whl = zj_dir / "zero_jax-0.4.30-py3-none-any.whl"
  zj_whl.write_text("zero_jax wheel")

  found_zp = find_local_wheel(root_dir, "zero_pytorch")
  assert found_zp is not None
  assert found_zp.name == "zero_torch-2.10.0-py3-none-any.whl"

  static_dst = tmp_path / "static_out"
  bundled = bundle_on_device_wheels(root_dir, static_dst, "ml_switcheroo-0.1.0-py3-none-any.whl")
  assert "zero_jax-0.4.30-py3-none-any.whl" in bundled
  assert "zero_torch-2.10.0-py3-none-any.whl" in bundled
  assert bundled[-1] == "ml_switcheroo-0.1.0-py3-none-any.whl"

  manifest_text = (static_dst / "wheels.json").read_text(encoding="utf-8")
  assert manifest_text.endswith("\n")
  manifest = json.loads(manifest_text)
  assert manifest["wheels"] == bundled

  # Second call when target wheel already exists and is newer/equal
  bundled2 = bundle_on_device_wheels(root_dir, static_dst, "zero_jax-0.4.30-py3-none-any.whl")
  assert bundled2.count("zero_jax-0.4.30-py3-none-any.whl") == 1


def test_pinned_wheels_and_stale_purge(tmp_path: Path) -> None:
  """Verify pinned wheel matching, build pin fallback, and stale wheel purging in static_dst.

  Args:
      tmp_path: Temporary test directory.
  """
  root_dir = tmp_path / "ml-switcheroo"
  root_dir.mkdir()
  nl = chr(10)
  (root_dir / "requirements.txt").write_text(
    nl.join(
      [
        "ml-switcheroo-ir @ https://github.com/SamuelMarks/ml-switcheroo-ir/releases/download/v0.0.11/ml_switcheroo_ir-0.0.11-py3-none-any.whl",
        "ml-switcheroo-compiler @ https://github.com/SamuelMarks/ml-switcheroo-compiler/releases/download/v0.0.6/ml_switcheroo_compiler-0.0.6-py3-none-any.whl",
        "zero-torch @ https://github.com/SamuelMarks/zero-pytorch/releases/download/v2.10.0/zero_pytorch-2.10.0-py3-none-any.whl",
      ]
    )
    + nl,
    encoding="utf-8",
  )

  # Sibling repo has only stale 0.0.8 and pyproject.toml builds 0.0.8 -> skipped
  ir_dir = tmp_path / "ml-switcheroo-ir"
  ir_dist = ir_dir / "dist"
  ir_dist.mkdir(parents=True)
  (ir_dir / "pyproject.toml").write_text("[project]" + nl + "name='ml-switcheroo-ir'", encoding="utf-8")
  (ir_dist / "ml_switcheroo_ir-0.0.8-py3-none-any.whl").write_text("stale", encoding="utf-8")
  (ir_dist / "unversioned.whl").write_text("unversioned", encoding="utf-8")

  with patch("subprocess.run", return_value=None):
    assert find_local_wheel(root_dir, "ml-switcheroo-ir") is None

  # When build produces exact pinned 0.0.11 wheel -> selected
  def build_pinned(*args: list[JsonValue], **kwargs: dict[str, JsonValue]) -> None:
    """Create pinned 0.0.11 wheel during simulated build.

    Args:
        args: Positional subprocess arguments.
        kwargs: Keyword subprocess arguments.
    """
    (ir_dist / "ml_switcheroo_ir-0.0.11-py3-none-any.whl").write_text("fresh", encoding="utf-8")

  with patch("subprocess.run", side_effect=build_pinned):
    built_pin = find_local_wheel(root_dir, "ml-switcheroo-ir")
    assert built_pin is not None
    assert built_pin.name == "ml_switcheroo_ir-0.0.11-py3-none-any.whl"

  # Remove sibling repo to test pre-staged static_dst bundling + stale wheel purging
  import shutil

  shutil.rmtree(ir_dir)
  static_dst = tmp_path / "static_staged"
  static_dst.mkdir()
  (static_dst / "ml_switcheroo_ir-0.0.8-py3-none-any.whl").write_text("old-ir", encoding="utf-8")
  (static_dst / "ml_switcheroo_ir-0.0.11-py3-none-any.whl").write_text("new-ir", encoding="utf-8")
  (static_dst / "zero_mlx-0.0.1rc1-py3-none-any.whl").write_text("old-mlx", encoding="utf-8")
  (static_dst / "zero_mlx-0.1.0-py3-none-any.whl").write_text("new-mlx", encoding="utf-8")
  (static_dst / "unversioned.whl").write_text("unversioned", encoding="utf-8")
  (static_dst / "ml_switcheroo-0.0.5-py3-none-any.whl").write_text("old-main", encoding="utf-8")
  (static_dst / "ml_switcheroo-0.0.6-py3-none-any.whl").write_text("new-main", encoding="utf-8")

  bundled = bundle_on_device_wheels(root_dir, static_dst, "ml_switcheroo-0.0.6-py3-none-any.whl")
  assert bundled == [
    "ml_switcheroo_ir-0.0.11-py3-none-any.whl",
    "zero_mlx-0.1.0-py3-none-any.whl",
    "ml_switcheroo-0.0.6-py3-none-any.whl",
  ]
  assert not (static_dst / "ml_switcheroo_ir-0.0.8-py3-none-any.whl").exists()
  assert not (static_dst / "zero_mlx-0.0.1rc1-py3-none-any.whl").exists()
  assert not (static_dst / "ml_switcheroo-0.0.5-py3-none-any.whl").exists()
