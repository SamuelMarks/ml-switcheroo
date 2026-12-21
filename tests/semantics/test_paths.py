"""Test suite for the Paths module."""

import os
import pathlib
from pathlib import Path
from unittest.mock import patch

import ml_switcheroo.semantics.paths as paths
from ml_switcheroo.semantics.paths import (
  _resolve_installed_package_snapshots_dir,
  resolve_odl_operations_dir,
  resolve_semantics_dir,
  resolve_snapshots_dir,
)


def test_resolve_semantics_dir_local(tmp_path: pathlib.Path) -> None:
  """Resolves semantics directory to `ml_ecosystem_snapshots.odl.get_odl_root_dir()` or explicit override.

  Args:
      tmp_path: Temporary directory fixture.
  """
  assert resolve_semantics_dir() == paths.get_odl_root_dir()
  assert resolve_semantics_dir(override=tmp_path) == tmp_path


def test_resolve_semantics_dir_fallback(tmp_path: pathlib.Path) -> None:
  """Resolves ODL operations directory across default, `operations/`, `odl/`, and empty override roots.

  Args:
      tmp_path: Temporary directory fixture.
  """
  assert resolve_odl_operations_dir() == paths.get_odl_operations_dir()

  empty_override = tmp_path / "empty_sem"
  empty_override.mkdir()
  assert resolve_odl_operations_dir(empty_override) == empty_override / "operations"

  legacy_override = tmp_path / "legacy_sem"
  (legacy_override / "odl").mkdir(parents=True)
  assert resolve_odl_operations_dir(legacy_override) == legacy_override / "odl"

  modern_override = tmp_path / "modern_sem"
  (modern_override / "operations").mkdir(parents=True)
  assert resolve_odl_operations_dir(modern_override) == modern_override / "operations"


def test_resolve_semantics_dir_fallback_exception(tmp_path: pathlib.Path) -> None:
  """Resolves installed snapshots package directory and handles `files()` `OSError` fallback cleanly.

  Args:
      tmp_path: Temporary directory fixture.
  """
  assert _resolve_installed_package_snapshots_dir() is not None
  assert resolve_snapshots_dir(override=tmp_path) == tmp_path
  with patch("ml_switcheroo.semantics.paths.files", side_effect=OSError("Test Exception")):
    assert _resolve_installed_package_snapshots_dir() is None
  with patch("ml_switcheroo.semantics.paths.files", return_value=str(tmp_path / "nonexistent_pkg_snap")):
    assert _resolve_installed_package_snapshots_dir() is None


def test_resolve_snapshots_dir_priority_env_ecosystem(tmp_path: pathlib.Path) -> None:
  """Resolves snapshots directory from ML_ECOSYSTEM_SNAPSHOTS_DIR first.

  Args:
      tmp_path: Temporary directory fixture.
  """
  env_dir = tmp_path / "custom_ecosystem_snapshots"
  env_dir.mkdir()
  with patch.dict(os.environ, {"ML_ECOSYSTEM_SNAPSHOTS_DIR": str(env_dir)}):
    assert resolve_snapshots_dir() == env_dir


def test_resolve_snapshots_dir_env_ecosystem_nonexistent(tmp_path: pathlib.Path) -> None:
  """Ignores ML_ECOSYSTEM_SNAPSHOTS_DIR if the directory does not exist.

  Args:
      tmp_path: Temporary directory fixture.
  """
  non_existent = tmp_path / "non_existent_eco"
  fake_home = tmp_path / "home"
  with (
    patch.dict(os.environ, {"ML_ECOSYSTEM_SNAPSHOTS_DIR": str(non_existent)}, clear=True),
    patch("pathlib.Path.home", return_value=fake_home),
    patch("ml_switcheroo.semantics.paths.resolve_semantics_dir") as mock_resolve,
  ):
    mock_resolve.return_value = tmp_path / "src" / "ml_switcheroo" / "semantics"
    # Should not resolve to non_existent
    res = resolve_snapshots_dir()
    assert res != non_existent


def test_resolve_snapshots_dir_sibling_ecosystem(tmp_path: pathlib.Path) -> None:
  """Resolves snapshots from sibling ml-ecosystem-snapshots directory when installed package is absent.

  Args:
      tmp_path: Temporary directory fixture.
  """
  repos_root = tmp_path / "repos"
  sem_dir = repos_root / "ml-switcheroo" / "src" / "ml_switcheroo" / "semantics"
  eco_snapshots = repos_root / "ml-ecosystem-snapshots" / "src" / "ml_ecosystem_snapshots" / "snapshots"
  eco_snapshots.mkdir(parents=True)

  fake_home = tmp_path / "empty_home"
  with (
    patch.dict(os.environ, {}, clear=True),
    patch("pathlib.Path.home", return_value=fake_home),
    patch("ml_switcheroo.semantics.paths._resolve_installed_package_snapshots_dir", return_value=None),
    patch("ml_switcheroo.semantics.paths.resolve_semantics_dir", return_value=sem_dir),
  ):
    assert resolve_snapshots_dir() == eco_snapshots


def test_resolve_snapshots_dir_sibling_ecosystem_direct(tmp_path: pathlib.Path) -> None:
  """Resolves snapshots from sibling ml-ecosystem-snapshots/snapshots path when installed package is absent.

  Args:
      tmp_path: Temporary directory fixture.
  """
  repos_root = tmp_path / "repos"
  sem_dir = repos_root / "ml-switcheroo" / "src" / "ml_switcheroo" / "semantics"
  eco_snapshots = repos_root / "ml-ecosystem-snapshots" / "snapshots"
  eco_snapshots.mkdir(parents=True)

  fake_home = tmp_path / "empty_home"
  with (
    patch.dict(os.environ, {}, clear=True),
    patch("pathlib.Path.home", return_value=fake_home),
    patch("ml_switcheroo.semantics.paths._resolve_installed_package_snapshots_dir", return_value=None),
    patch("ml_switcheroo.semantics.paths.resolve_semantics_dir", return_value=sem_dir),
  ):
    assert resolve_snapshots_dir() == eco_snapshots


def test_resolve_snapshots_dir_user_cache(tmp_path: pathlib.Path) -> None:
  """Resolves snapshots from user cache directory ~/.cache/ml_ecosystem_snapshots/snapshots.

  Args:
      tmp_path: Temporary directory fixture.
  """
  repos_root = tmp_path / "repos"
  sem_dir = repos_root / "ml-switcheroo" / "src" / "ml_switcheroo" / "semantics"
  fake_home = tmp_path / "home"
  cache_snap = fake_home / ".cache" / "ml_ecosystem_snapshots" / "snapshots"
  cache_snap.mkdir(parents=True)

  with (
    patch.dict(os.environ, {}, clear=True),
    patch("pathlib.Path.home", return_value=fake_home),
    patch("ml_switcheroo.semantics.paths._resolve_installed_package_snapshots_dir", return_value=None),
    patch("ml_switcheroo.semantics.paths.resolve_semantics_dir", return_value=sem_dir),
  ):
    assert resolve_snapshots_dir() == cache_snap


def test_resolve_snapshots_dir_user_cache_dir(tmp_path: pathlib.Path) -> None:
  """Resolves snapshots from user cache directory ~/.cache/ml_ecosystem_snapshots.

  Args:
      tmp_path: Temporary directory fixture.
  """
  repos_root = tmp_path / "repos"
  sem_dir = repos_root / "ml-switcheroo" / "src" / "ml_switcheroo" / "semantics"
  fake_home = tmp_path / "home"
  cache_dir = fake_home / ".cache" / "ml_ecosystem_snapshots"
  cache_dir.mkdir(parents=True)

  with (
    patch.dict(os.environ, {}, clear=True),
    patch("pathlib.Path.home", return_value=fake_home),
    patch("ml_switcheroo.semantics.paths._resolve_installed_package_snapshots_dir", return_value=None),
    patch("ml_switcheroo.semantics.paths.resolve_semantics_dir", return_value=sem_dir),
  ):
    assert resolve_snapshots_dir() == cache_dir


def test_resolve_snapshots_dir_fallback(tmp_path: Path) -> None:
  """Resolves snapshots fallback to ml-ecosystem-snapshots when none exists.

  Args:
      tmp_path: Temporary directory fixture.
  """
  repos_root: Path = tmp_path / "repos"
  sem_dir: Path = repos_root / "ml-switcheroo" / "src" / "ml_switcheroo" / "semantics"
  fake_home: Path = tmp_path / "empty_home"

  with (
    patch.dict(os.environ, {}, clear=True),
    patch("pathlib.Path.home", return_value=fake_home),
    patch("ml_switcheroo.semantics.paths._resolve_installed_package_snapshots_dir", return_value=None),
    patch("ml_switcheroo.semantics.paths.resolve_semantics_dir", return_value=sem_dir),
  ):
    expected: Path = repos_root / "ml-ecosystem-snapshots"
    assert resolve_snapshots_dir() == expected


def test_resolve_snapshots_dir_custom_paths(tmp_path: pathlib.Path) -> None:
  """Resolves snapshots directory from custom snapshots path.

  Args:
      tmp_path: Temporary directory fixture.
  """
  custom_dir = tmp_path / "custom_snapshots_env"
  custom_dir.mkdir()
  non_existent = tmp_path / "does_not_exist"
  with patch(
    "ml_switcheroo.semantics.paths.get_custom_snapshots_paths",
    return_value=[str(non_existent), str(custom_dir)],
  ):
    assert resolve_snapshots_dir() == custom_dir


def test_resolve_snapshots_dir_env_snapshots_path(tmp_path: pathlib.Path) -> None:
  """Resolves snapshots directory from ML_SNAPSHOTS_PATH environment variable.

  Args:
      tmp_path: Temporary directory fixture.
  """
  custom_dir = tmp_path / "env_snapshots_path"
  custom_dir.mkdir()
  with patch.dict(os.environ, {"ML_SNAPSHOTS_PATH": str(custom_dir)}, clear=True):
    assert resolve_snapshots_dir() == custom_dir


def test_resolve_snapshots_dir_env_snapshots_path_nonexistent(tmp_path: pathlib.Path) -> None:
  """Continues search when ML_SNAPSHOTS_PATH points to non-existent directory.

  Args:
      tmp_path: Temporary directory fixture.
  """
  non_existent = tmp_path / "non_existent_snapshots_path"
  fallback_dir = tmp_path / "fallback_snapshots"
  fallback_dir.mkdir()
  with patch.dict(
    os.environ, {"ML_SNAPSHOTS_PATH": str(non_existent), "ML_ECOSYSTEM_SNAPSHOTS_DIR": str(fallback_dir)}, clear=True
  ):
    assert resolve_snapshots_dir() == fallback_dir


def test_paths_import_fallback() -> None:
  """Verify `paths.get_custom_snapshots_paths` binds directly to `ml_ecosystem_snapshots.network_env`."""
  from ml_ecosystem_snapshots.network_env import get_custom_snapshots_paths

  assert paths.get_custom_snapshots_paths is get_custom_snapshots_paths


def test_resolve_semantics_dir_files_oserror_fallback(tmp_path: Path) -> None:
  """Verify `resolve_semantics_dir` returns explicit override path cleanly.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  assert resolve_semantics_dir(override=tmp_path) == tmp_path
