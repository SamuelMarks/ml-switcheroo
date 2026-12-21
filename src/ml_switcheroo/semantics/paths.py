"""Path Resolution Utilities for Semantics and Ecosystem Snapshots.

Delegates default ODL YAML root and operation directory resolution to
``ml_ecosystem_snapshots.odl`` while supporting explicit directory overrides
for isolated unit tests and prioritizing installed ``ml_ecosystem_snapshots``
bundles over stale user caches.
"""

from __future__ import annotations

import os
from importlib.resources import files
from pathlib import Path

from ml_ecosystem_snapshots.network_env import get_custom_snapshots_paths
from ml_ecosystem_snapshots.odl import get_odl_operations_dir, get_odl_root_dir


def resolve_semantics_dir(override: Path | None = None) -> Path:
  """Locate the root directory containing ODL YAML semantic specifications.

  Args:
      override: Optional explicit directory path for unit-test isolation.

  Returns:
      ``override`` when provided, otherwise ``ml_ecosystem_snapshots.odl.get_odl_root_dir()``.
  """
  if override is not None:
    return override
  return get_odl_root_dir()


def resolve_odl_operations_dir(override: Path | None = None) -> Path:
  """Locate the directory containing atomic ODL ``*.yaml`` operation specifications.

  Args:
      override: Optional semantics root override directory.

  Returns:
      ``<root>/operations`` (or ``<root>/odl`` if an existing legacy test directory is supplied).
  """
  base = resolve_semantics_dir(override)
  if base == get_odl_root_dir():
    return get_odl_operations_dir()
  if (base / "operations").is_dir():
    return base / "operations"
  if (base / "odl").is_dir():
    return base / "odl"
  return base / "operations"


def _resolve_env_or_custom_snapshots_dir() -> Path | None:
  """Check ``$ML_SNAPSHOTS_PATH``, custom ecosystem paths, and ``$ML_ECOSYSTEM_SNAPSHOTS_DIR``.

  Returns:
      First existing configured snapshot directory ``Path``, or ``None``.
  """
  env_val = os.environ.get("ML_SNAPSHOTS_PATH")
  if env_val:
    env_path = Path(env_val)
    if env_path.exists():
      return env_path

  for custom_dir in get_custom_snapshots_paths():
    custom_path = Path(custom_dir)
    if custom_path.exists():
      return custom_path

  env_eco = os.environ.get("ML_ECOSYSTEM_SNAPSHOTS_DIR")
  if env_eco:
    eco_path = Path(env_eco)
    if eco_path.exists():
      return eco_path

  return None


def _resolve_installed_package_snapshots_dir() -> Path | None:
  """Locate the bundled ``snapshots/`` directory inside the installed ``ml_ecosystem_snapshots`` package.

  Returns:
      Installed ``ml_ecosystem_snapshots/snapshots`` ``Path`` if present, otherwise ``None``.
  """
  try:
    pkg_snap = Path(str(files("ml_ecosystem_snapshots.snapshots")))
    if pkg_snap.exists():
      return pkg_snap
  except (OSError, KeyError, ValueError, TypeError, ModuleNotFoundError):
    pass
  return None


def resolve_snapshots_dir(override: Path | None = None) -> Path:
  """Locate the directory containing framework snapshots and mapping overlays.

  Priority Order:
      1. Explicit ``override`` path when supplied.
      2. ``$ML_SNAPSHOTS_PATH`` environment variable.
      3. Custom snapshot paths from ``ml_ecosystem_snapshots.network_env``.
      4. ``$ML_ECOSYSTEM_SNAPSHOTS_DIR`` environment variable.
      5. Installed ``ml_ecosystem_snapshots.snapshots`` package directory.
      6. Sibling repository ``../ml-ecosystem-snapshots/src/ml_ecosystem_snapshots/snapshots/``
         or ``../ml-ecosystem-snapshots/snapshots/``.
      7. User cache directory ``~/.cache/ml_ecosystem_snapshots/``.
      8. Canonical sibling fallback path ``../ml-ecosystem-snapshots``.

  Args:
      override: Optional explicit snapshot directory override.

  Returns:
      Resolved filesystem ``Path`` to the snapshots directory.
  """
  if override is not None:
    return override

  configured = _resolve_env_or_custom_snapshots_dir()
  if configured is not None:
    return configured

  installed = _resolve_installed_package_snapshots_dir()
  if installed is not None:
    return installed

  repos_root = resolve_semantics_dir().parent.parent.parent.parent
  for repo_name in ("ml-ecosystem-snapshots", "ml-framework-snapshots"):
    eco_snap = repos_root / repo_name / "src" / "ml_ecosystem_snapshots" / "snapshots"
    if eco_snap.exists():
      return eco_snap

    eco_snap_direct = repos_root / repo_name / "snapshots"
    if eco_snap_direct.exists():
      return eco_snap_direct

  cache_snap = Path.home() / ".cache" / "ml_ecosystem_snapshots" / "snapshots"
  if cache_snap.exists():
    return cache_snap
  cache_dir = Path.home() / ".cache" / "ml_ecosystem_snapshots"
  if cache_dir.exists():
    return cache_dir

  return repos_root / "ml-ecosystem-snapshots"


__all__ = [
  "files",
  "get_custom_snapshots_paths",
  "get_odl_operations_dir",
  "get_odl_root_dir",
  "resolve_odl_operations_dir",
  "resolve_semantics_dir",
  "resolve_snapshots_dir",
]
