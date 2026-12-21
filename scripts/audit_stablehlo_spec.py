"""Audit the StableHLO specification to find missing operations.

This script downloads the StableHLO spec and compares it with
implemented operations to identify and output missing ones.
"""

import importlib.resources as resources
import json
import logging
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from ml_ecosystem_snapshots.odl import get_odl_operations_dir
from ml_switcheroo_types import Ok
from pydantic import JsonValue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ml_switcheroo.semantics.schema import parse_strict_odl_yaml_str


def get_pip_cache_dir() -> Path:
  """Get a common cache directory location for pip across platforms.

  Returns:
      Path to pip cache directory or platform-appropriate fallback.
  """
  env_cache = os.environ.get("PIP_CACHE_DIR")
  if env_cache:
    return Path(env_cache)
  try:
    home = Path.home()
  except (RuntimeError, OSError, KeyError):
    return Path(tempfile.gettempdir()) / "pip"

  plat: str = sys.platform
  if plat == "darwin":
    return home / "Library" / "Caches" / "pip"
  if plat == "win32":
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
      return Path(local_app_data) / "pip" / "cache"
    return home / "AppData" / "Local" / "pip" / "cache"
  xdg_cache = os.environ.get("XDG_CACHE_HOME")
  if xdg_cache:
    return Path(xdg_cache) / "pip"
  return home / ".cache" / "pip"


def get_fallback_raw_url(url: str) -> str | None:
  """Construct a fallback CDN/raw HTTPS URL if GitHub raw is rate-limited.

  Args:
      url: The primary URL to convert.

  Returns:
      A fallback HTTPS raw URL if applicable, or None.
  """
  raw_github_prefix = "https://raw.githubusercontent.com/"
  if url.startswith(raw_github_prefix):
    parts = url[len(raw_github_prefix) :].split("/", 3)
    if len(parts) == 4:
      owner, repo, branch, path = parts
      return f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{branch}/{path}"
  return None


def fetch_raw_https(url: str) -> str:
  """Download specification text directly via HTTPS raw GET.

  Args:
      url: The URL to download from.

  Returns:
      Downloaded content as string.

  Raises:
      RuntimeError: If download fails.
  """
  req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
  try:
    with urllib.request.urlopen(req) as response:
      return str(response.read().decode("utf-8"))
  except Exception as e:
    raise RuntimeError(f"Failed to download spec: {e}") from e


def download_spec(
  url: str = "https://raw.githubusercontent.com/openxla/stablehlo/main/docs/spec.md",
  cache_path: Path | None = None,
  force_download: bool = False,
) -> str:
  """Download or retrieve cached StableHLO specification markdown content.

  Checks pip common cache location first. If missing or invalid, falls back to
  HTTPS raw GET and stores the result in the cache location.

  Args:
      url: The URL to download the specification from.
      cache_path: Optional custom cache file path. Defaults to pip cache.
      force_download: If True, bypass cache and fetch directly via HTTPS.

  Returns:
      The specification markdown string.

  Raises:
      RuntimeError: If both cache retrieval and HTTPS downloads fail.
  """
  filename = "stablehlo_spec.md" if Path(url).name == "spec.md" else (Path(url).name or "spec.md")
  target_cache = cache_path or (get_pip_cache_dir() / "ml_switcheroo" / filename)

  if not force_download and target_cache.exists():
    try:
      cached_content = target_cache.read_text(encoding="utf-8")
      if cached_content.strip():
        return cached_content
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
      logging.getLogger(__name__).debug("Cached StableHLO spec read failed (%s): %s", target_cache, exc)

  last_error: Exception | None = None
  downloaded_content: str | None = None

  try:
    downloaded_content = fetch_raw_https(url)
  except (OSError, urllib.error.URLError, ValueError, RuntimeError) as primary_err:
    last_error = primary_err
    fallback_url = get_fallback_raw_url(url)
    if fallback_url:
      try:
        downloaded_content = fetch_raw_https(fallback_url)
      except (OSError, urllib.error.URLError, ValueError, RuntimeError) as fallback_err:
        last_error = fallback_err

  if downloaded_content is not None:
    try:
      target_cache.parent.mkdir(parents=True, exist_ok=True)
      target_cache.write_text(downloaded_content, encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
      logging.getLogger(__name__).debug("StableHLO spec cache write skipped (%s): %s", target_cache, exc)
    return downloaded_content

  if target_cache.exists():
    try:
      fallback_content = target_cache.read_text(encoding="utf-8")
      if fallback_content.strip():
        return fallback_content
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
      logging.getLogger(__name__).debug("Fallback StableHLO spec cache read failed (%s): %s", target_cache, exc)

  raise RuntimeError(f"Failed to download spec: {last_error}") from last_error


def parse_stablehlo_ops(content: str) -> list[str]:
  """Parse operation names from markdown headings (### op_name).

  Args:
      content: The StableHLO specification markdown text.

  Returns:
      List of parsed operation names.
  """
  ops: list[str] = []
  for line in content.splitlines():
    m = re.match(r"^###\s+([a-z0-9_]+)$", line)
    if m:
      ops.append(m.group(1))
  return ops


def load_snapshot_stablehlo_ops() -> list[str]:
  """Load official StableHLO operation names from ``ml_ecosystem_snapshots`` (``stablehlo_v1.20.0.json``).

  Returns:
      Sorted list of StableHLO operation names without the ``stablehlo.`` dialect prefix.
  """
  ops: set[str] = set()
  snap_path = resources.files("ml_ecosystem_snapshots.snapshots").joinpath("stablehlo_v1.20.0.json")
  payload: JsonValue = json.loads(snap_path.read_text(encoding="utf-8"))
  if isinstance(payload, dict):
    cats = payload.get("categories")
    if isinstance(cats, dict):
      raw_ops = cats.get("operations")
      if isinstance(raw_ops, list):
        for entry in raw_ops:
          if isinstance(entry, dict):
            api_path = entry.get("api_path")
            if isinstance(api_path, str) and api_path.startswith("stablehlo."):
              ops.add(api_path[len("stablehlo.") :])
  return sorted(ops)


def _extract_stablehlo_op_from_file(yaml_path: Path) -> str | None:
  """Extract an implemented StableHLO operation name from a single ODL YAML file.

  Args:
      yaml_path: Path to a discrete ODL ``*.yaml`` file.

  Returns:
      StableHLO operation name without ``stablehlo.`` prefix if found, otherwise ``None``.
  """
  try:
    parsed = parse_strict_odl_yaml_str(yaml_path.read_text(encoding="utf-8"))
    if isinstance(parsed, Ok) and isinstance(parsed.value, dict):
      variants = parsed.value.get("variants")
      if isinstance(variants, dict) and "stablehlo" in variants:
        shlo_var = variants["stablehlo"]
        if isinstance(shlo_var, dict):
          api = shlo_var.get("api", "")
          if isinstance(api, str) and api.startswith("stablehlo."):
            return api[len("stablehlo.") :]
  except (OSError, ValueError, TypeError, RuntimeError) as exc:
    logging.getLogger(__name__).debug("Skipping unreadable ODL file %s: %s", yaml_path, exc)
  return None


def load_implemented_stablehlo_ops(odl_dir: Path) -> set[str]:
  """Load implemented StableHLO ops from ODL yaml files.

  Args:
      odl_dir: Path to directory containing ODL definitions.

  Returns:
      Set of operation names implemented for StableHLO.
  """
  implemented: set[str] = set()
  if not odl_dir.exists():
    return implemented

  for p in odl_dir.glob("*.yaml"):
    op_name = _extract_stablehlo_op_from_file(p)
    if op_name is not None:
      implemented.add(op_name)

  return implemented


def generate_reports(
  official_ops: list[str],
  implemented_ops: set[str],
  missing_ops: list[str],
  json_output: Path,
  md_output: Path,
) -> None:
  """Write JSON and Markdown audit reports.

  Args:
      official_ops: All official operation names.
      implemented_ops: Set of implemented operation names.
      missing_ops: List of missing operation names.
      json_output: Output path for JSON report.
      md_output: Output path for Markdown report.
  """
  out = {
    "official_ops": sorted(official_ops),
    "implemented": sorted(list(implemented_ops)),
    "missing": missing_ops,
  }

  with open(json_output, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
    f.write(chr(10))

  with open(md_output, "w", encoding="utf-8") as f:
    f.write("# StableHLO Dialect Operator Coverage Audit" + chr(10) + chr(10))
    f.write(f"- **Total Official Ops**: {len(official_ops)}" + chr(10))
    f.write(f"- **Implemented Ops**: {len(implemented_ops)}" + chr(10))
    f.write(f"- **Missing Ops**: {len(missing_ops)}" + chr(10))
    coverage_pct = (len(implemented_ops & set(official_ops)) / len(official_ops) * 100.0) if official_ops else 100.0
    f.write(f"- **Dialect Coverage**: {coverage_pct:.1f}%" + chr(10) + chr(10))
    if missing_ops:
      f.write("## Missing Operations" + chr(10) + chr(10))
      for op in missing_ops:
        f.write(f"- [ ] Implement `{op}`" + chr(10))
    else:
      f.write("## Supported StableHLO Operations" + chr(10) + chr(10))
      for op in sorted(list(implemented_ops)):
        f.write(f"- [x] `{op}`" + chr(10))


def main(
  spec_url: str = "https://raw.githubusercontent.com/openxla/stablehlo/main/docs/spec.md",
  odl_dir: Path | None = None,
  json_output: Path = Path("audit_stablehlo.json"),
  md_output: Path = Path("audit_stablehlo.md"),
  content: str | None = None,
  cache_path: Path | None = None,
  force_download: bool = False,
) -> int:
  """Main execution function for StableHLO specification audit.

  Args:
      spec_url: URL to StableHLO specification (or ``'snapshot'`` to load ``stablehlo_v1.20.0.json``).
      odl_dir: Optional path to directory containing ODL definitions (defaults to ``ml_ecosystem_snapshots.odl``).
      json_output: Path for JSON output.
      md_output: Path for Markdown output.
      content: Optional pre-loaded spec content string.
      cache_path: Optional custom cache file path. Defaults to pip cache.
      force_download: If True, bypass cache and fetch directly via HTTPS.

  Returns:
      Exit code (0 if all implemented, 1 if missing ops).
  """
  local_legacy = Path("src/ml_switcheroo/semantics/odl")
  resolved_odl_dir = (
    odl_dir if odl_dir is not None else (local_legacy if local_legacy.exists() else get_odl_operations_dir())
  )

  if content is None and spec_url == "snapshot":
    ops = load_snapshot_stablehlo_ops()
  else:
    if content is None:
      try:
        content = download_spec(spec_url, cache_path=cache_path, force_download=force_download)
      except RuntimeError as e:
        print(str(e))
        return 1
    ops = parse_stablehlo_ops(content)

  implemented = load_implemented_stablehlo_ops(resolved_odl_dir)
  missing = sorted(list(set(ops) - implemented))

  generate_reports(ops, implemented, missing, json_output, md_output)

  print(f"Found {len(ops)} total ops.")
  print(f"Implemented: {len(implemented)}")
  print(f"Missing: {len(missing)}")

  return 1 if missing else 0


if __name__ == "__main__":
  sys.exit(main())
