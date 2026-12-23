"""Sphinx Build Hooks.

Provides lifecycle hooks to:
1. Register static asset paths (CSS/JS).
2. Copy the distribution wheel to the static directory for the WASM demo.
"""

import typing

if typing.TYPE_CHECKING:
  pass

import json
import logging
import os
import re
import shutil
from pathlib import Path

ON_DEVICE_WHEEL_PACKAGES: tuple[str, ...] = (
  "ml_switcheroo_types",
  "ml_switcheroo_ir",
  "ml_ecosystem_snapshots",
  "cdd",
  "ml_switcheroo_compiler",
  "zero_jax",
  "zero_chex",
  "zero_optax",
  "zero_grain",
  "zero_orbax",
  "zero_flax",
  "zero_pytorch",
  "zero_keras",
  "zero_tensorflow",
  "zero_mlx",
  "zero_pax",
  "zero_zoo",
)

MERMAID_VERSION: typing.Final[str] = "12.4.1"
MERMAID_CDN_URL: typing.Final[str] = f"https://cdn.jsdelivr.net/npm/mermaid@{MERMAID_VERSION}/dist/mermaid.min.js"
MERMAID_BUNDLE_FILENAME: typing.Final[str] = "mermaid.min.js"

_JISON_UNREACHABLE_BREAK_RE: typing.Final[re.Pattern[str]] = re.compile(
  r"(case \d+:(?:let [A-Za-z0-9_$]+=/[^/]+/[gimsuy]*;|if\([^;{}]+?\)return;)?return [^;{}]+?);break;(?=case \d+:|default:|\})"
)
_ESBUILD_UNREACHABLE_VAR_RE: typing.Final[re.Pattern[str]] = re.compile(
  r"(\{return [^{};\"'`]+?);var [A-Za-z_$][A-Za-z0-9_$]*(?=\})"
)
_CHEVROTAIN_UNREACHABLE_EVAL_RE: typing.Final[re.Pattern[str]] = re.compile(
  r"(return [^;{}]+?);\(0,eval\)\([A-Za-z_$][A-Za-z0-9_$]*\)(?=\})"
)


def sanitize_mermaid_bundle(js_source: str) -> str:
  """Strip unreachable Jison ``break;``, hoisted ``var``, and Chevrotain ``(0,eval)`` tokens after ``return``.

  Firefox's SpiderMonkey parser emits ``unreachable code after return statement`` warnings
  on Jison-generated ``case N: return ...; break;`` lexer arms, esbuild UMD wrapper
  ``{return ...; var x}`` blocks, and Chevrotain ``toFastProperties`` ``return ..., t; (0,eval)(t)}``
  blocks. Removing those dead post-return statements preserves identical runtime semantics
  while eliminating browser console warnings.

  Args:
      js_source: Raw ``mermaid.min.js`` JavaScript bundle text.

  Returns:
      Sanitized JavaScript bundle text with post-return dead statements removed.
  """
  without_breaks = _JISON_UNREACHABLE_BREAK_RE.sub(r"\1;", js_source)
  without_vars = _ESBUILD_UNREACHABLE_VAR_RE.sub(r"\1", without_breaks)
  return _CHEVROTAIN_UNREACHABLE_EVAL_RE.sub(r"\1", without_vars)


def stage_mermaid_bundle(root_dir: Path, static_dst: Path, allow_download: bool = False) -> bool:
  """Stage a sanitized local ``mermaid.min.js`` bundle into ``static_dst``.

  Args:
      root_dir: Project root directory containing ``docs/_static``.
      static_dst: Destination ``_static`` directory.
      allow_download: Whether to download ``MERMAID_CDN_URL`` when not yet cached locally.

  Returns:
      True when a sanitized ``mermaid.min.js`` exists in ``static_dst``, otherwise False.
  """
  static_dst.mkdir(exist_ok=True, parents=True)
  target_path = static_dst / MERMAID_BUNDLE_FILENAME
  if target_path.exists():
    existing = target_path.read_text(encoding="utf-8")
    sanitized = sanitize_mermaid_bundle(existing)
    if sanitized != existing:
      target_path.write_text(sanitized, encoding="utf-8")
    return True

  cache_path = root_dir / "docs" / "_static" / MERMAID_BUNDLE_FILENAME
  if cache_path.exists():
    sanitized_cache = sanitize_mermaid_bundle(cache_path.read_text(encoding="utf-8"))
    target_path.write_text(sanitized_cache, encoding="utf-8")
    return True

  if not allow_download:
    return False

  import urllib.request

  print(f"Downloading {MERMAID_CDN_URL} for local Mermaid rendering...")
  try:
    req = urllib.request.Request(MERMAID_CDN_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
      raw_js = resp.read().decode("utf-8")
    target_path.write_text(sanitize_mermaid_bundle(raw_js), encoding="utf-8")
    return True
  except (OSError, ValueError, TypeError, RuntimeError) as exc:
    print(f"Warning: Failed to download {MERMAID_CDN_URL}: {exc}")
    return False


class _SphinxConfigProtocol(typing.Protocol):
  """Protocol for Sphinx config object exposing `html_static_path`.

  Attributes:
      html_static_path: The html static path (`list[str]`).
  """

  html_static_path: list[str]


class _SphinxBuilderProtocol(typing.Protocol):
  """Protocol for Sphinx builder object exposing `outdir`.

  Attributes:
      outdir: The outdir (`str | Path`).
  """

  outdir: str | Path


@typing.runtime_checkable
class SphinxAppConfigProtocol(typing.Protocol):
  """Protocol for Sphinx application exposing `config`.

  Attributes:
      config: The config (`_SphinxConfigProtocol`).
  """

  config: _SphinxConfigProtocol


@typing.runtime_checkable
class SphinxAppBuilderProtocol(typing.Protocol):
  """Protocol for Sphinx application exposing `builder`.

  Attributes:
      builder: The builder (`_SphinxBuilderProtocol`).
  """

  builder: _SphinxBuilderProtocol


@typing.runtime_checkable
class SphinxBareAppProtocol(typing.Protocol):
  """Minimal structural protocol for stub or mock Sphinx application instances."""


SphinxAppUnion: typing.TypeAlias = SphinxAppConfigProtocol | SphinxAppBuilderProtocol | SphinxBareAppProtocol | None


def _has_sphinx_config(app: SphinxAppUnion) -> typing.TypeGuard[SphinxAppConfigProtocol]:
  """Check if `app` exposes a `config` attribute.

  Args:
      app: Candidate Sphinx application.

  Returns:
      True if `app.config` exists.
  """
  return isinstance(app, SphinxAppConfigProtocol)


def _has_sphinx_builder(app: SphinxAppUnion) -> typing.TypeGuard[SphinxAppBuilderProtocol]:
  """Check if `app` exposes a `builder` attribute.

  Args:
      app: Candidate Sphinx application.

  Returns:
      True if `app.builder` exists.
  """
  return isinstance(app, SphinxAppBuilderProtocol)


def add_static_path(app: SphinxAppUnion) -> None:
  """Add the extension's static directory to HTML build configuration.

  Connected to 'builder-inited' event.

  Args:
      app: The Sphinx application object.
  """
  static_path = Path(__file__).parent / "static"
  if static_path.exists() and _has_sphinx_config(app):
    app.config.html_static_path.append(str(static_path.resolve()))


def _candidate_repo_names(pkg: str, clean_pkg: str) -> list[str]:
  """Return ordered sibling directory name candidates for ``pkg``.

  Args:
      pkg: Raw package name.
      clean_pkg: Lowercased stripped package name.

  Returns:
      List of candidate sibling folder names.
  """
  if clean_pkg in ("cdd", "python-cdd", "cdd-python"):
    return ["python-cdd", "cdd-python", "cdd"]
  if clean_pkg in ("zero_pytorch", "zero-pytorch", "zero_torch", "zero-torch"):
    return ["zero-pytorch", "zero_pytorch", "zero-torch", "zero_torch"]
  return [pkg, pkg.replace("-", "_"), pkg.replace("_", "-")]


def _normalize_pkg_key(pkg: str) -> str:
  """Normalize a package identifier to its canonical lookup key.

  Args:
      pkg: Raw package name string.

  Returns:
      Normalized lowercase underscore package key.
  """
  clean = pkg.strip().lower().replace("-", "_")
  if clean in ("cdd", "python_cdd", "cdd_python"):
    return "cdd"
  if clean in ("zero_pytorch", "zero_torch"):
    return "zero_pytorch"
  return clean


def _parse_pinned_wheels(root_dir: Path) -> dict[str, str]:
  """Extract pinned GitHub release wheel filenames from ``requirements.txt``.

  Args:
      root_dir: Project root directory containing ``requirements.txt``.

  Returns:
      Mapping from normalized package key to exact pinned ``.whl`` filename.
  """
  reqs_file = root_dir / "requirements.txt"
  if not reqs_file.exists():
    return {}
  pinned: dict[str, str] = {}
  for raw_line in reqs_file.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#") or " @ " not in line:
      continue
    pkg_raw, url_raw = line.split(" @ ", 1)
    url_or_spec = url_raw.strip().split(";")[0].strip()
    if url_or_spec.startswith(("http://", "https://")) and "github.com" in url_or_spec and ".whl" in url_or_spec:
      pinned[_normalize_pkg_key(pkg_raw)] = url_or_spec.split("/")[-1].split("?")[0]
  return pinned


def _wheel_matches_package(whl: Path, clean_pkg: str, exact_only: bool = False) -> bool:
  """Check whether ``whl`` belongs to package ``clean_pkg``.

  Args:
      whl: Candidate ``.whl`` path.
      clean_pkg: Lowercased stripped package name.
      exact_only: Whether to require an exact distribution prefix match.

  Returns:
      True when ``whl`` matches ``clean_pkg``.
  """
  whl_name = whl.name.lower()
  norm_whl_name = whl_name.replace("-", "_")
  prefix = clean_pkg.replace("-", "_")
  if clean_pkg in ("cdd", "python-cdd", "cdd-python"):
    return whl_name.startswith(("cdd-", "cdd_", "python_cdd"))
  if clean_pkg in ("zero_pytorch", "zero-pytorch", "zero_torch", "zero-torch"):
    return norm_whl_name.startswith(("zero_torch_", "zero_pytorch_"))
  if exact_only:
    return whl_name.startswith((f"{prefix}-", f"{clean_pkg}-"))
  return prefix in norm_whl_name


def _wheel_version_key(whl: Path) -> tuple[tuple[tuple[int, int, str], ...], float]:
  """Compute a deterministic version + modification-time sort key for ``whl``.

  Args:
      whl: Candidate ``.whl`` path.

  Returns:
      Comparable tuple of parsed version segments and filesystem modification time.
  """
  parts = whl.stem.split("-")
  ver_part = parts[1] if len(parts) > 1 else ""
  segments: list[tuple[int, int, str]] = [
    (1, int(tok), "") if tok.isdigit() else (0, 0, tok.lower()) for tok in re.findall(r"\d+|[a-zA-Z]+", ver_part)
  ]
  return (tuple(segments), os.path.getmtime(whl))


def purge_stale_package_wheels(static_dst: Path, pkg: str, keep_filename: str) -> None:
  """Delete stale ``.whl`` files in ``static_dst`` for ``pkg`` other than ``keep_filename``.

  Args:
      static_dst: Static destination directory containing staged ``.whl`` files.
      pkg: Package name whose older wheel versions should be purged.
      keep_filename: Exact wheel filename to preserve.
  """
  clean_pkg = pkg.strip().lower()
  for whl in list(static_dst.glob("*.whl")):
    if whl.name != keep_filename and _wheel_matches_package(whl, clean_pkg, exact_only=True):
      whl.unlink()


def _select_matching_wheel(wheels: list[Path], clean_pkg: str, exact_only: bool = False) -> Path | None:
  """Select the highest-version exact or prefix-matching wheel file from ``wheels``.

  Args:
      wheels: Candidate ``.whl`` paths found in a directory.
      clean_pkg: Lowercased stripped package name.
      exact_only: Whether to restrict selection to exact distribution prefix matches.

  Returns:
      Highest-version matching ``Path``, or ``None`` if no wheel matches ``clean_pkg``.
  """
  matching: list[Path] = []
  exact_matching: list[Path] = []

  for whl in wheels:
    if _wheel_matches_package(whl, clean_pkg, exact_only=True):
      matching.append(whl)
      exact_matching.append(whl)
    elif not exact_only and _wheel_matches_package(whl, clean_pkg, exact_only=False):
      matching.append(whl)

  if exact_matching:
    return sorted(exact_matching, key=_wheel_version_key)[-1]
  if matching:
    return sorted(matching, key=_wheel_version_key)[-1]
  return None


def _try_build_candidate_wheel(candidate_dir: Path, dist_dir: Path) -> Path | None:
  """Attempt to build a wheel via ``uv build --wheel`` inside ``candidate_dir`` when project metadata exists.

  Args:
      candidate_dir: Sibling repository directory.
      dist_dir: Expected ``dist/`` subdirectory inside ``candidate_dir``.

  Returns:
      Newest built wheel ``Path`` if build succeeded, otherwise ``None``.
  """
  if not ((candidate_dir / "pyproject.toml").exists() or (candidate_dir / "setup.py").exists()):
    return None
  import subprocess

  try:
    subprocess.run(["uv", "build", "--wheel"], cwd=candidate_dir, check=True, capture_output=True)
    if dist_dir.is_dir():
      built = list(dist_dir.glob("*.whl"))
      if built:
        return sorted(built, key=_wheel_version_key)[-1]
  except (OSError, subprocess.SubprocessError, ValueError, RuntimeError) as exc:
    logging.getLogger(__name__).debug("Wheel build candidate failed: %s", exc)
  return None


def find_local_wheel(root_dir: Path, pkg: str) -> Path | None:
  """Locate a local wheel for a given package in sibling repository directories.

  Checks sibling directories for existing .whl distribution artifacts (or builds
  them if the repository exists but no wheels are found), honoring exact pinned
  wheel filenames in ``requirements.txt`` when present.

  Args:
      root_dir: Root directory of the current project.
      pkg: Package name (e.g., 'cdd', 'python-cdd', 'ml-switcheroo-ir', 'zero_pytorch').

  Returns:
      Path to the matching wheel file if found, otherwise None.
  """
  clean_pkg = pkg.strip().lower()
  pinned_name = _parse_pinned_wheels(root_dir).get(_normalize_pkg_key(clean_pkg))
  for name in _candidate_repo_names(pkg, clean_pkg):
    candidate_dir = root_dir.parent / name
    if not candidate_dir.is_dir():
      continue

    dist_dir = candidate_dir / "dist"
    wheels = list(dist_dir.glob("*.whl")) if dist_dir.is_dir() else []
    wheels.extend(candidate_dir.glob("*.whl"))

    if pinned_name is not None:
      exact_pin = next((w for w in wheels if w.name == pinned_name), None)
      if exact_pin is not None:
        return exact_pin
      built_pin = _try_build_candidate_wheel(candidate_dir, dist_dir)
      if built_pin is not None and built_pin.name == pinned_name:
        return built_pin
      continue

    selected = _select_matching_wheel(wheels, clean_pkg)
    if selected is not None:
      return selected

    built = _try_build_candidate_wheel(candidate_dir, dist_dir)
    if built is not None:
      return built

  return None


def _copy_if_newer(src: Path, dst: Path) -> None:
  """Copy ``src`` to ``dst`` when ``dst`` is missing or older than ``src``.

  Args:
      src: Source artifact path.
      dst: Target artifact path.
  """
  if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
    shutil.copy2(src, dst)


def bundle_on_device_wheels(
  root_dir: Path,
  static_dst: Path,
  main_wheel_name: str | None = None,
) -> list[str]:
  """Bundle `ml-switcheroo-compiler` and all `zero-*` wheels into `static_dst` and write `wheels.json`.

  Purges stale wheel artifacts for any bundled package so obsolete versions cannot linger.

  Args:
      root_dir: Project root directory.
      static_dst: Destination `_static` directory.
      main_wheel_name: Optional filename of the built `ml_switcheroo` wheel.

  Returns:
      Ordered list of bundled wheel filenames written to `wheels.json`.
  """
  static_dst.mkdir(exist_ok=True, parents=True)
  bundled: list[str] = []
  pinned_wheels = _parse_pinned_wheels(root_dir)

  for pkg in ON_DEVICE_WHEEL_PACKAGES:
    clean_pkg = pkg.strip().lower()
    local_whl = find_local_wheel(root_dir, pkg)
    if local_whl is not None and local_whl.exists():
      purge_stale_package_wheels(static_dst, clean_pkg, local_whl.name)
      _copy_if_newer(local_whl, static_dst / local_whl.name)
      bundled.append(local_whl.name)
      continue

    pinned_name = pinned_wheels.get(_normalize_pkg_key(clean_pkg))
    if pinned_name is not None:
      if (static_dst / pinned_name).exists():
        purge_stale_package_wheels(static_dst, clean_pkg, pinned_name)
        bundled.append(pinned_name)
    else:
      staged = _select_matching_wheel(list(static_dst.glob("*.whl")), clean_pkg, exact_only=True)
      if staged is not None:
        purge_stale_package_wheels(static_dst, clean_pkg, staged.name)
        bundled.append(staged.name)

  if main_wheel_name:
    purge_stale_package_wheels(static_dst, "ml_switcheroo", main_wheel_name)
    if main_wheel_name not in bundled:
      bundled.append(main_wheel_name)

  wheels_manifest = static_dst / "wheels.json"
  wheels_manifest.write_text(json.dumps({"wheels": bundled}, indent=2) + "\n", encoding="utf-8")
  return bundled


def _stage_github_release_wheel(pkg: str, url_or_spec: str, root_dir: Path, static_dst: Path) -> str:
  """Stage a GitHub release ``.whl`` into ``static_dst`` from cache or HTTPS download.

  Args:
      pkg: Package name corresponding to the wheel requirement.
      url_or_spec: Direct GitHub wheel URL.
      root_dir: Project root directory.
      static_dst: Destination ``_static`` directory.

  Returns:
      Staged wheel filename.
  """
  import urllib.request

  filename = url_or_spec.split("/")[-1].split("?")[0]
  purge_stale_package_wheels(static_dst, pkg, filename)
  target_path = static_dst / filename
  if not target_path.exists():
    src_static = root_dir / "docs" / "_static" / filename
    if src_static.exists():
      shutil.copy2(src_static, target_path)
    else:
      print(f"Downloading {url_or_spec} for WASM demo...")
      try:
        req = urllib.request.Request(url_or_spec, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as response, open(target_path, "wb") as out_file:
          shutil.copyfileobj(response, out_file)
      except (OSError, ValueError, TypeError, RuntimeError) as e:
        print(f"Warning: Failed to download {url_or_spec}: {e}")
  return filename


def _rewrite_requirement_line(line: str, root_dir: Path, static_dst: Path) -> str | None:
  """Rewrite a single ``requirements.txt`` line for Pyodide/WASM consumption.

  Args:
      line: Stripped non-comment requirement line.
      root_dir: Project root directory.
      static_dst: Destination ``_static`` directory.

  Returns:
      Rewritten requirement specifier string, or ``None`` if omitted for WASM.
  """
  if " @ " not in line:
    return line

  pkg_raw, url_raw = line.split(" @ ", 1)
  pkg = pkg_raw.strip()
  url_or_spec = url_raw.strip().split(";")[0].strip()
  if "git+" in url_or_spec:
    if _normalize_pkg_key(pkg) == "griffe":
      return "griffe"
    return None

  local_wheel = find_local_wheel(root_dir, pkg)
  if local_wheel is not None:
    purge_stale_package_wheels(static_dst, pkg, local_wheel.name)
    _copy_if_newer(local_wheel, static_dst / local_wheel.name)
    print(f"Grabbed {local_wheel.name} from {local_wheel.parent} for WASM demo...")
    return f"{pkg} @ {local_wheel.name}"

  if url_or_spec.startswith(("http://", "https://")) and "github.com" in url_or_spec and ".whl" in url_or_spec:
    filename = _stage_github_release_wheel(pkg, url_or_spec, root_dir, static_dst)
    return f"{pkg} @ {filename}"

  return line


def copy_wheel_and_reqs(app: SphinxAppUnion, exception: Exception | None) -> None:
  """Post-build hook to copy the latest .whl file into _static for WASM usage.

  Connected to 'build-finished' event.

  Args:
      app: The Sphinx application object.
      exception: Any exception raised during the build, or None if the build
        succeeded.
  """
  if exception or not _has_sphinx_builder(app):
    return

  root_dir = Path(__file__).parent.parents[2]
  dist_dir = root_dir / "dist"
  static_dst = Path(str(app.builder.outdir)) / "_static"
  static_dst.mkdir(exist_ok=True, parents=True)

  reqs_file = root_dir / "requirements.txt"
  if reqs_file.exists():
    new_lines: list[str] = []
    for raw_line in reqs_file.read_text(encoding="utf-8").splitlines():
      line = raw_line.strip()
      if not line or line.startswith("#"):
        continue
      rewritten = _rewrite_requirement_line(line, root_dir, static_dst)
      if rewritten is not None:
        new_lines.append(rewritten)
    (static_dst / "requirements.txt").write_text("\n".join(new_lines), encoding="utf-8")

  main_wheel_name: str | None = None
  if dist_dir.exists():
    wheels = list(dist_dir.glob("*.whl"))
    if wheels:
      latest = sorted(wheels, key=os.path.getmtime)[-1]
      main_wheel_name = latest.name
      _copy_if_newer(latest, static_dst / latest.name)

  stage_mermaid_bundle(root_dir, static_dst, allow_download=False)
  bundle_on_device_wheels(root_dir, static_dst, main_wheel_name)
