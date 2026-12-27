"""ODL Variant Parity Expansion Tool.

Audits ODL operator definitions for missing target framework variants
(JAX, MLX, Keras, AMD RDNA, NVIDIA SASS) and expands variant coverage
by introspecting grounded snapshot APIs, existing ODL catalog definitions,
and ISA specification files (`rdna_isa.json`, `nvidia_sass_isa.json`).
"""

import argparse
import json
import sys
import typing
from pathlib import Path

import yaml
from ml_ecosystem_snapshots.odl import get_odl_root_dir, load_all_odl_operations
from ml_switcheroo_types import Ok
from pydantic import JsonValue

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml_switcheroo.enums import RuntimeTensorOrValue
from scripts.drain_quarantine import build_variant_entry, find_snapshot_api_match
from scripts.snapshots.loader import load_snapshots_multi

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_raw_odl_catalog(semantics_dir: Path | None = None) -> dict[str, dict[str, JsonValue]]:
  """Load raw ODL operation dictionaries from a custom `odl.json` directory or `ml_ecosystem_snapshots.odl`.

  Args:
      semantics_dir: Optional directory containing a custom `odl.json` file.

  Returns:
      Dictionary mapping canonical operation keys to raw ODL dictionaries.
  """
  if semantics_dir is not None and (semantics_dir / "odl.json").exists():
    with open(semantics_dir / "odl.json", "r", encoding="utf-8") as f:
      loaded: dict[str, dict[str, JsonValue]] = json.load(f)
    return loaded
  ops_res = load_all_odl_operations()
  if isinstance(ops_res, Ok):
    return {
      op_key: op_model.model_dump(mode="json", by_alias=True, exclude_none=True)
      for op_key, op_model in ops_res.value.items()
    }
  return {}


def _load_odl_catalog_maps(
  semantics_dir: Path | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
  """Builds ISA and high-level framework variant maps dynamically from `ml_ecosystem_snapshots.odl` or `odl.json`.

  Args:
      semantics_dir: Optional path to a custom directory containing `odl.json`.

  Returns:
      A tuple of `(isa_map, math_map)` keyed by canonical operation name.
  """
  isa_map: dict[str, dict[str, str]] = {}
  math_map: dict[str, dict[str, str]] = {}
  catalog = _read_raw_odl_catalog(semantics_dir)

  for op_key, op_def in catalog.items():
    raw_variants = op_def.get("variants", {})
    variants = raw_variants if isinstance(raw_variants, dict) else {}

    op_names = {op_key}
    op_field = op_def.get("operation")
    if isinstance(op_field, str) and op_field:
      op_names.add(op_field)

    isa_entry: dict[str, str] = {}
    for isa_fw in ("rdna", "nvidia_sass"):
      v_info = variants.get(isa_fw)
      if isinstance(v_info, dict):
        v_api = v_info.get("api")
        if isinstance(v_api, str) and v_api:
          isa_entry[isa_fw] = v_api

    math_entry: dict[str, str] = {}
    hl_targets = ("torch", "jax", "mlx", "keras") if "jax" in variants else ("torch", "flax_nnx", "mlx", "keras")
    for hl_fw in hl_targets:
      v_info = variants.get(hl_fw)
      if isinstance(v_info, dict):
        v_api = v_info.get("api")
        if isinstance(v_api, str) and v_api:
          math_entry[hl_fw] = v_api

    for name in op_names:
      if isa_entry:
        isa_map.setdefault(name, {}).update(isa_entry)
      if math_entry:
        math_map.setdefault(name, {}).update(math_entry)

  # Ensure Linear / Dense parity in math_map if flax_nnx is present
  for linear_alias in ("Linear", "linear", "Dense", "dense"):
    if linear_alias in math_map:
      entry = math_map[linear_alias]
      if entry.get("torch") == "torch.nn.functional.linear" and "flax_nnx" in entry:
        entry["torch"] = "torch.nn.Linear"
        entry["keras"] = "keras.layers.Dense"

  return isa_map, math_map


ISA_ALU_MACRO_MAP, CANONICAL_MATH_MAP = _load_odl_catalog_maps()


def _collect_search_names(
  op_name: str,
  stem_name: str | None,
  variants: dict[str, JsonValue],
) -> list[str]:
  """Build ordered candidate symbol names for snapshot and catalog variant matching.

  Args:
      op_name: Canonical operation name from ODL YAML.
      stem_name: Optional YAML file stem candidate.
      variants: Existing variants mapping on the ODL dictionary.

  Returns:
      Ordered list of candidate operation/function names.
  """
  search_names: list[str] = [op_name]
  if stem_name and stem_name not in search_names:
    search_names.append(stem_name)
  torch_var = variants.get("torch")
  torch_api = torch_var.get("api") if isinstance(torch_var, dict) else None
  if isinstance(torch_api, str) and torch_api:
    fn_name = torch_api.split(".")[-1]
    if fn_name not in search_names:
      search_names.append(fn_name)
  return search_names


def _find_jax_jnp_fallback(
  variants: dict[str, JsonValue],
  fw_snap: typing.Mapping[str, RuntimeTensorOrValue],
) -> tuple[str, dict[str, JsonValue]] | None:
  """Look up a JAX snapshot API match from ``paxml`` or ``flax_nnx`` ``jnp.*`` variants.

  Args:
      variants: Existing variants mapping on the ODL dictionary.
      fw_snap: Flattened JAX snapshot lookup dictionary.

  Returns:
      Matched ``(api_path, api_data)`` tuple if found, otherwise ``None``.
  """
  for source_framework in ("paxml", "flax_nnx"):
    src_var = variants.get(source_framework)
    src_api = src_var.get("api", "") if isinstance(src_var, dict) else ""
    if isinstance(src_api, str) and src_api.startswith(("jnp.", "jax.numpy.", "jax.lax.", "jax.nn.", "optax.")):
      match = find_snapshot_api_match(src_api.split(".")[-1], fw_snap)
      if match:
        return match
  return None


def _expand_from_snapshots(
  variants: dict[str, JsonValue],
  search_names: list[str],
  snapshots: typing.Mapping[str, typing.Mapping[str, RuntimeTensorOrValue]],
) -> int:
  """Populate missing ``jax``, ``mlx``, and ``keras`` variants from snapshots.

  Args:
      variants: Mutable variants dictionary on the ODL operation.
      search_names: Candidate symbol names to search.
      snapshots: Ground-truth framework snapshots.

  Returns:
      Count of newly added framework variants.
  """
  added = 0
  for fw in ("jax", "mlx", "keras", "numpy"):
    if fw in variants or fw not in snapshots:
      continue
    fw_snap = snapshots[fw]
    match: tuple[str, dict[str, JsonValue]] | None = None
    for candidate in search_names:
      match = find_snapshot_api_match(candidate, fw_snap)
      if match:
        break
    if not match and fw == "jax":
      match = _find_jax_jnp_fallback(variants, fw_snap)
    if match:
      api_path, api_data = match
      variants[fw] = build_variant_entry(api_path, api_data)
      added += 1
  return added


def _lookup_case_insensitive_map(
  table: dict[str, dict[str, str]],
  clean_candidates: set[str],
) -> dict[str, str] | None:
  """Find the first entry in ``table`` whose lowercased key is in ``clean_candidates``.

  Args:
      table: Mapping of canonical operation names to framework API dictionaries.
      clean_candidates: Lowercased candidate operation stems.

  Returns:
      Matched framework API dictionary or ``None``.
  """
  for key, val in table.items():
    if key.lower() in clean_candidates:
      return val
  return None


def expand_op_variants(
  odl_data: dict[str, JsonValue],
  snapshots: typing.Mapping[str, typing.Mapping[str, RuntimeTensorOrValue]],
  stem_name: str | None = None,
) -> int:
  """Expands missing target framework variants in an ODL dictionary.

  Args:
      odl_data: The parsed ODL YAML dictionary.
      snapshots: Loaded ground-truth snapshot dictionary.
      stem_name: Optional file stem name to evaluate as an operation candidate.

  Returns:
      Number of newly added variants.
  """
  raw_variants = odl_data.setdefault("variants", {})
  if not isinstance(raw_variants, dict):
    raw_variants = {}
    odl_data["variants"] = raw_variants
  variants = raw_variants

  raw_op_name = odl_data.get("operation", "")
  op_name = str(raw_op_name) if isinstance(raw_op_name, str) else ""
  search_names = _collect_search_names(op_name, stem_name, variants)

  added_count = _expand_from_snapshots(variants, search_names, snapshots)

  clean_candidates = {c.rstrip("_").lower() for c in search_names if c}
  isa_entry = _lookup_case_insensitive_map(ISA_ALU_MACRO_MAP, clean_candidates)
  if isa_entry:
    for isa_fw in ("rdna", "nvidia_sass"):
      if isa_fw not in variants and isa_fw in isa_entry:
        variants[isa_fw] = {"api": isa_entry[isa_fw], "args": {}}
        added_count += 1

  math_entry = _lookup_case_insensitive_map(CANONICAL_MATH_MAP, clean_candidates)
  if math_entry:
    for fw, api_call in math_entry.items():
      if fw not in variants:
        variants[fw] = {"api": api_call, "args": {}}
        added_count += 1

  return added_count


def expand_parity_across_odl(
  odl_dir: Path,
  snapshots: typing.Mapping[str, typing.Mapping[str, RuntimeTensorOrValue]],
  dry_run: bool = False,
) -> tuple[int, int]:
  """Iterates through ODL definitions and expands missing variants.

  Args:
      odl_dir: Path to directory containing ODL YAML files.
      snapshots: Ground-truth snapshot dictionaries.
      dry_run: If True, calculates changes without writing to disk.

  Returns:
      A tuple of (modified_file_count, total_variants_added).
  """
  modified_files = 0
  total_added = 0

  for yaml_path in sorted(odl_dir.glob("*.yaml")):
    try:
      with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    except yaml.YAMLError:
      continue

    if not isinstance(data, dict):
      continue

    added = expand_op_variants(data, snapshots, stem_name=yaml_path.stem)
    if added > 0:
      modified_files += 1
      total_added += added
      if not dry_run:
        with open(yaml_path, "w", encoding="utf-8") as f:
          yaml.dump(data, f, sort_keys=False, indent=2)

  return modified_files, total_added


def main(args: typing.Sequence[str] | None = None) -> int:
  """Command-line interface for ODL variant parity expansion.

  Args:
      args: Optional command-line argument list.

  Returns:
      Exit code (0 on success).
  """
  parser = argparse.ArgumentParser(description="Expand ODL variant parity across frameworks")
  parser.add_argument(
    "--odl-dir",
    type=Path,
    default=get_odl_root_dir() / "operations",
    help="Path to ODL YAML files",
  )
  parser.add_argument(
    "--snapshots-dir",
    action="append",
    default=[],
    help="Explicit snapshot directory to load (can be specified multiple times)",
  )
  parser.add_argument(
    "--dry-run",
    action="store_true",
    help="Compute changes without writing to disk",
  )
  parsed = parser.parse_args(args)

  snapshot_dirs = [Path(p) for p in parsed.snapshots_dir]
  snapshot_dirs.extend(
    [
      Path("../ml-ecosystem-snapshots/src/ml_ecosystem_snapshots/snapshots"),
      Path("../ml-ecosystem-snapshots/src/ml_ecosystem_snapshots/frameworks"),
      Path("../ml-ecosystem-snapshots/snapshots"),
      Path("../ml-ecosystem-snapshots"),
    ]
  )
  snapshots = load_snapshots_multi(snapshot_dirs)

  mod_files, added_variants = expand_parity_across_odl(
    odl_dir=parsed.odl_dir,
    snapshots=snapshots,
    dry_run=parsed.dry_run,
  )

  print(f"Expanded parity across {mod_files} ODL files (+{added_variants} variants).")
  return 0


if __name__ == "__main__":
  sys.exit(main())
