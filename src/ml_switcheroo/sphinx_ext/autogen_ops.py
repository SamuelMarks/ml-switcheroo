"""Sphinx Hook for Automatic Operation Documentation Generation.

This module provides the logic to generate a dedicated documentation page (`.rst`)
for every Abstract Operation defined in the Semantic Knowledge Base.
It uses the `DocContextBuilder` and `OpPageRenderer` to produce rich,
interactive content including the Vertical Framework Tabs, organized into
alphabetical sub-index pages (`letter_a.rst`-`letter_z.rst`).

It is designed to be connected to the Sphinx `builder-inited` event.

Features:
1. Generates `.rst` pages for all operations (disambiguating case collisions via `_func`).
2. Groups operations into alphabetical sub-index pages linked from `docs/ops/index.rst`.
3. Exports `docs/operations.yaml` ensuring appended updates rather than destructive overwrites.
"""

import shutil
import typing
from collections import defaultdict
from pathlib import Path

from ml_ecosystem_snapshots.odl import dump_odl_yaml_str
from ml_switcheroo_types import Ok
from pydantic import JsonValue
from sphinx.util import logging

from ml_switcheroo.enums import RuntimeTensorOrValue
from ml_switcheroo.exceptions import ConfigurationError
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.semantics.schema import parse_strict_odl_yaml_str
from ml_switcheroo.utils.doc_context import DocContextBuilder
from ml_switcheroo.utils.doc_renderer import OpPageRenderer

logger = logging.getLogger(__name__)


@typing.runtime_checkable
class _EnumValueProtocol(typing.Protocol):
  """Protocol for enum-like objects exposing a `.value` attribute."""

  @property
  def value(self) -> str | int:
    """Return underlying enum value.

    Returns:
        Enum value.
    """
    ...


@typing.runtime_checkable
class _SphinxSrcdirProtocol(typing.Protocol):
  """Protocol for Sphinx application exposing `srcdir`.

  Attributes:
      srcdir: The srcdir (`str | Path`).
  """

  srcdir: str | Path


def _build_yaml_entry(op_name: str, definition: typing.Mapping[str, RuntimeTensorOrValue]) -> dict[str, JsonValue]:
  """Normalize internal semantics data into clean ODL YAML structure.

  Args:
      op_name: The name of the abstract operation.
      definition: The dictionary containing the raw semantic definition of the operation.

  Returns:
      A dictionary representing the cleaned, normalized ODL YAML structure ready for YAML export.
  """
  # 1. Normalize Arguments
  yaml_args: list[JsonValue] = []
  raw_std_args = definition.get("std_args", [])
  std_arg_seq = raw_std_args if isinstance(raw_std_args, typing.Sequence) and not isinstance(raw_std_args, str) else []
  for arg in std_arg_seq:
    entry: dict[str, JsonValue] = {}
    if isinstance(arg, str):
      entry = {"name": arg, "type": "Any"}
    elif isinstance(arg, (list, tuple)) and len(arg) >= 2:
      entry = {"name": str(arg[0]), "type": str(arg[1])}
    elif isinstance(arg, dict):
      entry = {str(k): v for k, v in arg.items() if v is not None}

    if entry and not str(entry.get("name", "")).startswith("__"):
      yaml_args.append(entry)

  # 2. Normalize Meta
  op_type: RuntimeTensorOrValue = definition.get("op_type", "function")
  if isinstance(op_type, _EnumValueProtocol):
    op_type = str(op_type.value)

  # 3. Normalize Variants
  clean_variants: dict[str, JsonValue] = {}
  raw_variants = definition.get("variants", {})
  variants = raw_variants if isinstance(raw_variants, typing.Mapping) else {}
  for fw, details in variants.items():
    if isinstance(details, dict) and details:
      clean_details: dict[str, JsonValue] = {}
      for k, v in details.items():
        if isinstance(v, _EnumValueProtocol):
          clean_details[str(k)] = str(v.value)
        else:
          clean_details[str(k)] = v
      clean_variants[str(fw)] = dict(sorted(clean_details.items()))

  raw_desc = str(definition.get("description", "")).strip()

  return {
    "operation": op_name,
    "description": raw_desc,
    "op_type": str(op_type),
    "std_args": yaml_args,
    "variants": clean_variants,
  }


def _write_yaml_update(out_path: Path, new_entries: typing.Sequence[typing.Mapping[str, JsonValue]]) -> None:
  """Merge accumulated operations into the existing YAML file (Upsert logic).

  Reads the existing YAML file if it exists, updates it with the new entries,
  sorts the list of operations alphabetically, and writes the updated list
  back to the file.

  Args:
      out_path: The filesystem path where the YAML file is located or should be written.
      new_entries: A list of normalized YAML entry dictionaries to be merged.
  """
  existing_map: dict[str, dict[str, JsonValue]] = {}

  if out_path.exists():
    try:
      raw_existing = out_path.read_text(encoding="utf-8")
      parsed_res = parse_strict_odl_yaml_str(raw_existing)
      if isinstance(parsed_res, Ok):
        if isinstance(parsed_res.value, list):
          for item in parsed_res.value:
            if isinstance(item, dict) and "operation" in item:
              existing_map[str(item["operation"])] = item
      else:
        logger.warning(f"[ml-switcheroo] Could not read existing YAML: {parsed_res.error}. Overwriting.")
    except (OSError, ValueError, TypeError, KeyError) as e:
      logger.warning(f"[ml-switcheroo] Could not read existing YAML: {e}. Overwriting.")

  # Upsert new entries (Code is source of truth during auto-gen)
  for entry in new_entries:
    existing_map[str(entry["operation"])] = dict(entry)

  final_list: list[JsonValue] = [
    existing_map[k] for k in sorted(existing_map.keys(), key=lambda key: str(existing_map[key].get("operation", "")))
  ]

  try:
    header_text = (
      f"# {'=' * 78}\n"
      "# ML-Switcheroo Operation Definitions (Auto-Generated)\n"
      "# Filtered: Implemented by at least 2 frameworks\n"
      f"# {'=' * 78}\n\n"
    )
    out_path.write_text(header_text + dump_odl_yaml_str(final_list), encoding="utf-8")
    logger.info(f"[ml-switcheroo] Updated semantic YAML at {out_path}")
  except OSError as e:
    logger.warning(f"[ml-switcheroo] Failed to write YAML: {e}")


def _resolve_op_filename(op_name: str, seen_safe_names: set[str]) -> str:
  """Compute a collision-free, case-insensitive-safe filename stem for ``op_name``.

  Disambiguates case-colliding operations (e.g. ``conv2d`` vs ``Conv2d``) by
  appending ``_func`` (and numeric suffixes if multiple collisions occur).

  Args:
      op_name: Raw abstract operation identifier.
      seen_safe_names: Mutable set of lowercased stems already claimed.

  Returns:
      Unique sanitized filename stem (without ``.rst`` extension).
  """
  safe_name = "".join(c for c in op_name if c.isalnum() or c in ("_", "-")) or "unnamed_op"
  if safe_name.lower() == "index" or safe_name.lower().startswith("letter_"):
    safe_name = f"{safe_name}_op"

  if safe_name.lower() not in seen_safe_names:
    seen_safe_names.add(safe_name.lower())
    return safe_name

  candidate = f"{safe_name}_func"
  suffix = 2
  while candidate.lower() in seen_safe_names:
    candidate = f"{safe_name}_func_{suffix}"
    suffix += 1
  seen_safe_names.add(candidate.lower())
  return candidate


def _group_letter_for_stem(stem: str) -> str:
  """Determine the alphabetical sub-index bucket label for an operation stem.

  Args:
      stem: Sanitized operation filename stem.

  Returns:
      Uppercase ASCII letter ``A``-``Z`` or ``Other``.
  """
  for ch in stem:
    if ch.isascii() and ch.isalpha():
      return ch.upper()
  return "Other"


def generate_op_docs(app: RuntimeTensorOrValue) -> None:
  """Sphinx event callback generating RST files and sub-indexes for all operations.

  Args:
      app: The Sphinx application instance.

  Raises:
      ConfigurationError: If ``app`` does not expose a ``srcdir`` attribute.
  """
  if not isinstance(app, _SphinxSrcdirProtocol):
    raise ConfigurationError("Sphinx application instance must expose 'srcdir'.")
  srcdir = Path(str(app.srcdir))
  out_dir = srcdir / "ops"

  if out_dir.exists():
    shutil.rmtree(out_dir)

  out_dir.mkdir(parents=True, exist_ok=True)

  logger.info(f"[ml-switcheroo] Generating Operation Docs in {out_dir}")

  semantics = SemanticsManager()
  builder = DocContextBuilder(semantics)
  renderer = OpPageRenderer()

  known_apis = semantics.get_known_apis()
  sorted_ops = sorted(known_apis.keys())

  if not sorted_ops:
    logger.warning("[ml-switcheroo] No operations found.")

  generated_files: list[str] = []
  yaml_entries: list[dict[str, JsonValue]] = []
  seen_safe_names: set[str] = set()

  for op_name in sorted_ops:
    definition = known_apis[op_name]
    raw_vars = definition.get("variants", {})
    variants = raw_vars if isinstance(raw_vars, dict) else {}
    active = [v for v in variants.values() if v is not None]

    if len(active) < 2:
      continue

    yaml_entries.append(_build_yaml_entry(op_name, definition))

    context = builder.build(op_name, definition)
    rst_content = renderer.render_rst(context)
    safe_name = _resolve_op_filename(op_name, seen_safe_names)

    try:
      with open(out_dir / f"{safe_name}.rst", "w", encoding="utf-8") as f:
        f.write(rst_content)
      generated_files.append(safe_name)
    except IOError:
      pass

  _write_index_file(out_dir, generated_files)
  _write_yaml_update(srcdir / "operations.yaml", yaml_entries)


def _write_index_file(out_dir: Path, files: list[str]) -> None:
  """Generate `index.rst` and alphabetical `letter_<x>.rst` sub-index pages.

  Args:
      out_dir: Directory where `index.rst` and sub-index files are written.
      files: List of operation filename stems (without `.rst`) to organize.
  """
  grouped: dict[str, list[str]] = defaultdict(list)
  for stem in files:
    grouped[_group_letter_for_stem(stem)].append(stem)

  sorted_letters = sorted(grouped.keys(), key=lambda k: (k == "Other", k))
  sub_index_names: list[str] = []

  for letter in sorted_letters:
    sub_stem = f"letter_{letter.lower()}"
    sub_index_names.append(sub_stem)
    title = f"Operations: {letter}"
    sub_lines = [
      title,
      "=" * len(title),
      "",
      ".. toctree::",
      "   :maxdepth: 1",
      f"   :caption: {title}",
      "",
    ]
    sub_lines.extend(f"   {name}" for name in grouped[letter])
    (out_dir / f"{sub_stem}.rst").write_text("\n".join(sub_lines) + "\n", encoding="utf-8")

  index_path = out_dir / "index.rst"
  header = [
    "Operation Reference",
    "===================",
    "",
    "Browse abstract operations alphabetically across supported deep learning dialects.",
    "",
    ".. toctree::",
    "   :maxdepth: 1",
    "   :caption: Alphabetical Index",
    "",
  ]
  header.extend(f"   {sub_name}" for sub_name in sub_index_names)

  with open(index_path, "w", encoding="utf-8") as f:
    f.write("\n".join(header) + "\n")
