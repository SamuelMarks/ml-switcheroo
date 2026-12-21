"""File Loading Logic for Semantic Knowledge Base.

Delegates default ODL loading (``operations/*.yaml``, ``pending_standards.yaml``,
``quarantine.yaml``) to ``ml_ecosystem_snapshots.odl`` while preserving custom
directory overrides and spoke snapshot overlays (``*_map.json``) for isolated tests.
"""

from __future__ import annotations

import functools
import logging
import typing
from pathlib import Path

from ml_ecosystem_snapshots.odl import (
  get_odl_operations_dir,
  get_odl_root_dir,
  load_all_odl_operations,
  load_odl_pending_standards,
  load_odl_quarantine,
)
from ml_ecosystem_snapshots.utils import (
  parse_docstring_with_griffe,
  resolve_griffe_parser,
  strip_sphinx_roles,
)
from ml_switcheroo_types import Err, Ok, SemanticTier
from pydantic import JsonValue

from ml_switcheroo.core.compiler.isa import load_amd_rdna_isa_catalog, load_nvidia_sass_isa_catalog
from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.enums import InspectedSymbol
from ml_switcheroo.exceptions import SemanticLoadError
from ml_switcheroo.semantics.merging import (
  JsonValueLike,
  TypedSemanticsStore,
  infer_tier_from_priority,
  merge_overlay_data,
  merge_tier_data,
  merge_tier_with_models,
)
from ml_switcheroo.semantics.overlay_monoid import (
  JSON_OBJECT_CODEC,
  KNOWLEDGE_OVERLAY_MONOID,
  KnowledgeOverlay,
  decode_json_path,
  overlay_from_spoke_dict,
  overlay_from_tier_dict,
)
from ml_switcheroo.semantics.paths import resolve_semantics_dir, resolve_snapshots_dir
from ml_switcheroo.semantics.schema import FrameworkTraits, OperationDataModel, parse_strict_odl_yaml_str
from ml_switcheroo.types import PartialProtocol

if typing.TYPE_CHECKING:
  import ml_switcheroo.semantics.manager


@typing.runtime_checkable
class _TypedStoresBearingProtocol(typing.Protocol):
  """Protocol for manager objects exposing ``operations`` and ``framework_traits``."""

  @property
  def operations(self) -> dict[str, OperationDef]:
    """Return typed operation store.

    Returns:
        Operation dictionary.
    """
    ...

  @property
  def framework_traits(self) -> dict[str, FrameworkTraits]:
    """Return typed framework traits store.

    Returns:
        Framework traits dictionary.
    """
    ...


logger = logging.getLogger(__name__)

_DEFAULT_SEM_DIR: Path = resolve_semantics_dir()
_PARSED_YAML_CACHE: list[tuple[int, JsonValue]] | None = None

DISCOVERED_FILENAMES = {"k_discovered.yaml"}


def clean_sphinx_roles(text: str | None) -> str | None:
  """Strip Sphinx cross-referencing roles from text using standard utility.

  Args:
      text: Input text containing potential Sphinx roles.

  Returns:
      Cleaned text with Sphinx roles stripped, or ``None`` if input is ``None``.
  """
  r = strip_sphinx_roles(text)
  return str(r) if r is not None else None


def parse_docstring_sections(docstring: str, parser_name: str | None = None) -> list[InspectedSymbol]:
  """Parse a docstring using unified Griffe parser extraction.

  Args:
      docstring: Docstring text to parse.
      parser_name: Optional starting parser (``'rest'``, ``'google'``, ``'numpy'``).

  Returns:
      List of parsed Griffe ``DocstringSection`` objects.

  Raises:
      SemanticLoadError: If Griffe docstring extraction does not return a list.
  """
  res = parse_docstring_with_griffe(docstring, parser_name)
  if not isinstance(res, list):
    raise SemanticLoadError(f"Expected list from parse_docstring_with_griffe, got {type(res).__name__}.")
  return list(res)


def get_docstring_parser(parser_name: str) -> InspectedSymbol:
  """Resolve a parser identifier into a valid Griffe ``Parser`` instance.

  Args:
      parser_name: Parser name (``'rest'``, ``'sphinx'``, ``'google'``, ``'numpy'``, ``'auto'``).

  Returns:
      Griffe ``Parser`` instance or ``None``.
  """
  res: InspectedSymbol = resolve_griffe_parser(parser_name)
  return res


def sanitize_content_descriptions(content: typing.Mapping[str, JsonValue]) -> dict[str, JsonValue]:
  """Return a fresh dictionary with Sphinx roles cleaned in operation descriptions without mutation.

  Args:
      content: Input specification mapping.

  Returns:
      New ``dict[str, JsonValue]`` with cleaned string descriptions.
  """
  cleaned_map: dict[str, JsonValue] = {}
  for key, op_data in content.items():
    if isinstance(op_data, dict):
      desc = op_data.get("description")
      if isinstance(desc, str):
        cleaned = clean_sphinx_roles(desc)
        cleaned_map[key] = {**op_data, "description": cleaned or ""}
      else:
        cleaned_map[key] = dict(op_data)
    else:
      cleaned_map[key] = op_data
  return cleaned_map


def clean_content_descriptions(content: JsonValueLike) -> None:
  """Clean Sphinx roles in operation descriptions across a mutable content mapping.

  Args:
      content: Dictionary or collection of operation definitions.
  """
  if not isinstance(content, dict):
    return
  for op_data in content.values():
    if isinstance(op_data, dict):
      desc = op_data.get("description")
      if isinstance(desc, str):
        cleaned = clean_sphinx_roles(desc)
        op_data["description"] = cleaned or ""


def _restore_variant_meta_from_yaml(op_key: str, dumped: dict[str, JsonValue]) -> None:
  """Restore ``inject_defaults`` and ``missing_message`` flags from the raw ODL YAML when present.

  Args:
      op_key: Operation stem matching ``<op_key>.yaml`` inside ``ml_ecosystem_snapshots/odl/operations``.
      dumped: Mutable dumped operation dictionary to enrich in place.
  """
  yaml_path = get_odl_operations_dir() / f"{op_key}.yaml"
  if not yaml_path.is_file():
    return
  raw_text = yaml_path.read_text(encoding="utf-8")
  if "inject_defaults:" not in raw_text and "missing_message:" not in raw_text:
    return
  parsed_raw = parse_strict_odl_yaml_str(raw_text)
  if not isinstance(parsed_raw, Ok) or not isinstance(parsed_raw.value, dict):
    return
  raw_vars = parsed_raw.value.get("variants")
  dumped_vars = dumped.get("variants")
  if not isinstance(raw_vars, dict) or not isinstance(dumped_vars, dict):
    return
  for fw_key, raw_var in raw_vars.items():
    tgt_var = dumped_vars.get(fw_key)
    if isinstance(raw_var, dict) and isinstance(tgt_var, dict):
      for meta_key in ("inject_defaults", "missing_message"):
        if meta_key in raw_var:
          tgt_var[meta_key] = raw_var[meta_key]


def _build_isa_tier_entries() -> dict[str, JsonValue]:
  """Build tier-30 operation entries for grounded NVIDIA SASS and AMD RDNA ISA mnemonics.

  Returns:
      Dictionary mapping ISA instruction names to semantic operation dictionaries.
  """
  isa_ops: dict[str, JsonValue] = {}
  for _fw_key, catalog in (
    ("nvidia_sass", load_nvidia_sass_isa_catalog()),
    ("rdna", load_amd_rdna_isa_catalog()),
  ):
    for inst_name, meta in catalog.items():
      doc = meta.get("docstring")
      isa_ops[inst_name] = {
        "operation": inst_name,
        "description": doc if isinstance(doc, str) else "",
        "std_args": [],
        "variants": {},
      }
  return isa_ops


def _operation_data_to_dict(op_model: OperationDataModel, op_key: str = "") -> dict[str, JsonValue]:
  """Project a validated ``OperationDataModel`` into a normalized raw operation dictionary.

  Args:
      op_model: Validated ``OperationDataModel`` from ``ml_ecosystem_snapshots.odl``.
      op_key: Optional operation stem used to restore raw variant flags.

  Returns:
      Normalized ``dict[str, JsonValue]`` with ``extras`` flattened to top level.
  """
  dumped = op_model.model_dump(mode="json", by_alias=True, exclude_none=True)
  dumped.pop("extras", None)
  for ek, ev in op_model.extras.items():
    dumped.setdefault(ek, ev)
  if op_key:
    _restore_variant_meta_from_yaml(op_key, dumped)
  return dumped


def _classify_filename_priority(fname: str) -> int:
  """Classify an ODL YAML filename into its numeric semantic tier loading priority.

  Args:
      fname: Filename with ``.yaml`` suffix.

  Returns:
      Priority integer (``10`` for Array API, ``20`` for Neural/Discovered, ``30`` for Extras).
  """
  if "array" in fname:
    return 10
  if "neural" in fname or fname in DISCOVERED_FILENAMES:
    return 20
  return 30


def _load_bundled_odl_tiers() -> list[tuple[int, JsonValue]]:
  """Load bundled ``operations/*.yaml``, ``pending_standards.yaml``, and ``quarantine.yaml`` via ``ml_ecosystem_snapshots.odl``.

  Returns:
      Ordered list of ``(priority, content_dict)`` pairs ready for tier merging or overlay folding.
  """
  entries: list[tuple[int, JsonValue]] = []
  tier_buckets: dict[int, dict[str, JsonValue]] = {10: {}, 20: {}, 30: {}}
  fw_blocks: list[dict[str, JsonValue]] = []

  ops_res = load_all_odl_operations()
  if isinstance(ops_res, Ok):
    for op_key, op_model in sorted(ops_res.value.items()):
      if "__frameworks__" in op_model.extras and not op_model.variants:
        fw_blocks.append(dict(op_model.extras))
      else:
        prio = _classify_filename_priority(f"{op_key}.yaml")
        tier_buckets[prio][op_key] = _operation_data_to_dict(op_model, op_key)

  for inst_key, inst_entry in _build_isa_tier_entries().items():
    tier_buckets[30].setdefault(inst_key, inst_entry)

  entries.extend((prio, sanitize_content_descriptions(tier_buckets[prio])) for prio in (10, 20, 30) if tier_buckets[prio])
  entries.extend((30, fw_blk) for fw_blk in fw_blocks)

  pending_res = load_odl_pending_standards()
  if isinstance(pending_res, Ok):
    pending_dump = pending_res.value.model_dump(mode="json", by_alias=True, exclude_none=True)
    entries.append((30, sanitize_content_descriptions(pending_dump)))

  quarantine_res = load_odl_quarantine()
  if isinstance(quarantine_res, Ok):
    entries.append((30, sanitize_content_descriptions(quarantine_res.value)))

  return entries


def _wrap_atomic_yaml_dict(yaml_content: JsonValue) -> JsonValue:
  """Wrap an atomic single-operation YAML dictionary into ``{op_name: yaml_content}``.

  Args:
      yaml_content: Parsed YAML document root value.

  Returns:
      Keyed dictionary ``{operation_name: yaml_content}`` for atomic operation YAMLs, else ``yaml_content``.
  """
  if (
    isinstance(yaml_content, dict)
    and "operation" in yaml_content
    and isinstance(yaml_content["operation"], str)
    and len(yaml_content) < 10
    and not any(isinstance(v, dict) for k, v in yaml_content.items() if k not in ("variants", "std_args"))
  ):
    return {yaml_content["operation"]: yaml_content}
  return yaml_content


class KnowledgeBaseLoader:
  """Handle the I/O operations for populating the ``SemanticsManager``."""

  def __init__(self, manager: ml_switcheroo.semantics.manager.SemanticsManager) -> None:
    """Initialize the loader.

    Args:
        manager: Parent ``SemanticsManager`` instance to populate.
    """
    self.mgr = manager

  def load_knowledge_graph(self) -> None:
    """Load ODL specifications (via ``ml_ecosystem_snapshots.odl`` or custom override path) and spoke overlays."""
    global _PARSED_YAML_CACHE
    base_path = resolve_semantics_dir()

    if base_path.exists():
      if base_path == _DEFAULT_SEM_DIR and _PARSED_YAML_CACHE is not None:
        for priority, cached_content in _PARSED_YAML_CACHE:
          self._load_tier_content(cached_content, infer_tier_from_priority(priority))
      elif base_path == get_odl_root_dir():
        built_bundled = _load_bundled_odl_tiers()
        for priority, tier_dict in built_bundled:
          self._load_tier_content(tier_dict, infer_tier_from_priority(priority))
        _PARSED_YAML_CACHE = built_bundled
      else:
        prioritized_files: list[tuple[int, Path]] = [
          (_classify_filename_priority(fpath.name), fpath)
          for fpath in base_path.rglob("*.yaml")
          if fpath.name != "schema.yaml"
        ]
        prioritized_files.sort(key=lambda x: (x[0], x[1].name))
        built_cache: list[tuple[int, JsonValue]] = []
        for priority, fpath in prioritized_files:
          self._load_prioritized_spec_file(priority, fpath, built_cache)
        if base_path == _DEFAULT_SEM_DIR:
          _PARSED_YAML_CACHE = built_cache

    self._load_overlays()

  def _load_prioritized_spec_file(
    self,
    priority: int,
    fpath: Path,
    built_cache: list[tuple[int, JsonValue]],
  ) -> None:
    """Parse and merge a single prioritized specification file into the knowledge graph.

    Args:
        priority: Numeric tier loading priority for the file.
        fpath: Path to the YAML or JSON specification file.
        built_cache: Mutable list accumulating ``(priority, content)`` entries for caching.
    """
    try:
      content: JsonValue
      if fpath.suffix == ".yaml":
        raw_text = fpath.read_text(encoding="utf-8")
        parsed_yaml = parse_strict_odl_yaml_str(raw_text)
        if isinstance(parsed_yaml, Err):
          logger.warning("⚠️ Error loading %s: %s", fpath.name, parsed_yaml.error)
          return
        content = _wrap_atomic_yaml_dict(parsed_yaml.value)
      else:
        decoded_json = decode_json_path(JSON_OBJECT_CODEC, fpath)
        if isinstance(decoded_json, Err):
          logger.warning("⚠️ Error loading %s: %s", fpath.name, decoded_json.error.codec_error)
          return
        content = sanitize_content_descriptions(decoded_json.value)
      built_cache.append((priority, content))
      self._load_tier_content(content, infer_tier_from_priority(priority))
    except (OSError, KeyError, ValueError, TypeError) as exc:
      logger.warning("⚠️ Error loading %s: %s", fpath.name, exc)

  def _load_overlay_file(self, fpath: Path) -> None:
    """Read and merge a single snapshot overlay JSON file via ``JSON_OBJECT_CODEC``.

    Args:
        fpath: Path to the snapshot mapping JSON file.
    """
    decoded = decode_json_path(JSON_OBJECT_CODEC, fpath)
    if isinstance(decoded, Err):
      logger.warning("⚠️ Error loading overlay %s: %s", fpath.name, decoded.error.codec_error)
      return
    try:
      self._load_overlay_content(sanitize_content_descriptions(decoded.value), fpath.name)
    except (KeyError, ValueError, TypeError) as exc:
      logger.warning("⚠️ Error loading overlay %s: %s", fpath.name, exc)

  def _load_overlays(self) -> None:
    """Scan the snapshots directory for framework mapping overlays."""
    snap_dir = resolve_snapshots_dir()
    if not snap_dir.exists():
      return

    for fpath in snap_dir.glob("*_map.json"):
      self._load_overlay_file(fpath)

  def _typed_store(self) -> TypedSemanticsStore | None:
    """Return a ``TypedSemanticsStore`` bound to ``self.mgr`` when typed dictionaries exist.

    Returns:
        ``TypedSemanticsStore`` instance if ``self.mgr`` exposes typed stores, else ``None``.
    """
    mgr_cand: ml_switcheroo.semantics.manager.SemanticsManager | PartialProtocol = self.mgr
    if not isinstance(mgr_cand, _TypedStoresBearingProtocol):
      return None
    ops = mgr_cand.operations
    fw_traits = mgr_cand.framework_traits
    if type(ops) is not dict or type(fw_traits) is not dict:
      return None
    return TypedSemanticsStore(operations=ops, framework_traits=fw_traits)

  def _load_tier_content(self, content: JsonValueLike, tier: SemanticTier) -> None:
    """Merge a specification dictionary into the manager.

    Args:
        content: Specification content dictionary.
        tier: Semantic tier classification.
    """
    clean_content_descriptions(content)
    store = self._typed_store()
    if store is not None:
      pats = self.mgr.patterns if type(self.mgr.patterns) is list else None
      merge_tier_with_models(
        typed_store=store,
        data=self.mgr.data,
        key_origins=self.mgr._key_origins,
        framework_configs=self.mgr.framework_configs,
        new_content=content,
        tier=tier,
        patterns=pats,
      )
    else:
      merge_tier_data(
        data=self.mgr.data,
        key_origins=self.mgr._key_origins,
        framework_configs=self.mgr.framework_configs,
        new_content=content,
        tier=tier,
      )

  def _load_overlay_content(self, content: typing.Mapping[str, JsonValueLike], filename: str) -> None:
    """Merge a snapshot overlay into the manager.

    Args:
        content: Overlay dictionary content.
        filename: Source filename used for metadata inference.
    """
    clean_content_descriptions(content)
    merge_overlay_data(
      data=self.mgr.data,
      key_origins=self.mgr._key_origins,
      framework_configs=self.mgr.framework_configs,
      test_templates=self.mgr.test_templates,
      content=content,
      filename=filename,
      typed_store=self._typed_store(),
    )

  @staticmethod
  def _read_yaml_overlay(priority: int, fpath: Path) -> KnowledgeOverlay | None:
    """Parse a single YAML specification file into a ``KnowledgeOverlay`` or ``None`` on error.

    Args:
        priority: Numeric tier priority (``10``, ``20``, ``30``).
        fpath: Path to the YAML file.

    Returns:
        Parsed ``KnowledgeOverlay`` or ``None`` if unreadable or non-dict.
    """
    try:
      raw_text = fpath.read_text(encoding="utf-8")
    except OSError:
      return None
    parsed = parse_strict_odl_yaml_str(raw_text)
    if isinstance(parsed, Err):
      return None
    wrapped = _wrap_atomic_yaml_dict(parsed.value)
    if not isinstance(wrapped, dict):
      return None
    return overlay_from_tier_dict(sanitize_content_descriptions(wrapped), infer_tier_from_priority(priority))

  @staticmethod
  def _read_spoke_overlay(fpath: Path) -> KnowledgeOverlay | None:
    """Parse a single spoke snapshot JSON file via ``JSON_OBJECT_CODEC`` into a ``KnowledgeOverlay``.

    Args:
        fpath: Path to ``*_map.json`` snapshot overlay file.

    Returns:
        Parsed ``KnowledgeOverlay`` or ``None`` if unreadable or non-dict.
    """
    decoded_spoke = decode_json_path(JSON_OBJECT_CODEC, fpath)
    if isinstance(decoded_spoke, Err):
      return None
    return overlay_from_spoke_dict(sanitize_content_descriptions(decoded_spoke.value), fpath.name)

  def load_reduced_overlay(self) -> KnowledgeOverlay:
    """Load hub YAML specifications and spoke snapshots via ``KNOWLEDGE_OVERLAY_MONOID``.

    Returns:
        Combined immutable ``KnowledgeOverlay`` folded via ``functools.reduce``.
    """
    overlays: list[KnowledgeOverlay] = []
    base_path = resolve_semantics_dir()
    if base_path.exists():
      if base_path == get_odl_root_dir():
        bundled = (
          _PARSED_YAML_CACHE
          if (base_path == _DEFAULT_SEM_DIR and _PARSED_YAML_CACHE is not None)
          else _load_bundled_odl_tiers()
        )
        for priority, tier_dict in bundled:
          if isinstance(tier_dict, dict):
            overlays.append(overlay_from_tier_dict(tier_dict, infer_tier_from_priority(priority)))
      else:
        prioritized_files: list[tuple[int, Path]] = [
          (_classify_filename_priority(fpath.name), fpath)
          for fpath in base_path.rglob("*.yaml")
          if fpath.name != "schema.yaml"
        ]
        prioritized_files.sort(key=lambda x: (x[0], x[1].name))
        for priority, fpath in prioritized_files:
          parsed_yaml = self._read_yaml_overlay(priority, fpath)
          if parsed_yaml is not None:
            overlays.append(parsed_yaml)

    snap_dir = resolve_snapshots_dir()
    if snap_dir.exists():
      for fpath in sorted(snap_dir.glob("*_map.json")):
        parsed_spoke = self._read_spoke_overlay(fpath)
        if parsed_spoke is not None:
          overlays.append(parsed_spoke)

    return functools.reduce(
      KNOWLEDGE_OVERLAY_MONOID.combine,
      overlays,
      KNOWLEDGE_OVERLAY_MONOID.empty(),
    )
