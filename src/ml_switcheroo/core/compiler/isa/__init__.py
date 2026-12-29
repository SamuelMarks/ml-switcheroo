"""Hardware Instruction Set Architecture (ISA) CST, Snapshot Catalogs, Synthesizer, & ``CheckedIso`` bridges.

Loads canonical NVIDIA SASS (``nvidia_sass_v13.5.1.json``) and AMD RDNA
(``amd_rdna_v23.1.8.json``) instruction catalogs directly from ``ml_ecosystem_snapshots``.
"""

from __future__ import annotations

import functools
import importlib.resources as resources
import json
import typing

from ml_switcheroo_compiler.contracts.iso import CheckedIso
from ml_switcheroo_compiler.core.errors import BackendEmitFault, CompilerDomainError, FrontendLiftFault
from ml_switcheroo_ir import Err, LogicalGraph, Ok, Result
from pydantic import JsonValue

from ml_switcheroo.core.compiler.isa.cst import IsaModule, IsaNode
from ml_switcheroo.exceptions import MLSwitcherooError

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


def _parse_isa_snapshot_file(filename: str, *, lowercase_keys: bool) -> dict[str, dict[str, JsonValue]]:
  """Load and index an ISA snapshot JSON bundle from ``ml_ecosystem_snapshots.snapshots``.

  Args:
      filename: Snapshot filename inside ``ml_ecosystem_snapshots.snapshots``.
      lowercase_keys: Whether instruction mnemonics should also be indexed in lowercase.

  Returns:
      Mapping from instruction mnemonic to its raw snapshot metadata dictionary.
  """
  snap_path = resources.files("ml_ecosystem_snapshots.snapshots").joinpath(filename)
  with snap_path.open("r", encoding="utf-8") as handle:
    payload: JsonValue = json.load(handle)

  catalog: dict[str, dict[str, JsonValue]] = {}
  if not isinstance(payload, dict):
    return catalog
  raw_cats = payload.get("categories")
  if not isinstance(raw_cats, dict):
    return catalog
  raw_insts = raw_cats.get("instructions")
  if not isinstance(raw_insts, list):
    return catalog

  for entry in raw_insts:
    if isinstance(entry, dict):
      raw_name = entry.get("name")
      if isinstance(raw_name, str) and raw_name:
        key = raw_name.lower() if lowercase_keys else raw_name
        catalog[key] = entry
        raw_mods = entry.get("instruction_modifiers")
        if isinstance(raw_mods, list):
          for mod in raw_mods:
            if isinstance(mod, str) and mod.startswith("_"):
              suffix = mod.lower() if lowercase_keys else mod
              catalog.setdefault(f"{key}{suffix}", entry)
  return catalog


def _collect_odl_isa_entries(
  dialect_key: str,
  *,
  lowercase_keys: bool = True,
) -> dict[str, dict[str, JsonValue]]:
  """Extract grounded non-macro ISA instruction mnemonics from bundled ODL operations.

  Args:
      dialect_key: Dialect variant identifier (e.g., ``RDNA_DIALECT_KEY`` or ``NVIDIA_SASS_DIALECT_KEY``).
      lowercase_keys: Whether normalized instruction mnemonics should be lowercased.

  Returns:
      Mapping from normalized instruction mnemonic to synthesized metadata dictionary.
  """
  from ml_ecosystem_snapshots.odl import load_all_odl_operations

  ops_res = load_all_odl_operations()
  if not isinstance(ops_res, Ok):
    return {}

  derived: dict[str, dict[str, JsonValue]] = {}
  excluded_prefixes = (";", "Macro.", f"{dialect_key}.")
  for op_model in ops_res.value.values():
    variant = op_model.variants.get(dialect_key)
    raw_api = variant.api if variant is not None else None
    if isinstance(raw_api, str) and raw_api and not raw_api.startswith(excluded_prefixes):
      base_tok = raw_api.strip().split(".")[0]
      mnemonic = base_tok.lower() if lowercase_keys else base_tok.upper()
      derived.setdefault(
        mnemonic,
        {
          "name": mnemonic,
          "api_path": f"{dialect_key}.inst.{mnemonic}",
          "docstring": op_model.description,
        },
      )
  return derived


@functools.lru_cache(maxsize=1)
def _cached_nvidia_sass_isa() -> dict[str, dict[str, JsonValue]]:
  """Load and memoize ``nvidia_sass_v13.5.1.json``, ODL ops, and multi-SM canonical SASS specs.

  Returns:
      Memoized NVIDIA SASS instruction dictionary.
  """
  from ml_switcheroo.core.compiler.backends.nvidia_sass import NVIDIA_SASS_DIALECT_KEY
  from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import build_canonical_ghost_isa_refs

  catalog = _parse_isa_snapshot_file("nvidia_sass_v13.5.1.json", lowercase_keys=False)
  for mnemonic, meta in _collect_odl_isa_entries(NVIDIA_SASS_DIALECT_KEY, lowercase_keys=False).items():
    catalog.setdefault(mnemonic, meta)
  for mnemonic, ghost_ref in build_canonical_ghost_isa_refs().items():
    dumped: dict[str, JsonValue] = ghost_ref.model_dump(mode="json")
    catalog.setdefault(mnemonic, dumped)
  return catalog


def load_nvidia_sass_isa_catalog() -> dict[str, dict[str, JsonValue]]:
  """Load grounded NVIDIA SASS instructions from ``ml_ecosystem_snapshots`` (``nvidia_sass_v13.5.1.json``).

  Returns:
      Shallow-copied mapping from SASS instruction mnemonic (e.g. ``'FFMA'``, ``'LDG'``) to metadata.
  """
  return dict(_cached_nvidia_sass_isa())


@functools.lru_cache(maxsize=1)
def _cached_amd_rdna_isa() -> dict[str, dict[str, JsonValue]]:
  """Load and memoize ``amd_rdna_v23.1.8.json``, ODL ops, and multi-GFX canonical RDNA specs.

  Returns:
      Memoized AMD RDNA instruction dictionary.
  """
  from ml_switcheroo.core.compiler.backends.rdna import RDNA_DIALECT_KEY
  from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import build_canonical_rdna_ghost_isa_refs

  catalog = _parse_isa_snapshot_file("amd_rdna_v23.1.8.json", lowercase_keys=True)
  for mnemonic, meta in _collect_odl_isa_entries(RDNA_DIALECT_KEY).items():
    catalog.setdefault(mnemonic, meta)
  catalog.pop("v_abs_f32", None)
  for mnemonic, ghost_ref in build_canonical_rdna_ghost_isa_refs().items():
    dumped: dict[str, JsonValue] = ghost_ref.model_dump(mode="json")
    catalog.setdefault(mnemonic, dumped)
  return catalog


def load_amd_rdna_isa_catalog() -> dict[str, dict[str, JsonValue]]:
  """Load grounded AMD RDNA instructions from ``ml_ecosystem_snapshots`` (``amd_rdna_v23.1.8.json``).

  Returns:
      Shallow-copied mapping from RDNA instruction mnemonic (e.g. ``'v_add_f32_e32'``) to metadata.
  """
  return dict(_cached_amd_rdna_isa())


def build_nvidia_sass_isa_graph_iso(
  semantics: SemanticsManager | None = None,
) -> CheckedIso[IsaModule[IsaNode], LogicalGraph]:
  """Construct a ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` for NVIDIA SASS CST `<->` ``LogicalGraph``.

  Args:
      semantics: Optional ``SemanticsManager`` catalog.

  Returns:
      ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` witness.
  """

  def _to_graph(mod: IsaModule[IsaNode]) -> Result[CompilerDomainError, LogicalGraph]:
    """Lift an NVIDIA SASS ``IsaModule`` into ``LogicalGraph``.

    Args:
        mod: NVIDIA SASS ``IsaModule`` CST.

    Returns:
        ``Ok(LogicalGraph)`` or ``Err(FrontendLiftFault)``.
    """
    from ml_switcheroo.core.compiler.frontends.nvidia_sass.lifter import NvidiaSassLifter
    from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
    from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph

    try:
      parsed = NvidiaSassParser(mod.to_text()).parse()
      return Ok(canonicalize_compiler_graph(NvidiaSassLifter().lift(parsed.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendLiftFault(source_span=None, node_type="IsaModule", reason=str(exc)))

  def _from_graph(graph: LogicalGraph) -> Result[CompilerDomainError, IsaModule[IsaNode]]:
    """Synthesize NVIDIA SASS text from ``graph`` and parse into an ``IsaModule[IsaNode]``.

    Args:
        graph: Source ``LogicalGraph``.

    Returns:
        ``Ok(IsaModule[IsaNode])`` or ``Err(BackendEmitFault)``.
    """
    from ml_switcheroo.core.compiler.backends.nvidia_sass.backend import NvidiaSassBackend
    from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser

    try:
      sass_text = NvidiaSassBackend(semantics=semantics).compile(graph)
      parsed_mod = NvidiaSassParser(sass_text).parse()
      return Ok(IsaModule(statements=list(parsed_mod.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(BackendEmitFault(backend=NvidiaSassBackend.__name__, node_id=None, op_type=None, reason=str(exc)))

  return CheckedIso(to_target=_to_graph, from_target=_from_graph)


def build_rdna_isa_graph_iso(
  semantics: SemanticsManager | None = None,
) -> CheckedIso[IsaModule[IsaNode], LogicalGraph]:
  """Construct a ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` for AMD RDNA CST `<->` ``LogicalGraph``.

  Args:
      semantics: Optional ``SemanticsManager`` catalog.

  Returns:
      ``CheckedIso[IsaModule[IsaNode], LogicalGraph]`` witness.
  """
  from ml_switcheroo.core.compiler.backends.rdna import RdnaBackend
  from ml_switcheroo.core.compiler.frontends.rdna import RdnaLifter, RdnaParser
  from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph

  def _to_graph(mod: IsaModule[IsaNode]) -> Result[CompilerDomainError, LogicalGraph]:
    """Lift an AMD RDNA ``IsaModule`` into ``LogicalGraph``.

    Args:
        mod: AMD RDNA ``IsaModule`` CST.

    Returns:
        ``Ok(LogicalGraph)`` or ``Err(FrontendLiftFault)``.
    """
    try:
      parsed = RdnaParser(mod.to_text()).parse()
      return Ok(canonicalize_compiler_graph(RdnaLifter().lift(parsed.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(FrontendLiftFault(source_span=None, node_type="IsaModule", reason=str(exc)))

  def _from_graph(graph: LogicalGraph) -> Result[CompilerDomainError, IsaModule[IsaNode]]:
    """Synthesize AMD RDNA text from ``graph`` and parse into an ``IsaModule[IsaNode]``.

    Args:
        graph: Source ``LogicalGraph``.

    Returns:
        ``Ok(IsaModule[IsaNode])`` or ``Err(BackendEmitFault)``.
    """
    try:
      rdna_text = RdnaBackend(semantics=semantics).compile(graph)
      parsed_mod = RdnaParser(rdna_text).parse()
      return Ok(IsaModule(statements=list(parsed_mod.statements)))
    except (SyntaxError, ValueError, TypeError, KeyError, RuntimeError, MLSwitcherooError) as exc:
      return Err(BackendEmitFault(backend=RdnaBackend.__name__, node_id=None, op_type=None, reason=str(exc)))

  return CheckedIso(to_target=_to_graph, from_target=_from_graph)


SASS_ISA_GRAPH_ISO: CheckedIso[IsaModule[IsaNode], LogicalGraph] = build_nvidia_sass_isa_graph_iso()
RDNA_ISA_GRAPH_ISO: CheckedIso[IsaModule[IsaNode], LogicalGraph] = build_rdna_isa_graph_iso()

__all__ = [
  "RDNA_ISA_GRAPH_ISO",
  "SASS_ISA_GRAPH_ISO",
  "IsaModule",
  "IsaNode",
  "build_nvidia_sass_isa_graph_iso",
  "build_rdna_isa_graph_iso",
  "load_amd_rdna_isa_catalog",
  "load_nvidia_sass_isa_catalog",
]
