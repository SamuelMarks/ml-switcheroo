"""TikZ Framework Adapter.

Provides `DialectIdentity` and `SemanticSpecProvider` metadata mapping intermediate
representation operations to TikZ/LaTeX visualization output without fake Python
runtime, RNG, or checkpoint stubs.
"""

from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  DialectCapabilities,
  FrameworkAdapter,
  FrameworkSnapshot,
  GhostRef,
  InitMode,
  OperationDef,
  SnapshotBackedAdapter,
  StandardMap,
  register_framework,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits


@register_framework("tikz")
class TikzAdapter(FrameworkAdapter, CapabilityBearingDialect):
  """Framework adapter for TikZ (LaTeX) visualization.

  Attributes:
      display_name: User-facing dialect label (`str`).
      inherits_from: Parent dialect key (`str | None`).
      ui_priority: Sorting priority in UI dropdowns (`int`).
  """

  display_name: str = "TikZ (LaTeX)"
  inherits_from: str | None = None
  ui_priority: int = 1000
  _mode: InitMode = InitMode.GHOST

  def __init__(self) -> None:
    """Initialize the TikZ framework adapter with snapshot-backed element specifications."""
    self._snapshot = SnapshotBackedAdapter("tikz", is_live_available=False)
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  def get_element_specs(self) -> dict[str, GhostRef]:
    """Return Ghost Protocol v2 `GhostRef` (`kind == 'element'`) records from `tikz` snapshots.

    Returns:
        Dictionary mapping TikZ element names and API paths to `GhostRef` models.
    """
    if self._snapshot_data is None:
      return {}
    out: dict[str, GhostRef] = {}
    for ref in self._snapshot_data.elements():
      out[ref.name] = ref
      out[ref.api_path or ref.name] = ref
    return out

  @property
  @override
  def capabilities(self) -> DialectCapabilities:
    """Return empty runtime `DialectCapabilities` witness bundle for TikZ visualization.

    Returns:
        Frozen `DialectCapabilities` with no Python/checkpoint/harness witnesses.
    """
    return DialectCapabilities()

  @property
  @override
  def supported_tiers(self) -> list[SemanticTier]:
    """Get the semantic tiers supported by this adapter.

    Returns:
        List containing `SemanticTier.NEURAL`.
    """
    return [SemanticTier.NEURAL]

  @property
  @override
  def structural_traits(self) -> StructuralTraits:
    """Get the structural characteristics of the TikZ dialect.

    Returns:
        Default `StructuralTraits` configuration.
    """
    return StructuralTraits()

  @property
  @override
  def plugin_traits(self) -> PluginTraits:
    """Get plugin capability flags for TikZ.

    Returns:
        Default `PluginTraits` configuration.
    """
    return PluginTraits()

  @property
  @override
  def definitions(self) -> dict[str, StandardMap]:
    """Get standard operation mappings and definitions for TikZ.

    Returns:
        Dictionary mapping operation identifiers to `StandardMap` definitions.
    """
    return load_definitions("tikz")

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Get inline `OperationDef` specifications for TikZ operations.

    Returns:
        Empty dictionary of inline specifications.
    """
    return {}

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Get external documentation URL for a TikZ node or macro.

    Args:
        api_name: Name of the API function or operator.

    Returns:
        `None` since external TikZ API URLs are not indexed per operator.
    """
    return None

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Get representative examples of TikZ-rendered representations per tier.

    Returns:
        Dictionary mapping tier identifiers to TikZ code snippets.
    """
    return {
      "tier1_math": "% Math ops not visualized directly",
      "tier2_neural": r"\begin{tikzpicture}\node (input) {Input}; \node (layer) [right of=input] {Layer}; \draw[->] (input) -- (layer);\end{tikzpicture}",
      "tier3_extras": "% Extras ignored",
    }
