"""HTML/SVG DSL Framework Adapter.

Provides `DialectIdentity`, `SemanticSpecProvider`, `PythonImportable`, and
`CustomSyntaxDialect` capabilities for the HTML Grid Visual DSL without fake
runtime, RNG, device, or checkpoint stubs.
"""

from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.core.html.parser import HtmlParser
from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  CustomSyntaxDialect,
  DialectCapabilities,
  FrameworkAdapter,
  FrameworkSnapshot,
  GhostRef,
  ImportConfig,
  InitMode,
  PythonImportable,
  SnapshotBackedAdapter,
  StandardMap,
  register_framework,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits


@register_framework("html")
class HtmlDSLAdapter(
  FrameworkAdapter,
  PythonImportable,
  CustomSyntaxDialect,
  CapabilityBearingDialect,
):
  """Adapter for the HTML/SVG Visual Grid DSL.

  Attributes:
      display_name: User-facing dialect label (`str`).
      ui_priority: Sorting priority in UI dropdowns (`int`).
      inherits_from: Parent dialect key (`str | None`).
  """

  display_name: str = "HTML Grid DSL"
  ui_priority: int = 980
  inherits_from: str | None = None

  def __init__(self) -> None:
    """Initialize the HTML DSL Framework Adapter."""
    self._snapshot = SnapshotBackedAdapter("html", is_live_available=False)
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  def get_element_specs(self) -> dict[str, GhostRef]:
    """Return Ghost Protocol v2 `GhostRef` (`kind == 'element'`) records from `html_dsl` snapshots.

    Returns:
        Dictionary mapping HTML DSL element names and API paths to `GhostRef` models.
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
    """Return `DialectCapabilities` declaring `html_dsl` namespace imports and custom HTML parser.

    Returns:
        Frozen `DialectCapabilities` with `python_imports=self` and `custom_syntax=self`.
    """
    return DialectCapabilities(python_imports=self, custom_syntax=self)

  @override
  def create_parser(self, code: str) -> HtmlParser:
    """Create an `HtmlParser` instance for raw HTML Grid DSL markup.

    Args:
        code: Raw HTML Grid DSL source markup.

    Returns:
        Configured `HtmlParser` instance.
    """
    return HtmlParser(code)

  @property
  @override
  def import_alias(self) -> tuple[str, str]:
    """Get canonical import alias for the `html_dsl` CST namespace.

    Returns:
        Tuple `('html_dsl', 'dsl')`.
    """
    return "html_dsl", "dsl"

  @property
  @override
  def import_namespaces(self) -> dict[str, dict[str, str] | ImportConfig]:
    """Get namespace configuration for `html_dsl`.

    Returns:
        Dictionary mapping `'html_dsl'` to its `ImportConfig`.
    """
    return {"html_dsl": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="dsl")}

  @property
  @override
  def declared_magic_args(self) -> list[str]:
    """Get declared magic arguments for `html_dsl`.

    Returns:
        Empty list.
    """
    return []

  @property
  @override
  def supported_tiers(self) -> list[SemanticTier]:
    """Get semantic tiers supported by the HTML Grid DSL.

    Returns:
        List containing `SemanticTier.NEURAL`.
    """
    return [SemanticTier.NEURAL]

  @property
  @override
  def structural_traits(self) -> StructuralTraits:
    """Get structural traits for `html_dsl.Module`.

    Returns:
        `StructuralTraits` configuring `html_dsl.Module`.
    """
    return StructuralTraits(
      module_base="html_dsl.Module",
      forward_method="forward",
      init_method_name="__init__",
      requires_super_init=True,
    )

  @property
  @override
  def plugin_traits(self) -> PluginTraits:
    """Get plugin traits for the HTML DSL adapter.

    Returns:
        Default `PluginTraits`.
    """
    return PluginTraits()

  @property
  @override
  def definitions(self) -> dict[str, StandardMap]:
    """Retrieve standard operator and layer mapping definitions for HTML DSL.

    Returns:
        Dictionary mapping layer names to `StandardMap` definitions.
    """
    defs = load_definitions("html_dsl")
    if "Module" not in defs:
      defs["Module"] = StandardMap(api="html_dsl.Module")
    if "Conv2d" not in defs:
      defs["Conv2d"] = StandardMap(
        api="html_dsl.Conv2d",
        args={"in_channels": "i", "out_channels": "o", "kernel_size": "k"},
      )
    return defs

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Retrieve inline specifications for custom DSL operators.

    Returns:
        Empty dictionary.
    """
    return {}

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Retrieve documentation URLs for HTML DSL operators.

    Args:
        api_name: Name of the API or operator.

    Returns:
        `None` since external URLs are not indexed for HTML DSL.
    """
    return None

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Retrieve example snippets categorized by semantic tier.

    Returns:
        Dictionary mapping tier names to illustrative visual HTML blocks.
    """
    return {
      "tier2_neural": """
<div class="grid">
  <div class="box r">
    <span class="header-txt">conv: Conv2d</span>
    <code>i=1, o=32, k=3</code>
  </div>
</div>
"""
    }
