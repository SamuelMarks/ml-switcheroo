"""LaTeX Math DSL Adapter.

Provides `DialectIdentity`, `SemanticSpecProvider`, `PythonImportable`, and
`CustomSyntaxDialect` capabilities for the MIDL LaTeX DSL without fake runtime,
RNG, device, or checkpoint stubs.
"""

from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.core.latex.parser import LatexParser
from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  CustomSyntaxDialect,
  DialectCapabilities,
  FrameworkAdapter,
  FrameworkSnapshot,
  GhostRef,
  ImportConfig,
  InitMode,
  OperationDef,
  PythonImportable,
  SnapshotBackedAdapter,
  StandardMap,
  register_framework,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits


@register_framework("latex_dsl")
class LatexDSLAdapter(
  FrameworkAdapter,
  PythonImportable,
  CustomSyntaxDialect,
  CapabilityBearingDialect,
):
  """Adapter for parsing and emitting LaTeX Mathematical Expressions (MIDL).

  Attributes:
      display_name: User-facing dialect label (`str`).
      inherits_from: Parent dialect key (`str | None`).
      ui_priority: Sorting priority in UI dropdowns (`int`).
  """

  display_name: str = "LaTeX DSL (MIDL)"
  inherits_from: str | None = None
  ui_priority: int = 98
  _mode: InitMode = InitMode.GHOST

  def __init__(self) -> None:
    """Initialize the LaTeX DSL adapter with snapshot-backed element specifications."""
    self._snapshot = SnapshotBackedAdapter("latex_dsl", is_live_available=False)
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  def get_element_specs(self) -> dict[str, GhostRef]:
    """Return Ghost Protocol v2 `GhostRef` (`kind == 'element'`) records from `latex_dsl` snapshots.

    Returns:
        Dictionary mapping LaTeX DSL element names and API paths to `GhostRef` models.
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
    """Return `DialectCapabilities` declaring `midl` namespace imports and custom LaTeX parser.

    Returns:
        Frozen `DialectCapabilities` with `python_imports=self` and `custom_syntax=self`.
    """
    return DialectCapabilities(python_imports=self, custom_syntax=self)

  @override
  def create_parser(self, code: str) -> LatexParser:
    """Create a parser instance for the LaTeX DSL.

    Args:
        code: LaTeX mathematical expression or DSL source string.

    Returns:
        Configured `LatexParser` instance.
    """
    return LatexParser(code)

  @property
  @override
  def import_alias(self) -> tuple[str, str]:
    """Get the recommended import alias for the MIDL pseudo-Python namespace.

    Returns:
        Tuple `('midl', 'midl')`.
    """
    return "midl", "midl"

  @property
  @override
  def import_namespaces(self) -> dict[str, dict[str, str] | ImportConfig]:
    """Get the namespace import configuration for MIDL.

    Returns:
        Dictionary mapping `'midl'` to its `ImportConfig`.
    """
    return {"midl": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="midl")}

  @property
  @override
  def declared_magic_args(self) -> list[str]:
    """Get declared magic arguments for MIDL.

    Returns:
        Empty list.
    """
    return []

  @property
  @override
  def supported_tiers(self) -> list[SemanticTier]:
    """Get semantic tiers supported by the LaTeX DSL.

    Returns:
        List containing `SemanticTier.NEURAL` and `SemanticTier.ARRAY_API`.
    """
    return [SemanticTier.NEURAL, SemanticTier.ARRAY_API]

  @property
  @override
  def structural_traits(self) -> StructuralTraits:
    """Get structural traits for LaTeX MIDL models.

    Returns:
        `StructuralTraits` for `midl.Module`.
    """
    return StructuralTraits(
      module_base="midl.Module",
      forward_method="forward",
      init_method_name="__init__",
      requires_super_init=True,
    )

  @property
  @override
  def plugin_traits(self) -> PluginTraits:
    """Get plugin traits for the LaTeX DSL adapter.

    Returns:
        Default `PluginTraits`.
    """
    return PluginTraits()

  @property
  @override
  def definitions(self) -> dict[str, StandardMap]:
    """Load and retrieve standard API mappings for LaTeX DSL operations.

    Returns:
        Mappings of operation names to `StandardMap` definitions.
    """
    defs = load_definitions("latex_dsl")
    if "Module" not in defs:
      defs["Module"] = StandardMap(api="midl.Module")
    if "Conv2d" not in defs:
      defs["Conv2d"] = StandardMap(
        api="midl.Conv2d",
        args={"in_channels": "arg_0", "out_channels": "arg_1", "kernel_size": "kernel_size"},
      )
    if "Linear" not in defs:
      defs["Linear"] = StandardMap(api="midl.Linear", args={"in_features": "arg_0", "out_features": "arg_1"})
    return defs

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Get detailed specifications of operations supported by the LaTeX DSL.

    Returns:
        Dictionary mapping `Conv2d` and `Linear` to `OperationDef` models.
    """
    from ml_switcheroo.core.dsl import ParameterDef

    return {
      "Conv2d": OperationDef(
        operation="Conv2d",
        description="2D Convolution",
        std_args=[
          ParameterDef(name="in_channels"),
          ParameterDef(name="out_channels"),
          ParameterDef(name="kernel_size"),
        ],
        variants={},
      ),
      "Linear": OperationDef(
        operation="Linear",
        description="Linear Layer",
        std_args=[ParameterDef(name="in_features"), ParameterDef(name="out_features")],
        variants={},
      ),
    }

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Get reference documentation URL for a given API symbol.

    Args:
        api_name: Name of the API symbol.

    Returns:
        `None` since external URLs are not indexed for LaTeX DSL.
    """
    return None

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Get examples demonstrating code for various semantic tiers.

    Returns:
        Dictionary mapping tier labels to exemplary LaTeX blocks.
    """
    return {
      "tier1_math": "y = |x| + z",
      "tier2_neural": r"\begin{DefModel}{ConvNet} \Attribute{conv}{Conv2d}{} \end{DefModel}",
      "tier3_extras": "% Extras ignored",
    }
