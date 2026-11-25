"""MLIR Framework Adapter.

Provides pure `DialectIdentity` and `SemanticSpecProvider` metadata for MLIR
without fake Python runtime, RNG, or weight checkpoint stubs.
"""

from ml_switcheroo_ir.schema.ghost import SemanticTier

from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  DialectCapabilities,
  FrameworkAdapter,
  InitMode,
  OperationDef,
  StandardMap,
  register_framework,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits


@register_framework("mlir")
class MlirAdapter(FrameworkAdapter, CapabilityBearingDialect):
  """Adapter for MLIR intermediate representation metadata.

  Attributes:
      display_name: User-facing dialect label (`str`).
      inherits_from: Parent dialect key (`str | None`).
      ui_priority: Sorting priority in UI dropdowns (`int`).
  """

  display_name: str = "MLIR (Intermediate)"
  inherits_from: str | None = None
  ui_priority: int = 90
  _mode: InitMode = InitMode.GHOST

  def __init__(self) -> None:
    """Initialize the MLIR framework adapter."""

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return empty runtime `DialectCapabilities` witness bundle for MLIR.

    Returns:
        Frozen `DialectCapabilities` with no Python/checkpoint/harness witnesses.
    """
    return DialectCapabilities()

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """Identify the semantic tiers supported by the MLIR adapter.

    Returns:
        List of supported `SemanticTier` enum values.
    """
    return [SemanticTier.ARRAY_API, SemanticTier.NEURAL]

  @property
  def structural_traits(self) -> StructuralTraits:
    """Return the structural traits configuration for MLIR.

    Returns:
        Default `StructuralTraits` instance.
    """
    return StructuralTraits()

  @property
  def plugin_traits(self) -> PluginTraits:
    """Return the plugin traits configuration for MLIR.

    Returns:
        Default `PluginTraits` instance.
    """
    return PluginTraits()

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Load and return operation definitions registered for MLIR.

    Returns:
        Map of operation keys to their `StandardMap` definitions.
    """
    return load_definitions("mlir")

  @property
  def specifications(self) -> dict[str, OperationDef]:
    """Get inline `OperationDef` specifications for MLIR.

    Returns:
        Empty mapping of inline operation specifications.
    """
    return {}

  def get_doc_url(self, api_name: str) -> str | None:
    """Retrieve documentation URL for a specific MLIR API call.

    Args:
        api_name: Name of the API to look up.

    Returns:
        `None` when unavailable.
    """
    return None

  @classmethod
  def get_example_code(cls) -> str:
    """Return a basic example of MLIR framework code syntax.

    Returns:
        Example code block for an MLIR module.
    """
    return """// Example MLIR
sw.module {
^entry:
    sw.func {sym_name = "main"} {
        %0 = sw.op(%x) {type = "torch.abs"}
    }
}"""

  def get_tiered_examples(self) -> dict[str, str]:
    """Return tiered examples mapped to individual semantic tiers.

    Returns:
        Mapping of tier name to example code string.
    """
    return {
      "tier1_math": self.get_example_code(),
      "tier2_neural": self.get_example_code(),
      "tier3_extras": "// Extras ignored",
    }
