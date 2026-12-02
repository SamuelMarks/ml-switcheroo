"""StableHLO Framework Adapter.

Provides `DialectIdentity`, `SemanticSpecProvider`, and PJRT/XLA `HarnessExecutable`
capabilities for StableHLO without fake Python import, RNG, or checkpoint stubs.
"""

from ml_ecosystem_snapshots.models import GhostMlirRef
from ml_switcheroo_ir.schema.ghost import SemanticTier
from typing_extensions import override

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.enums import LiveRuntimeValue
from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  DialectCapabilities,
  FrameworkAdapter,
  FrameworkSnapshot,
  HarnessExecutable,
  InitMode,
  SnapshotBackedAdapter,
  StandardMap,
  register_framework,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits


@register_framework("stablehlo")
class StableHloAdapter(FrameworkAdapter, HarnessExecutable, CapabilityBearingDialect):
  """Framework adapter for the StableHLO (MLIR) compiler target.

  Attributes:
      display_name: User-facing dialect label (`str`).
      inherits_from: Parent dialect key (`str | None`).
      ui_priority: Sorting priority in UI dropdowns (`int`).
  """

  display_name: str = "StableHLO (MLIR)"
  inherits_from: str | None = None
  ui_priority: int = 95
  _mode: InitMode = InitMode.LIVE

  def __init__(self) -> None:
    """Initialize the StableHLO adapter with typed `FrameworkSnapshot` storage."""
    self._snapshot = SnapshotBackedAdapter("stablehlo", is_live_available=True)
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  def get_operation_specs(self) -> dict[str, GhostMlirRef]:
    """Return Ghost Protocol v2 `GhostMlirRef` (`domain_type` `'mlir'` or `'operation'`) records.

    Returns:
        Dictionary mapping StableHLO operation names to `GhostMlirRef` models.
    """
    if self._snapshot_data is None:
      return {}
    out: dict[str, GhostMlirRef] = {}
    for ref in self._snapshot_data.mlir_operations():
      out[ref.name] = ref
      out[ref.api_path or ref.name] = ref
    return out

  @property
  @override
  def capabilities(self) -> DialectCapabilities:
    """Return `DialectCapabilities` exposing PJRT/XLA `HarnessExecutable` support.

    Returns:
        Frozen `DialectCapabilities` with `harness=self`.
    """
    return DialectCapabilities(harness=self)

  @property
  @override
  def test_config(self) -> dict[str, str]:
    """Get testing-related template configurations for StableHLO.

    Returns:
        Dictionary containing `import`, `convert_input`, and `to_numpy` templates.
    """
    return {"import": "", "convert_input": "{np_var}", "to_numpy": "np.asarray({res_var})"}

  @property
  @override
  def harness_imports(self) -> list[str]:
    """Get module imports required by the StableHLO test harness.

    Returns:
        Empty list (PJRT imports are emitted inside `get_harness_init_code`).
    """
    return []

  @override
  def get_harness_init_code(self) -> str:
    """Get initialization Python code for the JAX/XLA/PJRT execution harness.

    Returns:
        Executable Python code setting up PJRT MLIR compilation and execution.
    """
    return """
import jax
from jax.lib import xla_bridge
import numpy as np

_client = xla_bridge.get_backend()

def _execute_mlir(mlir_code: str, *args: int | float | str | list | dict) -> int | float | str | list | dict | tuple:
    # PJRT Compilation requires wrapping standard func in a main module if not already
    if "module {" not in mlir_code:
        mlir_code = f"module {{
{mlir_code}
}}"

    executable = _client.compile(mlir_code)
    # Convert NumPy inputs to PJRT buffers
    buffers = [_client.buffer_from_pyval(a) for a in args]
    res = executable.execute(buffers)

    if len(res) == 1:
        return res[0]
    return tuple(res)
"""

  @override
  def get_to_numpy_code(self) -> str:
    """Get code snippet converting StableHLO execution output `obj` to a NumPy array.

    Returns:
        Python statement returning `np.asarray(obj)`.
    """
    return "return np.asarray(obj)"

  @override
  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input `data` into StableHLO textual representation.

    Args:
        data: Input data or node to convert.

    Returns:
        String representation of `data`.
    """
    return str(data)

  @property
  @override
  def supported_tiers(self) -> list[SemanticTier]:
    """Get semantic tiers supported by StableHLO.

    Returns:
        List of `SemanticTier` values.
    """
    return [SemanticTier.ARRAY_API, SemanticTier.NEURAL]

  @property
  @override
  def structural_traits(self) -> StructuralTraits:
    """Get structural traits of StableHLO operations.

    Returns:
        Default `StructuralTraits` object.
    """
    return StructuralTraits()

  @property
  @override
  def plugin_traits(self) -> PluginTraits:
    """Get plugin traits of StableHLO.

    Returns:
        Default `PluginTraits` object.
    """
    return PluginTraits()

  @property
  @override
  def definitions(self) -> dict[str, StandardMap]:
    """Load standard operation definitions for StableHLO.

    Returns:
        Dictionary mapping operation names to `StandardMap` definitions.
    """
    return load_definitions("stablehlo")

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Get inline `OperationDef` specifications for StableHLO.

    Returns:
        Empty dictionary of inline specifications.
    """
    return {}

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Get official OpenXLA StableHLO specification URL for `api_name`.

    Args:
        api_name: Qualified StableHLO operation name (e.g., `'stablehlo.abs'`).

    Returns:
        Specification URL string if `api_name` starts with `'stablehlo.'`, else `None`.
    """
    if api_name.startswith("stablehlo."):
      op_code = api_name.split(".")[-1]
      return f"https://github.com/openxla/stablehlo/blob/main/docs/spec.md#{op_code}"
    return None

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Get standard StableHLO code examples across semantic tiers.

    Returns:
        Dictionary mapping tier names to StableHLO snippets.
    """
    return {
      "tier1_math": "%0 = stablehlo.abs %arg0 : tensor<*xf32>",
      "tier2_neural": "module { func.func @main() { %0 = stablehlo.convolution(...) } }",
      "tier3_extras": "// Extras ignored",
    }
