"""ML-Switcheroo Intermediate Representation (IR) Framework Adapter.

Provides `DialectIdentity`, `SemanticSpecProvider`, `PythonImportable`,
`ExplicitRng`, `DevicePlaceable`, `SerializationCapable`, and `HarnessExecutable`
witnesses for `ml_switcheroo_ir` without fake weight-checkpoint comment stubs.
"""

from ml_switcheroo_ir.schema.ghost import SemanticTier, StandardMap
from typing_extensions import override

from ml_switcheroo.enums import LiveRuntimeValue
from ml_switcheroo.frameworks.base import (
  CapabilityBearingDialect,
  DevicePlaceable,
  DialectCapabilities,
  ExplicitRng,
  FrameworkAdapter,
  FrameworkSnapshot,
  HarnessExecutable,
  ImportConfig,
  InitMode,
  OperationDef,
  PythonImportable,
  SerializationCapable,
  SnapshotBackedAdapter,
  register_framework,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits, StructuralTraits


@register_framework("ir")
class IrAdapter(
  FrameworkAdapter,
  PythonImportable,
  ExplicitRng,
  DevicePlaceable,
  SerializationCapable,
  HarnessExecutable,
  CapabilityBearingDialect,
):
  """Adapter for ML-Switcheroo Intermediate Representation (IR) in JSON format.

  Attributes:
      display_name: Human-readable display label.
      inherits_from: Parent framework identifier if inheriting traits.
      ui_priority: Display priority in user interfaces and CLI tables.
  """

  display_name: str = "ML-Switcheroo IR (JSON)"
  inherits_from: str | None = None
  ui_priority: int = 85

  def __init__(self) -> None:
    """Initialize the Intermediate Representation framework adapter."""
    self._snapshot = SnapshotBackedAdapter("ir", is_live_available=True)
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  @override
  def capabilities(self) -> DialectCapabilities:
    """Return `DialectCapabilities` witness bundle for `ml_switcheroo_ir` (excluding checkpointing).

    Returns:
        Frozen `DialectCapabilities` declaring Python, RNG, device, JSON serialization, and harness witnesses.
    """
    return DialectCapabilities(
      python_imports=self,
      rng=self,
      device=self,
      serialization=self,
      harness=self,
    )

  @property
  @override
  def import_alias(self) -> tuple[str, str]:
    """Define the canonical import alias prefix and local name for the IR.

    Returns:
        Canonical package name and recommended local alias.
    """
    return "ml_switcheroo_ir", "sw_ir"

  @property
  @override
  def import_namespaces(self) -> dict[str, dict[str, str] | ImportConfig]:
    """Self-declared namespace roles for IR imports.

    Returns:
        Mapping of namespace paths to their `ImportConfig` definitions.
    """
    return {
      "ml_switcheroo_ir": ImportConfig(
        tier=SemanticTier.ARRAY_API,
        recommended_alias="sw_ir",
      ),
      "ml_switcheroo_ir.schema": ImportConfig(
        tier=SemanticTier.NEURAL,
        recommended_alias="sw_schema",
      ),
      "ml_switcheroo_ir.types": ImportConfig(
        tier=SemanticTier.EXTRAS,
        recommended_alias="sw_types",
      ),
    }

  @property
  @override
  def test_config(self) -> dict[str, str]:
    """Return standard test config templates for IR.

    Returns:
        Map containing test harness configuration templates.
    """
    nl = chr(10)
    return {
      "import": f"import ml_switcheroo_ir as sw_ir{nl}import numpy as np",
      "convert_input": "sw_ir.LogicalNode(id='input', op_type='Input', attributes={'value': str({np_var})})",
      "to_numpy": "np.asarray({res_var})",
    }

  @property
  @override
  def harness_imports(self) -> list[str]:
    """Specify the import list required for the IR test harness.

    Returns:
        List of required Python import statements.
    """
    return [
      "import ml_switcheroo_ir as sw_ir",
      "from ml_switcheroo_ir import LogicalGraph, LogicalNode",
      "import numpy as np",
    ]

  @override
  def get_harness_init_code(self) -> str:
    """Generate the initialization code needed in the test harness.

    Returns:
        Test harness initialization code snippet.
    """
    nl = chr(10)
    return f"import ml_switcheroo_ir as sw_ir{nl}from ml_switcheroo_ir.validator import Validator{nl}_validator = Validator(){nl}"

  @override
  def get_to_numpy_code(self) -> str:
    """Generate Python code to convert results to NumPy format.

    Returns:
        Python code snippet used to perform NumPy conversion.
    """
    return "np.asarray(res)"

  @property
  @override
  def supported_tiers(self) -> list[SemanticTier]:
    """Identify the semantic tiers supported by the IR adapter.

    Returns:
        List of supported `SemanticTier` enum values.
    """
    return [
      SemanticTier.ARRAY_API,
      SemanticTier.NEURAL,
      SemanticTier.EXTRAS,
    ]

  @property
  @override
  def declared_magic_args(self) -> list[str]:
    """List magic or contextual arguments declared by the IR framework.

    Returns:
        Empty list of magic argument names.
    """
    return []

  @property
  @override
  def structural_traits(self) -> StructuralTraits:
    """Return the structural traits configuration for IR.

    Returns:
        `StructuralTraits` model instance.
    """
    return StructuralTraits(
      module_base="ml_switcheroo_ir.LogicalGraph",
      forward_method="build",
      requires_super_init=False,
    )

  @property
  @override
  def plugin_traits(self) -> PluginTraits:
    """Return the plugin traits configuration for IR.

    Returns:
        `PluginTraits` model instance.
    """
    return PluginTraits(
      supports_dynamic_shapes=True,
      supports_sharding=True,
    )

  @property
  @override
  def definitions(self) -> dict[str, StandardMap]:
    """Load and return operation definitions registered for IR.

    Returns:
        Map of operation keys to `StandardMap` definitions.
    """
    return load_definitions("ir")

  @property
  @override
  def specifications(self) -> dict[str, OperationDef]:
    """Get inline `OperationDef` specifications for IR.

    Returns:
        Empty mapping of inline operation specifications.
    """
    return {}

  @property
  @override
  def rng_seed_methods(self) -> list[str]:
    """Return methods used to seed random number generation in IR.

    Returns:
        Empty list of RNG seed method names.
    """
    return []

  @override
  def get_device_syntax(self, device_type: str, device_index: str | None = None) -> str:
    """Generate the device syntax for IR mesh axis placement.

    Args:
        device_type: Target hardware type (e.g., `'cpu'`, `'cuda'`, `'tpu'`).
        device_index: Optional index pointing to a specific device.

    Returns:
        Mesh axis placement string.
    """
    if device_index is not None:
      return f"mesh_axis='{device_type}:{device_index}'"
    return f"mesh_axis='{device_type}'"

  @override
  def get_device_check_syntax(self) -> str:
    """Generate device validation/check syntax for IR.

    Returns:
        Python boolean expression checking device availability.
    """
    return "True"

  @override
  def get_rng_split_syntax(self, rng_var: str, key_var: str) -> str:
    """Generate the syntax needed for splitting RNG state in IR.

    Args:
        rng_var: Variable name for the input random state.
        key_var: Target variable name for the output key.

    Returns:
        IR Python statement for PRNG splitting.
    """
    return f"{key_var} = sw_ir.split_prng({rng_var})"

  @override
  def get_serialization_imports(self) -> list[str]:
    """Define imports needed for IR `LogicalGraph` JSON serialization.

    Returns:
        List of required import strings.
    """
    return ["import json", "import ml_switcheroo_ir as sw_ir"]

  @override
  def get_serialization_syntax(self, op: str, file_arg: str, object_arg: str | None = None) -> str:
    """Provide serialization syntax for loading or saving IR graphs as JSON.

    Args:
        op: Operation type, either `'save'` or `'load'`.
        file_arg: Target/source file path expression string.
        object_arg: Optional target object expression to save.

    Returns:
        Generated Python serialization expression.
    """
    if op == "save":
      return f"Path({file_arg}).write_text({object_arg}.to_json(), encoding='utf-8')"
    return f"sw_ir.LogicalGraph.from_json(Path({file_arg}).read_text(encoding='utf-8'))"

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Retrieve documentation URL for a specific IR API call.

    Args:
        api_name: Name of the API to look up.

    Returns:
        Documentation URL string.
    """
    return f"https://github.com/SamuelMarks/ml-switcheroo-ir/blob/main/docs/api/{api_name}.md"

  @override
  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input data representation to `LogicalGraph` when JSON text is given.

    Args:
        data: Arbitrary input data.

    Returns:
        Parsed `LogicalGraph` or passthrough value.
    """
    if isinstance(data, str):
      from ml_switcheroo_ir import LogicalGraph

      try:
        return LogicalGraph.from_json(data)
      except (TypeError, ValueError) as exc:
        import logging

        logging.getLogger(__name__).debug("LogicalGraph.from_json conversion failed: %s", exc)
        return str(data)
    return data

  @classmethod
  def get_example_code(cls) -> str:
    """Return a basic example of IR framework code syntax in JSON format.

    Returns:
        Example JSON representation of a `LogicalGraph`.
    """
    return """{
  "name": "SampleModel",
  "nodes": [
    {
      "id": "x",
      "op_type": "Input",
      "inputs": []
    },
    {
      "id": "relu1",
      "op_type": "Relu",
      "inputs": ["x"]
    }
  ],
  "edges": [
    {
      "source": "x",
      "target": "relu1"
    }
  ]
}
"""

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Return tiered examples mapped to individual semantic tiers.

    Returns:
        Mapping of tier name to example code string.
    """
    example = self.get_example_code()
    return {
      "tier1_math": example,
      "tier2_neural": example,
      "tier3_extras": example,
    }


@register_framework("ml_switcheroo_ir")
class IrPythonAdapter(IrAdapter):
  """Adapter for ML-Switcheroo Intermediate Representation (IR) in Python CST format.

  Attributes:
      display_name: Human-readable display label.
      inherits_from: Parent framework identifier if inheriting traits.
      ui_priority: Display priority in user interfaces and CLI tables.
  """

  display_name: str = "ML-Switcheroo IR (Python)"
  inherits_from: str | None = None
  ui_priority: int = 86

  @classmethod
  @override
  def get_example_code(cls) -> str:
    """Return a basic example of IR framework code syntax in Python.

    Returns:
        Example Python builder snippet using `ml_switcheroo_ir`.
    """
    return '''import ml_switcheroo_ir as sw_ir

def build_graph() -> sw_ir.LogicalGraph:
    """Construct sample LogicalGraph."""
    nodes = {
        'x': sw_ir.LogicalNode(id='x', op_type='Input'),
        'relu1': sw_ir.LogicalNode(id='relu1', op_type='Relu'),
    }
    edges = [
        sw_ir.LogicalEdge(source='x', target='relu1'),
    ]
    return sw_ir.LogicalGraph(name='SampleModel', nodes=nodes, edges=edges)
'''

  @override
  def get_tiered_examples(self) -> dict[str, str]:
    """Return tiered examples mapped to individual semantic tiers.

    Returns:
        Mapping of tier name to example code string.
    """
    example = self.get_example_code()
    return {
      "tier1_math": example,
      "tier2_neural": example,
      "tier3_extras": example,
    }
