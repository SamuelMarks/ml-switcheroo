"""Kera (v3) Framework Adapter.

This module implements the adapter for the Keras 3 framework, supporting
multi-backend translation (JAX/Torch/TensorFlow).

It handles:
1.  **Math**: Mapping `keras.ops.*` (backend-agnostic math).
2.  **Layers**: Mapping `keras.layers.*`.
3.  **Discovery**: Runtime introspection of the Keras API surface.
4.  **Ghost Mode**: Silent fallback when Keras is not installed.
5.  **Weight Migration**: Loading/saving .h5 or .keras files via h5py.
"""

import inspect
import logging
from types import ModuleType

from ml_switcheroo_ir.schema.ghost import GhostRef, SemanticTier
from pydantic import JsonValue

from ml_switcheroo.enums import LiveRuntimeValue
from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  FrameworkSnapshot,
  ImportConfig,
  InitMode,
  SnapshotBackedAdapter,
  StandardMap,
  StructuralTraits,
  load_snapshot_for_adapter,
  register_framework,
)
from ml_switcheroo.frameworks.keras_io import KerasIOMixin
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.semantics.schema import PluginTraits

try:
  import importlib

  import keras as _keras_mod

  for _submod in ("activations", "layers", "losses", "ops", "optimizers", "random"):
    importlib.import_module(f"keras.{_submod}")

  keras: ModuleType | None = _keras_mod
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import keras modules: %s", exc)
  keras = None


@register_framework("keras")
class KerasAdapter(KerasIOMixin):
  """Adapter for Keras v3 (Multi-backend).

  Provides definitions for Keras Core Ops, Layers, and Models.

  Attributes:
      display_name: The display name (`str`).
      inherits_from: The inherits from (`str | None`).
      ui_priority: The ui priority (`int`).
  """

  display_name: str = "Keras"
  inherits_from: str | None = None
  ui_priority: int = 25

  def __init__(self) -> None:
    """Initialize the adapter.

    Detects if Keras is installed. If not, attempts to load a static snapshot
    for Ghost Mode operation. Logs at DEBUG level if missing to avoid CLI noise.

    Returns:
        None

    """
    self._snapshot = SnapshotBackedAdapter(
      "keras",
      is_live_available=keras is not None,
      loader=load_snapshot_for_adapter,
      missing_message="Keras not installed and no snapshot found. Adapter disabled.",
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return full runtime `DialectCapabilities` witness bundle for Keras.

    Returns:
        Frozen `DialectCapabilities` exposing Python, RNG, device, checkpoint, harness, and wiring witnesses.
    """
    return DialectCapabilities(
      python_imports=self,
      rng=self,
      device=self,
      serialization=self,
      checkpoint=self,
      harness=self,
      wiring=self,
      dialect_contract=self.dialect_contract,
    )

  @property
  def import_alias(self) -> tuple[str, str]:
    """Supply import alias.

    Returns:
        Tuple[str, str]: ("keras", "keras").

    """
    return "keras", "keras"

  @property
  def import_namespaces(self) -> dict[str, ImportConfig]:
    """Namespace mapping for import fixer.

    Returns:
        Dict[str, ImportConfig]: Configuration for import injection.

    """
    return {
      "keras.layers": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="layers"),
      "keras": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="keras"),
      "keras.ops": ImportConfig(tier=SemanticTier.ARRAY_API, recommended_alias="ops"),
      "numpy": ImportConfig(tier=SemanticTier.ARRAY_API, recommended_alias="np"),
    }

  @property
  def test_config(self) -> dict[str, str]:
    """Template for test code generation.

    Returns:
        Dict[str, str]: Test Harness values.

    """
    return {
      "import": "import keras\nfrom keras import ops",
      "convert_input": "keras.ops.convert_to_tensor({np_var})",
      "to_numpy": "keras.ops.convert_to_numpy({res_var})",
    }

  @property
  def harness_imports(self) -> list[str]:
    """Import for verification harness.

    Returns:
        List[str]: Empty list.

    """
    return []

  def get_harness_init_code(self) -> str:
    """Init code for verification harness.

    Returns:
        str: Empty string.

    """
    return ""

  def get_to_numpy_code(self) -> str:
    """Return code to convert Keras tensors to NumPy.

    Returns:
        str: Conversion logic checking for `NumPy` property.

    """
    return "try:\n  return obj.numpy()\nexcept AttributeError:\n  pass"

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """Supported semantic tiers.

    Returns:
        List[SemanticTier]: [ARRAY_API, NEURAL, EXTRAS].

    """
    return [SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.EXTRAS]

  @property
  def declared_magic_args(self) -> list[str]:
    """List of framework-specific magic arguments.

    Returns:
        List[str]: Empty list as Keras handles state implicitly.

    """
    return []

  @property
  def structural_traits(self) -> StructuralTraits:
    """Structural transformation rules.

    Returns:
        StructuralTraits: Configuration object.

    """
    return StructuralTraits(
      module_base="keras.Layer",
      tensor_type="keras.KerasTensor",
      forward_method="call",
      requires_super_init=True,
      init_method_name="__init__",
      inject_magic_args=[],
      auto_strip_magic_args=True,
      model_base_override=("keras.Layer", "keras.Model"),
      default_imports=["import keras", "import tensorflow as tf"],
      layer_namespace_prefix="keras.layers",
      functional_namespace_prefix="keras.ops",
      sharding_style="distribution_layout",
      rng_seed_function=("keras", "utils", "set_random_seed"),
      lifecycle_strip_methods=[],
      impurity_methods=["fit", "compile"],
      zero_runtime_package="zero_keras",
      zero_module_aliases={
        "keras": "zero_keras",
        "keras.layers": "zero_keras.layers",
        "keras.ops": "zero_keras.ops",
        "keras.models": "zero_keras.models",
        "keras.losses": "zero_keras.losses",
        "keras.optimizers": "zero_keras.optimizers",
        "keras.random": "zero_keras.random",
      },
      autodiff_strategy="gradient_tape",
      shape_assertion_template="assert tuple({var}.shape) == {shape}",
    )

  @property
  def plugin_traits(self) -> PluginTraits:
    """Plugin behavior flags.

    Returns:
        PluginTraits: Object defining capabilities.

    """
    return PluginTraits(
      has_numpy_compatible_arrays=True,
      requires_explicit_rng=False,
      requires_functional_state=False,
      requires_functional_control_flow=False,
    )

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Static mappings for Keras.

    Loaded dynamically from `frameworks/definitions/keras.json`.

    Returns:
        Dict[str, StandardMap]: Definitions.

    """
    defs = load_definitions("keras")
    if "ReLU" not in defs:
      defs["ReLU"] = StandardMap(api="keras.layers.ReLU")
    defs["Linear"] = StandardMap(
      api="keras.layers.Dense",
      args={"out_features": "units", "in_features": None},
    )
    defs.setdefault("zeros", StandardMap(api="keras.ops.zeros", args={}))
    defs.setdefault("ones", StandardMap(api="keras.ops.ones", args={}))
    defs.setdefault("full", StandardMap(api="keras.ops.full"))
    defs.setdefault("empty", StandardMap(api="keras.ops.empty"))
    defs.setdefault("relu", StandardMap(api="keras.ops.relu"))
    if "Conv2d" not in defs:
      defs["Conv2d"] = StandardMap(
        api="keras.layers.Conv2D",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    if "Conv1d" not in defs:
      defs["Conv1d"] = StandardMap(
        api="keras.layers.Conv1D",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    if "Conv3d" not in defs:
      defs["Conv3d"] = StandardMap(
        api="keras.layers.Conv3D",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    if "ConvTranspose2d" not in defs:
      defs["ConvTranspose2d"] = StandardMap(
        api="keras.layers.Conv2DTranspose",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    return defs

  @property
  def rng_seed_methods(self) -> list[str]:
    """Global seed methods.

    Returns:
        List[str]: Names like "set_random_seed".

    """
    return ["utils.set_random_seed"]

  def _collect_ghost(self, category: SemanticTier) -> list[GhostRef]:
    """Load from snapshot data.

    Args:
        category (SemanticTier): Category to retrieve.

    Returns:
        List[GhostRef]: Hydrated references.

    """
    return SnapshotBackedAdapter.collect_ghost_from(self._snapshot_data, category)

  def _scan_module(
    self,
    module: ModuleType | None,
    prefix: str = "",
    kind: str = "function",
    block_list: set[str] | None = None,
  ) -> list[GhostRef]:
    """Scan a Keras submodule for GhostRef definitions.

    Args:
        module: Keras submodule to inspect.
        prefix: API path prefix.
        kind: Definition kind ('class' or 'function').
        block_list: Symbol names to exclude.

    Returns:
        List of discovered GhostRef objects.
    """
    if module is None:
      return []
    excluded = block_list if block_list is not None else set()
    try:
      members = inspect.getmembers(module)
    except (TypeError, ValueError, RuntimeError):
      return []
    refs: list[GhostRef] = []
    for name, member in members:
      if name.startswith("_") or name in excluded:
        continue
      if kind == "class" and isinstance(member, type):
        refs.append(GhostRef(name=name, api_path=f"{prefix}.{name}" if prefix else name, kind="class"))
      elif kind != "class" and callable(member) and not isinstance(member, type):
        refs.append(GhostRef(name=name, api_path=f"{prefix}.{name}" if prefix else name, kind=kind))
    return refs

  def _collect_live(self, category: SemanticTier) -> list[GhostRef]:
    """Scan live modules.

    Args:
        category (SemanticTier): Category to scan.

    Returns:
        List[GhostRef]: Found items.

    """
    results: list[GhostRef] = []
    if category == SemanticTier.LOSS:
      results.extend(
        self._scan_module(
          keras.losses if keras is not None else None,
          "keras.losses",
          kind="class",
          block_list={"Loss", "Container"},
        )
      )
    elif category == SemanticTier.OPTIMIZER:
      results.extend(
        self._scan_module(
          keras.optimizers if keras is not None else None,
          "keras.optimizers",
          kind="class",
          block_list={"Optimizer", "TFOptimizer"},
        )
      )
    elif category == SemanticTier.ACTIVATION:
      results.extend(
        self._scan_module(
          keras.activations if keras is not None else None,
          "keras.activations",
          kind="function",
        )
      )
    elif category == SemanticTier.LAYER:
      results.extend(
        self._scan_module(
          keras.layers if keras is not None else None,
          "keras.layers",
          kind="class",
          block_list={"Layer"},
        )
      )
    return results

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input data to Keras Tensor.

    Args:
        data: Input data.

    Returns:
        Keras Tensor or original data.

    """
    try:
      import keras

      res: LiveRuntimeValue = keras.ops.convert_to_tensor(data)
      return res
    except (ImportError, AttributeError):
      return data

  def get_device_syntax(self, device_type: str, device_index: str | None = None) -> str:
    """Syntax for device scoping.

    Args:
        device_type (str): 'cuda', 'cpu'.
        device_index (Optional[str]): Index.

    Returns:
        str: Generated code.

    """
    d_type = "gpu" if "cuda" in device_type.lower() else "cpu"
    return f"keras.name_scope('{d_type}')"

  def get_device_check_syntax(self) -> str:
    """Syntax for checking GPU availability.

    Returns:
        str: Logic expression.

    """
    return "len(keras.config.list_logical_devices('GPU')) > 0"

  def get_rng_split_syntax(self, rng_var: str, key_var: str) -> str:
    """Kera handles RNG state internally.

    Args:
        rng_var (str): The name of the input random generator/state variable.
        key_var (str): The variable name to bind the split keys to.

    Returns:
        str: Syntax to pass or execute, which is "pass" here since it is handled internally.

    """
    return "pass"

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """Apply configuration wiring.

    Args:
        snapshot (Dict[str, Dict[str, JsonValue]]): The snapshot configuration data to apply.

    Returns:
        None

    """

  def get_doc_url(self, api_name: str) -> str | None:
    """Provide a search URL for Keras documentation as direct API mapping is non-trivial.

    Args:
        api_name (str): API path.

    Returns:
        Optional[str]: URL.

    """
    return f"https://keras.io/search.html?q={api_name}"

  def get_tiered_examples(self) -> dict[str, str]:
    """Return example snippets for each semantic tier.

    Returns:
        Dict[str, str]: Example snippets categorized by semantic tier.

    """
    from ml_switcheroo.frameworks.keras_examples import get_keras_tiered_examples

    return get_keras_tiered_examples()


__all__ = ["InitMode", "KerasAdapter", "keras"]
