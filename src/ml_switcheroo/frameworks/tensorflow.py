"""TensorFlow Framework Adapter.

This module implements the adapter for TensorFlow (Core & Keras), providing
mappings for math operations, neural layers, and IO. It serves as the bridge
between abstract operations and ``tf.*`` or ``tf.keras.*`` APIs.

It supports:
1.  **Live Inspection**: Scanning installed TensorFlow modules for new operations.
2.  **Ghost Mode**: Loading API signatures from JSON snapshots when TF is not installed.
3.  **Semantic Definitions**: Static mappings for standard Math, NN, and Optimization ops.
4.  **Weight Migration**: Loading checkpoints via ``tf.train.load_checkpoint``.
"""

import logging
import textwrap
from types import ModuleType

from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue

from ml_switcheroo.enums import LiveRuntimeValue
from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  FrameworkSnapshot,
  ImportConfig,
  InitMode,
  PluginTraits,
  SnapshotBackedAdapter,
  StandardMap,
  StructuralTraits,
  load_snapshot_for_adapter,
  register_framework,
)
from ml_switcheroo.frameworks.dialect_contracts import (
  TENSORFLOW_DIALECT_CONTRACT,
  ExecutableDialectContract,
)
from ml_switcheroo.frameworks.loader import load_definitions

try:
  import tensorflow as _tf_mod

  tf: ModuleType | None = _tf_mod
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import tensorflow: %s", exc)
  tf = None


@register_framework("tensorflow")
class TensorFlowAdapter:
  """Adapter for TensorFlow (Core & Keras).

  Handles the specific idioms of TensorFlow 2.x, including:
  -   mapping ``torch.nn.Module`` to ``keras.Layer``.
  -   mapping ``torch.*`` math to ``tf.math.*``.
  -   mapping IO operations to ``tf.io.*``.

  Attributes:
      display_name: The display name (`str`).
      inherits_from: The inherits from (`str | None`).
      ui_priority: The ui priority (`int`).
  """

  display_name: str = "TensorFlow"
  inherits_from: str | None = None
  ui_priority: int = 30

  def __init__(self) -> None:
    """Initialize the adapter.

    Detects if TensorFlow is installed to determine the initialization mode:
    -   **LIVE**: If ``tensorflow`` is importable, introspection runs on live objects.
    -   **GHOST**: If missing, it attempts to load a ``tensorflow_v*.json`` snapshot
        to allow basic translation without dependencies.
    """
    self._snapshot = SnapshotBackedAdapter(
      "tensorflow",
      is_live_available=tf is not None,
      loader=load_snapshot_for_adapter,
      missing_message="TensorFlow not installed and no snapshot found.",
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  def dialect_contract(self) -> ExecutableDialectContract:
    """Return the TensorFlow `FrontendDialectContract` (`SpatialLayout.NHWC`, `StateParadigm.STATEFUL_OOP`).

    Returns:
        `TENSORFLOW_DIALECT_CONTRACT`.
    """
    return TENSORFLOW_DIALECT_CONTRACT

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return full runtime `DialectCapabilities` witness bundle for TensorFlow.

    Returns:
        Frozen `DialectCapabilities` exposing Python, RNG, device, checkpoint, harness, wiring, and dialect contract.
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
    """Return the primary import statement configuration.

    Returns:
        Tuple[str, str]: The module name and its standard alias (e.g. ``('tensorflow', 'tf')``).

    """
    return "tensorflow", "tf"

  @property
  def import_namespaces(self) -> dict[str, dict[str, str] | ImportConfig]:
    """Define the semantic roles of TensorFlow namespaces.

    This config guides the ``ImportFixer`` in resolving source imports
    to target imports based on their Semantic Tier.

    Returns:
        Dict[str, ImportConfig]: Mapping of namespace strings to configuration objects.

    """
    return {
      "tensorflow": ImportConfig(tier=SemanticTier.ARRAY_API, recommended_alias="tf"),
      "tensorflow.keras.layers": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="layers"),
      "tensorflow.data": ImportConfig(tier=SemanticTier.EXTRAS, recommended_alias="tf_data"),
    }

  @property
  def test_config(self) -> dict[str, str]:
    """Return templates for generating physical verification tests.

    These templates are used by ``gen-tests`` to create executable Python files
    that verify semantic correctness.

    Returns:
        Dict[str, str]: Templates for imports and data conversion.

    """
    return {
      "import": "import tensorflow as tf",
      "convert_input": "tf.convert_to_tensor({np_var})",
      "to_numpy": "{res_var}.numpy()",
    }

  @property
  def harness_imports(self) -> list[str]:
    """Return extra imports required for the verification harness.

    TensorFlow requires no special initialization imports beyond the standard test config.

    Returns:
        List[str]: Empty list.

    """
    return []

  def get_harness_init_code(self) -> str:
    """Return initialization logic for the verification harness.

    TensorFlow handles state implicitly, so no RNG setup code is needed.

    Returns:
        str: Empty string.

    """
    return ""

  def get_to_numpy_code(self) -> str:
    """Return code to convert TF tensors to NumPy.

    Returns:
        str: Code string using safe attribute check.

    """
    return "try:\n  return obj.numpy()\nexcept AttributeError:\n  pass"

  @property
  def declared_magic_args(self) -> list[str]:
    """Return list of framework-specific 'magic' arguments to be stripped from other frameworks.

    TensorFlow generally uses explicit arguments or class attributes, not injected magic args.

    Returns:
        List[str]: Empty list.

    """
    return []

  @property
  def structural_traits(self) -> StructuralTraits:
    """Return structural transformation rules for TensorFlow/Keras.

    Defines how classes should be rewritten (e.g. inheriting from ``keras.Layer``),
    what the forward method is named (``call``), and initialization requirements.

    Returns:
        StructuralTraits: The configuration object.

    """
    return StructuralTraits(
      module_base="tf.keras.layers.Layer",
      tensor_type="tf.Tensor",
      forward_method="call",
      requires_super_init=True,
      auto_strip_magic_args=True,
      model_base_override=("tf.keras.layers.Layer", "tf.keras.Model"),
      default_imports=["import tensorflow as tf"],
      layer_namespace_prefix="tf.keras.layers",
      functional_namespace_prefix="tf",
      sharding_style="distribution_layout",
      rng_seed_function=("keras", "utils", "set_random_seed"),
      zero_runtime_package="zero_tensorflow",
      zero_module_aliases={
        "tensorflow": "zero_tensorflow",
        "tensorflow.keras": "zero_keras",
        "tensorflow.keras.layers": "zero_keras.layers",
        "tensorflow.nn": "zero_tensorflow.nn",
        "tensorflow.math": "zero_tensorflow.math",
        "tensorflow.linalg": "zero_tensorflow.linalg",
      },
      autodiff_strategy="gradient_tape",
      shape_assertion_template="assert tuple({var}.shape) == {shape}",
    )

  @property
  def plugin_traits(self) -> PluginTraits:
    """Return capability flags for the TensorFlow ecosystem.

    Indicates support for NumPy-compatible methods (allowing ``.astype`` via ops)
    but lack of functional state requirements.

    Returns:
        PluginTraits: The capability flags.

    """
    return PluginTraits(
      has_numpy_compatible_arrays=True,
      requires_explicit_rng=False,
      requires_functional_state=False,
      requires_functional_control_flow=False,
    )

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """Return the Semantic Tiers supported by this adapter.

    Returns:
        List[SemanticTier]: Array API, Neural, and Extras.

    """
    return [SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.EXTRAS]

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Return the static dictionary of Operation Mappings.

    Loaded dynamically from `frameworks/definitions/tensorflow.json`.

    Returns:
        Dict[str, StandardMap]: The mapping dictionary.

    """
    defs = load_definitions("tensorflow")
    if "Linear" not in defs or defs["Linear"].api in ("tf.keras.layers.Dense", "tensorflow.keras.layers.Dense"):
      defs["Linear"] = StandardMap(
        api="tf.keras.layers.Dense",
        args={"out_features": "units", "in_features": None},
      )
    defs.setdefault("ReLU", StandardMap(api="tf.keras.layers.ReLU"))
    defs.setdefault("abs", StandardMap(api="tf.abs"))
    defs.setdefault("add", StandardMap(api="tf.add"))
    defs.setdefault("sub", StandardMap(api="tf.subtract"))
    defs.setdefault("mul", StandardMap(api="tf.multiply"))
    defs.setdefault("div", StandardMap(api="tf.divide"))
    defs.setdefault("matmul", StandardMap(api="tf.linalg.matmul"))
    defs.setdefault("dot", StandardMap(api="tf.linalg.matmul"))
    defs.setdefault("Save", StandardMap(api="", requires_plugin="io_handler"))
    defs.setdefault("save", StandardMap(api="", requires_plugin="io_handler"))
    defs.setdefault("load", StandardMap(api="", requires_plugin="io_handler"))
    defs.setdefault("mean", StandardMap(api="tf.reduce_mean", args={"dim": "axis", "keepdim": "keepdims"}))
    defs.setdefault("sum", StandardMap(api="tf.reduce_sum", args={"dim": "axis", "keepdim": "keepdims"}))
    defs.setdefault("zeros", StandardMap(api="tf.zeros"))
    defs.setdefault("ones", StandardMap(api="tf.ones"))
    defs.setdefault("relu", StandardMap(api="tf.nn.relu"))
    defs.setdefault("matmul", StandardMap(api="tf.linalg.matmul"))
    defs.setdefault("dot", StandardMap(api="tf.linalg.matmul"))
    defs.setdefault("Save", StandardMap(api="", requires_plugin="io_handler"))
    defs.setdefault("save", StandardMap(api="", requires_plugin="io_handler"))
    defs.setdefault("load", StandardMap(api="", requires_plugin="io_handler"))
    if "Conv2d" not in defs:
      defs["Conv2d"] = StandardMap(
        api="tf.keras.layers.Conv2D",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    if "Conv1d" not in defs:
      defs["Conv1d"] = StandardMap(
        api="tf.keras.layers.Conv1D",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    if "Conv3d" not in defs:
      defs["Conv3d"] = StandardMap(
        api="tf.keras.layers.Conv3D",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    if "ConvTranspose2d" not in defs:
      defs["ConvTranspose2d"] = StandardMap(
        api="tf.keras.layers.Conv2DTranspose",
        args={"out_channels": "filters", "kernel_size": "kernel_size", "in_channels": None},
      )
    return defs

  @property
  def rng_seed_methods(self) -> list[str]:
    """Return list of methods used to set global random seeds.

    Used by the PurityScanner to detect side-effects.

    Returns:
        List[str]: Method names (e.g. ``set_seed``).


    """
    return ["set_seed", "random.set_seed"]

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """Apply manual wiring patches to the generated snapshot.

    Updates `tensorflow.` API prefixes to `tf.` to match standard aliases.

    Args:
        snapshot (Dict[str, Dict[str, JsonValue]]): The snapshot dictionary to modify in-place.

    """
    if "mappings" not in snapshot:
      return
    for entry in snapshot["mappings"].values():
      if not isinstance(entry, dict) or "api" not in entry:
        continue
      api = entry["api"]
      if isinstance(api, str) and api.startswith("tensorflow."):
        new_api = "tf." + api[11:]
        entry["api"] = new_api

  def get_tiered_examples(self) -> dict[str, str]:
    """Return example snippets for each semantic tier.

    Returns:
        Dict[str, str]: Mapping of tier identifiers to TensorFlow example code snippets.
    """
    from ml_switcheroo.frameworks.tensorflow_examples import get_tf_tiered_examples

    return get_tf_tiered_examples()

  def get_device_syntax(self, device_type: str, device_index: str | None = None) -> str:
    """Generate Python code for defining a device context in TensorFlow.

    Example: ``tf.device('GPU:0')``

    Args:
        device_type (str): The device type string (e.g. 'cuda', 'cpu').
        device_index (Optional[str]): The device index.

    Returns:
        str: Arguments for ``tf.device(...)``.

    """
    clean_type = device_type.strip("'\"").lower()
    tf_type = "CPU"
    if clean_type in ("cuda", "gpu", "mps"):
      tf_type = "GPU"
    idx_str = "0"
    if device_index:
      if device_index.isdigit():
        idx_str = device_index
      else:
        return f"tf.device(f'{tf_type}:{{str({device_index})}}')"
    return f"tf.device('{tf_type}:{idx_str}')"

  def get_device_check_syntax(self) -> str:
    """Return Python code to check for GPU availability.

    Returns:
        str: ``len(tf.config.list_physical_devices('GPU')) > 0``


    """
    return "len(tf.config.list_physical_devices('GPU')) > 0"

  def get_rng_split_syntax(self, rng_var: str, key_var: str) -> str:
    """Return syntax for splitting RNG state.

    Since TF uses internal state, this returns 'pass' (no-op).

    Args:
        rng_var (str): Variable name for current RNG.
        key_var (str): Variable name for new key.

    Returns:
        str: "pass"

    """
    return "pass"

  def get_serialization_imports(self) -> list[str]:
    """Return imports required for IO operations.

    Returns:
        List[str]: ``['import tensorflow as tf']``

    """
    return ["import tensorflow as tf"]

  def get_serialization_syntax(self, op: str, file_arg: str, object_arg: str | None = None) -> str:
    """Generate code for saving or loading artifacts.

    Args:
        op (str): Operation type ('save' or 'load').
        file_arg (str): Path to file.
        object_arg (Optional[str]): Object to save.

    Returns:
        str: Generated code (e.g. ``tf.io.write_file``).

    """
    if op == "save" and object_arg:
      return f"tf.io.write_file({file_arg}, {object_arg})"
    if op == "load":
      return f"tf.io.read_file({file_arg})"
    return ""

  def get_weight_conversion_imports(self) -> list[str]:
    """Return imports required for the generated weight migration script.

    Returns:
        List[str]: List of import statements.

    """
    return ["import tensorflow as tf", "import numpy as np"]

  def get_weight_load_code(self, path_var: str) -> str:
    """Return Python code to load a TF checkpoint into a raw state dictionary.

    Attempt to load variable map if available.

    Args:
        path_var: Variable name containing the file path string.

    Returns:
        Block of python code setting 'raw_state'.

    """
    return textwrap.dedent(
      f"""
            try:
                reader = tf.train.load_checkpoint({path_var})
                dtypes = reader.get_variable_to_dtype_map()
                raw_state = {{key: reader.get_tensor(key) for key in dtypes}}
            except Exception as e:
                print(f"Failed to load TF checkpoint: {{e}}")
                raw_state = {{}}
            """
    )

  def get_tensor_to_numpy_expr(self, tensor_var: str) -> str:
    """Return expression to convert tensor to NumPy.

    Args:
        tensor_var: Variable name of the tensor.


    Returns:
        Conversion expression string.

    """
    return f"np.asarray({tensor_var})"

  def get_weight_save_code(self, state_var: str, path_var: str) -> str:
    """Return Python code saving migrated weights as a portable ``.npz`` archive with TensorFlow instructions.

    TensorFlow ``tf.train.Checkpoint`` requires an instantiated model hierarchy,
    so standalone weight scripts persist a NumPy ``.npz`` dictionary archive at
    ``path_var`` alongside explicit model-assignment guidance.

    Args:
        state_var: Variable name holding the converted NumPy weight dictionary.
        path_var: Destination file path variable name.

    Returns:
        Executable Python snippet persisting ``state_var`` to ``path_var`` as ``.npz``.

    """
    return textwrap.dedent(
      f"""
            print("WARNING: Saving raw dictionary to TensorFlow checkpoint is not directly supported without model structure.")
            print("Persisting portable NumPy .npz archive so weights can be loaded into model.set_weights().")
            np.savez({path_var}, **{{str(k): np.asarray(v) for k, v in {state_var}.items()}})
            """
    )

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input data (NumPy/List) into TensorFlow Tensors.

    Used by the Fuzzer for validation.

    Args:
        data: Input data.

    Returns:
        ``tf.Tensor`` or original data if conversion fails.


    """
    try:
      import tensorflow as tf

      res: LiveRuntimeValue = tf.convert_to_tensor(data)
      return res
    except (ImportError, AttributeError, ValueError, TypeError, RuntimeError) as exc:
      logging.getLogger(__name__).debug("tf.convert_to_tensor failed: %s", exc)
      return data

  def get_doc_url(self, api_name: str) -> str | None:
    """Generate TensorFlow API documentation URL.

    Corrects internal `tensorflow` path to `tf` for doc references.

    Args:
        api_name (str): API Path.

    Returns:
        Optional[str]: URL.

    """
    path = api_name.replace("tensorflow.", "tf.").replace(".", "/")
    return f"https://www.tensorflow.org/api_docs/python/{path}"


__all__ = ["InitMode", "TensorFlowAdapter", "tf"]
