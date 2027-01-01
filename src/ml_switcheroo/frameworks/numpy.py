"""NumPy Framework Adapter.

This module provides the implementation definitions for the NumPy API.
It maps abstract operations for Math and Extras to ``numpy.*`` functions
and defines type mappings for data-driven casting logic.

Capabilities:
1.  **Math**: `np.abs`, `np.mean`.
2.  **IO**: `np.save`, `np.load` for persistence.
3.  **Weight Migration**: Handling dict-based `.npz` archives via `get_weight_*` hooks.
"""

import logging
import textwrap
import typing
from types import ModuleType

from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue

from ml_switcheroo.enums import (
  ArrayInterfaceProtocol,
  DetachableProtocol,
  LiveRuntimeValue,
  NumpyConvertibleProtocol,
)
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
  NUMPY_DIALECT_CONTRACT,
  ExecutableDialectContract,
)
from ml_switcheroo.frameworks.loader import load_definitions


def _is_detachable(obj: LiveRuntimeValue) -> typing.TypeGuard[DetachableProtocol]:
  """Check if `obj` exposes `detach`.

  Args:
      obj: Candidate tensor object.

  Returns:
      True if `detach` is available.
  """
  if obj is None or isinstance(obj, (list, tuple, dict, str, bytes, int, float, bool)):
    return False
  return isinstance(obj, DetachableProtocol)


def _is_numpy_convertible(obj: LiveRuntimeValue) -> typing.TypeGuard[NumpyConvertibleProtocol]:
  """Check if `obj` exposes `numpy`.

  Args:
      obj: Candidate tensor object.

  Returns:
      True if `numpy` is available.
  """
  if obj is None or isinstance(obj, (list, tuple, dict, str, bytes, int, float, bool)):
    return False
  return isinstance(obj, NumpyConvertibleProtocol)


try:
  import numpy as _np

  np: ModuleType | None = _np
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import numpy: %s", exc)
  np = None


@register_framework("numpy")
class NumpyAdapter:
  """Adapter for generic NumPy.

  Provides support for:
  1.  **Math Tiers**: Basic array operations (abs, mean, sum).
  2.  **Type Mapping**: Abstract Dtypes to ``numpy.float32``, etc.
  3.  **IO**: Save/Load operations.

  Attributes:
      display_name: The display name (`str`).
      inherits_from: The inherits from (`str | None`).
      ui_priority: The ui priority (`int`).
  """

  display_name: str = "numpy"
  inherits_from: str | None = None
  ui_priority: int = 20

  def __init__(self) -> None:
    """Initialize NumPy adapter with typed ``FrameworkSnapshot`` storage."""
    self._snapshot = SnapshotBackedAdapter(
      "numpy",
      is_live_available=np is not None,
      loader=load_snapshot_for_adapter,
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  def dialect_contract(self) -> ExecutableDialectContract:
    """Return the NumPy `FrontendDialectContract` (`SpatialLayout.NCHW`, `StateParadigm.PURE_PYTREE`).

    Returns:
        `NUMPY_DIALECT_CONTRACT`.
    """
    return NUMPY_DIALECT_CONTRACT

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return full runtime `DialectCapabilities` witness bundle for NumPy.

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
    """Return import tuple.

    Returns:
        Tuple[str, str]: ("numpy", "np").

    """
    return "numpy", "np"

  @property
  def import_namespaces(self) -> dict[str, dict[str, str] | ImportConfig]:
    """Remaps imports to 'np' alias.

    Returns:
        Dict[str, ImportConfig]: Mappings.

    """
    return {"numpy": ImportConfig(tier=SemanticTier.ARRAY_API, recommended_alias="np")}

  @property
  def test_config(self) -> dict[str, str]:
    """Test templates for NumPy.

    Returns:
        Dict[str, str]: Templates.

    """
    return {"import": "import numpy as np", "convert_input": "{np_var}", "to_numpy": "{res_var}"}

  @property
  def harness_imports(self) -> list[str]:
    """Imports for harness.

    Returns:
        List[str]: Empty.

    """
    return []

  def get_harness_init_code(self) -> str:
    """Init code.

    Returns:
        str: Empty.

    """
    return ""

  def get_to_numpy_code(self) -> str:
    """Return identity code for NumPy arrays.

    Returns:
        str: Code string.

    """
    return "if isinstance(obj, np.ndarray): return obj"

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """The NumPy framework supports Arrays (Math) and Extras (IO).

    It does NOT support Neural layers structurally.

    Returns:
        List[SemanticTier]: Supported tiers.

    """
    return [SemanticTier.ARRAY_API, SemanticTier.EXTRAS]

  @property
  def declared_magic_args(self) -> list[str]:
    """Return list of magic args.

    Returns:
        List[str]: Empty.

    """
    return []

  @property
  def structural_traits(self) -> StructuralTraits:
    """Return default structural traits (no class rewriting).

    Returns:
        StructuralTraits: Traits.

    """
    return StructuralTraits(tensor_type="np.ndarray", auto_strip_magic_args=True)

  @property
  def plugin_traits(self) -> PluginTraits:
    """Plugin capabilities.

    Returns:
        PluginTraits: Capabilities.

    """
    return PluginTraits(
      has_numpy_compatible_arrays=True,
      requires_explicit_rng=False,
      requires_functional_state=False,
      requires_functional_control_flow=False,
    )

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Static definitions for NumPy mappings.

    Loaded dynamically from `frameworks/definitions/numpy.json` with core Array API parity defaults.

    Returns:
        Dict[str, StandardMap]: Definitions.

    """
    defs = load_definitions("numpy")
    core_np_ops: dict[str, str] = {
      "zeros": "numpy.zeros",
      "ones": "numpy.ones",
      "full": "numpy.full",
      "empty": "numpy.empty",
      "abs": "numpy.abs",
      "add": "numpy.add",
      "sub": "numpy.subtract",
      "subtract": "numpy.subtract",
      "mul": "numpy.multiply",
      "multiply": "numpy.multiply",
      "div": "numpy.divide",
      "divide": "numpy.divide",
      "matmul": "numpy.matmul",
      "dot": "numpy.dot",
      "sum": "numpy.sum",
      "mean": "numpy.mean",
      "exp": "numpy.exp",
      "log": "numpy.log",
      "sin": "numpy.sin",
      "cos": "numpy.cos",
      "maximum": "numpy.maximum",
      "minimum": "numpy.minimum",
      "flatten_range": "numpy.reshape",
      "flatten_full": "numpy.ravel",
    }
    for op_key, api_path in core_np_ops.items():
      defs.setdefault(op_key, StandardMap(api=api_path))
    defs.setdefault("flatten", StandardMap(api="numpy.ravel", requires_plugin="flatten_range"))
    defs.setdefault("Save", StandardMap(api="numpy.save", requires_plugin="io_handler"))
    defs.setdefault("save", StandardMap(api="numpy.save", requires_plugin="io_handler"))
    defs.setdefault("load", StandardMap(api="numpy.load", requires_plugin="io_handler"))
    defs.setdefault("relu", StandardMap(api="numpy.maximum", macro_template="np.maximum(0, {input})"))
    return defs

  @property
  def rng_seed_methods(self) -> list[str]:
    """Return seed methods.

    Returns:
        List[str]: Methods list.

    """
    return ["seed"]

  def get_device_syntax(self, device_type: str, device_index: str | None = None) -> str:
    """Return CPU syntax ignoring device requests (NumPy is CPU-only).

    Args:
        device_type: Device.
        device_index: Index.

    Returns:
        str: "'cpu'".

    """
    return "'cpu'"

  def get_device_check_syntax(self) -> str:
    """Return False because NumPy does not support GPUs.

    Returns:
        str: "False".

    """
    return "False"

  def get_rng_split_syntax(self, rng_var: str, key_var: str) -> str:
    """No-op for NumPy.

    Args:
        rng_var: RNG variable.
        key_var: Key variable.

    Returns:
        str: "pass".

    """
    return "pass"

  def get_serialization_imports(self) -> list[str]:
    """Return imports for IO.

    Returns:
        List[str]: Imports.

    """
    return ["import numpy as np"]

  def get_serialization_syntax(self, op: str, file_arg: str, object_arg: str | None = None) -> str:
    """Return np.save/load syntax.

    Args:
        op: 'save' or 'load'.
        file_arg: Path.
        object_arg: Obj.

    Returns:
        str: Code.

    """
    if op == "save" and object_arg:
      return f"np.save(file={file_arg}, arr={object_arg})"
    if op == "load":
      return f"np.load(file={file_arg})"
    return ""

  def get_weight_conversion_imports(self) -> list[str]:
    """Return imports required for weight conversion.

    Returns:
        List[str]: Import statements.

    """
    return ["import numpy as np"]

  def get_weight_load_code(self, path_var: str) -> str:
    """Load .npz files into a dictionary.

    Args:
        path_var: Variable name or path to the file.

    Returns:
        str: Code string to perform weight load.

    """
    return textwrap.dedent(
      f"""
            loaded = np.load({path_var}, allow_pickle=True)
            # If NpzFile wrapper, convert to dict
            if isinstance(loaded, np.lib.npyio.NpzFile):
                raw_state = {{k: loaded[k] for k in loaded.files}}
            elif isinstance(loaded.item(), dict):
                # Handle 0-d array wrapping a dict (common in np.save)
                raw_state = loaded.item()
            else:
                raw_state = {{'data': loaded}}
            """
    )

  def get_tensor_to_numpy_expr(self, tensor_var: str) -> str:
    """Return expression to convert tensor to numpy.

    Args:
        tensor_var: Variable name of the tensor.

    Returns:
        str: Expression string.

    """
    return f"{tensor_var}"

  def get_weight_save_code(self, state_var: str, path_var: str) -> str:
    """Save dictionary to compressed .npz.

    Args:
        state_var: Variable name of the state dict.
        path_var: Variable name of the output path.

    Returns:
        str: Code string to save the dictionary.

    """
    return f"np.savez_compressed({path_var}, **{state_var})"

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """No dynamic wiring needed for NumPy.

    Args:
        snapshot: Snapshot dictionary containing state.

    """

  def get_doc_url(self, api_name: str) -> str | None:
    """Generate NumPy documentation URL.

    Args:
        api_name: API Path.

    Returns:
        Optional[str]: URL.

    """
    return f"https://numpy.org/doc/stable/reference/generated/{api_name}.html"

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Attempt to convert input data to a NumPy array.

    Args:
        data: Input.

    Returns:
        NumPy array or original.

    """
    if isinstance(data, (list, tuple)):
      return [self.convert(x) for x in data] if isinstance(data, list) else tuple(self.convert(x) for x in data)
    if isinstance(data, dict):
      return {k: self.convert(v) for k, v in data.items()}
    if type(data).__name__ == "ndarray":
      return data
    if _is_detachable(data):
      try:
        res_det: LiveRuntimeValue = data.detach().cpu().numpy()
        return res_det
      except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("detach().cpu().numpy() failed: %s", exc)
    if _is_numpy_convertible(data):
      try:
        res_np: LiveRuntimeValue = data.numpy()
        return res_np
      except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).debug(".numpy() failed: %s", exc)
    if isinstance(data, ArrayInterfaceProtocol) and np is not None:
      try:
        res_arr: LiveRuntimeValue = np.array(data)
        return res_arr
      except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("np.array(data) failed: %s", exc)
    return data

  def get_tiered_examples(self) -> dict[str, str]:
    """Return NumPy idiomatic examples.

    Returns:
        Dict[str, str]: Examples.

    """
    return {
      "tier1_math": """import numpy as np

def linear_algebra_ops(a, b):
    # Tier 1: Standard Numeric Computing
    # Matrix Multiplication
    dot = np.matmul(a, b)

    # Element-wise operations
    diff = np.abs(a - b)

    # Aggregation
    norm = np.linalg.norm(diff)
    return dot, norm
""",
      "tier2_neural": """import numpy as np

# Tier 2: Neural Networks (Out of Scope for NumPy)
# NumPy does not offer a built-in neural layer API.
# While possible to write one from scratch, it is not
# supported by the ml-switcheroo transpiler out-of-the-box.
""",
      "tier3_extras": """import numpy as np

def serialize_data(arr, filename):
    # Tier 3: IO Persistence
    # Use standard binary format (.npy)
    np.save(file=filename, arr=arr)

    # Reload
    loaded = np.load(file=filename)
    return loaded
""",
    }
