"""PyTorch Framework Adapter.

This module implements the `FrameworkAdapter` protocol for PyTorch.
It provides:

1.  **Import Abstraction**: Self-declared namespace mappings (e.g., `torch.nn` is `NEURAL`).
2.  **Semantic Definitions**: Mappings loaded from `definitions/torch.json` via helper.
3.  **Discovery**: Heuristics and logic for scanning the installed `torch` library.
4.  **IO & Device Support**: Wires up serialization and device allocation.
5.  **Weight Migration**: Implements logic to generate scripts for converting .pth checkpoints
    to/from NumPy format for interoperability.
"""

import inspect
import logging
import typing
from types import ModuleType

from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue

from ml_switcheroo.enums import LiveRuntimeValue
from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  FrameworkSnapshot,
  GhostRef,
  ImportConfig,
  PluginTraits,
  SnapshotBackedAdapter,
  StandardMap,
  StructuralTraits,
  load_snapshot_for_adapter,
  register_framework,
)
from ml_switcheroo.frameworks.base import (
  InitMode as InitMode,
)
from ml_switcheroo.frameworks.loader import load_definitions
from ml_switcheroo.frameworks.torch_io import TorchIOMixin

torch: ModuleType | None = None
nn: ModuleType | None = None
optim: ModuleType | None = None
try:
  import torch as _torch_module
  import torch.nn as _nn_module
  import torch.optim as _optim_module

  torch, nn, optim = _torch_module, _nn_module, _optim_module
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import torch modules: %s", exc)


_TORCH_ACTIVATION_CLASSES: frozenset[str] = frozenset(
  {
    "CELU",
    "ELU",
    "GELU",
    "GLU",
    "Hardshrink",
    "Hardsigmoid",
    "Hardswish",
    "Hardtanh",
    "LeakyReLU",
    "LogSigmoid",
    "LogSoftmax",
    "Mish",
    "MultiheadAttention",
    "PReLU",
    "RReLU",
    "ReLU",
    "ReLU6",
    "SELU",
    "SiLU",
    "Sigmoid",
    "Softmax",
    "Softmax2d",
    "Softmin",
    "Softplus",
    "Softshrink",
    "Softsign",
    "Tanh",
    "Tanhshrink",
    "Threshold",
  }
)


def _scan_torch_module_classes(
  mod: ModuleType | None,
  prefix: str,
  predicate: typing.Callable[[str], bool],
) -> list[GhostRef]:
  """Scan exported classes on ``mod`` satisfying ``predicate`` without reflection builtins.

  Args:
      mod: Imported ``torch.nn`` or ``torch.optim`` module (or ``None``).
      prefix: Qualified API path prefix.
      predicate: Filter predicate over class names.

  Returns:
      Sorted list of ``GhostRef`` class descriptors.
  """
  if mod is None:
    return []
  found: list[GhostRef] = []
  try:
    members = inspect.getmembers(mod)
  except (TypeError, ValueError, RuntimeError):
    return []
  for name, member in members:
    if name.startswith("_") or not isinstance(member, type):
      continue
    if predicate(name):
      found.append(GhostRef(name=name, api_path=f"{prefix}.{name}", kind="class"))
  return found


@register_framework("torch")
class TorchAdapter(TorchIOMixin):
  """Adapter for PyTorch (Meta).

  Handles Source and Target translation rules for PyTorch, including
  `torch.nn`, `torch.optim`, and `torch.func` (vmap/grad).

  Attributes:
      display_name: The display name (`str`).
      inherits_from: The inherits from (`str | None`).
      ui_priority: The ui priority (`int`).
  """

  display_name: str = "PyTorch"
  inherits_from: str | None = None
  ui_priority: int = 0

  def __init__(self) -> None:
    """Initialize the adapter.

    Detects if PyTorch is installed to switch between LIVE inspection
    and GHOST snapshot loading.
    """
    self._snapshot = SnapshotBackedAdapter(
      "torch",
      is_live_available=torch is not None,
      loader=load_snapshot_for_adapter,
      missing_message="PyTorch not installed and no snapshot found. Scanning unavailable.",
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return full runtime `DialectCapabilities` witness bundle for PyTorch.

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
    """Return the primary root import alias ('torch', 'torch').

    Returns:
        The module name and default alias.

    """
    return "torch", "torch"

  @property
  def import_namespaces(self) -> dict[str, ImportConfig]:
    """Define the semantic roles of PyTorch namespaces.

    Returns:
        Mapping of dot-path strings to configuration objects.

    """
    return {
      "torch": ImportConfig(tier=SemanticTier.ARRAY_API, recommended_alias="torch"),
      "torch.nn": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="nn"),
      "torch.nn.functional": ImportConfig(tier=SemanticTier.NEURAL_OPS, recommended_alias="F"),
      "torch.optim": ImportConfig(tier=SemanticTier.EXTRAS, recommended_alias="optim"),
      "torch.utils.data": ImportConfig(tier=SemanticTier.EXTRAS),
    }

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """Return the semantic tiers fully supported by this adapter.

    Returns:
        List of supported tiers.

    """
    return [SemanticTier.NEURAL, SemanticTier.ARRAY_API, SemanticTier.EXTRAS]

  @property
  def test_config(self) -> dict[str, str]:
    """Template used by `gen-tests` to create physical verification files.

    Returns:
        Dictionary of code templates.

    """
    return {
      "import": "import torch",
      "convert_input": "torch.tensor({np_var})",
      "to_numpy": "{res_var}.detach().cpu().numpy()",
    }

  @property
  def harness_imports(self) -> list[str]:
    """Import required for harness initialization.

    Returns:
        List of import statements.

    """
    return []

  def get_harness_init_code(self) -> str:
    """Return helper code for initializing the harness.

    Returns:
        Python source code string.

    """
    return ""

  def get_to_numpy_code(self) -> str:
    """Return code to convert Torch tensors to NumPy (detach/cpu check).

    Returns:
        Python statement string.

    """
    return "try:\n  return obj.detach().cpu().numpy()\nexcept AttributeError:\n  pass"

  @property
  def structural_traits(self) -> StructuralTraits:
    """Define how classes and functions are rewritten when targeting PyTorch.

    Returns:
        Configuration object for structural rewriting.

    """
    return StructuralTraits(
      module_base="torch.nn.Module",
      tensor_type="torch.Tensor",
      forward_method="forward",
      requires_super_init=True,
      auto_strip_magic_args=True,
      lifecycle_strip_methods=["to", "cpu", "cuda", "detach", "clone", "requires_grad_", "share_memory_"],
      lifecycle_warn_methods=["eval", "train"],
      module_base_short_prefix=("torch.nn.", "nn."),
      default_imports=["import torch", "import torch.nn as nn"],
      layer_namespace_prefix="nn",
      functional_namespace_prefix="torch",
      module_alias_strip=("torch.nn.", "nn."),
      functional_namespace_skip="functional",
      sharding_style="distribute_tensor",
      rng_seed_function=("torch", "manual_seed"),
      impurity_methods=["add_", "sub_", "mul_", "div_", "pow_", "zero_", "copy_", "fill_"],
      jit_static_args=[],
      implicit_method_roots=["torch.Tensor"],
      zero_runtime_package="zero_torch",
      zero_module_aliases={
        "torch": "zero_torch",
        "torch.nn": "zero_torch.nn",
        "torch.nn.functional": "zero_torch.nn.functional",
        "torch.optim": "zero_torch.optim",
        "torch.autograd": "zero_torch.autograd",
        "torch.fft": "zero_torch.fft",
        "torch.linalg": "zero_torch.linalg",
        "torch.special": "zero_torch.special",
      },
      autodiff_strategy="imperative_backward",
      shape_assertion_template="assert tuple({var}.shape) == {shape}",
      lazy_layer_dim_arg_map={
        "Linear": "in_features",
        "Conv1d": "in_channels",
        "Conv2d": "in_channels",
        "Conv3d": "in_channels",
      },
    )

  @property
  def plugin_traits(self) -> PluginTraits:
    """Capability flags. PyTorch uses imperative state and eager execution.

    Returns:
        Configuration object for plugin logic.

    """
    return PluginTraits(
      has_numpy_compatible_arrays=False,
      requires_explicit_rng=False,
      requires_functional_state=False,
      requires_functional_control_flow=False,
      sharding_wrapper_api="torch.distributed.fsdp.FSDP",
    )

  @property
  def rng_seed_methods(self) -> list[str]:
    """Global seed setting methods detected as impure side-effects.

    Returns:
        List of method names.

    """
    return ["manual_seed", "seed"]

  @property
  def declared_magic_args(self) -> list[str]:
    """Return list of framework-specific magic arguments.

    Torch emits no magic args; all state is implicit.

    Returns:
        Empty list.

    """
    return []

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Execute definitive mapping of Abstract Operations to PyTorch APIs.

    Loaded dynamically from `frameworks/definitions/torch.json`.

    Returns:
        Dictionary mapping operation abstract IDs to implementation details.

    """
    defs = load_definitions("torch")
    if "ReLU" not in defs:
      defs["ReLU"] = StandardMap(api="torch.nn.ReLU")
    # if "relu" not in defs:
    #   defs["relu"] = StandardMap(api="torch.relu")
    if "Linear" not in defs:
      defs["Linear"] = StandardMap(
        api="torch.nn.Linear", args={"in_features": "in_features", "out_features": "out_features"}
      )
    if "Conv2d" not in defs:
      defs["Conv2d"] = StandardMap(
        api="torch.nn.Conv2d",
        args={"in_channels": "in_channels", "out_channels": "out_channels", "kernel_size": "kernel_size"},
      )
    if "Conv1d" not in defs:
      defs["Conv1d"] = StandardMap(
        api="torch.nn.Conv1d",
        args={"in_channels": "in_channels", "out_channels": "out_channels", "kernel_size": "kernel_size"},
      )
    if "Conv3d" not in defs:
      defs["Conv3d"] = StandardMap(
        api="torch.nn.Conv3d",
        args={"in_channels": "in_channels", "out_channels": "out_channels", "kernel_size": "kernel_size"},
      )
    if "ConvTranspose2d" not in defs:
      defs["ConvTranspose2d"] = StandardMap(
        api="torch.nn.ConvTranspose2d",
        args={"in_channels": "in_channels", "out_channels": "out_channels", "kernel_size": "kernel_size"},
      )
    defs.setdefault("zeros", StandardMap(api="torch.zeros"))
    defs.setdefault("ones", StandardMap(api="torch.ones"))
    defs.setdefault("full", StandardMap(api="torch.full"))
    defs.setdefault("empty", StandardMap(api="torch.empty"))
    defs.setdefault("matmul", StandardMap(api="torch.matmul"))
    defs.setdefault("backward", StandardMap(api="torch.Tensor.backward"))
    return defs

  def get_device_syntax(self, device_type: str, device_index: str | None = None) -> str:
    """Generate code for device creation.

    Args:
        device_type: The device type string (e.g. 'cuda', 'cpu').
        device_index: The optional device index.

    Returns:
        Code string for device creation.

    """
    args = [str(device_type)]
    if device_index:
      args.append(str(device_index))
    arg_str = ", ".join(args)
    return f"torch.device({arg_str})"

  def get_device_check_syntax(self) -> str:
    """Return PyTorch syntax for checking CUDA availability.

    Returns:
        Python expression string.

    """
    return "torch.cuda.is_available()"

  def get_rng_split_syntax(self, rng_var: str, key_var: str) -> str:
    """Return syntax for splitting RNG state.

    PyTorch uses global state-based randomness, so explicit splitting is a no-op.

    Args:
        rng_var: Variable name holding random state.
        key_var: Variable name for the new key.

    Returns:
        'pass' string (No-op).

    """
    return "pass"

  def get_doc_url(self, api_name: str) -> str | None:
    """Return the official PyTorch documentation URL.

    Args:
        api_name: The fully qualified API name.

    Returns:
        URL string or None.

    """
    if "nn.init" in api_name:
      return f"https://pytorch.org/docs/stable/nn.init.html#{api_name}"
    return f"https://pytorch.org/docs/stable/generated/{api_name}.html"

  def get_tiered_examples(self) -> dict[str, str]:
    """Return example snippets for each semantic tier.

    Returns:
        Dict[str, str]: Mapping of tier identifiers to PyTorch example code snippets.
    """
    from ml_switcheroo.frameworks.torch_examples import get_torch_tiered_examples

    return get_torch_tiered_examples()

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input data (NumPy, lists) into PyTorch Tensors for verification runners.

    Args:
        data: Input data structure.

    Returns:
        Converted PyTorch Tensor or original data if conversion fails.

    """
    try:
      import numpy as np
      import torch
    except (ImportError, AttributeError) as exc:
      logging.getLogger(__name__).debug("Torch/NumPy import failed during convert: %s", exc)
      return data
    if isinstance(data, (np.ndarray, np.generic)):
      try:
        res_np: LiveRuntimeValue = torch.from_numpy(data)
        return res_np
      except (TypeError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("torch.from_numpy fallback to torch.tensor: %s", exc)
        res_fb: LiveRuntimeValue = torch.tensor(data)
        return res_fb
    if isinstance(data, (list, tuple)):
      try:
        res_seq: LiveRuntimeValue = torch.tensor(data)
        return res_seq
      except (TypeError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("torch.tensor conversion failed: %s", exc)
    return data

  def _collect_ghost(self, category: SemanticTier) -> list[GhostRef]:
    """Load definitions from JSON snapshot.

    Args:
        category: The standard category to filter by.

    Returns:
        List of hydrated GhostRef objects.
    """
    return SnapshotBackedAdapter.collect_ghost_from(self._snapshot_data, category)

  def _scan_losses(self) -> list[GhostRef]:
    """Scan live `torch.nn` loss classes when available.

    Returns:
        List of discovered loss `GhostRef` definitions.
    """
    return _scan_torch_module_classes(nn, "torch.nn", lambda name: name.endswith("Loss"))

  def _scan_optimizers(self) -> list[GhostRef]:
    """Scan live `torch.optim` optimizer classes when available.

    Returns:
        List of discovered optimizer `GhostRef` definitions.
    """
    return _scan_torch_module_classes(optim, "torch.optim", lambda name: name != "Optimizer")

  def _scan_activations(self) -> list[GhostRef]:
    """Scan live `torch.nn` activation classes when available.

    Returns:
        List of discovered activation `GhostRef` definitions.
    """
    return _scan_torch_module_classes(
      nn,
      "torch.nn",
      lambda name: name in _TORCH_ACTIVATION_CLASSES and name != "MultiheadAttention",
    )

  def _scan_layers(self) -> list[GhostRef]:
    """Scan live `torch.nn` layer classes when available.

    Returns:
        List of discovered layer `GhostRef` definitions.
    """
    return _scan_torch_module_classes(
      nn,
      "torch.nn",
      lambda name: not name.endswith("Loss") and name not in _TORCH_ACTIVATION_CLASSES and name != "Module",
    )

  def _collect_live(self, category: SemanticTier) -> list[GhostRef]:
    """Introspect live torch modules.

    Args:
        category: The standard category to filter by.

    Returns:
        List of discovered GhostRef objects.

    """
    results: list[GhostRef] = []
    if category == SemanticTier.LOSS:
      results.extend(self._scan_losses())
    elif category == SemanticTier.OPTIMIZER:
      results.extend(self._scan_optimizers())
    elif category == SemanticTier.ACTIVATION:
      results.extend(self._scan_activations())
    elif category == SemanticTier.LAYER:
      results.extend(self._scan_layers())
    return results

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """Apply manual patches to the standard mappings if necessary.

    Used to inject complex behaviors not captured by simple API scanning.

    Args:
        snapshot: The snapshot dictionary to update in-place.

    """
    snapshot.setdefault("mappings", {})
