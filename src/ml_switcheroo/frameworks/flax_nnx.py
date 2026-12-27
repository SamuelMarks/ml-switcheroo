"""Flax NNX Framework Adapter (Level 2).

Extends the JAX core adapter with Flax's Neural Network Extensions (nnx).

- Uses dynamic or snapshot mode discovery.
- Provides clear import alias for `from flax import nnx`.
- Defines the correct base class `flax.nnx.Module`.
- Wires important plugins and structural traits.
"""

import logging
import textwrap
from types import ModuleType

from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.enums import LiveRuntimeValue
from ml_switcheroo.frameworks.base import (
  DialectCapabilities,
  FrameworkSnapshot,
  GhostRef,
  ImportConfig,
  PluginTraits,
  SnapshotBackedAdapter,
  StructuralTraits,
  load_snapshot_for_adapter,
  register_framework,
)
from ml_switcheroo.frameworks.base import (
  InitMode as InitMode,
)
from ml_switcheroo.frameworks.base import (
  StandardMap as StandardMap,
)
from ml_switcheroo.frameworks.common.jax_stack import JAXStackMixin
from ml_switcheroo.frameworks.dialect_contracts import (
  FLAX_NNX_DIALECT_CONTRACT,
  ExecutableDialectContract,
)
from ml_switcheroo.frameworks.loader import load_definitions

try:
  import jax as _jax_mod

  jax: ModuleType | None = _jax_mod
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import jax in flax_nnx: %s", exc)
  jax = None

try:
  import flax.nnx as _flax_nnx_mod

  flax_nnx: ModuleType | None = _flax_nnx_mod
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import flax.nnx: %s", exc)
  flax_nnx = None


@register_framework("flax_nnx")
class FlaxNNXAdapter(JAXStackMixin):
  """Adapter class for Flax NNX.

  Inherits from JAXStackMixin for core math/optax behavior and adds:
  - Explicit neural network layers and activations.
  - Correct import aliasing for `from flax import nnx`.
  - Structural traits targeting Flax's nnx Module base.

  Attributes:
      display_name: The display name (`str`).
      inherits_from: The inherits from (`str`).
      ui_priority: The ui priority (`int`).
  """

  display_name: str = "Flax NNX"
  inherits_from: str = "jax"
  ui_priority: int = 15

  def __init__(self) -> None:
    """Initialize the adapter.

    - Chooses LIVE mode if `flax.nnx` can be imported.
    - Otherwise, falls back to GHOST mode and loads an API snapshot.
    """
    self._flax_available: bool = flax_nnx is not None
    self._snapshot = SnapshotBackedAdapter(
      "flax_nnx",
      is_live_available=self._flax_available,
      loader=load_snapshot_for_adapter,
      missing_message="Flax NNX not installed and no snapshot found.",
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  @override
  def dialect_contract(self) -> ExecutableDialectContract:
    """Return the Flax NNX `FrontendDialectContract` (`SpatialLayout.NHWC`, `StateParadigm.TREE_MODULE`).

    Returns:
        `FLAX_NNX_DIALECT_CONTRACT`.
    """
    return FLAX_NNX_DIALECT_CONTRACT

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return full runtime `DialectCapabilities` witness bundle for Flax NNX.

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

  def _collect_ghost(self, category: SemanticTier) -> list[GhostRef]:
    """Hydrate API ghosts from snapshot data.

    Args:
        category (SemanticTier): Category to filter.

    Returns:
        List[GhostRef]: Hydrated ghost references.
    """
    return SnapshotBackedAdapter.collect_ghost_from(self._snapshot_data, category)

  @property
  def import_alias(self) -> tuple[str, str]:
    """Return the base package and alias to guide import injection.

    Used by ImportFixer to map `flax.nnx` root usage to `nnx` alias.

    Returns:
        Tuple[str, str]: (root_package, alias)

    """
    return "flax.nnx", "nnx"

  @property
  def import_namespaces(self) -> dict[str, dict[str, str] | ImportConfig]:
    """Declare self namespaces with tiers and recommended aliases.

    Returns:
        Dict[str, ImportConfig]: Mapping of package paths to configs.

    """
    return {
      "flax.nnx": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="nnx"),
      "flax.linen": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="nn"),
    }

  @property
  def test_config(self) -> dict[str, str]:
    """Test code templates extended from JAX core.

    Returns:
        Dict[str, str]: Test harness code snippets/templates.

    """
    conf = self.jax_test_config.copy()
    conf["import"] = conf["import"] + "\nimport flax.nnx as nnx"
    return conf

  @property
  def harness_imports(self) -> list[str]:
    """Import for Harness generation.

    Returns:
        List[str]: List of import statements for the test harness.
    """
    return ["from flax import nnx"]

  def get_harness_init_code(self) -> str:
    """Logic to create Flax NNX Rngs.

    Returns:
        str: Helper function source code for initializing Flax NNX RNG state.
    """
    return textwrap.dedent(
      """
            def _make_flax_rngs(seed):
                "Creates a Flax NNX Rngs object or skips/raises when Flax is unavailable."
                try:
                    return nnx.Rngs(seed)
                except (ImportError, AttributeError, NameError) as exc:
                    try:
                        import pytest
                        pytest.skip(f"Flax NNX Rngs unavailable: {exc}")
                    except ImportError:
                        pass
                    raise RuntimeError(f"Flax NNX Rngs unavailable: {exc}") from exc
        """
    ).strip()

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """Semantic tiers supported by this adapter.

    Returns:
        List[SemanticTier]: Supported tiers.

    """
    return [SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.EXTRAS]

  @property
  def declared_magic_args(self) -> list[str]:
    """Return list of argument names that represent injected state ('rngs').

    Returns:
        List[str]: Magic argument names.
    """
    return ["rngs"]

  @property
  def structural_traits(self) -> StructuralTraits:
    """Structural rewriting traits guiding the pivot rewriter.

    Explicitly defines `flax.nnx.Module` to ensure clean inheritance rewriting
    without internal submodule leakage.

    Returns:
        StructuralTraits: Configuration of base class, methods, and injections.

    """
    return StructuralTraits(
      module_base="flax.nnx.Module",
      tensor_type="jax.Array",
      forward_method="__call__",
      inject_magic_args=[("rngs", "nnx.Rngs")],
      requires_super_init=False,
      jit_static_args=["axis", "axes", "dim", "dims", "keepdim", "keepdims", "dtype"],
      module_base_short_prefix=("flax.nnx.", "nnx."),
      default_imports=["from flax import nnx", "import jax.numpy as jnp"],
      layer_namespace_prefix="nnx",
      functional_namespace_prefix="jnp",
      requires_rng_in_init=True,
      sharding_style="with_sharding_constraint",
      package_name="flax",
      zero_runtime_package="zero_flax",
      zero_module_aliases={
        "flax": "zero_flax",
        "flax.nnx": "zero_flax.nnx",
        "flax.linen": "zero_flax.linen",
        "jax": "zero_jax",
        "jax.numpy": "zero_jax.numpy",
        "optax": "zero_optax",
        "chex": "zero_chex",
        "orbax": "zero_orbax",
      },
      autodiff_strategy="nnx_value_and_grad",
      shape_assertion_template="chex.assert_shape({var}, {shape})",
      shape_assertion_import="import chex",
      lazy_layer_dim_arg_map={
        "Linear": "in_features",
        "Conv1d": "in_features",
        "Conv2d": "in_features",
        "Conv3d": "in_features",
      },
    )

  @property
  def plugin_traits(self) -> PluginTraits:
    """Plugin capabilities indicating required behaviors in the target framework.

    Returns:
        PluginTraits: Flags controlling plugin execution.

    """
    return PluginTraits(
      has_numpy_compatible_arrays=True,
      requires_explicit_rng=True,
      requires_functional_state=True,
      requires_functional_control_flow=True,
      enforce_purity_analysis=True,
      strict_materialization_method="block_until_ready",
      sharding_wrapper_api="jax.experimental.pjit.pjit",
      supports_sharding=True,
    )

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Static standard operation definitions specific to Flax NNX.

    Loaded dynamically from `frameworks/definitions/flax_nnx.json`.

    Returns:
        Dict[str, StandardMap]: Mapping of standard op names to framework implementations.

    """
    defs = load_definitions("flax_nnx")
    defs["Module"] = StandardMap(api="flax.nnx.Module")
    if "ReLU" not in defs:
      defs["ReLU"] = StandardMap(api="flax.nnx.relu")
    if "Linear" not in defs:
      defs["Linear"] = StandardMap(
        api="flax.nnx.Linear", args={"in_features": "in_features", "out_features": "out_features"}
      )
    if "Conv2d" not in defs:
      defs["Conv2d"] = StandardMap(
        api="flax.nnx.Conv",
        args={"in_channels": "in_features", "out_channels": "out_features", "kernel_size": "kernel_size"},
      )
    defs["relu"] = StandardMap(api="flax.nnx.relu")
    return defs

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert generic data to framework-specific Pytree/arrays.

    Contains self-contained logic to ensure safe extraction by the Harness Generator which
    does not preserve external dependencies like 'JaxCoreAdapter' class references.

    Args:
        data: Input data (NumPy/list).

    Returns:
        Converted data tailored to JAX/Flax ecosystem.

    """
    try:
      import jax.numpy as jnp
    except ImportError:
      return data
    from ml_switcheroo.enums import ArrayInterfaceProtocol

    if isinstance(data, (ArrayInterfaceProtocol, list, tuple)):
      try:
        res: LiveRuntimeValue = jnp.array(data)
        return res
      except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("jnp.array conversion failed in flax_nnx: %s", exc)
    return data

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """Apply manual wiring and modifies the snapshot to alias 'flax.nnx.' to 'nnx.'.

    Adds plugin wiring for key interface methods ensuring correctness during
    Ghost Mode synchronization.

    Args:
        snapshot (Dict[str, Dict[str, JsonValue]]): The mapping snapshot dictionary to mutate.

    """
    self._apply_stack_wiring(snapshot)
    mappings = snapshot.setdefault("mappings", {})
    for variant in mappings.values():
      if isinstance(variant, dict) and "api" in variant:
        api = variant["api"]
        if isinstance(api, str) and api.startswith("flax.nnx."):
          variant["api"] = api.replace("flax.nnx.", "nnx.")
    for op in ["forward", "__call__", "call"]:
      curr_op = mappings.get(op)
      if not isinstance(curr_op, dict) or "api" not in curr_op:
        mappings[op] = {"requires_plugin": "inject_training_flag"}
    mappings.setdefault("register_buffer", {"requires_plugin": "torch_register_buffer_to_nnx"})
    mappings.setdefault("register_parameter", {"requires_plugin": "torch_register_parameter_to_nnx"})
    mappings.setdefault("state_dict", {"requires_plugin": "torch_state_dict_to_nnx"})
    mappings.setdefault("load_state_dict", {"requires_plugin": "torch_load_state_dict_to_nnx"})
    mappings.setdefault("parameters", {"requires_plugin": "torch_parameters_to_nnx"})

  def get_tiered_examples(self) -> dict[str, str]:
    """Provide tier-specific example usages for documentation and tests.

    Returns:
        Dict[str, str]: Dictionary mapping tier names to code snippets.

    """
    return {
      "tier2_neural": """from flax import nnx
import jax.numpy as jnp

class Net(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.linear = nnx.Linear(10, 10, rngs=rngs)

    def __call__(self, x):
        x = self.linear(x)
        return nnx.relu(x)
""",
      "tier3_extras": """# Flax NNX State Management
# See repo for details on nnx.Variable interactions.""",
      "tier4_qwen3-vl": """import jax.numpy as jnp
from flax import nnx

class Qwen3VLVisionConfig:
    in_channels: int = 3
    hidden_size: int = 1280
    temporal_patch_size: int = 2
    patch_size: int = 14

class Qwen3VLPatchEmbed(nnx.Module):
    '''3D Convolutional patch embedding for vision input using nnx.Conv.'''
    def __init__(self, config: Qwen3VLVisionConfig, *, rngs: nnx.Rngs):
        self.config = config
        kernel = (config.temporal_patch_size, config.patch_size, config.patch_size)
        self.proj = nnx.Conv(
            in_features=config.in_channels,
            out_features=config.hidden_size,
            kernel_size=kernel,
            strides=kernel,
            padding="VALID",
            use_bias=True,
            rngs=rngs,
        )

    def __call__(self, hidden_states: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        seq_len = hidden_states.shape[0]

        hidden_states = hidden_states.reshape(
            seq_len, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size
        )
        hidden_states = hidden_states.transpose(0, 2, 3, 4, 1)

        return self.proj(hidden_states).reshape(seq_len, cfg.hidden_size)
""",
    }

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Return the official Flax documentation URL for a given API string.

    Defaults to ReadTheDocs search query for robustness with new NNX APIs.

    Args:
        api_name (str): The fully qualified API name.

    Returns:
        Optional[str]: The URL to the documentation page.

    """
    return f"https://flax.readthedocs.io/en/latest/search.html?q={api_name}"
