"""JAX Core Framework Adapter (Level 0 & Level 1).

This adapter provides support for the functional JAX ecosystem *without* binding
to a high-level neural network library like Flax or Haiku. It maps:
1.  **Level 0 (Core)**: JAX Array API (jnp), Activations (jax.nn), and Types.
2.  **Level 1 (Common Libs)**: Optax (Optimization) and Orbax (Checkpointing).
3.  **IO & Devices**: Handles `save`/`load` via Orbax and `jax.devices` mapping.

It specifically enables `requires_explicit_rng` in plugin traits.
"""

import importlib
import inspect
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
  InitMode,
  PluginTraits,
  SnapshotBackedAdapter,
  StandardMap,
  StructuralTraits,
  load_snapshot_for_adapter,
  register_framework,
)
from ml_switcheroo.frameworks.common.jax_stack import JAXStackMixin
from ml_switcheroo.frameworks.loader import load_definitions

jax: ModuleType | None = None
jnp: ModuleType | None = None
try:
  import jax as _jax_module
  import jax.numpy as _jnp_module

  jax, jnp = _jax_module, _jnp_module
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import jax modules: %s", exc)


@register_framework("jax")
class JaxCoreAdapter(JAXStackMixin):
  """Adapter for Core JAX (jax + optax + orbax) without a Neural Framework.

  Handles translations for:
  -   **Math**: `jnp.abs`, `jnp.sum`, etc.
  -   **Types**: `jnp.float32`, `jnp.int32`, `jnp.bfloat16`.
  -   **Casting**: `.astype(...)` synthesis via plugins.
  -   **Optimization**: `optax.adam`, `optax.sgd`.

  Attributes:
      display_name: The display name (`str`).
      inherits_from: The inherits from (`str | None`).
      ui_priority: The ui priority (`int`).
  """

  display_name: str = "JAX (no framework)"
  inherits_from: str | None = None
  ui_priority: int = 10

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """Return supported semantic tiers for pure functional JAX (array, functional neural ops, and extras).

    Stateful OOP neural module hierarchies (`SemanticTier.NEURAL`) belong to child flavours
    such as `flax_nnx` and `paxml`, never core `jax`.

    Returns:
        List of supported `SemanticTier` values excluding `SemanticTier.NEURAL`.
    """
    return [SemanticTier.ARRAY_API, SemanticTier.NEURAL_OPS, SemanticTier.EXTRAS]

  def __init__(self) -> None:
    """Initialize the JAX adapter.

    Detects installation status to toggle between LIVE and GHOST modes.
    """
    self._snapshot = SnapshotBackedAdapter(
      "jax",
      is_live_available=jax is not None,
      loader=load_snapshot_for_adapter,
      missing_message="JAX not installed and no snapshot found. Scanning unavailable.",
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return full runtime `DialectCapabilities` witness bundle for JAX.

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
    """Define the canonical import alias ('jax.numpy', 'jnp').

    Returns:
        Tuple[str, str]: A tuple containing the canonical module name and its
            recommended import alias (e.g., ("jax.numpy", "jnp")).
    """
    return "jax.numpy", "jnp"

  @property
  def import_namespaces(self) -> dict[str, ImportConfig]:
    """Self-declared namespace roles for pure JAX (excluding Flax NNX).

    Returns:
        Dict[str, ImportConfig]: Map of paths to configuration.
    """
    return {
      "jax.numpy": ImportConfig(tier=SemanticTier.ARRAY_API, recommended_alias="jnp"),
      "optax": ImportConfig(tier=SemanticTier.EXTRAS, recommended_alias="optax"),
      "jax.nn": ImportConfig(tier=SemanticTier.NEURAL_OPS, recommended_alias="jnn"),
    }

  @property
  def test_config(self) -> dict[str, str]:
    """Return standard JIT-enabled test templates.

    Returns:
        Dict[str, str]: A dictionary containing standard JIT-enabled test configuration.
    """
    return self.jax_test_config

  @property
  def harness_imports(self) -> list[str]:
    """Import required for JAX initialization logic.

    Returns:
        List[str]: A list of import statement strings required for the harness.
    """
    return ["import jax", "import jax.random"]

  def get_harness_init_code(self) -> str:
    """Return logic to create JAX PRNG Keys.

    Returns:
        str: A string of JAX harness initialization helper code.
    """
    return textwrap.dedent(
      """
            def _make_jax_key(seed):
                "Creates a JAX PRNGKey or skips/raises when JAX is unavailable."
                try:
                    return jax.random.PRNGKey(seed)
                except (ImportError, AttributeError, NameError) as exc:
                    try:
                        import pytest
                        pytest.skip(f"JAX PRNGKey unavailable: {exc}")
                    except ImportError:
                        pass
                    raise RuntimeError(f"JAX PRNGKey unavailable: {exc}") from exc
        """
    ).strip()

  @property
  def declared_magic_args(self) -> list[str]:
    """Return `key` as a magic state argument.

    Returns:
        List[str]: A list of magic state argument names.
    """
    return ["key"]

  @property
  def structural_traits(self) -> StructuralTraits:
    """Define JAX structural behavior (Transformation rules).

    Specifies JIT static arguments for compilation safety.

    Returns:
        StructuralTraits: Configuration object.
    """
    return StructuralTraits(
      module_base=None,
      tensor_type="jax.Array",
      forward_method="__call__",
      functional_execution_method="apply",
      inject_magic_args=[],
      requires_super_init=False,
      lifecycle_strip_methods=[],
      lifecycle_warn_methods=[],
      jit_static_args=["axis", "axes", "dim", "dims", "keepdim", "keepdims", "ord", "mode", "dtype"],
      default_imports=["import jax", "import jax.numpy as jnp"],
      layer_namespace_prefix=None,
      functional_namespace_prefix="jnp",
      requires_rng_in_init=False,
      auto_strip_magic_args=True,
      sharding_style="with_sharding_constraint",
      module_base_short_prefix=None,
      fallback_module_base=None,
      fallback_magic_injection=None,
      zero_runtime_package="zero_jax",
      zero_module_aliases={
        "jax": "zero_jax",
        "jax.numpy": "zero_jax.numpy",
        "jax.lax": "zero_jax.lax",
        "jax.nn": "zero_jax.nn",
        "jax.random": "zero_jax.random",
        "jax.sharding": "zero_jax.sharding",
        "jax.scipy": "zero_jax.scipy",
        "optax": "zero_optax",
        "chex": "zero_chex",
        "orbax": "zero_orbax",
        "grain": "zero_grain",
      },
      autodiff_strategy="functional_value_and_grad",
      shape_assertion_template="chex.assert_shape({var}, {shape})",
      shape_assertion_import="import chex",
    )

  @property
  def plugin_traits(self) -> PluginTraits:
    """Define logic capabilities for plugins.

    Enables NumPy compatibility and explicit RNG threading.

    IMPORTANT: Enforces Purity Analysis to catch side-effects unsafe for functional trace.

    Returns:
        PluginTraits: Configuration flags.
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
  @override
  def rng_seed_methods(self) -> list[str]:
    """JAX does not use global seeding methods in the imperative sense.

    Returns:
        List[str]: Empty list as JAX relies on explicit functional PRNG keys.
    """
    return []

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Static Definitions for JAX Core, Optax, Orbax, and Types.

    Loaded dynamically from `frameworks/definitions/jax.json` with core Array API parity defaults.

    Returns:
        Dict[str, StandardMap]: Mapping of definitions.
    """
    defs = load_definitions("jax")
    defs["zeros"] = StandardMap(api="jax.numpy.zeros", args={})
    defs["ones"] = StandardMap(api="jax.numpy.ones", args={})
    defs["div"] = StandardMap(api="jax.numpy.divide", args={"input": "x1", "other": "x2"})
    defs["dot"] = StandardMap(api="jax.numpy.dot", args={"input": "a", "tensor": "b"})
    defs["round"] = StandardMap(api="jax.numpy.round", args={"input": "a", "decimals": "decimals"})
    core_jnp_ops: dict[str, str] = {
      "abs": "jax.numpy.abs",
      "add": "jax.numpy.add",
      "sub": "jax.numpy.subtract",
      "mul": "jax.numpy.multiply",
      "sin": "jax.numpy.sin",
      "cos": "jax.numpy.cos",
      "tan": "jax.numpy.tan",
      "asin": "jax.numpy.arcsin",
      "acos": "jax.numpy.arccos",
      "atan": "jax.numpy.arctan",
      "sinh": "jax.numpy.sinh",
      "cosh": "jax.numpy.cosh",
      "tanh": "jax.numpy.tanh",
      "exp": "jax.numpy.exp",
      "expm1": "jax.numpy.expm1",
      "log": "jax.numpy.log",
      "log1p": "jax.numpy.log1p",
      "sqrt": "jax.numpy.sqrt",
      "square": "jax.numpy.square",
      "floor": "jax.numpy.floor",
      "ceil": "jax.numpy.ceil",
    }
    for op_key, api_path in core_jnp_ops.items():
      defs[op_key] = StandardMap(api=api_path)
    defs.setdefault("subtract", StandardMap(api="jax.numpy.subtract"))
    defs.setdefault("multiply", StandardMap(api="jax.numpy.multiply"))
    defs.setdefault("divide", StandardMap(api="jax.numpy.divide"))
    defs.setdefault("maximum", StandardMap(api="jax.numpy.maximum"))
    defs.setdefault("minimum", StandardMap(api="jax.numpy.minimum"))
    defs.setdefault("full", StandardMap(api="jax.numpy.full"))
    defs.setdefault("empty", StandardMap(api="jax.numpy.empty"))
    defs.setdefault("matmul", StandardMap(api="jax.numpy.matmul"))
    defs.setdefault("relu", StandardMap(api="jax.nn.relu"))
    defs.setdefault("Save", StandardMap(api="jax.numpy.save", requires_plugin="io_handler"))
    defs.setdefault("save", StandardMap(api="jax.numpy.save", requires_plugin="io_handler"))
    defs.setdefault("load", StandardMap(api="jax.numpy.load", requires_plugin="io_handler"))
    return defs

  def _collect_ghost(self, category: SemanticTier) -> list[GhostRef]:
    """Load ghost references from the snapshot for the given semantic category.

    Args:
        category (SemanticTier): The semantic category of definitions to collect.

    Returns:
        List[GhostRef]: A list of matching ghost references.
    """
    return SnapshotBackedAdapter.collect_ghost_from(self._snapshot_data, category)

  def _scan_optax_losses(self) -> list[GhostRef]:
    """Scan installed Optax loss functions when available.

    Returns:
        List of discovered loss `GhostRef` definitions.
    """
    try:
      optax_mod = importlib.import_module("optax")
      members = inspect.getmembers(optax_mod)
    except (ImportError, TypeError, ValueError, RuntimeError):
      return []
    return [
      GhostRef(name=name, api_path=f"optax.{name}", kind="function")
      for name, fn in members
      if not name.startswith("_") and callable(fn) and not isinstance(fn, type) and "loss" in name
    ]

  def _scan_optax_optimizers(self) -> list[GhostRef]:
    """Scan installed Optax optimizers when available.

    Returns:
        List of discovered optimizer `GhostRef` definitions.
    """
    known_opts = {"adam", "adamw", "sgd", "rmsprop", "adagrad", "adamax", "lion", "novograd", "lamb", "lars"}
    try:
      optax_mod = importlib.import_module("optax")
      members = inspect.getmembers(optax_mod)
    except (ImportError, TypeError, ValueError, RuntimeError):
      return []
    return [
      GhostRef(name=name, api_path=f"optax.{name}", kind="function")
      for name, fn in members
      if name in known_opts and callable(fn)
    ]

  def _scan_jax_activations(self) -> list[GhostRef]:
    """Scan installed `jax.nn` activation functions when available.

    Returns:
        List of discovered activation `GhostRef` definitions.
    """
    try:
      jnn_mod = importlib.import_module("jax.nn")
      members = inspect.getmembers(jnn_mod)
    except (ImportError, TypeError, ValueError, RuntimeError):
      return []
    return [
      GhostRef(name=name, api_path=f"jax.nn.{name}", kind="function")
      for name, fn in members
      if not name.startswith("_") and callable(fn) and not isinstance(fn, type)
    ]

  def _collect_live(self, category: SemanticTier) -> list[GhostRef]:
    """Scan installed JAX/Optax modules to collect live references.

    Args:
        category (SemanticTier): The semantic category of definitions to collect.

    Returns:
        List[GhostRef]: A list of scanned live references.
    """
    results: list[GhostRef] = []
    if category == SemanticTier.LOSS:
      results.extend(self._scan_optax_losses())
    elif category == SemanticTier.OPTIMIZER:
      results.extend(self._scan_optax_optimizers())
    elif category == SemanticTier.ACTIVATION:
      results.extend(self._scan_jax_activations())
    return results

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input data to a JAX array for verification.

    Args:
        data: Input data.

    Returns:
        JAX Array.
    """
    try:
      import jax.numpy as jnp
    except (ImportError, AttributeError) as exc:
      logging.getLogger(__name__).debug("jax.numpy import failed during convert: %s", exc)
      return data
    from ml_switcheroo.enums import ArrayInterfaceProtocol

    if isinstance(data, (ArrayInterfaceProtocol, list, tuple)):
      try:
        res: LiveRuntimeValue = jnp.array(data)
        return res
      except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("jnp.array conversion failed: %s", exc)
        return data

    return data

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """Apply Level 0/1 Stack wiring.

    Populates the JSON snapshot with manually wired logic.

    Args:
        snapshot (Dict[str, Dict[str, JsonValue]]): The snapshot to modify.
    """
    self._apply_stack_wiring(snapshot)

  def get_tiered_examples(self) -> dict[str, str]:
    """Provide default tiered examples for the base adapter.

    Returns:
        Dict[str, str]: Mapping of tier name to source code.
    """
    return {
      "tier1_math": """import jax.numpy as jnp
from jax import grad, jit

def predict(params, x):
  return jnp.dot(x, params['w']) + params['b']""",
      "tier2_neural": """# JAX (Core) does not include a neural network layer library.
# Use Flax or Haiku for layer abstractions.""",
      "tier4_qwen3-vl": """import jax
import jax.numpy as jnp
import jax.lax as lax

# Pure JAX representation of VisionFrontEnd
class VisionFrontEnd:
    def __init__(self, kernel):
        self.patch_conv_w = kernel

    def __call__(self, x):
        # Vision Patch Embedding Extraction
        return lax.conv_general_dilated(
            lhs=x,
            rhs=self.patch_conv_w,
            window_strides=(2, 14, 14),
            padding='VALID',
            dimension_numbers=('NCDHW', 'OIDHW', 'NCDHW')
        )
""",
      "tier3_extras": """# Use Optax for optimization:
import optax
optimizer = optax.adam(learning_rate=0.01)""",
    }

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Generate JAX core documentation URL.

    Args:
        api_name (str): API path.

    Returns:
        Optional[str]: URL string.
    """
    return super().get_doc_url(api_name)
