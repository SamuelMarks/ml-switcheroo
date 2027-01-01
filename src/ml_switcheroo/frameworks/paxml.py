"""PaxML (Praxis) Framework Adapter (Level 2).

This adapter specializes the core JAX stack for Google's PaxML framework, specifically
targeting the **Praxis** layer library.

It inherits Level 0 (Core JAX) and Level 1 (Optax/Orbax) capabilities from
``JAXStackMixin`` but implements the unique structural traits of the Praxis library,
such as the ``setup()`` lifecycle method for layer definition.
"""

import importlib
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
from ml_switcheroo.frameworks.dialect_contracts import (
  PAXML_DIALECT_CONTRACT,
  ExecutableDialectContract,
)
from ml_switcheroo.frameworks.jax import JaxCoreAdapter
from ml_switcheroo.frameworks.loader import load_definitions

try:
  import praxis as _praxis_mod

  importlib.import_module("praxis.base_layer")
  importlib.import_module("praxis.layers")
  importlib.import_module("praxis.layers.activations")
  importlib.import_module("praxis.layers.normalizations")

  praxis: ModuleType | None = _praxis_mod
except (ImportError, AttributeError, TypeError, ValueError) as exc:
  logging.getLogger(__name__).debug("Failed to import praxis modules: %s", exc)
  praxis = None


@register_framework("paxml")
class PaxmlAdapter(JAXStackMixin):
  """Adapter for PaxML (Praxis Layers) running on JAX.

  Features:
  -   **Lifecycle Translation**: Maps standard ``__init__`` definitions to Praxis ``setup()`` methods.
  -   **Layer Mapping**: Maps Torch/Flax layers to ``praxis.layers.*``.
  -   **Stack Reuse**: Inherits optimization and math logic from the JAX Core adapter.

  Attributes:
      display_name: The display name (`str`).
      inherits_from: The inherits from (`str`).
      ui_priority: The ui priority (`int`).
  """

  display_name: str = "PaxML / Praxis"
  inherits_from: str = "jax"
  ui_priority: int = 60

  def __init__(self) -> None:
    """Initialize PaxML Adapter.

    Checks if ``praxis`` is importable. If not, falls back to Ghost Mode using
    cached snapshots to allow transpilation without installation.
    """
    self._snapshot = SnapshotBackedAdapter(
      "paxml",
      is_live_available=praxis is not None,
      loader=load_snapshot_for_adapter,
      missing_message="PaxML (Praxis) not installed and no snapshot found.",
    )
    self._mode: InitMode = self._snapshot.mode
    self._snapshot_data: FrameworkSnapshot | None = self._snapshot.snapshot

  @property
  @override
  def dialect_contract(self) -> ExecutableDialectContract:
    """Return the PaxML `FrontendDialectContract` (`SpatialLayout.NHWC`, `StateParadigm.PURE_PYTREE`).

    Returns:
        `PAXML_DIALECT_CONTRACT`.
    """
    return PAXML_DIALECT_CONTRACT

  @property
  def capabilities(self) -> DialectCapabilities:
    """Return full runtime `DialectCapabilities` witness bundle for PaxML / Praxis.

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
    """Load API signatures from the JSON snapshot in Ghost Mode.

    Args:
        category (SemanticTier): The category to retrieve.

    Returns:
        List[GhostRef]: Hydrated API references.
    """
    return SnapshotBackedAdapter.collect_ghost_from(self._snapshot_data, category)

  @property
  def import_alias(self) -> tuple[str, str]:
    """Return the primary import alias for the framework.

    Returns:
        Tuple[str, str]: ``("praxis.layers", "pl")``.

    """
    return "praxis.layers", "pl"

  @property
  def import_namespaces(self) -> dict[str, dict[str, str] | ImportConfig]:
    """Define the semantic roles of Praxis namespaces.

    Returns:
        Dict[str, ImportConfig]: Mapping of namespaces to tiers.

    """
    return {
      "praxis.layers": ImportConfig(tier=SemanticTier.NEURAL, recommended_alias="pl"),
      "praxis.base_layer": ImportConfig(tier=SemanticTier.EXTRAS, recommended_alias="base_layer"),
    }

  @property
  def test_config(self) -> dict[str, str]:
    """Return templates for generating physical test files.

    Extends the JAX base config with Praxis imports.

    Returns:
        Dict[str, str]: Code generation templates.

    """
    conf = self.jax_test_config.copy()
    conf["import"] = conf["import"] + "\nimport praxis.layers as pl"
    return conf

  @property
  def harness_imports(self) -> list[str]:
    """Return imports required for the verification harness.

    Returns:
        List[str]: ``['import jax', 'import jax.random']``.

    """
    return ["import jax", "import jax.random"]

  def get_harness_init_code(self) -> str:
    """Return Python code helper for initializing JAX random keys in the harness.

    Returns:
        str: Source code for ``_make_jax_key``.

    """
    return textwrap.dedent(
      """
            def _make_jax_key(seed):
                try:
                    import jax
                    return jax.random.PRNGKey(seed)
                except (ImportError, AttributeError, NameError) as exc:
                    try:
                        import pytest
                        pytest.skip(f"JAX PRNGKey unavailable for PaxML harness: {exc}")
                    except ImportError:
                        pass
                    raise RuntimeError(f"JAX PRNGKey unavailable for PaxML harness: {exc}") from exc
        """
    ).strip()

  @property
  def supported_tiers(self) -> list[SemanticTier]:
    """Return supported semantic tiers.

    Returns:
        List[SemanticTier]: Array API, Neural, and Extras.

    """
    return [SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.EXTRAS]

  @property
  def declared_magic_args(self) -> list[str]:
    """Return list of magic arguments to strip.

    Praxis usually handles RNG context internally or differently than Flax.

    Returns:
        List[str]: Empty list.

    """
    return []

  @property
  def structural_traits(self) -> StructuralTraits:
    """Define structural rewriting rules for Praxis.

    Key Differences:
    -   **Module Base**: ``praxis.base_layer.BaseLayer``.
    -   **Init Method**: Replaces ``__init__`` with ``setup``.
    -   **Super Init**: Disabled (not required in Praxis setup).

    Returns:
        StructuralTraits: The configuration object.

    """
    return StructuralTraits(
      module_base="praxis.base_layer.BaseLayer",
      tensor_type="jax.Array",
      forward_method="__call__",
      init_method_name="setup",
      requires_super_init=False,
      auto_strip_magic_args=True,
      module_base_short_prefix=("praxis.base_layer.", ""),
      default_imports=[
        "import praxis.layers as pl",
        "import praxis.layers.convolutions",
        "from praxis.base_layer import BaseLayer",
      ],
      layer_namespace_prefix="pl",
      functional_namespace_prefix="jnp",
      child_registration_method="create_child",
      lifecycle_strip_methods=[],
      zero_runtime_package="zero_pax",
      zero_module_aliases={
        "praxis": "zero_pax.praxis",
        "praxis.layers": "zero_pax.praxis.layers",
        "praxis.base_layer": "zero_pax.praxis.base_layer",
        "praxis.pax_fiddle": "zero_pax.praxis.pax_fiddle",
        "paxml": "zero_pax",
        "jax": "zero_jax",
        "jax.numpy": "zero_jax.numpy",
        "chex": "zero_chex",
      },
      autodiff_strategy="functional_value_and_grad",
      shape_assertion_template="chex.assert_shape({var}, {shape})",
      shape_assertion_import="import chex",
      lazy_layer_dim_arg_map={
        "Linear": "input_dims",
      },
    )

  @property
  def plugin_traits(self) -> PluginTraits:
    """Return plugin capability flags.

    Enables functional control flow and purity analysis (inherited from JAX requirements).

    Returns:
        PluginTraits: The capability flags.

    """
    return PluginTraits(
      has_numpy_compatible_arrays=True,
      requires_explicit_rng=True,
      requires_functional_state=True,
      requires_functional_control_flow=True,
      enforce_purity_analysis=True,
      supports_sharding=True,
    )

  @property
  def definitions(self) -> dict[str, StandardMap]:
    """Return static definitions for Praxis Layers.

    Ensures that 'Linear' maps 'bias' to 'use_bias' to satisfy tests.

    Returns:
        Dict[str, StandardMap]: The mapping dictionary.

    """
    defs = load_definitions("paxml")
    if "Linear" not in defs:
      defs["Linear"] = StandardMap(api="praxis.layers.Linear", args={})
    if defs["Linear"].args is None:
      defs["Linear"].args = {}
    defs["Linear"].args.update({"in_features": "input_dims", "out_features": "output_dims", "bias": "use_bias"})
    if "Sequential" not in defs:
      defs["Sequential"] = StandardMap(api="praxis.layers.Sequential")
    if "ReLU" not in defs:
      defs["ReLU"] = StandardMap(api="praxis.layers.ReLU")
    if "Conv2d" not in defs:
      defs["Conv2d"] = StandardMap(
        api="praxis.layers.Conv2D",
        args={"out_channels": "filters", "kernel_size": "filter_dims", "in_channels": None},
      )
    if "Dropout" not in defs:
      defs["Dropout"] = StandardMap(
        api="praxis.layers.Dropout",
        args={"p": "keep_prob"},
        macro_template="praxis.layers.Dropout(keep_prob=1.0-{p})",
      )
    return defs

  @property
  @override
  def rng_seed_methods(self) -> list[str]:
    """Return list of global RNG seed methods (Empty for PaxML).

    Returns:
        List[str]: Empty list.

    """
    return []

  def convert(self, data: LiveRuntimeValue) -> LiveRuntimeValue:
    """Convert input data to JAX arrays.

    Args:
        data: Input data (NumPy/list).

    Returns:
        JAX Array.

    """
    return JaxCoreAdapter().convert(data)

  def apply_wiring(self, snapshot: dict[str, dict[str, JsonValue]]) -> None:
    """Apply JAX Stack wiring.

    Injects core JAX math operations and Optax optimizer mappings into the snapshot.

    Args:
        snapshot (Dict[str, Dict[str, JsonValue]]): The snapshot dictionary to modify.

    """
    self._apply_stack_wiring(snapshot)

  @override
  def get_doc_url(self, api_name: str) -> str | None:
    """Generate GitHub search URL for PaxML APIs since documentation is sparse.

    Args:
        api_name: API Path.

    Returns:
        str: URL.

    """
    return f"https://github.com/search?q=repo%3Agoogle%2Fpaxml+{api_name}&type=code"

  def get_tiered_examples(self) -> dict[str, str]:
    """Return tiered example code snippets for documentation.

    Returns:
        Dict[str, str]: Mapping of tier IDs to code.

    """
    return {
      "tier1_math": JaxCoreAdapter().get_tiered_examples()["tier1_math"],
      "tier2_neural": """import praxis.layers as pl
from praxis import base_layer

class SimpleMLP(base_layer.BaseLayer):
    # Tier 2: Praxis Layer Definition
    # Note the use of 'setup()' instead of '__init__'

    def setup(self):
        # Layers are instantiated in setup()
        self.fc1 = pl.Linear(output_dims=128)
        self.fc2 = pl.Linear(output_dims=10)
        self.dropout = pl.Dropout(keep_prob=0.5)

    def __call__(self, x):
        x = self.fc1(x)
        x = pl.relu(x)
        x = self.dropout(x)
        return self.fc2(x)
""",
      "tier3_extras": """import praxis.layers as pl
from praxis import pax_fiddle

def get_model_config():
    # Tier 3: HParams Configuration
    # Praxis often relies on fiddle/HParams for configuration

    p = pax_fiddle.Config(pl.Linear, name="my_linear")
    p.input_dims = 64
    p.output_dims = 10

    return p
""",
      "tier4_qwen3-vl": """import paxml
from praxis import base_layer
from praxis import layers

class Qwen3VLVisionConfig:
    in_channels: int = 3
    hidden_size: int = 1280
    temporal_patch_size: int = 2
    patch_size: int = 14

class Qwen3VLPatchEmbed(base_layer.BaseLayer):
    '''3D Convolutional patch embedding for vision input.'''
    config: Qwen3VLVisionConfig = Qwen3VLVisionConfig()

    def setup(self):
        cfg = self.config
        kernel = (cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size)
        self.create_child('proj', layers.Conv3D(
            input_dims=cfg.in_channels,
            filter_dims=cfg.hidden_size,
            filter_shape=kernel,
            filter_stride=kernel,
            padding="VALID"
        ))

    def __call__(self, hidden_states):
        return self.proj(hidden_states)
""",
    }


__all__ = ["InitMode", "PaxmlAdapter", "praxis"]
