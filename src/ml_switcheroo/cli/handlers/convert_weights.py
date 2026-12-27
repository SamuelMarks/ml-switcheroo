"""Weight Migration Script Generation.

This module provides the `WeightScriptGenerator`, a utility that creates
standalone Python scripts for migrating model checkpoints (weights) between
deep learning frameworks.

It analyzes the source AST to identify model layers, queries the Semantic
Knowledge Base for parameter mapping rules (e.g., ``weight`` -> ``kernel``),
and determines tensor layout permutations (e.g., NCHW -> NHWC).

Supported Directions:
- PyTorch -> JAX (Flax)
- JAX (Flax) -> PyTorch
- Both pipelines inherently support reading and writing `.safetensors` alongside standard formats.

Unsupported combinations degrade gracefully by returning False.
"""

import pprint
import textwrap
import typing
from pathlib import Path

import libcst as cst
from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo.config import RuntimeConfig
from ml_switcheroo.core.compiler.ir import LogicalNode
from ml_switcheroo.core.graph import GraphExtractor
from ml_switcheroo.core.rewriter.calls.utils import compute_permutation
from ml_switcheroo.exceptions import (
  ConfigurationError,
  MLSwitcherooError,
  UnsupportedCapabilityError,
)
from ml_switcheroo.frameworks import get_adapter
from ml_switcheroo.frameworks.base import Checkpointable, resolve_dialect_capabilities
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.utils.console import log_error, log_success

WeightRule = dict[str, str | tuple[int, ...] | None]


class WeightScriptGenerator:
  """Generate a Python script to migrate weights between frameworks."""

  def __init__(self, semantics: SemanticsManager, config: RuntimeConfig):
    """Initialize the generator.

    Args:
        semantics: The loaded semantics manager.
        config: Runtime configuration defining source and target frameworks.

    """
    self.semantics = semantics
    self.source_framework = config.effective_source
    self.target_framework = config.effective_target
    raw_src = get_adapter(self.source_framework)
    raw_tgt = get_adapter(self.target_framework)
    self.source_adapter: Checkpointable | None = (
      resolve_dialect_capabilities(raw_src).checkpoint if raw_src is not None else None
    )
    self.target_adapter: Checkpointable | None = (
      resolve_dialect_capabilities(raw_tgt).checkpoint if raw_tgt is not None else None
    )

  def validate_capabilities(
    self,
  ) -> Result[UnsupportedCapabilityError, tuple[Checkpointable, Checkpointable]]:
    """Validate that both source and target dialects implement `Checkpointable`.

    Returns:
        `Ok((source_adapter, target_adapter))` if both support checkpointing,
        else `Err(UnsupportedCapabilityError)`.
    """
    if self.source_adapter is None or self.target_adapter is None:
      return Err(
        UnsupportedCapabilityError(
          f"Checkpointable capability unavailable for '{self.source_framework}' -> '{self.target_framework}'."
        )
      )
    return Ok((self.source_adapter, self.target_adapter))

  def generate_monadic(
    self,
    source_path: Path,
    output_script: Path,
  ) -> "CompileM[None, Path, SwitcherooDomainError]":
    """Generate the weight migration script inside ``CompileM[None, Path, SwitcherooDomainError]``.

    Args:
        source_path: Path to the Python file containing the source model definition.
        output_script: Destination path where the generated script will be written.

    Returns:
        ``CompileM`` yielding ``output_script`` or failing with ``WeightConversionFault``.
    """
    from ml_switcheroo.core.monad import CompileM
    from ml_switcheroo.errors import WeightConversionFault

    if self.generate(source_path, output_script):
      return CompileM.pure(output_script)
    return CompileM.fail(
      WeightConversionFault(
        source_framework=self.source_framework,
        target_framework=self.target_framework,
        parameter_key=None,
        detail=f"Weight migration script generation failed for {source_path}",
      )
    )

  def generate(self, source_path: Path, output_script: Path) -> bool:
    """Execute entry point to generate the migration script.

    Args:
        source_path: Path to the Python file containing the source model definition.
        output_script: Path where the generated script will be written.

    Returns:
        bool: True if generation was successful.

    """
    cap_res = self.validate_capabilities()
    if isinstance(cap_res, Err):
      log_error(f"Adapters not found for {self.source_framework} or {self.target_framework}")
      return False

    try:
      code = source_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, ValueError, RuntimeError) as e:
      log_error(f"Failed to read source file: {e}")
      return False

    # 1. Extract Model Architecture
    try:
      tree = cst.parse_module(code)
      extractor = GraphExtractor()
      tree.visit(extractor)

      if not extractor.layer_registry:
        log_error("No layers detected in source file. Ensure it contains a class with layers in __init__.")
        return False

    except (cst.ParserSyntaxError, ValueError, TypeError, AttributeError, RuntimeError, MLSwitcherooError) as e:
      log_error(f"Failed to parse source AST: {e}")
      return False

    # 2. Build Mapping Rules
    rules = self._flatten_mapping_rules(extractor.layer_registry)

    # 3. Emit Script Code via Adapter delegation
    script_content = self._generate_script(rules)

    # 4. Write to file
    try:
      output_script.write_text(script_content, encoding="utf-8")
      log_success(f"Generated weight migration script at [path]{output_script}[/path]")
      return True
    except (OSError, ValueError, RuntimeError) as e:
      log_error(f"Failed to write output script: {e}")
      return False

  @staticmethod
  def _resolve_physical_param_layout(
    rule: str | None,
    framework: str,
    *,
    fallback_canonical: str | None = None,
  ) -> str | None:
    """Determine the physical tensor axis layout string (e.g. ``'OIHW'`` or ``'HWIO'``) for ``framework``.

    Args:
        rule: Optional ODL ``layout_map`` entry (e.g. ``'OIHW->HWIO'``).
        framework: Dialect/framework identifier.
        fallback_canonical: Canonical hub layout inferred from the opposite endpoint when ``rule`` is absent.

    Returns:
        Physical axis layout string or ``None`` when no valid ``'->'`` layout rule applies.
    """
    if rule is not None:
      if "->" not in rule:
        return None
      _lhs, rhs = rule.split("->", 1)
      return rhs.strip()
    if fallback_canonical is None:
      return None
    from ml_switcheroo.frameworks.dialect_contracts import SpatialLayout, resolve_dialect_contract

    contract = resolve_dialect_contract(framework)
    if contract is not None and len(fallback_canonical) == 4 and set(fallback_canonical) == {"O", "I", "H", "W"}:
      return "HWIO" if contract.spatial_layout == SpatialLayout.NHWC else "OIHW"
    return fallback_canonical

  def _flatten_mapping_rules(self, layer_registry: typing.Mapping[str, LogicalNode]) -> list[WeightRule]:
    """Construct mapping rules for each layer found in the AST using 2-hop ``src -> canonical -> tgt`` layouts.

    Args:
        layer_registry: Dictionary of LogicalNodes extracted from source AST.

    Returns:
        List[WeightRule]: A list of rule dictionaries containing keys/permutations.

    """
    rules: list[WeightRule] = []
    abstract_params = ["weight", "bias", "running_mean", "running_var", "scale"]

    for layer_name, node in layer_registry.items():
      op_kind = str(node.op_type)  # e.g. "Conv2d"

      from ml_switcheroo.semantics.resolution import query_resolve_operation, query_variant

      resolved = query_resolve_operation(self.semantics, op_kind)
      if resolved is None:
        resolved = query_resolve_operation(self.semantics, f"{self.source_framework}.nn.{op_kind}")
      if resolved is None:
        continue
      abstract_id, op_def = resolved
      src_var = op_def.variants.get(self.source_framework) or query_variant(
        self.semantics, abstract_id, self.source_framework
      )
      tgt_var = op_def.variants.get(self.target_framework) or query_variant(
        self.semantics, abstract_id, self.target_framework
      )
      src_args_map = dict(src_var.args) if src_var is not None and src_var.args else {}
      tgt_args_map = dict(tgt_var.args) if tgt_var is not None and tgt_var.args else {}
      src_layout_map = dict(src_var.layout_map) if src_var is not None and src_var.layout_map else {}
      tgt_layout_map = dict(tgt_var.layout_map) if tgt_var is not None and tgt_var.layout_map else {}

      for p_name in abstract_params:
        src_suffix = str(src_args_map.get(p_name, p_name))
        tgt_suffix = str(tgt_args_map.get(p_name, p_name))

        raw_src_rule = str(src_layout_map[p_name]) if p_name in src_layout_map else None
        raw_tgt_rule = str(tgt_layout_map[p_name]) if p_name in tgt_layout_map else None

        canonical_hint: str | None = None
        if raw_tgt_rule is not None and "->" in raw_tgt_rule:
          canonical_hint = raw_tgt_rule.split("->", 1)[0].strip()
        elif raw_src_rule is not None and "->" in raw_src_rule:
          canonical_hint = raw_src_rule.split("->", 1)[0].strip()

        src_phys = self._resolve_physical_param_layout(
          raw_src_rule,
          self.source_framework,
          fallback_canonical=canonical_hint,
        )
        tgt_phys = self._resolve_physical_param_layout(
          raw_tgt_rule,
          self.target_framework,
          fallback_canonical=canonical_hint,
        )

        perm: tuple[int, ...] | None = None
        if src_phys is not None and tgt_phys is not None and src_phys != tgt_phys:
          perm = compute_permutation(src_phys, tgt_phys)

        rules.append(
          {
            "layer": layer_name,
            "src_suffix": src_suffix,
            "tgt_suffix": tgt_suffix,
            "src_key": f"{layer_name}.{src_suffix}",
            "tgt_key": f"{layer_name}.{tgt_suffix}",
            "perm": perm,
          }
        )

    return rules

  def _generate_script(self, rules: list[WeightRule]) -> str:
    """Generate the migration script using Adapter primitives.

    Args:
        rules: The list of mapping rules to embed in the script.

    Returns:
        The generated Python script as a string.

    Raises:
        ConfigurationError: If either ``source_adapter`` or ``target_adapter`` is unavailable.
    """
    if self.source_adapter is None or self.target_adapter is None:
      raise ConfigurationError("WeightScriptGenerator requires both source_adapter and target_adapter.")
    src_imports = "\n".join(self.source_adapter.get_weight_conversion_imports())
    tgt_imports = "\n".join(self.target_adapter.get_weight_conversion_imports())

    load_code = textwrap.indent(self.source_adapter.get_weight_load_code("input_path"), "    ")
    save_code = textwrap.indent(self.target_adapter.get_weight_save_code("converted_state", "output_path"), "    ")
    to_numpy_expr = self.source_adapter.get_tensor_to_numpy_expr("raw_val")

    rules_repr = pprint.pformat(rules, indent=4, width=100)

    return textwrap.dedent(f"""
import sys
import numpy as np
{src_imports}
{tgt_imports}

MAPPING_RULES = {rules_repr}

def permute(arr, p):
    if p: return np.transpose(arr, p)
    return arr

def migrate(input_path, output_path):
    print(f"Loading {{input_path}}...")
{load_code}

    converted_state = {{}}
    print("Transforming weights...")

    for rule in MAPPING_RULES:
        src_key = rule["src_key"]

        # Checking flat keys
        if src_key not in raw_state:
            print(f"⚠️  Missing source key: {{src_key}}")
            continue

        raw_val = raw_state[src_key]

        # Convert to NumPy
        np_val = {to_numpy_expr}

        # Permute if needed
        data = permute(np_val, rule["perm"])

        # Store for saving using target key string
        converted_state[rule["tgt_key"]] = data
        print(f"✔ {{src_key}} -> {{rule['tgt_key']}} (Shape: {{data.shape}})")

    print(f"Saving to {{output_path}}...")
{save_code}
    print("Done!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Weight Migration Script")
    parser.add_argument("input", help="Input checkpoint path")
    parser.add_argument("output", help="Output checkpoint path")
    args = parser.parse_args()
    migrate(args.input, args.output)
""").strip()


def convert_weights_between_dialects(
  source_framework: str,
  target_framework: str,
  weights: typing.Mapping[str, "DialectTensor"],
  *,
  adapt_spatial_layout: bool = True,
) -> "Result[CompilerDomainError, dict[str, DialectTensor]]":
  """Convert a parameter dictionary across `FrontendDialectContract`s via `convert_tensor_between_dialects`.

  Automatically transposes 4D convolution weights when `NCHW` and `NHWC` spatial layouts differ.

  Args:
      source_framework: Source dialect key (e.g. `'torch'`).
      target_framework: Target dialect key (e.g. `'jax'`, `'mlx'`, `'keras'`).
      weights: Mapping of parameter names to `DialectTensor` values.
      adapt_spatial_layout: Whether 4D weights are automatically transposed across `NCHW <-> NHWC`.

  Returns:
      `Ok(dict[str, DialectTensor])` or `Err(CompilerDomainError)`.
  """
  from ml_switcheroo_compiler.core.errors import BackendCapabilityFault
  from ml_switcheroo_ir import Err, Ok

  from ml_switcheroo.frameworks.dialect_contracts import (
    CapabilityKind_CORE_EAGER,
    convert_tensor_between_dialects,
    resolve_dialect_contract,
  )

  src_c = resolve_dialect_contract(source_framework)
  dst_c = resolve_dialect_contract(target_framework)
  if src_c is None or dst_c is None:
    missing = source_framework if src_c is None else target_framework
    return Err(
      BackendCapabilityFault(
        backend=missing,
        missing_capability=CapabilityKind_CORE_EAGER,
        op_type=None,
        reason=f"No FrontendDialectContract registered for '{missing}'.",
      )
    )
  out: dict[str, DialectTensor] = {}
  for name, tensor in weights.items():
    res = convert_tensor_between_dialects(src_c, dst_c, tensor, adapt_spatial_layout=adapt_spatial_layout)
    if isinstance(res, Err):
      return res
    out[name] = res.value
  return Ok(out)


def convert_module_between_dialects(
  source_framework: str,
  target_framework: str,
  src_module: "DialectModuleState",
  *,
  adapt_spatial_weights: bool = True,
) -> "Result[CompilerDomainError, DialectConversionOutput[DialectModuleState]]":
  """Convert a `DialectModuleState` across dialects via `convert_between_dialects`.

  Args:
      source_framework: Source dialect key.
      target_framework: Target dialect key.
      src_module: Source `DialectModuleState` carrying trainable params and buffers.
      adapt_spatial_weights: Whether 4D convolution weights are transposed across `NCHW <-> NHWC`.

  Returns:
      `Ok(DialectConversionOutput[DialectModuleState])` or `Err(CompilerDomainError)`.
  """
  from ml_switcheroo_compiler.core.errors import BackendCapabilityFault
  from ml_switcheroo_ir import Err

  from ml_switcheroo.frameworks.dialect_contracts import (
    CapabilityKind_CORE_EAGER,
    convert_dialect_module_state,
    resolve_dialect_contract,
  )

  src_c = resolve_dialect_contract(source_framework)
  dst_c = resolve_dialect_contract(target_framework)
  if src_c is None or dst_c is None:
    missing = source_framework if src_c is None else target_framework
    return Err(
      BackendCapabilityFault(
        backend=missing,
        missing_capability=CapabilityKind_CORE_EAGER,
        op_type=None,
        reason=f"No FrontendDialectContract registered for '{missing}'.",
      )
    )
  return convert_dialect_module_state(src_c, dst_c, src_module, adapt_spatial_weights=adapt_spatial_weights)


def convert_rng_between_dialects(
  source_framework: str,
  target_framework: str,
  seed: int,
) -> "Result[CompilerDomainError, DialectRngSeed]":
  """Convert an integer PRNG seed from `source_framework` to `target_framework` via canonical seed `Tensor`.

  Args:
      source_framework: Source dialect key.
      target_framework: Target dialect key.
      seed: Integer seed value.

  Returns:
      `Ok(DialectRngSeed)` or `Err(CompilerDomainError)`.
  """
  from ml_switcheroo_compiler.core.errors import BackendCapabilityFault
  from ml_switcheroo_ir import Err

  from ml_switcheroo.frameworks.dialect_contracts import (
    CapabilityKind_CORE_EAGER,
    DialectRngSeed,
    convert_rng_seed_between_dialects,
    resolve_dialect_contract,
  )

  src_c = resolve_dialect_contract(source_framework)
  dst_c = resolve_dialect_contract(target_framework)
  if src_c is None or dst_c is None:
    missing = source_framework if src_c is None else target_framework
    return Err(
      BackendCapabilityFault(
        backend=missing,
        missing_capability=CapabilityKind_CORE_EAGER,
        op_type=None,
        reason=f"No FrontendDialectContract registered for '{missing}'.",
      )
    )
  return convert_rng_seed_between_dialects(src_c, dst_c, DialectRngSeed(dialect=src_c.dialect_name, seed=seed))


if typing.TYPE_CHECKING:
  from ml_switcheroo_compiler.contracts.conversion_pipeline import DialectConversionOutput
  from ml_switcheroo_compiler.core.errors import CompilerDomainError
  from ml_switcheroo_ir import Result

  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import SwitcherooDomainError
  from ml_switcheroo.frameworks.dialect_contracts import DialectModuleState, DialectRngSeed, DialectTensor
