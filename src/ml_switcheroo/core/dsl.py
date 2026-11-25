"""Operation Definition Language (ODL) Schema.

This module defines the Pydantic models used to validate the input (e.g. YAML)
for defining new operations. It represents the source of truth for generating
new operation definitions in the codebase, enforcing schema validity before
AST injection occurs.

It defines the structure for:

- Parameters (types, constraints, shapes, dtypes).
- Variants (framework implementations).
- Plugins (scaffolding logic).
- Operations (abstract definitions).
- **Patterns**: Graph fusion rules.
"""

import typing
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, model_validator

from ml_switcheroo.core.dsl_variants import (
  ContainerType as ContainerType,
)
from ml_switcheroo.core.dsl_variants import (
  DirectCallRewrite as DirectCallRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  ImportReq as ImportReq,
)
from ml_switcheroo.core.dsl_variants import (
  InfixOpRewrite as InfixOpRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  InlineLambdaRewrite as InlineLambdaRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  MacroTemplateRewrite as MacroTemplateRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  PluginHookRewrite as PluginHookRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  RawVariantFields,
  fold_variant_rewrite_to_fields,
  parse_variant_rewrite,
)
from ml_switcheroo.core.dsl_variants import (
  Rule as Rule,
)
from ml_switcheroo.core.dsl_variants import (
  SubgraphMacroRewrite as SubgraphMacroRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  UnsupportedRewrite as UnsupportedRewrite,
)
from ml_switcheroo.core.dsl_variants import (
  VariantRewrite as VariantRewrite,
)
from ml_switcheroo.enums import LogicOp as LogicOp


class OpType(str, Enum):
  """Classification of the operation's syntactic usage."""

  FUNCTION = "function"
  CONTEXT = "context"
  DECORATOR = "decorator"
  ATTRIBUTE = "attribute"
  CLASS = "class"
  MACRO_GRAPH = "macro_graph"


class ParameterDef(BaseModel):
  """Definition of a single argument in an abstract operation signature.

  Updated to support semantic constraints (min, max, options), tensor properties
  (rank, dtype, shape), and function signature attributes (variadic, kind) to
  guide fuzzing and validation logic.
  """

  name: str = Field(..., description="Argument name (e.g. 'dim').")
  type: str | None = Field("Any", description="Type hint string (e.g. 'int', 'Tensor').")
  doc: str | None = Field(None, description="Argument docstring explanation.")

  # --- Feature: Rich Defaults ---
  default: JsonValue = Field(
    None,
    description="Default value. Supports primitives (int, float, bool, str) and containers (list, dict, None).",
  )

  # --- Feature: Semantic Constraints (Bounds Checking) ---
  min: float | None = Field(None, description="Minimum numeric value (inclusive).")
  max: float | None = Field(None, description="Maximum numeric value (inclusive).")
  options: list[str | int | float | bool] | None = Field(
    None, description="List of allowed discrete values (Enumeration)."
  )

  # --- Feature: Tensor Constraints (Limitation #1 & #2 Implementation) ---
  rank: int | None = Field(
    None,
    description="Required tensor rank (e.g. 4 for NCHW inputs). If None, rank is arbitrary.",
  )
  dtype: str | None = Field(
    None,
    description="Required NumPy-style dtype for tensor inputs (e.g. 'int64', 'bool', 'float32').",
  )

  # --- Feature: Symbolic Dimensions (Limitation #3 Implementation) ---
  shape_spec: str | None = Field(
    None,
    description="Symbolic shape string indicating dimension relationships (e.g. '[B, N, C]').",
  )

  # --- Feature: Signature Structure (Limitation #8 Implementation) ---
  is_variadic: bool = Field(
    False,
    description="If True, this parameter accepts variable arguments (*args). Useful for ops like `max(*tensors)` or `cat(tensors)`.",
  )
  kind: str = Field(
    "positional_or_keyword",
    description="Parameter kind: 'positional_only', 'keyword_only', 'var_positional', etc.",
  )


class FrameworkVariant(BaseModel):
  """Configuration for how a specific framework implements an operation.

  Defines the API endpoint, argument mappings, required imports, versioning
  constraints, and the canonical ``VariantRewrite`` closed sum-type witness.
  """

  model_config = ConfigDict(populate_by_name=True, extra="allow")
  _rewrite: VariantRewrite = PrivateAttr(default_factory=UnsupportedRewrite)

  @model_validator(mode="before")
  @classmethod
  def _normalize_legacy_aliases(
    cls,
    data: dict[str, JsonValue] | typing.Mapping[str, JsonValue] | "FrameworkVariant",
  ) -> dict[str, JsonValue] | typing.Mapping[str, JsonValue] | "FrameworkVariant":
    """Normalize legacy snapshot/overlay keys onto canonical ``FrameworkVariant`` fields.

    Args:
        data: Raw input mapping or ``FrameworkVariant`` instance.

    Returns:
        Normalized mapping or ``FrameworkVariant`` instance.
    """
    if not isinstance(data, dict):
      return data
    normalized = dict(data)
    if "imports" in normalized and "required_imports" not in normalized and normalized["imports"] is not None:
      normalized["required_imports"] = normalized.pop("imports")
    if (
      "output_select" in normalized
      and "output_select_index" not in normalized
      and normalized["output_select"] is not None
    ):
      normalized["output_select_index"] = normalized.pop("output_select")
    if "rule" in normalized and "dispatch_rules" not in normalized and normalized["rule"] is not None:
      normalized["dispatch_rules"] = normalized.pop("rule")
    if (
      "replace_With_graph" in normalized
      and "replace_with_graph" not in normalized
      and normalized["replace_With_graph"] is not None
    ):
      normalized["replace_with_graph"] = normalized.pop("replace_With_graph")
    return normalized

  @model_validator(mode="after")
  def _validate_and_bind_rewrite(self) -> "FrameworkVariant":
    """Parse flat ODL fields into a canonical ``VariantRewrite`` sum-type member.

    Returns:
        Validated ``FrameworkVariant`` with ``_rewrite`` populated.
    """
    self._rewrite = parse_variant_rewrite(
      RawVariantFields(
        api=self.api,
        args=self.args,
        arg_values=self.arg_values,
        kwargs_map=self.kwargs_map,
        inject_args=self.inject_args,
        inject_defaults=self.inject_defaults,
        casts=self.casts,
        requires_plugin=self.requires_plugin,
        dispatch_rules=tuple(self.dispatch_rules),
        pack_to_tuple=self.pack_to_tuple,
        pack_as=self.pack_as,
        layout_map=self.layout_map,
        transformation_type=self.transformation_type,
        operator=self.operator,
        macro_template=self.macro_template,
        output_select_index=self.output_select_index,
        output_cast=self.output_cast,
        min_version=self.min_version,
        max_version=self.max_version,
        required_imports=tuple(self.required_imports),
        missing_message=self.missing_message,
        replace_with_graph=self.replace_with_graph,
      )
    )
    return self

  @property
  def rewrite(self) -> VariantRewrite:
    """Return the canonical closed ``VariantRewrite`` ADT for this variant.

    Returns:
        Validated ``VariantRewrite`` sum-type member.
    """
    return self._rewrite

  @classmethod
  def from_rewrite(cls, rewrite: VariantRewrite) -> "FrameworkVariant":
    """Construct a lossless ``FrameworkVariant`` from a ``VariantRewrite`` ADT.

    Args:
        rewrite: Closed ``VariantRewrite`` variant instance.

    Returns:
        Validated ``FrameworkVariant`` instance.
    """
    return cls.model_validate(fold_variant_rewrite_to_fields(rewrite))

  api: str | None = Field(
    None,
    description="The fully qualified API path (e.g. 'torch.nn.functional.log_softmax'). If None, implies explicit lack of support unless a plugin handles it.",
  )
  op_type: OpType | None = Field(
    None, description="Variant-specific op_type override. If set, overrides the global op_type for this framework."
  )
  args: dict[str, str | float | int | None] | None = Field(
    None,
    description="Mapping from Standard Argument Name to Framework Argument Name. If value is null, argument is dropped.",
  )
  arg_values: dict[str, dict[str, JsonValue] | JsonValue] = Field(
    default_factory=dict,
    description="Map of {StandardArg: {SourceValue: TargetCode}} for enums, OR {StandardArg: TargetCode} for constant injection.",
  )
  kwargs_map: dict[str, str | None] = Field(
    default_factory=dict,
    description="Mapping for specific keys within a **kwargs expansion. Values can be null to drop the key.",
  )
  inject_args: dict[str, JsonValue] = Field(
    default_factory=dict,
    description="Dictionary of new arguments to inject with fixed default values (supports primitives and complex types).",
  )
  inject_defaults: bool = Field(
    default=True,
    description="If False, standard argument default values are not injected as keyword arguments during normalization.",
  )

  casts: dict[str, str] | None = Field(
    None, description="Mapping of argument names to target types (e.g. {'x': 'int32'})."
  )
  requires_plugin: str | None = Field(None, description="Name of a registered plugin hook to handle translation.")

  # --- Feature: Conditional Dispatch ---
  dispatch_rules: list[Rule] = Field(
    default_factory=list,
    description="List of conditional rules to switch APIs based on argument values at runtime.",
  )

  # --- Feature: Argument Packing (Star-Args) ---
  pack_to_tuple: str | None = Field(
    None,
    description="If set (e.g. 'axes'), collects variadic positional args into a container argument.",
  )
  pack_as: ContainerType = Field(
    ContainerType.TUPLE,
    description="Container type to use for packing ('Tuple' or 'List'). Defaults to Tuple.",
  )

  # --- Feature: Tensor Layout Permutation ---
  layout_map: dict[str, str] | None = Field(
    None,
    description="Map of arguments (or 'return') to layout transformation strings (e.g., {'x': 'NCHW->NHWC'}). Engine automatically injects permutation calls to match target layout expected by this API variant.",
  )

  # --- Transformation Logic ---
  transformation_type: str | None = Field(
    None, description="Rewrite mode (e.g. 'infix', 'inline_lambda', 'strip_context')."
  )
  operator: str | None = Field(None, description="Infix operator symbol if transformation_type='infix' (e.g. '+').")

  # --- Feature: Composite Operations (Macros) ---
  macro_template: str | None = Field(
    None,
    description="Python expression template string for composite operations. Use standard argument names as placeholders (e.g. '{x} * jax.nn.sigmoid({x})').",
  )

  # --- Output Destructuring and Adaptation ---
  output_select_index: int | None = Field(
    None,
    description="Integer index to extract from a tuple return value (e.g. 0). Structured replacement for deprecated `output_adapter`.",
  )

  # --- Feature: Output Dtype Casting (Limitation 12) ---
  output_cast: str | None = Field(
    None,
    description="Optional string representing the target dtype for the output. Wraps result in .astype(...). Example: 'jnp.int64' or 'torch.long'.",
  )

  # --- Feature: Environment Configuration ---
  min_version: str | None = Field(None, description="Minimum supported version of the framework logic.")
  max_version: str | None = Field(None, description="Maximum supported version before breaking changes occurred.")

  # --- Feature: Dynamic Import Aliasing (Limitation 13) ---
  required_imports: list[str | ImportReq] = Field(
    default_factory=list,
    description="List of imports. Supports simple strings ('import cv2') or structured dicts ({'module': 'numpy', 'alias': 'np'}).",
  )

  missing_message: str | None = Field(
    None, description="Custom error message to display if this mapping fails or is missing."
  )
  replace_with_graph: list[dict[str, JsonValue]] | None = Field(
    None, description="List of nodes defining a subgraph replacement for macro_graph operations."
  )


class PluginType(str, Enum):
  """Enumeration of supported plugin structures to generate."""

  CALL = "call_transform"
  BLOCK = "block_transform"


class PluginScaffoldDef(BaseModel):
  """Metadata for generating a new Python plugin file."""

  name: str = Field(..., description="Unique hook name (e.g. 'shard_map_rewriter').")
  type: PluginType = Field(PluginType.CALL, description="Type of AST node the plugin targets.")
  doc: str = Field("Auto-generated plugin.", description="Docstring for the generated function.")
  rules: list[Rule] = Field(
    default_factory=list,
    description="List of conditional dispatch rules to compile into the plugin.",
  )

  # --- Feature: Auto-Wire ---
  auto_wire: dict[str, JsonValue] = Field(
    default_factory=dict,
    description="Dictionary defining Semantic Operations to be automatically injected via the plugin itself. Matches the structure of an ODL OperationDef JSON.",
  )


class PatternDef(BaseModel):
  """Definition of a subgraph pattern for Graph Fusion."""

  name: str = Field(..., description="Name of the pattern (e.g., 'ConvBNReLU').")
  sequence: list[str] = Field(..., description="Ordered list of Operation Kinds (e.g. ['Conv2d', 'BatchNorm', 'ReLU']).")
  replace_with: str = Field(..., description="The target Operation Kind to substitute (e.g. 'FusedConvBlock').")
  description: str | None = Field(None, description="Optional description of the fusion pattern.")


class OperationDef(BaseModel):
  """Top-level definition of a new Abstract Operation.

  Contains the semantic signature, documentation, framework implementations,
  and metadata for verification, fuzzing, and documentation generation.
  """

  model_config = ConfigDict(populate_by_name=True, extra="allow")

  operation: str = Field(..., description="The PascalCase abstract name (e.g. 'LogSoftmax').")
  description: str = Field(default="", description="Docstring summary of what the operation does.")
  metadata: dict[str, JsonValue] = Field(
    default_factory=dict,
    description="Structured operation metadata (e.g. {'target_type': 'Float32'}).",
  )
  is_internal: bool = Field(
    default=False,
    alias="_is_internal",
    description="Whether this operation originates from internal bootstrap defaults.",
  )

  state_semantics: str | None = Field(
    None, description="State semantics (e.g. 'pure' or 'stateful') as per the ODL specification."
  )

  # --- Feature: Operation Type ---
  # Classifies the op usage pattern (Function call, Context Manager, etc.)
  op_type: OpType = Field(OpType.FUNCTION, description="Syntactic type: function, context, decorator, attribute, class.")

  std_args: list[str | ParameterDef] = Field(default_factory=list, description="List of standardized arguments.")
  variants: dict[str, FrameworkVariant | None] = Field(
    ...,
    description="Map of framework keys (e.g. 'torch') to their implementation details.",
  )
  scaffold_plugins: list[PluginScaffoldDef] = Field(
    default_factory=list, description="List of plugins to scaffold in the source tree."
  )

  # --- Feature: Return Type & Side Effects ---
  return_type: str | None = Field("Any", description="Type hint for return value (e.g. 'Tensor').")
  is_inplace: bool = Field(False, description="If True, op mutates the first argument.")

  # --- Feature: Verification Configuration ---
  test_rtol: float = Field(1e-3, description="Relative tolerance for numerical equivalence tests.")
  test_atol: float = Field(1e-4, description="Absolute tolerance for numerical equivalence tests.")

  # New Feature: Mode
  verification_mode: typing.Literal["approx", "exact"] = Field(
    "approx", description="Verification mode. 'approx' uses np.allclose (fuzzy). 'exact' uses np.array_equal (equality)."
  )

  skip_fuzzing: bool = Field(False, description="If True, excludes this operation from automated fuzzing.")
  nondeterministic: bool = Field(
    False,
    description="If True, output varies between runs (e.g. random ops), relaxing exact match checks.",
  )
  differentiable: bool = Field(True, description="If True, the operation supports automatic differentiation.")

  # --- Feature: Documentation & Constraints ---
  documentation_url: str | None = Field(None, description="URL to the official standard documentation for this op.")
  device_constraints: list[str] = Field(default=["cpu", "gpu"], description="List of supported hardware devices.")
  output_shape_calc: str | None = Field(None, description="Lambda string to calculate output shape from input shape.")

  # --- Feature: Cost Complexity (Limitation 19) ---
  complexity: str | None = Field(None, description="Time complexity string (e.g. 'O(N^2)').")
  sharding_supported: bool = Field(
    False, description="If True, the operation natively supports distributed sharding or can be wrapped."
  )
