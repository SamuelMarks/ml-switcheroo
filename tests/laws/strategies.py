"""Hypothesis composite strategies for `ml-switcheroo` ADTs, typeclass witnesses, and `ProvenGraph`s."""

from __future__ import annotations

from hypothesis import strategies as st
from ml_switcheroo_ir import (
  AcyclicSortedPhase,
  DType,
  LogicalEdge,
  LogicalGraph,
  LogicalMesh,
  LogicalNode,
  PartitionSpec,
  ProvenGraph,
)
from ml_switcheroo_ir.schema.ghost import SemanticTier
from pydantic import JsonValue

from ml_switcheroo.analysis.symbol_types import (
  FunctionSymbolType,
  ModuleSymbolType,
  SymbolType,
  TensorSymbolType,
  UnknownSymbolType,
  union_symbol_types,
)
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef, OpType, PatternDef
from ml_switcheroo.core.dsl_variants import (
  ContainerType,
  DirectCallRewrite,
  ImportReq,
  InfixOpRewrite,
  InlineLambdaRewrite,
  MacroTemplateRewrite,
  PluginHookRewrite,
  SubgraphMacroRewrite,
  UnsupportedRewrite,
  VariantRewrite,
)
from ml_switcheroo.core.mlir.types import (
  ComplexType,
  FloatType,
  FunctionType,
  IntegerType,
  MLIRType,
)
from ml_switcheroo.core.mlir.types import (
  TensorType as MlirTensorType,
)
from ml_switcheroo.core.monad import DiagnosticLog
from ml_switcheroo.core.tracer import TraceEvent
from ml_switcheroo.semantics.overlay_monoid import (
  KnowledgeOverlay,
  OverlayRank,
  make_knowledge_overlay,
)
from ml_switcheroo.semantics.schema import (
  FrameworkAlias,
  FrameworkTraits,
  PluginTraits,
  StructuralTraits,
)
from ml_switcheroo.testing.fuzzer.type_parser import (
  AnyType,
  CallableType,
  DictType,
  ListType,
  NoneType,
  OptionalType,
  ParsedTypeExpr,
  PrimitiveType,
  TupleType,
  UnionType,
)
from ml_switcheroo.testing.fuzzer.type_parser import (
  TensorType as FuzzerTensorType,
)


@st.composite
def diagnostic_logs(draw: st.DrawFn) -> DiagnosticLog:
  """Generate arbitrary immutable `DiagnosticLog` instances.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `DiagnosticLog`.
  """
  diags = draw(
    st.lists(
      st.builds(
        Diagnostic,
        code=st.sampled_from(["W001", "W002", "S001", "E001"]),
        severity=st.sampled_from(list(DiagnosticSeverity)),
        message=st.sampled_from(["alpha", "beta", "gamma", "delta"]),
      ),
      max_size=3,
    )
  )
  events = draw(
    st.lists(
      st.builds(
        TraceEvent,
        id=st.sampled_from(["ev1", "ev2", "ev3"]),
        type=st.sampled_from(["phase_start", "ast_mutation"]),
        description=st.sampled_from(["hop1", "hop2", "rewrite"]),
        timestamp=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
      ),
      max_size=3,
    )
  )
  imports = draw(
    st.lists(
      st.builds(
        ImportReq,
        module=st.sampled_from(["jax.numpy", "torch", "mlx.core", "numpy"]),
        alias=st.sampled_from([None, "jnp", "mx", "np"]),
      ),
      max_size=3,
    )
  )
  return DiagnosticLog(
    diagnostics=tuple(diags),
    trace_events=tuple(events),
    required_imports=tuple(imports),
  )


@st.composite
def framework_traits_strategy(draw: st.DrawFn) -> FrameworkTraits:
  """Generate canonical `FrameworkTraits` models exercising optional, list, dict, and extra fields.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `FrameworkTraits`.
  """
  has_struct = draw(st.booleans())
  struct_val: StructuralTraits | None = None
  if has_struct:
    struct_payload: dict[str, str | dict[str, str] | list[str]] = {}
    if draw(st.booleans()):
      struct_payload["module_base"] = draw(st.sampled_from(["torch.nn.Module", "flax.nnx.Module", "keras.Layer"]))
    if draw(st.booleans()):
      struct_payload["forward_method"] = draw(st.sampled_from(["forward", "__call__", "call"]))
    if draw(st.booleans()):
      struct_payload["layer_name_rewrites"] = draw(
        st.dictionaries(st.sampled_from(["Linear", "Conv2d"]), st.sampled_from(["Dense", "Conv"]), max_size=2)
      )
    if draw(st.booleans()):
      struct_payload["impurity_methods"] = draw(
        st.lists(st.sampled_from(["add_", "mul_", "zero_"]), unique=True, max_size=2)
      )
    struct_val = StructuralTraits.model_validate(struct_payload)

  has_plug = draw(st.booleans())
  plug_val: PluginTraits | None = None
  if has_plug:
    plug_payload: dict[str, bool] = {}
    if draw(st.booleans()):
      plug_payload["has_numpy_compatible_arrays"] = draw(st.booleans())
    if draw(st.booleans()):
      plug_payload["requires_functional_state"] = draw(st.booleans())
    plug_val = PluginTraits.model_validate(plug_payload)

  alias_val = draw(
    st.one_of(
      st.none(),
      st.builds(
        FrameworkAlias,
        module=st.sampled_from(["jax.numpy", "torch", "numpy"]),
        name=st.sampled_from(["jnp", "torch", "np"]),
      ),
    )
  )
  tiers_val = draw(
    st.one_of(
      st.none(),
      st.lists(
        st.sampled_from([SemanticTier.ARRAY_API, SemanticTier.NEURAL, SemanticTier.EXTRAS]),
        unique=True,
        max_size=3,
      ),
    )
  )
  stateful_val = draw(
    st.one_of(
      st.none(),
      st.dictionaries(st.sampled_from(["method", "param"]), st.sampled_from(["apply", "variables"]), max_size=2),
    )
  )
  rng_methods = draw(st.lists(st.sampled_from(["seed", "manual_seed", "PRNGKey"]), unique=True, max_size=2))
  base = FrameworkTraits(
    extends=draw(st.sampled_from([None, "numpy", "jax"])),
    alias=alias_val,
    stateful_call=stateful_val,
    tiers=tiers_val,
    traits=struct_val,
    plugin_traits=plug_val,
  )
  dumped = base.model_dump(exclude_unset=True)
  if struct_val is None:
    dumped["traits"] = None
  if plug_val is None:
    dumped["plugin_traits"] = None
  if rng_methods:
    dumped["rng_seed_methods"] = rng_methods
  return FrameworkTraits.model_validate(dumped)


@st.composite
def knowledge_overlays(draw: st.DrawFn) -> KnowledgeOverlay:
  """Generate canonical `KnowledgeOverlay` values with overlapping operations, traits, and patterns.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `KnowledgeOverlay`.
  """
  op_names = draw(st.lists(st.sampled_from(["Abs", "Add", "Linear", "Sigmoid"]), unique=True, max_size=3))
  ops: dict[str, OperationDef] = {}
  ranks: dict[str, OverlayRank] = {}
  for name in op_names:
    std_args = draw(st.sampled_from([[], ["x"], ["x", "y"]]))
    fw = draw(st.sampled_from(["torch", "jax", "numpy"]))
    api = draw(st.sampled_from(["pkg.op_a", "pkg.op_b"]))
    tier = draw(st.sampled_from([SemanticTier.EXTRAS, SemanticTier.ARRAY_API, SemanticTier.NEURAL]))
    explicit_flag = draw(st.booleans())
    ops[name] = OperationDef(
      operation=name,
      description=f"{tier.value}:{name}",
      std_args=list(std_args),
      variants={fw: FrameworkVariant(api=api)},
    )
    ranks[name] = OverlayRank(tier=tier, explicit_overlay=explicit_flag, arity=len(std_args))

  fw_keys = draw(st.lists(st.sampled_from(["torch", "jax"]), unique=True, max_size=2))
  traits = {fw_k: draw(framework_traits_strategy()) for fw_k in fw_keys}

  pat_names = draw(st.lists(st.sampled_from(["P1", "P2", "P3"]), unique=True, max_size=2))
  patterns = tuple(PatternDef(name=p, sequence=["Conv2d", "ReLU"], replace_with=f"Fused{p}") for p in pat_names)

  templates = draw(
    st.dictionaries(
      st.sampled_from(["torch", "jax"]),
      st.dictionaries(st.sampled_from(["import", "convert"]), st.sampled_from(["a", "b"]), max_size=2),
      max_size=2,
    )
  )
  return make_knowledge_overlay(
    operations=ops,
    tier_ranks=ranks,
    framework_traits=traits,
    patterns=patterns,
    test_templates=templates,
  )


def symbol_types() -> st.SearchStrategy[SymbolType]:
  """Build a recursive Hypothesis strategy generating all 5 `SymbolType` variants.

  Returns:
      `SearchStrategy[SymbolType]`.
  """
  leaves: st.SearchStrategy[SymbolType] = st.one_of(
    st.builds(UnknownSymbolType, name=st.sampled_from(["Unknown", "CustomOpaque"])),
    st.builds(TensorSymbolType, framework=st.sampled_from(["torch", "jax", "numpy"])),
    st.builds(ModuleSymbolType, path=st.sampled_from(["torch", "torch.nn", "jax.numpy"])),
    st.builds(FunctionSymbolType, qualified_name=st.sampled_from(["torch.add", "jnp.sin"])),
  )
  return st.recursive(
    leaves,
    lambda children: st.lists(children, min_size=1, max_size=3).map(union_symbol_types),
    max_leaves=6,
  )


def parsed_type_exprs() -> st.SearchStrategy[ParsedTypeExpr]:
  """Build a recursive Hypothesis strategy generating canonical roundtrip-valid `ParsedTypeExpr` trees.

  Returns:
      `SearchStrategy[ParsedTypeExpr]`.
  """
  leaves: st.SearchStrategy[ParsedTypeExpr] = st.one_of(
    st.just(AnyType()),
    st.just(NoneType()),
    st.just(CallableType()),
    st.builds(PrimitiveType, name=st.sampled_from(["int", "float", "str", "bool", "DType"])),
    st.builds(
      FuzzerTensorType,
      dims=st.one_of(
        st.none(),
        st.lists(st.sampled_from(["B", "N", "C", "H"]), min_size=1, max_size=3).map(tuple),
      ),
    ),
  )

  def _expand(children: st.SearchStrategy[ParsedTypeExpr]) -> st.SearchStrategy[ParsedTypeExpr]:
    """Construct compound `ParsedTypeExpr` branches from `children`.

    Args:
        children: Inner strategy for recursive child expressions.

    Returns:
        Compound `SearchStrategy[ParsedTypeExpr]`.
    """
    return st.one_of(
      st.builds(OptionalType, inner=children),
      st.builds(ListType, inner=children),
      st.builds(DictType, key_type=children, value_type=children),
      st.builds(
        TupleType,
        elements=st.lists(children, min_size=1, max_size=3).map(tuple),
        variadic=st.booleans(),
      ),
      st.builds(
        UnionType,
        types=st.lists(
          children.filter(lambda item: not isinstance(item, UnionType)),
          min_size=2,
          max_size=3,
        ).map(tuple),
      ),
    )

  return st.recursive(leaves, _expand, max_leaves=8)


def mlir_types() -> st.SearchStrategy[MLIRType]:
  """Build a recursive Hypothesis strategy generating canonical roundtrip-valid `MLIRType` trees.

  Returns:
      `SearchStrategy[MLIRType]`.
  """
  int_types = st.builds(IntegerType, width=st.sampled_from([1, 8, 16, 32, 64]))
  float_types = st.builds(FloatType, name=st.sampled_from(["f16", "bf16", "f32", "f64"]))
  complex_types = st.builds(ComplexType, element_type=float_types)
  scalar_types: st.SearchStrategy[MLIRType] = st.one_of(int_types, float_types, complex_types)

  dim_strategy: st.SearchStrategy[int | str] = st.one_of(
    st.integers(min_value=1, max_value=64),
    st.sampled_from(["?", "B", "N", "D"]),
  )
  tensor_types: st.SearchStrategy[MLIRType] = st.builds(
    MlirTensorType,
    element_type=scalar_types,
    shape=st.one_of(st.none(), st.lists(dim_strategy, min_size=0, max_size=3).map(tuple)),
  )
  non_fn_types: st.SearchStrategy[MLIRType] = st.one_of(scalar_types, tensor_types)
  fn_types: st.SearchStrategy[MLIRType] = st.builds(
    FunctionType,
    inputs=st.lists(non_fn_types, min_size=0, max_size=3),
    results=st.lists(non_fn_types, min_size=0, max_size=2),
  )
  return st.one_of(non_fn_types, fn_types)


def variant_rewrites() -> st.SearchStrategy[VariantRewrite]:
  """Build a Hypothesis strategy covering all 7 closed `VariantRewrite` sum variants.

  Returns:
      `SearchStrategy[VariantRewrite]`.
  """
  arg_map = st.one_of(
    st.none(),
    st.dictionaries(st.sampled_from(["x", "y", "axis"]), st.sampled_from(["input", "other", "dim"]), max_size=2),
  )
  imports = st.lists(st.sampled_from(["jax.numpy", "torch", "numpy"]), max_size=2).map(tuple)
  macro_node: st.SearchStrategy[dict[str, JsonValue]] = st.fixed_dictionaries(
    {
      "id": st.sampled_from(["n1", "n2"]),
      "op": st.sampled_from(["Mul", "Sigmoid"]),
      "args": st.just({"x": "x"}),
    }
  )
  return st.one_of(
    st.builds(
      DirectCallRewrite,
      api=st.sampled_from(["torch.add", "jnp.sin", "mx.abs"]),
      args=arg_map,
      pack_as=st.sampled_from([ContainerType.TUPLE, ContainerType.LIST]),
      required_imports=imports,
    ),
    st.builds(
      InfixOpRewrite,
      operator=st.sampled_from(["+", "-", "*", "@"]),
      args=arg_map,
      required_imports=imports,
    ),
    st.builds(
      InlineLambdaRewrite,
      lambda_source=st.sampled_from(["lambda x: x + 1", "lambda x, y: x * y"]),
      args=arg_map,
      required_imports=imports,
    ),
    st.builds(
      MacroTemplateRewrite,
      macro_template=st.sampled_from(["{x} * jax.nn.sigmoid({x})", "jnp.asarray({x})"]),
      args=arg_map,
      required_imports=imports,
    ),
    st.builds(
      PluginHookRewrite,
      plugin_name=st.sampled_from([" custom_hook ", "device_allocator", "io_handler"]).map(str.strip),
      api=st.sampled_from([None, "jnp.add"]),
      args=arg_map,
      required_imports=imports,
    ),
    st.builds(
      SubgraphMacroRewrite,
      graph_nodes=st.lists(macro_node, min_size=1, max_size=2).map(tuple),
      output_node=st.sampled_from([None, "n1"]),
      required_imports=imports,
    ),
    st.builds(
      UnsupportedRewrite,
      missing_message=st.sampled_from([None, "Not supported on target backend"]),
    ),
  )


@st.composite
def proven_acyclic_graphs(draw: st.DrawFn) -> ProvenGraph[AcyclicSortedPhase]:
  """Generate arbitrary valid `ProvenGraph[AcyclicSortedPhase]` DAGs with dead/duplicate candidates.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `ProvenGraph[AcyclicSortedPhase]`.
  """
  num_ops = draw(st.integers(min_value=1, max_value=4))
  nodes: dict[str, LogicalNode] = {
    "x": LogicalNode(
      id="x",
      op_type="Input",
      shape_metadata=(2, 4),
      dtype=DType.float32,
      attributes={"role": "input"},
      sharding=PartitionSpec(axes=("data", None)),
    )
  }
  edges: list[LogicalEdge] = []
  available_sources: list[str] = ["x"]

  for idx in range(num_ops):
    nid = f"n{idx}"
    op_kind = draw(st.sampled_from(["Relu", "Sigmoid", "Neg", "Abs"]))
    src_id = draw(st.sampled_from(available_sources))
    nodes[nid] = LogicalNode(
      id=nid,
      op_type=op_kind,
      shape_metadata=(2, 4),
      dtype=DType.float32,
      attributes={"stage": str(idx)},
      inputs=[src_id],
    )
    edges.append(LogicalEdge(source=src_id, target=nid))
    available_sources.append(nid)

  last_op = available_sources[-1]
  nodes["out"] = LogicalNode(
    id="out",
    op_type="Output",
    shape_metadata=(2, 4),
    dtype=DType.float32,
    attributes={"role": "output"},
    inputs=[last_op],
  )
  edges.append(LogicalEdge(source=last_op, target="out"))

  graph = LogicalGraph(
    name="LawDAG",
    nodes=nodes,
    edges=edges,
    inputs=["x"],
    outputs=["out"],
    mesh=LogicalMesh(shape={"data": 2}),
  )
  ordered = tuple(nodes[k] for k in ["x", *(f"n{i}" for i in range(num_ops)), "out"])
  return ProvenGraph(graph=graph, ordered_nodes=ordered)


__all__ = [
  "OpType",
  "VariantRewrite",
  "diagnostic_logs",
  "framework_traits_strategy",
  "knowledge_overlays",
  "mlir_types",
  "parsed_type_exprs",
  "proven_acyclic_graphs",
  "symbol_types",
  "variant_rewrites",
]
