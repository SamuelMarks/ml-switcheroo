"""Hypothesis composite strategies for `ml-switcheroo` ADTs, typeclass witnesses, and cumulative proofs."""

from __future__ import annotations

import typing
from pathlib import Path

from hypothesis import strategies as st
from ml_ecosystem_snapshots import (
  CExtensionParseFault,
  ComplianceThresholdFault,
  DeterminismLeakFault,
  DeterministicSnapshotPhase,
  EnvelopeAndHydratedPhase,
  EnvelopeValidPhase,
  FullyCertifiedSnapshotPhase,
  GroundingBatchFault,
  HydrationBatchFault,
  IdentifierValidationFault,
  IntrospectionFault,
  OfflineNetworkFault,
  ProvenSnapshot,
  SnapshotDomainError,
  SnapshotEnvelopeFault,
  SnapshotNotFoundFault,
  UpstreamIrFault,
  certify_snapshot_pipeline,
  prove_envelope_valid,
  upgrade_to_deterministic,
  upgrade_to_hydrated,
)
from ml_ecosystem_snapshots.models import GhostPythonRef, SnapshotEnvelope
from ml_switcheroo_compiler.backends.op_adt import (
  ActivationKind,
  ActivationOp,
  BinaryMathKind,
  BinaryMathOp,
  CanonicalOp,
  CreationKind,
  CreationOp,
  FlipOp,
  ReductionKind,
  ReductionOp,
  ReshapeOp,
  SoftmaxOp,
  TransposeOp,
  UnaryMathKind,
  UnaryMathOp,
  WhereSelectOp,
)
from ml_switcheroo_compiler.core.errors import (
  ArchiveCodecFault,
  AutodiffFault,
  BackendCapabilityFault,
  BackendEmitFault,
  CapabilityKind,
  CompilerDomainError,
  DistributedTopologyFault,
  FrontendLiftFault,
  InterpreterEvalFault,
  InvariantViolationFault,
  IrUpstreamFault,
  PassExecutionFault,
  ShapeDTypeFault,
  VerificationError,
  VerificationFailureKind,
)
from ml_switcheroo_ir import (
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  AcyclicSortedPhase,
  CodecError,
  DType,
  FullyVerifiedPhase,
  GraphCycleDiagnosticError,
  GroundingAuditBatchError,
  GroundingDiagnostic,
  IdentifierKind,
  IdentifierParseError,
  IrCodecDecodeError,
  IrDomainError,
  LogicalEdge,
  LogicalGraph,
  LogicalMesh,
  LogicalNode,
  NodeId,
  NonEmpty,
  Ok,
  OpName,
  PartitionSpec,
  Polynomial,
  ProvenGraph,
  SchemaValidationBatchError,
  ShapeUnificationError,
  ShardingValidationBatchError,
  SymBinaryOp,
  SymConst,
  SymExpr,
  SymPiecewise,
  SymUnaryOp,
  SymVar,
  TranslationIsoError,
  Valid,
  prove_fully_verified,
  upgrade_to_schema_valid,
  upgrade_to_sharding_valid,
)
from ml_switcheroo_ir.schema.ghost import SemanticTier
from ml_switcheroo_ir.shapes import POLYNOMIAL_SEMIRING
from ml_switcheroo_ir.validation.core import ValidationError
from pydantic import JsonValue

from ml_switcheroo.analysis.symbol_types import (
  SymbolType,
  TopSymbolType,
  UnknownSymbolType,
  make_function_symbol_type,
  make_module_symbol_type,
  make_tensor_symbol_type,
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
from ml_switcheroo.errors import (
  BatchDomainFault,
  CliConfigurationFault,
  CompilerDomainFault,
  CstSyntaxFault,
  DialectCapabilityFault,
  IrDomainFault,
  OnnxIngestionFault,
  PluginExecutionFault,
  SemanticLookupFault,
  SnapshotDomainFault,
  SwitcherooDomainError,
  VerificationDivergenceFault,
  WeightConversionFault,
)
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

_A = typing.TypeVar("_A")

CumulativeProvenGraph: typing.TypeAlias = (
  ProvenGraph[AcyclicSortedPhase]
  | ProvenGraph[AcyclicAndSchemaPhase]
  | ProvenGraph[AcyclicSchemaShardingPhase]
  | ProvenGraph[FullyVerifiedPhase]
)

CumulativeProvenSnapshot: typing.TypeAlias = (
  ProvenSnapshot[EnvelopeValidPhase]
  | ProvenSnapshot[EnvelopeAndHydratedPhase]
  | ProvenSnapshot[DeterministicSnapshotPhase]
  | ProvenSnapshot[FullyCertifiedSnapshotPhase]
)


def non_empty_lists(elem_strategy: st.SearchStrategy[_A], max_tail: int = 3) -> st.SearchStrategy[NonEmpty[_A]]:
  """Build a Hypothesis strategy generating `NonEmpty[_A]` collections.

  Args:
      elem_strategy: Strategy producing individual elements of type `_A`.
      max_tail: Maximum number of tail elements after `head`.

  Returns:
      `SearchStrategy[NonEmpty[_A]]`.
  """
  return st.builds(
    NonEmpty,
    head=elem_strategy,
    tail=st.lists(elem_strategy, min_size=0, max_size=max_tail).map(tuple),
  )


def ir_domain_errors() -> st.SearchStrategy[IrDomainError]:
  """Build a Hypothesis strategy covering all 8 `IrDomainError` variants.

  Returns:
      `SearchStrategy[IrDomainError]`.
  """
  val_errs = st.builds(
    ValidationError,
    node_id=st.sampled_from(["n0", "n1", "x"]),
    attribute=st.sampled_from(["dtype", "shape", "sharding"]),
    message=st.sampled_from(["missing attribute", "invalid axis"]),
  )
  ground_diags = st.builds(
    GroundingDiagnostic,
    field=st.sampled_from(["torch.Foo", "jax.bar"]),
    node_id=st.sampled_from(["n0", "n1"]),
    message=st.sampled_from(["ungrounded symbol", "missing op"]),
  )
  codec_errs = st.builds(
    CodecError,
    path=st.sampled_from([("$",), ("nodes", "n0")]),
    expected=st.sampled_from(["object", "str"]),
    actual_description=st.sampled_from(["int", "null"]),
    message=st.sampled_from(["decode failed", "unexpected wire payload"]),
  )
  return st.one_of(
    st.builds(
      IdentifierParseError,
      kind=st.sampled_from(list(IdentifierKind)),
      raw_value=st.sampled_from(["", "bad id"]),
      reason=st.sampled_from(["empty identifier", "whitespace"]),
    ),
    st.builds(
      GraphCycleDiagnosticError,
      cycle_nodes=st.just((NodeId("a"), NodeId("b"))),
      message=st.sampled_from(["cycle detected", "back-edge a->b"]),
    ),
    st.builds(SchemaValidationBatchError, diagnostics=non_empty_lists(val_errs, max_tail=2)),
    st.builds(ShardingValidationBatchError, diagnostics=non_empty_lists(val_errs, max_tail=2)),
    st.builds(GroundingAuditBatchError, diagnostics=non_empty_lists(ground_diags, max_tail=2)),
    st.builds(
      TranslationIsoError,
      op_name=st.sampled_from(["Conv", "Add"]),
      direction=st.sampled_from(["forward", "backward"]),
      parameter=st.sampled_from(["weight", "axis", None]),
      reason=st.sampled_from(["rank mismatch", "missing key"]),
    ),
    st.builds(IrCodecDecodeError, codec_error=codec_errs),
    st.builds(
      ShapeUnificationError,
      lhs=st.sampled_from([2, 4]),
      rhs=st.sampled_from([3, 8]),
      reason=st.sampled_from(["2 != 3", "volume mismatch"]),
    ),
  )


def snapshot_domain_errors() -> st.SearchStrategy[SnapshotDomainError]:
  """Build a Hypothesis strategy covering all 11 `SnapshotDomainError` variants.

  Returns:
      `SearchStrategy[SnapshotDomainError]`.
  """
  return st.one_of(
    st.builds(
      SnapshotNotFoundFault,
      target=st.sampled_from(["torch", "jax"]),
      version=st.sampled_from([None, "2.0"]),
      searched_paths=st.sampled_from([(), ("/tmp/snaps",)]),
    ),
    st.builds(
      SnapshotEnvelopeFault,
      reason=st.sampled_from(["bad envelope", "missing target"]),
      schema_version=st.sampled_from([None, "0.0"]),
      details=st.sampled_from([(), ("d1",)]),
    ),
    st.builds(
      IdentifierValidationFault,
      field=st.sampled_from(["framework_id", "api_path"]),
      raw_value=st.sampled_from(["!", ""]),
      reason=st.sampled_from(["invalid char", "empty"]),
    ),
    st.builds(
      HydrationBatchFault,
      category=st.sampled_from(["neural", "array_api"]),
      reasons=non_empty_lists(st.sampled_from(["bad param", "missing kind"]), max_tail=2),
    ),
    st.builds(
      DeterminismLeakFault,
      leaked_addresses=st.sampled_from([("0xdeadbeef",), ()]),
      stub_syntax_errors=st.sampled_from([(), ("line 1: syntax error",)]),
    ),
    st.builds(
      IntrospectionFault,
      module_path=st.sampled_from(["torch.nn", "jax.numpy"]),
      symbol_name=st.sampled_from(["Linear", "add"]),
      reason=st.sampled_from(["import failed", "not callable"]),
    ),
    st.builds(
      CExtensionParseFault,
      signature_text=st.sampled_from(["foo(", "bar["]),
      offset=st.sampled_from([0, 3]),
      reason=st.sampled_from(["unclosed paren", "bad token"]),
    ),
    st.builds(
      ComplianceThresholdFault,
      actual_score=st.sampled_from([50.0, 75.5]),
      required_score=st.just(100.0),
      missing_symbols=st.sampled_from([("foo",), ("bar", "baz")]),
    ),
    st.builds(
      GroundingBatchFault,
      ungrounded_ops=non_empty_lists(st.sampled_from(["torch.missing", "jax.missing"]), max_tail=2),
    ),
    st.builds(
      OfflineNetworkFault,
      url=st.sampled_from(["https://example.com/snap.json"]),
      operation=st.sampled_from(["fetch", "sync"]),
    ),
    st.builds(UpstreamIrFault, ir_error=ir_domain_errors()),
  )


def compiler_domain_errors() -> st.SearchStrategy[CompilerDomainError]:
  """Build a Hypothesis strategy covering all 12 `CompilerDomainError` variants.

  Returns:
      `SearchStrategy[CompilerDomainError]`.
  """
  codec_errs = st.builds(
    CodecError,
    path=st.just(("archive",)),
    expected=st.just("header"),
    actual_description=st.just("eof"),
    message=st.sampled_from(["corrupt archive", "bad magic"]),
  )
  return st.one_of(
    st.builds(IrUpstreamFault, ir_error=ir_domain_errors()),
    st.builds(
      FrontendLiftFault,
      source_span=st.sampled_from([None, (1, 4)]),
      node_type=st.sampled_from(["Call", "For"]),
      reason=st.sampled_from(["unsupported syntax", "dynamic call"]),
    ),
    st.builds(
      PassExecutionFault,
      pass_name=st.sampled_from(["cse", "dce"]),
      node_id=st.sampled_from([None, NodeId("n0")]),
      op_type=st.sampled_from([None, OpName("Add")]),
      reason=st.sampled_from(["pass failed", "invariant mismatch"]),
    ),
    st.builds(
      ShapeDTypeFault,
      node_id=st.sampled_from([None, NodeId("n0")]),
      op_type=st.sampled_from([None, OpName("MatMul")]),
      expected=st.sampled_from(["(2, 4)", "float32"]),
      actual=st.sampled_from(["(3, 4)", "int64"]),
      reason=st.sampled_from(["shape mismatch", "dtype mismatch"]),
    ),
    st.builds(
      AutodiffFault,
      mode=st.sampled_from(["jvp", "vjp", "grad", "jacobian"]),
      op_type=st.sampled_from([None, OpName("Custom")]),
      node_id=st.sampled_from([None, NodeId("n0")]),
      reason=st.sampled_from(["no derivative rule", "non-differentiable"]),
    ),
    st.builds(
      BackendCapabilityFault,
      backend=st.sampled_from(["webgpu", "wasm"]),
      missing_capability=st.sampled_from(list(CapabilityKind)),
      op_type=st.sampled_from([None, OpName("FFT")]),
      reason=st.sampled_from(["missing capability", "unsupported target"]),
    ),
    st.builds(
      BackendEmitFault,
      backend=st.sampled_from(["webgpu", "cpp"]),
      node_id=st.sampled_from([None, NodeId("n0")]),
      op_type=st.sampled_from([None, OpName("Add")]),
      reason=st.sampled_from(["shader emit error", "syntax error"]),
    ),
    st.builds(
      InterpreterEvalFault,
      node_id=st.sampled_from([None, NodeId("n0")]),
      op_type=st.sampled_from([None, OpName("Div")]),
      reason=st.sampled_from(["division by zero", "missing input"]),
    ),
    st.builds(
      DistributedTopologyFault,
      mesh_axes=st.sampled_from([("dp",), ("dp", "tp")]),
      reason=st.sampled_from(["axis not divisible", "unknown mesh axis"]),
    ),
    st.builds(ArchiveCodecFault, codec_error=codec_errs),
    st.builds(
      InvariantViolationFault,
      subsystem=st.sampled_from(["tracer", "evaluator"]),
      invariant=st.sampled_from(["non_empty_tape", "valid_rank"]),
      context=st.sampled_from(["pop", "reshape"]),
    ),
    st.builds(
      VerificationError,
      kind=st.sampled_from(list(VerificationFailureKind)),
      workload=st.sampled_from(["Linear", "Conv2d"]),
      dialect_or_backend=st.sampled_from(["jax", "webgpu"]),
      reason=st.sampled_from(["non-finite output", "drift"]),
    ),
  )


def switcheroo_domain_errors() -> st.SearchStrategy[SwitcherooDomainError]:
  """Build a Hypothesis strategy covering all 12 `SwitcherooDomainError` variants (including `BatchDomainFault`).

  Returns:
      `SearchStrategy[SwitcherooDomainError]`.
  """
  atomic_faults: st.SearchStrategy[SwitcherooDomainError] = st.one_of(
    st.builds(IrDomainFault, error=ir_domain_errors()),
    st.builds(SnapshotDomainFault, error=snapshot_domain_errors()),
    st.builds(CompilerDomainFault, error=compiler_domain_errors()),
    st.builds(
      CstSyntaxFault,
      source_path=st.sampled_from([None, "model.py"]),
      line=st.sampled_from([None, 1, 10]),
      column=st.sampled_from([None, 0, 4]),
      detail=st.sampled_from(["unexpected token", "unterminated string"]),
    ),
    st.builds(
      SemanticLookupFault,
      op_or_api=st.sampled_from(["torch.foo", "Add"]),
      framework=st.sampled_from([None, "torch", "jax"]),
      detail=st.sampled_from(["not found", "missing variant"]),
    ),
    st.builds(
      DialectCapabilityFault,
      framework=st.sampled_from(["tikz", "html"]),
      required_capability=st.sampled_from(["Checkpointable", "HarnessExecutable"]),
      detail=st.sampled_from(["capability unavailable"]),
    ),
    st.builds(
      PluginExecutionFault,
      plugin_name=st.sampled_from(["rng_threading", "io_handler"]),
      hook_name=st.sampled_from(["transform", "pre_call"]),
      detail=st.sampled_from(["hook raised error"]),
    ),
    st.builds(
      WeightConversionFault,
      source_framework=st.sampled_from(["torch", "keras"]),
      target_framework=st.sampled_from(["jax", "mlx"]),
      parameter_key=st.sampled_from([None, "conv.weight"]),
      detail=st.sampled_from(["shape mismatch", "unsupported rank"]),
    ),
    st.builds(
      OnnxIngestionFault,
      node_name=st.sampled_from([None, "Conv_0"]),
      op_type=st.sampled_from([None, "Conv"]),
      detail=st.sampled_from(["missing attribute", "empty spec"]),
    ),
    st.builds(
      VerificationDivergenceFault,
      op_name=st.sampled_from(["Linear", "Relu"]),
      max_abs_diff=st.sampled_from([None, 0.125]),
      detail=st.sampled_from(["numerical mismatch"]),
    ),
    st.builds(
      CliConfigurationFault,
      field_name=st.sampled_from(["intermediate", "mode"]),
      detail=st.sampled_from(["invalid option"]),
    ),
  )
  return st.recursive(
    atomic_faults,
    lambda children: st.builds(BatchDomainFault, errors=non_empty_lists(children, max_tail=2)),
    max_leaves=4,
  )


def sym_exprs() -> st.SearchStrategy[SymExpr]:
  """Build a recursive Hypothesis strategy generating closed `SymExpr` AST trees.

  Returns:
      `SearchStrategy[SymExpr]`.
  """
  leaves: st.SearchStrategy[SymExpr] = st.one_of(
    st.integers(min_value=1, max_value=16).map(SymConst),
    st.sampled_from(["B", "N", "D", "H"]).map(SymVar),
  )

  def _expand(children: st.SearchStrategy[SymExpr]) -> st.SearchStrategy[SymExpr]:
    """Construct compound unary, binary, and piecewise `SymExpr` nodes.

    Args:
        children: Recursive child `SymExpr` strategy.

    Returns:
        Compound `SearchStrategy[SymExpr]`.
    """
    cond: st.SearchStrategy[SymExpr] = st.builds(
      SymBinaryOp,
      op=st.sampled_from(["+", "-"]),
      left=children,
      right=st.integers(min_value=1, max_value=8).map(SymConst),
    )
    return st.one_of(
      st.builds(SymUnaryOp, op=st.just("-"), operand=children),
      st.builds(SymBinaryOp, op=st.sampled_from(["+", "-", "*"]), left=children, right=children),
      st.builds(
        SymPiecewise,
        cases=st.lists(st.tuples(cond, children), min_size=1, max_size=1),
        default=children,
      ),
    )

  return st.recursive(leaves, _expand, max_leaves=5)


@st.composite
def polynomials(draw: st.DrawFn) -> Polynomial:
  """Generate canonical multivariate `Polynomial` expressions via `POLYNOMIAL_SEMIRING`.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `Polynomial`.
  """
  num_terms = draw(st.integers(min_value=0, max_value=3))
  acc = POLYNOMIAL_SEMIRING.zero()
  for _ in range(num_terms):
    coeff = Polynomial.from_const(draw(st.integers(min_value=-6, max_value=6)))
    var_names = draw(st.lists(st.sampled_from(["B", "N", "D"]), min_size=0, max_size=2))
    term = coeff
    for v_name in var_names:
      term = POLYNOMIAL_SEMIRING.mul(term, Polynomial.from_var(v_name))
    acc = POLYNOMIAL_SEMIRING.add(acc, term)
  return acc


def canonical_ops() -> st.SearchStrategy[CanonicalOp]:
  """Build a Hypothesis strategy covering all 10 closed `CanonicalOp` variants.

  Returns:
      `SearchStrategy[CanonicalOp]`.
  """
  return st.one_of(
    st.builds(
      CreationOp,
      kind=st.sampled_from(list(CreationKind)),
      shape=st.sampled_from([(2, 2), (2, 3), (4,)]),
      dtype=st.sampled_from([None, "float32", "float64"]),
    ),
    st.builds(
      UnaryMathOp, kind=st.sampled_from([UnaryMathKind.ABS, UnaryMathKind.EXP, UnaryMathKind.SIN, UnaryMathKind.COS])
    ),
    st.builds(
      BinaryMathOp,
      kind=st.sampled_from([BinaryMathKind.ADD, BinaryMathKind.SUBTRACT, BinaryMathKind.MULTIPLY]),
    ),
    st.just(WhereSelectOp()),
    st.builds(
      ReductionOp,
      kind=st.sampled_from(list(ReductionKind)),
      axis=st.sampled_from([None, 0, -1]),
      keepdims=st.booleans(),
    ),
    st.builds(ReshapeOp, shape=st.sampled_from([(4,), (2, 2), (1, 4)])),
    st.builds(TransposeOp, axes=st.sampled_from([None, (1, 0)])),
    st.builds(FlipOp, axis=st.sampled_from([None, 0])),
    st.builds(ActivationOp, kind=st.sampled_from(list(ActivationKind))),
    st.builds(SoftmaxOp, axis=st.sampled_from([-1, 0]), logarithmic=st.booleans()),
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
  """Build a recursive Hypothesis strategy generating all 6 `SymbolType` lattice variants (including `TopSymbolType`).

  Returns:
      `SearchStrategy[SymbolType]`.
  """
  leaves: st.SearchStrategy[SymbolType] = st.one_of(
    st.builds(UnknownSymbolType, name=st.sampled_from(["Unknown", "CustomOpaque"])),
    st.sampled_from(["torch", "jax", "numpy"]).map(make_tensor_symbol_type),
    st.sampled_from(["torch", "torch.nn", "jax.numpy"]).map(make_module_symbol_type),
    st.sampled_from(["torch.add", "jnp.sin"]).map(make_function_symbol_type),
    st.just(TopSymbolType()),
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
      nodes=st.lists(macro_node, min_size=1, max_size=2).map(tuple),
      required_imports=imports,
    ),
    st.builds(
      UnsupportedRewrite,
      reason=st.sampled_from([None, "Not supported on target backend"]),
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
      attributes={"name": "x"},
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
    attributes={"name": "out"},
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
  return ProvenGraph.mint(graph, ordered_nodes=ordered)


_LAW_IR_SNAPSHOT_MANIFEST: dict[str, list[dict[str, str]]] = {
  "operations": [
    {"name": op_name, "api_path": f"ai.onnx.{op_name}"}
    for op_name in ("Input", "Output", "Relu", "Sigmoid", "Neg", "Abs")
  ],
}


@st.composite
def cumulative_proven_graphs(draw: st.DrawFn) -> CumulativeProvenGraph:
  """Generate cumulative `ProvenGraph` witnesses across all 4 phantom proof phases.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `ProvenGraph` at `AcyclicSortedPhase`, `AcyclicAndSchemaPhase`,
      `AcyclicSchemaShardingPhase`, or `FullyVerifiedPhase`.
  """
  acyclic = draw(proven_acyclic_graphs())
  phase_idx = draw(st.sampled_from([0, 1, 2, 3]))
  if phase_idx == 0:
    return acyclic
  schema_v = upgrade_to_schema_valid(acyclic)
  assert isinstance(schema_v, Valid)
  if phase_idx == 1:
    return schema_v.value
  shard_v = upgrade_to_sharding_valid(schema_v.value)
  assert isinstance(shard_v, Valid)
  if phase_idx == 2:
    return shard_v.value
  full_res = prove_fully_verified(acyclic.thaw(), snapshots_path=_LAW_IR_SNAPSHOT_MANIFEST)
  assert isinstance(full_res, Ok)
  return full_res.value


@st.composite
def snapshot_envelopes(draw: st.DrawFn) -> SnapshotEnvelope:
  """Generate valid `SnapshotEnvelope` models with Ghost Protocol v2 Python references.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `SnapshotEnvelope`.
  """
  target = draw(st.sampled_from(["demo_fw", "math_fw"]))
  fn_names = draw(st.lists(st.sampled_from(["alpha", "beta", "gamma"]), min_size=1, max_size=2, unique=True))
  refs = [
    GhostPythonRef(
      name=fn_name,
      api_path=f"{target}.{fn_name}",
      kind="function",
      docstring=f"Execute {fn_name}.",
      returns_type="int",
    )
    for fn_name in fn_names
  ]
  return SnapshotEnvelope(
    schema_version="2.0.0",
    target=target,
    version="1.0.0",
    categories={"array_api": list(refs)},
  )


@st.composite
def cumulative_proven_snapshots(
  draw: st.DrawFn,
  source_dir: Path | None = None,
) -> CumulativeProvenSnapshot:
  """Generate cumulative `ProvenSnapshot` witnesses across `EnvelopeValidPhase`..`FullyCertifiedSnapshotPhase`.

  Args:
      draw: Hypothesis draw callback.
      source_dir: Optional directory containing matching stub sources for `FullyCertifiedSnapshotPhase`.

  Returns:
      Generated `ProvenSnapshot` at a cumulative certification phase.
  """
  env = draw(snapshot_envelopes())
  phase_idx = draw(st.sampled_from([0, 1, 2, 3] if source_dir is not None else [0, 1, 2]))
  p_env = prove_envelope_valid(env)
  assert isinstance(p_env, Valid)
  if phase_idx == 0:
    return p_env.value
  p_hyd = upgrade_to_hydrated(p_env.value)
  assert isinstance(p_hyd, Valid)
  if phase_idx == 1:
    return p_hyd.value
  p_det = upgrade_to_deterministic(p_hyd.value)
  assert isinstance(p_det, Valid)
  if phase_idx == 2 or source_dir is None:
    return p_det.value
  p_cert = certify_snapshot_pipeline(env, source_dir, min_score=0.0)
  if isinstance(p_cert, Valid):
    return p_cert.value
  return p_det.value


__all__ = [
  "CumulativeProvenGraph",
  "CumulativeProvenSnapshot",
  "OpType",
  "VariantRewrite",
  "canonical_ops",
  "compiler_domain_errors",
  "cumulative_proven_graphs",
  "cumulative_proven_snapshots",
  "diagnostic_logs",
  "framework_traits_strategy",
  "ir_domain_errors",
  "knowledge_overlays",
  "mlir_types",
  "non_empty_lists",
  "parsed_type_exprs",
  "polynomials",
  "proven_acyclic_graphs",
  "snapshot_domain_errors",
  "snapshot_envelopes",
  "switcheroo_domain_errors",
  "sym_exprs",
  "symbol_types",
  "variant_rewrites",
]
