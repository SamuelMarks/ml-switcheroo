"""Haskell-Inspired Typeclass Conformance Layer for `ml-switcheroo-compiler` v0.0.4.

Conforms `ml_switcheroo_compiler` v0.0.4 algebraic witnesses, capability protocols,
phase-indexed Kleisli passes (`Result[CompilerDomainError, ProvenGraph[Phase]]`),
cumulative phantom proofs (`AcyclicSortedPhase -> AcyclicAndSchemaPhase ->
AcyclicSchemaShardingPhase -> FullyVerifiedPhase`), `PyTreeNodeTypeclass` container
witnesses, tangent monoids, Reader-style typeclass evaluators, and bidirectional
wire `Codec`s into `ml-switcheroo`'s validated `NewType`s (`CompilerBackendKey`,
`PassName`, `NodeId`), `SwitcherooDomainError` algebraic error sum type, and pure
`CompileM` monad stack.
"""

from __future__ import annotations

import dataclasses
import time
import typing
import uuid
from collections.abc import Callable, Mapping, Sequence

from ml_switcheroo_compiler.backends.op_adt import (
  CanonicalOp as CanonicalOp,
)
from ml_switcheroo_compiler.backends.op_adt import (
  OpEvalDictionaries as OpEvalDictionaries,
)
from ml_switcheroo_compiler.backends.op_adt import (
  evaluate_canonical_op as evaluate_canonical_op,
)
from ml_switcheroo_compiler.backends.op_adt import (
  parse_node_to_canonical_op as parse_node_to_canonical_op,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  AOTCompilerDictionary as AOTCompilerDictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  AOTCompilerTypeclass as AOTCompilerTypeclass,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  BackendCapabilityBundle as BackendCapabilityBundle,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CapabilityKind as CapabilityKind,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CodeEmitterDictionary as CodeEmitterDictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CodeEmitterTypeclass as CodeEmitterTypeclass,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CoreEagerDictionary as CoreEagerDictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  CoreEagerTypeclass as CoreEagerTypeclass,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  MinimalCoreEagerPrimitives as MinimalCoreEagerPrimitives,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  VariadicCallableProtocol as VariadicCallableProtocol,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  derive_core_eager_dictionary as derive_core_eager_dictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  verify_core_eager_algebraic_laws as verify_core_eager_algebraic_laws,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  verify_core_eager_typeclass as verify_core_eager_typeclass,
)
from ml_switcheroo_compiler.contracts.backend_algebra import (
  BackendAlgebraBundle as BackendAlgebraBundle,
)
from ml_switcheroo_compiler.contracts.backend_algebra import (
  verify_backend_algebra_bundle as verify_backend_algebra_bundle,
)
from ml_switcheroo_compiler.contracts.frontend_dialect import SpatialLayout as SpatialLayout
from ml_switcheroo_compiler.core.errors import (
  ArchiveCodecFault,
  BackendEmitFault,
  CompilerDomainError,
  CompilerError,
  IrUpstreamFault,
  PassExecutionFault,
)
from ml_switcheroo_compiler.core.tensor import Tensor
from ml_switcheroo_compiler.grad.typeclasses import (
  SCALAR_TANGENT_EQ as SCALAR_TANGENT_EQ,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  SCALAR_TANGENT_MONOID as SCALAR_TANGENT_MONOID,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  DifferentiableOpDictionary as DifferentiableOpDictionary,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  GraphCotangentElem as GraphCotangentElem,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  ScalarTangentElem as ScalarTangentElem,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  TangentKind as TangentKind,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  build_graph_cotangent_monoid as build_graph_cotangent_monoid,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  is_symbolic_zero_node as is_symbolic_zero_node,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  verify_jvp_vjp_adjoint_law as verify_jvp_vjp_adjoint_law,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
  evaluate_graph_with_typeclass,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FROZEN_TENSOR_ARCHIVE_CODEC as FROZEN_TENSOR_ARCHIVE_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FROZEN_TENSOR_ARCHIVE_EQ as FROZEN_TENSOR_ARCHIVE_EQ,
)
from ml_switcheroo_compiler.serialization.codecs import (
  TENSOR_MAP_BYTES_CODEC as TENSOR_MAP_BYTES_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  TENSOR_MAP_JSON_CODEC as TENSOR_MAP_JSON_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  UTF8_BYTES_STR_CODEC as UTF8_BYTES_STR_CODEC,
)
from ml_switcheroo_compiler.serialization.codecs import (
  FrozenTensorArchive as FrozenTensorArchive,
)
from ml_switcheroo_compiler.serialization.ir_format import (
  COMPILER_IR_BYTES_CODEC,
  COMPILER_IR_STR_CODEC,
  COMPILER_IR_YAML_CODEC,
  COMPILER_PROVEN_ACYCLIC_JSON_CODEC,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  LOGICAL_GRAPH_EQ as _RAW_LOGICAL_GRAPH_EQ,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  LOGICAL_GRAPH_PRETTY as _RAW_LOGICAL_GRAPH_PRETTY,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  LOGICAL_NODE_EQ as _RAW_LOGICAL_NODE_EQ,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  LOGICAL_NODE_REWRITE as LOGICAL_NODE_REWRITE,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  SCHEMA_PROOF_PASS as SCHEMA_PROOF_PASS,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  SHARDING_PROOF_PASS as SHARDING_PROOF_PASS,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  TypedCompilerPass as TypedCompilerPass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  build_grounding_proof_pass as build_grounding_proof_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  compose_typed_passes as compose_typed_passes,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  fixpoint_endo_pass as _raw_fixpoint_endo_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  fold_logical_graph as fold_logical_graph,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  prove_full_graph_pipeline as _raw_prove_full_graph_pipeline,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  rewrite_logical_graph_bottom_up as rewrite_logical_graph_bottom_up,
)
from ml_switcheroo_compiler.tree_util import (
  AuxData,
  PyTree,
  PyTreeNodeTypeclass,
  is_registered_pytree_node,
  register_pytree_node,
  tree_flatten,
  tree_unflatten,
  tree_unflatten_result,
)
from ml_switcheroo_ir.validation.grounding import SnapshotManifestType

from ml_switcheroo.core.compiler.ir import (
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  AcyclicSortedPhase,
  Codec,
  CodecError,
  Endo,
  Eq,
  Err,
  FullyVerifiedPhase,
  GraphTransformPass,
  LogicalGraph,
  LogicalNode,
  Ok,
  Pretty,
  ProvenGraph,
  Result,
  canonicalize_compiler_graph,
  rehydrate_compiler_subgraphs,
  run_proven_graph_pass,
)
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.monad import CompileM, CompileStepResult, DiagnosticLog
from ml_switcheroo.core.tracer import TraceEvent, TraceEventType
from ml_switcheroo.errors import (
  CompilerDomainFault,
  IrDomainFault,
  SwitcherooDomainError,
  format_switcheroo_error,
)
from ml_switcheroo.exceptions import MLSwitcherooError
from ml_switcheroo.types import (
  CompilerBackendKey,
  NodeId,
  PassName,
  parse_node_id,
  parse_pass_name,
)

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.tensor_core import OnDeviceTraceTensor

_P1 = typing.TypeVar("_P1")
_P2 = typing.TypeVar("_P2")
_P3 = typing.TypeVar("_P3")
_E = typing.TypeVar("_E")
_Env = typing.TypeVar("_Env")
_TensorT = typing.TypeVar("_TensorT")
_NodeT = typing.TypeVar("_NodeT")
_WireT = typing.TypeVar("_WireT")
_ValT = typing.TypeVar("_ValT")

HostOperand: typing.TypeAlias = Tensor | float | int | bool | str | Sequence["HostOperand"] | None
GroundingManifestArg: typing.TypeAlias = SnapshotManifestType | str | None


def _coerce_pass_name(raw: PassName | str) -> PassName:
  """Normalize `raw` into a validated `PassName` without raising.

  Args:
      raw: Candidate `PassName` or string identifier.

  Returns:
      Validated `PassName` token.
  """
  sanitized = "".join(ch if not ch.isspace() else "_" for ch in str(raw).strip())
  parsed = parse_pass_name(sanitized)
  if isinstance(parsed, Ok):
    return parsed.value
  return PassName("anonymous_pass")


def _conformed_node_eq(lhs: LogicalNode, rhs: LogicalNode) -> bool:
  """Compare two ``LogicalNode`` instances after normal-form projection.

  Args:
      lhs: Left ``LogicalNode`` operand.
      rhs: Right ``LogicalNode`` operand.

  Returns:
      ``True`` when ``lhs`` and ``rhs`` are structurally equal in normal form.
  """
  g_lhs = canonicalize_compiler_graph(LogicalGraph(nodes={lhs.id: lhs}))
  g_rhs = canonicalize_compiler_graph(LogicalGraph(nodes={rhs.id: rhs}))
  return _RAW_LOGICAL_NODE_EQ.eq(g_lhs.nodes[lhs.id], g_rhs.nodes[rhs.id])


def _conformed_graph_eq(lhs: LogicalGraph, rhs: LogicalGraph) -> bool:
  """Compare two ``LogicalGraph`` instances after normal-form projection.

  Args:
      lhs: Left ``LogicalGraph`` operand.
      rhs: Right ``LogicalGraph`` operand.

  Returns:
      ``True`` when canonicalized ``lhs`` and ``rhs`` are structurally equal.
  """
  return _RAW_LOGICAL_GRAPH_EQ.eq(
    canonicalize_compiler_graph(lhs),
    canonicalize_compiler_graph(rhs),
  )


def _conformed_graph_pretty(graph: LogicalGraph) -> str:
  """Render ``graph`` via ``ml_switcheroo_compiler``'s ``Pretty`` witness in normal form.

  Args:
      graph: Target ``LogicalGraph`` to render.

  Returns:
      Deterministic human-readable summary string.
  """
  return _RAW_LOGICAL_GRAPH_PRETTY.render(canonicalize_compiler_graph(graph))


CONFORMED_LOGICAL_NODE_EQ: Eq[LogicalNode] = Eq(eq=_conformed_node_eq)
CONFORMED_LOGICAL_GRAPH_EQ: Eq[LogicalGraph] = Eq(eq=_conformed_graph_eq)
CONFORMED_LOGICAL_GRAPH_PRETTY: Pretty[LogicalGraph] = Pretty(render=_conformed_graph_pretty)


def conformed_fixpoint_endo_pass(
  step: Endo[LogicalGraph],
  max_iterations: int = 16,
) -> Endo[LogicalGraph]:
  """Lift a ``LogicalGraph`` endomorphism into a normal-form fixed-point ``Endo[LogicalGraph]``.

  Args:
      step: Single optimization endomorphism step.
      max_iterations: Maximum fixed-point iteration budget (must be ``>= 1``).

  Returns:
      Bounded fixed-point ``Endo[LogicalGraph]`` producing normal-form graphs.
  """
  wrapped_step: Endo[LogicalGraph] = Endo(
    app=lambda g: canonicalize_compiler_graph(step.app(rehydrate_compiler_subgraphs(g))),
  )
  raw_fixpoint = _raw_fixpoint_endo_pass(
    wrapped_step,
    eq_witness=CONFORMED_LOGICAL_GRAPH_EQ,
    max_iterations=max_iterations,
  )
  return Endo(app=lambda g: canonicalize_compiler_graph(raw_fixpoint.app(canonicalize_compiler_graph(g))))


def _normalize_proven_graph(proven: ProvenGraph[_P1]) -> ProvenGraph[_P1]:
  """Canonicalize the underlying ``LogicalGraph`` of ``proven`` while preserving ``ordered_nodes`` order.

  Args:
      proven: Input ``ProvenGraph[_P1]`` witness.

  Returns:
      ``ProvenGraph[_P1]`` carrying a normal-form ``FrozenLogicalGraph`` and aligned ``ordered_node_ids``.
  """
  canon = canonicalize_compiler_graph(proven.thaw())
  ordered = tuple(canon.nodes.get(n.id, n) for n in proven.ordered_nodes)
  return ProvenGraph.mint(canon, ordered_nodes=ordered)


def _render_pass_error(err: _E) -> str:
  """Render a pass error value into a human-readable diagnostic string.

  Args:
      err: Error payload (`SwitcherooDomainError` or boundary payload).

  Returns:
      Rendered diagnostic string.
  """
  if isinstance(
    err,
    (
      CompilerDomainFault,
      IrDomainFault,
    ),
  ):
    return format_switcheroo_error(err)
  return str(err)


@dataclasses.dataclass(frozen=True, slots=True)
class ConformedTypedPass(typing.Generic[_P1, _P2, _E]):
  """Phase-indexed Kleisli compiler pass over ``ProvenGraph`` and algebraic error ``_E``.

  Conforms ``ml_switcheroo_compiler.transforms.typeclasses.TypedCompilerPass`` into
  nominal ``PassName`` identifiers, structured ``SwitcherooDomainError`` values, and
  ``CompileM`` writer/result monadic lifting.

  Attributes:
      name: Validated ``PassName`` identifier for trace and diagnostic emission.
      run_pass: Pure Kleisli arrow ``ProvenGraph[_P1] -> Result[_E, ProvenGraph[_P2]]``.
  """

  name: PassName
  run_pass: Callable[[ProvenGraph[_P1]], Result[_E, ProvenGraph[_P2]]]

  def __call__(self, proven: ProvenGraph[_P1]) -> Result[_E, ProvenGraph[_P2]]:
    """Apply this phase-indexed Kleisli pass to ``proven``.

    Args:
        proven: Input ``ProvenGraph[_P1]`` witness.

    Returns:
        ``Ok(ProvenGraph[_P2])`` on success or ``Err(_E)`` on validation/pass failure.
    """
    return self.run_pass(_normalize_proven_graph(proven))

  def and_then(
    self,
    nxt: ConformedTypedPass[_P2, _P3, _E],
  ) -> ConformedTypedPass[_P1, _P3, _E]:
    """Compose ``self`` with ``nxt`` via Kleisli composition (``self >=> nxt``).

    Args:
        nxt: Downstream phase-indexed pass accepting ``ProvenGraph[_P2]``.

    Returns:
        Composed ``ConformedTypedPass[_P1, _P3, _E]``.
    """

    def _composed(proven: ProvenGraph[_P1]) -> Result[_E, ProvenGraph[_P3]]:
      """Run ``self`` then ``nxt``, short-circuiting on ``Err``.

      Args:
          proven: Upstream ``ProvenGraph[_P1]`` witness.

      Returns:
          Composed ``Result[_E, ProvenGraph[_P3]]``.
      """
      mid = self(proven)
      if isinstance(mid, Err):
        return Err(mid.error)
      return nxt(mid.value)

    return ConformedTypedPass(
      name=_coerce_pass_name(f"{self.name}>>>{nxt.name}"),
      run_pass=_composed,
    )

  def to_compile_m(self, proven: ProvenGraph[_P1]) -> CompileM[_Env, ProvenGraph[_P2], _E]:
    """Lift execution of this pass on ``proven`` into the pure ``CompileM`` monad stack.

    Args:
        proven: Input ``ProvenGraph[_P1]`` witness.

    Returns:
        ``CompileM[_Env, ProvenGraph[_P2], _E]`` computation.
    """

    def _step(_env: _Env) -> CompileStepResult[ProvenGraph[_P2], _E]:
      """Execute pass inside ``CompileM`` and record ``DiagnosticLog`` telemetry.

      Args:
          _env: Reader environment.

      Returns:
          ``CompileStepResult`` carrying ``Result`` and ``DiagnosticLog``.
      """
      res = self(proven)
      if isinstance(res, Ok):
        event = TraceEvent(
          id=f"pass_{uuid.uuid4().hex[:8]}",
          type=TraceEventType.AST_MUTATION,
          timestamp=time.time(),
          description=f"Executed phase-indexed compiler pass '{self.name}'",
          metadata={"pass_name": str(self.name), "node_count": len(res.value.ordered_node_ids)},
        )
        return CompileStepResult(outcome=res, log=DiagnosticLog(trace_events=(event,)))
      diag = Diagnostic(
        code="COMPILER_PASS_ERROR",
        severity=DiagnosticSeverity.ERROR,
        message=f"Pass '{self.name}' failed: {_render_pass_error(res.error)}",
      )
      return CompileStepResult(outcome=res, log=DiagnosticLog(diagnostics=(diag,)))

    return CompileM(_runner=_step)


def conform_typed_compiler_pass(
  compiler_pass: TypedCompilerPass[_P1, _P2],
) -> ConformedTypedPass[_P1, _P2, SwitcherooDomainError]:
  """Lift a v0.0.4 ``TypedCompilerPass[_P1, _P2]`` directly into ``ConformedTypedPass[..., SwitcherooDomainError]``.

  Wraps ``Err(CompilerDomainError)`` losslessly into ``CompilerDomainFault`` with zero stringification.

  Args:
      compiler_pass: ``ml_switcheroo_compiler`` v0.0.4 pass returning ``Result[CompilerDomainError, ProvenGraph[_P2]]``.

  Returns:
      ``ConformedTypedPass[_P1, _P2, SwitcherooDomainError]`` operating over normal-form ``ProvenGraph`` witnesses.
  """

  def _wrapped(proven: ProvenGraph[_P1]) -> Result[SwitcherooDomainError, ProvenGraph[_P2]]:
    """Invoke ``compiler_pass`` on normal-form ``proven`` and wrap ``CompilerDomainError`` in ``CompilerDomainFault``.

    Args:
        proven: Normal-form ``ProvenGraph[_P1]``.

    Returns:
        ``Ok(ProvenGraph[_P2])`` or ``Err(CompilerDomainFault)``.
    """
    norm_in = _normalize_proven_graph(proven)
    raw_res = compiler_pass.run_pass(norm_in)
    if isinstance(raw_res, Err):
      return Err(CompilerDomainFault(error=raw_res.error))
    return Ok(_normalize_proven_graph(raw_res.value))

  return ConformedTypedPass(
    name=_coerce_pass_name(compiler_pass.name),
    run_pass=_wrapped,
  )


def lift_endo_to_typed_compiler_pass(
  name: PassName | str,
  endo: Endo[LogicalGraph],
) -> TypedCompilerPass[_P1, _P1]:
  """Lift a pure ``Endo[LogicalGraph]`` into an ``ml_switcheroo_compiler`` v0.0.4 ``TypedCompilerPass[_P1, _P1]``.

  Args:
      name: Pass identifier string or ``PassName``.
      endo: Pure ``Endo[LogicalGraph]`` transformation.

  Returns:
      Phase-preserving ``TypedCompilerPass[_P1, _P1]`` returning ``Result[CompilerDomainError, ProvenGraph[_P1]]``.
  """
  pass_name = _coerce_pass_name(name)
  ir_pass = GraphTransformPass(
    name=str(pass_name),
    apply=lambda g: canonicalize_compiler_graph(endo.app(rehydrate_compiler_subgraphs(g))),
  )

  def _run(proven: ProvenGraph[_P1]) -> Result[CompilerDomainError, ProvenGraph[_P1]]:
    """Execute ``ir_pass`` via ``run_proven_graph_pass`` and lift failure into ``PassExecutionFault``.

    Args:
        proven: Input ``ProvenGraph[_P1]``.

    Returns:
        ``Ok(ProvenGraph[_P1])`` or ``Err(PassExecutionFault)``.
    """
    res = run_proven_graph_pass(proven, ir_pass)
    if isinstance(res, Err):
      return Err(
        PassExecutionFault(
          pass_name=str(pass_name),
          node_id=None,
          op_type=None,
          reason=str(res.error),
        )
      )
    return Ok(res.value)

  return TypedCompilerPass(name=str(pass_name), run_pass=_run)


def lift_endo_to_conformed_pass(
  name: PassName | str,
  endo: Endo[LogicalGraph],
) -> ConformedTypedPass[_P1, _P1, SwitcherooDomainError]:
  """Lift a pure ``Endo[LogicalGraph]`` into a ``ConformedTypedPass[_P1, _P1, SwitcherooDomainError]``.

  Args:
      name: Pass identifier string or ``PassName``.
      endo: Pure ``Endo[LogicalGraph]`` transformation.

  Returns:
      Phase-preserving ``ConformedTypedPass[_P1, _P1, SwitcherooDomainError]``.
  """
  typed_pass: TypedCompilerPass[_P1, _P1] = lift_endo_to_typed_compiler_pass(name, endo)
  return conform_typed_compiler_pass(typed_pass)


CONFORMED_SCHEMA_PROOF_PASS: ConformedTypedPass[
  AcyclicSortedPhase,
  AcyclicAndSchemaPhase,
  SwitcherooDomainError,
] = conform_typed_compiler_pass(SCHEMA_PROOF_PASS)

CONFORMED_SHARDING_PROOF_PASS: ConformedTypedPass[
  AcyclicAndSchemaPhase,
  AcyclicSchemaShardingPhase,
  SwitcherooDomainError,
] = conform_typed_compiler_pass(SHARDING_PROOF_PASS)


def _is_ir_snapshot_manifest_dict(snapshots_path: GroundingManifestArg) -> bool:
  """Return ``True`` when ``snapshots_path`` is an IR ``SnapshotManifestType`` mapping (with dict values or ``'operations'``).

  Args:
      snapshots_path: Candidate ``GroundingManifestArg``.

  Returns:
      ``True`` if ``snapshots_path`` uses structured IR manifest entries rather than ``domain -> set[str]``.
  """
  if not isinstance(snapshots_path, Mapping):
    return False
  if "operations" in snapshots_path:
    return True
  return any(isinstance(v, Mapping) for v in snapshots_path.values())


def build_conformed_grounding_pass(
  snapshots_path: GroundingManifestArg = None,
) -> ConformedTypedPass[AcyclicSchemaShardingPhase, FullyVerifiedPhase, SwitcherooDomainError]:
  """Build a cumulative ``AcyclicSchemaShardingPhase -> FullyVerifiedPhase`` proof pass.

  Args:
      snapshots_path: Optional snapshot manifest mapping, filesystem path, or ``None``.

  Returns:
      ``ConformedTypedPass[AcyclicSchemaShardingPhase, FullyVerifiedPhase, SwitcherooDomainError]``.
  """
  if _is_ir_snapshot_manifest_dict(snapshots_path):
    from ml_switcheroo_ir import GroundingAuditBatchError, Valid

    from ml_switcheroo.core.compiler.proven_pipeline import validate_graph_grounding

    def _run_ir_grounding(
      proven: ProvenGraph[AcyclicSchemaShardingPhase],
    ) -> Result[SwitcherooDomainError, ProvenGraph[FullyVerifiedPhase]]:
      """Validate grounding against structured ``SnapshotManifestType`` and lift into ``CompilerDomainFault``.

      Args:
          proven: Cumulative sharding-verified graph witness.

      Returns:
          ``Ok(ProvenGraph[FullyVerifiedPhase])`` or ``Err(CompilerDomainFault)``.
      """
      out = validate_graph_grounding(_normalize_proven_graph(proven), snapshots=snapshots_path)
      if isinstance(out, Valid):
        return Ok(_normalize_proven_graph(out.value))
      return Err(
        CompilerDomainFault(
          error=IrUpstreamFault(ir_error=GroundingAuditBatchError(diagnostics=out.errors)),
        )
      )

    return ConformedTypedPass(name=PassName("grounding_proof"), run_pass=_run_ir_grounding)

  raw_pass = build_grounding_proof_pass(snapshots_path=snapshots_path)
  return conform_typed_compiler_pass(raw_pass)


def prove_conformed_full_pipeline(
  graph: LogicalGraph,
  snapshots_path: GroundingManifestArg = None,
) -> Result[SwitcherooDomainError, ProvenGraph[FullyVerifiedPhase]]:
  """Prove acyclicity, schema, sharding, and grounding cumulatively into ``ProvenGraph[FullyVerifiedPhase]``.

  Args:
      graph: Raw or normal-form ``LogicalGraph`` to validate.
      snapshots_path: Optional snapshot manifest mapping, filesystem path, or ``None``.

  Returns:
      ``Ok(ProvenGraph[FullyVerifiedPhase])`` in normal form, or ``Err(SwitcherooDomainError)``.
  """
  canon = canonicalize_compiler_graph(graph)
  if _is_ir_snapshot_manifest_dict(snapshots_path):
    from ml_switcheroo.core.compiler.proven_pipeline import prove_complete_pipeline

    ir_res = prove_complete_pipeline(canon, snapshots=snapshots_path)
    if isinstance(ir_res, Err):
      return Err(CompilerDomainFault(error=IrUpstreamFault(ir_error=ir_res.error)))
    return Ok(_normalize_proven_graph(ir_res.value))

  raw_res = _raw_prove_full_graph_pipeline(canon, snapshots_path=snapshots_path)
  if isinstance(raw_res, Err):
    return Err(CompilerDomainFault(error=raw_res.error))
  return Ok(_normalize_proven_graph(raw_res.value))


run_conformed_full_graph_pipeline = prove_conformed_full_pipeline


def _flatten_frozen_tensor_archive(archive: FrozenTensorArchive) -> tuple[Sequence[PyTree], AuxData]:
  """Flatten ``FrozenTensorArchive`` into ordered float-list leaves and parameter-key ``AuxData``.

  Args:
      archive: ``FrozenTensorArchive`` payload.

  Returns:
      Pair ``(child_leaf_lists, parameter_key_tuple)``.
  """
  keys: tuple[str, ...] = tuple(k for k, _ in archive.entries)
  children: list[PyTree] = [list(vals) for _, vals in archive.entries]
  return children, keys


def _coerce_pytree_floats(node: PyTree) -> tuple[float, ...]:
  """Extract a flat ``tuple[float, ...]`` from a reconstructed ``PyTree`` leaf sequence.

  Args:
      node: ``PyTree`` child corresponding to a single archive parameter entry.

  Returns:
      Flattened ``tuple[float, ...]`` values.
  """
  if isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
    return tuple(float(item) for item in node if isinstance(item, (int, float, bool)))
  if isinstance(node, (int, float, bool)):
    return (float(node),)
  return ()


def _unflatten_frozen_tensor_archive(aux_data: AuxData, children: Sequence[PyTree]) -> FrozenTensorArchive:
  """Reconstruct ``FrozenTensorArchive`` from parameter-key ``aux_data`` and ``children``.

  Args:
      aux_data: Tuple of parameter names emitted by ``_flatten_frozen_tensor_archive``.
      children: Reconstructed ``PyTree`` children corresponding to each parameter key.

  Returns:
      Reconstructed ``FrozenTensorArchive`` instance.
  """
  keys: tuple[str, ...] = (
    tuple(str(k) for k in aux_data) if isinstance(aux_data, tuple) else tuple(f"param_{i}" for i in range(len(children)))
  )
  entries = tuple((k, _coerce_pytree_floats(child)) for k, child in zip(keys, children, strict=False))
  return FrozenTensorArchive(entries=entries)


FROZEN_TENSOR_ARCHIVE_PYTREE_TYPECLASS: PyTreeNodeTypeclass[FrozenTensorArchive] = (
  register_pytree_node(
    FrozenTensorArchive,
    _flatten_frozen_tensor_archive,
    _unflatten_frozen_tensor_archive,
  )
  if not is_registered_pytree_node(FrozenTensorArchive)
  else PyTreeNodeTypeclass(
    node_type=FrozenTensorArchive,
    flatten_fn=_flatten_frozen_tensor_archive,
    unflatten_fn=_unflatten_frozen_tensor_archive,
  )
)


def register_traced_module_pytree(
  module_cls: type[_NodeT],
  flatten_fn: Callable[[_NodeT], tuple[Sequence[PyTree], AuxData]],
  unflatten_fn: Callable[[AuxData, Sequence[PyTree]], _NodeT],
) -> PyTreeNodeTypeclass[_NodeT]:
  """Register a traced module container class ``module_cls`` with ``PyTreeNodeTypeclass``.

  Args:
      module_cls: Concrete module container class.
      flatten_fn: Function decomposing ``_NodeT`` into ``(child_pytrees, aux_data)``.
      unflatten_fn: Function reconstructing ``_NodeT`` from ``(aux_data, child_pytrees)``.

  Returns:
      Registered ``PyTreeNodeTypeclass[_NodeT]`` witness.
  """
  if is_registered_pytree_node(module_cls):
    return PyTreeNodeTypeclass(
      node_type=module_cls,
      flatten_fn=flatten_fn,
      unflatten_fn=unflatten_fn,
    )
  return register_pytree_node(module_cls, flatten_fn, unflatten_fn)


@dataclasses.dataclass(frozen=True, slots=True)
class ConformedBackendWitness:
  """Static capability witness dictionary for an ``ml-switcheroo-compiler`` backend instance.

  Attributes:
      backend_key: Validated ``CompilerBackendKey`` registry identifier.
      capabilities: Declared ``frozenset[CapabilityKind]`` traits.
      code_emitter: ``CodeEmitterTypeclass`` dictionary or instance.
      aot_compiler: Optional ``AOTCompilerTypeclass`` dictionary or instance.
  """

  backend_key: CompilerBackendKey
  capabilities: frozenset[CapabilityKind]
  code_emitter: CodeEmitterTypeclass
  aot_compiler: AOTCompilerTypeclass | None = None

  def to_capability_bundle(self) -> BackendCapabilityBundle[Tensor]:
    """Project this witness into an ``ml_switcheroo_compiler`` ``BackendCapabilityBundle``.

    Returns:
        ``BackendCapabilityBundle[Tensor]`` carrying ``code_emitter`` and ``aot_compiler``.
    """
    return BackendCapabilityBundle(
      backend_name=str(self.backend_key),
      code_emitter=self.code_emitter,
      aot_compiler=self.aot_compiler,
      core_eager=None,
    )

  def emit_result(self) -> Result[SwitcherooDomainError, str]:
    """Invoke ``self.code_emitter.generate()`` inside a pure ``Result[SwitcherooDomainError, str]``.

    Returns:
        ``Ok(str)`` non-empty target source or ``Err(CompilerDomainFault)``.
    """
    try:
      emitted = self.code_emitter.generate()
    except (
      CompilerError,
      ValueError,
      TypeError,
      KeyError,
      AttributeError,
      RuntimeError,
      NotImplementedError,
      MLSwitcherooError,
    ) as exc:
      if isinstance(exc, CompilerError) and exc.domain_error is not None:
        return Err(CompilerDomainFault(error=exc.domain_error))
      return Err(
        CompilerDomainFault(
          error=BackendEmitFault(
            backend=str(self.backend_key),
            node_id=None,
            op_type=None,
            reason=f"Backend '{self.backend_key}' failed during code emission: {exc}",
          )
        )
      )
    if not emitted or not emitted.strip():
      return Err(
        CompilerDomainFault(
          error=BackendEmitFault(
            backend=str(self.backend_key),
            node_id=None,
            op_type=None,
            reason=f"Backend '{self.backend_key}' produced empty code output.",
          )
        )
      )
    return Ok(emitted)

  def emit_compile_m(self) -> CompileM[_Env, str, SwitcherooDomainError]:
    """Lift ``self.emit_result()`` into the pure ``CompileM`` monad stack.

    Returns:
        ``CompileM[_Env, str, SwitcherooDomainError]`` recording trace or error diagnostics.
    """

    def _step(_env: _Env) -> CompileStepResult[str, SwitcherooDomainError]:
      """Execute backend code emission inside ``CompileM``.

      Args:
          _env: Reader environment.

      Returns:
          ``CompileStepResult[str, SwitcherooDomainError]``.
      """
      res = self.emit_result()
      if isinstance(res, Ok):
        event = TraceEvent(
          id=f"emit_{uuid.uuid4().hex[:8]}",
          type=TraceEventType.PHASE_END,
          timestamp=time.time(),
          description=f"Emitted target code via '{self.backend_key}'",
          metadata={"backend_key": str(self.backend_key), "chars": len(res.value)},
        )
        return CompileStepResult(outcome=res, log=DiagnosticLog(trace_events=(event,)))
      diag = Diagnostic(
        code="BACKEND_EMISSION_ERROR",
        severity=DiagnosticSeverity.ERROR,
        message=format_switcheroo_error(res.error),
      )
      return CompileStepResult(outcome=res, log=DiagnosticLog(diagnostics=(diag,)))

    return CompileM(_runner=_step)

  def to_algebra_bundle(
    self,
    spatial_layout: SpatialLayout = SpatialLayout.NCHW,
  ) -> BackendAlgebraBundle[OnDeviceTraceTensor, str, str]:
    """Project this witness into a ``v0.0.4`` ``BackendAlgebraBundle`` over ``OnDeviceTraceTensor``.

    Args:
        spatial_layout: Canonical spatial layout of the backend (default: ``SpatialLayout.NCHW``).

    Returns:
        ``BackendAlgebraBundle`` combining ``ON_DEVICE_TRACE_ALGEBRA_BUNDLE`` with ``code_emitter`` and ``aot_compiler``.
    """
    from ml_switcheroo.core.tensor_core import (
      ON_DEVICE_CORE_EAGER_DICT,
      ON_DEVICE_EXT_MATH_DICT,
      ON_DEVICE_NN_DICT,
    )

    return BackendAlgebraBundle(
      backend_name=str(self.backend_key),
      spatial_layout=spatial_layout,
      core=ON_DEVICE_CORE_EAGER_DICT,
      math_ext=ON_DEVICE_EXT_MATH_DICT,
      nn=ON_DEVICE_NN_DICT,
      code_emitter=self.code_emitter,
      aot_compiler=self.aot_compiler,
    )


def evaluate_proven_graph_typeclass(
  proven: ProvenGraph[AcyclicSortedPhase],
  inputs: Mapping[NodeId | str, _TensorT],
  eager_dict: CoreEagerTypeclass[_TensorT],
) -> Result[SwitcherooDomainError, dict[NodeId, _TensorT]]:
  """Evaluate ``proven`` purely via dictionary-passing ``CoreEagerTypeclass[_TensorT]``.

  Accepts any covariant ``ProvenGraph`` subtype of ``AcyclicSortedPhase`` (including
  ``AcyclicAndSchemaPhase``, ``AcyclicSchemaShardingPhase``, and ``FullyVerifiedPhase``).

  Args:
      proven: Covariant ``ProvenGraph[AcyclicSortedPhase]`` witness.
      inputs: Mapping from ``NodeId`` (or raw string identifier) to ``_TensorT`` values.
      eager_dict: Explicit ``CoreEagerTypeclass[_TensorT]`` witness dictionary.

  Returns:
      ``Ok(dict[NodeId, _TensorT])`` or ``Err(SwitcherooDomainError)``.
  """
  str_inputs: dict[str, _TensorT] = {}
  for k, v in inputs.items():
    parsed_in = parse_node_id(str(k).strip())
    if isinstance(parsed_in, Err):
      return Err(IrDomainFault(error=parsed_in.error))
    str_inputs[str(parsed_in.value)] = v

  rehydrated = rehydrate_compiler_subgraphs(proven.thaw())
  raw_res = evaluate_graph_with_typeclass(rehydrated, str_inputs, eager_dict)
  if isinstance(raw_res, Err):
    return Err(CompilerDomainFault(error=raw_res.error))

  out_map: dict[NodeId, _TensorT] = {}
  for out_k, out_v in raw_res.value.items():
    parsed_out = parse_node_id(out_k.strip())
    if isinstance(parsed_out, Err):
      return Err(IrDomainFault(error=parsed_out.error))
    out_map[parsed_out.value] = out_v
  return Ok(out_map)


def _decode_conformed_ir_json(wire: str) -> Result[CodecError, LogicalGraph]:
  """Decode JSON wire text via ``COMPILER_IR_STR_CODEC`` and project to normal form.

  Args:
      wire: Serialized JSON ``LogicalGraph`` payload.

  Returns:
      ``Ok(LogicalGraph)`` in normal form or ``Err(CodecError)``.
  """
  res = COMPILER_IR_STR_CODEC.decode(wire)
  if isinstance(res, Err):
    return res
  return Ok(canonicalize_compiler_graph(res.value))


def _decode_conformed_ir_yaml(wire: str) -> Result[CodecError, LogicalGraph]:
  """Decode YAML wire text via ``COMPILER_IR_YAML_CODEC`` and project to normal form.

  Args:
      wire: Serialized YAML ``LogicalGraph`` payload.

  Returns:
      ``Ok(LogicalGraph)`` in normal form or ``Err(CodecError)``.
  """
  res = COMPILER_IR_YAML_CODEC.decode(wire)
  if isinstance(res, Err):
    return res
  return Ok(canonicalize_compiler_graph(res.value))


def _decode_conformed_ir_bytes(wire: bytes) -> Result[CodecError, LogicalGraph]:
  """Decode UTF-8 bytes via ``COMPILER_IR_BYTES_CODEC`` and project to normal form.

  Args:
      wire: Serialized UTF-8 JSON ``LogicalGraph`` bytes.

  Returns:
      ``Ok(LogicalGraph)`` in normal form or ``Err(CodecError)``.
  """
  res = COMPILER_IR_BYTES_CODEC.decode(wire)
  if isinstance(res, Err):
    return res
  return Ok(canonicalize_compiler_graph(res.value))


def _encode_conformed_proven_acyclic_json(proven: ProvenGraph[AcyclicSortedPhase]) -> str:
  """Encode ``ProvenGraph[AcyclicSortedPhase]`` into canonical JSON text.

  Args:
      proven: Acyclic proven graph witness.

  Returns:
      Canonical JSON wire string.
  """
  return COMPILER_PROVEN_ACYCLIC_JSON_CODEC.encode(_normalize_proven_graph(proven))


def _decode_conformed_proven_acyclic_json(
  wire: str,
) -> Result[CodecError, ProvenGraph[AcyclicSortedPhase]]:
  """Decode JSON wire text into a normal-form ``ProvenGraph[AcyclicSortedPhase]``.

  Args:
      wire: Serialized JSON graph string.

  Returns:
      ``Ok(ProvenGraph[AcyclicSortedPhase])`` or ``Err(CodecError)``.
  """
  res = COMPILER_PROVEN_ACYCLIC_JSON_CODEC.decode(wire)
  if isinstance(res, Err):
    return res
  return Ok(_normalize_proven_graph(res.value))


CONFORMED_IR_JSON_CODEC: Codec[str, LogicalGraph] = Codec(
  encode=lambda g: COMPILER_IR_STR_CODEC.encode(canonicalize_compiler_graph(g)),
  decode=_decode_conformed_ir_json,
)

CONFORMED_IR_YAML_CODEC: Codec[str, LogicalGraph] = Codec(
  encode=lambda g: COMPILER_IR_YAML_CODEC.encode(canonicalize_compiler_graph(g)),
  decode=_decode_conformed_ir_yaml,
)

CONFORMED_IR_BYTES_CODEC: Codec[bytes, LogicalGraph] = Codec(
  encode=lambda g: COMPILER_IR_BYTES_CODEC.encode(canonicalize_compiler_graph(g)),
  decode=_decode_conformed_ir_bytes,
)

CONFORMED_PROVEN_ACYCLIC_JSON_CODEC: Codec[str, ProvenGraph[AcyclicSortedPhase]] = Codec(
  encode=_encode_conformed_proven_acyclic_json,
  decode=_decode_conformed_proven_acyclic_json,
)


def decode_with_domain_codec(
  codec: Codec[_WireT, _ValT],
  wire: _WireT,
) -> Result[SwitcherooDomainError, _ValT]:
  """Decode ``wire`` via ``codec`` and lift any ``CodecError`` into ``CompilerDomainFault(ArchiveCodecFault)``.

  Args:
      codec: Bidirectional ``Codec[_WireT, _ValT]`` witness.
      wire: Serialized wire representation.

  Returns:
      ``Ok(_ValT)`` on valid wire input or ``Err(CompilerDomainFault)`` on decode failure.
  """
  decoded = codec.decode(wire)
  if isinstance(decoded, Err):
    return Err(CompilerDomainFault(error=ArchiveCodecFault(codec_error=decoded.error)))
  return Ok(decoded.value)


__all__ = [
  "CONFORMED_IR_BYTES_CODEC",
  "CONFORMED_IR_JSON_CODEC",
  "CONFORMED_IR_YAML_CODEC",
  "CONFORMED_LOGICAL_GRAPH_EQ",
  "CONFORMED_LOGICAL_GRAPH_PRETTY",
  "CONFORMED_LOGICAL_NODE_EQ",
  "CONFORMED_PROVEN_ACYCLIC_JSON_CODEC",
  "CONFORMED_SCHEMA_PROOF_PASS",
  "CONFORMED_SHARDING_PROOF_PASS",
  "FROZEN_TENSOR_ARCHIVE_CODEC",
  "FROZEN_TENSOR_ARCHIVE_EQ",
  "FROZEN_TENSOR_ARCHIVE_PYTREE_TYPECLASS",
  "LOGICAL_NODE_REWRITE",
  "SCALAR_TANGENT_EQ",
  "SCALAR_TANGENT_MONOID",
  "SCHEMA_PROOF_PASS",
  "SHARDING_PROOF_PASS",
  "TENSOR_MAP_BYTES_CODEC",
  "TENSOR_MAP_JSON_CODEC",
  "UTF8_BYTES_STR_CODEC",
  "AOTCompilerDictionary",
  "AOTCompilerTypeclass",
  "BackendAlgebraBundle",
  "BackendCapabilityBundle",
  "CanonicalOp",
  "CapabilityKind",
  "CodeEmitterDictionary",
  "CodeEmitterTypeclass",
  "ConformedBackendWitness",
  "ConformedTypedPass",
  "CoreEagerDictionary",
  "CoreEagerTypeclass",
  "DifferentiableOpDictionary",
  "FrozenTensorArchive",
  "GraphCotangentElem",
  "GroundingManifestArg",
  "HostOperand",
  "MinimalCoreEagerPrimitives",
  "OpEvalDictionaries",
  "PyTreeNodeTypeclass",
  "ScalarTangentElem",
  "SpatialLayout",
  "TangentKind",
  "TypedCompilerPass",
  "VariadicCallableProtocol",
  "build_conformed_grounding_pass",
  "build_graph_cotangent_monoid",
  "build_grounding_proof_pass",
  "compose_typed_passes",
  "conform_typed_compiler_pass",
  "conformed_fixpoint_endo_pass",
  "decode_with_domain_codec",
  "derive_core_eager_dictionary",
  "evaluate_canonical_op",
  "evaluate_proven_graph_typeclass",
  "fold_logical_graph",
  "is_symbolic_zero_node",
  "lift_endo_to_conformed_pass",
  "lift_endo_to_typed_compiler_pass",
  "parse_node_to_canonical_op",
  "prove_conformed_full_pipeline",
  "register_traced_module_pytree",
  "rewrite_logical_graph_bottom_up",
  "run_conformed_full_graph_pipeline",
  "tree_flatten",
  "tree_unflatten",
  "tree_unflatten_result",
  "verify_backend_algebra_bundle",
  "verify_core_eager_algebraic_laws",
  "verify_core_eager_typeclass",
  "verify_jvp_vjp_adjoint_law",
]
