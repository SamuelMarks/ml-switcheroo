"""Haskell-Inspired Typeclass Conformance Layer for `ml-switcheroo-compiler` v0.0.3.

Conforms `ml_switcheroo_compiler` v0.0.3 algebraic witnesses, capability protocols,
phase-indexed Kleisli passes, tangent monoids, Reader-style typeclass evaluators,
and bidirectional wire `Codec`s into `ml-switcheroo`'s zero-cost `NewType`s
(`CompilerBackendKey`, `PassName`, `NodeId`), `MLSwitcherooError` domain error
hierarchy, normal-form `ProvenGraph[Phase]` proofs, and pure `CompileM` monad stack.
"""

from __future__ import annotations

import dataclasses
import time
import typing
import uuid
from collections.abc import Callable, Mapping, Sequence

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
  derive_core_eager_dictionary as derive_core_eager_dictionary,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  verify_core_eager_algebraic_laws as verify_core_eager_algebraic_laws,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  verify_core_eager_typeclass as verify_core_eager_typeclass,
)
from ml_switcheroo_compiler.core.errors import CompilerError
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
  fold_graph_monoid as fold_graph_monoid,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  prove_full_graph_pipeline as _raw_prove_full_graph_pipeline,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  rewrite_graph_recursive as rewrite_graph_recursive,
)
from ml_switcheroo_ir.validation.grounding import SnapshotManifestType

from ml_switcheroo.core.compiler.ir import (
  AcyclicSortedPhase,
  Codec,
  CodecError,
  Endo,
  Eq,
  Err,
  GraphTransformPass,
  GroundedPhase,
  LogicalGraph,
  LogicalNode,
  Ok,
  PassExecutionError,
  Pretty,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  ShardingValidPhase,
  canonicalize_compiler_graph,
  rehydrate_compiler_subgraphs,
  run_proven_graph_pass,
)
from ml_switcheroo.core.compiler.proven_pipeline import SnapshotGroundingError
from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity
from ml_switcheroo.core.monad import CompileM, CompileStepResult, DiagnosticLog
from ml_switcheroo.core.tracer import TraceEvent, TraceEventType
from ml_switcheroo.exceptions import (
  BackendEmissionError,
  CompilerCodecError,
  CompilerPassError,
  MLSwitcherooError,
)
from ml_switcheroo.types import (
  CompilerBackendKey,
  NodeId,
  PassName,
  make_node_id,
  make_pass_name,
)

_P1 = typing.TypeVar("_P1")
_P2 = typing.TypeVar("_P2")
_P3 = typing.TypeVar("_P3")
_E = typing.TypeVar("_E", bound=MLSwitcherooError)
_Env = typing.TypeVar("_Env")
_TensorT = typing.TypeVar("_TensorT")
_WireT = typing.TypeVar("_WireT")
_ValT = typing.TypeVar("_ValT")

HostOperand: typing.TypeAlias = float | int | bool | str | Sequence["HostOperand"] | None
GroundingManifestArg: typing.TypeAlias = SnapshotManifestType


class VariadicCallableProtocol(typing.Protocol):
  """Structural protocol for ahead-of-time compiled backend callables."""

  def __call__(self, *args: HostOperand, **kwargs: HostOperand) -> HostOperand:
    """Invoke compiled AOT kernel or graph callable.

    Args:
        *args: Positional host operands.
        **kwargs: Keyword host operands.

    Returns:
        Evaluated host operand result.
    """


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

  Rehydrates subgraphs before each ``step`` invocation and canonicalizes the result
  so ``CONFORMED_LOGICAL_GRAPH_EQ`` converges cleanly even when ``step`` emits
  tensor/ndarray attributes or control-flow subgraphs.

  Args:
      step: Single optimization endomorphism step.
      max_iterations: Maximum fixed-point iteration budget (must be ``>= 1``).

  Returns:
      Bounded fixed-point ``Endo[LogicalGraph]`` producing normal-form graphs.

  Raises:
      ValueError: If ``max_iterations < 1``.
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
      ``ProvenGraph[_P1]`` carrying a normal-form ``LogicalGraph`` and aligned ``ordered_nodes``.
  """
  canon = canonicalize_compiler_graph(proven.graph)
  ordered = tuple(canon.nodes.get(n.id, n) for n in proven.ordered_nodes)
  return ProvenGraph(graph=canon, ordered_nodes=ordered)


@dataclasses.dataclass(frozen=True, slots=True)
class ConformedTypedPass(typing.Generic[_P1, _P2, _E]):
  """Phase-indexed Kleisli compiler pass over ``ProvenGraph`` and ``MLSwitcherooError``.

  Conforms ``ml_switcheroo_compiler.transforms.typeclasses.TypedCompilerPass`` into
  nominal ``PassName`` identifiers, structured ``MLSwitcherooError`` subtypes, and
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
      name=make_pass_name(f"{self.name}>>>{nxt.name}"),
      run_pass=_composed,
    )

  def to_compile_m(self, proven: ProvenGraph[_P1]) -> CompileM[_Env, ProvenGraph[_P2], _E]:
    """Lift execution of this pass on ``proven`` into the pure ``CompileM`` monad stack.

    Emits a structured ``TraceEvent`` on ``Ok`` and a structured ``ERROR``
    ``Diagnostic`` alongside ``Err(_E)`` on failure.

    Args:
        proven: Input ``ProvenGraph[_P1]`` witness.

    Returns:
        ``CompileM[_Env, ProvenGraph[_P2], _E]`` computation.
    """

    def _step(_env: _Env) -> CompileStepResult[ProvenGraph[_P2], _E]:
      """Execute pass inside ``CompileM`` and record ``DiagnosticLog`` telemetry.

      Args:
          _env: Reader environment (unused by pure graph passes).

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
          metadata={"pass_name": str(self.name), "node_count": len(res.value.ordered_nodes)},
        )
        return CompileStepResult(outcome=res, log=DiagnosticLog(trace_events=(event,)))
      diag = Diagnostic(
        code="COMPILER_PASS_ERROR",
        severity=DiagnosticSeverity.ERROR,
        message=f"Pass '{self.name}' failed: {res.error}",
      )
      return CompileStepResult(outcome=res, log=DiagnosticLog(diagnostics=(diag,)))

    return CompileM(_runner=_step)


def conform_typed_compiler_pass(
  compiler_pass: TypedCompilerPass[_P1, _P2],
  error_ctor: Callable[[str], _E],
) -> ConformedTypedPass[_P1, _P2, _E]:
  """Conform a ``TypedCompilerPass[_P1, _P2]`` (`Err[str]`) into ``ConformedTypedPass[_P1, _P2, _E]``.

  Args:
      compiler_pass: ``ml_switcheroo_compiler`` phase-indexed pass returning ``Result[str, ProvenGraph[_P2]]``.
      error_ctor: Domain exception constructor mapping diagnostic strings into ``_E``.

  Returns:
      ``ConformedTypedPass[_P1, _P2, _E]`` operating over normal-form ``ProvenGraph`` witnesses.
  """

  def _wrapped(proven: ProvenGraph[_P1]) -> Result[_E, ProvenGraph[_P2]]:
    """Invoke ``compiler_pass`` on normal-form ``proven`` and lift ``Err(str)`` via ``error_ctor``.

    Args:
        proven: Normal-form ``ProvenGraph[_P1]``.

    Returns:
        ``Ok(ProvenGraph[_P2])`` or ``Err(_E)``.
    """
    norm_in = _normalize_proven_graph(proven)
    raw_res = compiler_pass.run_pass(norm_in)
    if isinstance(raw_res, Err):
      return Err(error_ctor(raw_res.error))
    return Ok(_normalize_proven_graph(raw_res.value))

  return ConformedTypedPass(
    name=make_pass_name(compiler_pass.name),
    run_pass=_wrapped,
  )


def lift_endo_to_typed_compiler_pass(
  name: PassName | str,
  endo: Endo[LogicalGraph],
) -> TypedCompilerPass[_P1, _P1]:
  """Lift a pure ``Endo[LogicalGraph]`` into an ``ml_switcheroo_compiler`` ``TypedCompilerPass[_P1, _P1]``.

  Args:
      name: Pass identifier string or ``PassName``.
      endo: Pure ``Endo[LogicalGraph]`` transformation.

  Returns:
      Phase-preserving ``TypedCompilerPass[_P1, _P1]``.
  """
  pass_name = make_pass_name(str(name))
  ir_pass = GraphTransformPass(
    name=str(pass_name),
    apply=lambda g: canonicalize_compiler_graph(endo.app(rehydrate_compiler_subgraphs(g))),
  )

  def _run(proven: ProvenGraph[_P1]) -> Result[str, ProvenGraph[_P1]]:
    """Execute ``ir_pass`` via ``run_proven_graph_pass`` and project ``Err`` to ``str``.

    Args:
        proven: Input ``ProvenGraph[_P1]``.

    Returns:
        ``Ok(ProvenGraph[_P1])`` or ``Err(str)``.
    """
    res = run_proven_graph_pass(proven, ir_pass)
    if isinstance(res, Err):
      return Err(str(res.error))
    return Ok(res.value)

  return TypedCompilerPass(name=str(pass_name), run_pass=_run)


def lift_endo_to_conformed_pass(
  name: PassName | str,
  endo: Endo[LogicalGraph],
) -> ConformedTypedPass[_P1, _P1, PassExecutionError]:
  """Lift a pure ``Endo[LogicalGraph]`` into a ``ConformedTypedPass[_P1, _P1, PassExecutionError]``.

  Args:
      name: Pass identifier string or ``PassName``.
      endo: Pure ``Endo[LogicalGraph]`` transformation.

  Returns:
      Phase-preserving ``ConformedTypedPass[_P1, _P1, PassExecutionError]``.
  """
  typed_pass: TypedCompilerPass[_P1, _P1] = lift_endo_to_typed_compiler_pass(name, endo)
  return conform_typed_compiler_pass(typed_pass, PassExecutionError)


CONFORMED_SCHEMA_PROOF_PASS: ConformedTypedPass[
  AcyclicSortedPhase,
  SchemaValidPhase,
  CompilerPassError,
] = conform_typed_compiler_pass(SCHEMA_PROOF_PASS, CompilerPassError)

CONFORMED_SHARDING_PROOF_PASS: ConformedTypedPass[
  SchemaValidPhase,
  ShardingValidPhase,
  CompilerPassError,
] = conform_typed_compiler_pass(SHARDING_PROOF_PASS, CompilerPassError)


def build_conformed_grounding_pass(
  snapshots_path: GroundingManifestArg = None,
) -> ConformedTypedPass[ShardingValidPhase, GroundedPhase, SnapshotGroundingError]:
  """Build a conformed ``ShardingValidPhase -> GroundedPhase`` proof pass raising ``SnapshotGroundingError``.

  Args:
      snapshots_path: Optional snapshot manifest mapping or filesystem path.

  Returns:
      ``ConformedTypedPass[ShardingValidPhase, GroundedPhase, SnapshotGroundingError]``.
  """
  raw_pass = build_grounding_proof_pass(snapshots_path=snapshots_path)
  return conform_typed_compiler_pass(
    raw_pass,
    lambda msg: SnapshotGroundingError(message=msg),
  )


def run_conformed_full_graph_pipeline(
  graph: LogicalGraph,
  snapshots_path: GroundingManifestArg = None,
) -> Result[CompilerPassError, ProvenGraph[GroundedPhase]]:
  """Execute ``ml_switcheroo_compiler``'s full proof pipeline returning ``Result[CompilerPassError, ProvenGraph[GroundedPhase]]``.

  Args:
      graph: Raw or normal-form ``LogicalGraph`` to validate through acyclicity, schema, sharding, and grounding.
      snapshots_path: Optional snapshot manifest mapping or filesystem path.

  Returns:
      ``Ok(ProvenGraph[GroundedPhase])`` in normal form, or ``Err(CompilerPassError)``.
  """
  canon = canonicalize_compiler_graph(graph)
  raw_res = _raw_prove_full_graph_pipeline(canon, snapshots_path=snapshots_path)
  if isinstance(raw_res, Err):
    return Err(CompilerPassError(raw_res.error))
  return Ok(_normalize_proven_graph(raw_res.value))


@dataclasses.dataclass(frozen=True, slots=True)
class ConformedBackendWitness:
  """Static capability witness dictionary for an ``ml-switcheroo-compiler`` backend instance.

  Mirrors ``DialectCapabilities`` for hardware/edge compiler generators, bundling
  nominal ``CompilerBackendKey``, ``CapabilityKind`` traits, ``CodeEmitterTypeclass``,
  and optional ``AOTCompilerTypeclass`` with ``Result`` and ``CompileM`` emission.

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

  def emit_result(self) -> Result[BackendEmissionError, str]:
    """Invoke ``self.code_emitter.generate()`` inside a total ``Result[BackendEmissionError, str]``.

    Returns:
        ``Ok(str)`` non-empty target source or ``Err(BackendEmissionError)``.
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
      return Err(BackendEmissionError(f"Backend '{self.backend_key}' failed during code emission: {exc}"))
    if not emitted or not emitted.strip():
      return Err(BackendEmissionError(f"Backend '{self.backend_key}' produced empty code output."))
    return Ok(emitted)

  def emit_compile_m(self) -> CompileM[_Env, str, BackendEmissionError]:
    """Lift ``self.emit_result()`` into the pure ``CompileM`` monad stack.

    Returns:
        ``CompileM[_Env, str, BackendEmissionError]`` recording trace or error diagnostics.
    """

    def _step(_env: _Env) -> CompileStepResult[str, BackendEmissionError]:
      """Execute backend code emission inside ``CompileM``.

      Args:
          _env: Reader environment.

      Returns:
          ``CompileStepResult[str, BackendEmissionError]``.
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
        message=str(res.error),
      )
      return CompileStepResult(outcome=res, log=DiagnosticLog(diagnostics=(diag,)))

    return CompileM(_runner=_step)


def evaluate_proven_graph_typeclass(
  proven: ProvenGraph[AcyclicSortedPhase],
  inputs: Mapping[NodeId | str, _TensorT],
  eager_dict: CoreEagerTypeclass[_TensorT],
) -> Result[CompilerPassError, dict[NodeId, _TensorT]]:
  """Evaluate ``proven`` purely via dictionary-passing ``CoreEagerTypeclass[_TensorT]``.

  Conforms ``ml_switcheroo_compiler.interpreter.typeclass_evaluator.evaluate_graph_with_typeclass``
  from raw ``str`` keys and ``Err[str]`` into ``ProvenGraph[AcyclicSortedPhase]``, nominal
  ``NodeId`` output keys, and ``CompilerPassError``.

  Args:
      proven: Acyclic topologically sorted ``ProvenGraph[AcyclicSortedPhase]``.
      inputs: Mapping from ``NodeId`` (or raw string identifier) to ``_TensorT`` values.
      eager_dict: Explicit ``CoreEagerTypeclass[_TensorT]`` witness dictionary.

  Returns:
      ``Ok(dict[NodeId, _TensorT])`` or ``Err(CompilerPassError)``.
  """
  str_inputs: dict[str, _TensorT] = {str(make_node_id(str(k))): v for k, v in inputs.items()}
  rehydrated = rehydrate_compiler_subgraphs(proven.graph)
  raw_res = evaluate_graph_with_typeclass(rehydrated, str_inputs, eager_dict)
  if isinstance(raw_res, Err):
    return Err(CompilerPassError(raw_res.error))
  return Ok({make_node_id(k): v for k, v in raw_res.value.items()})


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
) -> Result[CompilerCodecError, _ValT]:
  """Decode ``wire`` using ``codec``, lifting ``Err(CodecError)`` into ``Err(CompilerCodecError)``.

  Args:
      codec: Bidirectional ``Codec[_WireT, _ValT]`` witness.
      wire: Raw wire representation to decode.

  Returns:
      ``Ok(_ValT)`` on valid wire input or ``Err(CompilerCodecError)``.
  """
  res = codec.decode(wire)
  if isinstance(res, Err):
    return Err(CompilerCodecError(str(res.error.message)))
  return Ok(res.value)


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
  "BackendCapabilityBundle",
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
  "ScalarTangentElem",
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
  "evaluate_proven_graph_typeclass",
  "fold_graph_monoid",
  "is_symbolic_zero_node",
  "lift_endo_to_conformed_pass",
  "lift_endo_to_typed_compiler_pass",
  "rewrite_graph_recursive",
  "run_conformed_full_graph_pipeline",
  "verify_core_eager_algebraic_laws",
  "verify_core_eager_typeclass",
  "verify_jvp_vjp_adjoint_law",
]
