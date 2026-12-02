"""Declarative Multi-Pass Compiler Transformation Bridge (`Endo`, `compose_passes`, `fixpoint_graph_pass`).

Composes `ml_switcheroo_ir` algebraic graph passes (`SHAPE_CONSTANT_PROP_PASS`,
`CSE_PASS`, `DCE_PASS`) via `Endo`, `compose_passes`, and `fixpoint_graph_pass`
across `OptimizationLevel.O0`, `O1`, `O2`, and `O3`, while bridging optional
`ml_switcheroo_compiler.transforms.passes` callables through explicit static
protocols without `inspect.getmembers` reflection.
"""

from __future__ import annotations

import importlib
import logging
import types
import typing
from collections.abc import Callable, Mapping

import libcst as cst
from ml_switcheroo_ir import (
  ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
  CSE_PASS,
  DCE_PASS,
  SHAPE_CONSTANT_PROP_PASS,
  AcyclicSortedPhase,
  Endo,
  GraphTransformPass,
  LogicalGraph,
  Monoid,
  Ok,
  ProvenGraph,
  compose_passes,
  fixpoint_graph_pass,
)
from ml_switcheroo_ir.typeclasses import endo_monoid
from typing_extensions import override

from ml_switcheroo.config import OptimizationLevel
from ml_switcheroo.core.bootstrap import ensure_compiler_and_zero_on_path as ensure_compiler_and_zero_on_path
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  ConformedTypedPass,
  lift_endo_to_conformed_pass,
)
from ml_switcheroo.core.compiler.ir import (
  canonicalize_compiler_graph,
  rehydrate_compiler_subgraphs,
  run_proven_graph_pass,
)
from ml_switcheroo.core.compiler.sharding import ShardingInferencePass, estimate_tensor_memory
from ml_switcheroo.core.tracer import TraceLogger
from ml_switcheroo.errors import SwitcherooDomainError
from ml_switcheroo.types import PassName, parse_pass_name

_PhaseT = typing.TypeVar("_PhaseT")


def _conditional_dce(graph: LogicalGraph) -> LogicalGraph:
  """Apply `DCE_PASS` when `graph.outputs` is non-empty, otherwise return `graph` unchanged.

  Args:
      graph: Input `LogicalGraph`.

  Returns:
      Dead-code-eliminated `LogicalGraph` if outputs are declared, else `graph`.
  """
  if not graph.outputs:
    return graph
  return DCE_PASS(graph)


CONDITIONAL_DCE_PASS: GraphTransformPass = GraphTransformPass(
  name="conditional_eliminate_dead_nodes",
  apply=_conditional_dce,
)

OPTIMIZATION_LEVEL_PASS_TABLE: Mapping[OptimizationLevel, GraphTransformPass] = types.MappingProxyType(
  {
    OptimizationLevel.O0: SHAPE_CONSTANT_PROP_PASS,
    OptimizationLevel.O1: compose_passes(SHAPE_CONSTANT_PROP_PASS, CONDITIONAL_DCE_PASS),
    OptimizationLevel.O2: fixpoint_graph_pass(
      compose_passes(SHAPE_CONSTANT_PROP_PASS, CSE_PASS, CONDITIONAL_DCE_PASS),
      max_iterations=4,
    ),
    OptimizationLevel.O3: fixpoint_graph_pass(
      compose_passes(SHAPE_CONSTANT_PROP_PASS, CSE_PASS, CONDITIONAL_DCE_PASS),
      max_iterations=8,
    ),
  }
)

OPTIMIZATION_LEVEL_ENDO_TABLE: Mapping[OptimizationLevel, Endo[LogicalGraph]] = types.MappingProxyType(
  {level: Endo(app=pass_obj.apply) for level, pass_obj in OPTIMIZATION_LEVEL_PASS_TABLE.items()}
)


def build_optimization_endo(
  opt_level: OptimizationLevel,
  extra_endos: tuple[Endo[LogicalGraph], ...] = (),
) -> Endo[LogicalGraph]:
  """Compose the canonical `Endo[LogicalGraph]` for `opt_level` with optional `extra_endos` via `endo_monoid()`.

  Args:
      opt_level: Target `OptimizationLevel` (`O0`, `O1`, `O2`, `O3`).
      extra_endos: Optional additional `Endo[LogicalGraph]` passes executed after `opt_level`.

  Returns:
      Monoidally composed `Endo[LogicalGraph]`.
  """
  base = OPTIMIZATION_LEVEL_ENDO_TABLE[opt_level]
  if not extra_endos:
    return base
  graph_endo: Monoid[Endo[LogicalGraph]] = endo_monoid()
  ordered = (base, *extra_endos)
  return graph_endo.mconcat(reversed(ordered))


def run_acyclic_canonical_optimize_pipeline(
  proven: ProvenGraph[AcyclicSortedPhase],
) -> ProvenGraph[AcyclicSortedPhase]:
  """Run `ml_switcheroo_ir`'s `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE` over `ProvenGraph[AcyclicSortedPhase]`.

  When `proven.graph.outputs` is empty, applies shape/constant propagation + CSE without
  pruning output-less intermediate nodes; otherwise delegates directly to
  `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE`.

  Args:
      proven: Acyclic proven graph witness (or any covariant cumulative subtype).

  Returns:
      Optimized `ProvenGraph[AcyclicSortedPhase]` in canonical normal form.
  """
  if proven.frozen_graph.outputs:
    return ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE(proven)
  res = run_proven_graph_pass(proven, compose_passes(SHAPE_CONSTANT_PROP_PASS, CSE_PASS))
  return res.value if isinstance(res, Ok) else proven


def _sync_graph_with_pure_pass(graph: LogicalGraph, pass_fn: GraphTransformPass) -> None:
  """Execute `pass_fn` via `run_proven_graph_pass` (or pure invocation on cyclic graphs) and sync onto `graph`.

  Args:
      graph: Target `LogicalGraph` boundary container.
      pass_fn: Pure `GraphTransformPass` witness.
  """
  canon_in = canonicalize_compiler_graph(graph)
  proven_in: ProvenGraph[str] = ProvenGraph.mint(canon_in, ordered_nodes=tuple(canon_in.nodes.values()))
  res = run_proven_graph_pass(proven_in, pass_fn)
  updated = res.value.thaw() if isinstance(res, Ok) else canonicalize_compiler_graph(pass_fn(canon_in))
  graph.replace_nodes(updated.nodes)
  graph.inputs = list(updated.inputs)
  graph.outputs = list(updated.outputs)
  graph.edges = list(updated.edges)
  graph.mesh = updated.mesh


def _load_compiler_passes_module() -> types.ModuleType | None:
  """Import `ml_switcheroo_compiler.transforms.passes` if available.

  Returns:
      Imported passes module or `None` if unavailable.
  """
  ensure_compiler_and_zero_on_path()
  try:
    return importlib.import_module("ml_switcheroo_compiler.transforms.passes")
  except ImportError:
    return None


def _load_pass_manager_module() -> types.ModuleType | None:
  """Import `ml_switcheroo_compiler.transforms.pass_manager` if available.

  Returns:
      Imported pass_manager module or `None` if unavailable.
  """
  ensure_compiler_and_zero_on_path()
  try:
    return importlib.import_module("ml_switcheroo_compiler.transforms.pass_manager")
  except ImportError:
    return None


@typing.runtime_checkable
class _GraphPassCallableProtocol(typing.Protocol):
  """Protocol for single-argument `LogicalGraph` compiler pass callables."""

  def __call__(self, graph: LogicalGraph) -> LogicalGraph | None:
    """Apply pass transformation to `graph`.

    Args:
        graph: Target `LogicalGraph`.

    Returns:
        Optional updated `LogicalGraph` or `None` when mutated in-place.
    """


@typing.runtime_checkable
class _PassManagerInstanceProtocol(typing.Protocol):
  """Protocol for `ml_switcheroo_compiler.transforms.pass_manager.PassManager` instances."""

  def add_pass(self, pass_fn: _GraphPassCallableProtocol, name: str = "") -> None:
    """Register a pass callable with the pass manager.

    Args:
        pass_fn: Pass callable.
        name: Human-readable pass identifier.
    """

  def run_until_converged(self, graph: LogicalGraph, max_iterations: int = 5) -> LogicalGraph:
    """Execute registered passes iteratively until convergence.

    Args:
        graph: Input `LogicalGraph`.
        max_iterations: Maximum fixpoint iterations.

    Returns:
        Converged `LogicalGraph`.
    """


@typing.runtime_checkable
class _PassManagerModuleProtocol(typing.Protocol):
  """Protocol for `ml_switcheroo_compiler.transforms.pass_manager` module.

  Attributes:
      PassManager: Pass manager constructor.
  """

  PassManager: Callable[[], _PassManagerInstanceProtocol]


@typing.runtime_checkable
class _PolyfillLoweringBearer(typing.Protocol):
  """Protocol for modules providing `polyfill_lowering_pass`.

  Attributes:
      polyfill_lowering_pass: Pass callable.
  """

  polyfill_lowering_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _TypePromotionBearer(typing.Protocol):
  """Protocol for modules providing `type_promotion_explicitizer_pass`.

  Attributes:
      type_promotion_explicitizer_pass: Pass callable.
  """

  type_promotion_explicitizer_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _BroadcastBearer(typing.Protocol):
  """Protocol for modules providing `broadcast_explicitizer_pass`.

  Attributes:
      broadcast_explicitizer_pass: Pass callable.
  """

  broadcast_explicitizer_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _ShapeInferenceBearer(typing.Protocol):
  """Protocol for modules providing `shape_inference_pass`.

  Attributes:
      shape_inference_pass: Pass callable.
  """

  shape_inference_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _DtypeInferenceBearer(typing.Protocol):
  """Protocol for modules providing `dtype_inference_pass`.

  Attributes:
      dtype_inference_pass: Pass callable.
  """

  dtype_inference_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _ConstantFoldingBearer(typing.Protocol):
  """Protocol for modules providing `constant_folding_pass`.

  Attributes:
      constant_folding_pass: Pass callable.
  """

  constant_folding_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _CanonicalizeBearer(typing.Protocol):
  """Protocol for modules providing `canonicalize_pass`.

  Attributes:
      canonicalize_pass: Pass callable.
  """

  canonicalize_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _CseBearer(typing.Protocol):
  """Protocol for modules providing `common_subexpression_elimination_pass`.

  Attributes:
      common_subexpression_elimination_pass: Pass callable.
  """

  common_subexpression_elimination_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _BatchNormFoldingBearer(typing.Protocol):
  """Protocol for modules providing `batch_norm_folding_pass`.

  Attributes:
      batch_norm_folding_pass: Pass callable.
  """

  batch_norm_folding_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _ControlFlowOptBearer(typing.Protocol):
  """Protocol for modules providing `control_flow_optimization_pass`.

  Attributes:
      control_flow_optimization_pass: Pass callable.
  """

  control_flow_optimization_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _DceBearer(typing.Protocol):
  """Protocol for modules providing `dead_code_elimination_pass`.

  Attributes:
      dead_code_elimination_pass: Pass callable.
  """

  dead_code_elimination_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _OperatorFusionBearer(typing.Protocol):
  """Protocol for modules providing `operator_fusion_pass`.

  Attributes:
      operator_fusion_pass: Pass callable.
  """

  operator_fusion_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _GraphSchedulingBearer(typing.Protocol):
  """Protocol for modules providing `graph_scheduling_pass`.

  Attributes:
      graph_scheduling_pass: Pass callable.
  """

  graph_scheduling_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _BufferAllocationBearer(typing.Protocol):
  """Protocol for modules providing `buffer_allocation_pass`.

  Attributes:
      buffer_allocation_pass: Pass callable.
  """

  buffer_allocation_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _MixedPrecisionBearer(typing.Protocol):
  """Protocol for modules providing `mixed_precision_pass`.

  Attributes:
      mixed_precision_pass: Pass callable.
  """

  mixed_precision_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _LoopTilingBearer(typing.Protocol):
  """Protocol for modules providing `loop_tiling_pass`.

  Attributes:
      loop_tiling_pass: Pass callable.
  """

  loop_tiling_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _LoopUnrollingBearer(typing.Protocol):
  """Protocol for modules providing `loop_unrolling_pass`.

  Attributes:
      loop_unrolling_pass: Pass callable.
  """

  loop_unrolling_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _VectorizationBearer(typing.Protocol):
  """Protocol for modules providing `vectorization_pass`.

  Attributes:
      vectorization_pass: Pass callable.
  """

  vectorization_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _ParallelScanBearer(typing.Protocol):
  """Protocol for modules providing `parallel_scan_pass`.

  Attributes:
      parallel_scan_pass: Pass callable.
  """

  parallel_scan_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _RematerializationBearer(typing.Protocol):
  """Protocol for modules providing `rematerialization_pass`.

  Attributes:
      rematerialization_pass: Pass callable.
  """

  rematerialization_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _SpmdPartitioningBearer(typing.Protocol):
  """Protocol for modules providing `spmd_partitioning_pass`.

  Attributes:
      spmd_partitioning_pass: Pass callable.
  """

  spmd_partitioning_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _InjectSpmdCommBearer(typing.Protocol):
  """Protocol for modules providing `inject_spmd_communication_pass`.

  Attributes:
      inject_spmd_communication_pass: Pass callable.
  """

  inject_spmd_communication_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _LiftStateBearer(typing.Protocol):
  """Protocol for modules providing `lift_state_pass`.

  Attributes:
      lift_state_pass: Pass callable.
  """

  lift_state_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _StateLoweringBearer(typing.Protocol):
  """Protocol for modules providing `state_lowering_pass`.

  Attributes:
      state_lowering_pass: Pass callable.
  """

  state_lowering_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _GoodPassBearer(typing.Protocol):
  """Protocol for test modules providing `good_pass`.

  Attributes:
      good_pass: Pass callable.
  """

  good_pass: _GraphPassCallableProtocol


@typing.runtime_checkable
class _BadPassBearer(typing.Protocol):
  """Protocol for test modules providing `bad_pass`.

  Attributes:
      bad_pass: Pass callable.
  """

  bad_pass: _GraphPassCallableProtocol


_COMPILER_PASS_EXTRACTORS: Mapping[str, Callable[[types.ModuleType], _GraphPassCallableProtocol | None]] = (
  types.MappingProxyType(
    {
      "polyfill_lowering_pass": lambda m: m.polyfill_lowering_pass if isinstance(m, _PolyfillLoweringBearer) else None,
      "type_promotion_explicitizer_pass": lambda m: (
        m.type_promotion_explicitizer_pass if isinstance(m, _TypePromotionBearer) else None
      ),
      "broadcast_explicitizer_pass": lambda m: m.broadcast_explicitizer_pass if isinstance(m, _BroadcastBearer) else None,
      "shape_inference_pass": lambda m: m.shape_inference_pass if isinstance(m, _ShapeInferenceBearer) else None,
      "dtype_inference_pass": lambda m: m.dtype_inference_pass if isinstance(m, _DtypeInferenceBearer) else None,
      "constant_folding_pass": lambda m: m.constant_folding_pass if isinstance(m, _ConstantFoldingBearer) else None,
      "canonicalize_pass": lambda m: m.canonicalize_pass if isinstance(m, _CanonicalizeBearer) else None,
      "common_subexpression_elimination_pass": lambda m: (
        m.common_subexpression_elimination_pass if isinstance(m, _CseBearer) else None
      ),
      "batch_norm_folding_pass": lambda m: m.batch_norm_folding_pass if isinstance(m, _BatchNormFoldingBearer) else None,
      "control_flow_optimization_pass": lambda m: (
        m.control_flow_optimization_pass if isinstance(m, _ControlFlowOptBearer) else None
      ),
      "dead_code_elimination_pass": lambda m: m.dead_code_elimination_pass if isinstance(m, _DceBearer) else None,
      "operator_fusion_pass": lambda m: m.operator_fusion_pass if isinstance(m, _OperatorFusionBearer) else None,
      "graph_scheduling_pass": lambda m: m.graph_scheduling_pass if isinstance(m, _GraphSchedulingBearer) else None,
      "buffer_allocation_pass": lambda m: m.buffer_allocation_pass if isinstance(m, _BufferAllocationBearer) else None,
      "mixed_precision_pass": lambda m: m.mixed_precision_pass if isinstance(m, _MixedPrecisionBearer) else None,
      "loop_tiling_pass": lambda m: m.loop_tiling_pass if isinstance(m, _LoopTilingBearer) else None,
      "loop_unrolling_pass": lambda m: m.loop_unrolling_pass if isinstance(m, _LoopUnrollingBearer) else None,
      "vectorization_pass": lambda m: m.vectorization_pass if isinstance(m, _VectorizationBearer) else None,
      "parallel_scan_pass": lambda m: m.parallel_scan_pass if isinstance(m, _ParallelScanBearer) else None,
      "rematerialization_pass": lambda m: m.rematerialization_pass if isinstance(m, _RematerializationBearer) else None,
      "spmd_partitioning_pass": lambda m: m.spmd_partitioning_pass if isinstance(m, _SpmdPartitioningBearer) else None,
      "inject_spmd_communication_pass": lambda m: (
        m.inject_spmd_communication_pass if isinstance(m, _InjectSpmdCommBearer) else None
      ),
      "lift_state_pass": lambda m: m.lift_state_pass if isinstance(m, _LiftStateBearer) else None,
      "state_lowering_pass": lambda m: m.state_lowering_pass if isinstance(m, _StateLoweringBearer) else None,
      "good_pass": lambda m: m.good_pass if isinstance(m, _GoodPassBearer) else None,
      "bad_pass": lambda m: m.bad_pass if isinstance(m, _BadPassBearer) else None,
    }
  )
)


def _lookup_graph_pass(passes_mod: types.ModuleType, pass_name: str) -> _GraphPassCallableProtocol | None:
  """Look up a declared graph pass callable from `passes_mod` via explicit typed protocols.

  Args:
      passes_mod: Loaded `ml_switcheroo_compiler.transforms.passes` module.
      pass_name: Declared pass identifier in `_COMPILER_PASS_EXTRACTORS`.

  Returns:
      Matching `_GraphPassCallableProtocol` if present, otherwise `None`.
  """
  extractor = _COMPILER_PASS_EXTRACTORS.get(pass_name)
  if extractor is None:
    return None
  candidate = extractor(passes_mod)
  return candidate if isinstance(candidate, _GraphPassCallableProtocol) else None


def _invoke_graph_pass(passes_mod: types.ModuleType, pass_name: str, graph: LogicalGraph) -> bool:
  """Invoke a single named pass on `graph` safely.

  Args:
      passes_mod: Loaded `ml_switcheroo_compiler.transforms.passes` module.
      pass_name: Function name of the pass to execute.
      graph: Target `LogicalGraph` to transform.

  Returns:
      `True` if the pass executed without raising an exception.
  """
  pass_fn = _lookup_graph_pass(passes_mod, pass_name)
  if pass_fn is None:
    return False
  try:
    pass_fn(graph)
    return True
  except (ValueError, TypeError, KeyError, IndexError, RuntimeError):
    return False


def lift_compiler_pass_endo(pass_name: PassName | str) -> Endo[LogicalGraph]:
  """Lift a named `ml_switcheroo_compiler.transforms.passes` callable into a pure `Endo[LogicalGraph]`.

  Rehydrates control-flow subgraphs on an isolated clone prior to invoking the compiler
  pass and projects the output back into `ml_switcheroo_ir` v0.0.8 normal form.

  Args:
      pass_name: Validated `PassName` or string identifier of the compiler pass.

  Returns:
      Pure `Endo[LogicalGraph]` suitable for `endo_monoid()` and `conformed_fixpoint_endo_pass`.
  """
  parsed = parse_pass_name(str(pass_name))
  valid_name = parsed.value if isinstance(parsed, Ok) else PassName("anonymous_pass")

  def _apply(graph: LogicalGraph) -> LogicalGraph:
    """Apply `valid_name` purely to an isolated rehydrated clone of `graph`.

    Args:
        graph: Input `LogicalGraph`.

    Returns:
        Normal-form `LogicalGraph` after pass execution (or canonicalized input on skip/error).
    """
    passes_mod = _load_compiler_passes_module()
    if passes_mod is None:
      return canonicalize_compiler_graph(graph)
    pass_fn = _lookup_graph_pass(passes_mod, str(valid_name))
    if pass_fn is None:
      return canonicalize_compiler_graph(graph)
    working = rehydrate_compiler_subgraphs(graph)
    try:
      maybe_out = pass_fn(working)
      out_graph = maybe_out if isinstance(maybe_out, LogicalGraph) else working
      return canonicalize_compiler_graph(out_graph)
    except (ValueError, TypeError, KeyError, IndexError, RuntimeError):
      return canonicalize_compiler_graph(graph)

  return Endo(app=_apply)


def lift_compiler_pass_typed(
  pass_name: PassName | str,
) -> ConformedTypedPass[_PhaseT, _PhaseT, SwitcherooDomainError]:
  """Lift a named `ml_switcheroo_compiler.transforms.passes` pass into a phase-preserving `ConformedTypedPass`.

  Args:
      pass_name: Validated `PassName` or string identifier of the compiler pass.

  Returns:
      `ConformedTypedPass[_PhaseT, _PhaseT, SwitcherooDomainError]` composable via `.and_then()` and `.to_compile_m()`.
  """
  parsed = parse_pass_name(str(pass_name))
  valid_name = parsed.value if isinstance(parsed, Ok) else PassName("anonymous_pass")
  return lift_endo_to_conformed_pass(valid_name, lift_compiler_pass_endo(valid_name))


def _run_named_passes(
  passes_mod: types.ModuleType | None,
  pass_names: tuple[str, ...],
  graph: LogicalGraph,
) -> list[str]:
  """Invoke a sequence of named passes on `graph` when `passes_mod` is available.

  Args:
      passes_mod: Loaded `ml_switcheroo_compiler.transforms.passes` module or `None`.
      pass_names: Tuple of pass function names to invoke.
      graph: Target `LogicalGraph` to transform.

  Returns:
      Ordered list of successfully executed pass names.
  """
  if passes_mod is None:
    return []
  return [p_name for p_name in pass_names if _invoke_graph_pass(passes_mod, p_name, graph)]


def run_canonicalization_passes(graph: LogicalGraph) -> list[str]:
  """Run O0 canonicalization and type/shape inference passes on `graph`.

  Args:
      graph: Target `LogicalGraph` to canonicalize.

  Returns:
      Ordered list of executed pass names.
  """
  passes_mod = _load_compiler_passes_module()
  executed = _run_named_passes(
    passes_mod,
    (
      "polyfill_lowering_pass",
      "type_promotion_explicitizer_pass",
      "broadcast_explicitizer_pass",
      "shape_inference_pass",
      "dtype_inference_pass",
    ),
    graph,
  )
  _sync_graph_with_pure_pass(graph, OPTIMIZATION_LEVEL_PASS_TABLE[OptimizationLevel.O0])
  executed.append("propagate_shapes_and_constants")
  return executed


def run_algebraic_simplification_passes(graph: LogicalGraph, include_cse_and_bn: bool = True) -> list[str]:
  """Run O1/O2 constant folding, dead code elimination, CSE, and batch-norm folding passes.

  Args:
      graph: Target `LogicalGraph` to simplify.
      include_cse_and_bn: If `True`, also runs CSE, batch-norm folding, and control-flow optimization.

  Returns:
      Ordered list of executed pass names.
  """
  passes_mod = _load_compiler_passes_module()
  executed = _run_named_passes(passes_mod, ("constant_folding_pass",), graph)

  if include_cse_and_bn:
    executed.extend(
      _run_named_passes(
        passes_mod,
        (
          "common_subexpression_elimination_pass",
          "batch_norm_folding_pass",
          "control_flow_optimization_pass",
        ),
        graph,
      )
    )
    if graph.outputs:
      executed.extend(_run_named_passes(passes_mod, ("dead_code_elimination_pass",), graph))
    _sync_graph_with_pure_pass(graph, OPTIMIZATION_LEVEL_PASS_TABLE[OptimizationLevel.O2])
    executed.append("propagate_shapes_and_constants")
    executed.append("eliminate_common_subexpressions")
    if graph.outputs:
      executed.append("eliminate_dead_nodes")
  else:
    if graph.outputs:
      executed.extend(_run_named_passes(passes_mod, ("dead_code_elimination_pass",), graph))
    _sync_graph_with_pure_pass(graph, OPTIMIZATION_LEVEL_PASS_TABLE[OptimizationLevel.O1])
    executed.append("propagate_shapes_and_constants")
    if graph.outputs:
      executed.append("eliminate_dead_nodes")

  return executed


def run_fusion_and_scheduling_passes(
  graph: LogicalGraph,
  include_aggressive: bool = False,
) -> list[str]:
  """Run O2/O3 operator fusion, scheduling, buffer allocation, and aggressive loop/SPMD passes.

  Args:
      graph: Target `LogicalGraph` to optimize.
      include_aggressive: If `True` (O3), runs mixed precision, loop tiling/unrolling,
          vectorization, parallel scan, rematerialization, SPMD, and state lifting/lowering.

  Returns:
      Ordered list of executed pass names.
  """
  passes_mod = _load_compiler_passes_module()
  executed = _run_named_passes(
    passes_mod,
    (
      "operator_fusion_pass",
      "graph_scheduling_pass",
      "buffer_allocation_pass",
    ),
    graph,
  )

  if include_aggressive:
    executed.extend(
      _run_named_passes(
        passes_mod,
        (
          "mixed_precision_pass",
          "loop_tiling_pass",
          "loop_unrolling_pass",
          "vectorization_pass",
          "parallel_scan_pass",
          "rematerialization_pass",
          "spmd_partitioning_pass",
          "inject_spmd_communication_pass",
          "lift_state_pass",
          "state_lowering_pass",
        ),
        graph,
      )
    )
    _sync_graph_with_pure_pass(graph, OPTIMIZATION_LEVEL_PASS_TABLE[OptimizationLevel.O3])

  return executed


def run_multi_pass_optimizer(
  graph: LogicalGraph,
  opt_level: OptimizationLevel = OptimizationLevel.O2,
  tracer: TraceLogger | None = None,
) -> tuple[LogicalGraph, list[str]]:
  """Execute declarative multi-pass `LogicalGraph` optimization according to `opt_level`.

  Composes `ml_switcheroo_ir` algebraic passes via `OPTIMIZATION_LEVEL_PASS_TABLE`
  (`compose_passes` + `fixpoint_graph_pass`) alongside optional
  `ml_switcheroo_compiler.transforms.PassManager` passes.

  Args:
      graph: Shared `ml_switcheroo_ir.LogicalGraph` to optimize.
      opt_level: Requested `OptimizationLevel` (`O0`, `O1`, `O2`, `O3`).
      tracer: Optional `TraceLogger` for recording pass execution telemetry.

  Returns:
      Tuple of `(optimized_graph, executed_pass_names)`.
  """
  executed_passes: list[str] = []

  if tracer is not None:
    tracer.start_phase("Multi-Pass Compiler Optimizer", f"Level {opt_level.value}")

  # 1. Canonicalization (O0+)
  executed_passes.extend(run_canonicalization_passes(graph))

  # 2. Algebraic Simplification (O1+)
  if opt_level in (OptimizationLevel.O1, OptimizationLevel.O2, OptimizationLevel.O3):
    include_cse = opt_level in (OptimizationLevel.O2, OptimizationLevel.O3)
    executed_passes.extend(run_algebraic_simplification_passes(graph, include_cse_and_bn=include_cse))

  # 3. Fusion, Scheduling & Aggressive Passes (O2+)
  if opt_level in (OptimizationLevel.O2, OptimizationLevel.O3):
    include_aggressive = opt_level == OptimizationLevel.O3
    executed_passes.extend(run_fusion_and_scheduling_passes(graph, include_aggressive=include_aggressive))

    pm_mod = _load_pass_manager_module()
    passes_mod = _load_compiler_passes_module()
    if isinstance(pm_mod, _PassManagerModuleProtocol) and passes_mod is not None and graph.outputs:
      try:
        pm = pm_mod.PassManager()
        for p_name in (
          "constant_folding_pass",
          "canonicalize_pass",
          "common_subexpression_elimination_pass",
          "operator_fusion_pass",
        ):
          p_fn = _lookup_graph_pass(passes_mod, p_name)
          if p_fn is not None:
            pm.add_pass(p_fn, name=p_name)
        graph = pm.run_until_converged(graph, max_iterations=5)
        executed_passes.append("PassManager.run_until_converged")
      except (ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("PassManager.run_until_converged skipped: %s", exc)

  if tracer is not None:
    tracer.log_mutation(
      "Multi-Pass Optimizer",
      f"OptimizationLevel.{opt_level.value}",
      ", ".join(executed_passes),
    )
    tracer.end_phase()

  return graph, executed_passes


def estimate_graph_telemetry(graph: LogicalGraph) -> tuple[float, float]:
  """Estimate total memory footprint and collective communication volume for `graph`.

  Args:
      graph: Target `LogicalGraph` with populated shape metadata.

  Returns:
      Tuple of `(estimated_memory_bytes, estimated_comm_bytes)`.
  """
  sharding_pass = ShardingInferencePass()
  mem_bytes = float(sharding_pass.estimate_graph_memory_bytes(graph))
  if mem_bytes == 0.0:
    for node in graph.nodes.values():
      if isinstance(node.shape_metadata, (list, tuple)):
        mem_bytes += estimate_tensor_memory(
          shape=node.shape_metadata,
          dtype=str(node.dtype or "float32"),
        )
  comm_bytes = float(sharding_pass.estimate_graph_communication_bytes(graph))
  return mem_bytes, comm_bytes


class CSTConstantFolder(cst.CSTTransformer):
  """LibCST transformer that folds constant numeric expressions in `ConversionMode.OPTIMIZED`.

  Folds arithmetic expressions over integer and floating-point literals (e.g.,
  `2 * 3` -> `6`, `1 + 2 * 3` -> `7`, `(4 + 4) // 2` -> `4`) while leaving
  non-constant expressions untouched.
  """

  @staticmethod
  def _extract_numeric_literal(node: cst.BaseExpression) -> int | float | None:
    """Extract an `int` or `float` value from a CST literal or parenthesized literal.

    Args:
        node: LibCST expression node.

    Returns:
        Numeric value (`int` or `float`) or `None` if not a constant literal.
    """
    if isinstance(node, cst.Integer):
      return int(node.value, 0)
    if isinstance(node, cst.Float):
      return float(node.value)
    if (
      isinstance(node, cst.UnaryOperation)
      and isinstance(node.operator, cst.Minus)
      and isinstance(node.expression, (cst.Integer, cst.Float))
    ):
      inner_val = (
        int(node.expression.value, 0) if isinstance(node.expression, cst.Integer) else float(node.expression.value)
      )
      return -inner_val
    return None

  @staticmethod
  def _make_literal_node(val: int | float) -> cst.BaseExpression:
    """Construct a LibCST literal expression from a folded numeric value.

    Args:
        val: Folded `int` or `float` value.

    Returns:
        `cst.Integer`, `cst.Float`, or `cst.UnaryOperation` for negative numbers.
    """
    if isinstance(val, int) and not isinstance(val, bool):
      if val < 0:
        return cst.UnaryOperation(operator=cst.Minus(), expression=cst.Integer(str(abs(val))))
      return cst.Integer(str(val))
    if val < 0.0:
      return cst.UnaryOperation(operator=cst.Minus(), expression=cst.Float(str(abs(val))))
    return cst.Float(str(val))

  @override
  def leave_BinaryOperation(
    self,
    original_node: cst.BinaryOperation,
    updated_node: cst.BinaryOperation,
  ) -> cst.BaseExpression:
    """Fold binary operations whose left and right operands are numeric literals.

    Args:
        original_node: Original CST BinaryOperation node.
        updated_node: Updated CST BinaryOperation node after child visits.

    Returns:
        Folded literal node or `updated_node` if not statically foldable.
    """
    left_val = self._extract_numeric_literal(updated_node.left)
    right_val = self._extract_numeric_literal(updated_node.right)
    if left_val is None or right_val is None:
      return updated_node

    result: int | float | None = None
    op = updated_node.operator
    if isinstance(op, cst.Add):
      result = left_val + right_val
    elif isinstance(op, cst.Subtract):
      result = left_val - right_val
    elif isinstance(op, cst.Multiply):
      result = left_val * right_val
    elif isinstance(op, cst.FloorDivide) and right_val != 0:
      result = left_val // right_val
    elif isinstance(op, cst.Divide) and right_val != 0:
      result = left_val / right_val

    if result is None:
      return updated_node
    return self._make_literal_node(result)


__all__ = [
  "CONDITIONAL_DCE_PASS",
  "OPTIMIZATION_LEVEL_ENDO_TABLE",
  "OPTIMIZATION_LEVEL_PASS_TABLE",
  "CSTConstantFolder",
  "build_optimization_endo",
  "ensure_compiler_and_zero_on_path",
  "estimate_graph_telemetry",
  "lift_compiler_pass_endo",
  "lift_compiler_pass_typed",
  "run_acyclic_canonical_optimize_pipeline",
  "run_algebraic_simplification_passes",
  "run_canonicalization_passes",
  "run_fusion_and_scheduling_passes",
  "run_multi_pass_optimizer",
]
