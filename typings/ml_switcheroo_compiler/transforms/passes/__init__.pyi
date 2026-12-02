"""Strict type stubs for `ml_switcheroo_compiler.transforms.passes` (v0.0.4)."""

import types

from ml_switcheroo_compiler.transforms.typeclasses import TypedCompilerPass
from ml_switcheroo_ir import AcyclicSortedPhase, Endo, LogicalGraph, ProvenGraph

CONSTANT_FOLDING_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]
CSE_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]
DCE_TYPED_PASS: TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]
REGISTERED_TYPED_PASSES: types.MappingProxyType[str, TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]]
REGISTERED_PROVEN_ENDOS: types.MappingProxyType[str, Endo[ProvenGraph[AcyclicSortedPhase]]]

def polyfill_lowering_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Lower composite macro operations into primitive IR operations.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def type_promotion_explicitizer_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Insert explicit `Cast` nodes for mixed-dtype operations.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def broadcast_explicitizer_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Insert explicit broadcast operations for rank/extent-mismatched operands.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def shape_inference_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Propagate static and symbolic shapes across `graph` nodes.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def dtype_inference_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Propagate scalar dtypes across `graph` nodes.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def constant_folding_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Fold compile-time constant subexpressions in `graph`.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def common_subexpression_elimination_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Deduplicate structurally identical pure nodes in `graph`.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def batch_norm_folding_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Fold inference-mode BatchNorm scale and bias into preceding linear/conv weights.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def control_flow_optimization_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Simplify statically known branches and trivial loops in `graph`.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def dead_code_elimination_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Prune pure nodes unreachable from declared `graph` outputs.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def operator_fusion_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Fuse producer-consumer elementwise and matmul+activation chains.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def graph_scheduling_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Order `graph` nodes to minimize peak live-memory footprint.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def buffer_allocation_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Assign static buffer slots with liveness-guided memory reuse.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def mixed_precision_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Annotate eligible compute ops for `float16`/`bfloat16` execution with `float32` accumulators.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def loop_tiling_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Apply cache/shared-memory loop tiling annotations to `graph`.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def loop_unrolling_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Unroll small static-bound loops in `graph`.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def vectorization_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Annotate contiguous inner loops for SIMD vectorization.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def parallel_scan_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Rewrite associative sequential recurrences into work-efficient parallel scans.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def rematerialization_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Insert activation checkpointing / recomputation boundaries in `graph`.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def spmd_partitioning_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Propagate SPMD sharding specs across `graph` tensors.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def inject_spmd_communication_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Insert collective `AllReduce`/`AllGather`/`ReduceScatter` nodes at sharding transitions.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def lift_state_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Lift in-place stateful mutations into pure SSA inputs and outputs.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

def state_lowering_pass(graph: LogicalGraph) -> LogicalGraph | bool | None:
  """Lower explicit SSA state outputs into target buffer writes.

  Args:
      graph: Target `LogicalGraph`.

  Returns:
      Updated `LogicalGraph`, modification flag, or `None`.
  """

__all__ = [
  "CONSTANT_FOLDING_TYPED_PASS",
  "CSE_TYPED_PASS",
  "DCE_TYPED_PASS",
  "REGISTERED_PROVEN_ENDOS",
  "REGISTERED_TYPED_PASSES",
  "batch_norm_folding_pass",
  "broadcast_explicitizer_pass",
  "buffer_allocation_pass",
  "common_subexpression_elimination_pass",
  "constant_folding_pass",
  "control_flow_optimization_pass",
  "dead_code_elimination_pass",
  "dtype_inference_pass",
  "graph_scheduling_pass",
  "inject_spmd_communication_pass",
  "lift_state_pass",
  "loop_tiling_pass",
  "loop_unrolling_pass",
  "mixed_precision_pass",
  "operator_fusion_pass",
  "parallel_scan_pass",
  "polyfill_lowering_pass",
  "rematerialization_pass",
  "shape_inference_pass",
  "spmd_partitioning_pass",
  "state_lowering_pass",
  "type_promotion_explicitizer_pass",
  "vectorization_pass",
]
