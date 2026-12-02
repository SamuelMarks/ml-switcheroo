"""Auto-Sharding Inference and Memory Modeling Pass.

This module implements compiler passes that analyze an unannotated `LogicalGraph`
(e.g., ingested from PyTorch models or ONNX graphs) and infer distributed sharding
constraints across multiple target runtimes:
- JAX / Flax NNX (via `LogicalMesh` and `PartitionSpec`).
- PyTorch DTensor / FSDP2 (via DTensor placement annotations).
- Apple MLX (via distributed array annotations and diagnostic warnings).

It also provides analytical memory estimation supporting dynamic batch sizes,
symbolic dimension tuples, activation buffers, gradient states, and device placement.
"""

import math
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir.shapes import (
  POLYNOMIAL_SEMIRING,
  Polynomial,
  SymbolicConstraintTracker,
  SymConst,
  SymExpr,
  SymInt,
  SymNode,
  is_sym_expr,
  parse_symbolic_expr_result,
  poly_from_sym_expr,
  poly_to_symnode,
  substitute_sym_expr,
  sym_expr_eval,
  sym_expr_simplify,
)

from ml_switcheroo.core.compiler.ir import (
  DimensionType,
  Err,
  GraphTransformPass,
  LogicalGraph,
  LogicalMesh,
  Ok,
  PartitionSpec,
  PassExecutionError,
  ProvenGraph,
  Result,
  ShapeUnificationError,
  TensorShape,
  format_symbolic_dimension,
  run_proven_graph_pass,
)
from ml_switcheroo.utils.console import log_warning

_PhaseT = typing.TypeVar("_PhaseT")


def _dim_to_sym_expr(raw_dim: DimensionType | float | None) -> SymExpr | None:
  """Coerce a dimension value into a closed `SymExpr` AST node when parseable.

  Args:
      raw_dim: Candidate dimension value (`int`, `SymExpr`, `SymInt`, `str`, `float`, or `None`).

  Returns:
      Closed `SymExpr` node or `None` if unparseable/unspecified.
  """
  if raw_dim is None or isinstance(raw_dim, bool):
    return None
  if isinstance(raw_dim, int):
    return SymConst(raw_dim)
  if isinstance(raw_dim, float):
    return SymConst(int(raw_dim))
  if isinstance(raw_dim, SymInt) and is_sym_expr(raw_dim.node):
    return raw_dim.node
  if is_sym_expr(raw_dim):
    return raw_dim
  formatted = format_symbolic_dimension(raw_dim)
  parsed = parse_symbolic_expr_result(str(formatted).strip())
  return parsed.value if isinstance(parsed, Ok) else None


def solve_mesh_partition_dims(
  shape: Sequence[DimensionType],
  spec: PartitionSpec,
  mesh: LogicalMesh,
  bindings: Mapping[str, int] | None = None,
) -> Result[ShapeUnificationError, tuple[DimensionType, ...]]:
  """Solve per-shard dimensions and verify exact mesh-axis divisibility via `Polynomial` and `SymbolicSolver`.

  Args:
      shape: Global tensor dimensions (`int`, `SymExpr`, `SymInt`, or symbolic `str`).
      spec: `PartitionSpec` assigning mesh axis names to tensor dimensions.
      mesh: `LogicalMesh` mapping axis names to positive integer extents.
      bindings: Optional concrete integer bindings for symbolic variables.

  Returns:
      `Ok(tuple[DimensionType, ...])` per-shard dimensions or `Err(ShapeUnificationError)`.
  """
  if len(spec.axes) > len(shape):
    return Err(
      ShapeUnificationError(
        lhs=TensorShape(shape),
        rhs=str(spec.axes),
        reason=f"PartitionSpec rank {len(spec.axes)} exceeds tensor rank {len(shape)}.",
      )
    )

  tracker = SymbolicConstraintTracker()
  env_bindings: dict[str, int] = dict(bindings or {})
  for var_name, val in env_bindings.items():
    if isinstance(val, bool) or val <= 0:
      return Err(
        ShapeUnificationError(
          lhs=var_name,
          rhs=val,
          reason=f"Symbolic dimension binding '{var_name}={val}' must be a positive integer.",
        )
      )
    tracker.add_constraint(var_name, val)
  solved_env = tracker.solve()

  per_shard: list[DimensionType] = []
  for idx, raw_dim in enumerate(shape):
    axis_entry = spec.axes[idx] if idx < len(spec.axes) else None
    if axis_entry is None:
      per_shard.append(tracker.substitute(raw_dim))
      continue

    axis_names = (
      [str(axis_entry)] if isinstance(axis_entry, (str, int)) else [str(a) for a in axis_entry if a is not None]
    )
    shard_factor_poly = POLYNOMIAL_SEMIRING.one()
    for axis_name in axis_names:
      if axis_name not in mesh.shape:
        return Err(
          ShapeUnificationError(
            lhs=TensorShape(shape),
            rhs=axis_name,
            reason=f"Unknown mesh axis '{axis_name}' not in mesh {dict(mesh.shape)}.",
          )
        )
      shard_factor_poly = POLYNOMIAL_SEMIRING.mul(
        shard_factor_poly,
        Polynomial.from_const(int(mesh.shape[axis_name])),
      )
    divisor = shard_factor_poly.get_const()

    expr = _dim_to_sym_expr(raw_dim)
    if expr is None:
      return Err(
        ShapeUnificationError(
          lhs=raw_dim,
          rhs=divisor,
          reason=f"Cannot verify divisibility of unknown dimension {raw_dim!r} by {divisor}.",
        )
      )
    sub_expr = sym_expr_simplify(substitute_sym_expr(expr, solved_env))
    poly = poly_from_sym_expr(sub_expr)
    if poly is None:
      return Err(
        ShapeUnificationError(
          lhs=raw_dim,
          rhs=divisor,
          reason=f"Non-polynomial symbolic dimension '{sub_expr}' cannot be divided exactly by {divisor}.",
        )
      )
    quotient = poly.div_exact(Polynomial.from_const(divisor))
    if quotient is None:
      return Err(
        ShapeUnificationError(
          lhs=raw_dim,
          rhs=divisor,
          reason=f"Dimension '{sub_expr}' is not divisible by mesh factor {divisor}.",
        )
      )
    if quotient.is_const():
      per_shard.append(quotient.get_const())
    else:
      q_node: SymNode = poly_to_symnode(quotient)
      per_shard.append(q_node if isinstance(raw_dim, SymNode) else str(q_node))

  return Ok(tuple(per_shard))


def estimate_tensor_memory(
  shape: typing.Sequence[DimensionType | float | None],
  dtype: str = "float32",
  symbolic_map: dict[str, int] | None = None,
  default_symbolic_dim: int = 1,
) -> float:
  """Estimate tensor memory in bytes using closed `SymExpr` / `Polynomial` evaluation.

  Supports dynamic batch sizes and composite symbolic dimension expressions (e.g. `2 * B`)
  by substituting `symbolic_map` into `SymExpr` ASTs before falling back to `default_symbolic_dim`.

  Args:
      shape: Tensor dimensions sequence, containing integers, `SymExpr` nodes, strings, or None.
      dtype: Tensor datatype string (e.g. 'float32', 'int32', 'bfloat16').
      symbolic_map: Optional dictionary mapping symbolic dimension names to integer values.
      default_symbolic_dim: Default integer size for unknown symbolic dimensions (default: 1).

  Returns:
      float: Estimated size in bytes.
  """
  sym_map = dict(symbolic_map or {})
  resolved_dims: list[int] = []

  for raw_dim in shape:
    expr = _dim_to_sym_expr(raw_dim)
    if expr is None:
      resolved_dims.append(default_symbolic_dim)
      continue
    try:
      substituted = sym_expr_simplify(substitute_sym_expr(expr, sym_map))
      if isinstance(substituted, SymConst):
        resolved_dims.append(substituted.value if substituted.value > 0 else default_symbolic_dim)
      else:
        env = {v: sym_map.get(v, default_symbolic_dim) for v in substituted.free_vars()}
        val = sym_expr_eval(substituted, env)
        resolved_dims.append(val if val > 0 else default_symbolic_dim)
    except (ValueError, TypeError, ZeroDivisionError, KeyError):
      resolved_dims.append(default_symbolic_dim)

  from ml_ecosystem_snapshots.compliance import estimate_tensor_memory_bytes
  from ml_switcheroo_ir import Ok

  try:
    est_res = estimate_tensor_memory_bytes(resolved_dims, dtype)
    if isinstance(est_res, Ok):
      return float(est_res.value)
  except (ValueError, TypeError, KeyError, AttributeError, RuntimeError):
    pass

  bits = 32
  dt = dtype.lower()
  if "64" in dt:
    bits = 64
  elif "16" in dt or "bf16" in dt:
    bits = 16
  elif "8" in dt:
    bits = 8
  elif "4" in dt:
    bits = 4

  elements = math.prod(resolved_dims) if resolved_dims else 0
  return float(elements * (bits // 8 if bits >= 8 else 1))


class ShardingInferencePass:
  """Analyze a graph and inject LogicalMesh and PartitionSpec annotations.

  Heuristics:
  - Linear layers with 'q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj' -> Column Parallel (None, "tensor").
  - Linear layers with 'o_proj', 'down_proj' -> Row Parallel ("tensor", None).
  - Embedding layers -> Row Parallel ("tensor", None) along vocab dimension.
  - Convolution and other linear layers -> Data Parallel ("data", None) fallback.

  Attributes:
      DEFAULT_COLUMN_PARALLEL_PATTERNS: The default column parallel patterns (`tuple[str, ...]`).
      DEFAULT_ROW_PARALLEL_PATTERNS: The default row parallel patterns (`tuple[str, ...]`).
  """

  DEFAULT_COLUMN_PARALLEL_PATTERNS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
  DEFAULT_ROW_PARALLEL_PATTERNS: tuple[str, ...] = ("o_proj", "down_proj", "embed")

  def __init__(
    self,
    mesh: LogicalMesh | None = None,
    column_parallel_patterns: typing.Sequence[str] | None = None,
    row_parallel_patterns: typing.Sequence[str] | None = None,
  ) -> None:
    """Initialize the sharding pass.

    Args:
        mesh: Optional target mesh. If None, a default 1D data mesh is assumed.
        column_parallel_patterns: Optional custom layer name substrings for column-parallel sharding.
        row_parallel_patterns: Optional custom layer name substrings for row-parallel sharding.
    """
    self.mesh = mesh or LogicalMesh(shape={"data": 1, "tensor": 1})
    self.column_parallel_patterns = tuple(column_parallel_patterns or self.DEFAULT_COLUMN_PARALLEL_PATTERNS)
    self.row_parallel_patterns = tuple(row_parallel_patterns or self.DEFAULT_ROW_PARALLEL_PATTERNS)

  def estimate_graph_memory_bytes(
    self,
    graph: LogicalGraph,
    include_activations: bool = True,
    include_gradients: bool = True,
    workspace_overhead_ratio: float = 0.1,
    symbolic_map: dict[str, int] | None = None,
  ) -> float:
    """Estimate total parameter, activation, gradient, and workspace memory in bytes.

    Args:
        graph: The LogicalGraph to evaluate.
        include_activations: Whether to estimate activation tensor memory overhead.
        include_gradients: Whether to account for gradient buffer memory (typically equal to parameter memory).
        workspace_overhead_ratio: Fractional overhead allocated for execution workspace buffers (default: 0.1).
        symbolic_map: Optional dictionary mapping symbolic shape dimension names to integer sizes.

    Returns:
        float: Total estimated memory in bytes.
    """
    param_memory = 0.0
    activation_memory = 0.0

    for node in graph.nodes.values():
      shape = node.shape or node.attributes.get("shape")
      dtype = node.dtype or node.attributes.get("dtype", "float32")

      if isinstance(shape, (list, tuple)):
        tensor_bytes = estimate_tensor_memory(
          shape=shape,
          dtype=str(dtype),
          symbolic_map=symbolic_map,
        )
        op_type = node.op_type
        if op_type in ["Linear", "Embedding", "Conv2d", "Conv3d", "Parameter", "Constant"]:
          param_memory += tensor_bytes
        else:
          activation_memory += tensor_bytes

    total_grad = param_memory if include_gradients else 0.0
    total_act = activation_memory if include_activations else 0.0
    base_memory = param_memory + total_grad + total_act
    workspace_memory = base_memory * max(0.0, workspace_overhead_ratio)

    return float(base_memory + workspace_memory)

  def estimate_graph_communication_bytes(self, graph: LogicalGraph) -> float:
    """Estimate analytical collective communication volume in bytes across the graph.

    Delegates to ``ml_switcheroo_ir.validator.estimate_graph_communication_volume``
    with a deterministic fallback over collective nodes if unavailable.

    Args:
        graph: The LogicalGraph to evaluate.

    Returns:
        float: Total estimated communication volume in bytes.
    """
    from ml_switcheroo_ir.validator import estimate_graph_communication_volume

    try:
      report = estimate_graph_communication_volume(graph)
      return float(report.total_volume_bytes)
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError):
      total_comm = 0.0
      for node in graph.nodes.values():
        if node.op_type in ("all_reduce", "all_gather", "reduce_scatter", "all_to_all") or node.op_type.startswith(
          "collective."
        ):
          shape = node.shape_metadata or node.attributes.get("shape")
          if isinstance(shape, (list, tuple)):
            total_comm += estimate_tensor_memory(
              shape=shape,
              dtype=str(node.dtype or node.attributes.get("dtype", "float32")),
            )
      return total_comm

  def infer_device_placement(
    self,
    graph: LogicalGraph,
    device_capacity_bytes: float = 16.0 * 1024 * 1024 * 1024,
    num_devices: int = 1,
    device_prefix: str = "cuda",
  ) -> dict[str, int]:
    """Partition and assigns layers across accelerator devices based on memory capacity.

    Splits model layers across devices when accumulated layer memory exceeds
    the threshold capacity of an accelerator device.

    Args:
        graph: The LogicalGraph whose layers are to be partitioned.
        device_capacity_bytes: Maximum memory capacity per device in bytes (default: 16 GB).
        num_devices: Number of target accelerator devices available (default: 1).
        device_prefix: Device identifier prefix (e.g. 'cuda', 'tpu', 'gpu', 'metal').

    Returns:
        Dictionary mapping node IDs to assigned integer device indices (0 to num_devices - 1).
    """
    placements: dict[str, int] = {}
    current_device = 0
    current_device_memory = 0.0

    for node_id, node in graph.nodes.items():
      shape = node.shape or node.attributes.get("shape")
      dtype = node.dtype or node.attributes.get("dtype", "float32")

      node_mem = 0.0
      if isinstance(shape, (list, tuple)):
        node_mem = estimate_tensor_memory(shape, str(dtype))

      if (current_device_memory + node_mem) > device_capacity_bytes and current_device < (num_devices - 1):
        current_device += 1
        current_device_memory = 0.0

      placements[node_id] = current_device
      current_device_memory += node_mem
      node.device = f"{device_prefix}:{current_device}"

    return placements

  def apply(self, graph: LogicalGraph) -> LogicalGraph:
    """Mutate the graph by injecting sharding annotations.

    Args:
        graph: The LogicalGraph to annotate.

    Returns:
        The annotated LogicalGraph (mutated in-place, but returned for chaining).
    """
    graph.mesh = self.mesh

    for node in graph.nodes.values():
      op_type = node.op_type
      if op_type in ["Linear", "Embedding", "Conv3d", "Conv2d"]:
        name = node.id.lower()
        if any(x in name for x in self.column_parallel_patterns):
          node.sharding = PartitionSpec(axes=(None, "tensor"))
        elif any(x in name for x in self.row_parallel_patterns):
          node.sharding = PartitionSpec(axes=("tensor", None))
        else:
          node.sharding = PartitionSpec(axes=("data", None))

    return graph

  def apply_proven(self, proven: ProvenGraph[_PhaseT]) -> Result[PassExecutionError, ProvenGraph[_PhaseT]]:
    """Apply sharding inference purely over ``ProvenGraph[_PhaseT]`` preserving its cumulative phase witness.

    Args:
        proven: Immutable ``ProvenGraph[_PhaseT]`` witness.

    Returns:
        ``Ok(ProvenGraph[_PhaseT])`` or ``Err(PassExecutionError)``.
    """
    return run_proven_graph_pass(proven, GraphTransformPass(name="sharding_inference", apply=self.apply))


class PyTorchDTensorShardingPass:
  """Inject PyTorch DTensor / FSDP2 sharding annotations into a LogicalGraph.

  Translates standard model parallelism patterns into PyTorch DTensor placement specs:
  - Column parallel (e.g. q_proj, k_proj): Shard(dim=1)
  - Row parallel (e.g. o_proj, down_proj): Shard(dim=0)
  - FSDP fallback (e.g. general layers): FSDP Shard(dim=0)
  """

  def __init__(self, world_size: int = 8) -> None:
    """Initialize the PyTorch DTensor sharding pass.

    Args:
        world_size: Total distributed worker count (default: 8).
    """
    self.world_size = world_size

  def apply(self, graph: LogicalGraph) -> LogicalGraph:
    """Inject PyTorch DTensor placement attributes into graph nodes.

    Args:
        graph: The LogicalGraph to annotate.

    Returns:
        The updated LogicalGraph.
    """
    for node in graph.nodes.values():
      op_type = node.op_type
      if op_type in ["Linear", "Embedding", "Conv2d", "Conv3d"]:
        name = node.id.lower()
        if any(x in name for x in ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]):
          node.attributes["dtensor_placement"] = "Shard(dim=1)"
          node.attributes["dtensor_world_size"] = self.world_size
        elif any(x in name for x in ["o_proj", "down_proj", "embed"]):
          node.attributes["dtensor_placement"] = "Shard(dim=0)"
          node.attributes["dtensor_world_size"] = self.world_size
        else:
          node.attributes["dtensor_placement"] = "FSDP(dim=0)"
          node.attributes["dtensor_world_size"] = self.world_size

    return graph

  def apply_proven(self, proven: ProvenGraph[_PhaseT]) -> Result[PassExecutionError, ProvenGraph[_PhaseT]]:
    """Apply PyTorch DTensor sharding purely over ``ProvenGraph[_PhaseT]`` preserving its cumulative phase witness.

    Args:
        proven: Immutable ``ProvenGraph[_PhaseT]`` witness.

    Returns:
        ``Ok(ProvenGraph[_PhaseT])`` or ``Err(PassExecutionError)``.
    """
    return run_proven_graph_pass(proven, GraphTransformPass(name="pytorch_dtensor_sharding", apply=self.apply))


class MlxDistributedShardingPass:
  """Inject Apple MLX distributed array annotations and surfaces diagnostics.

  Apple MLX leverages unified memory architecture across Apple Silicon chips.
  This pass annotates nodes with MLX distributed collective markers and surfaces
  warning diagnostics when non-contiguous layer sharding is inferred.
  """

  def __init__(self, num_nodes: int = 1) -> None:
    """Initialize the Apple MLX distributed pass.

    Args:
        num_nodes: Number of distributed Apple Silicon nodes (default: 1).
    """
    self.num_nodes = num_nodes
    self.diagnostics: list[str] = []

  def apply(self, graph: LogicalGraph) -> LogicalGraph:
    """Annotate graph nodes with MLX distributed markers and records diagnostics.

    Args:
        graph: The LogicalGraph to process.

    Returns:
        The processed LogicalGraph.
    """
    for node in graph.nodes.values():
      op_type = node.op_type
      if op_type in ["Linear", "Embedding", "Conv2d", "Conv3d"]:
        node.attributes["mlx_distributed"] = True
        node.attributes["mlx_nodes"] = self.num_nodes
        msg = f"MLX distributed sharding active for node {node.id}: unified memory ring reduction enforced."
        self.diagnostics.append(msg)
        log_warning(msg)

    return graph

  def apply_proven(self, proven: ProvenGraph[_PhaseT]) -> Result[PassExecutionError, ProvenGraph[_PhaseT]]:
    """Apply MLX distributed sharding purely over ``ProvenGraph[_PhaseT]`` preserving its cumulative phase witness.

    Args:
        proven: Immutable ``ProvenGraph[_PhaseT]`` witness.

    Returns:
        ``Ok(ProvenGraph[_PhaseT])`` or ``Err(PassExecutionError)``.
    """
    return run_proven_graph_pass(proven, GraphTransformPass(name="mlx_distributed_sharding", apply=self.apply))


def apply_sharding_passes(graph: LogicalGraph, fuse: bool = False) -> LogicalGraph:
  """Run the standard sharding extraction, defusion, inference, and optional fusion pass pipeline.

  Args:
      graph: The LogicalGraph to transform.
      fuse: Whether to apply QKV, SwiGLU, and VisionPatchEmbedding fusion passes after inference.

  Returns:
      The transformed LogicalGraph with sharding constraints applied.
  """
  from ml_switcheroo.core.compiler.fusion import QKVDefusionPass, QKVFusionPass
  from ml_switcheroo.core.compiler.qwen_fusion import (
    SwiGLUDefusionPass,
    SwiGLUFusionPass,
    VisionPatchEmbeddingDefusionPass,
    VisionPatchEmbeddingFusionPass,
  )
  from ml_switcheroo.core.compiler.sharding_extractor import ShardingExtractionPass

  graph = ShardingExtractionPass().apply(graph)
  graph = QKVDefusionPass().apply(graph)
  graph = SwiGLUDefusionPass().apply(graph)
  graph = VisionPatchEmbeddingDefusionPass().apply(graph)
  graph = ShardingInferencePass().apply(graph)

  if fuse:
    graph = QKVFusionPass().apply(graph)
    graph = SwiGLUFusionPass().apply(graph)
    graph = VisionPatchEmbeddingFusionPass().apply(graph)

  return graph


def apply_sharding_passes_proven(
  proven: ProvenGraph[_PhaseT],
  fuse: bool = False,
) -> Result[PassExecutionError, ProvenGraph[_PhaseT]]:
  """Run the sharding extraction, defusion, inference, and optional fusion pipeline preserving ``ProvenGraph[_PhaseT]``.

  Args:
      proven: Immutable ``ProvenGraph[_PhaseT]`` witness.
      fuse: Whether to apply QKV, SwiGLU, and VisionPatchEmbedding fusion passes after inference.

  Returns:
      ``Ok(ProvenGraph[_PhaseT])`` or ``Err(PassExecutionError)``.
  """
  return run_proven_graph_pass(
    proven,
    GraphTransformPass(name="sharding_pipeline", apply=lambda g: apply_sharding_passes(g, fuse=fuse)),
  )
