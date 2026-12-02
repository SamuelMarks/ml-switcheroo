"""Sharding Extraction Pass (Reverse Translation).

This module implements a pass to extract `with_sharding_constraint` operations
from the `LogicalGraph` back into explicit `sharding` metadata on the source nodes.
"""

import ast
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo.core.compiler.ir import (
  DimensionType,
  GraphTransformPass,
  LogicalEdge,
  LogicalGraph,
  LogicalMesh,
  PartitionSpec,
  PassExecutionError,
  ProvenGraph,
  Result,
  ShapeUnificationError,
  run_proven_graph_pass,
)
from ml_switcheroo.core.compiler.sharding import solve_mesh_partition_dims

_PhaseT = typing.TypeVar("_PhaseT")


class ShardingExtractionPass:
  """Extract inline sharding constraints and updates node metadata."""

  def apply(self, graph: LogicalGraph) -> LogicalGraph:
    """Mutate graph to extract sharding constraints.

    This method identifies any nodes representing sharding constraints in the
    logical graph, extracts their PartitionSpec parameters, associates that
    sharding information directly with the source nodes feeding into them,
    and removes the redundant constraint nodes from the graph.

    Args:
        graph (LogicalGraph): The logical graph to process.

    Returns:
        LogicalGraph: The updated logical graph with sharding constraints
        extracted and represented directly on the nodes.
    """
    sharding_nodes = {n.id: n for n in graph.nodes.values() if "with_sharding_constraint" in n.op_type}

    if not sharding_nodes:
      return graph

    # Maps a sharding node's ID to its target source node
    removal_map = {}
    edges = graph.edges

    for sid, snode in sharding_nodes.items():
      # Find the source node that feeds into the sharding node
      source_id = None
      for e in edges:
        if e.target == sid:
          source_id = e.source
          break

      if not source_id:
        continue

      # Find the source node object
      source_node = graph.nodes.get(source_id)

      if not source_node:
        continue

      # Parse PartitionSpec from attributes
      arg1 = str(snode.attributes.get("arg_1", ""))

      # Minimal parsing of "jax.sharding.PartitionSpec('data', None)" or similar
      # It could be 'PartitionSpec(...)'
      spec = self._parse_partition_spec(arg1)
      if spec:
        source_node.sharding = spec
        removal_map[sid] = source_id

    if removal_map:
      new_nodes = {n.id: n for n in graph.nodes.values() if n.id not in removal_map}

      new_edges = []
      for e in graph.edges:
        if e.target in removal_map:
          continue
        if e.source in removal_map:
          # Edge from sharding constraint to output is wired from original source
          new_source = removal_map[e.source]
          new_edge = LogicalEdge(source=new_source, target=e.target)
          if new_edge not in new_edges:
            new_edges.append(new_edge)
        else:
          new_edges.append(e)

      for node in new_nodes.values():
        node.inputs = []
      return LogicalGraph(name=graph.name, nodes=new_nodes, edges=new_edges, mesh=graph.mesh)

    return graph

  def _parse_partition_spec(self, code: str) -> PartitionSpec | None:
    """Extract tuple from PartitionSpec string via AST.

    Args:
        code (str): The string representing the partition specification code
          to parse, e.g., "jax.sharding.PartitionSpec('data', None)".

    Returns:
        Optional[PartitionSpec]: The parsed PartitionSpec instance if successful,
        otherwise None.
    """
    if not ("PartitionSpec" in code or "NamedSharding" in code):
      return None

    try:
      # Use AST to parse the arguments safely
      tree = ast.parse(code, mode="eval")
      if isinstance(tree.body, ast.Call):
        axes: list[str | tuple[str, ...] | None] = []
        for arg in tree.body.args:
          if isinstance(arg, ast.Constant):
            if arg.value is None:
              axes.append(None)
            else:
              axes.append(str(arg.value))
          elif isinstance(arg, ast.Tuple):
            tup = tuple(str(el.value) for el in arg.elts if isinstance(el, ast.Constant))
            axes.append(tup)
          else:
            # Fallback
            axes.append(None)
        return PartitionSpec(axes=tuple(axes))
    except (SyntaxError, ValueError, TypeError, AttributeError):
      pass
    return None

  def apply_proven(self, proven: ProvenGraph[_PhaseT]) -> Result[PassExecutionError, ProvenGraph[_PhaseT]]:
    """Extract inline sharding constraints purely over ``ProvenGraph[_PhaseT]`` preserving its cumulative phase witness.

    Args:
        proven: Immutable ``ProvenGraph[_PhaseT]`` witness.

    Returns:
        ``Ok(ProvenGraph[_PhaseT])`` or ``Err(PassExecutionError)``.
    """
    return run_proven_graph_pass(proven, GraphTransformPass(name="sharding_extraction", apply=self.apply))

  def verify_extracted_partition(
    self,
    shape: Sequence[DimensionType],
    code: str,
    mesh: LogicalMesh,
    bindings: Mapping[str, int] | None = None,
  ) -> Result[ShapeUnificationError, tuple[DimensionType, ...]]:
    """Parse ``code`` into a ``PartitionSpec`` and solve per-shard symbolic dimensions over ``mesh``.

    Args:
        shape: Global tensor dimensions (concrete or symbolic ``SymExpr``).
        code: Source expression encoding ``PartitionSpec(...)`` or ``NamedSharding(...)``.
        mesh: Target ``LogicalMesh`` topology.
        bindings: Optional concrete integer bindings for symbolic dimensions.

    Returns:
        ``Ok(tuple[DimensionType, ...])`` per-shard dimensions or ``Err(ShapeUnificationError)``.
    """
    from ml_switcheroo.core.compiler.ir import Err, TensorShape

    spec = self._parse_partition_spec(code)
    if spec is None:
      return Err(
        ShapeUnificationError(
          lhs=TensorShape(shape),
          rhs=code,
          reason=f"Unable to parse PartitionSpec from '{code}'.",
        )
      )
    return solve_mesh_partition_dims(shape, spec, mesh, bindings=bindings)
