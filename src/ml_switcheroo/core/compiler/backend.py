"""Compiler Backend Protocol.

Defines the abstract interface for backends that consume ``ProvenGraph[AcyclicSortedPhase]``
(with boundary lifting from ``LogicalGraph``) and emit target-specific code.
"""

from __future__ import annotations

import typing
from abc import ABC, abstractmethod

from typing_extensions import override

from ml_switcheroo.core.compiler.ir import (
  AcyclicSortedPhase,
  IrCompilerBackend,
  LogicalGraph,
  Ok,
  ProvenGraph,
  SchemaValidPhase,
  clone_logical_graph,
  topological_sort,
)
from ml_switcheroo.core.compiler.proven_pipeline import lift_acyclic_sorted, lift_schema_valid
from ml_switcheroo.errors import IrDomainFault
from ml_switcheroo.exceptions import to_switcheroo_exception

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


def coerce_to_acyclic_proven(
  graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
  *,
  allow_cycle_fallback: bool = False,
) -> ProvenGraph[AcyclicSortedPhase]:
  """Validate and lift ``graph`` into a ``ProvenGraph[AcyclicSortedPhase]``.

  Args:
      graph: Raw ``LogicalGraph`` or already-proven ``ProvenGraph[AcyclicSortedPhase]``.
      allow_cycle_fallback: When ``True``, visual diagram backends permit deterministic
          fallback node ordering on cyclic graphs passed via legacy ``compile(graph)``.

  Returns:
      Verified ``ProvenGraph[AcyclicSortedPhase]``.

  Raises:
      TopologicalSortError: If ``graph`` contains a cycle and ``allow_cycle_fallback`` is ``False``.
  """
  if isinstance(graph, ProvenGraph):
    return graph

  schema_res = lift_schema_valid(graph)
  if isinstance(schema_res, Ok):
    schema_proven = schema_res.value
  else:
    isolated = clone_logical_graph(graph)
    schema_proven = ProvenGraph[SchemaValidPhase].mint(
      isolated,
      ordered_nodes=tuple(isolated.nodes.values()),
    )

  acyclic_res = lift_acyclic_sorted(schema_proven)
  if isinstance(acyclic_res, Ok):
    return acyclic_res.value
  if allow_cycle_fallback:
    isolated_fallback = clone_logical_graph(graph)
    return ProvenGraph.mint(isolated_fallback, ordered_nodes=tuple(topological_sort(isolated_fallback)))
  raise to_switcheroo_exception(IrDomainFault(acyclic_res.error))


class CompilerBackend(IrCompilerBackend[str], ABC):
  """Abstract base class for compilation backends consuming ``ProvenGraph[AcyclicSortedPhase]``.

  Attributes:
      ALLOW_CYCLE_FALLBACK: Whether legacy ``compile(graph)`` permits cycle-resilient ordering
          (e.g. visual diagram backends or weight-tied stateful Python layers).
      semantics: Optional ``SemanticsManager`` for operator and attribute resolution.
  """

  ALLOW_CYCLE_FALLBACK: bool = False

  def __init__(self, semantics: "SemanticsManager | None" = None) -> None:
    """Initialize the compiler backend with optional semantic knowledge.

    Args:
        semantics: Optional semantics manager for operator and attribute resolution.
    """
    self.semantics = semantics

  def configure_emission(self, *, emit_trivia_comments: bool) -> None:
    """Configure optional trivia comment emission for backends that support it.

    Subclasses backed by an ISA synthesizer override this hook to forward
    comment-emission preferences without requiring dynamic attribute inspection.

    Args:
        emit_trivia_comments: Whether non-runtime trivia comments should be emitted.
    """
    return

  @abstractmethod
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile an acyclic, topologically sorted ``ProvenGraph[AcyclicSortedPhase]`` into target code.

    Args:
        proven: Phantom-typed proof witness guaranteeing DAG acyclicity and topological node order.

    Returns:
        Compiled target artifact string.

    Raises:
        NotImplementedError: Must be implemented by concrete backend subclasses.
    """
    _ = proven
    raise NotImplementedError

  @override
  def compile(self, graph: LogicalGraph) -> str:
    """Lift a ``LogicalGraph`` into ``ProvenGraph[AcyclicSortedPhase]`` and delegate to ``compile_proven``.

    Args:
        graph: ``LogicalGraph`` to validate, topologically sort, and compile.

    Returns:
        Compiled output artifact string.
    """
    proven = coerce_to_acyclic_proven(graph, allow_cycle_fallback=self.ALLOW_CYCLE_FALLBACK)
    return self.compile_proven(proven)
