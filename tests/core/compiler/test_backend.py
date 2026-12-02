"""Test suite for the Backend module."""

import inspect

import pytest
from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend, coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.ir import (
  AcyclicSortedPhase,
  IrCompilerBackend,
  LogicalGraph,
  LogicalNode,
  ProvenGraph,
)


class NoOpBackend(CompilerBackend):
  """Stub `CompilerBackend` subclass implementing `compile_proven` for backend tests."""

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Execute `compile_proven` on `NoOpBackend` for backend tests.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Resulting `str` from compile_proven.
    """
    return f"Compiled {len(proven.ordered_nodes)} nodes."


def test_backend_protocol_enforcement() -> None:
  """Verify `TypeError` is raised during backend protocol enforcement."""
  incomplete_cls = type("_IncompleteBackend", (CompilerBackend,), {})
  with pytest.raises(TypeError):
    incomplete_cls()


def test_noop_backend_compile() -> None:
  """Verify `LogicalGraph` handles noop backend compile as expected."""
  graph = LogicalGraph(
    nodes={
      "n1": LogicalNode(id="n1", op_type="Input"),
      "n2": LogicalNode(id="n2", op_type="Output"),
    }
  )
  backend = NoOpBackend()
  assert isinstance(backend, IrCompilerBackend)
  result = backend.compile(graph)
  assert result == "Compiled 2 nodes."
  proven = coerce_to_acyclic_proven(graph)
  assert coerce_to_acyclic_proven(proven) is proven
  assert backend.compile_proven(proven) == "Compiled 2 nodes."


def test_backend_type_hints() -> None:
  """Verify backend type hints produces the expected state."""
  assert inspect.isabstract(CompilerBackend)
  assert CompilerBackend.__abstractmethods__ == frozenset({"compile_proven"})


def test_compiler_backend_super_call() -> None:
  """Verifies calling super().compile_proven raises NotImplementedError."""

  class ConcreteBackend(CompilerBackend):
    """Concrete backend for testing base method."""

    @override
    def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
      """Compile proven graph method.

      Args:
          proven: Input proven acyclic graph.

      Returns:
          Compiled string.
      """
      _ = proven
      return ""

  backend = ConcreteBackend()
  with pytest.raises(NotImplementedError):
    CompilerBackend.compile_proven(backend, coerce_to_acyclic_proven(LogicalGraph()))
