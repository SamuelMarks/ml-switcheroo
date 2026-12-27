"""Test suite for Phase 6: Distributed & Communication Operations in StableHLO.

Provides comprehensive coverage of exact semantics, type enforcement,
and generation correctness for distributed and communication operations
defined in the plan.
"""

import pytest

from ml_switcheroo.core.compiler.backends.stablehlo import StableHloBackend
from ml_switcheroo.core.compiler.ir import LogicalGraph, LogicalNode
from ml_switcheroo.semantics.manager import SemanticsManager


@pytest.fixture
def backend() -> StableHloBackend:
  """Provides a StableHLO Backend with a loaded SemanticsManager.

  Returns:
      Configured `backend` fixture value (StableHloBackend).
  """
  return StableHloBackend(SemanticsManager())


DIST_OPS: list[tuple[str, str]] = [
  ("AllReduce", "stablehlo.all_reduce"),
  ("AllToAll", "stablehlo.all_to_all"),
  ("CollectivePermute", "stablehlo.collective_permute"),
  ("PartitionId", "stablehlo.partition_id"),
  ("Recv", "stablehlo.recv"),
  ("ReplicaId", "stablehlo.replica_id"),
  ("Send", "stablehlo.send"),
]


@pytest.mark.parametrize(("logical_op", "expected_mlir_op"), DIST_OPS)
def test_dist_operations(backend: StableHloBackend, logical_op: str, expected_mlir_op: str) -> None:
  """Verifies that distributed operations are correctly mapped to StableHLO syntax.

  This ensures both mapping resolution and operand generation are correct.

  Args:
      backend: CompilerBackend instance under test.
      logical_op: Logical operation name in the IR.
      expected_mlir_op: Expected StableHLO or MLIR dialect operation name.
  """
  in_n = LogicalNode(id="in_node", op_type="Input")
  op_n = LogicalNode(id="op_node", op_type=logical_op, inputs=["in_node"])
  out_n = LogicalNode(id="out_node", op_type="Output", inputs=["op_node"])
  g = LogicalGraph(nodes={"in_node": in_n, "op_node": op_n, "out_node": out_n})

  mlir_code: str = backend.compile(g)

  # 1. Operation exists in MLIR output
  assert expected_mlir_op in mlir_code

  # 2. Input/Output structure
  assert "func.func @main(%in_node: tensor<f32>)" in mlir_code
  assert "return" in mlir_code
  assert "%op_node =" in mlir_code
