"""Test suite for Phase 3: Neural Network & ML Operations in StableHLO.

Provides comprehensive coverage of exact semantics, type enforcement,
and generation correctness for NN operations defined in the plan.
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


NN_OPS: list[tuple[str, str]] = [
  ("BatchNormGrad", "stablehlo.batch_norm_grad"),
  ("BatchNormInference", "stablehlo.batch_norm_inference"),
  ("BatchNormTraining", "stablehlo.batch_norm_training"),
  ("Convolution", "stablehlo.convolution"),
  ("DotGeneral", "stablehlo.dot_general"),
  ("DynamicPad", "stablehlo.dynamic_pad"),
  ("Pad", "stablehlo.pad"),
  ("ReduceWindow", "stablehlo.reduce_window"),
  ("Rng", "stablehlo.rng"),
  ("RngBitGenerator", "stablehlo.rng_bit_generator"),
  ("SelectAndScatter", "stablehlo.select_and_scatter"),
  ("ShiftLeft", "stablehlo.shift_left"),
  ("ShiftRightArithmetic", "stablehlo.shift_right_arithmetic"),
]


@pytest.mark.parametrize(("logical_op", "expected_mlir_op"), NN_OPS)
def test_nn_operations(backend: StableHloBackend, logical_op: str, expected_mlir_op: str) -> None:
  """Verifies that neural network operations are correctly mapped to StableHLO syntax.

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
