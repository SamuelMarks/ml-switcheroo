"""Test suite for the Dsl Complexity module."""

from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef


def test_complexity_field_storage() -> None:
  """Verify `OperationDef` stores complexity metadata in `extras`."""
  op: OperationDef = OperationDef(
    operation="MatMul",
    description="Matrix Multiplication",
    std_args=[],
    variants={"torch": FrameworkVariant(api="mm")},
    extras={"complexity": "O(N^3)"},
  )
  assert op.extras["complexity"] == "O(N^3)"


def test_complexity_default_none() -> None:
  """Verify `OperationDef` defaults complexity metadata to absent (`None`)."""
  op: OperationDef = OperationDef(operation="Add", description="Addition", std_args=[], variants={})
  assert op.extras.get("complexity") is None
