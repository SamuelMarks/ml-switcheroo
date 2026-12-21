"""Test suite for the Dsl Verification module."""

import pytest
from pydantic import ValidationError

from ml_switcheroo.core.dsl import OperationDef


def test_verification_mode_default() -> None:
  """Verify `OperationDef` handles verification mode default via `extras`."""
  op = OperationDef(operation="Add", description="Addition", std_args=[], variants={})
  assert op.extras.get("verification_mode", "approx") == "approx"


def test_verification_mode_exact() -> None:
  """Verify `OperationDef` stores exact verification mode inside `extras`."""
  op = OperationDef(
    operation="IsNan",
    description="Check nan",
    std_args=[],
    variants={},
    extras={"verification_mode": "exact"},
  )
  assert op.extras["verification_mode"] == "exact"


def test_verification_mode_invalid() -> None:
  """Verify `OperationDef.model_validate` raises `ValidationError` on invalid `op_type`."""
  with pytest.raises(ValidationError):
    OperationDef.model_validate(
      {"operation": "Bad", "description": "Bad", "std_args": [], "variants": {}, "op_type": "loose"}
    )
