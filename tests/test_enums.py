"""Unit tests for `SemanticTier` and `LogicOp` enumerations and behavioral dispatch evaluation."""

import libcst as cst

from ml_switcheroo.core.dsl import Rule as _Rule
from ml_switcheroo.core.rewriter.calls.dispatch import evaluate_dispatch_rules
from ml_switcheroo.discovery.inspector import is_inspection_object
from ml_switcheroo.enums import (
  InspectedSymbol,
  LiveRuntimeValue,
  LogicOp,
  OdlSpecValue,
  SemanticTier,
  ShapeProtocol,
)
from ml_switcheroo.semantics.merging import TIER_PRECEDENCE, infer_tier_from_priority


class _DummyRewriter:
  """Minimal rewriter host stub implementing module-alias lookup for rule dispatch tests.

  Attributes:
      source_framework: Configured `str` attribute on `_DummyRewriter`.
  """

  source_framework: str = "torch"

  def _is_module_alias(self, _name: cst.CSTNode) -> bool:
    """Return `False` so CST names are treated as expression arguments rather than module aliases.

    Args:
        _name: Candidate CST node inspected by `evaluate_dispatch_rules`.

    Returns:
        Always `False` in standalone dispatch unit tests.
    """
    return False


def test_enums_member_access_and_behavioral_dispatch() -> None:
  """Verify `SemanticTier` priority ordering and `LogicOp` conditional dispatch evaluation."""
  assert SemanticTier.ARRAY_API.value == "array"
  assert SemanticTier.NEURAL.value == "neural"
  assert SemanticTier.NEURAL_OPS.value == "neural_ops"
  assert SemanticTier.EXTRAS.value == "extras"

  assert infer_tier_from_priority(10) == SemanticTier.ARRAY_API
  assert infer_tier_from_priority(20) == SemanticTier.NEURAL
  assert infer_tier_from_priority(30) == SemanticTier.EXTRAS
  assert TIER_PRECEDENCE[SemanticTier.NEURAL.value] > TIER_PRECEDENCE[SemanticTier.ARRAY_API.value]
  assert TIER_PRECEDENCE[SemanticTier.ARRAY_API.value] > TIER_PRECEDENCE[SemanticTier.EXTRAS.value]

  rewriter = _DummyRewriter()
  rules = [
    _Rule(if_arg="mode", op=LogicOp.EQ, is_val="nearest", use_api="api.nearest"),
    _Rule(if_arg="mode", op=LogicOp.NEQ, is_val="linear", use_api="api.non_linear"),
    _Rule(if_arg="k", op=LogicOp.GT, is_val=5, use_api="api.gt5"),
    _Rule(if_arg="k", op=LogicOp.LT, is_val=2, use_api="api.lt2"),
    _Rule(if_arg="k", op=LogicOp.GTE, is_val=4, use_api="api.gte4"),
    _Rule(if_arg="k", op=LogicOp.LTE, is_val=3, use_api="api.lte3"),
    _Rule(if_arg="axis", op=LogicOp.IN, is_val=[0, 1], use_api="api.in_01"),
    _Rule(if_arg="axis", op=LogicOp.NOT_IN, is_val=[0, 1], use_api="api.not_in_01"),
    _Rule(if_arg="shape", op=LogicOp.IS_TYPE, is_val="list", use_api="api.list_shape"),
  ]

  call_eq = cst.ensure_type(cst.parse_expression("fn(mode='nearest')"), cst.Call)
  assert evaluate_dispatch_rules(rewriter, call_eq, rules[:1], {"std_args": ["mode"]}) == "api.nearest"

  call_gt = cst.ensure_type(cst.parse_expression("fn(10)"), cst.Call)
  assert evaluate_dispatch_rules(rewriter, call_gt, [rules[2]], {"std_args": ["k"]}) == "api.gt5"

  call_list = cst.ensure_type(cst.parse_expression("fn([1, 2])"), cst.Call)
  assert evaluate_dispatch_rules(rewriter, call_list, [rules[8]], {"std_args": ["shape"]}) == "api.list_shape"


class _ShapedDummy:
  """Minimal runtime object satisfying `ShapeProtocol`."""

  @property
  def shape(self) -> tuple[int, ...]:
    """Return fixed 2D tensor shape tuple.

    Returns:
        Fixed `(2, 3)` shape tuple.
    """
    return (2, 3)


def test_narrow_domain_unions_and_protocols() -> None:
  """Verify narrow `OdlSpecValue`, `LiveRuntimeValue`, and `InspectedSymbol` bindings and protocols."""
  odl_val: OdlSpecValue = {"api": "jax.numpy.add", "args": {"x": "x1"}, "tier": SemanticTier.ARRAY_API}
  shaped = _ShapedDummy()
  assert isinstance(shaped, ShapeProtocol)

  live_val: LiveRuntimeValue = [shaped, slice(0, 2, 1), 3.14]
  sym_val: InspectedSymbol = _DummyRewriter

  assert isinstance(odl_val, dict)
  assert isinstance(live_val, list)
  assert is_inspection_object(sym_val) is True
  assert is_inspection_object(42) is False
