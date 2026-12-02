"""Property-based `BoundedLattice`, `Semiring`/`Ring`, and `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE` laws (IR v0.0.9)."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from ml_switcheroo_ir import (
  ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE,
  AcyclicSortedPhase,
  Polynomial,
  ProvenGraph,
  SymExpr,
)
from ml_switcheroo_ir.shapes import (
  POLYNOMIAL_RING,
  POLYNOMIAL_SEMIRING,
  substitute_sym_expr,
  sym_expr_eval,
  sym_expr_simplify,
)

from ml_switcheroo.analysis.symbol_types import (
  EQ_SYMBOL_TYPE,
  SYMBOL_TYPE_BOUNDED_LATTICE,
  SymbolType,
)
from tests.laws.strategies import polynomials, proven_acyclic_graphs, sym_exprs, symbol_types


def test_symbol_type_bounded_lattice_laws() -> None:
  """Verify `SYMBOL_TYPE_BOUNDED_LATTICE` join/meet idempotence, commutativity, associativity, absorption, and bounds."""

  def _impl(a: SymbolType, b: SymbolType, c: SymbolType) -> None:
    """Verify `SYMBOL_TYPE_BOUNDED_LATTICE` join/meet idempotence, commutativity, associativity, absorption, and bounds.

    Args:
        a: First `SymbolType` lattice element.
        b: Second `SymbolType` lattice element.
        c: Third `SymbolType` lattice element.
    """
    lat = SYMBOL_TYPE_BOUNDED_LATTICE
    eq = EQ_SYMBOL_TYPE.eq
    bot = lat.bottom()
    top = lat.top()

    # Equivalence reflexivity & symmetry
    assert eq(a, a)
    assert eq(a, b) == eq(b, a)

    # Idempotence
    assert eq(lat.join(a, a), a)
    assert eq(lat.meet(a, a), a)

    # Commutativity
    assert eq(lat.join(a, b), lat.join(b, a))
    assert eq(lat.meet(a, b), lat.meet(b, a))

    # Associativity
    assert eq(lat.join(lat.join(a, b), c), lat.join(a, lat.join(b, c)))
    assert eq(lat.meet(lat.meet(a, b), c), lat.meet(a, lat.meet(b, c)))

    # Absorption laws: a ⊔ (a ⊓ b) == a and a ⊓ (a ⊔ b) == a
    assert eq(lat.join(a, lat.meet(a, b)), a)
    assert eq(lat.meet(a, lat.join(a, b)), a)

    # Bounded identities & annihilators
    assert eq(lat.join(bot, a), a)
    assert eq(lat.meet(top, a), a)
    assert eq(lat.join(top, a), top)
    assert eq(lat.meet(bot, a), bot)

  (settings(max_examples=40, deadline=None))((given(a=symbol_types(), b=symbol_types(), c=symbol_types()))(_impl))()


def test_polynomial_semiring_and_ring_laws() -> None:
  """Verify `POLYNOMIAL_SEMIRING` and `POLYNOMIAL_RING` associativity, commutativity, identities, inverse, and distributivity."""

  def _impl(p: Polynomial, q: Polynomial, r: Polynomial) -> None:
    """Verify `POLYNOMIAL_SEMIRING` and `POLYNOMIAL_RING` associativity, commutativity, identities, inverse, and distributivity.

    Args:
        p: First `Polynomial`.
        q: Second `Polynomial`.
        r: Third `Polynomial`.
    """
    sr = POLYNOMIAL_SEMIRING
    rg = POLYNOMIAL_RING
    zero = sr.zero()
    one = sr.one()

    # Additive commutative monoid
    assert sr.add(zero, p) == p
    assert sr.add(p, zero) == p
    assert sr.add(p, q) == sr.add(q, p)
    assert sr.add(sr.add(p, q), r) == sr.add(p, sr.add(q, r))

    # Multiplicative commutative monoid + annihilation by zero
    assert sr.mul(one, p) == p
    assert sr.mul(p, one) == p
    assert sr.mul(p, q) == sr.mul(q, p)
    assert sr.mul(sr.mul(p, q), r) == sr.mul(p, sr.mul(q, r))
    assert sr.mul(zero, p) == zero
    assert sr.mul(p, zero) == zero

    # Left and right distributivity
    assert sr.mul(p, sr.add(q, r)) == sr.add(sr.mul(p, q), sr.mul(p, r))
    assert sr.mul(sr.add(p, q), r) == sr.add(sr.mul(p, r), sr.mul(q, r))

    # Ring additive inverse and subtraction consistency
    assert rg.semiring.add(p, rg.neg(p)) == zero
    assert rg.semiring.add(rg.neg(p), p) == zero
    assert rg.sub(p, q) == rg.semiring.add(p, rg.neg(q))

  (settings(max_examples=40, deadline=None))((given(p=polynomials(), q=polynomials(), r=polynomials()))(_impl))()


def test_sym_expr_simplification_preserves_semantics_and_is_idempotent() -> None:
  """Verify `sym_expr_simplify` is idempotent and preserves concrete evaluation under `substitute_sym_expr`."""

  def _impl(
    expr: SymExpr,
    b_val: int,
    n_val: int,
    d_val: int,
    h_val: int,
  ) -> None:
    """Verify `sym_expr_simplify` is idempotent and preserves concrete evaluation under `substitute_sym_expr`.

    Args:
        expr: Generated closed `SymExpr` tree.
        b_val: Concrete binding for `'B'`.
        n_val: Concrete binding for `'N'`.
        d_val: Concrete binding for `'D'`.
        h_val: Concrete binding for `'H'`.
    """
    bindings = {"B": b_val, "N": n_val, "D": d_val, "H": h_val}
    simp_once = sym_expr_simplify(expr)
    simp_twice = sym_expr_simplify(simp_once)
    assert simp_once == simp_twice

    raw_eval = sym_expr_eval(expr, bindings)
    simp_eval = sym_expr_eval(simp_once, bindings)
    sub_eval = sym_expr_eval(substitute_sym_expr(simp_once, bindings), {})
    assert raw_eval == simp_eval
    assert simp_eval == sub_eval

  (settings(max_examples=35, deadline=None))(
    (
      given(
        expr=sym_exprs(),
        b_val=st.integers(min_value=1, max_value=8),
        n_val=st.integers(min_value=1, max_value=8),
        d_val=st.integers(min_value=1, max_value=8),
        h_val=st.integers(min_value=1, max_value=8),
      )
    )(_impl)
  )()


def test_acyclic_canonical_optimize_pipeline_convergence_idempotence() -> None:
  """Verify `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE` converges idempotently while preserving topological ordering."""

  def _impl(
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> None:
    """Verify `ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE` converges idempotently while preserving topological ordering.

    Args:
        proven: Generated `ProvenGraph[AcyclicSortedPhase]`.
    """
    opt_once = ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE(proven)
    opt_twice = ACYCLIC_CANONICAL_OPTIMIZE_PIPELINE(opt_once)
    assert opt_once.graph == opt_twice.graph
    assert opt_once.ordered_node_ids == opt_twice.ordered_node_ids

    positions = {str(nid): idx for idx, nid in enumerate(opt_once.ordered_node_ids)}
    for edge in opt_once.graph.edges:
      assert positions[edge.source] < positions[edge.target]

  (settings(max_examples=30, deadline=None))((given(proven=proven_acyclic_graphs()))(_impl))()
