"""Property-based `Semigroup`, `Monoid`, and Join-Semilattice law verification tests."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from ml_switcheroo_ir import Endo, Monoid
from ml_switcheroo_ir.typeclasses import endo_monoid

from ml_switcheroo.analysis.symbol_types import SymbolType, UnknownSymbolType, union_symbol_types
from ml_switcheroo.core.dsl import FrameworkVariant
from ml_switcheroo.core.monad import DIAGNOSTIC_LOG_MONOID, DiagnosticLog
from ml_switcheroo.semantics.overlay_monoid import (
  KNOWLEDGE_OVERLAY_MONOID,
  TRAIT_OVERLAY_SEMIGROUP,
  KnowledgeOverlay,
)
from ml_switcheroo.semantics.schema import FrameworkTraits
from tests.laws.strategies import (
  VariantRewrite,
  diagnostic_logs,
  framework_traits_strategy,
  knowledge_overlays,
  symbol_types,
  variant_rewrites,
)


@settings(max_examples=25, deadline=None)
@given(a=diagnostic_logs(), b=diagnostic_logs(), c=diagnostic_logs())
def test_diagnostic_log_monoid_laws(a: DiagnosticLog, b: DiagnosticLog, c: DiagnosticLog) -> None:
  """Verify `DIAGNOSTIC_LOG_MONOID` associativity, left identity, and right identity.

  Args:
      a: First `DiagnosticLog`.
      b: Second `DiagnosticLog`.
      c: Third `DiagnosticLog`.
  """
  empty = DIAGNOSTIC_LOG_MONOID.empty()
  assert DIAGNOSTIC_LOG_MONOID.combine(empty, a) == a
  assert DIAGNOSTIC_LOG_MONOID.combine(a, empty) == a
  lhs = DIAGNOSTIC_LOG_MONOID.combine(DIAGNOSTIC_LOG_MONOID.combine(a, b), c)
  rhs = DIAGNOSTIC_LOG_MONOID.combine(a, DIAGNOSTIC_LOG_MONOID.combine(b, c))
  assert lhs == rhs


@settings(max_examples=25, deadline=None)
@given(a=framework_traits_strategy(), b=framework_traits_strategy(), c=framework_traits_strategy())
def test_trait_overlay_semigroup_associativity(
  a: FrameworkTraits,
  b: FrameworkTraits,
  c: FrameworkTraits,
) -> None:
  """Verify `TRAIT_OVERLAY_SEMIGROUP` satisfies `(a <> b) <> c == a <> (b <> c)`.

  Args:
      a: First `FrameworkTraits`.
      b: Second `FrameworkTraits`.
      c: Third `FrameworkTraits`.
  """
  lhs = TRAIT_OVERLAY_SEMIGROUP.combine(TRAIT_OVERLAY_SEMIGROUP.combine(a, b), c)
  rhs = TRAIT_OVERLAY_SEMIGROUP.combine(a, TRAIT_OVERLAY_SEMIGROUP.combine(b, c))
  assert lhs == rhs


@settings(max_examples=25, deadline=None)
@given(a=knowledge_overlays(), b=knowledge_overlays(), c=knowledge_overlays())
def test_knowledge_overlay_monoid_laws(
  a: KnowledgeOverlay,
  b: KnowledgeOverlay,
  c: KnowledgeOverlay,
) -> None:
  """Verify `KNOWLEDGE_OVERLAY_MONOID` associativity, left identity, and right identity.

  Args:
      a: First `KnowledgeOverlay`.
      b: Second `KnowledgeOverlay`.
      c: Third `KnowledgeOverlay`.
  """
  empty = KNOWLEDGE_OVERLAY_MONOID.empty()
  assert KNOWLEDGE_OVERLAY_MONOID.combine(empty, a) == a
  assert KNOWLEDGE_OVERLAY_MONOID.combine(a, empty) == a
  lhs = KNOWLEDGE_OVERLAY_MONOID.combine(KNOWLEDGE_OVERLAY_MONOID.combine(a, b), c)
  rhs = KNOWLEDGE_OVERLAY_MONOID.combine(a, KNOWLEDGE_OVERLAY_MONOID.combine(b, c))
  assert lhs == rhs


@settings(max_examples=25, deadline=None)
@given(
  k1=st.integers(min_value=-10, max_value=10),
  k2=st.integers(min_value=-10, max_value=10),
  k3=st.integers(min_value=-10, max_value=10),
  x=st.integers(min_value=-50, max_value=50),
)
def test_endo_monoid_laws(k1: int, k2: int, k3: int, x: int) -> None:
  """Verify `endo_monoid()` associativity, left identity, and right identity extensionally on `int`.

  Args:
      k1: Coefficient for first affine endomorphism.
      k2: Coefficient for second affine endomorphism.
      k3: Coefficient for third affine endomorphism.
      x: Sample evaluation point.
  """
  int_endo: Monoid[Endo[int]] = endo_monoid()
  f: Endo[int] = Endo(app=lambda v: v * 2 + k1)
  g: Endo[int] = Endo(app=lambda v: v - k2)
  h: Endo[int] = Endo(app=lambda v: v * 3 + k3)
  empty: Endo[int] = int_endo.empty()

  assert int_endo.combine(empty, f).app(x) == f.app(x)
  assert int_endo.combine(f, empty).app(x) == f.app(x)
  lhs = int_endo.combine(int_endo.combine(f, g), h).app(x)
  rhs = int_endo.combine(f, int_endo.combine(g, h)).app(x)
  assert lhs == rhs


@settings(max_examples=25, deadline=None)
@given(a=symbol_types(), b=symbol_types(), c=symbol_types())
def test_symbol_type_bounded_join_semilattice_laws(
  a: SymbolType,
  b: SymbolType,
  c: SymbolType,
) -> None:
  """Verify bounded join-semilattice laws (idempotence, commutativity, associativity, identity) for `SymbolType`.

  Args:
      a: First `SymbolType`.
      b: Second `SymbolType`.
      c: Third `SymbolType`.
  """
  bottom = UnknownSymbolType("Unknown")
  assert union_symbol_types([bottom, a]) == a
  assert union_symbol_types([a, bottom]) == a
  assert union_symbol_types([a, a]) == a
  assert union_symbol_types([a, b]) == union_symbol_types([b, a])
  lhs = union_symbol_types([union_symbol_types([a, b]), c])
  rhs = union_symbol_types([a, union_symbol_types([b, c])])
  assert lhs == rhs


@settings(max_examples=25, deadline=None)
@given(rw=variant_rewrites())
def test_variant_rewrite_roundtrip_via_framework_variant(rw: VariantRewrite) -> None:
  """Verify every closed `VariantRewrite` embeds into `FrameworkVariant` and roundtrips via JSON dump.

  Args:
      rw: Generated `VariantRewrite` sum member.
  """
  fv = FrameworkVariant.from_rewrite(rw)
  reloaded = FrameworkVariant.model_validate(fv.model_dump(exclude_none=True))
  assert reloaded.rewrite == fv.rewrite
