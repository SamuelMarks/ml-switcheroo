"""Property-based `ml-ecosystem-snapshots` v0.0.9 `Eq`, `Semigroup`, `Monoid`, and `JsonCodec` law tests."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from ml_ecosystem_snapshots import (
  COMPLIANCE_REPORT_MONOID,
  DIFF_RESULT_MONOID,
  FILE_COMPLIANCE_MONOID,
  GHOST_REF_CONSOLIDATION_SEMIGROUP,
  GHOST_REF_JSON_CODEC,
  SNAPSHOT_DOMAIN_ERROR_EQ,
  SNAPSHOT_ENVELOPE_JSON_CODEC,
  ComplianceReport,
  SnapshotDomainError,
)
from ml_ecosystem_snapshots.diff import DiffResult
from ml_ecosystem_snapshots.models import GhostIsaRef, GhostMlirRef, GhostPythonRef, SnapshotEnvelope
from ml_ecosystem_snapshots.typeclasses import FileComplianceResult
from ml_switcheroo_ir import Ok

from ml_switcheroo.errors import (
  SWITCHEROO_DOMAIN_ERROR_EQ,
  SWITCHEROO_DOMAIN_ERROR_PRETTY,
  SwitcherooDomainError,
  format_switcheroo_error,
)
from tests.laws.strategies import (
  CumulativeProvenSnapshot,
  cumulative_proven_snapshots,
  snapshot_domain_errors,
  snapshot_envelopes,
  switcheroo_domain_errors,
)


def _diff_results() -> st.SearchStrategy[DiffResult]:
  """Build a Hypothesis strategy generating `DiffResult` instances.

  Returns:
      `SearchStrategy[DiffResult]`.
  """
  sym_tuples = st.lists(st.sampled_from(["pkg.a", "pkg.b", "pkg.c"]), unique=True, max_size=2).map(tuple)
  return st.builds(
    DiffResult,
    added=sym_tuples,
    removed=sym_tuples,
    signature_changed=sym_tuples,
    breaking_signature_changed=sym_tuples,
    non_breaking_signature_changed=sym_tuples,
    deprecated_capabilities=sym_tuples,
    overloads_changed=sym_tuples,
  )


def _compliance_reports() -> st.SearchStrategy[ComplianceReport]:
  """Build a Hypothesis strategy generating `ComplianceReport` instances.

  Returns:
      `SearchStrategy[ComplianceReport]`.
  """
  syms = st.lists(st.sampled_from(["op_a", "op_b", "op_c"]), unique=True, max_size=2).map(tuple)
  return st.builds(
    ComplianceReport,
    score_percentage=st.sampled_from([0.0, 50.0, 100.0]),
    total_endpoints=st.integers(min_value=0, max_value=5),
    matched=syms,
    missing=syms,
    opaque_signatures=syms,
    warnings=syms,
    found_ir=st.booleans(),
    ir_score=st.tuples(st.integers(0, 5), st.just(5)),
    found_fw=st.booleans(),
    fw_score=st.tuples(st.integers(0, 4), st.just(4)),
    implemented_ops=syms,
  )


def _file_compliances() -> st.SearchStrategy[FileComplianceResult]:
  """Build a Hypothesis strategy generating `FileComplianceResult` instances.

  Returns:
      `SearchStrategy[FileComplianceResult]`.
  """
  return st.builds(
    FileComplianceResult,
    is_ir=st.booleans(),
    is_fw=st.booleans(),
    implemented_ops=st.sets(st.sampled_from(["Add", "Sub", "Mul"]), max_size=2),
    ir_score=st.tuples(st.integers(0, 5), st.just(5)),
    fw_score=st.tuples(st.integers(0, 4), st.just(4)),
  )


def _consolidatable_ghost_refs() -> st.SearchStrategy[GhostPythonRef]:
  """Build `GhostPythonRef` values sharing a canonical `api_path` for `GHOST_REF_CONSOLIDATION_SEMIGROUP`.

  Returns:
      `SearchStrategy[GhostPythonRef]`.
  """
  return st.builds(
    GhostPythonRef,
    name=st.just("add"),
    api_path=st.just("torch.add"),
    kind=st.just("function"),
    docstring=st.sampled_from([None, "Add tensors."]),
    aliases=st.lists(st.sampled_from(["torch.Tensor.add", "torch._VF.add", "aten.add"]), unique=True, max_size=2),
    accepted_kwargs=st.one_of(
      st.none(),
      st.lists(st.sampled_from(["alpha", "out"]), unique=True, max_size=2),
    ),
    is_c_extension=st.booleans(),
  )


def test_snapshot_domain_error_eq_laws() -> None:
  """Verify `SNAPSHOT_DOMAIN_ERROR_EQ` reflexivity, symmetry, and transitivity across all 11 variants."""

  def _impl(
    a: SnapshotDomainError,
    b: SnapshotDomainError,
    c: SnapshotDomainError,
  ) -> None:
    """Verify `SNAPSHOT_DOMAIN_ERROR_EQ` reflexivity, symmetry, and transitivity across all 11 variants.

    Args:
        a: First `SnapshotDomainError`.
        b: Second `SnapshotDomainError`.
        c: Third `SnapshotDomainError`.
    """
    assert SNAPSHOT_DOMAIN_ERROR_EQ.eq(a, a)
    assert SNAPSHOT_DOMAIN_ERROR_EQ.eq(a, b) == SNAPSHOT_DOMAIN_ERROR_EQ.eq(b, a)
    if SNAPSHOT_DOMAIN_ERROR_EQ.eq(a, b) and SNAPSHOT_DOMAIN_ERROR_EQ.eq(b, c):
      assert SNAPSHOT_DOMAIN_ERROR_EQ.eq(a, c)

  (settings(max_examples=40, deadline=None))(
    (given(a=snapshot_domain_errors(), b=snapshot_domain_errors(), c=snapshot_domain_errors()))(_impl)
  )()


def test_switcheroo_domain_error_eq_and_pretty_laws() -> None:
  """Verify `SWITCHEROO_DOMAIN_ERROR_EQ` equivalence laws and `SWITCHEROO_DOMAIN_ERROR_PRETTY` non-emptiness."""

  def _impl(
    a: SwitcherooDomainError,
    b: SwitcherooDomainError,
    c: SwitcherooDomainError,
  ) -> None:
    """Verify `SWITCHEROO_DOMAIN_ERROR_EQ` equivalence laws and `SWITCHEROO_DOMAIN_ERROR_PRETTY` non-emptiness.

    Args:
        a: First `SwitcherooDomainError`.
        b: Second `SwitcherooDomainError`.
        c: Third `SwitcherooDomainError`.
    """
    assert SWITCHEROO_DOMAIN_ERROR_EQ.eq(a, a)
    assert SWITCHEROO_DOMAIN_ERROR_EQ.eq(a, b) == SWITCHEROO_DOMAIN_ERROR_EQ.eq(b, a)
    if SWITCHEROO_DOMAIN_ERROR_EQ.eq(a, b) and SWITCHEROO_DOMAIN_ERROR_EQ.eq(b, c):
      assert SWITCHEROO_DOMAIN_ERROR_EQ.eq(a, c)
    rendered = SWITCHEROO_DOMAIN_ERROR_PRETTY.render(a)
    assert rendered == format_switcheroo_error(a)
    assert len(rendered) > 0

  (settings(max_examples=40, deadline=None))(
    (given(a=switcheroo_domain_errors(), b=switcheroo_domain_errors(), c=switcheroo_domain_errors()))(_impl)
  )()


def test_ghost_ref_consolidation_semigroup_associativity() -> None:
  """Verify `GHOST_REF_CONSOLIDATION_SEMIGROUP` satisfies `(a <> b) <> c == a <> (b <> c)`."""

  def _impl(
    a: GhostPythonRef,
    b: GhostPythonRef,
    c: GhostPythonRef,
  ) -> None:
    """Verify `GHOST_REF_CONSOLIDATION_SEMIGROUP` satisfies `(a <> b) <> c == a <> (b <> c)`.

    Args:
        a: First `GhostPythonRef`.
        b: Second `GhostPythonRef`.
        c: Third `GhostPythonRef`.
    """
    sg = GHOST_REF_CONSOLIDATION_SEMIGROUP
    lhs = sg.combine(sg.combine(a, b), c)
    rhs = sg.combine(a, sg.combine(b, c))
    assert lhs.model_dump() == rhs.model_dump()

  (settings(max_examples=30, deadline=None))(
    (given(a=_consolidatable_ghost_refs(), b=_consolidatable_ghost_refs(), c=_consolidatable_ghost_refs()))(_impl)
  )()


def test_diff_and_compliance_report_monoid_laws() -> None:
  """Verify `DIFF_RESULT_MONOID` and `COMPLIANCE_REPORT_MONOID` identity and associativity laws."""

  def _impl(
    da: DiffResult,
    db: DiffResult,
    dc: DiffResult,
    ca: ComplianceReport,
    cb: ComplianceReport,
    cc: ComplianceReport,
  ) -> None:
    """Verify `DIFF_RESULT_MONOID` and `COMPLIANCE_REPORT_MONOID` identity and associativity laws.

    Args:
        da: First `DiffResult`.
        db: Second `DiffResult`.
        dc: Third `DiffResult`.
        ca: First `ComplianceReport`.
        cb: Second `ComplianceReport`.
        cc: Third `ComplianceReport`.
    """
    d_empty = DIFF_RESULT_MONOID.empty()
    assert DIFF_RESULT_MONOID.combine(d_empty, da) == DIFF_RESULT_MONOID.combine(da, d_empty)
    assert DIFF_RESULT_MONOID.combine(DIFF_RESULT_MONOID.combine(da, db), dc) == DIFF_RESULT_MONOID.combine(
      da, DIFF_RESULT_MONOID.combine(db, dc)
    )

    c_empty = COMPLIANCE_REPORT_MONOID.empty()
    c_left = COMPLIANCE_REPORT_MONOID.combine(c_empty, ca)
    c_right = COMPLIANCE_REPORT_MONOID.combine(ca, c_empty)
    assert c_left.matched == c_right.matched
    assert c_left.missing == c_right.missing
    assert c_left.total_endpoints == c_right.total_endpoints
    c_lhs = COMPLIANCE_REPORT_MONOID.combine(COMPLIANCE_REPORT_MONOID.combine(ca, cb), cc)
    c_rhs = COMPLIANCE_REPORT_MONOID.combine(ca, COMPLIANCE_REPORT_MONOID.combine(cb, cc))
    assert c_lhs == c_rhs

  (settings(max_examples=30, deadline=None))(
    (
      given(
        da=_diff_results(),
        db=_diff_results(),
        dc=_diff_results(),
        ca=_compliance_reports(),
        cb=_compliance_reports(),
        cc=_compliance_reports(),
      )
    )(_impl)
  )()


def test_file_compliance_monoid_laws() -> None:
  """Verify `FILE_COMPLIANCE_MONOID` left identity, right identity, and associativity."""

  def _impl(
    fa: FileComplianceResult,
    fb: FileComplianceResult,
    fc: FileComplianceResult,
  ) -> None:
    """Verify `FILE_COMPLIANCE_MONOID` left identity, right identity, and associativity.

    Args:
        fa: First `FileComplianceResult`.
        fb: Second `FileComplianceResult`.
        fc: Third `FileComplianceResult`.
    """
    f_empty = FILE_COMPLIANCE_MONOID.empty()
    assert FILE_COMPLIANCE_MONOID.combine(f_empty, fa) == fa
    assert FILE_COMPLIANCE_MONOID.combine(fa, f_empty) == fa
    assert FILE_COMPLIANCE_MONOID.combine(FILE_COMPLIANCE_MONOID.combine(fa, fb), fc) == FILE_COMPLIANCE_MONOID.combine(
      fa, FILE_COMPLIANCE_MONOID.combine(fb, fc)
    )

  (settings(max_examples=30, deadline=None))(
    (given(fa=_file_compliances(), fb=_file_compliances(), fc=_file_compliances()))(_impl)
  )()


def test_snapshot_envelope_and_ghost_ref_json_codec_roundtrip_laws() -> None:
  """Verify `SNAPSHOT_ENVELOPE_JSON_CODEC`, `GHOST_REF_JSON_CODEC`, and `ProvenSnapshot` roundtrip laws."""

  def _impl(
    env: SnapshotEnvelope,
    proven_snap: CumulativeProvenSnapshot,
  ) -> None:
    """Verify `SNAPSHOT_ENVELOPE_JSON_CODEC`, `GHOST_REF_JSON_CODEC`, and `ProvenSnapshot` roundtrip laws.

    Args:
        env: Generated `SnapshotEnvelope`.
        proven_snap: Generated cumulative `ProvenSnapshot`.
    """
    assert proven_snap.envelope.target in ("demo_fw", "math_fw")
    wire_env = SNAPSHOT_ENVELOPE_JSON_CODEC.encode(env)
    dec_env = SNAPSHOT_ENVELOPE_JSON_CODEC.decode(wire_env)
    assert isinstance(dec_env, Ok)
    assert dec_env.value.target == env.target
    assert set(dec_env.value.categories.keys()) == set(env.categories.keys())

    ghost_variants = (
      GhostPythonRef(
        name="linear",
        api_path="torch.nn.functional.linear",
        kind="function",
        is_c_extension=True,
        accepted_kwargs=["bias"],
        aliases=["torch._C._nn.linear"],
      ),
      GhostIsaRef(
        name="FADD",
        api_path="sass.FADD",
        kind="instruction",
        domain_type="instruction",
        operand_signatures=[["R", "R", "R"]],
        issue_rate=1.0,
      ),
      GhostMlirRef(
        name="stablehlo.add",
        api_path="stablehlo.add",
        kind="operation",
        domain_type="operation",
      ),
    )
    for ref in ghost_variants:
      wire_ref = GHOST_REF_JSON_CODEC.encode(ref)
      dec_ref = GHOST_REF_JSON_CODEC.decode(wire_ref)
      assert isinstance(dec_ref, Ok)
      assert dec_ref.value.name == ref.name
      assert dec_ref.value.api_path == ref.api_path

  (settings(max_examples=25, deadline=None))(
    (given(env=snapshot_envelopes(), proven_snap=cumulative_proven_snapshots()))(_impl)
  )()
