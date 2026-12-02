"""Property-based `Functor`, `Applicative` (`Validation`), and `Monad` (`Result`, `CompileM`) law tests."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from ml_switcheroo_ir import Err, Invalid, Monoid, NonEmpty, Ok, Result, Semigroup, Valid, Validation
from ml_switcheroo_ir.typeclasses import (
  and_then,
  ap_validation,
  collect_unit_validations,
  map_result,
  map_validation,
  nonempty_semigroup,
  traverse_validation,
  traverse_validation_ne,
  tuple_monoid,
)

from ml_switcheroo.core.monad import CompileM, CompileStepResult, DiagnosticLog, lift_validation_nonempty
from ml_switcheroo.errors import CliConfigurationFault, SwitcherooDomainError
from tests.laws.strategies import diagnostic_logs, switcheroo_domain_errors


def _int_results() -> st.SearchStrategy[Result[str, int]]:
  """Build a strategy generating `Ok(int)` or `Err(str)`.

  Returns:
      `SearchStrategy[Result[str, int]]`.
  """
  return st.one_of(
    st.builds(Ok, value=st.integers(min_value=-100, max_value=100)),
    st.builds(Err, error=st.sampled_from(["e1", "e2", "e3"])),
  )


def _int_validations() -> st.SearchStrategy[Validation[tuple[str, ...], int]]:
  """Build a strategy generating `Valid(int)` or `Invalid(tuple[str, ...])`.

  Returns:
      `SearchStrategy[Validation[tuple[str, ...], int]]`.
  """
  return st.one_of(
    st.builds(Valid, value=st.integers(min_value=-100, max_value=100)),
    st.builds(
      Invalid,
      errors=st.lists(st.sampled_from(["v1", "v2", "v3"]), min_size=1, max_size=3).map(tuple),
    ),
  )


@st.composite
def _compile_m_steps(draw: st.DrawFn) -> CompileM[int, int, str]:
  """Generate env-sensitive `CompileM[int, int, str]` computations with arbitrary `Ok`/`Err` and `DiagnosticLog`s.

  Args:
      draw: Hypothesis draw callback.

  Returns:
      Generated `CompileM[int, int, str]`.
  """
  outcome = draw(_int_results())
  log = draw(diagnostic_logs())
  use_env = draw(st.booleans())

  def _run(env: int) -> CompileStepResult[int, str]:
    """Execute generated `CompileM` step under `env`.

    Args:
        env: Integer reader environment.

    Returns:
        `CompileStepResult[int, str]`.
    """
    if isinstance(outcome, Ok) and use_env:
      return CompileStepResult(outcome=Ok(outcome.value + env), log=log)
    return CompileStepResult(outcome=outcome, log=log)

  return CompileM(_run)


def _double_plus_one(x: int) -> int:
  """Compute `2 * x + 1`.

  Args:
      x: Input integer.

  Returns:
      `2 * x + 1`.
  """
  return x * 2 + 1


def _minus_seven(x: int) -> int:
  """Compute `x - 7`.

  Args:
      x: Input integer.

  Returns:
      `x - 7`.
  """
  return x - 7


def test_functor_identity_and_composition_laws() -> None:
  """Verify `Functor` identity and composition laws across `Result`, `Validation`, and `CompileM`."""

  def _impl(
    res: Result[str, int],
    val: Validation[tuple[str, ...], int],
    cm: CompileM[int, int, str],
    env: int,
  ) -> None:
    """Verify `Functor` identity and composition laws across `Result`, `Validation`, and `CompileM`.

    Args:
        res: Arbitrary `Result[str, int]`.
        val: Arbitrary `Validation[tuple[str, ...], int]`.
        cm: Arbitrary `CompileM[int, int, str]`.
        env: Reader environment integer.
    """
    # Result Functor laws
    assert map_result(res, lambda x: x) == res
    assert map_result(map_result(res, _double_plus_one), _minus_seven) == map_result(
      res, lambda x: _minus_seven(_double_plus_one(x))
    )

    # Validation Functor laws
    assert map_validation(val, lambda x: x) == val
    assert map_validation(map_validation(val, _double_plus_one), _minus_seven) == map_validation(
      val, lambda x: _minus_seven(_double_plus_one(x))
    )

    # CompileM Functor laws (extensional equality on CompileStepResult including DiagnosticLog)
    assert cm.map(lambda x: x).run(env) == cm.run(env)
    assert cm.map(_double_plus_one).map(_minus_seven).run(env) == cm.map(lambda x: _minus_seven(_double_plus_one(x))).run(
      env
    )

  (settings(max_examples=25, deadline=None))(
    (given(res=_int_results(), val=_int_validations(), cm=_compile_m_steps(), env=st.integers(-20, 20)))(_impl)
  )()


def test_monad_left_right_identity_and_associativity_laws() -> None:
  """Verify `Monad` left identity, right identity, and associativity for `Result` and `CompileM`."""

  def _impl(
    x: int,
    res: Result[str, int],
    cm: CompileM[int, int, str],
    log_f: DiagnosticLog,
    log_g: DiagnosticLog,
    failures: tuple[bool, bool],
    env: int,
  ) -> None:
    """Verify `Monad` left identity, right identity, and associativity for `Result` and `CompileM`.

    Asserts exact `CompileStepResult` (`outcome` + `DiagnosticLog`) equivalence across arbitrary
    `Ok`/`Err` interleavings.

    Args:
        x: Seed integer value.
        res: Arbitrary `Result[str, int]`.
        cm: Arbitrary initial `CompileM[int, int, str]`.
        log_f: `DiagnosticLog` emitted by Kleisli arrow `kf`.
        log_g: `DiagnosticLog` emitted by Kleisli arrow `kg`.
        failures: Pair `(fail_f, fail_g)` controlling whether `kf`/`kg` short-circuit with `Err`.
        env: Reader environment integer.
    """
    fail_f, fail_g = failures

    def rf(n: int) -> Result[str, int]:
      """First `Result` Kleisli arrow.

      Args:
          n: Input integer.

      Returns:
          `Ok(n + 3)` or `Err('err_f')`.
      """
      return Err("err_f") if fail_f else Ok(n + 3)

    def rg(n: int) -> Result[str, int]:
      """Second `Result` Kleisli arrow.

      Args:
          n: Input integer.

      Returns:
          `Ok(n * 4)` or `Err('err_g')`.
      """
      return Err("err_g") if fail_g else Ok(n * 4)

    # Result Monad laws
    ok_x: Result[str, int] = Ok(x)
    assert and_then(ok_x, rf) == rf(x)
    assert and_then(res, Ok) == res
    assert and_then(and_then(res, rf), rg) == and_then(res, lambda a: and_then(rf(a), rg))

    # CompileM Kleisli arrows emitting logs on both Ok and Err
    def kf(n: int) -> CompileM[int, int, str]:
      """First `CompileM` Kleisli arrow emitting `log_f`.

      Args:
          n: Input integer.

      Returns:
          `CompileM[int, int, str]`.
      """
      out: Result[str, int] = Err("err_f") if fail_f else Ok(n + env)
      return CompileM(lambda _e: CompileStepResult(outcome=out, log=log_f))

    def kg(n: int) -> CompileM[int, int, str]:
      """Second `CompileM` Kleisli arrow emitting `log_g`.

      Args:
          n: Input integer.

      Returns:
          `CompileM[int, int, str]`.
      """
      out: Result[str, int] = Err("err_g") if fail_g else Ok(n * 2)
      return CompileM(lambda _e: CompileStepResult(outcome=out, log=log_g))

    # 1. Left identity: pure(x) >>= kf == kf(x)
    pure_x: CompileM[int, int, str] = CompileM.pure(x)
    assert pure_x.and_then(kf).run(env) == kf(x).run(env)

    # 2. Right identity: cm >>= pure == cm
    assert cm.and_then(CompileM.pure).run(env) == cm.run(env)

    # 3. Associativity: (cm >>= kf) >>= kg == cm >>= (lambda a: kf(a) >>= kg)
    lhs = cm.and_then(kf).and_then(kg).run(env)
    rhs = cm.and_then(lambda a: kf(a).and_then(kg)).run(env)
    assert lhs == rhs

  (settings(max_examples=25, deadline=None))(
    (
      given(
        x=st.integers(-50, 50),
        res=_int_results(),
        cm=_compile_m_steps(),
        log_f=diagnostic_logs(),
        log_g=diagnostic_logs(),
        failures=st.tuples(st.booleans(), st.booleans()),
        env=st.integers(-10, 10),
      )
    )(_impl)
  )()


def test_validation_applicative_left_to_right_error_accumulation() -> None:
  """Verify `Validation` accumulates all errors in deterministic left-to-right order without short-circuiting."""

  def _impl(items: list[int]) -> None:
    """Verify `Validation` accumulates all errors in deterministic left-to-right order without short-circuiting.

    Args:
        items: Arbitrary list of positive/negative integers (negatives produce errors).
    """
    monoid: Monoid[tuple[str, ...]] = tuple_monoid()

    def _validate_non_negative(val: int) -> Validation[tuple[str, ...], int]:
      """Accept `val >= 0` or return `Invalid` containing `f'neg:{val}'`.

      Args:
          val: Candidate integer.

      Returns:
          `Valid(val)` or `Invalid((f'neg:{val}',))`.
      """
      if val < 0:
        return Invalid((f"neg:{val}",))
      return Valid(val)

    traversed = traverse_validation(monoid.semigroup, items, _validate_non_negative)
    expected_errors = tuple(f"neg:{v}" for v in items if v < 0)

    if not expected_errors:
      assert traversed == Valid(tuple(items))
    else:
      assert traversed == Invalid(expected_errors)

    unit_checks: list[Validation[tuple[str, ...], None]] = [
      Invalid((f"neg:{v}",)) if v < 0 else Valid(None) for v in items
    ]
    assert collect_unit_validations(monoid, unit_checks) == expected_errors

    ap_err: Validation[tuple[str, ...], int] = ap_validation(
      monoid.semigroup,
      Invalid(("first_err",)),
      Invalid(("second_err",)),
    )
    assert ap_err == Invalid(("first_err", "second_err"))

  (settings(max_examples=25, deadline=None))(
    (given(items=st.lists(st.integers(min_value=-20, max_value=20), max_size=8)))(_impl)
  )()


def test_validation_nonempty_and_compile_m_domain_error_reader_writer_laws() -> None:
  """Verify `Validation[NonEmpty[SwitcherooDomainError], A]` accumulation and `CompileM[..., SwitcherooDomainError]` laws."""

  def _impl(
    items: list[int],
    err_sample: SwitcherooDomainError,
    log_a: DiagnosticLog,
    log_b: DiagnosticLog,
    env: int,
  ) -> None:
    """Verify `Validation[NonEmpty[SwitcherooDomainError], A]` accumulation and `CompileM[..., SwitcherooDomainError]` laws.

    Args:
        items: Candidate integer sequence (negatives trigger `Invalid(NonEmpty(...))`).
        err_sample: Arbitrary `SwitcherooDomainError` value.
        log_a: First `DiagnosticLog` payload.
        log_b: Second `DiagnosticLog` payload.
        env: Integer reader environment.
    """

    def _check_non_neg(n: int) -> Validation[NonEmpty[SwitcherooDomainError], int]:
      """Validate `n >= 0` or return `Invalid(NonEmpty(CliConfigurationFault(...)))`.

      Args:
          n: Candidate integer.

      Returns:
          `Valid(n)` or `Invalid(NonEmpty[SwitcherooDomainError])`.
      """
      if n < 0:
        return Invalid(NonEmpty(head=CliConfigurationFault(field_name="n", detail=f"neg:{n}")))
      return Valid(n)

    ne_traversed = traverse_validation_ne(items, _check_non_neg)
    lifted_m: CompileM[int, tuple[int, ...], SwitcherooDomainError] = lift_validation_nonempty(ne_traversed, lambda e: e)
    neg_count = sum(1 for v in items if v < 0)
    step = lifted_m.run(env)
    if neg_count == 0:
      assert step.outcome == Ok(tuple(items))
    else:
      assert isinstance(step.outcome, Err)
      assert len(step.log.diagnostics) == neg_count

    ne_sg: Semigroup[NonEmpty[SwitcherooDomainError]] = nonempty_semigroup()
    ap_ne: Validation[NonEmpty[SwitcherooDomainError], int] = ap_validation(
      ne_sg,
      Invalid(NonEmpty(head=err_sample)),
      Invalid(NonEmpty(head=CliConfigurationFault(field_name="k", detail="second"))),
    )
    assert isinstance(ap_ne, Invalid)
    assert len(ap_ne.errors.to_tuple()) == 2

    # Reader + Writer + Monad laws on CompileM[int, int, SwitcherooDomainError]
    ask_local = CompileM[int, int, SwitcherooDomainError].ask().local(lambda e: e + 5)
    assert ask_local.run(env).outcome == Ok(env + 5)
    assert CompileM[int, int, SwitcherooDomainError].asks(lambda e: e * 3).run(env).outcome == Ok(env * 3)

    tell_seq = (
      CompileM[int, None, SwitcherooDomainError]
      .tell(log_a)
      .and_then(lambda _u: CompileM[int, None, SwitcherooDomainError].tell(log_b))
    )
    tell_combined = CompileM[int, None, SwitcherooDomainError].tell(
      DiagnosticLog(
        diagnostics=log_a.diagnostics + log_b.diagnostics,
        trace_events=log_a.trace_events + log_b.trace_events,
        required_imports=log_a.required_imports + log_b.required_imports,
        runtime_trace=log_b.runtime_trace if log_b.runtime_trace is not None else log_a.runtime_trace,
      )
    )
    assert tell_seq.run(env) == tell_combined.run(env)

    failing: CompileM[int, int, SwitcherooDomainError] = CompileM.fail(err_sample, log=log_a)
    assert failing.and_then(CompileM.pure).run(env) == failing.run(env)

  (settings(max_examples=25, deadline=None))(
    (
      given(
        items=st.lists(st.integers(min_value=-15, max_value=15), max_size=6),
        err_sample=switcheroo_domain_errors(),
        log_a=diagnostic_logs(),
        log_b=diagnostic_logs(),
        env=st.integers(-10, 10),
      )
    )(_impl)
  )()
