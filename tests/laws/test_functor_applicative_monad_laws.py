"""Property-based `Functor`, `Applicative` (`Validation`), and `Monad` (`Result`, `CompileM`) law tests."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st
from ml_switcheroo_ir import Err, Invalid, Monoid, Ok, Result, Valid, Validation
from ml_switcheroo_ir.typeclasses import (
  and_then,
  ap_validation,
  collect_unit_validations,
  map_result,
  map_validation,
  traverse_validation,
  tuple_monoid,
)

from ml_switcheroo.core.monad import CompileM, CompileStepResult, DiagnosticLog
from tests.laws.strategies import diagnostic_logs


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


@settings(max_examples=25, deadline=None)
@given(res=_int_results(), val=_int_validations(), cm=_compile_m_steps(), env=st.integers(-20, 20))
def test_functor_identity_and_composition_laws(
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


@settings(max_examples=25, deadline=None)
@given(
  x=st.integers(-50, 50),
  res=_int_results(),
  cm=_compile_m_steps(),
  log_f=diagnostic_logs(),
  log_g=diagnostic_logs(),
  failures=st.tuples(st.booleans(), st.booleans()),
  env=st.integers(-10, 10),
)
def test_monad_left_right_identity_and_associativity_laws(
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


@settings(max_examples=25, deadline=None)
@given(items=st.lists(st.integers(min_value=-20, max_value=20), max_size=8))
def test_validation_applicative_left_to_right_error_accumulation(items: list[int]) -> None:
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

  unit_checks: list[Validation[tuple[str, ...], None]] = [Invalid((f"neg:{v}",)) if v < 0 else Valid(None) for v in items]
  assert collect_unit_validations(monoid, unit_checks) == expected_errors

  ap_err: Validation[tuple[str, ...], int] = ap_validation(
    monoid.semigroup,
    Invalid(("first_err",)),
    Invalid(("second_err",)),
  )
  assert ap_err == Invalid(("first_err", "second_err"))
