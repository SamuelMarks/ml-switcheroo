"""Semantic Bisector: Automated Spec Repair.

This module implements a feedback loop ("Bisector") that attempts to fix failing
verification tests by incrementally relaxing the constraints in the ODL specifications.
It closes the loop between Testing and Definition.

Capabilities:

1.  **Tolerance Relaxation**: If a test fails on numeric comparison, the bisector
    retries with looser `rtol`/`atol` values.
2.  **Suggestion Generation**: Returns a mutated OperationDef dict that passes tests,
    which can be used to patch the Knowledge Base.
"""

import copy
import dataclasses
import logging
import typing

from ml_switcheroo.enums import OdlSpecValue
from ml_switcheroo.exceptions import VerificationExecutionError
from ml_switcheroo.testing.runner import EquivalenceRunner


@dataclasses.dataclass(frozen=True, slots=True)
class ParamConstraintRecord:
  """Immutable fuzzer constraint specification extracted for a single parameter.

  Attributes:
      entries: Immutable tuple of ``(constraint_key, OdlSpecValue)`` pairs.
  """

  entries: tuple[tuple[str, OdlSpecValue], ...]

  def to_fuzzer_dict(self) -> dict[str, OdlSpecValue]:
    """Project this record into a fuzzer constraint mapping.

    Returns:
        Dictionary mapping constraint keys to ``OdlSpecValue`` values.
    """
    return dict(self.entries)


@dataclasses.dataclass(frozen=True, slots=True)
class UnpackedBisectorSpec:
  """Immutable unpacked operation verification specification for ``SemanticsBisector``.

  Attributes:
      variants: Mapping of framework variant keys to ``OdlSpecValue`` specs.
      params: Ordered tuple of parameter names.
      hints: Mapping of parameter names to type-hint strings.
      constraints: Mapping of parameter names to ``ParamConstraintRecord`` entries.
      output_shape_calc: Optional output shape calculation expression.
  """

  variants: dict[str, OdlSpecValue]
  params: tuple[str, ...]
  hints: dict[str, str]
  constraints: dict[str, ParamConstraintRecord]
  output_shape_calc: str | None


class SemanticsBisector:
  """Automated tool to find working constraints for an operation.

  Iterates through progressively relaxed constraints (e.g., tolerances) to find
  a configuration where the operation passes verification across frameworks.
  """

  def __init__(self, runner: EquivalenceRunner | None) -> None:
    """Initialize the bisector.

    Args:
        runner: The initialized EquivalenceRunner to execute verification.

    """
    self.runner = runner
    self.logger = logging.getLogger(__name__)

  def _verify_relaxation_step(
    self,
    runner: EquivalenceRunner,
    op_name: str,
    spec: UnpackedBisectorSpec,
    rtol: float,
    atol: float,
  ) -> bool:
    """Execute a single tolerance relaxation verification step.

    Args:
        runner: Active ``EquivalenceRunner`` instance.
        op_name: Name of the operation being verified.
        spec: Frozen ``UnpackedBisectorSpec`` record.
        rtol: Candidate relative tolerance.
        atol: Candidate absolute tolerance.

    Returns:
        ``True`` if verification succeeded at ``(rtol, atol)``, otherwise ``False``.
    """
    fuzzer_constraints = {k: rec.to_fuzzer_dict() for k, rec in spec.constraints.items()}
    try:
      success, _ = runner.verify(
        spec.variants,
        list(spec.params),
        hints=spec.hints,
        constraints=fuzzer_constraints,
        shape_calc=spec.output_shape_calc,
        rtol=rtol,
        atol=atol,
      )
      return bool(success)
    except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, VerificationExecutionError) as exc:
      self.logger.debug("Bisector relaxation step (%s, %s) failed for %s: %s", rtol, atol, op_name, exc)
      return False

  def propose_fix(self, op_name: str, op_def: typing.Mapping[str, OdlSpecValue]) -> dict[str, OdlSpecValue] | None:
    """Attempt to satisfy verification by mutating verification parameters.

    Strategies:
    1. Increase tolerances (1e-3 -> 1e-2 -> 1e-1).

    Args:
        op_name: Name of the operation.
        op_def: The definition dictionary from SemanticsManager.

    Returns:
        Dict: A patched version of op_def if a fix was found, else None.

    Raises:
        VerificationExecutionError: If ``self.runner`` is ``None``.
    """
    relaxation_steps = [
      (1e-3, 1e-4),
      (1e-3, 1e-3),
      (1e-2, 1e-3),
      (0.05, 0.05),
      (0.1, 0.1),
    ]

    raw_vars = op_def.get("variants", {})
    variants: dict[str, OdlSpecValue] = dict(raw_vars) if isinstance(raw_vars, dict) else {}
    raw_std_args = op_def.get("std_args", [])
    std_args_raw = raw_std_args if isinstance(raw_std_args, list) else []
    raw_shape_calc = op_def.get("output_shape_calc")
    output_shape_calc = str(raw_shape_calc) if isinstance(raw_shape_calc, str) else None

    params: list[str] = []
    hints: dict[str, str] = {}
    constraints: dict[str, ParamConstraintRecord] = {}

    for arg in std_args_raw:
      if isinstance(arg, dict):
        name = str(arg.get("name", "unknown"))
        params.append(name)
        if "type" in arg:
          hints[name] = str(arg["type"])
        cons_entries: list[tuple[str, OdlSpecValue]] = [
          (k, arg[k]) for k in ("min", "max", "options", "rank", "dtype", "shape_spec") if k in arg and arg[k] is not None
        ]
        if cons_entries:
          constraints[name] = ParamConstraintRecord(entries=tuple(cons_entries))

      elif isinstance(arg, (list, tuple)) and len(arg) >= 1:
        name = str(arg[0])
        params.append(name)
        if len(arg) > 1:
          hints[name] = str(arg[1])

      elif isinstance(arg, str):
        params.append(arg)

    if self.runner is None:
      raise VerificationExecutionError("SemanticsBisector requires an active EquivalenceRunner instance.")
    spec = UnpackedBisectorSpec(
      variants=variants,
      params=tuple(params),
      hints=hints,
      constraints=constraints,
      output_shape_calc=output_shape_calc,
    )
    for rtol, atol in relaxation_steps:
      if self._verify_relaxation_step(self.runner, op_name, spec, rtol, atol):
        orig_rtol = op_def.get("test_rtol", 1e-3)
        orig_atol = op_def.get("test_atol", 1e-4)

        if rtol != orig_rtol or atol != orig_atol:
          self.logger.info(f"Bisector found fix for {op_name}: rtol={rtol}, atol={atol}")
          patch: dict[str, OdlSpecValue] = copy.deepcopy(dict(op_def))
          patch["test_rtol"] = rtol
          patch["test_atol"] = atol
          return patch

        return None

    return None
