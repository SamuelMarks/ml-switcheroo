"""Strict type stubs for `ml_ecosystem_snapshots.grounding.python_fw` (v0.0.10)."""

import typing

import pydantic
import typing_extensions
from ml_ecosystem_snapshots.grounding.engine import GroundingEngineInput
from ml_ecosystem_snapshots.grounding.models import GroundingReport, HallucinationCheckResult
from ml_ecosystem_snapshots.models import JsonValue
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot

CallOptionValue: typing_extensions.TypeAlias = (
  typing.Sequence[str]
  | typing.Mapping[str, str]
  | typing.Sequence[int | str]
  | typing.Mapping[str, int | str]
  | typing.Sequence[typing.Sequence[int | str]]
  | typing.Mapping[str, typing.Sequence[int | str]]
  | bool
  | None
)

PythonCallOptionValue: typing_extensions.TypeAlias = (
  list[str]
  | dict[str, str]
  | list[int | str]
  | dict[str, int | str]
  | list[typing.Sequence[int | str]]
  | dict[str, typing.Sequence[int | str]]
  | None
)

class PythonCallValidationOptions(pydantic.BaseModel):
  """Optional tensor dtype, rank, and shape constraints for `validate_python_call`.

  Attributes:
      arg_dtypes: Optional list or dict of positional argument dtype strings.
      kwarg_dtypes: Optional dict of keyword argument dtype strings.
      arg_ranks: Optional list or dict of positional argument ranks.
      kwarg_ranks: Optional dict of keyword argument ranks.
      arg_shapes: Optional list of positional argument shape sequences.
      kwarg_shapes: Optional dict of keyword argument shape sequences.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  arg_dtypes: list[str] | dict[str, str] | None = ...
  kwarg_dtypes: dict[str, str] | None = ...
  arg_ranks: list[int | str] | dict[str, int | str] | None = ...
  kwarg_ranks: dict[str, int | str] | None = ...
  arg_shapes: list[typing.Sequence[int | str]] | None = ...
  kwarg_shapes: dict[str, typing.Sequence[int | str]] | None = ...

def validate_python_call(
  framework: str,
  api_path: str,
  args: typing.Sequence[JsonValue],
  kwargs: typing.Mapping[str, JsonValue],
  engine: GroundingEngineInput = ...,
  **options: PythonCallOptionValue,
) -> GroundingReport:
  """Verify a Python framework API call against the ground-truth offline snapshot.

  Args:
      framework: Framework name (e.g., `'torch'`, `'jax'`, `'numpy'`, `'tensorflow'`).
      api_path: Fully qualified API symbol path.
      args: Positional arguments provided to the call.
      kwargs: Keyword arguments provided to the call.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.
      **options: Optional keyword constraints (`arg_dtypes`, `kwarg_dtypes`, `arg_ranks`,
          `kwarg_ranks`, `arg_shapes`, `kwarg_shapes`).

  Returns:
      `GroundingReport` containing validation status, diagnostics, and suggested fixes.
  """

def verify_python_call(
  framework: str,
  api_path: str,
  sig: ProvenSnapshot[EnvelopeAndHydratedPhase] | typing.Mapping[str, JsonValue] | None,
  snapshot_source: str = ...,
  kwargs: list[str] | None = ...,
  args_count: int | None = ...,
  strict_kwargs: bool = ...,
  kwarg_values: typing.Mapping[str, JsonValue] | None = ...,
  **extra_constraints: CallOptionValue | str,
) -> HallucinationCheckResult:
  """Verify whether a Python API call uses valid parameters, arity, dtypes, ranks, and shapes.

  Args:
      framework: Target framework name.
      api_path: Canonical API path.
      sig: `ProvenSnapshot[EnvelopeAndHydratedPhase]`, resolved signature dict, or `None`.
      snapshot_source: Provenance label for the backing snapshot.
      kwargs: Optional list of keyword argument names passed by generated code.
      args_count: Optional number of positional arguments passed.
      strict_kwargs: If True, reject unrecognized kwargs even when `**kwargs` is present.
      kwarg_values: Optional mapping of passed keyword argument names to constant values.
      **extra_constraints: Optional inline constraint kwargs (`version`, `arg_dtypes`, etc.).

  Returns:
      Structured `HallucinationCheckResult` report.
  """

__all__ = [
  "PythonCallValidationOptions",
  "validate_python_call",
  "verify_python_call",
]
