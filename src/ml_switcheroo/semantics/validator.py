"""Validation models and applicative multi-error catalog validation."""

import typing

from ml_switcheroo_ir import Invalid, Semigroup, Valid, Validation
from ml_switcheroo_ir.typeclasses import traverse_validation
from pydantic import JsonValue, ValidationError

from ml_switcheroo.core.dsl import OperationDef
from ml_switcheroo.enums import OdlSpecValue

VALIDATION_ERRORS_SEMIGROUP: Semigroup[tuple[str, ...]] = Semigroup(combine=lambda lhs, rhs: lhs + rhs)


def _with_default_operation_fields(
  abstract_id: str,
  new_data: typing.Mapping[str, OdlSpecValue],
) -> dict[str, OdlSpecValue]:
  """Populate required default keys on `new_data` prior to `OperationDef` validation.

  Args:
      abstract_id: Canonical abstract operation identifier.
      new_data: Raw operation definition dictionary.

  Returns:
      Copied dictionary with missing default fields populated.
  """
  details_to_validate = dict(new_data)
  if "operation" not in details_to_validate:
    details_to_validate["operation"] = abstract_id
  if "variants" not in details_to_validate:
    details_to_validate["variants"] = {}
  if "description" not in details_to_validate:
    details_to_validate["description"] = f"Definition for {abstract_id}"
  if "std_args" not in details_to_validate:
    details_to_validate["std_args"] = []
  return details_to_validate


class SemanticsValidator:
  """Schema validation for Operation definitions."""

  @staticmethod
  def validate_operation_schema(
    abstract_id: str,
    new_data: typing.Mapping[str, OdlSpecValue],
  ) -> Validation[tuple[str, ...], OperationDef]:
    """Validate `new_data` into `Valid(OperationDef)` or `Invalid(tuple_of_errors)`.

    Args:
        abstract_id: Canonical abstract operation identifier.
        new_data: Raw operation definition mapping.

    Returns:
        `Valid(OperationDef)` on valid schema, or `Invalid` tuple of error strings.
    """
    details_to_validate = _with_default_operation_fields(abstract_id, new_data)
    try:
      return Valid(OperationDef.model_validate(details_to_validate))
    except ValidationError as exc:
      return Invalid((f"Invalid definition for '{abstract_id}': {exc}",))

  @staticmethod
  def validate_catalog(
    catalog: typing.Mapping[str, typing.Mapping[str, OdlSpecValue]],
  ) -> Validation[tuple[str, ...], dict[str, OperationDef]]:
    """Accumulate all invalid operation schemas across `catalog` in a single `Validation` pass.

    Args:
        catalog: Mapping of `abstract_id` to raw operation definition dictionaries.

    Returns:
        `Valid(dict_of_operations)` if every entry is valid, or `Invalid(all_errors)` otherwise.
    """

    def _check_entry(
      entry: tuple[str, typing.Mapping[str, OdlSpecValue]],
    ) -> Validation[tuple[str, ...], tuple[str, OperationDef]]:
      """Validate a single `(abstract_id, spec)` pair.

      Args:
          entry: Tuple of `(abstract_id, raw_spec)`.

      Returns:
          `Validation` carrying `(abstract_id, OperationDef)` or error tuple.
      """
      op_id, spec = entry
      outcome = SemanticsValidator.validate_operation_schema(op_id, spec)
      if isinstance(outcome, Valid):
        return Valid((op_id, outcome.value))
      return Invalid(outcome.errors)

    traversed = traverse_validation(VALIDATION_ERRORS_SEMIGROUP, catalog.items(), _check_entry)
    if isinstance(traversed, Valid):
      return Valid(dict(traversed.value))
    return Invalid(traversed.errors)

  @staticmethod
  def validate_model(
    abstract_id: str,
    new_data: typing.Mapping[str, OdlSpecValue],
  ) -> OperationDef | None:
    """Validate ``new_data`` and return a typed ``OperationDef`` model or ``None`` on failure.

    Args:
        abstract_id: Canonical abstract operation identifier.
        new_data: Raw operation definition dictionary to validate.

    Returns:
        Validated ``OperationDef`` instance if valid, else ``None``.
    """
    outcome = SemanticsValidator.validate_operation_schema(abstract_id, new_data)
    if isinstance(outcome, Valid):
      return outcome.value
    print(f"❌ Cannot update {outcome.errors[0]}")
    return None

  @staticmethod
  def validate_and_dump(abstract_id: str, new_data: typing.Mapping[str, OdlSpecValue]) -> dict[str, JsonValue] | None:
    """Validate against the OperationDef model and return dumped data or None on failure.

    Args:
        abstract_id: Canonical abstract operation identifier.
        new_data: Raw operation definition dictionary to validate.

    Returns:
        Validated and serialized dictionary if valid, else None.
    """
    validated = SemanticsValidator.validate_model(abstract_id, new_data)
    if validated is None:
      return None
    res: dict[str, JsonValue] = validated.model_dump(by_alias=True, exclude_unset=True)
    return res
