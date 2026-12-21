"""Strict type stubs for `ml_ecosystem_snapshots.grounding.compiler` (v0.0.10)."""

import typing

from ml_ecosystem_snapshots.grounding.engine import GroundingEngineInput
from ml_ecosystem_snapshots.grounding.models import GroundingReport, IrCheckResult
from ml_ecosystem_snapshots.models import JsonValue
from ml_ecosystem_snapshots.proofs import EnvelopeAndHydratedPhase, ProvenSnapshot

def extract_mlir_operands_and_attrs(
  inst: dict[str, JsonValue],
) -> tuple[list[str | dict[str, JsonValue]], list[str]]:
  """Extract expected SSA operands and attribute names from an operation record.

  Args:
      inst: Operation dictionary from a dialect snapshot.

  Returns:
      Tuple of `(operands_list, attribute_names_list)`.
  """

def extract_tensor_rank(type_str: str) -> int | None:
  """Extract the rank of an MLIR tensor type string such as `'tensor<128x64xf32>'`.

  Args:
      type_str: MLIR tensor type string.

  Returns:
      Integer tensor rank, or `None` if not a ranked tensor string.
  """

def infer_implicit_mlir_traits(target_op: str, base_traits: list[str]) -> list[str]:
  """Augment operation traits with implicit elementwise/type traits for core ops.

  Args:
      target_op: Qualified operation name.
      base_traits: Explicit trait list from the operation record.

  Returns:
      Augmented list of trait strings.
  """

def validate_mlir_structured_attributes(
  structured_attributes: typing.Mapping[str, JsonValue],
  operand_types: list[str] | None = ...,
  result_types: list[str] | None = ...,
) -> list[str]:
  """Validate structured MLIR / StableHLO attributes.

  Args:
      structured_attributes: Dictionary of attribute names to structured values.
      operand_types: Optional list of SSA operand type strings.
      result_types: Optional list of SSA result type strings.

  Returns:
      List of validation error messages.
  """

def verify_mlir_op(
  op_name: str,
  snap: ProvenSnapshot[EnvelopeAndHydratedPhase] | typing.Mapping[str, JsonValue],
  operands_count: int | None = ...,
  attributes: list[str] | None = ...,
  operand_types: list[str] | None = ...,
  result_types: list[str] | None = ...,
  structured_attributes: typing.Mapping[str, JsonValue] | None = ...,
  regions: typing.Mapping[str, JsonValue] | None = ...,
) -> IrCheckResult:
  """Verify an MLIR or StableHLO operation against a `ProvenSnapshot` or dialect snapshot dictionary.

  Args:
      op_name: Qualified operation name.
      snap: Resolved `ProvenSnapshot[EnvelopeAndHydratedPhase]` or dialect snapshot dictionary.
      operands_count: Optional expected number of SSA operands.
      attributes: Optional list of attribute names to verify.
      operand_types: Optional list of SSA operand type strings.
      result_types: Optional list of SSA result type strings.
      structured_attributes: Optional dictionary of structured attribute values.
      regions: Optional dictionary of region definitions.

  Returns:
      Structured `IrCheckResult` report.
  """

def validate_stablehlo_op(
  op_name: str,
  operand_types: list[str],
  attributes: typing.Mapping[str, JsonValue],
  engine: GroundingEngineInput = ...,
  result_types: list[str] | None = ...,
  regions: typing.Mapping[str, JsonValue] | None = ...,
) -> GroundingReport:
  """Verify a StableHLO operation against the official StableHLO specification.

  Args:
      op_name: Operation name (e.g., `'stablehlo.dot_general'`, `'dot_general'`).
      operand_types: Types of SSA input operands.
      attributes: Dictionary of operation attributes.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.
      result_types: Optional list of SSA result type strings.
      regions: Optional dictionary of regions.

  Returns:
      `GroundingReport` containing diagnostic results and grounding status.
  """

def validate_mlir_op(
  dialect: str,
  op_name: str,
  operand_count: int,
  attributes: typing.Mapping[str, JsonValue],
  engine: GroundingEngineInput = ...,
  operand_types: list[str] | None = ...,
  result_types: list[str] | None = ...,
) -> GroundingReport:
  """Verify an MLIR operation against core MLIR TableGen definitions.

  Args:
      dialect: MLIR dialect name.
      op_name: Operation name or mnemonic.
      operand_count: Number of SSA value operands passed to the operation.
      attributes: Dictionary of buildable MLIR attributes.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.
      operand_types: Optional list of SSA operand type strings.
      result_types: Optional list of SSA result type strings.

  Returns:
      `GroundingReport` containing diagnostic results and grounding status.
  """

def validate_onnx_op(
  op_name: str,
  inputs_count: int | None = ...,
  attributes: list[str] | None = ...,
  engine: GroundingEngineInput = ...,
) -> GroundingReport:
  """Verify an ONNX operator specification against the standard schema.

  Args:
      op_name: ONNX operator name.
      inputs_count: Optional number of passed inputs.
      attributes: Optional list of attributes.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `GroundingReport` containing diagnostic results.
  """

def validate_wgsl_op(
  op_name: str,
  operands_count: int | None = ...,
  attributes: list[str] | None = ...,
  engine: GroundingEngineInput = ...,
) -> GroundingReport:
  """Verify a WebGPU WGSL builtin function or memory barrier against ground truth.

  Args:
      op_name: WGSL operation name.
      operands_count: Optional number of passed arguments.
      attributes: Optional list of operation attributes.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `GroundingReport` containing diagnostic results.
  """

def validate_metal_op(
  op_name: str,
  address_space: str | None = ...,
  inputs_count: int | None = ...,
  attributes: list[str] | None = ...,
  engine: GroundingEngineInput = ...,
) -> GroundingReport:
  """Verify an Apple Metal Shading Language compute builtin against specifications.

  Args:
      op_name: Metal builtin name.
      address_space: Optional expected address space.
      inputs_count: Optional number of passed arguments.
      attributes: Optional list of attributes.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `GroundingReport` containing diagnostic results.
  """

def validate_wasm_op(
  mnemonic: str,
  operands_count: int | None = ...,
  attributes: list[str] | None = ...,
  engine: GroundingEngineInput = ...,
) -> GroundingReport:
  """Verify a W3C WebAssembly SIMD opcode mnemonic against standard specifications.

  Args:
      mnemonic: WASM opcode mnemonic.
      operands_count: Optional number of passed operands.
      attributes: Optional list of attributes.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `GroundingReport` containing diagnostic results.
  """

def validate_webgl_op(
  op_name: str,
  inputs_count: int | None = ...,
  attributes: list[str] | None = ...,
  engine: GroundingEngineInput = ...,
) -> GroundingReport:
  """Verify a WebGL 2.0 / GLSL ES 3.00 shader builtin against standard specifications.

  Args:
      op_name: GLSL builtin function name.
      inputs_count: Optional number of passed arguments.
      attributes: Optional list of attributes.
      engine: Optional `GroundingEngine` or `ProvenSnapshot[EnvelopeAndHydratedPhase]`.

  Returns:
      `GroundingReport` containing diagnostic results.
  """

__all__ = [
  "extract_mlir_operands_and_attrs",
  "extract_tensor_rank",
  "infer_implicit_mlir_traits",
  "validate_metal_op",
  "validate_mlir_op",
  "validate_mlir_structured_attributes",
  "validate_onnx_op",
  "validate_stablehlo_op",
  "validate_wasm_op",
  "validate_webgl_op",
  "validate_wgsl_op",
  "verify_mlir_op",
]
