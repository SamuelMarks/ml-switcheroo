"""Strict type stubs for `ml_ecosystem_snapshots.grounding.hardware` (v0.0.12+)."""

import typing

import pydantic
from ml_ecosystem_snapshots.grounding.engine import GroundingEngine
from ml_ecosystem_snapshots.grounding.models import GroundingReport, IsaCheckResult
from ml_ecosystem_snapshots.models import JsonValue

class SassControlCodeSpec(pydantic.BaseModel):
  """Typed specification for NVIDIA SASS instruction scoreboard control codes.

  Attributes:
      stall_count: Scoreboard stall cycle count.
      yield_flag: Warp yield hint flag.
      write_barrier: Optional write barrier scoreboard index.
      read_barrier: Optional read barrier scoreboard index.
      wait_barrier_mask: Bitmask or string mask of waited barriers.
  """

  model_config: typing.ClassVar[pydantic.ConfigDict]
  stall_count: int = ...
  yield_flag: bool = ...
  write_barrier: int | None = ...
  read_barrier: int | None = ...
  wait_barrier_mask: int | str = ...

def verify_sass_instruction(
  mnemonic: str,
  snap: typing.Mapping[str, JsonValue],
  operands: list[str] | None = ...,
  modifiers: list[str] | None = ...,
  sm_arch: str | None = ...,
  control_codes: typing.Mapping[str, JsonValue] | None = ...,
) -> IsaCheckResult:
  """Validate whether an NVIDIA SASS assembly instruction is valid and supported.

  Args:
      mnemonic: Instruction mnemonic (e.g. `'FADD'`, `'WGMMA'`).
      snap: Categorized NVIDIA SASS snapshot dictionary.
      operands: Optional list of operand strings.
      modifiers: Optional list of instruction modifiers.
      sm_arch: Optional target SM architecture.
      control_codes: Optional control code dictionary.

  Returns:
      `IsaCheckResult` validation report model.
  """

def verify_rdna_instruction(
  mnemonic: str,
  snap: typing.Mapping[str, JsonValue],
  operands: list[str] | None = ...,
  encoding: str | None = ...,
  gfx_arch: str | None = ...,
  modifiers: list[str] | None = ...,
  wave_size: int | None = ...,
) -> IsaCheckResult:
  """Validate whether an AMD RDNA assembly instruction is valid and supported.

  Args:
      mnemonic: Instruction mnemonic (e.g. `'v_add_f32'`, `'s_load_dword'`).
      snap: Categorized AMD RDNA snapshot dictionary.
      operands: Optional list of operand type strings.
      encoding: Optional instruction encoding format.
      gfx_arch: Optional target GFX architecture.
      modifiers: Optional list of modifiers.
      wave_size: Optional wavefront execution size (`32` or `64`).

  Returns:
      `IsaCheckResult` validation report model.
  """

def verify_ptx_instruction(
  mnemonic: str,
  types: list[str] | None = ...,
  operands: list[str] | None = ...,
  state_space: str | None = ...,
  scope: str | None = ...,
  vector_width: str | None = ...,
  sm_arch: str | None = ...,
) -> IsaCheckResult:
  """Validate whether an NVIDIA PTX assembly instruction is valid on target SM architecture.

  Args:
      mnemonic: PTX instruction mnemonic.
      types: Optional list of PTX type qualifiers.
      operands: Optional list of register/immediate operand strings.
      state_space: Optional memory state space qualifier.
      scope: Optional memory scope qualifier.
      vector_width: Optional vector width qualifier.
      sm_arch: Optional target SM architecture.

  Returns:
      `IsaCheckResult` validation report model.
  """

def validate_sass_instruction(
  mnemonic: str,
  architecture: str,
  operands: list[str],
  modifiers: list[str] | None = ...,
  engine: GroundingEngine | None = ...,
  control_codes: SassControlCodeSpec | typing.Mapping[str, int | bool | str] | None = ...,
) -> GroundingReport:
  """Verify an NVIDIA SASS instruction against the ground-truth offline ISA catalog.

  Args:
      mnemonic: Instruction mnemonic (e.g., `'FFMA'`, `'HMMA'`, `'WGMMA'`, `'LDG'`).
      architecture: Target SM architecture (e.g., `'sm_70'`, `'sm_80'`, `'sm_90'`, `'sm_100'`).
      operands: List of operand expressions.
      modifiers: Optional instruction modifier flags.
      engine: Optional `GroundingEngine` instance.
      control_codes: Optional control code specification.

  Returns:
      `GroundingReport` containing diagnostic results and grounding status.
  """

def validate_rdna_instruction(
  mnemonic: str,
  gfx_arch: str,
  operands: list[str],
  modifiers: list[str] | None = ...,
  engine: GroundingEngine | None = ...,
  encoding: str | None = ...,
  wave_size: int | None = ...,
) -> GroundingReport:
  """Verify an AMD RDNA / CDNA instruction against the ground-truth offline ISA catalog.

  Args:
      mnemonic: Instruction mnemonic (e.g., `'V_ADD_F32'`, `'V_DUAL_FMAC_F32'`).
      gfx_arch: Target GFX generation (e.g., `'GFX9'`, `'GFX10'`, `'GFX11'`, `'GFX12'`).
      operands: List of operand expressions.
      modifiers: Optional modifier flags.
      engine: Optional `GroundingEngine` instance.
      encoding: Optional instruction encoding format.
      wave_size: Optional wavefront execution size (`32` or `64`).

  Returns:
      `GroundingReport` containing diagnostic results and grounding status.
  """

def validate_ptx_instruction(
  mnemonic: str,
  sm_arch: str | None = ...,
  types: list[str] | None = ...,
  operands: list[str] | None = ...,
  state_space: str | None = ...,
  scope: str | None = ...,
  vector_width: str | None = ...,
  engine: GroundingEngine | None = ...,
) -> GroundingReport:
  """Verify an NVIDIA PTX instruction against the ground-truth offline ISA catalog.

  Args:
      mnemonic: PTX instruction mnemonic.
      sm_arch: Optional target SM architecture.
      types: Optional list of PTX type qualifiers.
      operands: Optional list of register/memory operands.
      state_space: Optional memory state space.
      scope: Optional memory visibility scope.
      vector_width: Optional vector width.
      engine: Optional `GroundingEngine` instance.

  Returns:
      `GroundingReport` containing diagnostic results and grounding status.
  """

__all__ = [
  "SassControlCodeSpec",
  "validate_ptx_instruction",
  "validate_rdna_instruction",
  "validate_sass_instruction",
  "verify_ptx_instruction",
  "verify_rdna_instruction",
  "verify_sass_instruction",
]
