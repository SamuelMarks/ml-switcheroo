"""Strict type stubs for `ml_ecosystem_snapshots.frameworks.nvidia_sass`."""

import typing
from enum import Enum

from ml_ecosystem_snapshots.frameworks._base import DomainSnapshotCollector
from ml_ecosystem_snapshots.models import IsaInstructionRecordModel, JsonValue
from ml_switcheroo_types.ghost import (
  GhostRef,
  SassBitfieldSlice,
  SassEncodingFormSpec,
  SassEncodingSliceKind,
  SassPipeClass,
  SemanticTier,
  SmArchProfileSpec,
)

ALL_SM_ARCHITECTURES: list[str]
CACHE_MODIFIERS: set[str]
DATA_WIDTH_MODIFIERS: set[str]
DEFAULT_SASS_CONTROL_CODE_SCHEMA: dict[str, JsonValue]
DOMAIN_COLLECTOR: DomainSnapshotCollector
ROUNDING_MODIFIERS: set[str]
SASS_ENCODING_FORMS: dict[str, SassEncodingFormSpec]
SM_ARCH_PROFILES: dict[str, SmArchProfileSpec]
VALID_SASS_SPECIAL_REGISTERS: frozenset[str]

class SASSInstructionFamily(str, Enum):
  """Instruction families in NVIDIA SASS architecture."""

  ARITHMETIC = "arithmetic"
  MEMORY = "memory"
  TENSOR = "tensor"
  CONTROL = "control"
  BARRIER = "barrier"
  SPECIAL = "special"

class SASSModifier(str, Enum):
  """Structured enum of standard NVIDIA SASS instruction modifiers."""

  SAT = ".SAT"
  RN = ".RN"
  RZ = ".RZ"
  RM = ".RM"
  RP = ".RP"
  FTZ = ".FTZ"
  STRONG = ".STRONG"
  CG = ".CG"
  CS = ".CS"
  LU = ".LU"
  CV = ".CV"

def get_sass_encoding_forms(sm_arch: str | None = ...) -> tuple[SassEncodingFormSpec, ...]:
  """Retrieve 128-bit NVIDIA SASS encoding form layouts, optionally filtered by SM target.

  Args:
      sm_arch: Optional target SM architecture string.

  Returns:
      Tuple of `SassEncodingFormSpec` records.
  """

def get_sm_arch_profile(sm_arch: str) -> SmArchProfileSpec | None:
  """Resolve an NVIDIA SM target string to its microarchitecture profile.

  Args:
      sm_arch: Target SM architecture string.

  Returns:
      Matching `SmArchProfileSpec` or `None`.
  """

def resolve_sm_arch_profile(sm_arch: str) -> SmArchProfileSpec | None:
  """Resolve an NVIDIA SM target string to its microarchitecture profile.

  Args:
      sm_arch: Target SM architecture string.

  Returns:
      Matching `SmArchProfileSpec` or `None`.
  """

def get_sass_instruction_family(mnemonic: str) -> str:
  """Determine the SASS instruction family based on mnemonic pattern.

  Args:
      mnemonic: Instruction mnemonic string.

  Returns:
      Canonical instruction family identifier.
  """

def get_sass_latency_range(family: str, sm_arch: str | None = ...) -> tuple[int, int]:
  """Retrieve legal cycle latency bounds for an instruction family on target architecture.

  Args:
      family: Instruction family identifier.
      sm_arch: Optional target SM architecture string.

  Returns:
      Inclusive `(min_cycles, max_cycles)` latency bounds.
  """

def validate_sass_register(operand: str, role: str = ..., sm_arch: str | None = ...) -> list[str]:
  """Validate a single SASS register specification against hardware alignment and indexing rules.

  Args:
      operand: Raw register operand token.
      role: Operand role (`'dst'` or `'src'`).
      sm_arch: Optional target SM architecture string.

  Returns:
      List of diagnostic violation messages.
  """

def validate_sass_operand_directionality(operands: list[str], mnemonic: str) -> list[str]:
  """Validate operand directionality for write-slot and constant-bank constraints.

  Args:
      operands: Ordered list of raw operand tokens.
      mnemonic: Instruction mnemonic string.

  Returns:
      List of diagnostic violation messages.
  """

def validate_sass_modifiers(mnemonic: str, modifiers: list[str]) -> list[str]:
  """Validate instruction modifier combinations for illegal conflicts.

  Args:
      mnemonic: Instruction mnemonic string.
      modifiers: List of dot-prefixed instruction modifiers.

  Returns:
      List of diagnostic violation messages.
  """

def validate_sass_control_code(
  mnemonic: str,
  control_codes: typing.Mapping[str, JsonValue],
  sm_arch: str | None = ...,
) -> list[str]:
  """Validate scoreboard and stall control code attributes.

  Args:
      mnemonic: Instruction mnemonic string.
      control_codes: Control-code dictionary mapping field names to values.
      sm_arch: Optional target SM architecture string.

  Returns:
      List of diagnostic violation messages.
  """

def parse_sass_modifiers(modifiers: list[str]) -> list[str]:
  """Parse and normalize instruction modifiers.

  Args:
      modifiers: Raw modifier tokens.

  Returns:
      Normalized dot-prefixed modifier strings.
  """

def tokenize_sass_line(line: str) -> tuple[str | None, str, list[str], list[str]]:
  """Tokenize a SASS assembly line into predicate, base mnemonic, modifiers, and operands.

  Args:
      line: Raw SASS assembly instruction line.

  Returns:
      Tuple `(predicate, mnemonic, modifiers, operands)`.
  """

def resolve_sm_architectures(arch_spec: str | typing.Sequence[str] | JsonValue) -> list[str]:
  """Resolve an SM architecture specification into discrete targeted SM architectures.

  Args:
      arch_spec: Raw SM architecture range, string, or list.

  Returns:
      Ordered list of normalized `sm_*` architecture tags.
  """

def normalize_sass_operand_type(raw_op: str) -> str:
  """Normalize raw operand names into canonical SASS operand categories.

  Args:
      raw_op: Raw operand descriptor token.

  Returns:
      Canonical operand category string.
  """

def build_structured_sass_operands(operands: list[str], mnemonic: str) -> list[dict[str, JsonValue]]:
  """Build structured operand records detailing roles, register classes, and immediate constraints.

  Args:
      operands: Ordered list of operand type tokens.
      mnemonic: Instruction mnemonic string.

  Returns:
      List of structured operand dictionary records.
  """

def get_canonical_fallback_sass() -> list[IsaInstructionRecordModel]:
  """Generate canonical baseline SASS instructions.

  Returns:
      List of `IsaInstructionRecordModel` baseline schemas.
  """

def load_exhaustive_sass() -> list[IsaInstructionRecordModel]:
  """Load exhaustive NVIDIA SASS instruction records.

  Returns:
      List of `IsaInstructionRecordModel` exhaustive schemas.
  """

def collect_api(category: SemanticTier, include_nonpublic: bool = ...) -> list[GhostRef]:
  """Collect NVIDIA SASS `GhostIsaRef` signatures.

  Args:
      category: Target semantic tier (`SemanticTier`).
      include_nonpublic: Whether to include internal/private instructions.

  Returns:
      List of `GhostRef` hardware instruction records.
  """

def collect_domain(include_nonpublic: bool = ...) -> list[GhostRef]:
  """Collect NVIDIA SASS hardware instruction schemas.

  Args:
      include_nonpublic: Whether to include internal/private instructions.

  Returns:
      List of `GhostRef` domain instruction schemas.
  """

__all__ = [
  "ALL_SM_ARCHITECTURES",
  "CACHE_MODIFIERS",
  "DATA_WIDTH_MODIFIERS",
  "DEFAULT_SASS_CONTROL_CODE_SCHEMA",
  "DOMAIN_COLLECTOR",
  "ROUNDING_MODIFIERS",
  "SASS_ENCODING_FORMS",
  "SM_ARCH_PROFILES",
  "VALID_SASS_SPECIAL_REGISTERS",
  "SASSInstructionFamily",
  "SASSModifier",
  "SassBitfieldSlice",
  "SassEncodingFormSpec",
  "SassEncodingSliceKind",
  "SassPipeClass",
  "SmArchProfileSpec",
  "build_structured_sass_operands",
  "collect_api",
  "collect_domain",
  "get_canonical_fallback_sass",
  "get_sass_encoding_forms",
  "get_sass_instruction_family",
  "get_sass_latency_range",
  "get_sm_arch_profile",
  "load_exhaustive_sass",
  "normalize_sass_operand_type",
  "parse_sass_modifiers",
  "resolve_sm_arch_profile",
  "resolve_sm_architectures",
  "tokenize_sass_line",
  "validate_sass_control_code",
  "validate_sass_modifiers",
  "validate_sass_operand_directionality",
  "validate_sass_register",
]
