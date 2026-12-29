"""NVIDIA SM Microarchitecture Profiles, Grounded SASS ISA Catalog, and Instruction Verification.

Defines deterministic, zero-IO hardware profiles for Ampere (`sm_80`), Ada (`sm_89`),
Hopper (`sm_90`), and Blackwell (`sm_100`), pipe-timing and scoreboard classifications,
canonical dot-separated `GhostIsaRef` instruction specifications, and strict hardware
legality verification returning `Result[SwitcherooDomainError, GroundingReport]`.
"""

from __future__ import annotations

import dataclasses
import re
import typing

from ml_ecosystem_snapshots.frameworks.nvidia_sass import (
  validate_sass_control_code,
  validate_sass_modifiers,
  validate_sass_operand_directionality,
  validate_sass_register,
)
from ml_ecosystem_snapshots.grounding.models import (
  DiagnosticSeverity,
  GroundingDiagnostic,
  GroundingReport,
)
from ml_ecosystem_snapshots.models import (
  ExtendedGhostParam,
  GhostIsaRef,
  IRParameterRole,
  JsonValue,
  OperandDirection,
  ParameterKind,
)
from ml_switcheroo_ir import Err, Ok, Result
from ml_switcheroo_types.ghost import SASS_ENCODING_FORMS as SASS_ENCODING_FORMS
from ml_switcheroo_types.ghost import IsaControlCodesSpec
from ml_switcheroo_types.ghost import SassBitfieldSlice as SassBitfieldSlice
from ml_switcheroo_types.ghost import SassEncodingFormSpec as SassEncodingFormSpec
from ml_switcheroo_types.ghost import SassPipeClass as SassPipeClass
from ml_switcheroo_types.ghost import SmArchProfileSpec as SmArchProfileSpec
from ml_switcheroo_types.ghost import get_sass_encoding_forms as get_sass_encoding_forms

from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

SmArchName: typing.TypeAlias = typing.Literal["sm_80", "sm_89", "sm_90", "sm_100"]

ALL_SUPPORTED_SM_ARCHS: tuple[str, ...] = ("sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100")
HOPPER_PLUS_ARCHS: tuple[str, ...] = ("sm_90", "sm_100")
BLACKWELL_PLUS_ARCHS: tuple[str, ...] = ("sm_100",)

_MEM_64_REG_RE = re.compile(r"^\[\s*R(\d+)\.64\b")
_IMM_OR_HEX_RE = re.compile(r"^-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")


SM_ARCH_PROFILES: dict[str, SmArchProfileSpec] = {
  "sm_80": SmArchProfileSpec(
    sm_arch="sm_80",
    ef_cuda_mach=80,
    elf_abiversion=7,
    headerflags_literal='@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM80 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM80)"',
    cbank0_stack_offset=0x28,
    cbank0_block_dim_offset=0x0,
    cbank0_param_base=0x160,
    max_gprs=255,
    max_ugprs=63,
    supports_wgmma=False,
    supports_tma=False,
    supports_utcmma_tmem=False,
  ),
  "sm_86": SmArchProfileSpec(
    sm_arch="sm_86",
    ef_cuda_mach=86,
    elf_abiversion=7,
    headerflags_literal='@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM86 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM86)"',
    cbank0_stack_offset=0x28,
    cbank0_block_dim_offset=0x0,
    cbank0_param_base=0x160,
    max_gprs=255,
    max_ugprs=63,
    supports_wgmma=False,
    supports_tma=False,
    supports_utcmma_tmem=False,
  ),
  "sm_89": SmArchProfileSpec(
    sm_arch="sm_89",
    ef_cuda_mach=89,
    elf_abiversion=7,
    headerflags_literal='@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM89 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM89)"',
    cbank0_stack_offset=0x28,
    cbank0_block_dim_offset=0x0,
    cbank0_param_base=0x160,
    max_gprs=255,
    max_ugprs=63,
    supports_wgmma=False,
    supports_tma=False,
    supports_utcmma_tmem=False,
  ),
  "sm_90": SmArchProfileSpec(
    sm_arch="sm_90",
    ef_cuda_mach=90,
    elf_abiversion=7,
    headerflags_literal='@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM90 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM90)"',
    cbank0_stack_offset=0x28,
    cbank0_block_dim_offset=0x0,
    cbank0_param_base=0x210,
    max_gprs=255,
    max_ugprs=63,
    supports_wgmma=True,
    supports_tma=True,
    supports_utcmma_tmem=False,
  ),
  "sm_100": SmArchProfileSpec(
    sm_arch="sm_100",
    ef_cuda_mach=100,
    elf_abiversion=7,
    headerflags_literal='@"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM100 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM100)"',
    cbank0_stack_offset=0x28,
    cbank0_block_dim_offset=0x0,
    cbank0_param_base=0x380,
    max_gprs=255,
    max_ugprs=63,
    supports_wgmma=False,
    supports_tma=True,
    supports_utcmma_tmem=True,
  ),
}


def get_sm_arch_profile(sm_arch: str) -> Result[SwitcherooDomainError, SmArchProfileSpec]:
  """Look up the `SmArchProfileSpec` for `sm_arch` (accepting `'sm_90a'`/`'sm_100a'` aliases).

  Args:
      sm_arch: Target SM architecture identifier.

  Returns:
      `Ok(SmArchProfileSpec)` if recognized, else `Err(IsaBinaryCodecFault)`.
  """
  norm = sm_arch.strip().lower().rstrip("a")
  profile = SM_ARCH_PROFILES.get(norm)
  if profile is not None:
    return Ok(profile)
  return Err(
    IsaBinaryCodecFault(
      dialect="nvidia_sass",
      sm_arch=sm_arch,
      stage="validation",
      mnemonic=None,
      detail=f"Unsupported NVIDIA SM architecture '{sm_arch}'. Supported: {', '.join(sorted(SM_ARCH_PROFILES))}.",
    )
  )


@dataclasses.dataclass(frozen=True, slots=True)
class SassInstructionSpecEntry:
  """Canonical SASS base-mnemonic specification driving validation, scheduling, and `GhostIsaRef` hydration.

  Attributes:
      mnemonic: Uppercase base SASS mnemonic without dot modifiers (e.g. `'LDG'`, `'FMNMX'`).
      pipe: Execution functional unit pipe classification.
      fixed_latency: Fixed execution latency in cycles (or minimum issue stall for variable-latency ops).
      issue_rate: Throughput instructions per clock per warp scheduler (`0.25`..`1.0`).
      min_operands: Minimum legal operand count.
      max_operands: Maximum legal operand count.
      allowed_modifiers: Allowed dot modifiers (`'.E'`, `'.64'`, `'.LT'`, `'.EX2'`, etc.).
      valid_archs: Tuple of supported SM architecture strings.
      uses_write_barrier: Whether destination completion requires an `SB0..SB5` write barrier.
      uses_read_barrier: Whether source consumption requires an `SB0..SB5` read barrier.
      has_dest_operand: Whether operand 0 is a written destination register/predicate.
  """

  mnemonic: str
  pipe: SassPipeClass
  fixed_latency: int
  issue_rate: float
  min_operands: int
  max_operands: int
  allowed_modifiers: tuple[str, ...]
  valid_archs: tuple[str, ...] = ALL_SUPPORTED_SM_ARCHS
  uses_write_barrier: bool = False
  uses_read_barrier: bool = False
  has_dest_operand: bool = True


_CMP_MODS: tuple[str, ...] = (
  ".LT",
  ".LE",
  ".EQ",
  ".NE",
  ".GT",
  ".GE",
  ".LTU",
  ".LEU",
  ".GTU",
  ".GEU",
  ".NUM",
  ".NAN",
  ".AND",
  ".OR",
  ".XOR",
  ".FTZ",
  ".U32",
  ".S32",
  ".EX",
)
_MEM_MODS: tuple[str, ...] = (
  ".E",
  ".U8",
  ".S8",
  ".U16",
  ".S16",
  ".32",
  ".64",
  ".128",
  ".STRONG",
  ".SYS",
  ".CTA",
  ".GPU",
  ".CONSTANT",
  ".EF",
  ".LU",
  ".CG",
  ".CS",
  ".CV",
  ".BYPASS",
  ".LTC128B",
)
_FP_MODS: tuple[str, ...] = (".FTZ", ".SAT", ".RN", ".RZ", ".RM", ".RP", ".F16", ".F32", ".BF16", ".F16x2", ".BF16x2")

CANONICAL_SASS_SPECS: dict[str, SassInstructionSpecEntry] = {
  entry.mnemonic: entry
  for entry in (
    # Floating-point & integer ALU
    SassInstructionSpecEntry("FADD", "FMA", 4, 1.0, 3, 3, _FP_MODS),
    SassInstructionSpecEntry("FMUL", "FMA", 4, 1.0, 3, 3, _FP_MODS),
    SassInstructionSpecEntry("FFMA", "FMA", 4, 1.0, 4, 4, _FP_MODS),
    SassInstructionSpecEntry("FMNMX", "FMA", 4, 1.0, 4, 4, _FP_MODS),
    SassInstructionSpecEntry("FSEL", "FMA", 4, 1.0, 4, 4, _FP_MODS),
    SassInstructionSpecEntry("FSETP", "FMA", 4, 1.0, 5, 6, _CMP_MODS),
    SassInstructionSpecEntry("ISETP", "ALU", 4, 1.0, 5, 6, _CMP_MODS),
    SassInstructionSpecEntry("IADD3", "ALU", 4, 1.0, 4, 6, (".X",)),
    SassInstructionSpecEntry("IMAD", "FMA", 4, 1.0, 4, 5, (".MOV", ".WIDE", ".HI", ".U32", ".S32", ".X")),
    SassInstructionSpecEntry("LEA", "ALU", 4, 1.0, 4, 6, (".HI", ".X", ".SX32")),
    SassInstructionSpecEntry("LOP3", "ALU", 4, 1.0, 6, 6, (".LUT", ".P")),
    SassInstructionSpecEntry("PLOP3", "ALU", 4, 1.0, 7, 7, (".LUT",)),
    SassInstructionSpecEntry("SHF", "ALU", 4, 1.0, 4, 4, (".L", ".R", ".W", ".U32", ".S32", ".U64", ".S64", ".HI")),
    SassInstructionSpecEntry("PRMT", "ALU", 4, 1.0, 4, 4, (".F4E", ".B4E", ".RC8", ".ECL", ".ECR", ".RC16")),
    SassInstructionSpecEntry("SEL", "ALU", 4, 1.0, 4, 4, ()),
    SassInstructionSpecEntry("MOV", "ALU", 2, 1.0, 2, 3, (".32", ".64")),
    SassInstructionSpecEntry("MOV32I", "ALU", 2, 1.0, 2, 2, ()),
    SassInstructionSpecEntry("POPC", "ALU", 4, 1.0, 2, 2, ()),
    SassInstructionSpecEntry("FLO", "ALU", 4, 1.0, 2, 2, (".U32", ".S32", ".SH")),
    SassInstructionSpecEntry("BREV", "ALU", 4, 1.0, 2, 2, ()),
    SassInstructionSpecEntry("SGXT", "ALU", 4, 1.0, 3, 3, (".S32", ".U32")),
    SassInstructionSpecEntry("BMSK", "ALU", 4, 1.0, 3, 3, (".C", ".W")),
    SassInstructionSpecEntry("VOTE", "ALU", 4, 1.0, 3, 3, (".ANY", ".ALL", ".UNI", ".BALLOT")),
    SassInstructionSpecEntry("CALL", "BRA", 5, 1.0, 1, 2, (".ABS", ".REL", ".NOINC"), has_dest_operand=False),
    SassInstructionSpecEntry(
      "USHF",
      "ALU",
      2,
      1.0,
      4,
      4,
      (".L", ".R", ".W", ".U32", ".S32", ".U64", ".S64", ".HI"),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
    ),
    SassInstructionSpecEntry(
      "UTMACMDFLUSH",
      "TMA",
      4,
      0.5,
      0,
      0,
      (),
      valid_archs=HOPPER_PLUS_ARCHS,
      has_dest_operand=False,
    ),
    SassInstructionSpecEntry(
      "F2F", "XU_MUFU", 6, 0.5, 2, 2, (".F16", ".F32", ".F64", ".BF16", ".RN", ".RZ"), uses_write_barrier=True
    ),
    SassInstructionSpecEntry(
      "F2I", "XU_MUFU", 6, 0.5, 2, 2, (".S32", ".U32", ".S64", ".U64", ".F32", ".TRUNC", ".RN"), uses_write_barrier=True
    ),
    SassInstructionSpecEntry(
      "I2F", "XU_MUFU", 6, 0.5, 2, 2, (".F32", ".F64", ".S32", ".U32", ".RN"), uses_write_barrier=True
    ),
    SassInstructionSpecEntry("I2I", "ALU", 4, 1.0, 2, 2, (".S32", ".U32", ".S16", ".U16", ".S8", ".U8", ".SAT")),
    # Special math unit (MUFU) - variable latency requiring SB write barrier
    SassInstructionSpecEntry(
      "MUFU",
      "XU_MUFU",
      8,
      0.25,
      2,
      2,
      (".COS", ".SIN", ".EX2", ".LG2", ".RCP", ".RSQ", ".RCP64H", ".RSQ64H", ".SQRT", ".TANH"),
      uses_write_barrier=True,
    ),
    # Uniform Datapath (sm_75+)
    SassInstructionSpecEntry(
      "ULDC",
      "MIO_CBANK",
      6,
      0.5,
      2,
      2,
      (".U8", ".S8", ".U16", ".S16", ".32", ".64"),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
      uses_write_barrier=True,
    ),
    SassInstructionSpecEntry(
      "UMOV", "ALU", 2, 1.0, 2, 2, (".32", ".64"), valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100")
    ),
    SassInstructionSpecEntry(
      "UIADD3",
      "ALU",
      2,
      1.0,
      4,
      6,
      (".64", ".X"),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
    ),
    SassInstructionSpecEntry(
      "UIMAD",
      "ALU",
      4,
      1.0,
      4,
      4,
      (".U32", ".S32", ".WIDE"),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
    ),
    SassInstructionSpecEntry(
      "ULEA",
      "ALU",
      2,
      1.0,
      4,
      6,
      (".HI", ".X", ".64"),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
    ),
    SassInstructionSpecEntry(
      "ULOP3",
      "ALU",
      2,
      1.0,
      6,
      6,
      (".LUT",),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
    ),
    SassInstructionSpecEntry(
      "USETP",
      "ALU",
      4,
      1.0,
      5,
      6,
      _CMP_MODS,
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
    ),
    SassInstructionSpecEntry(
      "S2UR",
      "MIO_LDS",
      8,
      0.5,
      2,
      2,
      (),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
      uses_write_barrier=True,
    ),
    SassInstructionSpecEntry(
      "R2UR",
      "MIO_LDS",
      6,
      0.5,
      2,
      2,
      (),
      valid_archs=("sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
      uses_write_barrier=True,
    ),
    # Memory, Special Regs, and Warp Shuffles
    SassInstructionSpecEntry("S2R", "MIO_LDS", 8, 0.5, 2, 2, (), uses_write_barrier=True),
    SassInstructionSpecEntry("LDG", "MIO_LDG", 24, 0.5, 2, 2, _MEM_MODS, uses_write_barrier=True),
    SassInstructionSpecEntry("STG", "MIO_LDG", 4, 0.5, 2, 2, _MEM_MODS, uses_read_barrier=True, has_dest_operand=False),
    SassInstructionSpecEntry("LDS", "MIO_LDS", 12, 0.5, 2, 2, _MEM_MODS, uses_write_barrier=True),
    SassInstructionSpecEntry("STS", "MIO_LDS", 4, 0.5, 2, 2, _MEM_MODS, uses_read_barrier=True, has_dest_operand=False),
    SassInstructionSpecEntry("LDC", "MIO_CBANK", 6, 1.0, 2, 2, _MEM_MODS, uses_write_barrier=True),
    SassInstructionSpecEntry("LDL", "MIO_LDG", 20, 0.5, 2, 2, _MEM_MODS, uses_write_barrier=True),
    SassInstructionSpecEntry("STL", "MIO_LDG", 4, 0.5, 2, 2, _MEM_MODS, uses_read_barrier=True, has_dest_operand=False),
    SassInstructionSpecEntry(
      "LDSM",
      "MIO_LDS",
      12,
      0.5,
      2,
      2,
      (".16", ".M88", ".MT88", ".2", ".4", ".U16"),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
      uses_write_barrier=True,
    ),
    SassInstructionSpecEntry(
      "LDGSTS",
      "MIO_LDG",
      4,
      0.5,
      2,
      3,
      _MEM_MODS,
      valid_archs=("sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
      uses_read_barrier=True,
      has_dest_operand=False,
    ),
    SassInstructionSpecEntry(
      "SHFL",
      "MIO_LDS",
      8,
      0.5,
      5,
      5,
      (".SYNC", ".IDX", ".BFLY", ".UP", ".DOWN"),
      uses_write_barrier=True,
    ),
    # Control Flow & Synchronization
    SassInstructionSpecEntry("BRA", "BRA", 5, 1.0, 1, 2, (".U", ".CONV", ".DIV"), has_dest_operand=False),
    SassInstructionSpecEntry("BRX", "BRA", 5, 1.0, 1, 2, (), has_dest_operand=False),
    SassInstructionSpecEntry("BSSY", "BRA", 2, 1.0, 2, 2, (), has_dest_operand=False),
    SassInstructionSpecEntry("BSYNC", "BRA", 2, 1.0, 1, 1, (), has_dest_operand=False),
    SassInstructionSpecEntry("WARPSYNC", "BRA", 4, 1.0, 1, 1, (), has_dest_operand=False),
    SassInstructionSpecEntry(
      "BAR", "BRA", 8, 0.25, 1, 2, (".SYNC", ".ARRIVE", ".RED", ".DEFER_BLOCKING"), has_dest_operand=False
    ),
    SassInstructionSpecEntry("DEPBAR", "BRA", 2, 1.0, 1, 3, (".LE", ".EQ"), has_dest_operand=False),
    SassInstructionSpecEntry("MEMBAR", "BRA", 8, 0.25, 0, 1, (".CTA", ".GPU", ".SYS", ".ALL"), has_dest_operand=False),
    SassInstructionSpecEntry(
      "FENCE",
      "BRA",
      4,
      0.5,
      0,
      1,
      (".VIEW", ".ASYNC", ".S", ".T", ".CTA", ".GPU"),
      valid_archs=HOPPER_PLUS_ARCHS,
      has_dest_operand=False,
    ),
    SassInstructionSpecEntry(
      "MBARRIER",
      "MIO_LDS",
      6,
      0.5,
      1,
      3,
      (".INIT", ".ARRIVE", ".ARRIVE_DROP", ".TEST_WAIT", ".TRY_WAIT", ".64"),
      valid_archs=("sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
      has_dest_operand=False,
    ),
    SassInstructionSpecEntry("EXIT", "BRA", 5, 1.0, 0, 0, (), has_dest_operand=False),
    SassInstructionSpecEntry("RET", "BRA", 5, 1.0, 0, 2, (".REL", ".NODEC"), has_dest_operand=False),
    SassInstructionSpecEntry("NOP", "ALU", 1, 1.0, 0, 0, (), has_dest_operand=False),
    SassInstructionSpecEntry("YIELD", "BRA", 1, 1.0, 0, 0, (), has_dest_operand=False),
    SassInstructionSpecEntry("NANOSLEEP", "BRA", 4, 0.5, 1, 1, (), has_dest_operand=False),
    # Tensor Cores & TMA / TMEM Accelerators
    SassInstructionSpecEntry(
      "HMMA",
      "TC_HMMA",
      16,
      0.25,
      4,
      4,
      (".884", ".1688", ".16816", ".F16", ".F32", ".BF16", ".TF32"),
      uses_write_barrier=True,
    ),
    SassInstructionSpecEntry(
      "IMMA",
      "TC_HMMA",
      16,
      0.25,
      4,
      4,
      (".8816", ".16816", ".16832", ".S8", ".U8", ".S32"),
      valid_archs=("sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_100"),
      uses_write_barrier=True,
    ),
    SassInstructionSpecEntry(
      "WGMMA",
      "TC_WGMMA",
      32,
      0.125,
      4,
      6,
      (
        ".MMA_ASYNC",
        ".SYNC",
        ".ALIGN",
        ".M64N64K16",
        ".M64N128K16",
        ".M64N256K16",
        ".F32",
        ".F16",
        ".BF16",
        ".TF32",
        ".E4M3",
        ".E5M2",
      ),
      valid_archs=HOPPER_PLUS_ARCHS,
      uses_read_barrier=True,
      uses_write_barrier=True,
    ),
    SassInstructionSpecEntry(
      "WARPGROUP",
      "TC_WGMMA",
      4,
      0.5,
      0,
      2,
      (".ARRIVE", ".WAIT", ".DEPBAR", ".LE"),
      valid_archs=HOPPER_PLUS_ARCHS,
      has_dest_operand=False,
    ),
    SassInstructionSpecEntry(
      "UTMALDG",
      "TMA",
      16,
      0.25,
      3,
      6,
      (".1D", ".2D", ".3D", ".4D", ".5D", ".MULTICAST"),
      valid_archs=HOPPER_PLUS_ARCHS,
      has_dest_operand=False,
    ),
    SassInstructionSpecEntry(
      "UTMASTG",
      "TMA",
      16,
      0.25,
      3,
      6,
      (".1D", ".2D", ".3D", ".4D", ".5D"),
      valid_archs=HOPPER_PLUS_ARCHS,
      uses_read_barrier=True,
      has_dest_operand=False,
    ),
    SassInstructionSpecEntry(
      "UTCMMA",
      "TC_UTCMMA",
      32,
      0.125,
      4,
      6,
      (".16816", ".M64N128K16", ".M128N128K16", ".2SM", ".F32", ".F16", ".BF16", ".E4M3", ".FP4"),
      valid_archs=BLACKWELL_PLUS_ARCHS,
      uses_read_barrier=True,
    ),
    SassInstructionSpecEntry(
      "LDTM",
      "TMEM",
      12,
      0.5,
      2,
      2,
      (".16DP256BIT", ".32DP32BIT", ".X4", ".X8"),
      valid_archs=BLACKWELL_PLUS_ARCHS,
      uses_write_barrier=True,
    ),
    SassInstructionSpecEntry(
      "STTM",
      "TMEM",
      6,
      0.5,
      2,
      2,
      (".16DP256BIT", ".32DP32BIT", ".X4", ".X8"),
      valid_archs=BLACKWELL_PLUS_ARCHS,
      uses_read_barrier=True,
      has_dest_operand=False,
    ),
  )
}


_CANONICAL_DOT_ALIASES: tuple[tuple[str, str], ...] = (
  ("ULDC.64", "ULDC"),
  ("IMAD.WIDE", "IMAD"),
  ("IADD3.X", "IADD3"),
  ("LDG.E", "LDG"),
  ("STG.E.SYS", "STG"),
  ("SHFL.SYNC.BFLY", "SHFL"),
  ("HMMA.16816.F32", "HMMA"),
  ("LDGSTS.E.BYPASS.128", "LDGSTS"),
  ("LDSM.16.M88.4", "LDSM"),
  ("WGMMA.MMA_ASYNC", "WGMMA"),
  ("UTMALDG.2D", "UTMALDG"),
  ("LDTM.32DP32BIT.X4", "LDTM"),
)


def build_canonical_ghost_isa_refs() -> dict[str, GhostIsaRef]:
  """Hydrate `GhostIsaRef` records for all `CANONICAL_SASS_SPECS` entries and canonical dot-mnemonics.

  Returns:
      Dictionary mapping uppercase/lowercase base and dotted SASS mnemonics to `GhostIsaRef` models.
  """
  refs: dict[str, GhostIsaRef] = {}
  for entry in CANONICAL_SASS_SPECS.values():
    params: list[ExtendedGhostParam] = []
    for idx in range(entry.max_operands):
      is_dest = idx == 0 and entry.has_dest_operand
      params.append(
        ExtendedGhostParam(
          name="dst" if is_dest else f"src{idx}",
          kind=ParameterKind.POSITIONAL_ONLY,
          annotation="ANY",
          description=f"Operand {idx}",
          standardized_name="dst" if is_dest else f"src{idx}",
          direction=OperandDirection.WRITE if is_dest else OperandDirection.READ,
          role=IRParameterRole.OPERAND,
        )
      )
    sigs = [["ANY"] * arity for arity in range(entry.min_operands, entry.max_operands + 1)]
    sigs_json: list[JsonValue] = [list(row) for row in sigs]
    mods_json: list[JsonValue] = list(entry.allowed_modifiers)
    archs_json: list[JsonValue] = list(entry.valid_archs)
    ref = GhostIsaRef(
      name=entry.mnemonic,
      api_path=f"nvidia_sass.inst.{entry.mnemonic}",
      kind="instruction",
      params=params,
      docstring=f"NVIDIA SASS {entry.mnemonic} instruction ({entry.pipe} pipe).",
      environment_tags=["cuda", *entry.valid_archs],
      domain_type="instruction",
      control_codes=IsaControlCodesSpec(
        latency=entry.fixed_latency,
        stall_count=max(1, min(15, entry.fixed_latency if not entry.uses_write_barrier else 2)),
        yield_flag=entry.fixed_latency >= 4,
        write_barrier=0 if entry.uses_write_barrier else None,
        read_barrier=0 if entry.uses_read_barrier else None,
        wait_barrier_mask=0,
      ),
      instruction_modifiers=list(entry.allowed_modifiers),
      supported_architectures=list(entry.valid_archs),
      operand_signatures=sigs,
      issue_rate=entry.issue_rate,
      domain_metadata={
        "pipe": entry.pipe,
        "modifiers": mods_json,
        "valid_architectures": archs_json,
        "operand_signatures": sigs_json,
      },
    )
    refs[entry.mnemonic] = ref
    refs[entry.mnemonic.lower()] = ref

  for dotted, base in _CANONICAL_DOT_ALIASES:
    base_ref = refs[base]
    dot_ref = base_ref.model_copy(update={"name": dotted, "api_path": f"nvidia_sass.inst.{dotted}"})
    refs[dotted] = dot_ref
    refs[dotted.lower()] = dot_ref
  return refs


def _check_single_operand_legality(
  op_text: str,
  role: str,
  sm_arch: str,
  report: GroundingReport,
) -> None:
  """Validate a single SASS operand token for 64-bit register-pair alignment and register bounds.

  Args:
      op_text: Trimmed operand text (e.g. `'[R2.64]'`, `'R12.reuse'`, `'c[0x0][0x160]'`).
      role: Operand role (`'dst'` or `'src'`).
      sm_arch: Normalized SM architecture string.
      report: Mutable `GroundingReport` collecting errors.
  """
  m64 = _MEM_64_REG_RE.match(op_text)
  if m64 is not None:
    reg_idx = int(m64.group(1))
    if reg_idx % 2 != 0 or reg_idx >= 254:
      report.add_diagnostic(
        field="operands",
        message=f"64-bit memory base register 'R{reg_idx}.64' in '{op_text}' must be an even register R0..R252.",
        severity=DiagnosticSeverity.ERROR,
      )
    return

  if (
    not op_text
    or _IMM_OR_HEX_RE.match(op_text)
    or "c[" in op_text.lower()
    or "cx[" in op_text.lower()
    or op_text.startswith(("`(", ".", "L_", "BB", "SR_", "TMEM"))
  ):
    return

  clean_op = op_text.lstrip("-|!@").rstrip("|")
  for sfx in (".64", ".X4", ".X8", ".X16"):
    if clean_op.endswith(sfx):
      clean_op = clean_op[: -len(sfx)]
  if re.match(r"^(?:U?R(?:\d+|Z)|U?P(?:[0-7]|T)|B\d+)(?:\.reuse)?$", clean_op, re.IGNORECASE):
    for err in validate_sass_register(clean_op, role=role, sm_arch=sm_arch):
      report.add_diagnostic(field="operands", message=err, severity=DiagnosticSeverity.ERROR)


def _check_instruction_modifiers(
  base: str,
  mods: list[str],
  spec: SassInstructionSpecEntry,
  report: GroundingReport,
) -> None:
  """Validate instruction dot-modifiers against `spec.allowed_modifiers` and width/rounding conflicts.

  Args:
      base: Uppercase root SASS mnemonic.
      mods: Dot-prefixed modifier list.
      spec: Canonical specification for `base`.
      report: Mutable `GroundingReport` collecting errors.
  """
  for mod in mods:
    if mod not in spec.allowed_modifiers:
      report.add_diagnostic(
        field="modifiers",
        message=f"Illegal modifier '{mod}' on NVIDIA SASS instruction '{base}'.",
        severity=DiagnosticSeverity.ERROR,
      )

  width_mods = set(mods) & {".64", ".128", ".U8", ".S8", ".U16", ".S16"}
  if len(width_mods) > 1:
    report.add_diagnostic(
      field="modifiers",
      message=f"Conflicting data-width modifiers {sorted(width_mods)} on '{base}'.",
      severity=DiagnosticSeverity.ERROR,
    )

  for mod_err in validate_sass_modifiers(base, mods):
    report.add_diagnostic(field="modifiers", message=mod_err, severity=DiagnosticSeverity.ERROR)


def verify_canonical_sass_instruction(
  opcode: str,
  operands: typing.Sequence[str],
  sm_arch: str = "sm_80",
  control_codes: typing.Mapping[str, int | bool | str] | None = None,
) -> Result[SwitcherooDomainError, GroundingReport]:
  """Verify a full SASS opcode (`LDG.E.64`, `FMNMX`, `WGMMA.MMA_ASYNC...`) and operands against hardware rules.

  Args:
      opcode: Full SASS instruction opcode including dot modifiers.
      operands: Sequence of rendered operand strings.
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).
      control_codes: Optional control-word dictionary.

  Returns:
      `Ok(GroundingReport)` when grounded and error-free, or `Err(IsaBinaryCodecFault)` on violation.
  """
  prof_res = get_sm_arch_profile(sm_arch)
  if isinstance(prof_res, Err):
    return prof_res
  clean_arch = prof_res.value.sm_arch

  parts = opcode.strip().upper().split(".")
  base = parts[0]
  mods = [f".{p}" for p in parts[1:] if p]

  spec = CANONICAL_SASS_SPECS.get(base)
  if spec is None:
    return Err(
      IsaBinaryCodecFault(
        dialect="nvidia_sass",
        sm_arch=clean_arch,
        stage="validation",
        mnemonic=opcode,
        detail=f"Unrecognized or non-existent NVIDIA SASS mnemonic '{base}' (in '{opcode}').",
      )
    )

  report = GroundingReport(is_grounded=True, target="nvidia_sass", symbol=base)

  if clean_arch not in spec.valid_archs:
    report.add_diagnostic(
      field="architecture",
      message=f"Instruction '{base}' is not supported on '{clean_arch}' (requires {', '.join(spec.valid_archs)}).",
      severity=DiagnosticSeverity.ERROR,
    )

  if not (spec.min_operands <= len(operands) <= spec.max_operands):
    report.add_diagnostic(
      field="operands",
      message=(
        f"Instruction '{opcode}' requires {spec.min_operands}..{spec.max_operands} operands, got {len(operands)}."
      ),
      severity=DiagnosticSeverity.ERROR,
    )

  _check_instruction_modifiers(base, mods, spec, report)

  op_list = [o.strip() for o in operands]
  if spec.has_dest_operand:
    for dir_err in validate_sass_operand_directionality(op_list, base):
      report.add_diagnostic(field="operands", message=dir_err, severity=DiagnosticSeverity.ERROR)
  else:
    c_count = sum(1 for o in op_list if "c[" in o.lower() or "cx[" in o.lower())
    if c_count > 1:
      report.add_diagnostic(
        field="operands",
        message=f"Hardware resource conflict in '{base}': at most 1 constant bank read per instruction.",
        severity=DiagnosticSeverity.ERROR,
      )

  for idx, op_str in enumerate(op_list):
    role = "dst" if (idx == 0 and spec.has_dest_operand) else f"src{idx}"
    _check_single_operand_legality(op_str, role, clean_arch, report)

  if control_codes is not None:
    for cc_err in validate_sass_control_code(base, dict(control_codes), sm_arch=clean_arch):
      report.add_diagnostic(field="control_codes", message=cc_err, severity=DiagnosticSeverity.ERROR)

  errors = [
    d.message
    for d in report.diagnostics
    if not isinstance(d, GroundingDiagnostic) or d.severity == DiagnosticSeverity.ERROR
  ]
  if errors:
    return Err(
      IsaBinaryCodecFault(
        dialect="nvidia_sass",
        sm_arch=clean_arch,
        stage="validation",
        mnemonic=opcode,
        detail="; ".join(errors),
      )
    )
  return Ok(report)
