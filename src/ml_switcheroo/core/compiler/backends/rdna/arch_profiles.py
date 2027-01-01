"""AMD RDNA GFX Microarchitecture Profiles, Grounded ISA Catalog, and Legality Verifier.

Defines deterministic, zero-IO hardware profiles for RDNA2 (`gfx1030`), RDNA3 (`gfx1100`),
RDNA3.5 (`gfx1150`), and RDNA4 (`gfx1200`), execution pipe and asynchronous counter
classifications, canonical `GhostIsaRef` instruction specifications, and strict hardware
legality verification returning `Result[SwitcherooDomainError, GroundingReport]`.
"""

from __future__ import annotations

import dataclasses
import re
import typing

from ml_ecosystem_snapshots.frameworks.amd_rdna import (
  validate_rdna_microarchitecture,
  validate_rdna_modifiers,
  validate_rdna_register,
  validate_vopd_pairing,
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
from ml_switcheroo_ir import AttributeValue, Err, Ok, Result
from ml_switcheroo_types.ghost import IsaControlCodesSpec

from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaDualInstruction,
  RdnaInstruction,
  RdnaNode,
)
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

GfxArchName: typing.TypeAlias = typing.Literal["gfx1030", "gfx1100", "gfx1150", "gfx1200"]

RdnaPipeClass: typing.TypeAlias = typing.Literal[
  "VALU",
  "VALU_TRANS",
  "VOPC",
  "VOPD",
  "DPP",
  "WMMA",
  "SALU",
  "SMEM",
  "VMEM_LOAD",
  "VMEM_STORE",
  "LDS",
  "BRANCH",
  "WAIT",
]

RdnaCounterKind: typing.TypeAlias = typing.Literal[
  "NONE",
  "VMCNT",
  "VSCNT",
  "LGKMCNT_SMEM",
  "LGKMCNT_LDS",
]

RdnaEncodingClass: typing.TypeAlias = typing.Literal[
  "SOP1",
  "SOP2",
  "SOPK",
  "SOPP",
  "SMEM",
  "VOP1",
  "VOP2",
  "VOPC",
  "VOP3",
  "VOP3P",
  "VOPD",
  "DPP",
  "DS",
  "GLOBAL",
]

ALL_SUPPORTED_GFX_ARCHS: tuple[str, ...] = ("gfx1030", "gfx1100", "gfx1150", "gfx1200")
PRE_GFX12_ARCHS: tuple[str, ...] = ("gfx1030", "gfx1100", "gfx1150")
GFX11_PLUS_ARCHS: tuple[str, ...] = ("gfx1100", "gfx1150", "gfx1200")
GFX12_ONLY_ARCHS: tuple[str, ...] = ("gfx1200",)

_VGPR_SINGLE_RE = re.compile(r"^v(\d+)$", re.IGNORECASE)
_SLICE_REG_RE = re.compile(r"^([vsa])\[(\d+):(\d+)\]$", re.IGNORECASE)
_REG_TOKEN_RE = re.compile(r"^(?:[vsa](?:\d+|\[\d+:\d+\])|ttmp(?:\d+|\[\d+:\d+\]))$", re.IGNORECASE)
_IMM_LITERAL_RE = re.compile(r"^[+-]?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)$")
_SPECIAL_OPERANDS: frozenset[str] = frozenset(
  {
    "vcc",
    "vcc_lo",
    "vcc_hi",
    "exec",
    "exec_lo",
    "exec_hi",
    "scc",
    "m0",
    "null",
    "off",
    "shared_base",
    "private_base",
  }
)


@dataclasses.dataclass(frozen=True, slots=True)
class GfxArchProfileSpec:
  """Immutable hardware profile for an AMD RDNA GFX microarchitecture.

  Attributes:
      gfx_arch: Canonical LLVM target processor name (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
      snapshot_arch_tag: Upstream `ml_ecosystem_snapshots` tag (`'GFX10.3/RDNA2'`, `'GFX11/RDNA3'`, `'GFX11.5'`, `'GFX12/RDNA4'`).
      elf_mach_flag: `EF_AMDGPU_MACH` value packed in ELF64 `e_flags` (`0x36`, `0x41`, `0x43`, `0x48`).
      wave_size: Native wavefront width (`32`).
      max_vgprs: Physical Wave32 VGPR limit (`256`).
      max_sgprs: Physical SGPR limit (`106`).
      vgpr_alloc_granule: Hardware `COMPUTE_PGM_RSRC1` VGPR allocation step (`8` on Wave32 RDNA2/3/4).
      sgpr_alloc_granule: Hardware SGPR allocation step (`8` / `16`).
      use_b32_mem_mnemonics: `False` on `gfx1030` (`*_dword*`), `True` on ``gfx1100+`` (`*_b32` / `*_b64`).
      use_split_waitcnt: `False` on ``gfx1030..gfx1150`` (`s_waitcnt`), `True` on `gfx1200` (`s_wait_*cnt`).
      supports_s_delay_alu: `True` on ``gfx1100+``.
      supports_vopd: `True` on ``gfx1100+``.
      wmma_generation: `0` on `gfx1030`, `1` (8-VGPR `A`/`B`) on `gfx1100`/`gfx1150`, `2` (4-VGPR `A`/`B`) on `gfx1200`.
      vglobal_96bit: `True` on `gfx1200` (96-bit `0xee` VGLOBAL encoding), `False` on ``gfx1030..gfx1150`` (64-bit `0xdc`).
  """

  gfx_arch: GfxArchName
  snapshot_arch_tag: str
  elf_mach_flag: int
  wave_size: int
  max_vgprs: int
  max_sgprs: int
  vgpr_alloc_granule: int
  sgpr_alloc_granule: int
  use_b32_mem_mnemonics: bool
  use_split_waitcnt: bool
  supports_s_delay_alu: bool
  supports_vopd: bool
  wmma_generation: int
  vglobal_96bit: bool

  @property
  def amdgcn_target_triple(self) -> str:
    """Return the full AMDHSA target triple (`amdgcn-amd-amdhsa--<gfx>`).

    Returns:
        AMDHSA target triple string.
    """
    return f"amdgcn-amd-amdhsa--{self.gfx_arch}"

  @property
  def s_load_b32_op(self) -> str:
    """Return the generation-legal 32-bit scalar memory load mnemonic.

    Returns:
        `'s_load_b32'` on ``gfx1100+`` or `'s_load_dword'` on `gfx1030`.
    """
    return "s_load_b32" if self.use_b32_mem_mnemonics else "s_load_dword"

  @property
  def s_load_b64_op(self) -> str:
    """Return the generation-legal 64-bit scalar memory load mnemonic.

    Returns:
        `'s_load_b64'` on ``gfx1100+`` or `'s_load_dwordx2'` on `gfx1030`.
    """
    return "s_load_b64" if self.use_b32_mem_mnemonics else "s_load_dwordx2"

  @property
  def s_load_b128_op(self) -> str:
    """Return the generation-legal 128-bit scalar memory load mnemonic.

    Returns:
        `'s_load_b128'` on ``gfx1100+`` or `'s_load_dwordx4'` on `gfx1030`.
    """
    return "s_load_b128" if self.use_b32_mem_mnemonics else "s_load_dwordx4"

  @property
  def global_load_b32_op(self) -> str:
    """Return the generation-legal 32-bit global VRAM load mnemonic.

    Returns:
        `'global_load_b32'` on ``gfx1100+`` or `'global_load_dword'` on `gfx1030`.
    """
    return "global_load_b32" if self.use_b32_mem_mnemonics else "global_load_dword"

  @property
  def global_load_b128_op(self) -> str:
    """Return the generation-legal 128-bit global VRAM load mnemonic.

    Returns:
        `'global_load_b128'` on ``gfx1100+`` or `'global_load_dwordx4'` on `gfx1030`.
    """
    return "global_load_b128" if self.use_b32_mem_mnemonics else "global_load_dwordx4"

  @property
  def global_store_b32_op(self) -> str:
    """Return the generation-legal 32-bit global VRAM store mnemonic.

    Returns:
        `'global_store_b32'` on ``gfx1100+`` or `'global_store_dword'` on `gfx1030`.
    """
    return "global_store_b32" if self.use_b32_mem_mnemonics else "global_store_dword"

  @property
  def ds_load_b32_op(self) -> str:
    """Return the generation-legal 32-bit LDS load mnemonic.

    Returns:
        `'ds_load_b32'` on ``gfx1100+`` or `'ds_read_b32'` on `gfx1030`.
    """
    return "ds_load_b32" if self.use_b32_mem_mnemonics else "ds_read_b32"

  @property
  def ds_store_b32_op(self) -> str:
    """Return the generation-legal 32-bit LDS store mnemonic.

    Returns:
        `'ds_store_b32'` on ``gfx1100+`` or `'ds_write_b32'` on `gfx1030`.
    """
    return "ds_store_b32" if self.use_b32_mem_mnemonics else "ds_write_b32"

  @property
  def ds_load_b128_op(self) -> str:
    """Return the generation-legal 128-bit LDS load mnemonic.

    Returns:
        `'ds_load_b128'` on ``gfx1100+`` or `'ds_read_b128'` on `gfx1030`.
    """
    return "ds_load_b128" if self.use_b32_mem_mnemonics else "ds_read_b128"

  @property
  def ds_store_b128_op(self) -> str:
    """Return the generation-legal 128-bit LDS store mnemonic.

    Returns:
        `'ds_store_b128'` on ``gfx1100+`` or `'ds_write_b128'` on `gfx1030`.
    """
    return "ds_store_b128" if self.use_b32_mem_mnemonics else "ds_write_b128"

  @property
  def v_max_f32_op(self) -> str:
    """Return the generation-preferred IEEE float32 maximum mnemonic.

    Returns:
        `'v_max_num_f32'` on `gfx1200` or `'v_max_f32'` on ``gfx1030..gfx1150``.
    """
    return "v_max_num_f32" if self.gfx_arch == "gfx1200" else "v_max_f32"

  @property
  def v_min_f32_op(self) -> str:
    """Return the generation-preferred IEEE float32 minimum mnemonic.

    Returns:
        `'v_min_num_f32'` on `gfx1200` or `'v_min_f32'` on ``gfx1030..gfx1150``.
    """
    return "v_min_num_f32" if self.gfx_arch == "gfx1200" else "v_min_f32"


GFX_ARCH_PROFILES: dict[str, GfxArchProfileSpec] = {
  "gfx1030": GfxArchProfileSpec(
    gfx_arch="gfx1030",
    snapshot_arch_tag="GFX10.3/RDNA2",
    elf_mach_flag=0x36,
    wave_size=32,
    max_vgprs=256,
    max_sgprs=106,
    vgpr_alloc_granule=8,
    sgpr_alloc_granule=8,
    use_b32_mem_mnemonics=False,
    use_split_waitcnt=False,
    supports_s_delay_alu=False,
    supports_vopd=False,
    wmma_generation=0,
    vglobal_96bit=False,
  ),
  "gfx1100": GfxArchProfileSpec(
    gfx_arch="gfx1100",
    snapshot_arch_tag="GFX11/RDNA3",
    elf_mach_flag=0x41,
    wave_size=32,
    max_vgprs=256,
    max_sgprs=106,
    vgpr_alloc_granule=8,
    sgpr_alloc_granule=8,
    use_b32_mem_mnemonics=True,
    use_split_waitcnt=False,
    supports_s_delay_alu=True,
    supports_vopd=True,
    wmma_generation=1,
    vglobal_96bit=False,
  ),
  "gfx1150": GfxArchProfileSpec(
    gfx_arch="gfx1150",
    snapshot_arch_tag="GFX11.5",
    elf_mach_flag=0x43,
    wave_size=32,
    max_vgprs=256,
    max_sgprs=106,
    vgpr_alloc_granule=8,
    sgpr_alloc_granule=8,
    use_b32_mem_mnemonics=True,
    use_split_waitcnt=False,
    supports_s_delay_alu=True,
    supports_vopd=True,
    wmma_generation=1,
    vglobal_96bit=False,
  ),
  "gfx1200": GfxArchProfileSpec(
    gfx_arch="gfx1200",
    snapshot_arch_tag="GFX12/RDNA4",
    elf_mach_flag=0x48,
    wave_size=32,
    max_vgprs=256,
    max_sgprs=106,
    vgpr_alloc_granule=8,
    sgpr_alloc_granule=8,
    use_b32_mem_mnemonics=True,
    use_split_waitcnt=True,
    supports_s_delay_alu=True,
    supports_vopd=True,
    wmma_generation=2,
    vglobal_96bit=True,
  ),
}

_ELF_MACH_TO_GFX: dict[int, str] = {spec.elf_mach_flag: name for name, spec in GFX_ARCH_PROFILES.items()}


def get_gfx_arch_profile(gfx_arch: str) -> Result[SwitcherooDomainError, GfxArchProfileSpec]:
  """Look up the `GfxArchProfileSpec` for `gfx_arch` (accepting `amdgcn-amd-amdhsa--gfx*` triples).

  Args:
      gfx_arch: Target GFX architecture identifier (e.g. `'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).

  Returns:
      `Ok(GfxArchProfileSpec)` when recognized, else `Err(IsaBinaryCodecFault)`.
  """
  norm = gfx_arch.strip().lower()
  if "--" in norm:
    norm = norm.rsplit("--", 1)[-1]
  profile = GFX_ARCH_PROFILES.get(norm)
  if profile is not None:
    return Ok(profile)
  return Err(
    IsaBinaryCodecFault(
      dialect="rdna",
      sm_arch=gfx_arch,
      stage="validation",
      mnemonic=None,
      detail=f"Unsupported AMD RDNA GFX architecture '{gfx_arch}'. Supported: {', '.join(ALL_SUPPORTED_GFX_ARCHS)}.",
    )
  )


def get_gfx_arch_profile_by_elf_mach(elf_mach: int) -> Result[SwitcherooDomainError, GfxArchProfileSpec]:
  """Resolve a `GfxArchProfileSpec` from an `EM_AMDGPU` ELF64 `e_flags & 0xff` machine code.

  Args:
      elf_mach: Low byte of ELF64 `e_flags` (`EF_AMDGPU_MACH`).

  Returns:
      `Ok(GfxArchProfileSpec)` or `Err(IsaBinaryCodecFault)`.
  """
  gfx_name = _ELF_MACH_TO_GFX.get(elf_mach & 0xFF)
  if gfx_name is not None:
    return Ok(GFX_ARCH_PROFILES[gfx_name])
  return Err(
    IsaBinaryCodecFault(
      dialect="rdna",
      sm_arch=hex(elf_mach),
      stage="hsaco_decode",
      mnemonic=None,
      detail=f"Unsupported EF_AMDGPU_MACH flag {hex(elf_mach)} in .hsaco ELF64 header.",
    )
  )


def resolve_gfx_profile_from_metadata(
  metadata: typing.Mapping[str, AttributeValue] | None,
  *,
  default_arch: str = "gfx1030",
) -> GfxArchProfileSpec:
  """Extract a `GfxArchProfileSpec` from macro `metadata['gfx_arch']`, falling back to `default_arch`.

  Args:
      metadata: Optional macro node attribute dictionary.
      default_arch: Fallback canonical GFX target key (default `'gfx1030'`).

  Returns:
      Matched `GfxArchProfileSpec`.
  """
  if metadata is not None:
    raw = metadata.get("gfx_arch")
    if isinstance(raw, str):
      res = get_gfx_arch_profile(raw)
      if isinstance(res, Ok):
        return res.value
  return GFX_ARCH_PROFILES[default_arch]


@dataclasses.dataclass(frozen=True, slots=True)
class RdnaInstructionSpecEntry:
  """Canonical RDNA instruction specification driving validation, scheduling, encoding, and `GhostIsaRef`.

  Attributes:
      mnemonic: Lowercase canonical RDNA base mnemonic (without `_e32` / `_e64` suffix).
      pipe: Execution functional unit pipe classification.
      default_encoding: Default hardware encoding family (`'VOP1'`, `'VOP2'`, `'VOP3'`, `'SOP2'`, etc.).
      counter_kind: Asynchronous hardware wait counter incremented by this instruction.
      fixed_latency: Nominal execution latency in cycles.
      issue_rate: Throughput instructions per clock per SIMD (`0.0625`..`1.0`).
      min_operands: Minimum legal operand count.
      max_operands: Maximum legal operand count.
      valid_archs: Tuple of supported GFX architecture identifiers.
      has_dest_operand: Whether operand 0 is a written destination register/pair.
      vsrc1_index: Optional operand index requiring a VGPR in VOP2 `_e32` form (`2` or `3`).
      can_promote_vop3: Whether the instruction can promote to 64-bit `VOP3` (`_e64`) encoding.
  """

  mnemonic: str
  pipe: RdnaPipeClass
  default_encoding: RdnaEncodingClass
  counter_kind: RdnaCounterKind
  fixed_latency: int
  issue_rate: float
  min_operands: int
  max_operands: int
  valid_archs: tuple[str, ...] = ALL_SUPPORTED_GFX_ARCHS
  has_dest_operand: bool = True
  vsrc1_index: int | None = None
  can_promote_vop3: bool = False


def _build_canonical_rdna_entries() -> tuple[RdnaInstructionSpecEntry, ...]:
  """Construct the full table of hardware-verified RDNA2/3/3.5/4 instruction entries.

  Returns:
      Tuple of `RdnaInstructionSpecEntry` specifications.
  """
  return (
    # VOP1 single-source vector ALU & transcendentals
    RdnaInstructionSpecEntry("v_mov_b32", "VALU", "VOP1", "NONE", 1, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cvt_f32_i32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cvt_f32_u32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cvt_i32_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cvt_u32_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cvt_f16_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cvt_f32_f16", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_rndne_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_floor_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_ceil_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_trunc_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_fract_f32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_not_b32", "VALU", "VOP1", "NONE", 1, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_bfrev_b32", "VALU", "VOP1", "NONE", 1, 1.0, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_readfirstlane_b32", "VALU", "VOP1", "NONE", 2, 1.0, 2, 2),
    RdnaInstructionSpecEntry("v_exp_f32", "VALU_TRANS", "VOP1", "NONE", 4, 0.25, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_log_f32", "VALU_TRANS", "VOP1", "NONE", 4, 0.25, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_rcp_f32", "VALU_TRANS", "VOP1", "NONE", 4, 0.25, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_rsq_f32", "VALU_TRANS", "VOP1", "NONE", 4, 0.25, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_sqrt_f32", "VALU_TRANS", "VOP1", "NONE", 4, 0.25, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_sin_f32", "VALU_TRANS", "VOP1", "NONE", 4, 0.25, 2, 2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cos_f32", "VALU_TRANS", "VOP1", "NONE", 4, 0.25, 2, 2, can_promote_vop3=True),
    # VOP2 two-source vector ALU (vsrc1_index enforces VGPR in _e32 encoding)
    RdnaInstructionSpecEntry("v_add_f32", "VALU", "VOP2", "NONE", 2, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_sub_f32", "VALU", "VOP2", "NONE", 2, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_subrev_f32", "VALU", "VOP2", "NONE", 2, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_mul_f32", "VALU", "VOP2", "NONE", 2, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_fmac_f32", "VALU", "VOP2", "NONE", 2, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_fmaak_f32", "VALU", "VOP2", "NONE", 2, 1.0, 4, 4, vsrc1_index=2),
    RdnaInstructionSpecEntry("v_fmamk_f32", "VALU", "VOP2", "NONE", 2, 1.0, 4, 4, vsrc1_index=3),
    RdnaInstructionSpecEntry("v_max_f32", "VALU", "VOP2", "NONE", 2, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_min_f32", "VALU", "VOP2", "NONE", 2, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry(
      "v_max_num_f32",
      "VALU",
      "VOP2",
      "NONE",
      2,
      1.0,
      3,
      3,
      valid_archs=GFX12_ONLY_ARCHS,
      vsrc1_index=2,
      can_promote_vop3=True,
    ),
    RdnaInstructionSpecEntry(
      "v_min_num_f32",
      "VALU",
      "VOP2",
      "NONE",
      2,
      1.0,
      3,
      3,
      valid_archs=GFX12_ONLY_ARCHS,
      vsrc1_index=2,
      can_promote_vop3=True,
    ),
    RdnaInstructionSpecEntry("v_and_b32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_or_b32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_xor_b32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_lshlrev_b32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_lshrrev_b32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_ashrrev_i32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_add_nc_u32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_sub_nc_u32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 3, vsrc1_index=2, can_promote_vop3=True),
    RdnaInstructionSpecEntry(
      "v_add_co_ci_u32", "VALU", "VOP2", "NONE", 1, 1.0, 5, 5, vsrc1_index=3, can_promote_vop3=True
    ),
    RdnaInstructionSpecEntry(
      "v_sub_co_ci_u32", "VALU", "VOP2", "NONE", 1, 1.0, 5, 5, vsrc1_index=3, can_promote_vop3=True
    ),
    RdnaInstructionSpecEntry("v_cndmask_b32", "VALU", "VOP2", "NONE", 1, 1.0, 3, 4, vsrc1_index=2, can_promote_vop3=True),
    # VOP3 64-bit three-source / carry-out / lane-permute VALU
    RdnaInstructionSpecEntry("v_fma_f32", "VALU", "VOP3", "NONE", 2, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_max3_f32", "VALU", "VOP3", "NONE", 2, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_min3_f32", "VALU", "VOP3", "NONE", 2, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_med3_f32", "VALU", "VOP3", "NONE", 2, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_mul_lo_u32", "VALU", "VOP3", "NONE", 4, 0.5, 3, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_mul_hi_u32", "VALU", "VOP3", "NONE", 4, 0.5, 3, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_mad_u32_u24", "VALU", "VOP3", "NONE", 2, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_add3_u32", "VALU", "VOP3", "NONE", 2, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_lshl_add_u32", "VALU", "VOP3", "NONE", 2, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_add_co_u32", "VALU", "VOP3", "NONE", 1, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_sub_co_u32", "VALU", "VOP3", "NONE", 1, 1.0, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_permlane16_b32", "DPP", "VOP3", "NONE", 2, 0.5, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_permlanex16_b32", "DPP", "VOP3", "NONE", 2, 0.5, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_readlane_b32", "VALU", "VOP3", "NONE", 2, 0.5, 3, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_writelane_b32", "VALU", "VOP3", "NONE", 2, 0.5, 3, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_div_scale_f32", "VALU_TRANS", "VOP3", "NONE", 4, 0.25, 5, 5, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_div_fmas_f32", "VALU_TRANS", "VOP3", "NONE", 4, 0.25, 4, 4, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_div_fixup_f32", "VALU_TRANS", "VOP3", "NONE", 4, 0.25, 4, 4, can_promote_vop3=True),
    # Explicit DPP Wave32 cross-lane operations
    RdnaInstructionSpecEntry("v_add_f32_dpp", "DPP", "DPP", "NONE", 2, 0.5, 3, 3, vsrc1_index=2),
    RdnaInstructionSpecEntry("v_max_f32_dpp", "DPP", "DPP", "NONE", 2, 0.5, 3, 3, vsrc1_index=2),
    RdnaInstructionSpecEntry(
      "v_max_num_f32_dpp", "DPP", "DPP", "NONE", 2, 0.5, 3, 3, valid_archs=GFX12_ONLY_ARCHS, vsrc1_index=2
    ),
    RdnaInstructionSpecEntry("v_mov_b32_dpp", "DPP", "DPP", "NONE", 2, 0.5, 2, 2),
    # VOPC vector comparisons writing vcc_lo / SGPR
    RdnaInstructionSpecEntry("v_cmp_eq_f32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_ne_f32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_nq_f32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_lt_f32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_le_f32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_gt_f32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_ge_f32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_eq_i32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_ne_i32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_lt_i32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_gt_i32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_eq_u32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_ne_u32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_lt_u32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_le_u32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_gt_u32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    RdnaInstructionSpecEntry("v_cmp_ge_u32", "VOPC", "VOPC", "NONE", 2, 1.0, 2, 3, can_promote_vop3=True),
    # VOPD Wave32 dual-issue operators (GFX11 / GFX12 only)
    RdnaInstructionSpecEntry(
      "v_dual_fmac_f32", "VOPD", "VOPD", "NONE", 2, 1.0, 3, 3, valid_archs=GFX11_PLUS_ARCHS, vsrc1_index=2
    ),
    RdnaInstructionSpecEntry(
      "v_dual_fma_f32", "VOPD", "VOPD", "NONE", 2, 1.0, 3, 4, valid_archs=GFX11_PLUS_ARCHS, vsrc1_index=2
    ),
    RdnaInstructionSpecEntry(
      "v_dual_add_f32", "VOPD", "VOPD", "NONE", 2, 1.0, 3, 3, valid_archs=GFX11_PLUS_ARCHS, vsrc1_index=2
    ),
    RdnaInstructionSpecEntry(
      "v_dual_sub_f32", "VOPD", "VOPD", "NONE", 2, 1.0, 3, 3, valid_archs=GFX11_PLUS_ARCHS, vsrc1_index=2
    ),
    RdnaInstructionSpecEntry(
      "v_dual_mul_f32", "VOPD", "VOPD", "NONE", 2, 1.0, 3, 3, valid_archs=GFX11_PLUS_ARCHS, vsrc1_index=2
    ),
    RdnaInstructionSpecEntry("v_dual_mov_b32", "VOPD", "VOPD", "NONE", 1, 1.0, 2, 2, valid_archs=GFX11_PLUS_ARCHS),
    RdnaInstructionSpecEntry(
      "v_dual_cndmask_b32", "VOPD", "VOPD", "NONE", 2, 1.0, 3, 3, valid_archs=GFX11_PLUS_ARCHS, vsrc1_index=2
    ),
    # VOP3P / WMMA Wave32 Matrix Cores (GFX11 / GFX11.5 / GFX12 only)
    RdnaInstructionSpecEntry(
      "v_wmma_f32_16x16x16_f16", "WMMA", "VOP3P", "NONE", 16, 0.0625, 4, 4, valid_archs=GFX11_PLUS_ARCHS
    ),
    RdnaInstructionSpecEntry(
      "v_wmma_f32_16x16x16_bf16", "WMMA", "VOP3P", "NONE", 16, 0.0625, 4, 4, valid_archs=GFX11_PLUS_ARCHS
    ),
    RdnaInstructionSpecEntry(
      "v_wmma_f16_16x16x16_f16", "WMMA", "VOP3P", "NONE", 16, 0.0625, 4, 4, valid_archs=GFX11_PLUS_ARCHS
    ),
    RdnaInstructionSpecEntry(
      "v_wmma_i32_16x16x16_iu8", "WMMA", "VOP3P", "NONE", 16, 0.0625, 4, 4, valid_archs=GFX11_PLUS_ARCHS
    ),
    RdnaInstructionSpecEntry("v_pk_fma_f16", "VALU", "VOP3P", "NONE", 2, 1.0, 4, 4),
    RdnaInstructionSpecEntry("v_pk_mul_f16", "VALU", "VOP3P", "NONE", 2, 1.0, 3, 3),
    RdnaInstructionSpecEntry("v_pk_add_f16", "VALU", "VOP3P", "NONE", 2, 1.0, 3, 3),
    # Scalar ALU (SOP1 / SOP2 / SOPK / SOPC)
    RdnaInstructionSpecEntry("s_mov_b32", "SALU", "SOP1", "NONE", 1, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_mov_b64", "SALU", "SOP1", "NONE", 1, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_not_b32", "SALU", "SOP1", "NONE", 1, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_and_saveexec_b32", "SALU", "SOP1", "NONE", 1, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_or_saveexec_b32", "SALU", "SOP1", "NONE", 1, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_movk_i32", "SALU", "SOPK", "NONE", 1, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_addk_i32", "SALU", "SOPK", "NONE", 1, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_mulk_i32", "SALU", "SOPK", "NONE", 2, 1.0, 2, 2),
    RdnaInstructionSpecEntry("s_waitcnt_depctr", "WAIT", "SOPK", "NONE", 1, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_add_i32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_sub_i32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_add_u32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_sub_u32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_addc_u32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_subb_u32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_add_co_i32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3, valid_archs=GFX12_ONLY_ARCHS),
    RdnaInstructionSpecEntry("s_add_co_u32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3, valid_archs=GFX12_ONLY_ARCHS),
    RdnaInstructionSpecEntry("s_mul_i32", "SALU", "SOP2", "NONE", 2, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_and_b32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_and_b64", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_or_b32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_xor_b32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_lshl_b32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_lshr_b32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_ashr_i32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_cselect_b32", "SALU", "SOP2", "NONE", 1, 1.0, 3, 3),
    RdnaInstructionSpecEntry("s_cmp_eq_i32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_lg_i32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_lt_i32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_le_i32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_gt_i32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_ge_i32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_eq_u32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_lg_u32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_lt_u32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_le_u32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_gt_u32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cmp_ge_u32", "SALU", "SOPP", "NONE", 1, 1.0, 2, 2, has_dest_operand=False),
    # Scalar Control Flow & Wait Counters (SOPP)
    RdnaInstructionSpecEntry("s_branch", "BRANCH", "SOPP", "NONE", 4, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cbranch_scc0", "BRANCH", "SOPP", "NONE", 4, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cbranch_scc1", "BRANCH", "SOPP", "NONE", 4, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cbranch_vccz", "BRANCH", "SOPP", "NONE", 4, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cbranch_vccnz", "BRANCH", "SOPP", "NONE", 4, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cbranch_execz", "BRANCH", "SOPP", "NONE", 4, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_cbranch_execnz", "BRANCH", "SOPP", "NONE", 4, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry(
      "s_barrier", "WAIT", "SOPP", "NONE", 8, 0.25, 0, 0, valid_archs=PRE_GFX12_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_barrier_signal", "WAIT", "SOP1", "NONE", 4, 0.5, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_barrier_wait", "WAIT", "SOPP", "NONE", 8, 0.25, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry("s_endpgm", "BRANCH", "SOPP", "NONE", 4, 1.0, 0, 0, has_dest_operand=False),
    RdnaInstructionSpecEntry("s_nop", "WAIT", "SOPP", "NONE", 1, 1.0, 1, 1, has_dest_operand=False),
    RdnaInstructionSpecEntry(
      "s_waitcnt", "WAIT", "SOPP", "NONE", 1, 1.0, 0, 4, valid_archs=PRE_GFX12_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_waitcnt_vscnt", "WAIT", "SOPK", "NONE", 1, 1.0, 2, 2, valid_archs=PRE_GFX12_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_wait_loadcnt", "WAIT", "SOPP", "NONE", 1, 1.0, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_wait_storecnt", "WAIT", "SOPP", "NONE", 1, 1.0, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_wait_kmcnt", "WAIT", "SOPP", "NONE", 1, 1.0, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_wait_dscnt", "WAIT", "SOPP", "NONE", 1, 1.0, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_wait_bvhcnt", "WAIT", "SOPP", "NONE", 1, 1.0, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_wait_samplecnt", "WAIT", "SOPP", "NONE", 1, 1.0, 1, 1, valid_archs=GFX12_ONLY_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "s_delay_alu", "WAIT", "SOPP", "NONE", 1, 1.0, 0, 2, valid_archs=GFX11_PLUS_ARCHS, has_dest_operand=False
    ),
    # Scalar Memory (SMEM - increments LGKMCNT_SMEM)
    RdnaInstructionSpecEntry("s_load_dword", "SMEM", "SMEM", "LGKMCNT_SMEM", 16, 0.5, 3, 3),
    RdnaInstructionSpecEntry("s_load_dwordx2", "SMEM", "SMEM", "LGKMCNT_SMEM", 16, 0.5, 3, 3),
    RdnaInstructionSpecEntry("s_load_dwordx4", "SMEM", "SMEM", "LGKMCNT_SMEM", 16, 0.5, 3, 3),
    RdnaInstructionSpecEntry("s_load_dwordx8", "SMEM", "SMEM", "LGKMCNT_SMEM", 20, 0.25, 3, 3),
    RdnaInstructionSpecEntry("s_load_b32", "SMEM", "SMEM", "LGKMCNT_SMEM", 16, 0.5, 3, 3, valid_archs=GFX11_PLUS_ARCHS),
    RdnaInstructionSpecEntry("s_load_b64", "SMEM", "SMEM", "LGKMCNT_SMEM", 16, 0.5, 3, 3, valid_archs=GFX11_PLUS_ARCHS),
    RdnaInstructionSpecEntry("s_load_b128", "SMEM", "SMEM", "LGKMCNT_SMEM", 16, 0.5, 3, 3, valid_archs=GFX11_PLUS_ARCHS),
    RdnaInstructionSpecEntry("s_load_b256", "SMEM", "SMEM", "LGKMCNT_SMEM", 20, 0.25, 3, 3, valid_archs=GFX11_PLUS_ARCHS),
    # Global Vector Memory (GLOBAL / VGLOBAL - increments VMCNT or VSCNT)
    RdnaInstructionSpecEntry("global_load_dword", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.5, 3, 3),
    RdnaInstructionSpecEntry("global_load_dwordx2", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.5, 3, 3),
    RdnaInstructionSpecEntry("global_load_dwordx4", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.25, 3, 3),
    RdnaInstructionSpecEntry(
      "global_load_b32", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.5, 3, 3, valid_archs=GFX11_PLUS_ARCHS
    ),
    RdnaInstructionSpecEntry(
      "global_load_b64", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.5, 3, 3, valid_archs=GFX11_PLUS_ARCHS
    ),
    RdnaInstructionSpecEntry(
      "global_load_b128", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.25, 3, 3, valid_archs=GFX11_PLUS_ARCHS
    ),
    RdnaInstructionSpecEntry("global_load_u8", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.5, 3, 3),
    RdnaInstructionSpecEntry("global_load_u16", "VMEM_LOAD", "GLOBAL", "VMCNT", 64, 0.5, 3, 3),
    RdnaInstructionSpecEntry(
      "global_store_dword", "VMEM_STORE", "GLOBAL", "VSCNT", 16, 0.5, 3, 3, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "global_store_dwordx2", "VMEM_STORE", "GLOBAL", "VSCNT", 16, 0.5, 3, 3, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "global_store_dwordx4", "VMEM_STORE", "GLOBAL", "VSCNT", 16, 0.25, 3, 3, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "global_store_b32",
      "VMEM_STORE",
      "GLOBAL",
      "VSCNT",
      16,
      0.5,
      3,
      3,
      valid_archs=GFX11_PLUS_ARCHS,
      has_dest_operand=False,
    ),
    RdnaInstructionSpecEntry(
      "global_store_b64",
      "VMEM_STORE",
      "GLOBAL",
      "VSCNT",
      16,
      0.5,
      3,
      3,
      valid_archs=GFX11_PLUS_ARCHS,
      has_dest_operand=False,
    ),
    RdnaInstructionSpecEntry(
      "global_store_b128",
      "VMEM_STORE",
      "GLOBAL",
      "VSCNT",
      16,
      0.25,
      3,
      3,
      valid_archs=GFX11_PLUS_ARCHS,
      has_dest_operand=False,
    ),
    # Local Data Share (DS - increments LGKMCNT_LDS)
    RdnaInstructionSpecEntry("ds_read_b32", "LDS", "DS", "LGKMCNT_LDS", 12, 0.5, 2, 2),
    RdnaInstructionSpecEntry("ds_read_b64", "LDS", "DS", "LGKMCNT_LDS", 12, 0.5, 2, 2),
    RdnaInstructionSpecEntry("ds_read_b128", "LDS", "DS", "LGKMCNT_LDS", 16, 0.25, 2, 2),
    RdnaInstructionSpecEntry("ds_write_b32", "LDS", "DS", "LGKMCNT_LDS", 8, 0.5, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("ds_write_b64", "LDS", "DS", "LGKMCNT_LDS", 8, 0.5, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("ds_write_b128", "LDS", "DS", "LGKMCNT_LDS", 12, 0.25, 2, 2, has_dest_operand=False),
    RdnaInstructionSpecEntry("ds_load_b32", "LDS", "DS", "LGKMCNT_LDS", 12, 0.5, 2, 2, valid_archs=GFX11_PLUS_ARCHS),
    RdnaInstructionSpecEntry("ds_load_b64", "LDS", "DS", "LGKMCNT_LDS", 12, 0.5, 2, 2, valid_archs=GFX11_PLUS_ARCHS),
    RdnaInstructionSpecEntry("ds_load_b128", "LDS", "DS", "LGKMCNT_LDS", 16, 0.25, 2, 2, valid_archs=GFX11_PLUS_ARCHS),
    RdnaInstructionSpecEntry(
      "ds_store_b32", "LDS", "DS", "LGKMCNT_LDS", 8, 0.5, 2, 2, valid_archs=GFX11_PLUS_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "ds_store_b64", "LDS", "DS", "LGKMCNT_LDS", 8, 0.5, 2, 2, valid_archs=GFX11_PLUS_ARCHS, has_dest_operand=False
    ),
    RdnaInstructionSpecEntry(
      "ds_store_b128", "LDS", "DS", "LGKMCNT_LDS", 12, 0.25, 2, 2, valid_archs=GFX11_PLUS_ARCHS, has_dest_operand=False
    ),
  )


CANONICAL_RDNA_SPECS: dict[str, RdnaInstructionSpecEntry] = {
  entry.mnemonic: entry for entry in _build_canonical_rdna_entries()
}


def resolve_rdna_instruction_spec(
  opcode: str,
) -> tuple[RdnaInstructionSpecEntry | None, str, str | None]:
  """Resolve an RDNA opcode (stripping `_e32`, `_e64`, or `_dpp` suffix when needed) to its spec.

  Args:
      opcode: Raw RDNA opcode string (e.g. `'v_add_f32_e32'`, `'v_add_f32_e64'`, `'v_add_f32_dpp'`).

  Returns:
      Triple `(spec_or_none, normalized_base_mnemonic, explicit_suffix_or_none)`.
  """
  norm = opcode.strip().lower()
  direct = CANONICAL_RDNA_SPECS.get(norm)
  if direct is not None:
    sfx = "_dpp" if norm.endswith("_dpp") else None
    return direct, norm, sfx

  for suffix in ("_e32", "_e64", "_dpp"):
    if norm.endswith(suffix):
      stem = norm[: -len(suffix)]
      base_spec = CANONICAL_RDNA_SPECS.get(stem)
      if base_spec is not None:
        return base_spec, stem, suffix
  return None, norm, None


def build_canonical_rdna_ghost_isa_refs() -> dict[str, GhostIsaRef]:
  """Hydrate `GhostIsaRef` records for all `CANONICAL_RDNA_SPECS` entries and `_e32`/`_e64` variants.

  Returns:
      Dictionary mapping canonical and suffixed RDNA mnemonics to `GhostIsaRef` models.
  """
  refs: dict[str, GhostIsaRef] = {}
  for entry in CANONICAL_RDNA_SPECS.values():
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
    archs_json: list[JsonValue] = list(entry.valid_archs)
    ref = GhostIsaRef(
      name=entry.mnemonic,
      api_path=f"rdna.inst.{entry.mnemonic}",
      kind="instruction",
      params=params,
      docstring=f"AMD RDNA {entry.mnemonic} instruction ({entry.pipe} / {entry.default_encoding}).",
      environment_tags=["rocm", "amdhsa", *entry.valid_archs],
      domain_type="instruction",
      control_codes=IsaControlCodesSpec(
        latency=entry.fixed_latency,
        stall_count=max(1, min(15, entry.fixed_latency)),
        yield_flag=entry.fixed_latency >= 4,
        write_barrier=None,
        read_barrier=None,
        wait_barrier_mask=0,
      ),
      instruction_modifiers=["_e32", "_e64"] if entry.can_promote_vop3 else [],
      supported_architectures=list(entry.valid_archs),
      operand_signatures=sigs,
      issue_rate=entry.issue_rate,
      domain_metadata={
        "pipe": entry.pipe,
        "encoding": entry.default_encoding,
        "counter_kind": entry.counter_kind,
        "valid_architectures": archs_json,
        "operand_signatures": sigs_json,
      },
    )
    refs[entry.mnemonic] = ref
    if entry.can_promote_vop3:
      for sfx in ("_e32", "_e64"):
        suffixed = f"{entry.mnemonic}{sfx}"
        refs[suffixed] = ref.model_copy(update={"name": suffixed, "api_path": f"rdna.inst.{suffixed}"})
  return refs


def _strip_source_mods(op_text: str) -> tuple[str, list[str]]:
  """Strip leading `-` and surrounding `|...|` VOP3 source modifiers from an operand string.

  Args:
      op_text: Raw operand string (e.g. `'-|v1|'`, `'|s0|'`, `'v2'`).

  Returns:
      Pair `(clean_operand, detected_modifier_tokens)`.
  """
  t = op_text.strip()
  if _IMM_LITERAL_RE.match(t) is not None:
    return t, []
  detected: list[str] = []
  if t.startswith("-"):
    detected.append("-src")
    t = t[1:].strip()
  if t.startswith("|") and t.endswith("|") and len(t) >= 3:
    detected.append("|src|")
    t = t[1:-1].strip()
  return t, detected


def _check_rdna_operand_register(
  clean_op: str,
  profile: GfxArchProfileSpec,
  report: GroundingReport,
) -> None:
  """Validate a stripped RDNA operand token for register bounds and 2/4/8-register tuple alignment.

  Args:
      clean_op: Stripped operand string (`'v0'`, `'v[0:7]'`, `'s[0:1]'`, `'0x10'`).
      profile: Target `GfxArchProfileSpec`.
      report: Mutable `GroundingReport` collecting diagnostics.
  """
  low = clean_op.lower()
  if (
    not clean_op
    or low in _SPECIAL_OPERANDS
    or _IMM_LITERAL_RE.match(clean_op)
    or low.startswith((".", "l_", "bb", "vmcnt(", "lgkmcnt(", "expcnt(", "vscnt(", "instid", "instskip"))
  ):
    return

  m_slice = _SLICE_REG_RE.match(clean_op)
  if m_slice is not None:
    bank = m_slice.group(1).lower()
    start = int(m_slice.group(2))
    end = int(m_slice.group(3))
    width = end - start + 1
    max_idx = profile.max_sgprs - 1 if bank == "s" else profile.max_vgprs - 1
    if end < start or end > max_idx:
      report.add_diagnostic(
        field="operands",
        message=f"Register slice '{clean_op}' exceeds physical {bank.upper()}GPR range 0..{max_idx}.",
        severity=DiagnosticSeverity.ERROR,
      )
      return
    if width == 8:
      if start % 4 != 0:
        report.add_diagnostic(
          field="operands",
          message=f"8-register slice '{clean_op}' requires 4-register aligned start index.",
          severity=DiagnosticSeverity.ERROR,
        )
      if bank == "a":
        report.add_diagnostic(
          field="operands",
          message=f"CDNA accumulator slice '{clean_op}' is illegal on Wave32 RDNA '{profile.gfx_arch}'.",
          severity=DiagnosticSeverity.ERROR,
        )
      return

  if _REG_TOKEN_RE.match(clean_op):
    for err in validate_rdna_register(clean_op, gfx_arch=profile.snapshot_arch_tag):
      report.add_diagnostic(field="operands", message=err, severity=DiagnosticSeverity.ERROR)


def _check_wmma_operand_widths(
  clean_ops: list[str],
  profile: GfxArchProfileSpec,
  opcode: str,
  report: GroundingReport,
) -> None:
  """Verify RDNA3 (`8`-VGPR `A`/`B`) vs RDNA4 (`4`-VGPR `A`/`B`) WMMA fragment slice widths.

  Args:
      clean_ops: Stripped operand strings `[vdst, src0, src1, src2]`.
      profile: Target `GfxArchProfileSpec`.
      opcode: WMMA mnemonic.
      report: Mutable `GroundingReport` collecting diagnostics.
  """
  if len(clean_ops) != 4:
    return
  expected_ab = 8 if profile.wmma_generation == 1 else 4
  expected_cd = 4 if "_f16_16x16x16_" in opcode.lower() and profile.wmma_generation == 2 else 8
  expected_widths = (expected_cd, expected_ab, expected_ab, expected_cd)
  for pos, (op_tok, req_w) in enumerate(zip(clean_ops, expected_widths, strict=True)):
    m_sl = _SLICE_REG_RE.match(op_tok)
    if m_sl is None or m_sl.group(1).lower() != "v":
      report.add_diagnostic(
        field="operands",
        message=f"WMMA operand {pos} ('{op_tok}') on '{profile.gfx_arch}' must be a {req_w}-VGPR slice.",
        severity=DiagnosticSeverity.ERROR,
      )
      continue
    got_w = int(m_sl.group(3)) - int(m_sl.group(2)) + 1
    if got_w != req_w:
      report.add_diagnostic(
        field="operands",
        message=(f"WMMA operand {pos} ('{op_tok}') on '{profile.gfx_arch}' requires {req_w} VGPRs, got {got_w}."),
        severity=DiagnosticSeverity.ERROR,
      )


def _check_encoding_and_modifiers(
  spec: RdnaInstructionSpecEntry,
  explicit_sfx: str | None,
  clean_ops: list[str],
  detected_mods: list[str],
  opcode: str,
  report: GroundingReport,
) -> None:
  """Validate `_e32`/`_e64` encoding legality, VOP2 `vsrc1` VGPR placement, and VOP3 modifiers.

  Args:
      spec: Resolved `RdnaInstructionSpecEntry`.
      explicit_sfx: Explicit suffix (`'_e32'`, `'_e64'`, `'_dpp'`, or `None`).
      clean_ops: Stripped operand list.
      detected_mods: Combined source (`-src`, `|src|`) and trailing modifiers.
      opcode: Raw instruction opcode.
      report: Mutable `GroundingReport` collecting diagnostics.
  """
  if explicit_sfx in ("_e32", "_e64") and not spec.can_promote_vop3:
    report.add_diagnostic(
      field="encoding",
      message=f"Instruction '{opcode}' does not support explicit '{explicit_sfx}' encoding.",
      severity=DiagnosticSeverity.ERROR,
    )

  is_forced_e32 = explicit_sfx == "_e32"
  has_vop3_mod = any(m.lower() in ("-src", "|src|", "clamp") or m.lower().startswith("omod:") for m in detected_mods)

  eff_encoding: str = spec.default_encoding
  if explicit_sfx == "_e64" or (has_vop3_mod and spec.can_promote_vop3 and not is_forced_e32):
    eff_encoding = "VOP3"
  elif explicit_sfx == "_dpp":
    eff_encoding = "DPP"

  for mod_err in validate_rdna_modifiers(detected_mods, encoding=eff_encoding):
    report.add_diagnostic(field="modifiers", message=mod_err, severity=DiagnosticSeverity.ERROR)

  # Hardware VOP2/DPP/VOPD vsrc1 constraint: vsrc1 MUST be a 32-bit VGPR in non-VOP3 encodings
  if eff_encoding in ("VOP2", "DPP", "VOPD") and spec.vsrc1_index is not None and len(clean_ops) > spec.vsrc1_index:
    vsrc1_tok = clean_ops[spec.vsrc1_index]
    is_cndmask_e64 = (
      spec.mnemonic == "v_cndmask_b32"
      and not is_forced_e32
      and len(clean_ops) == 4
      and clean_ops[3].lower() not in ("vcc_lo", "vcc")
    )
    if not is_cndmask_e64 and _VGPR_SINGLE_RE.match(vsrc1_tok) is None:
      report.add_diagnostic(
        field="operands",
        message=(
          f"Operand {spec.vsrc1_index} ('{vsrc1_tok}') of '{opcode}' occupies VOP2 vsrc1 and must be a 32-bit VGPR."
        ),
        severity=DiagnosticSeverity.ERROR,
      )


def verify_canonical_rdna_instruction(
  opcode: str,
  operands: typing.Sequence[str],
  modifiers: typing.Sequence[str] | None = None,
  gfx_arch: str = "gfx1030",
) -> Result[SwitcherooDomainError, GroundingReport]:
  """Verify an RDNA instruction mnemonic, operands, and modifiers against GFX hardware rules.

  Args:
      opcode: RDNA instruction mnemonic (e.g. `'v_fmac_f32'`, `'global_load_b32'`, `'s_waitcnt'`).
      operands: Sequence of rendered operand strings.
      modifiers: Optional sequence of trailing instruction modifier tokens (`'offset:16'`, `'row_shr:1'`).
      gfx_arch: Target GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).

  Returns:
      `Ok(GroundingReport)` when legal on `gfx_arch`, or `Err(IsaBinaryCodecFault)` on violation.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  if isinstance(prof_res, Err):
    return prof_res
  profile = prof_res.value

  spec, base_mnem, explicit_sfx = resolve_rdna_instruction_spec(opcode)
  if spec is None:
    return Err(
      IsaBinaryCodecFault(
        dialect="rdna",
        sm_arch=profile.gfx_arch,
        stage="validation",
        mnemonic=opcode,
        detail=f"Unrecognized or non-existent AMD RDNA mnemonic '{opcode}'.",
      )
    )

  report = GroundingReport(is_grounded=True, target="rdna", symbol=base_mnem)

  if profile.gfx_arch not in spec.valid_archs:
    report.add_diagnostic(
      field="architecture",
      message=(
        f"Instruction '{opcode}' is not supported on '{profile.gfx_arch}' (requires {', '.join(spec.valid_archs)})."
      ),
      severity=DiagnosticSeverity.ERROR,
    )

  for uarch_err in validate_rdna_microarchitecture(
    base_mnem,
    gfx_arch=profile.snapshot_arch_tag,
    wave_size=profile.wave_size,
  ):
    report.add_diagnostic(field="architecture", message=uarch_err, severity=DiagnosticSeverity.ERROR)

  if not (spec.min_operands <= len(operands) <= spec.max_operands):
    report.add_diagnostic(
      field="operands",
      message=(
        f"Instruction '{opcode}' requires {spec.min_operands}..{spec.max_operands} operands, got {len(operands)}."
      ),
      severity=DiagnosticSeverity.ERROR,
    )

  clean_ops: list[str] = []
  detected_mods: list[str] = list(modifiers) if modifiers is not None else []
  for raw_op in operands:
    stripped, src_mods = _strip_source_mods(raw_op)
    clean_ops.append(stripped)
    detected_mods.extend(src_mods)
    _check_rdna_operand_register(stripped, profile, report)

  _check_encoding_and_modifiers(spec, explicit_sfx, clean_ops, detected_mods, opcode, report)

  if spec.pipe == "WMMA":
    _check_wmma_operand_widths(clean_ops, profile, opcode, report)

  errors = [
    d.message
    for d in report.diagnostics
    if not isinstance(d, GroundingDiagnostic) or d.severity == DiagnosticSeverity.ERROR
  ]
  if errors:
    return Err(
      IsaBinaryCodecFault(
        dialect="rdna",
        sm_arch=profile.gfx_arch,
        stage="validation",
        mnemonic=opcode,
        detail="; ".join(errors),
      )
    )
  return Ok(report)


def _vgpr_index_or_none(op_tok: str) -> int | None:
  """Extract the integer index from a single-VGPR token `'v<N>'`, or return `None`.

  Args:
      op_tok: Stripped operand token.

  Returns:
      Integer VGPR index `0..255` or `None`.
  """
  m = _VGPR_SINGLE_RE.match(op_tok.strip())
  return int(m.group(1)) if m is not None else None


def verify_rdna_dual_instruction(
  dual: RdnaDualInstruction,
  gfx_arch: str = "gfx1100",
) -> Result[SwitcherooDomainError, GroundingReport]:
  """Verify a GFX11/GFX12 Wave32 VOPD `RdnaDualInstruction` against opcode, parity, and port rules.

  Args:
      dual: Dual-issue `RdnaDualInstruction` CST node (`op_x :: op_y`).
      gfx_arch: Target GFX architecture (`'gfx1100'`, `'gfx1150'`, `'gfx1200'`).

  Returns:
      `Ok(GroundingReport)` when legal, or `Err(IsaBinaryCodecFault)` on VOPD violation.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  if isinstance(prof_res, Err):
    return prof_res
  profile = prof_res.value
  if not profile.supports_vopd:
    return Err(
      IsaBinaryCodecFault(
        dialect="rdna",
        sm_arch=profile.gfx_arch,
        stage="vopd",
        mnemonic=f"{dual.op_x.opcode}::{dual.op_y.opcode}",
        detail=f"VOPD dual-issue instructions are not supported on '{profile.gfx_arch}'.",
      )
    )

  ops_x = [op.to_text().strip() for op in dual.op_x.operands]
  ops_y = [op.to_text().strip() for op in dual.op_y.operands]
  mods_x = [m.to_text().strip() for m in dual.op_x.modifiers]
  mods_y = [m.to_text().strip() for m in dual.op_y.modifiers]

  res_x = verify_canonical_rdna_instruction(dual.op_x.opcode, ops_x, mods_x, gfx_arch=profile.gfx_arch)
  if isinstance(res_x, Err):
    return res_x
  res_y = verify_canonical_rdna_instruction(dual.op_y.opcode, ops_y, mods_y, gfx_arch=profile.gfx_arch)
  if isinstance(res_y, Err):
    return res_y

  opx_map: dict[str, JsonValue] = {
    "mnemonic": dual.op_x.opcode.lower(),
    "dst": ops_x[0] if ops_x else "",
    "src0": ops_x[1] if len(ops_x) > 1 else "",
    "src1": ops_x[2] if len(ops_x) > 2 else "",
  }
  opy_map: dict[str, JsonValue] = {
    "mnemonic": dual.op_y.opcode.lower(),
    "dst": ops_y[0] if ops_y else "",
    "src0": ops_y[1] if len(ops_y) > 1 else "",
    "src1": ops_y[2] if len(ops_y) > 2 else "",
  }
  vopd_errs = list(validate_vopd_pairing(opx_map, opy_map, gfx_arch="GFX11/RDNA3"))

  dst_x = _vgpr_index_or_none(ops_x[0]) if ops_x else None
  dst_y = _vgpr_index_or_none(ops_y[0]) if ops_y else None
  if dst_x is None or dst_y is None or (dst_x % 2) == (dst_y % 2):
    vopd_errs.append(
      f"VOPD destination VGPR parity conflict: '{ops_x[0] if ops_x else ''}' and "
      f"'{ops_y[0] if ops_y else ''}' must have opposite even/odd parity."
    )

  for port_idx in (1, 2):
    vx = _vgpr_index_or_none(ops_x[port_idx]) if len(ops_x) > port_idx else None
    vy = _vgpr_index_or_none(ops_y[port_idx]) if len(ops_y) > port_idx else None
    if vx is not None and vy is not None and vx != vy and (vx % 4) == (vy % 4):
      vopd_errs.append(f"VOPD source port {port_idx - 1} VGPR bank conflict: 'v{vx}' and 'v{vy}' share bank {vx % 4}.")

  if vopd_errs:
    return Err(
      IsaBinaryCodecFault(
        dialect="rdna",
        sm_arch=profile.gfx_arch,
        stage="vopd",
        mnemonic=f"{dual.op_x.opcode}::{dual.op_y.opcode}",
        detail="; ".join(vopd_errs),
      )
    )
  return Ok(GroundingReport(is_grounded=True, target="rdna", symbol=f"{dual.op_x.opcode}::{dual.op_y.opcode}"))


def verify_rdna_node(
  node: RdnaNode,
  gfx_arch: str = "gfx1030",
) -> Result[SwitcherooDomainError, GroundingReport | None]:
  """Verify any `RdnaNode` (dispatching `RdnaDualInstruction` and `RdnaInstruction`, ignoring trivia).

  Args:
      node: RDNA CST node.
      gfx_arch: Target GFX architecture identifier.

  Returns:
      `Ok(GroundingReport)` for instructions, `Ok(None)` for labels/comments/directives, or `Err`.
  """
  if isinstance(node, RdnaDualInstruction):
    return verify_rdna_dual_instruction(node, gfx_arch=gfx_arch)
  if isinstance(node, RdnaInstruction):
    ops = [op.to_text().strip() for op in node.operands]
    mods = [m.to_text().strip() for m in node.modifiers]
    return verify_canonical_rdna_instruction(node.opcode, ops, mods, gfx_arch=gfx_arch)
  return Ok(None)
