r"""Pure-Python AMDHSA Code Object v5 ELF64 `.hsaco` Container Builder & Disassembler (`gfx1030` - `gfx1200`).

Constructs and parses spec-compliant 64-bit little-endian AMD ROCm / HSA `.hsaco` ELF binaries
(`EM_AMDGPU = 224`, `ELFOSABI_AMDGPU_HSA = 64`, `ELFABIVERSION_AMDGPU_HSA_V5 = 3`, `ET_DYN = 3`)
with zero non-stdlib binary dependencies:

- `.shstrtab`, `.strtab`, and `.symtab` (`<kernel>` `STB_GLOBAL | STT_FUNC` and `<kernel>.kd`
  `STB_GLOBAL | STT_OBJECT` size `64`).
- `.note` (`SHT_NOTE = 7`, `SHF_ALLOC`) carrying `NT_AMDGPU_METADATA = 32` (`"AMDGPU\\0"`) serialized
  with our pure-Python closed-ADT `MsgPackValue` codec.
- `.rodata` (`SHT_PROGBITS`, `SHF_ALLOC`, 64-byte aligned, `vaddr = 0x1000`) carrying the 64-byte
  `amdhsa_kernel_descriptor_t` (`compute_pgm_rsrc1/2/3`, `kernel_code_properties`,
  `kernel_code_entry_byte_offset = 0x1000`).
- `.text` (`SHT_PROGBITS`, `SHF_ALLOC | SHF_EXECINSTR`, 256-byte aligned, `vaddr = 0x2000`) carrying
  encoded 32-, 64-, and 96-bit RDNA machine words.
- `PT_NOTE` and `PT_LOAD` program headers ready for `hipModuleLoadData` and `llvm-objdump -d`.
"""

from __future__ import annotations

import dataclasses
import struct

from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo.core.compiler.backends.rdna.abi import (
  RdnaKernelAbiPlan,
  RdnaKernelParamSpec,
  build_amdgpu_metadata_block,
  build_amdhsa_kernel_descriptor_block,
  build_amdhsa_metadata_msgpack,
  parse_amdhsa_metadata_msgpack,
)
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  GfxArchProfileSpec,
  get_gfx_arch_profile_by_elf_mach,
)
from ml_switcheroo.core.compiler.backends.rdna.encoder import (
  decode_rdna_program,
  encode_rdna_program,
)
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaDirective,
  RdnaLabel,
  RdnaModule,
  RdnaNode,
)
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

ELF_MAGIC: bytes = b"\x7fELF"
ELFCLASS64: int = 2
ELFDATA2LSB: int = 1
EV_CURRENT: int = 1
ELFOSABI_AMDGPU_HSA: int = 64
ELFABIVERSION_AMDGPU_HSA_V5: int = 3
ET_DYN: int = 3
EM_AMDGPU: int = 224

PT_LOAD: int = 1
PT_NOTE: int = 4
PF_X: int = 0x1
PF_R: int = 0x4

SHT_NULL: int = 0
SHT_PROGBITS: int = 1
SHT_SYMTAB: int = 2
SHT_STRTAB: int = 3
SHT_NOTE: int = 7

SHF_ALLOC: int = 0x2
SHF_EXECINSTR: int = 0x4

STB_GLOBAL: int = 1
STT_OBJECT: int = 1
STT_FUNC: int = 2
STT_SECTION: int = 3

NT_AMDGPU_METADATA: int = 32
KERNEL_DESCRIPTOR_SIZE: int = 64

_NOTE_VADDR: int = 0x0800
_RODATA_VADDR: int = 0x1000
_TEXT_VADDR: int = 0x2000

_EHDR_FMT: str = "<16sHHIQQQIHHHHHH"
_PHDR_FMT: str = "<IIQQQQQQ"
_SHDR_FMT: str = "<IIQQQQIIQQ"
_SYM_FMT: str = "<IBBHQQ"
_EHDR_SIZE: int = 64
_PHDR_SIZE: int = 56
_SHDR_SIZE: int = 64
_SYM_SIZE: int = 24


@dataclasses.dataclass(frozen=True, slots=True)
class HsacoBuildRequest:
  """Configuration bundle for assembling a standalone AMDHSA Code Object v5 ELF64 `.hsaco` binary.

  Attributes:
      abi_plan: Planned `s[0:1]` kernarg parameter layout and `GfxArchProfileSpec`.
      nodes: Scheduled `RdnaNode` sequence for `.text`.
      used_vgprs: Physical Wave32 VGPR high-water count (`4..256`).
      used_sgprs: Physical Wavefront SGPR high-water count (`8..106`).
      lds_bytes: Static Local Data Share (`group_segment_fixed_size`) allocation in bytes.
  """

  abi_plan: RdnaKernelAbiPlan
  nodes: tuple[RdnaNode, ...]
  used_vgprs: int = 8
  used_sgprs: int = 8
  lds_bytes: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class DecodedHsacoKernel:
  """Decoded representation of an AMDHSA Code Object v5 ELF64 `.hsaco` binary.

  Attributes:
      kernel_name: Recovered global kernel symbol name.
      profile: Target `GfxArchProfileSpec` extracted from `EM_AMDGPU` `e_flags`.
      params: Tuple of `RdnaKernelParamSpec` descriptors unpacked from `NT_AMDGPU_METADATA`.
      used_vgprs: Physical VGPR count unpacked from metadata / `.rodata` kernel descriptor.
      used_sgprs: Physical SGPR count unpacked from metadata / `.rodata` kernel descriptor.
      lds_bytes: Static LDS byte size (`group_segment_fixed_size`).
      module: Disassembled `RdnaModule` CST containing directives, entry label, instructions, and metadata.
  """

  kernel_name: str
  profile: GfxArchProfileSpec
  params: tuple[RdnaKernelParamSpec, ...]
  used_vgprs: int
  used_sgprs: int
  lds_bytes: int
  module: RdnaModule


class _ElfStringTable:
  """Deterministic builder for ELF `.strtab` and `.shstrtab` string tables."""

  def __init__(self) -> None:
    """Initialize string table with leading NUL byte at offset `0`."""
    self._buf = bytearray(b"\x00")
    self._offsets: dict[str, int] = {"": 0}

  def intern(self, text: str) -> int:
    """Insert `text` (NUL-terminated UTF-8) if absent and return its byte offset.

    Args:
        text: Symbol or section name.

    Returns:
        Byte offset inside the string table.
    """
    existing = self._offsets.get(text)
    if existing is not None:
      return existing
    off = len(self._buf)
    self._buf.extend(text.encode("utf-8") + b"\x00")
    self._offsets[text] = off
    return off

  def to_bytes(self) -> bytes:
    """Serialize the string table buffer.

    Returns:
        Immutable string table bytes.
    """
    return bytes(self._buf)


def _align_up(offset: int, align: int) -> int:
  """Round `offset` up to the next multiple of `align`.

  Args:
      offset: Current byte cursor.
      align: Power-of-two alignment boundary.

  Returns:
      Aligned byte offset.
  """
  if align <= 1:
    return offset
  rem = offset % align
  return offset if rem == 0 else offset + (align - rem)


def _build_kernel_descriptor_64(
  profile: GfxArchProfileSpec,
  *,
  kernarg_size: int,
  used_vgprs: int,
  used_sgprs: int,
  lds_bytes: int,
  entry_byte_offset: int,
) -> bytes:
  """Pack the 64-byte AMDHSA Code Object v5 `amdhsa_kernel_descriptor_t` for `.rodata`.

  Args:
      profile: Target `GfxArchProfileSpec`.
      kernarg_size: Total kernarg segment size in bytes.
      used_vgprs: Physical Wave32 VGPR count.
      used_sgprs: Physical SGPR count.
      lds_bytes: Static LDS byte allocation.
      entry_byte_offset: Signed byte delta `vaddr(.text) - vaddr(.rodata)`.

  Returns:
      64-byte little-endian `amdhsa_kernel_descriptor_t` blob.
  """
  kd = bytearray(KERNEL_DESCRIPTOR_SIZE)
  vgpr_gran = max(1, profile.vgpr_alloc_granule)
  sgpr_gran = max(1, profile.sgpr_alloc_granule)
  vgpr_blocks = max(0, (max(4, used_vgprs) - 1) // vgpr_gran)
  sgpr_blocks = 0 if profile.gfx_arch != "gfx1030" else max(0, (max(8, used_sgprs) - 1) // sgpr_gran)

  # COMPUTE_PGM_RSRC1: granulated_vgprs[5:0], granulated_sgprs[9:6], float_mode=0xc0[19:12],
  # dx10_clamp[21], ieee_mode[23] (0 on GFX12), wgp_mode[29], mem_ordered[30], fwd_progress[31]
  ieee_and_clamp = 0 if profile.gfx_arch == "gfx1200" else ((1 << 21) | (1 << 23))
  rsrc1 = (
    (vgpr_blocks & 0x3F) | ((sgpr_blocks & 0xF) << 6) | (0xC0 << 12) | ieee_and_clamp | (1 << 29) | (1 << 30) | (1 << 31)
  )
  # COMPUTE_PGM_RSRC2: USER_SGPR_COUNT=2 [5:1], ENABLE_SGPR_WORKGROUP_ID_X=1 [7]
  rsrc2 = (2 << 1) | (1 << 7)
  # KERNEL_CODE_PROPERTIES: ENABLE_SGPR_KERNARG_SEGMENT_PTR (1<<3) | ENABLE_WAVEFRONT_SIZE32 (1<<10)
  code_props = (1 << 3) | (1 << 10)

  struct.pack_into("<I", kd, 0x00, max(0, lds_bytes))
  struct.pack_into("<I", kd, 0x04, 0)
  struct.pack_into("<I", kd, 0x08, max(0, kernarg_size))
  struct.pack_into("<q", kd, 0x10, entry_byte_offset)
  struct.pack_into("<I", kd, 0x2C, 0)
  struct.pack_into("<I", kd, 0x30, rsrc1 & 0xFFFFFFFF)
  struct.pack_into("<I", kd, 0x34, rsrc2 & 0xFFFFFFFF)
  struct.pack_into("<H", kd, 0x38, code_props & 0xFFFF)
  return bytes(kd)


def _build_amdgpu_note_section(msgpack_payload: bytes) -> bytes:
  r"""Pack an ELF64 `SHT_NOTE` (`NT_AMDGPU_METADATA = 32`, name `"AMDGPU\0"`) section payload.

  Args:
      msgpack_payload: Pure-Python serialized MessagePack metadata bytes.

  Returns:
      4-byte aligned ELF Note section payload.
  """
  name_field = b"AMDGPU\x00\x00"  # namesz = 7, padded to 8 bytes
  pad_len = _align_up(len(msgpack_payload), 4) - len(msgpack_payload)
  hdr = struct.pack("<III", 7, len(msgpack_payload), NT_AMDGPU_METADATA)
  return hdr + name_field + msgpack_payload + (b"\x00" * pad_len)


def encode_hsaco(req: HsacoBuildRequest) -> Result[SwitcherooDomainError, bytes]:
  """Assemble an `HsacoBuildRequest` into a standalone AMDHSA Code Object v5 ELF64 `.hsaco` binary.

  Args:
      req: `HsacoBuildRequest` carrying ABI plan, scheduled RDNA nodes, and VGPR/SGPR/LDS counts.

  Returns:
      `Ok(hsaco_bytes)` or `Err(SwitcherooDomainError)`.
  """
  plan = req.abi_plan
  prof = plan.profile
  kname = plan.kernel_name
  kd_name = f"{kname}.kd"

  text_res = encode_rdna_program(req.nodes, gfx_arch=prof.gfx_arch)
  if isinstance(text_res, Err):
    return text_res
  text_bytes = text_res.value
  if not text_bytes:
    return Err(IsaBinaryCodecFault("rdna", prof.gfx_arch, "hsaco_elf", kname, "Cannot assemble empty .text into .hsaco."))

  used_vgprs = max(4, min(prof.max_vgprs, req.used_vgprs))
  used_sgprs = max(8, min(prof.max_sgprs, req.used_sgprs))
  lds_bytes = max(0, req.lds_bytes)

  msgpack_bytes = build_amdhsa_metadata_msgpack(
    plan,
    used_vgprs=used_vgprs,
    used_sgprs=used_sgprs,
    lds_bytes=lds_bytes,
  )
  note_bytes = _build_amdgpu_note_section(msgpack_bytes)
  rodata_bytes = _build_kernel_descriptor_64(
    prof,
    kernarg_size=plan.kernarg_segment_size,
    used_vgprs=used_vgprs,
    used_sgprs=used_sgprs,
    lds_bytes=lds_bytes,
    entry_byte_offset=_TEXT_VADDR - _RODATA_VADDR,
  )

  # Fixed section layout:
  # 0: NULL, 1: .shstrtab, 2: .strtab, 3: .symtab, 4: .note, 5: .rodata, 6: .text
  note_sec_idx = 4
  rodata_sec_idx = 5
  text_sec_idx = 6

  shstrtab = _ElfStringTable()
  for sec_nm in ("", ".shstrtab", ".strtab", ".symtab", ".note", ".rodata", ".text"):
    shstrtab.intern(sec_nm)

  strtab = _ElfStringTable()
  rodata_nm_off = strtab.intern(".rodata")
  text_nm_off = strtab.intern(".text")
  kname_off = strtab.intern(kname)
  kd_nm_off = strtab.intern(kd_name)

  symtab_buf = bytearray()
  # 0: STN_UNDEF
  symtab_buf.extend(struct.pack(_SYM_FMT, 0, 0, 0, 0, 0, 0))
  # 1: SECTION .rodata
  symtab_buf.extend(struct.pack(_SYM_FMT, rodata_nm_off, STT_SECTION, 0, rodata_sec_idx, _RODATA_VADDR, 64))
  # 2: SECTION .text
  symtab_buf.extend(struct.pack(_SYM_FMT, text_nm_off, STT_SECTION, 0, text_sec_idx, _TEXT_VADDR, len(text_bytes)))
  # 3: GLOBAL FUNC <kernel>
  st_global_func = (STB_GLOBAL << 4) | STT_FUNC
  symtab_buf.extend(struct.pack(_SYM_FMT, kname_off, st_global_func, 0, text_sec_idx, _TEXT_VADDR, len(text_bytes)))
  # 4: GLOBAL OBJECT <kernel>.kd
  st_global_obj = (STB_GLOBAL << 4) | STT_OBJECT
  symtab_buf.extend(struct.pack(_SYM_FMT, kd_nm_off, st_global_obj, 0, rodata_sec_idx, _RODATA_VADDR, 64))

  shstr_bytes = shstrtab.to_bytes()
  str_bytes = strtab.to_bytes()
  sym_bytes = bytes(symtab_buf)

  phnum = 3
  file_buf = bytearray(bytes(_EHDR_SIZE + phnum * _PHDR_SIZE))

  def _append_blob(blob: bytes, align: int) -> int:
    """Pad `file_buf` to `align`, append `blob`, and return its file byte offset.

    Args:
        blob: Section payload bytes.
        align: Byte alignment boundary.

    Returns:
        Starting file byte offset of `blob`.
    """
    aligned = _align_up(len(file_buf), align)
    if aligned > len(file_buf):
      file_buf.extend(b"\x00" * (aligned - len(file_buf)))
    start_off = len(file_buf)
    file_buf.extend(blob)
    return start_off

  shstr_off = _append_blob(shstr_bytes, 1)
  str_off = _append_blob(str_bytes, 1)
  sym_off = _append_blob(sym_bytes, 8)
  note_off = _append_blob(note_bytes, 4)
  rodata_off = _append_blob(rodata_bytes, 64)
  text_off = _append_blob(text_bytes, 256)
  shoff = _align_up(len(file_buf), 8)
  if shoff > len(file_buf):
    file_buf.extend(b"\x00" * (shoff - len(file_buf)))

  shdrs: list[bytes] = [
    struct.pack(_SHDR_FMT, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0),
    struct.pack(_SHDR_FMT, shstrtab.intern(".shstrtab"), SHT_STRTAB, 0, 0, shstr_off, len(shstr_bytes), 0, 0, 1, 0),
    struct.pack(_SHDR_FMT, shstrtab.intern(".strtab"), SHT_STRTAB, 0, 0, str_off, len(str_bytes), 0, 0, 1, 0),
    struct.pack(_SHDR_FMT, shstrtab.intern(".symtab"), SHT_SYMTAB, 0, 0, sym_off, len(sym_bytes), 2, 3, 8, _SYM_SIZE),
    struct.pack(
      _SHDR_FMT, shstrtab.intern(".note"), SHT_NOTE, SHF_ALLOC, _NOTE_VADDR, note_off, len(note_bytes), 0, 0, 4, 0
    ),
    struct.pack(
      _SHDR_FMT, shstrtab.intern(".rodata"), SHT_PROGBITS, SHF_ALLOC, _RODATA_VADDR, rodata_off, 64, 0, 0, 64, 0
    ),
    struct.pack(
      _SHDR_FMT,
      shstrtab.intern(".text"),
      SHT_PROGBITS,
      SHF_ALLOC | SHF_EXECINSTR,
      _TEXT_VADDR,
      text_off,
      len(text_bytes),
      0,
      0,
      256,
      0,
    ),
  ]
  for sh_raw in shdrs:
    file_buf.extend(sh_raw)
  _ = note_sec_idx

  e_ident = (
    ELF_MAGIC + bytes((ELFCLASS64, ELFDATA2LSB, EV_CURRENT, ELFOSABI_AMDGPU_HSA, ELFABIVERSION_AMDGPU_HSA_V5)) + bytes(7)
  )
  ehdr = struct.pack(
    _EHDR_FMT,
    e_ident,
    ET_DYN,
    EM_AMDGPU,
    EV_CURRENT,
    _TEXT_VADDR,
    _EHDR_SIZE,
    shoff,
    prof.elf_mach_flag,
    _EHDR_SIZE,
    _PHDR_SIZE,
    phnum,
    _SHDR_SIZE,
    len(shdrs),
    1,
  )
  phdr_note = struct.pack(
    _PHDR_FMT, PT_NOTE, PF_R, note_off, _NOTE_VADDR, _NOTE_VADDR, len(note_bytes), len(note_bytes), 4
  )
  phdr_ro = struct.pack(_PHDR_FMT, PT_LOAD, PF_R, rodata_off, _RODATA_VADDR, _RODATA_VADDR, 64, 64, 64)
  phdr_tx = struct.pack(
    _PHDR_FMT, PT_LOAD, PF_R | PF_X, text_off, _TEXT_VADDR, _TEXT_VADDR, len(text_bytes), len(text_bytes), 256
  )

  file_buf[0:_EHDR_SIZE] = ehdr
  file_buf[_EHDR_SIZE : _EHDR_SIZE + _PHDR_SIZE] = phdr_note
  file_buf[_EHDR_SIZE + _PHDR_SIZE : _EHDR_SIZE + 2 * _PHDR_SIZE] = phdr_ro
  file_buf[_EHDR_SIZE + 2 * _PHDR_SIZE : _EHDR_SIZE + 3 * _PHDR_SIZE] = phdr_tx
  return Ok(bytes(file_buf))


def _read_cstr(blob: bytes, off: int) -> str:
  """Read a NUL-terminated UTF-8 string from `blob` starting at `off`.

  Args:
      blob: String table bytes.
      off: Starting byte index.

  Returns:
      Decoded UTF-8 string.
  """
  if off < 0 or off >= len(blob):
    return ""
  end = blob.find(b"\x00", off)
  slice_b = blob[off:] if end < 0 else blob[off:end]
  return slice_b.decode("utf-8", errors="replace")


def _extract_msgpack_from_note(note_blob: bytes) -> Result[SwitcherooDomainError, bytes]:
  """Extract the `NT_AMDGPU_METADATA` (`32`) MessagePack descriptor payload from an ELF `.note` section.

  Args:
      note_blob: Raw `.note` section bytes.

  Returns:
      `Ok(msgpack_bytes)` or `Err(IsaBinaryCodecFault)`.
  """
  cur = 0
  while cur + 12 <= len(note_blob):
    namesz, descsz, n_type = struct.unpack_from("<III", note_blob, cur)
    cur += 12
    name_end = cur + _align_up(namesz, 4)
    desc_end = name_end + descsz
    if desc_end > len(note_blob):
      return Err(IsaBinaryCodecFault("rdna", "gfx1030", "hsaco_decode", None, "Truncated ELF .note descriptor."))
    if n_type == NT_AMDGPU_METADATA:
      return Ok(note_blob[name_end:desc_end])
    cur = name_end + _align_up(descsz, 4)
  return Err(IsaBinaryCodecFault("rdna", "gfx1030", "hsaco_decode", None, "Missing NT_AMDGPU_METADATA note."))


def _parse_hsaco_sections(
  hsaco_bytes: bytes,
  profile: GfxArchProfileSpec,
  e_shoff: int,
  e_shentsize: int,
  e_shnum: int,
  e_shstrndx: int,
) -> Result[SwitcherooDomainError, tuple[dict[str, bytes], str]]:
  """Extract named ELF64 section blobs and the global `STT_FUNC` kernel symbol name from `hsaco_bytes`.

  Args:
      hsaco_bytes: Raw `.hsaco` ELF64 bytes.
      profile: Target `GfxArchProfileSpec`.
      e_shoff: Section header table file offset.
      e_shentsize: Section header entry byte size.
      e_shnum: Section header count.
      e_shstrndx: Section-name string table section index.

  Returns:
      `Ok((section_name_to_bytes, kernel_symbol_name))` or `Err(IsaBinaryCodecFault)`.
  """
  if e_shnum == 0 or e_shentsize < _SHDR_SIZE or e_shoff + e_shnum * e_shentsize > len(hsaco_bytes):
    return Err(IsaBinaryCodecFault("rdna", profile.gfx_arch, "hsaco_decode", None, "Invalid ELF64 section table."))
  if e_shstrndx >= e_shnum:
    return Err(IsaBinaryCodecFault("rdna", profile.gfx_arch, "hsaco_decode", None, "Out-of-range e_shstrndx."))

  raw_shdrs: list[tuple[int, int, int, int, int]] = []
  for idx in range(e_shnum):
    sh_name, sh_type, _flags, _addr, sh_off, sh_sz, sh_link, _info, _align, _ent = struct.unpack_from(
      _SHDR_FMT, hsaco_bytes, e_shoff + idx * e_shentsize
    )
    if sh_off + sh_sz > len(hsaco_bytes):
      return Err(IsaBinaryCodecFault("rdna", profile.gfx_arch, "hsaco_decode", None, f"Truncated section {idx} payload."))
    raw_shdrs.append((sh_name, sh_type, sh_off, sh_sz, sh_link))

  shstr_off, shstr_sz = raw_shdrs[e_shstrndx][2], raw_shdrs[e_shstrndx][3]
  shstr_blob = hsaco_bytes[shstr_off : shstr_off + shstr_sz]

  sec_blobs: dict[str, bytes] = {}
  symtab_entry: tuple[int, int, int] | None = None
  for sh_name, sh_type, sh_off, sh_sz, sh_link in raw_shdrs:
    nm = _read_cstr(shstr_blob, sh_name)
    sec_blobs[nm] = hsaco_bytes[sh_off : sh_off + sh_sz]
    if sh_type == SHT_SYMTAB:
      symtab_entry = (sh_off, sh_sz, sh_link)

  kernel_name = "switcheroo_kernel"
  if symtab_entry is not None and symtab_entry[2] < len(raw_shdrs):
    str_sh = raw_shdrs[symtab_entry[2]]
    str_blob = hsaco_bytes[str_sh[2] : str_sh[2] + str_sh[3]]
    sym_blob = hsaco_bytes[symtab_entry[0] : symtab_entry[0] + symtab_entry[1]]
    for s_cur in range(0, len(sym_blob) - (_SYM_SIZE - 1), _SYM_SIZE):
      st_name, st_info, _other, _shndx, _val, _sz = struct.unpack_from(_SYM_FMT, sym_blob, s_cur)
      if (st_info & 0xF) == STT_FUNC and (st_info >> 4) == STB_GLOBAL:
        cand = _read_cstr(str_blob, st_name)
        if cand:
          kernel_name = cand
          break

  return Ok((sec_blobs, kernel_name))


def decode_hsaco(hsaco_bytes: bytes) -> Result[SwitcherooDomainError, DecodedHsacoKernel]:
  """Validate and disassemble an AMDHSA Code Object v5 ELF64 `.hsaco` binary into `DecodedHsacoKernel`.

  Args:
      hsaco_bytes: Raw `.hsaco` ELF64 file bytes.

  Returns:
      `Ok(DecodedHsacoKernel)` or `Err(SwitcherooDomainError)`.
  """
  if len(hsaco_bytes) < _EHDR_SIZE or hsaco_bytes[:4] != ELF_MAGIC:
    return Err(IsaBinaryCodecFault("rdna", "gfx1030", "hsaco_decode", None, "Invalid ELF64 magic in .hsaco header."))

  (
    e_ident,
    _e_type,
    e_machine,
    _e_ver,
    _e_entry,
    _e_phoff,
    e_shoff,
    e_flags,
    _ehsize,
    _phentsize,
    _phnum,
    e_shentsize,
    e_shnum,
    e_shstrndx,
  ) = struct.unpack_from(_EHDR_FMT, hsaco_bytes, 0)

  if e_ident[4] != ELFCLASS64 or e_ident[5] != ELFDATA2LSB or e_machine != EM_AMDGPU:
    return Err(
      IsaBinaryCodecFault(
        "rdna",
        "gfx1030",
        "hsaco_decode",
        None,
        f"Expected 64-bit LSB EM_AMDGPU ({EM_AMDGPU}) ELF, got machine={e_machine}.",
      )
    )

  prof_res = get_gfx_arch_profile_by_elf_mach(e_flags & 0xFF)
  if isinstance(prof_res, Err):
    return prof_res
  profile = prof_res.value

  sec_res = _parse_hsaco_sections(hsaco_bytes, profile, e_shoff, e_shentsize, e_shnum, e_shstrndx)
  if isinstance(sec_res, Err):
    return sec_res
  sec_blobs, kernel_name = sec_res.value

  text_blob = sec_blobs.get(".text")
  if text_blob is None:
    return Err(IsaBinaryCodecFault("rdna", profile.gfx_arch, "hsaco_decode", None, "Missing .text section in .hsaco."))

  params: tuple[RdnaKernelParamSpec, ...] = ()
  used_vgprs = 8
  used_sgprs = 8
  lds_bytes = 0

  if ".rodata" in sec_blobs and len(sec_blobs[".rodata"]) >= KERNEL_DESCRIPTOR_SIZE:
    lds_bytes = struct.unpack_from("<I", sec_blobs[".rodata"], 0x00)[0]
    rsrc1 = struct.unpack_from("<I", sec_blobs[".rodata"], 0x30)[0]
    used_vgprs = ((rsrc1 & 0x3F) + 1) * profile.vgpr_alloc_granule

  if ".note" in sec_blobs:
    mp_res = _extract_msgpack_from_note(sec_blobs[".note"])
    if isinstance(mp_res, Err):
      return mp_res
    meta_res = parse_amdhsa_metadata_msgpack(mp_res.value)
    if isinstance(meta_res, Err):
      return meta_res
    meta_kname, params, used_vgprs, used_sgprs, lds_bytes = meta_res.value
    if meta_kname:
      kernel_name = meta_kname

  dis_res = decode_rdna_program(text_blob, gfx_arch=profile.gfx_arch)
  if isinstance(dis_res, Err):
    return dis_res

  kernarg_sz = max((p.kernarg_offset + p.byte_size for p in params), default=0)
  n_p = next(
    (p for p in params if p.name == "n_elements"),
    RdnaKernelParamSpec("n_elements", "__n_elements__", 0, 0, 4, False, False),
  )
  w_p = next(
    (p for p in params if p.name == "wg_size_x"), RdnaKernelParamSpec("wg_size_x", "__wg_size_x__", 1, 4, 4, False, False)
  )
  rec_plan = RdnaKernelAbiPlan(
    kernel_name=kernel_name,
    profile=profile,
    params=params,
    input_params={p.name: p for p in params if p.is_pointer and not p.is_output},
    output_params={p.name: p for p in params if p.is_pointer and p.is_output},
    n_elements_param=n_p,
    wg_size_x_param=w_p,
    kernarg_segment_size=kernarg_sz,
  )

  stmts: list[RdnaNode] = [
    RdnaDirective(name="amdgcn_target", params=[f'"{profile.amdgcn_target_triple}"']),
    RdnaDirective(name="amdhsa_code_object_version", params=["5"]),
    RdnaDirective(name="text"),
    RdnaDirective(name="globl", params=[kernel_name]),
    RdnaLabel(name=kernel_name),
    *dis_res.value,
    RdnaDirective(name="rodata"),
    build_amdhsa_kernel_descriptor_block(rec_plan, used_vgprs=used_vgprs, used_sgprs=used_sgprs, lds_bytes=lds_bytes),
    build_amdgpu_metadata_block(rec_plan, used_vgprs=used_vgprs, used_sgprs=used_sgprs, lds_bytes=lds_bytes),
  ]
  return Ok(
    DecodedHsacoKernel(
      kernel_name=kernel_name,
      profile=profile,
      params=params,
      used_vgprs=used_vgprs,
      used_sgprs=used_sgprs,
      lds_bytes=lds_bytes,
      module=RdnaModule(statements=stmts),
    )
  )
