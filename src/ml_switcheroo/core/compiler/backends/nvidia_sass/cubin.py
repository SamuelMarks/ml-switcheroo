"""Pure-Python CUDA ELF64 `.cubin` Binary Container Builder & Disassembler (`sm_80` - `sm_100`).

Constructs and parses spec-compliant 64-bit little-endian NVIDIA CUDA `.cubin` ELF binaries
(`EM_CUDA = 190`, `ELFOSABI_CUDA = 0x33`, `ELFABIVERSION_CUDA_V1 = 7`) containing:

- `.shstrtab`, `.strtab`, and `.symtab` (global `STT_FUNC` kernel entry with `STO_CUDA_ENTRY = 0x10`)
- `.nv.info` and `.nv.info.<kernel>` (`SHT_CUDA_INFO = 0x70000000`) TLV metadata attributes:
  `EIATTR_REGCOUNT`, `EIATTR_MAXREG_COUNT`, `EIATTR_PARAM_CBANK`, `EIATTR_CBANK_PARAM_SIZE`,
  `EIATTR_KPARAM_INFO`, `EIATTR_EXIT_INSTR_OFFSETS`, and `EIATTR_CRS_STACK_SIZE`
- `.nv.constant0.<kernel>` (`SHT_PROGBITS`, `SHF_ALLOC`) Constant Bank 0 parameter image
- Optional `.nv.shared.<kernel>` (`SHT_NOBITS`, `SHF_WRITE | SHF_ALLOC`) shared memory reservation
- `.text.<kernel>` (`SHT_PROGBITS`, `SHF_ALLOC | SHF_EXECINSTR`, 128-byte aligned, `SHI_REGISTERS`
  packed in `sh_info` `[31:24]` and barrier count in `sh_flags` `[26:20]`)
- `PT_LOAD` program headers ready for `cuModuleLoadData` / `nvdisasm` / `cuobjdump`.
"""

from __future__ import annotations

import dataclasses
import struct

from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo.core.compiler.backends.nvidia_sass.abi import SassKernelAbiPlan, SassKernelParamSpec
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import (
  SmArchProfileSpec,
  get_sm_arch_profile,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.encoder import (
  decode_sass_program_128,
  encode_sass_program_128,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassDirective,
  NvidiaSassLabel,
  NvidiaSassModule,
  NvidiaSassNode,
)
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

ELF_MAGIC: bytes = b"\x7fELF"
ELFCLASS64: int = 2
ELFDATA2LSB: int = 1
EV_CURRENT: int = 1
ELFOSABI_CUDA: int = 0x33
ET_EXEC: int = 2
EM_CUDA: int = 190

PT_LOAD: int = 1
PF_X: int = 0x1
PF_R: int = 0x4

SHT_NULL: int = 0
SHT_PROGBITS: int = 1
SHT_SYMTAB: int = 2
SHT_STRTAB: int = 3
SHT_NOBITS: int = 8
SHT_CUDA_INFO: int = 0x70000000

SHF_WRITE: int = 0x1
SHF_ALLOC: int = 0x2
SHF_EXECINSTR: int = 0x4

STB_GLOBAL: int = 1
STT_SECTION: int = 3
STT_FUNC: int = 2
STO_CUDA_ENTRY: int = 0x10

EIFMT_HVAL: int = 0x03
EIFMT_SVAL: int = 0x04

EIATTR_PARAM_CBANK: int = 0x0A
EIATTR_KPARAM_INFO: int = 0x17
EIATTR_CBANK_PARAM_SIZE: int = 0x19
EIATTR_MAXREG_COUNT: int = 0x1B
EIATTR_EXIT_INSTR_OFFSETS: int = 0x1C
EIATTR_CRS_STACK_SIZE: int = 0x1E
EIATTR_REGCOUNT: int = 0x2F

_EHDR_FMT: str = "<16sHHIQQQIHHHHHH"
_PHDR_FMT: str = "<IIQQQQQQ"
_SHDR_FMT: str = "<IIQQQQIIQQ"
_SYM_FMT: str = "<IBBHQQ"
_EHDR_SIZE: int = 64
_PHDR_SIZE: int = 56
_SHDR_SIZE: int = 64
_SYM_SIZE: int = 24


@dataclasses.dataclass(frozen=True, slots=True)
class CubinBuildRequest:
  """Configuration bundle for assembling a standalone CUDA ELF64 `.cubin` binary.

  Attributes:
      abi_plan: Planned Constant Bank 0 parameter layout and `SmArchProfileSpec`.
      nodes: Scheduled `NvidiaSassNode` sequence for `.text.<kernel>`.
      used_gprs: Physical thread GPR high-water count (`4..255`).
      used_barriers: Physical CTA barrier count (`0..16`).
      shared_mem_bytes: Static shared memory allocation in bytes (`0` when unused).
  """

  abi_plan: SassKernelAbiPlan
  nodes: tuple[NvidiaSassNode, ...]
  used_gprs: int = 16
  used_barriers: int = 0
  shared_mem_bytes: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class DecodedCubinKernel:
  """Decoded representation of an NVIDIA CUDA ELF64 `.cubin` binary.

  Attributes:
      kernel_name: Recovered global kernel symbol name.
      profile: Target `SmArchProfileSpec` extracted from ELF `e_flags`.
      params: Tuple of `SassKernelParamSpec` descriptors recovered from `.nv.info.<kernel>`.
      used_gprs: Physical GPR count unpacked from `.nv.info` / `.text` `sh_info`.
      used_barriers: Physical CTA barrier count unpacked from `.text` `sh_flags`.
      shared_mem_bytes: Static `.nv.shared.<kernel>` byte size.
      module: Disassembled `NvidiaSassModule` CST containing directives, entry label, and instructions.
  """

  kernel_name: str
  profile: SmArchProfileSpec
  params: tuple[SassKernelParamSpec, ...]
  used_gprs: int
  used_barriers: int
  shared_mem_bytes: int
  module: NvidiaSassModule


class _ElfStringTable:
  """Deterministic builder for ELF `.strtab` and `.shstrtab` string tables."""

  def __init__(self) -> None:
    """Initialize string table with leading NUL byte at offset `0`."""
    self._buf = bytearray(b"\x00")
    self._offsets: dict[str, int] = {"": 0}

  def intern(self, text: str) -> int:
    """Insert `text` (NUL-terminated UTF-8) if absent and return its byte offset.

    Args:
        text: String symbol or section name.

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
    """Return the serialized string table buffer.

    Returns:
        Immutable string table bytes.
    """
    return bytes(self._buf)


def _align_up(offset: int, align: int) -> int:
  """Round `offset` up to the next multiple of power-of-two `align`.

  Args:
      offset: Current byte offset.
      align: Alignment boundary (`>= 1`).

  Returns:
      Aligned byte offset.
  """
  if align <= 1:
    return offset
  rem = offset % align
  return offset if rem == 0 else offset + (align - rem)


def _build_global_nv_info(kernel_sym_idx: int, used_gprs: int) -> bytes:
  """Encode module-level `.nv.info` TLV records (`EIATTR_REGCOUNT`).

  Args:
      kernel_sym_idx: `.symtab` index of the kernel entry symbol.
      used_gprs: Physical GPR count for the kernel.

  Returns:
      Serialized `.nv.info` section payload.
  """
  return struct.pack("<BBHII", EIFMT_SVAL, EIATTR_REGCOUNT, 8, kernel_sym_idx, used_gprs)


def _build_kernel_nv_info(
  abi_plan: SassKernelAbiPlan,
  cbank_sec_idx: int,
  exit_offsets: tuple[int, ...],
) -> bytes:
  """Encode per-kernel `.nv.info.<kernel>` TLV attributes (`PARAM_CBANK`, `KPARAM_INFO`, `EXIT_INSTR_OFFSETS`).

  Args:
      abi_plan: Kernel ABI parameter plan.
      cbank_sec_idx: ELF section index of `.nv.constant0.<kernel>`.
      exit_offsets: Byte offsets of all `EXIT` instructions inside `.text.<kernel>`.

  Returns:
      Serialized `.nv.info.<kernel>` section payload.
  """
  buf = bytearray()
  buf.extend(struct.pack("<BBH", EIFMT_HVAL, EIATTR_MAXREG_COUNT, 0x00FF))
  buf.extend(struct.pack("<BBH", EIFMT_HVAL, EIATTR_CBANK_PARAM_SIZE, abi_plan.total_param_bytes & 0xFFFF))
  buf.extend(
    struct.pack(
      "<BBHIHH",
      EIFMT_SVAL,
      EIATTR_PARAM_CBANK,
      8,
      cbank_sec_idx,
      abi_plan.profile.cbank0_param_base & 0xFFFF,
      abi_plan.total_param_bytes & 0xFFFF,
    )
  )
  buf.extend(struct.pack("<BBHI", EIFMT_SVAL, EIATTR_CRS_STACK_SIZE, 4, 0))

  for param in abi_plan.params:
    # Pack size in bits [31:18] (NVIDIA KPARAM_INFO convention: size << 18) + pointer/output flags in low bits
    flags = ((param.byte_size & 0x3FFF) << 18) | (0x10 if param.is_pointer else 0x0) | (0x20 if param.is_output else 0x0)
    buf.extend(
      struct.pack(
        "<BBHIHHI",
        EIFMT_SVAL,
        EIATTR_KPARAM_INFO,
        12,
        0,
        param.ordinal & 0xFFFF,
        (param.cbank_offset - abi_plan.profile.cbank0_param_base) & 0xFFFF,
        flags,
      )
    )

  if exit_offsets:
    buf.extend(struct.pack("<BBH", EIFMT_SVAL, EIATTR_EXIT_INSTR_OFFSETS, 4 * len(exit_offsets)))
    for ex_off in exit_offsets:
      buf.extend(struct.pack("<I", ex_off))

  return bytes(buf)


def encode_cubin(req: CubinBuildRequest) -> Result[SwitcherooDomainError, bytes]:
  """Assemble a `CubinBuildRequest` into a standalone 64-bit CUDA ELF `.cubin` binary.

  Args:
      req: `CubinBuildRequest` containing ABI plan, scheduled SASS nodes, and resource counts.

  Returns:
      `Ok(cubin_bytes)` or `Err(SwitcherooDomainError)`.
  """
  plan = req.abi_plan
  prof = plan.profile
  kname = plan.kernel_name

  text_res = encode_sass_program_128(req.nodes, sm_arch=prof.sm_arch)
  if isinstance(text_res, Err):
    return text_res
  text_bytes, exit_offsets = text_res.value

  used_gprs = max(4, min(prof.max_gprs, req.used_gprs))
  used_bars = max(0, min(16, req.used_barriers))

  shstrtab = _ElfStringTable()
  strtab = _ElfStringTable()

  sec_text_name = f".text.{kname}"
  sec_cbank_name = f".nv.constant0.{kname}"
  sec_kinfo_name = f".nv.info.{kname}"
  sec_shared_name = f".nv.shared.{kname}"

  # Fixed section layout:
  # 0: NULL, 1: .shstrtab, 2: .strtab, 3: .symtab, 4: .nv.info,
  # 5: .nv.info.<k>, 6: .nv.constant0.<k>, 7: .text.<k>, [8: .nv.shared.<k>]
  cbank_sec_idx = 6
  text_sec_idx = 7
  shared_sec_idx = 8 if req.shared_mem_bytes > 0 else 0
  kernel_sym_idx = 3

  for s_nm in ("", ".shstrtab", ".strtab", ".symtab", ".nv.info", sec_kinfo_name, sec_cbank_name, sec_text_name):
    shstrtab.intern(s_nm)
  if shared_sec_idx:
    shstrtab.intern(sec_shared_name)

  sym_cbank_name_off = strtab.intern(sec_cbank_name)
  sym_text_name_off = strtab.intern(sec_text_name)
  sym_kname_off = strtab.intern(kname)

  cbank_size = prof.cbank0_param_base + plan.total_param_bytes
  cbank_bytes = bytes(cbank_size)

  symtab_buf = bytearray()
  # 0: STN_UNDEF
  symtab_buf.extend(struct.pack(_SYM_FMT, 0, 0, 0, 0, 0, 0))
  # 1: SECTION .nv.constant0.<k>
  symtab_buf.extend(struct.pack(_SYM_FMT, sym_cbank_name_off, STT_SECTION, 0, cbank_sec_idx, 0, cbank_size))
  # 2: SECTION .text.<k>
  symtab_buf.extend(struct.pack(_SYM_FMT, sym_text_name_off, STT_SECTION, 0, text_sec_idx, 0, len(text_bytes)))
  # 3: GLOBAL FUNC <kname> (STO_CUDA_ENTRY)
  st_info_global_func = (STB_GLOBAL << 4) | STT_FUNC
  symtab_buf.extend(
    struct.pack(_SYM_FMT, sym_kname_off, st_info_global_func, STO_CUDA_ENTRY, text_sec_idx, 0, len(text_bytes))
  )

  nv_info_bytes = _build_global_nv_info(kernel_sym_idx, used_gprs)
  k_nv_info_bytes = _build_kernel_nv_info(plan, cbank_sec_idx, exit_offsets)
  shstr_bytes = shstrtab.to_bytes()
  str_bytes = strtab.to_bytes()
  sym_bytes = bytes(symtab_buf)

  phnum = 2
  file_buf = bytearray(bytes(_EHDR_SIZE + phnum * _PHDR_SIZE))

  def _append_blob(blob: bytes, align: int) -> int:
    """Pad `file_buf` to `align`, append `blob`, and return its start file offset.

    Args:
        blob: Section payload bytes.
        align: Byte alignment boundary.

    Returns:
        File byte offset where `blob` begins.
    """
    aligned = _align_up(len(file_buf), align)
    if aligned > len(file_buf):
      file_buf.extend(bytes(aligned - len(file_buf)))
    start = len(file_buf)
    file_buf.extend(blob)
    return start

  off_shstr = _append_blob(shstr_bytes, 1)
  off_str = _append_blob(str_bytes, 1)
  off_sym = _append_blob(sym_bytes, 8)
  off_nvinfo = _append_blob(nv_info_bytes, 4)
  off_knvinfo = _append_blob(k_nv_info_bytes, 4)
  off_cbank = _append_blob(cbank_bytes, 16)
  off_text = _append_blob(text_bytes, 128)
  off_shdr = len(file_buf)

  shdrs = bytearray()
  # 0: NULL
  shdrs.extend(struct.pack(_SHDR_FMT, 0, SHT_NULL, 0, 0, 0, 0, 0, 0, 0, 0))
  # 1: .shstrtab
  shdrs.extend(
    struct.pack(_SHDR_FMT, shstrtab.intern(".shstrtab"), SHT_STRTAB, 0, 0, off_shstr, len(shstr_bytes), 0, 0, 1, 0)
  )
  # 2: .strtab
  shdrs.extend(struct.pack(_SHDR_FMT, shstrtab.intern(".strtab"), SHT_STRTAB, 0, 0, off_str, len(str_bytes), 0, 0, 1, 0))
  # 3: .symtab (sh_link = 2 (.strtab), sh_info = 3 (first global symbol index))
  shdrs.extend(
    struct.pack(_SHDR_FMT, shstrtab.intern(".symtab"), SHT_SYMTAB, 0, 0, off_sym, len(sym_bytes), 2, 3, 8, _SYM_SIZE)
  )
  # 4: .nv.info (sh_link = 3 (.symtab))
  shdrs.extend(
    struct.pack(_SHDR_FMT, shstrtab.intern(".nv.info"), SHT_CUDA_INFO, 0, 0, off_nvinfo, len(nv_info_bytes), 3, 0, 4, 0)
  )
  # 5: .nv.info.<k> (sh_link = 3 (.symtab), sh_info = 7 (.text.<k>))
  shdrs.extend(
    struct.pack(
      _SHDR_FMT,
      shstrtab.intern(sec_kinfo_name),
      SHT_CUDA_INFO,
      0,
      0,
      off_knvinfo,
      len(k_nv_info_bytes),
      3,
      text_sec_idx,
      4,
      0,
    )
  )
  # 6: .nv.constant0.<k>
  shdrs.extend(
    struct.pack(
      _SHDR_FMT,
      shstrtab.intern(sec_cbank_name),
      SHT_PROGBITS,
      SHF_ALLOC,
      0,
      off_cbank,
      len(cbank_bytes),
      0,
      text_sec_idx,
      16,
      0,
    )
  )
  # 7: .text.<k> (sh_flags packs used_bars << 20; sh_info packs (used_gprs << 24) | kernel_sym_idx)
  text_sh_flags = SHF_ALLOC | SHF_EXECINSTR | ((used_bars & 0x7F) << 20)
  text_sh_info = ((used_gprs & 0xFF) << 24) | (kernel_sym_idx & 0xFFFFFF)
  shdrs.extend(
    struct.pack(
      _SHDR_FMT,
      shstrtab.intern(sec_text_name),
      SHT_PROGBITS,
      text_sh_flags,
      0,
      off_text,
      len(text_bytes),
      3,
      text_sh_info,
      128,
      0,
    )
  )
  shnum = 8
  if shared_sec_idx:
    shdrs.extend(
      struct.pack(
        _SHDR_FMT,
        shstrtab.intern(sec_shared_name),
        SHT_NOBITS,
        SHF_WRITE | SHF_ALLOC,
        0,
        off_text,
        req.shared_mem_bytes,
        0,
        text_sec_idx,
        16,
        0,
      )
    )
    shnum = 9

  file_buf.extend(shdrs)

  e_ident = struct.pack(
    "<4sBBBBBBBB7s",
    ELF_MAGIC,
    ELFCLASS64,
    ELFDATA2LSB,
    EV_CURRENT,
    ELFOSABI_CUDA,
    prof.elf_abiversion,
    0,
    0,
    0,
    bytes(7),
  )
  ehdr = struct.pack(
    _EHDR_FMT,
    e_ident,
    ET_EXEC,
    EM_CUDA,
    EV_CURRENT,
    0,
    _EHDR_SIZE,
    off_shdr,
    prof.elf_e_flags,
    _EHDR_SIZE,
    _PHDR_SIZE,
    phnum,
    _SHDR_SIZE,
    shnum,
    1,
  )
  phdr0 = struct.pack(_PHDR_FMT, PT_LOAD, PF_R, off_cbank, 0, 0, len(cbank_bytes), len(cbank_bytes), 16)
  phdr1 = struct.pack(_PHDR_FMT, PT_LOAD, PF_R | PF_X, off_text, 0, 0, len(text_bytes), len(text_bytes), 128)

  file_buf[0:_EHDR_SIZE] = ehdr
  file_buf[_EHDR_SIZE : _EHDR_SIZE + _PHDR_SIZE] = phdr0
  file_buf[_EHDR_SIZE + _PHDR_SIZE : _EHDR_SIZE + 2 * _PHDR_SIZE] = phdr1
  return Ok(bytes(file_buf))


def _read_c_string(table: bytes, offset: int) -> str:
  """Read a NUL-terminated UTF-8 string from `table` starting at `offset`.

  Args:
      table: Raw ELF string table bytes.
      offset: Byte index into `table`.

  Returns:
      Decoded UTF-8 string (or `''` if out of bounds).
  """
  if offset < 0 or offset >= len(table):
    return ""
  end = table.find(b"\x00", offset)
  raw = table[offset:] if end == -1 else table[offset:end]
  return raw.decode("utf-8", errors="replace")


def _parse_kernel_nv_info(
  payload: bytes,
  profile: SmArchProfileSpec,
) -> tuple[SassKernelParamSpec, ...]:
  """Decode `EIATTR_KPARAM_INFO` TLV records from `.nv.info.<kernel>` into `SassKernelParamSpec` items.

  Args:
      payload: Raw `.nv.info.<kernel>` section bytes.
      profile: Decoded `SmArchProfileSpec`.

  Returns:
      Sorted tuple of `SassKernelParamSpec` records.
  """
  params: list[SassKernelParamSpec] = []
  cursor = 0
  limit = len(payload)
  while cursor + 4 <= limit:
    fmt, attr, size_or_val = struct.unpack_from("<BBH", payload, cursor)
    cursor += 4
    if fmt == EIFMT_HVAL:
      continue
    if fmt == EIFMT_SVAL:
      rec_len = size_or_val
      if cursor + rec_len > limit:
        break
      if attr == EIATTR_KPARAM_INFO and rec_len == 12:
        _idx, ordinal, rel_off, flags = struct.unpack_from("<IHHI", payload, cursor)
        byte_size = (flags >> 18) & 0x3FFF
        is_ptr = bool(flags & 0x10) or (byte_size == 8 and (flags & 0x30) == 0)
        is_out = bool(flags & 0x20)
        p_name = "out" if is_out else ("n_elements" if not is_ptr else f"arg_{ordinal}")
        params.append(
          SassKernelParamSpec(
            name=p_name,
            node_id=p_name,
            ordinal=ordinal,
            cbank_offset=profile.cbank0_param_base + rel_off,
            byte_size=byte_size if byte_size > 0 else (8 if is_ptr else 4),
            is_pointer=is_ptr,
            is_output=is_out,
          )
        )
      cursor += _align_up(rec_len, 4)
    else:
      break

  params.sort(key=lambda p: p.ordinal)
  return tuple(params)


def decode_cubin(cubin_bytes: bytes) -> Result[SwitcherooDomainError, DecodedCubinKernel]:
  """Parse and disassemble a 64-bit NVIDIA CUDA ELF `.cubin` binary into a `DecodedCubinKernel`.

  Args:
      cubin_bytes: Raw `.cubin` ELF binary bytes.

  Returns:
      `Ok(DecodedCubinKernel)` or `Err(SwitcherooDomainError)` on malformed ELF/opcode payloads.
  """
  if len(cubin_bytes) < _EHDR_SIZE or cubin_bytes[:4] != ELF_MAGIC:
    return Err(
      IsaBinaryCodecFault("nvidia_sass", "sm_80", "cubin_decode", None, "Invalid or truncated ELF64 .cubin header.")
    )

  (
    e_ident,
    _e_type,
    e_machine,
    _e_ver,
    _e_entry,
    _e_phoff,
    e_shoff,
    e_flags,
    _e_ehsize,
    _e_phentsize,
    _e_phnum,
    e_shentsize,
    e_shnum,
    e_shstrndx,
  ) = struct.unpack_from(_EHDR_FMT, cubin_bytes, 0)

  if e_ident[4] != ELFCLASS64 or e_ident[5] != ELFDATA2LSB or e_machine != EM_CUDA:
    return Err(
      IsaBinaryCodecFault(
        "nvidia_sass",
        "sm_80",
        "cubin_decode",
        None,
        f"Expected 64-bit little-endian EM_CUDA (190) ELF, got class={e_ident[4]}, machine={e_machine}.",
      )
    )

  sm_num = e_flags & 0xFF
  prof_res = get_sm_arch_profile(f"sm_{sm_num}")
  if isinstance(prof_res, Err):
    return Err(
      IsaBinaryCodecFault(
        "nvidia_sass",
        f"sm_{sm_num}",
        "cubin_decode",
        None,
        f"Unsupported SM version {sm_num} in cubin e_flags {hex(e_flags)}.",
      )
    )
  prof = prof_res.value

  if e_shnum == 0 or e_shentsize < _SHDR_SIZE or e_shoff + e_shnum * e_shentsize > len(cubin_bytes):
    return Err(
      IsaBinaryCodecFault("nvidia_sass", prof.sm_arch, "cubin_decode", None, "Corrupt ELF64 section header table.")
    )

  raw_sections: list[tuple[int, int, int, int, int, int, int]] = []
  for s_i in range(e_shnum):
    (
      sh_name,
      sh_type,
      sh_flags,
      _sh_addr,
      sh_offset,
      sh_size,
      _sh_link,
      sh_info,
      _sh_align,
      _sh_entsize,
    ) = struct.unpack_from(_SHDR_FMT, cubin_bytes, e_shoff + s_i * e_shentsize)
    raw_sections.append((sh_name, sh_type, sh_flags, sh_offset, sh_size, sh_info, s_i))

  if e_shstrndx >= len(raw_sections):
    return Err(IsaBinaryCodecFault("nvidia_sass", prof.sm_arch, "cubin_decode", None, "Out-of-range e_shstrndx."))
  shstr_off = raw_sections[e_shstrndx][3]
  shstr_sz = raw_sections[e_shstrndx][4]
  shstrtab = cubin_bytes[shstr_off : shstr_off + shstr_sz]

  text_payload: bytes | None = None
  kernel_name = "switcheroo_sass_kernel"
  used_gprs = 16
  used_bars = 0
  shared_bytes = 0
  kinfo_payload = b""

  for sh_name, sh_type, sh_flags, sh_offset, sh_size, sh_info, _s_i in raw_sections:
    sec_name = _read_c_string(shstrtab, sh_name)
    if sec_name.startswith(".text.") and sh_type == SHT_PROGBITS:
      if sh_offset + sh_size > len(cubin_bytes):
        return Err(IsaBinaryCodecFault("nvidia_sass", prof.sm_arch, "cubin_decode", sec_name, "Truncated .text section."))
      kernel_name = sec_name[len(".text.") :]
      text_payload = cubin_bytes[sh_offset : sh_offset + sh_size]
      used_gprs = (sh_info >> 24) & 0xFF or 16
      used_bars = (sh_flags >> 20) & 0x7F
    elif sec_name.startswith(".nv.info.") and sh_type == SHT_CUDA_INFO:
      kinfo_payload = cubin_bytes[sh_offset : sh_offset + sh_size]
    elif sec_name.startswith(".nv.shared.") and sh_type == SHT_NOBITS:
      shared_bytes = sh_size

  if text_payload is None:
    return Err(
      IsaBinaryCodecFault("nvidia_sass", prof.sm_arch, "cubin_decode", None, "No .text.<kernel> section in .cubin.")
    )

  disasm_res = decode_sass_program_128(text_payload, sm_arch=prof.sm_arch)
  if isinstance(disasm_res, Err):
    return disasm_res

  params = _parse_kernel_nv_info(kinfo_payload, prof)
  stmts: list[NvidiaSassNode] = [
    NvidiaSassDirective(name="headerflags", params=[prof.headerflags_literal]),
    NvidiaSassDirective(name="section", params=[f".text.{kernel_name}", '"ax"', "@progbits"]),
    NvidiaSassDirective(name="global", params=[kernel_name]),
    NvidiaSassDirective(name="type", params=[kernel_name, "@function"]),
    NvidiaSassDirective(name="other", params=[kernel_name, '@"STO_CUDA_ENTRY STV_DEFAULT"']),
    NvidiaSassLabel(name=kernel_name),
    *disasm_res.value,
  ]
  return Ok(
    DecodedCubinKernel(
      kernel_name=kernel_name,
      profile=prof,
      params=params,
      used_gprs=used_gprs,
      used_barriers=used_bars,
      shared_mem_bytes=shared_bytes,
      module=NvidiaSassModule(statements=stmts),
    )
  )
