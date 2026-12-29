"""Unit tests for the CUDA ELF64 `.cubin` Binary Container Builder and Reader (`cubin.py`)."""

from __future__ import annotations

import struct

from ml_switcheroo_ir import Err, LogicalNode, Ok

from ml_switcheroo.core.compiler.backends.nvidia_sass.abi import plan_kernel_abi
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import SM_ARCH_PROFILES
from ml_switcheroo.core.compiler.backends.nvidia_sass.cubin import (
  _EHDR_FMT,
  _SHDR_FMT,
  EIATTR_KPARAM_INFO,
  EIFMT_SVAL,
  ELF_MAGIC,
  ELFCLASS64,
  ELFDATA2LSB,
  EM_CUDA,
  CubinBuildRequest,
  _align_up,
  _ElfStringTable,
  _parse_kernel_nv_info,
  _read_c_string,
  decode_cubin,
  encode_cubin,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.scheduler import schedule_sass_nodes
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassInstruction,
  NvidiaSassRegister,
)


def test_cubin_elf64_multi_arch_roundtrip_and_shared_mem() -> None:
  """Verify `encode_cubin` and `decode_cubin` across `sm_80`, `sm_89`, `sm_90`, `sm_100` with/without `.nv.shared`."""
  assert _align_up(13, 1) == 13
  assert _align_up(16, 8) == 16
  assert _align_up(17, 8) == 24

  st = _ElfStringTable()
  off1 = st.intern(".text.k")
  assert st.intern(".text.k") == off1
  raw_st = st.to_bytes()
  assert _read_c_string(raw_st, -1) == ""
  assert _read_c_string(raw_st, 999) == ""
  assert _read_c_string(b"abc_no_nul", 0) == "abc_no_nul"

  nodes = [
    LogicalNode("x", "Input"),
    LogicalNode("op", "ReLU"),
    LogicalNode("out", "Output"),
  ]
  in_map = {"op": ["x"], "out": ["op"]}

  for arch, smem, has_exit in (("sm_80", 0, True), ("sm_89", 2048, True), ("sm_90", 4096, False), ("sm_100", 1024, True)):
    plan = plan_kernel_abi(f"kern_{arch}", nodes, in_map, SM_ARCH_PROFILES[arch])
    insts = [
      NvidiaSassInstruction(
        opcode="FADD",
        operands=[NvidiaSassRegister(name="R8"), NvidiaSassRegister(name="R4"), NvidiaSassRegister(name="RZ")],
      )
    ]
    if has_exit:
      insts.append(NvidiaSassInstruction(opcode="EXIT", operands=[]))
    sched = schedule_sass_nodes(insts, sm_arch=arch)

    req = CubinBuildRequest(
      abi_plan=plan,
      nodes=tuple(sched),
      used_gprs=24,
      used_barriers=2,
      shared_mem_bytes=smem,
    )
    enc = encode_cubin(req)
    assert isinstance(enc, Ok)
    assert enc.value[:4] == ELF_MAGIC

    dec = decode_cubin(enc.value)
    assert isinstance(dec, Ok)
    assert dec.value.kernel_name == f"kern_{arch}"
    assert dec.value.profile.sm_arch == arch
    assert dec.value.used_gprs == 24
    assert dec.value.used_barriers == 2
    assert dec.value.shared_mem_bytes == smem
    assert len(dec.value.params) == 3

  # Encode failure propagation when nodes contain an unencodable instruction
  bad_plan = plan_kernel_abi("bad_k", nodes, in_map, SM_ARCH_PROFILES["sm_80"])
  bad_req = CubinBuildRequest(
    abi_plan=bad_plan,
    nodes=(NvidiaSassInstruction(opcode="FAKE_OP", operands=[]),),
  )
  assert isinstance(encode_cubin(bad_req), Err)


def test_cubin_nv_info_and_corrupt_elf_error_branches() -> None:
  """Verify `_parse_kernel_nv_info` edge records and all `decode_cubin` corrupt-ELF `Err` branches."""
  prof80 = SM_ARCH_PROFILES["sm_80"]

  # 1. KPARAM_INFO with byte_size == 0 (8-byte pointer fallback) + truncated SVAL + unknown fmt
  rec_zero_sz = struct.pack("<BBHIHHI", EIFMT_SVAL, EIATTR_KPARAM_INFO, 12, 0, 0, 0, 0x10)
  rec_trunc = struct.pack("<BBH", EIFMT_SVAL, EIATTR_KPARAM_INFO, 99)
  parsed_p = _parse_kernel_nv_info(rec_zero_sz + rec_trunc, prof80)
  assert len(parsed_p) == 1
  assert parsed_p[0].byte_size == 8

  rec_unknown_fmt = struct.pack("<BBH", 0xFF, 0x01, 0)
  assert _parse_kernel_nv_info(rec_unknown_fmt, prof80) == ()

  # Build a valid cubin once and mutate copies for each ELF64 integrity check
  plan = plan_kernel_abi("k_valid", [LogicalNode("x", "Input")], {}, prof80)
  sched = schedule_sass_nodes([NvidiaSassInstruction(opcode="EXIT", operands=[])], sm_arch="sm_80")
  ok_cubin = encode_cubin(CubinBuildRequest(abi_plan=plan, nodes=tuple(sched)))
  assert isinstance(ok_cubin, Ok)
  valid_bytes = ok_cubin.value

  # Truncated / bad magic
  assert isinstance(decode_cubin(b"short"), Err)
  assert isinstance(decode_cubin(b"BAD!" + valid_bytes[4:]), Err)

  # Wrong ELFCLASS (32-bit = 1)
  bad_class = bytearray(valid_bytes)
  bad_class[4] = 1
  assert isinstance(decode_cubin(bytes(bad_class)), Err)

  # Unsupported SM version (e.g. sm_77) in e_flags
  eh = list(struct.unpack_from(_EHDR_FMT, valid_bytes, 0))
  eh_bad_sm = list(eh)
  eh_bad_sm[7] = 77
  buf_bad_sm = bytearray(valid_bytes)
  struct.pack_into(_EHDR_FMT, buf_bad_sm, 0, *eh_bad_sm)
  assert isinstance(decode_cubin(bytes(buf_bad_sm)), Err)

  # Corrupt section header table (e_shnum = 0)
  eh_no_sh = list(eh)
  eh_no_sh[12] = 0
  buf_no_sh = bytearray(valid_bytes)
  struct.pack_into(_EHDR_FMT, buf_no_sh, 0, *eh_no_sh)
  assert isinstance(decode_cubin(bytes(buf_no_sh)), Err)

  # Out-of-range e_shstrndx
  eh_bad_str = list(eh)
  eh_bad_str[13] = 99
  buf_bad_str = bytearray(valid_bytes)
  struct.pack_into(_EHDR_FMT, buf_bad_str, 0, *eh_bad_str)
  assert isinstance(decode_cubin(bytes(buf_bad_str)), Err)

  # Truncated .text section (sh_size exceeds file size)
  e_shoff = int(eh[6])
  e_shentsize = int(eh[11])
  text_shdr_pos = e_shoff + 7 * e_shentsize
  t_sh = list(struct.unpack_from(_SHDR_FMT, valid_bytes, text_shdr_pos))
  t_sh_trunc = list(t_sh)
  t_sh_trunc[5] = len(valid_bytes) + 1024
  buf_trunc_text = bytearray(valid_bytes)
  struct.pack_into(_SHDR_FMT, buf_trunc_text, text_shdr_pos, *t_sh_trunc)
  assert isinstance(decode_cubin(bytes(buf_trunc_text)), Err)

  # Corrupt 128-bit instruction word inside .text
  text_file_off = int(t_sh[4])
  buf_bad_inst = bytearray(valid_bytes)
  buf_bad_inst[text_file_off : text_file_off + 16] = b"\xff" * 16
  assert isinstance(decode_cubin(bytes(buf_bad_inst)), Err)

  # Missing .text.<kernel> section (change sh_type of section 7 to SHT_NULL = 0)
  t_sh_null = list(t_sh)
  t_sh_null[1] = 0
  buf_no_text = bytearray(valid_bytes)
  struct.pack_into(_SHDR_FMT, buf_no_text, text_shdr_pos, *t_sh_null)
  assert isinstance(decode_cubin(bytes(buf_no_text)), Err)
  _ = (ELFCLASS64, ELFDATA2LSB, EM_CUDA)
