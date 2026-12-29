"""Silicon-Accurate Variable-Length (32 / 64 / 96-Bit) Binary Decoder for AMD RDNA (`gfx1030` - `gfx1200`)."""

from __future__ import annotations

import struct
import typing

from ml_switcheroo_ir import Err, Ok, Result

from ml_switcheroo.core.compiler.backends.rdna._encoder_tables import (
  CODE_TO_INLINE_FLOAT,
  DPP_CTRL_TO_MOD,
  GLOBAL_OPCODES,
  ID_TO_VOPD_OPCODE,
  IMM_TO_DELAY_ALU_MOD,
  SOP1_OPCODES,
  SOP2_OPCODES,
  SOPC_OPCODES,
  SOPK_OPCODES,
  SOPP_BRANCH_OPS,
  SOPP_OPCODES,
  VOP1_OPCODES,
  VOP2_OPCODES,
  VOP3_OPCODES,
  VOP3P_WMMA_OPCODES,
  VOPC_OPCODES,
  RdnaGenKey,
  gfx_to_gen_key,
  m0_sreg_code,
  null_sreg_code,
)
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import get_gfx_arch_profile
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaModifier,
  RdnaNode,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError


def _fault(gfx_arch: str, stage: str, mnemonic: str | None, detail: str) -> Err[SwitcherooDomainError]:
  """Construct an `Err(IsaBinaryCodecFault)` for RDNA binary decoder failures.

  Args:
      gfx_arch: Target GFX architecture identifier.
      stage: Codec pipeline stage (`'decode_rdna'`).
      mnemonic: Instruction mnemonic or hex word string, or `None`.
      detail: Human-readable error detail.

  Returns:
      `Err(IsaBinaryCodecFault)`.
  """
  return Err(IsaBinaryCodecFault(dialect="rdna", sm_arch=gfx_arch, stage=stage, mnemonic=mnemonic, detail=detail))


def _decode_sreg_node(code: int, gen: RdnaGenKey, count: int = 1) -> RdnaSGPR | RdnaSpecialReg:
  """Decode an 8-bit `0x00..0x7f` scalar register code into `RdnaSGPR` or `RdnaSpecialReg`.

  Args:
      code: 8-bit register code (`0..127`).
      gen: Target encoding generation key.
      count: Register width (`1`, `2`, `4`, `8`).

  Returns:
      Reconstructed `RdnaSGPR` or `RdnaSpecialReg`.
  """
  if 0 <= code <= 105:
    return RdnaSGPR(index=code, count=count)
  if code == 0x6A:
    return RdnaSpecialReg(name="vcc" if count == 2 else "vcc_lo")
  if code == 0x6B:
    return RdnaSpecialReg(name="vcc_hi")
  if code == null_sreg_code(gen):
    return RdnaSpecialReg(name="null")
  if code == m0_sreg_code(gen):
    return RdnaSpecialReg(name="m0")
  if code == 0x7E:
    return RdnaSpecialReg(name="exec" if count == 2 else "exec_lo")
  return RdnaSpecialReg(name="exec_hi")


def _decode_src9(
  code9: int,
  lit32: int | None,
  gen: RdnaGenKey,
  *,
  is_float_op: bool,
  reg_count: int = 1,
) -> RdnaVGPR | RdnaSGPR | RdnaSpecialReg | RdnaImmediate:
  """Decode a 9-bit RDNA source code (+ optional 32-bit literal) back into a CST operand.

  Args:
      code9: 9-bit source operand code (`0..511`).
      lit32: Optional 32-bit literal constant word when `code9 == 0xff`.
      gen: Encoding generation key.
      is_float_op: Whether `lit32` should decode as IEEE-754 float32 vs hex/int32.
      reg_count: Register slice count (`1`, `2`, `4`, `8`).

  Returns:
      Reconstructed RDNA CST operand node.
  """
  if code9 >= 256:
    return RdnaVGPR(index=code9 - 256, count=reg_count)
  if code9 <= 0x7F:
    return _decode_sreg_node(code9, gen, count=reg_count)
  if 0x80 <= code9 <= 0xC0:
    return RdnaImmediate(value=code9 - 0x80)
  if 0xC1 <= code9 <= 0xD0:
    return RdnaImmediate(value=-(code9 - 0xC0))
  if code9 in CODE_TO_INLINE_FLOAT:
    return RdnaImmediate(value=CODE_TO_INLINE_FLOAT[code9])
  raw = lit32 if lit32 is not None else 0
  if is_float_op and raw not in (0x7FFFFFFF, 0x80000000, 0xFF800000):
    fval: float = struct.unpack("<f", struct.pack("<I", raw))[0]
    return RdnaImmediate(value=round(fval, 7))
  return RdnaImmediate(value=raw, is_hex=True)


def _unpack_waitcnt_mods(simm16: int, gen: RdnaGenKey) -> list[RdnaModifier]:
  """Unpack `s_waitcnt` 16-bit `simm16` back into `vmcnt(...)` / `lgkmcnt(...)` `RdnaModifier` list.

  Args:
      simm16: 16-bit unsigned `simm16` payload.
      gen: `'gfx10'` or `'gfx11'`.

  Returns:
      List of `RdnaModifier` tokens.
  """
  if gen == "gfx10":
    vm = (simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4)
    exp = (simm16 >> 4) & 0x7
    lgkm = (simm16 >> 8) & 0x3F
  else:
    exp = simm16 & 0x7
    lgkm = (simm16 >> 4) & 0x3F
    vm = (simm16 >> 10) & 0x3F

  mods: list[RdnaModifier] = []
  if vm < 0x3F:
    mods.append(RdnaModifier(name=f"vmcnt({vm})"))
  if lgkm < 0x3F:
    mods.append(RdnaModifier(name=f"lgkmcnt({lgkm})"))
  if exp < 0x7:
    mods.append(RdnaModifier(name=f"expcnt({exp})"))
  return mods if mods else [RdnaModifier(name="vmcnt(0)")]


def _build_reverse_table(tbl: typing.Mapping[str, int]) -> dict[int, str]:
  """Invert a `mnemonic -> opcode_id` table (preferring canonical first entry on aliases).

  Args:
      tbl: Forward `mnemonic -> opcode_id` dictionary.

  Returns:
      Reverse `opcode_id -> canonical_mnemonic` dictionary.
  """
  rev: dict[int, str] = {}
  for name, code in tbl.items():
    rev.setdefault(code, name)
  return rev


def _decode_sopp_word(
  w0: int,
  gen: RdnaGenKey,
  gfx_arch: str,
  pc: int,
  addr_to_label: typing.Mapping[int, str] | None,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]]:
  """Decode a 32-bit `SOPP` control/wait/branch instruction word.

  Args:
      w0: 32-bit SOPP machine word.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.
      pc: Byte PC of instruction.
      addr_to_label: Optional byte-address to label-name map.

  Returns:
      `Ok((RdnaInstruction, 4))` or `Err(IsaBinaryCodecFault)`.
  """
  op_id = (w0 >> 16) & 0x7F
  simm16 = w0 & 0xFFFF
  signed16 = simm16 - 0x10000 if simm16 & 0x8000 else simm16
  mnem = _build_reverse_table(SOPP_OPCODES[gen]).get(op_id)
  if mnem is None:
    return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown SOPP opcode {hex(op_id)} on '{gfx_arch}'.")
  if mnem in ("s_endpgm", "s_barrier"):
    return Ok((RdnaInstruction(opcode=mnem), 4))
  if mnem == "s_waitcnt":
    return Ok((RdnaInstruction(opcode="s_waitcnt", modifiers=_unpack_waitcnt_mods(simm16, gen)), 4))
  if mnem == "s_delay_alu":
    mod_nm = IMM_TO_DELAY_ALU_MOD.get(simm16, "instid0(VALU_DEP_1)")
    return Ok((RdnaInstruction(opcode="s_delay_alu", modifiers=[RdnaModifier(name=mod_nm)]), 4))
  if mnem in SOPP_BRANCH_OPS:
    target_pc = pc + 4 + (signed16 << 2)
    if addr_to_label is not None and target_pc in addr_to_label:
      return Ok((RdnaInstruction(opcode=mnem, operands=[RdnaLabelRef(name=addr_to_label[target_pc])]), 4))
    return Ok((RdnaInstruction(opcode=mnem, operands=[RdnaImmediate(value=signed16)]), 4))
  if mnem == "s_barrier_wait":
    return Ok((RdnaInstruction(opcode=mnem, operands=[RdnaImmediate(value=signed16)]), 4))
  return Ok((RdnaInstruction(opcode=mnem, operands=[RdnaImmediate(value=simm16, is_hex=True)]), 4))


def _decode_sopp_sopi_word(
  w0: int,
  data: bytes,
  offset: int,
  gen: RdnaGenKey,
  gfx_arch: str,
  pc: int,
  addr_to_label: typing.Mapping[int, str] | None,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]] | None:
  """Decode 32-bit/64-bit `SOPP`, `SOPC`, `SOP1`, `SOPK`, or `SOP2` scalar words if matched.

  Args:
      w0: Leading 32-bit little-endian instruction dword.
      data: Full `.text` byte buffer.
      offset: Current byte cursor in `data`.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.
      pc: Byte PC of instruction.
      addr_to_label: Optional byte-address to label-name map.

  Returns:
      `Ok((RdnaInstruction, byte_len))`, `Err(IsaBinaryCodecFault)`, or `None` if not scalar.
  """
  if (w0 >> 23) == 0x17F:
    return _decode_sopp_word(w0, gen, gfx_arch, pc, addr_to_label)

  if (w0 >> 24) == 0xBF and ((w0 >> 23) & 1) == 0:
    op_c = (w0 >> 16) & 0x7F
    mnem_c = _build_reverse_table(SOPC_OPCODES).get(op_c)
    if mnem_c is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown SOPC opcode {hex(op_c)}.")
    s0_c = w0 & 0xFF
    s1_c = (w0 >> 8) & 0xFF
    need_lit = s0_c == 0xFF or s1_c == 0xFF
    if need_lit and offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", mnem_c, "Truncated SOPC 32-bit literal.")
    lit_c = struct.unpack_from("<I", data, offset + 4)[0] if need_lit else None
    return Ok(
      (
        RdnaInstruction(
          opcode=mnem_c,
          operands=[
            _decode_src9(s0_c, lit_c, gen, is_float_op=False),
            _decode_src9(s1_c, lit_c, gen, is_float_op=False),
          ],
        ),
        8 if need_lit else 4,
      )
    )

  if (w0 >> 23) == 0x17D:
    op_1 = (w0 >> 8) & 0xFF
    sdst_1 = (w0 >> 16) & 0x7F
    s0_1 = w0 & 0xFF
    mnem_1 = _build_reverse_table(SOP1_OPCODES[gen]).get(op_1)
    if mnem_1 is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown SOP1 opcode {hex(op_1)}.")
    need_l1 = s0_1 == 0xFF
    if need_l1 and offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", mnem_1, "Truncated SOP1 literal.")
    lit_1 = struct.unpack_from("<I", data, offset + 4)[0] if need_l1 else None
    cnt_1 = 2 if mnem_1 == "s_mov_b64" else 1
    src_node = _decode_src9(s0_1, lit_1, gen, is_float_op=False, reg_count=cnt_1)
    if mnem_1 == "s_barrier_signal":
      return Ok((RdnaInstruction(opcode=mnem_1, operands=[src_node]), 8 if need_l1 else 4))
    return Ok(
      (
        RdnaInstruction(opcode=mnem_1, operands=[_decode_sreg_node(sdst_1, gen, count=cnt_1), src_node]),
        8 if need_l1 else 4,
      )
    )

  if (w0 >> 28) == 0xB and (w0 >> 23) not in (0x17D, 0x17E, 0x17F):
    op_k = (w0 >> 23) & 0x1F
    sdst_k = (w0 >> 16) & 0x7F
    imm_k = w0 & 0xFFFF
    mnem_k = _build_reverse_table(SOPK_OPCODES[gen]).get(op_k)
    if mnem_k is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown SOPK opcode {hex(op_k)}.")
    signed_k = imm_k - 0x10000 if (imm_k & 0x8000 and mnem_k != "s_waitcnt_vscnt") else imm_k
    return Ok(
      (
        RdnaInstruction(
          opcode=mnem_k,
          operands=[_decode_sreg_node(sdst_k, gen), RdnaImmediate(value=signed_k, is_hex=(mnem_k == "s_waitcnt_vscnt"))],
        ),
        4,
      )
    )

  if (w0 >> 30) == 0x2:
    op_2 = (w0 >> 23) & 0x7F
    sdst_2 = (w0 >> 16) & 0x7F
    s1_2 = (w0 >> 8) & 0xFF
    s0_2 = w0 & 0xFF
    mnem_2 = _build_reverse_table(SOP2_OPCODES[gen]).get(op_2)
    if mnem_2 is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown SOP2 opcode {hex(op_2)}.")
    need_l2 = s0_2 == 0xFF or s1_2 == 0xFF
    if need_l2 and offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", mnem_2, "Truncated SOP2 literal.")
    lit_2 = struct.unpack_from("<I", data, offset + 4)[0] if need_l2 else None
    cnt_2 = 2 if mnem_2.endswith("_b64") else 1
    return Ok(
      (
        RdnaInstruction(
          opcode=mnem_2,
          operands=[
            _decode_sreg_node(sdst_2, gen, count=cnt_2),
            _decode_src9(s0_2, lit_2, gen, is_float_op=False, reg_count=cnt_2),
            _decode_src9(s1_2, lit_2, gen, is_float_op=False, reg_count=cnt_2),
          ],
        ),
        8 if need_l2 else 4,
      )
    )

  return None


def _decode_vglobal_96(
  w0: int,
  data: bytes,
  offset: int,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]]:
  """Decode an RDNA4 (`gfx1200`) 96-bit (12-byte) `VGLOBAL` (`0xee`) instruction.

  Args:
      w0: Leading 32-bit VGLOBAL dword.
      data: Full `.text` byte buffer.
      offset: Current byte cursor in `data`.
      gen: Encoding generation key (`'gfx12'`).
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok((RdnaInstruction, 12))` or `Err(IsaBinaryCodecFault)`.
  """
  if offset + 12 > len(data):
    return _fault(gfx_arch, "decode_rdna", "VGLOBAL", "Truncated 96-bit GFX12 VGLOBAL instruction.")
  _, w1, w2 = struct.unpack_from("<III", data, offset)
  gl_op = (w0 >> 14) & 0xFF
  saddr_c = w0 & 0x7F
  rev_gl = {
    code: (nm, width, is_ld) for nm, (code, width, is_ld) in GLOBAL_OPCODES["gfx12"].items() if "_dword" not in nm
  }
  entry = rev_gl.get(gl_op)
  if entry is None:
    return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown GFX12 VGLOBAL opcode {hex(gl_op)}.")
  mnem, width, is_ld = entry
  raw_off24 = (w2 >> 8) & 0xFFFFFF
  ioff = raw_off24 - 0x1000000 if (raw_off24 & 0x800000) else raw_off24
  is_off = saddr_c == null_sreg_code(gen)
  saddr_op: IsaNode = RdnaModifier(name="off") if is_off else RdnaSGPR(index=saddr_c, count=2)
  vaddr_node = RdnaVGPR(index=w2 & 0xFF, count=2 if is_off else 1)
  mods = [RdnaModifier(name=f"offset:{ioff}")] if ioff != 0 else []
  val_idx = (w1 & 0xFF) if is_ld else ((w1 >> 23) & 0xFF)
  val_node = RdnaVGPR(index=val_idx, count=width)
  ops_vg: list[IsaNode] = [val_node, vaddr_node, saddr_op] if is_ld else [vaddr_node, val_node, saddr_op]
  return Ok((RdnaInstruction(opcode=mnem, operands=ops_vg, modifiers=mods), 12))


def _decode_mem_multiword(
  w0: int,
  data: bytes,
  offset: int,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]] | None:
  """Decode 64-bit `SMEM`, `DS`, `GLOBAL`, or 96-bit `VGLOBAL` memory words if matched.

  Args:
      w0: Leading 32-bit instruction word.
      data: Full `.text` byte buffer.
      offset: Current byte cursor in `data`.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok((RdnaInstruction, byte_len))`, `Err(IsaBinaryCodecFault)`, or `None` if not memory.
  """
  top8 = (w0 >> 24) & 0xFF
  top6 = (w0 >> 26) & 0x3F

  if top8 == 0xEE and gen == "gfx12":
    return _decode_vglobal_96(w0, data, offset, gen, gfx_arch)

  if top6 == 0x3D:
    if offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", "SMEM", "Truncated 64-bit SMEM instruction.")
    w1_sm = struct.unpack_from("<I", data, offset + 4)[0]
    sm_op = ((w0 >> 13) & 0x1F) if gen == "gfx12" else ((w0 >> 18) & 0xFF)
    use_b = gen != "gfx10"
    sm_names = {
      0: ("s_load_b32" if use_b else "s_load_dword", 1),
      1: ("s_load_b64" if use_b else "s_load_dwordx2", 2),
      2: ("s_load_b128" if use_b else "s_load_dwordx4", 4),
      3: ("s_load_b256" if use_b else "s_load_dwordx8", 8),
    }
    sm_entry = sm_names.get(sm_op)
    if sm_entry is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown SMEM opcode {hex(sm_op)}.")
    return Ok(
      (
        RdnaInstruction(
          opcode=sm_entry[0],
          operands=[
            RdnaSGPR(index=(w0 >> 6) & 0x7F, count=sm_entry[1]),
            RdnaSGPR(index=(w0 & 0x3F) << 1, count=2),
            RdnaImmediate(value=w1_sm & 0x1FFFFF, is_hex=True),
          ],
        ),
        8,
      )
    )

  if top6 == 0x36:
    if offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", "DS", "Truncated 64-bit DS instruction.")
    w1_ds = struct.unpack_from("<I", data, offset + 4)[0]
    use_st = gen != "gfx10"
    ds_rev = {
      0x0D: ("ds_store_b32" if use_st else "ds_write_b32", 1, False),
      0x36: ("ds_load_b32" if use_st else "ds_read_b32", 1, True),
      0x4D: ("ds_store_b64" if use_st else "ds_write_b64", 2, False),
      0x76: ("ds_load_b64" if use_st else "ds_read_b64", 2, True),
      0xDF: ("ds_store_b128" if use_st else "ds_write_b128", 4, False),
      0xFF: ("ds_load_b128" if use_st else "ds_read_b128", 4, True),
    }
    d_ent = ds_rev.get((w0 >> 18) & 0xFF)
    if d_ent is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown DS opcode {hex((w0 >> 18) & 0xFF)}.")
    off16 = w0 & 0xFFFF
    d_mods = [RdnaModifier(name=f"offset:{off16}")] if off16 else []
    addr_v = RdnaVGPR(index=w1_ds & 0xFF, count=1)
    if d_ent[2]:
      return Ok(
        (
          RdnaInstruction(
            opcode=d_ent[0], operands=[RdnaVGPR(index=(w1_ds >> 24) & 0xFF, count=d_ent[1]), addr_v], modifiers=d_mods
          ),
          8,
        )
      )
    return Ok(
      (
        RdnaInstruction(
          opcode=d_ent[0], operands=[addr_v, RdnaVGPR(index=(w1_ds >> 8) & 0xFF, count=d_ent[1])], modifiers=d_mods
        ),
        8,
      )
    )

  if top6 == 0x37 and gen != "gfx12":
    if offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", "GLOBAL", "Truncated 64-bit GLOBAL instruction.")
    w1_g = struct.unpack_from("<I", data, offset + 4)[0]
    raw13 = w0 & 0x1FFF
    off13 = raw13 - 0x2000 if (raw13 & 0x1000) else raw13
    rev_g = {
      code: (nm, width, is_ld)
      for nm, (code, width, is_ld) in GLOBAL_OPCODES[gen].items()
      if (gen == "gfx10" or "_dword" not in nm)
    }
    g_ent = rev_g.get((w0 >> 18) & 0x7F)
    if g_ent is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown GLOBAL opcode {hex((w0 >> 18) & 0x7F)}.")
    saddr_g = (w1_g >> 16) & 0x7F
    is_off_g = saddr_g == null_sreg_code(gen)
    s_op: IsaNode = RdnaModifier(name="off") if is_off_g else RdnaSGPR(index=saddr_g, count=2)
    va_g = RdnaVGPR(index=w1_g & 0xFF, count=2 if is_off_g else 1)
    g_mods = [RdnaModifier(name=f"offset:{off13}")] if off13 else []
    if g_ent[2]:
      return Ok(
        (
          RdnaInstruction(
            opcode=g_ent[0], operands=[RdnaVGPR(index=(w1_g >> 24) & 0xFF, count=g_ent[1]), va_g, s_op], modifiers=g_mods
          ),
          8,
        )
      )
    return Ok(
      (
        RdnaInstruction(
          opcode=g_ent[0], operands=[va_g, RdnaVGPR(index=(w1_g >> 8) & 0xFF, count=g_ent[1]), s_op], modifiers=g_mods
        ),
        8,
      )
    )

  return None


def _decode_multiword_mem_or_vop3(
  w0: int,
  data: bytes,
  offset: int,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]] | None:
  """Decode 64-bit `SMEM`, `DS`, `GLOBAL`, `VOP3`, `VOP3P`, `VOPD`, or 96-bit `VGLOBAL` words.

  Args:
      w0: Leading 32-bit instruction word.
      data: Full `.text` byte buffer.
      offset: Current byte cursor in `data`.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok((RdnaNode, byte_len))`, `Err(IsaBinaryCodecFault)`, or `None` if 32-bit VOP1/2/C.
  """
  mem_res = _decode_mem_multiword(w0, data, offset, gen, gfx_arch)
  if mem_res is not None:
    return mem_res

  top8 = (w0 >> 24) & 0xFF
  top6 = (w0 >> 26) & 0x3F

  if top8 == 0xCC:  # VOP3P / WMMA
    if offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", "WMMA", "Truncated 64-bit VOP3P/WMMA instruction.")
    w1_wm = struct.unpack_from("<I", data, offset + 4)[0]
    wm_op = (w0 >> 16) & 0x7F
    wm_mnem = _build_reverse_table(VOP3P_WMMA_OPCODES).get(wm_op)
    if wm_mnem is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown VOP3P/WMMA opcode {hex(wm_op)}.")
    ab_w = 4 if gen == "gfx12" else 8
    cd_w = 4 if ("_f16_16x16x16_" in wm_mnem and gen == "gfx12") else 8
    vdst_wm = RdnaVGPR(index=w0 & 0xFF, count=cd_w)
    s0_wm = RdnaVGPR(index=(w1_wm & 0x1FF) - 256, count=ab_w)
    s1_wm = RdnaVGPR(index=((w1_wm >> 9) & 0x1FF) - 256, count=ab_w)
    s2_wm = RdnaVGPR(index=((w1_wm >> 18) & 0x1FF) - 256, count=cd_w)
    return Ok((RdnaInstruction(opcode=wm_mnem, operands=[vdst_wm, s0_wm, s1_wm, s2_wm]), 8))

  if top6 == 0x32 and gen != "gfx10":  # VOPD (0xc8..0xcb)
    if offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", "VOPD", "Truncated 64-bit VOPD instruction.")
    w1_vd = struct.unpack_from("<I", data, offset + 4)[0]
    opx = (w0 >> 22) & 0xF
    opy = (w0 >> 17) & 0x1F
    mx = ID_TO_VOPD_OPCODE.get(opx)
    my = ID_TO_VOPD_OPCODE.get(opy)
    if mx is None or my is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown VOPD opcodes ({opx}, {opy}).")
    s0x_c = w0 & 0x1FF
    vs1x_c = (w0 >> 9) & 0xFF
    s0y_c = w1_vd & 0x1FF
    vs1y_c = (w1_vd >> 9) & 0xFF
    vdstx = (w1_vd >> 24) & 0xFF
    vdsty = (((w1_vd >> 17) & 0x7F) << 1) | ((vdstx & 1) ^ 1)
    need_lv = s0x_c == 0xFF or s0y_c == 0xFF
    if need_lv and offset + 12 > len(data):
      return _fault(gfx_arch, "decode_rdna", "VOPD", "Truncated 96-bit VOPD literal.")
    lit_v = struct.unpack_from("<I", data, offset + 8)[0] if need_lv else None
    ops_x: list[IsaNode] = [RdnaVGPR(index=vdstx), _decode_src9(s0x_c, lit_v, gen, is_float_op=True)]
    if mx != "v_dual_mov_b32":
      ops_x.append(RdnaVGPR(index=vs1x_c))
    ops_y: list[IsaNode] = [RdnaVGPR(index=vdsty), _decode_src9(s0y_c, lit_v, gen, is_float_op=True)]
    if my != "v_dual_mov_b32":
      ops_y.append(RdnaVGPR(index=vs1y_c))
    return Ok(
      (
        RdnaDualInstruction(
          op_x=RdnaInstruction(opcode=mx, operands=ops_x), op_y=RdnaInstruction(opcode=my, operands=ops_y)
        ),
        12 if need_lv else 8,
      )
    )

  if top6 == 0x35:  # VOP3 / VOP3SD (0xd4..0xd7)
    return _decode_vop3_word(w0, data, offset, gen, gfx_arch)

  return None


def _apply_vop3_src_mods(
  node: RdnaVGPR | RdnaSGPR | RdnaSpecialReg | RdnaImmediate,
  neg: bool,
  abs_flag: bool,
) -> IsaNode:
  """Attach VOP3 `negated` / `absolute` flags to a decoded register operand.

  Args:
      node: Decoded operand CST node.
      neg: Whether VOP3 `neg` bit is set for this source slot.
      abs_flag: Whether VOP3 `abs` bit is set for this source slot.

  Returns:
      Updated CST operand node.
  """
  if isinstance(node, (RdnaVGPR, RdnaSGPR, RdnaSpecialReg)) and (neg or abs_flag):
    return node.model_copy(update={"negated": neg, "absolute": abs_flag})
  return node


def _decode_vop3_word(
  w0: int,
  data: bytes,
  offset: int,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]]:
  """Decode a 64-bit `VOP3` / `VOP3SD` (`0xd4..0xd7`) instruction word.

  Args:
      w0: First 32-bit VOP3 dword.
      data: Full `.text` byte buffer.
      offset: Byte offset of `w0`.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok((RdnaInstruction, 8))` or `Err(IsaBinaryCodecFault)`.
  """
  if offset + 8 > len(data):
    return _fault(gfx_arch, "decode_rdna", "VOP3", "Truncated 64-bit VOP3 instruction.")
  w1 = struct.unpack_from("<I", data, offset + 4)[0]
  op10 = (w0 >> 16) & 0x3FF
  clmp = bool((w0 >> 15) & 1)
  sdst_or_abs = (w0 >> 8) & 0x7F
  vdst = w0 & 0xFF
  s_codes = [w1 & 0x1FF, (w1 >> 9) & 0x1FF, (w1 >> 18) & 0x1FF]
  neg_m = (w1 >> 29) & 0x7
  mods = [RdnaModifier(name="clamp")] if clmp else []

  rev_v3 = _build_reverse_table(VOP3_OPCODES[gen])
  rev_vc = _build_reverse_table(VOPC_OPCODES[gen])
  rev_v2 = _build_reverse_table(VOP2_OPCODES[gen])
  rev_v1 = _build_reverse_table(VOP1_OPCODES)

  if op10 in rev_v3:
    mnem = rev_v3[op10]
    is_flt = "f32" in mnem
    if mnem in ("v_add_co_u32", "v_sub_co_u32"):
      s0 = _decode_src9(s_codes[0], None, gen, is_float_op=False)
      s1 = _decode_src9(s_codes[1], None, gen, is_float_op=False)
      return Ok(
        (
          RdnaInstruction(
            opcode=mnem, operands=[RdnaVGPR(index=vdst), _decode_sreg_node(sdst_or_abs, gen), s0, s1], modifiers=mods
          ),
          8,
        )
      )
    arity = 3 if mnem in ("v_mul_lo_u32", "v_mul_hi_u32", "v_readlane_b32", "v_writelane_b32") else 4
    srcs = [
      _apply_vop3_src_mods(
        _decode_src9(s_codes[i], None, gen, is_float_op=is_flt),
        bool(neg_m & (1 << i)),
        bool(sdst_or_abs & (1 << i)),
      )
      for i in range(arity - 1)
    ]
    return Ok((RdnaInstruction(opcode=mnem, operands=[RdnaVGPR(index=vdst), *srcs], modifiers=mods), 8))

  if op10 in rev_vc:
    mnem_c = rev_vc[op10]
    is_fc = "f32" in mnem_c
    sc = [
      _apply_vop3_src_mods(
        _decode_src9(s_codes[i], None, gen, is_float_op=is_fc),
        bool(neg_m & (1 << i)),
        bool(sdst_or_abs & (1 << i)),
      )
      for i in range(2)
    ]
    return Ok((RdnaInstruction(opcode=mnem_c, operands=[_decode_sreg_node(vdst, gen), *sc], modifiers=mods), 8))

  if 0x180 <= op10 < 0x200 and (op10 - 0x180) in rev_v1:
    mnem_1 = rev_v1[op10 - 0x180]
    s_1 = _apply_vop3_src_mods(
      _decode_src9(s_codes[0], None, gen, is_float_op=("f32" in mnem_1)),
      bool(neg_m & 1),
      bool(sdst_or_abs & 1),
    )
    return Ok((RdnaInstruction(opcode=mnem_1, operands=[RdnaVGPR(index=vdst), s_1], modifiers=mods), 8))

  if 0x100 <= op10 < 0x140 and (op10 - 0x100) in rev_v2:
    mnem_2 = rev_v2[op10 - 0x100]
    s_2 = [
      _apply_vop3_src_mods(
        _decode_src9(s_codes[i], None, gen, is_float_op=("f32" in mnem_2)),
        bool(neg_m & (1 << i)),
        bool(sdst_or_abs & (1 << i)),
      )
      for i in range(2)
    ]
    return Ok((RdnaInstruction(opcode=mnem_2, operands=[RdnaVGPR(index=vdst), *s_2], modifiers=mods), 8))

  return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown VOP3 10-bit opcode {hex(op10)} on '{gfx_arch}'.")


def _decode_dpp_tail(
  mnem_base: str,
  vdst: int,
  vsrc1: int | None,
  data: bytes,
  offset: int,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]]:
  """Decode the trailing 32-bit DPP16 control word (`src0 == 0xfa`) for VOP1/VOP2 DPP instructions.

  Args:
      mnem_base: Base VOP1/VOP2 mnemonic (`'v_add_f32'`, `'v_max_f32'`, etc.).
      vdst: Destination VGPR index.
      vsrc1: Optional `vsrc1` VGPR index (`None` for VOP1_DPP).
      data: Full `.text` byte buffer.
      offset: Starting byte offset of the 64-bit DPP instruction.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok((RdnaInstruction, 8))` or `Err(IsaBinaryCodecFault)`.
  """
  if offset + 8 > len(data):
    return _fault(gfx_arch, "decode_rdna", f"{mnem_base}_dpp", "Truncated 64-bit VOP_DPP word.")
  w1 = struct.unpack_from("<I", data, offset + 4)[0]
  src0_idx = w1 & 0xFF
  dpp_ctrl = (w1 >> 8) & 0x1FF
  bound_c = (w1 >> 19) & 0x1
  bank_m = (w1 >> 24) & 0xF
  row_m = (w1 >> 28) & 0xF
  dpp_tok = DPP_CTRL_TO_MOD.get(dpp_ctrl, "row_shr:1")
  mods = [
    RdnaModifier(name=dpp_tok),
    RdnaModifier(name=f"row_mask:{hex(row_m)}"),
    RdnaModifier(name=f"bank_mask:{hex(bank_m)}"),
  ]
  if bound_c:
    mods.append(RdnaModifier(name="bound_ctrl:1"))
  ops: list[IsaNode] = [RdnaVGPR(index=vdst), RdnaVGPR(index=src0_idx)]
  if vsrc1 is not None:
    ops.append(RdnaVGPR(index=vsrc1))
  return Ok((RdnaInstruction(opcode=f"{mnem_base}_dpp", operands=ops, modifiers=mods), 8))


def _decode_vop1_vop2_vopc(
  w0: int,
  data: bytes,
  offset: int,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]]:
  """Decode 32-bit/64-bit `VOP1`, `VOPC`, or `VOP2` (+ DPP / literal) vector words.

  Args:
      w0: Leading 32-bit vector instruction word.
      data: Full `.text` byte buffer.
      offset: Current byte cursor in `data`.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok((RdnaInstruction, consumed_bytes))` or `Err(IsaBinaryCodecFault)`.
  """
  if (w0 >> 25) == 0x3F:
    vdst = (w0 >> 17) & 0xFF
    op1 = (w0 >> 9) & 0xFF
    src0 = w0 & 0x1FF
    mnem1 = _build_reverse_table(VOP1_OPCODES).get(op1)
    if mnem1 is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown VOP1 opcode {hex(op1)}.")
    if src0 == 0xFA:
      return _decode_dpp_tail(mnem1, vdst, None, data, offset, gfx_arch)
    need_l = src0 == 0xFF
    if need_l and offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", mnem1, "Truncated VOP1 32-bit literal.")
    lit1 = struct.unpack_from("<I", data, offset + 4)[0] if need_l else None
    dst_op: IsaNode = _decode_sreg_node(vdst, gen) if mnem1 == "v_readfirstlane_b32" else RdnaVGPR(index=vdst)
    return Ok(
      (
        RdnaInstruction(opcode=mnem1, operands=[dst_op, _decode_src9(src0, lit1, gen, is_float_op=("f32" in mnem1))]),
        8 if need_l else 4,
      )
    )

  if (w0 >> 25) == 0x3E:
    opc = (w0 >> 17) & 0xFF
    vs1_c = (w0 >> 9) & 0xFF
    s0_c = w0 & 0x1FF
    mnem_c = _build_reverse_table(VOPC_OPCODES[gen]).get(opc)
    if mnem_c is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown VOPC opcode {hex(opc)}.")
    need_lc = s0_c == 0xFF
    if need_lc and offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", mnem_c, "Truncated VOPC literal.")
    lit_c = struct.unpack_from("<I", data, offset + 4)[0] if need_lc else None
    return Ok(
      (
        RdnaInstruction(
          opcode=mnem_c,
          operands=[
            RdnaSpecialReg(name="vcc_lo"),
            _decode_src9(s0_c, lit_c, gen, is_float_op=("f32" in mnem_c)),
            RdnaVGPR(index=vs1_c),
          ],
        ),
        8 if need_lc else 4,
      )
    )

  if (w0 >> 31) == 0:
    op2 = (w0 >> 25) & 0x3F
    vdst2 = (w0 >> 17) & 0xFF
    vs1 = (w0 >> 9) & 0xFF
    s0_2 = w0 & 0x1FF
    rev2 = {
      code: nm for nm, code in VOP2_OPCODES[gen].items() if not (gen == "gfx12" and nm in ("v_min_f32", "v_max_f32"))
    }
    mnem2 = rev2.get(op2)
    if mnem2 is None:
      return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unknown VOP2 opcode {hex(op2)} on '{gfx_arch}'.")
    if s0_2 == 0xFA:
      return _decode_dpp_tail(mnem2, vdst2, vs1, data, offset, gfx_arch)
    need_l2 = s0_2 == 0xFF
    if need_l2 and offset + 8 > len(data):
      return _fault(gfx_arch, "decode_rdna", mnem2, "Truncated VOP2 32-bit literal.")
    lit2 = struct.unpack_from("<I", data, offset + 4)[0] if need_l2 else None
    s0_node = _decode_src9(s0_2, lit2, gen, is_float_op=("f32" in mnem2))
    vcc_lo = RdnaSpecialReg(name="vcc_lo")
    if mnem2 in ("v_add_co_ci_u32", "v_sub_co_ci_u32"):
      ops2: list[IsaNode] = [RdnaVGPR(index=vdst2), vcc_lo, s0_node, RdnaVGPR(index=vs1), vcc_lo]
    elif mnem2 == "v_cndmask_b32":
      ops2 = [RdnaVGPR(index=vdst2), s0_node, RdnaVGPR(index=vs1), vcc_lo]
    else:
      ops2 = [RdnaVGPR(index=vdst2), s0_node, RdnaVGPR(index=vs1)]
    return Ok((RdnaInstruction(opcode=mnem2, operands=ops2), 8 if need_l2 else 4))

  return _fault(gfx_arch, "decode_rdna", hex(w0), f"Unrecognized RDNA binary encoding prefix {hex(w0)}.")


def decode_rdna_instruction(
  data: bytes,
  *,
  offset: int = 0,
  gfx_arch: str = "gfx1100",
  pc: int = 0,
  addr_to_label: typing.Mapping[int, str] | None = None,
) -> Result[SwitcherooDomainError, tuple[RdnaNode, int]]:
  """Decode one 32-, 64-, or 96-bit RDNA machine instruction from `data[offset:]`.

  Args:
      data: Raw little-endian `.text` machine-code buffer.
      offset: Starting byte cursor inside `data`.
      gfx_arch: Target GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
      pc: Byte PC corresponding to `offset` (for reconstructing branch target labels).
      addr_to_label: Optional map from target byte PC to label name.

  Returns:
      `Ok((decoded_RdnaNode, consumed_byte_length))` or `Err(IsaBinaryCodecFault)`.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  if isinstance(prof_res, Err):
    return prof_res
  profile = prof_res.value
  gen = gfx_to_gen_key(profile.gfx_arch)

  if offset + 4 > len(data):
    return _fault(profile.gfx_arch, "decode_rdna", None, f"Truncated RDNA instruction word at offset {offset}.")
  w0: int = struct.unpack_from("<I", data, offset)[0]

  salu_dec = _decode_sopp_sopi_word(w0, data, offset, gen, profile.gfx_arch, pc, addr_to_label)
  if salu_dec is not None:
    return salu_dec

  multi_dec = _decode_multiword_mem_or_vop3(w0, data, offset, gen, profile.gfx_arch)
  if multi_dec is not None:
    return multi_dec

  return _decode_vop1_vop2_vopc(w0, data, offset, gen, profile.gfx_arch)


def decode_rdna_program(
  text_bytes: bytes,
  *,
  gfx_arch: str = "gfx1100",
) -> Result[SwitcherooDomainError, list[RdnaNode]]:
  """Disassemble `.text` machine bytes into an `RdnaNode` list with synthesized local branch labels.

  Args:
      text_bytes: Raw little-endian RDNA `.text` bytes.
      gfx_arch: Target GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).

  Returns:
      `Ok(list[RdnaNode])` containing reconstructed `RdnaLabel` and instruction nodes, or `Err`.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  if isinstance(prof_res, Err):
    return prof_res
  clean_arch = prof_res.value.gfx_arch

  addr_to_label: dict[int, str] = {}
  decoded_by_pc: list[tuple[int, RdnaNode, int | None]] = []
  cursor = 0
  while cursor < len(text_bytes):
    step_res = decode_rdna_instruction(text_bytes, offset=cursor, gfx_arch=clean_arch, pc=cursor)
    if isinstance(step_res, Err):
      return step_res
    inst_node, byte_len = step_res.value
    branch_target: int | None = None
    if (
      isinstance(inst_node, RdnaInstruction)
      and inst_node.opcode in SOPP_BRANCH_OPS
      and inst_node.operands
      and isinstance(inst_node.operands[0], RdnaImmediate)
    ):
      cand_pc = cursor + 4 + (int(inst_node.operands[0].value) << 2)
      if 0 <= cand_pc <= len(text_bytes):
        addr_to_label.setdefault(cand_pc, f"L_BB_{cand_pc:04x}")
        branch_target = cand_pc
    decoded_by_pc.append((cursor, inst_node, branch_target))
    cursor += byte_len

  decoded: list[RdnaNode] = []
  for inst_pc, node_item, target_pc in decoded_by_pc:
    lbl = addr_to_label.get(inst_pc)
    if lbl is not None:
      decoded.append(RdnaLabel(name=lbl))
    if target_pc is not None and isinstance(node_item, RdnaInstruction):
      decoded.append(
        RdnaInstruction(
          opcode=node_item.opcode,
          operands=[RdnaLabelRef(name=addr_to_label[target_pc])],
          modifiers=node_item.modifiers,
        )
      )
    else:
      decoded.append(node_item)

  tail_lbl = addr_to_label.get(len(text_bytes))
  if tail_lbl is not None:
    decoded.append(RdnaLabel(name=tail_lbl))
  return Ok(decoded)
