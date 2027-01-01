"""Silicon-Accurate Variable-Length (32 / 64 / 96-Bit) Binary Codec & `CheckedIso` for AMD RDNA.

Encodes and decodes little-endian AMD RDNA2 (`gfx1030`), RDNA3/3.5 (`gfx1100`, `gfx1150`),
and RDNA4 (`gfx1200`) machine code across all hardware instruction formats:

- 32-bit / 64-bit (+ `0xff` literal) `SOP1`, `SOP2`, `SOPK`, `SOPC`, `SOPP`, `VOP1`, `VOP2`, `VOPC`
- 64-bit `VOP_DPP` (`src0 = 0xfa` + DPP16 control word), `VOP3` / `VOP3SD` (`0xd4..0xd7`),
  `VOP3P` / `WMMA` (`0xcc`), `VOPD` (`0xc8..0xcb`), `SMEM` (`0xf4`), `DS` (`0xd8..0xdb`),
  and `GLOBAL` (`0xdc` on ``gfx1030..gfx1150``)
- 96-bit (12-byte) `VGLOBAL` (`0xee` on `gfx1200`)

Every bitfield layout is verified byte-for-byte against `llvm-mc --show-encoding` and
disassembles cleanly under `llvm-objdump -d --triple=amdgcn-amd-amdhsa --mcpu=<gfx>`.
"""

from __future__ import annotations

import re
import struct
import typing

from ml_switcheroo_compiler.contracts.iso import CheckedIso
from ml_switcheroo_compiler.core.errors import ArchiveCodecFault, CompilerDomainError
from ml_switcheroo_ir import CodecError, Err, Ok, Result

from ml_switcheroo.core.compiler.backends.rdna._decoder import _decode_src9 as _decode_src9
from ml_switcheroo.core.compiler.backends.rdna._decoder import _decode_sreg_node as _decode_sreg_node
from ml_switcheroo.core.compiler.backends.rdna._decoder import _unpack_waitcnt_mods as _unpack_waitcnt_mods
from ml_switcheroo.core.compiler.backends.rdna._decoder import decode_rdna_instruction as decode_rdna_instruction
from ml_switcheroo.core.compiler.backends.rdna._decoder import decode_rdna_program as decode_rdna_program
from ml_switcheroo.core.compiler.backends.rdna._encoder_tables import (
  DELAY_ALU_MOD_TO_IMM,
  DS_OPCODES,
  GLOBAL_OPCODES,
  INLINE_FLOAT_TO_CODE,
  MOD_TO_DPP_CTRL,
  SMEM_OPCODES,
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
  VOPD_OPCODES,
  RdnaGenKey,
  gfx_to_gen_key,
  m0_sreg_code,
  null_sreg_code,
)
from ml_switcheroo.core.compiler.backends.rdna.arch_profiles import (
  GfxArchProfileSpec,
  get_gfx_arch_profile,
  resolve_rdna_instruction_spec,
)
from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaModifier,
  RdnaNode,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

_WAIT_TOK_RE = re.compile(r"^(vmcnt|lgkmcnt|expcnt)\((\d+)\)$", re.IGNORECASE)
_OFFSET_MOD_RE = re.compile(r"^offset:(-?(?:0x[0-9a-fA-F]+|\d+))$", re.IGNORECASE)


def _fault(gfx_arch: str, stage: str, mnemonic: str | None, detail: str) -> Err[SwitcherooDomainError]:
  """Construct an `Err(IsaBinaryCodecFault)` for RDNA binary codec failures.

  Args:
      gfx_arch: Target GFX architecture identifier.
      stage: Codec pipeline stage (`'encode_rdna'` or `'decode_rdna'`).
      mnemonic: Instruction mnemonic or `None`.
      detail: Human-readable error detail.

  Returns:
      `Err(IsaBinaryCodecFault)`.
  """
  return Err(IsaBinaryCodecFault(dialect="rdna", sm_arch=gfx_arch, stage=stage, mnemonic=mnemonic, detail=detail))


def _encode_sreg_code(op: IsaNode, gen: RdnaGenKey) -> int | None:
  """Encode a scalar register or special register into an 8-bit `0x00..0x7f` code, or return `None`.

  Args:
      op: Candidate CST operand.
      gen: Target encoding generation key.

  Returns:
      8-bit scalar register code or `None`.
  """
  if isinstance(op, RdnaSGPR) and 0 <= op.index <= 105:
    return op.index
  if isinstance(op, (RdnaSpecialReg, RdnaModifier, RdnaLabelRef)):
    nm = op.name.lower()
    if nm in ("vcc_lo", "vcc"):
      return 0x6A
    if nm == "vcc_hi":
      return 0x6B
    if nm in ("null", "off"):
      return null_sreg_code(gen)
    if nm == "m0":
      return m0_sreg_code(gen)
    if nm in ("exec_lo", "exec"):
      return 0x7E
    if nm == "exec_hi":
      return 0x7F
  return None


def _pack_imm32_bits(imm: RdnaImmediate, *, prefer_float: bool) -> int:
  """Pack an `RdnaImmediate` into an unsigned 32-bit literal word (`0..0xffffffff`).

  Args:
      imm: Immediate CST node.
      prefer_float: Whether float representation is preferred when `imm.value` is `float`.

  Returns:
      32-bit unsigned literal word.
  """
  if isinstance(imm.value, float) or (prefer_float and not imm.is_hex and not isinstance(imm.value, int)):
    packed = struct.pack("<f", float(imm.value))
    val_u32: int = struct.unpack("<I", packed)[0]
    return val_u32
  return int(imm.value) & 0xFFFFFFFF


def _encode_src9(
  op: IsaNode,
  gen: RdnaGenKey,
  *,
  is_float_op: bool,
  allow_vgpr: bool = True,
) -> tuple[int, int | None] | None:
  """Encode a 9-bit RDNA source operand (`0..255` scalar/inline/literal, `256..511` VGPR).

  Args:
      op: CST operand node.
      gen: Encoding generation key.
      is_float_op: Whether floating-point inline constants (`0.5`, `1.0`, `-1.0`, `2.0`, `4.0`) apply.
      allow_vgpr: Whether VGPR codes (`256..511`) are permitted (`False` for SALU).

  Returns:
      Pair `(code9, optional_32bit_literal)` or `None` on invalid operand.
  """
  if allow_vgpr and isinstance(op, RdnaVGPR) and 0 <= op.index <= 255:
    return (256 + op.index, None)
  s_code = _encode_sreg_code(op, gen)
  if s_code is not None:
    return (s_code, None)
  if isinstance(op, RdnaImmediate):
    if isinstance(op.value, float):
      if op.value == 0.0:
        return (0x80, None)
      f_code = INLINE_FLOAT_TO_CODE.get(op.value)
      if f_code is not None:
        return (f_code, None)
      return (0xFF, _pack_imm32_bits(op, prefer_float=True))
    ival = int(op.value)
    if not op.is_hex and is_float_op and ival != 0 and float(ival) in INLINE_FLOAT_TO_CODE:
      return (INLINE_FLOAT_TO_CODE[float(ival)], None)
    if 0 <= ival <= 64:
      return (0x80 + ival, None)
    if -16 <= ival <= -1:
      return (0xC0 + (-ival), None)
    return (0xFF, _pack_imm32_bits(op, prefer_float=False))
  return None


def _pack_waitcnt_simm16(inst: RdnaInstruction, gen: RdnaGenKey) -> int:
  """Pack `s_waitcnt` modifiers (`vmcnt(v)`, `lgkmcnt(l)`, `expcnt(e)`) into generation-exact `simm16`.

  Args:
      inst: `s_waitcnt` `RdnaInstruction`.
      gen: `'gfx10'` (`gfx1030`) or `'gfx11'` (`gfx1100`/`gfx1150`).

  Returns:
      16-bit unsigned `simm16` field.
  """
  tokens = [m.name.strip() for m in inst.modifiers] + [o.to_text().strip() for o in inst.operands]
  if not tokens:
    return 0x0070 if gen == "gfx10" else 0x0007

  vm = 0x3F
  lgkm = 0x3F
  exp = 0x7
  for tok in tokens:
    m = _WAIT_TOK_RE.match(tok)
    if m is not None:
      kind = m.group(1).lower()
      val = int(m.group(2))
      if kind == "vmcnt":
        vm = max(0, min(0x3F, val))
      elif kind == "lgkmcnt":
        lgkm = max(0, min(0x3F, val))
      else:
        exp = max(0, min(0x7, val))

  if gen == "gfx10":
    return (vm & 0xF) | ((exp & 0x7) << 4) | ((lgkm & 0x3F) << 8) | (((vm >> 4) & 0x3) << 14)
  return (exp & 0x7) | ((lgkm & 0x3F) << 4) | ((vm & 0x3F) << 10)


def _extract_offset_mod(inst: RdnaInstruction) -> int:
  """Extract integer `offset:<N>` from `inst.modifiers` (default `0`).

  Args:
      inst: RDNA instruction CST node.

  Returns:
      Signed byte offset integer.
  """
  for mod in inst.modifiers:
    m = _OFFSET_MOD_RE.match(mod.name.strip())
    if m is not None:
      raw = m.group(1)
      return int(raw, 16) if raw.lower().startswith(("-0x", "0x")) else int(raw)
  return 0


def _encode_sopp_inst(
  inst: RdnaInstruction,
  base: str,
  gen: RdnaGenKey,
  gfx_arch: str,
  pc: int,
  labels: typing.Mapping[str, int] | None,
) -> Result[SwitcherooDomainError, bytes]:
  """Encode a 32-bit `SOPP` control-flow, barrier, or waitcnt instruction.

  Args:
      inst: RDNA instruction CST node.
      base: Normalized lowercase base mnemonic.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.
      pc: Byte offset of `inst` in `.text`.
      labels: Optional label-to-byte-offset map for PC-relative branches.

  Returns:
      `Ok(4-byte SOPP word)` or `Err(IsaBinaryCodecFault)`.
  """
  ops = inst.operands
  op_id = SOPP_OPCODES[gen][base]
  simm16 = 0
  if base == "s_waitcnt":
    simm16 = _pack_waitcnt_simm16(inst, gen)
  elif base == "s_delay_alu":
    tok = inst.modifiers[0].name.strip() if inst.modifiers else (ops[0].to_text().strip() if ops else "")
    simm16 = DELAY_ALU_MOD_TO_IMM.get(tok, 0x0001)
  elif base in SOPP_BRANCH_OPS and ops:
    op0 = ops[0]
    if isinstance(op0, RdnaImmediate):
      simm16 = int(op0.value) & 0xFFFF
    elif isinstance(op0, (RdnaLabelRef, RdnaLabel)):
      if labels is None or op0.name not in labels:
        return _fault(gfx_arch, "encode_rdna", inst.opcode, f"Unresolved branch target label '{op0.name}'.")
      simm16 = ((labels[op0.name] - (pc + 4)) >> 2) & 0xFFFF
  elif ops and isinstance(ops[0], RdnaImmediate):
    simm16 = int(ops[0].value) & 0xFFFF
  return Ok(struct.pack("<I", 0xBF800000 | ((op_id & 0x7F) << 16) | (simm16 & 0xFFFF)))


def _encode_sop1_inst(
  inst: RdnaInstruction,
  base: str,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, bytes]:
  """Encode a 32-bit/64-bit `SOP1` instruction word.

  Args:
      inst: RDNA instruction CST node.
      base: Normalized lowercase SOP1 mnemonic.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok(bytes)` or `Err(IsaBinaryCodecFault)`.
  """
  ops = inst.operands
  op_id1 = SOP1_OPCODES[gen][base]
  if base == "s_barrier_signal" and len(ops) == 1:
    s0_sig = _encode_src9(ops[0], gen, is_float_op=False, allow_vgpr=False)
    if s0_sig is None:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid s_barrier_signal operand.")
    w1 = 0xBE800000 | (op_id1 << 8) | (s0_sig[0] & 0xFF)
    return Ok(struct.pack("<I", w1) + (struct.pack("<I", s0_sig[1]) if s0_sig[1] is not None else b""))
  if len(ops) != 2:
    return _fault(gfx_arch, "encode_rdna", inst.opcode, "SOP1 expects 2 operands.")
  sdst = _encode_sreg_code(ops[0], gen)
  s0 = _encode_src9(ops[1], gen, is_float_op=False, allow_vgpr=False)
  if sdst is None or s0 is None:
    return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid SOP1 scalar operand.")
  w_sop1 = 0xBE800000 | ((sdst & 0x7F) << 16) | (op_id1 << 8) | (s0[0] & 0xFF)
  return Ok(struct.pack("<I", w_sop1) + (struct.pack("<I", s0[1]) if s0[1] is not None else b""))


def _encode_salu_or_sopp(
  inst: RdnaInstruction,
  base: str,
  gen: RdnaGenKey,
  gfx_arch: str,
  pc: int,
  labels: typing.Mapping[str, int] | None,
) -> Result[SwitcherooDomainError, bytes] | None:
  """Encode `SOP1`, `SOP2`, `SOPC`, `SOPK`, or `SOPP` instructions if `base` belongs to SALU/SOPP.

  Args:
      inst: RDNA instruction CST node.
      base: Normalized lowercase base mnemonic.
      gen: Generation key (`'gfx10'`, `'gfx11'`, `'gfx12'`).
      gfx_arch: Canonical GFX target name.
      pc: Byte offset of `inst` in `.text`.
      labels: Optional label-to-byte-offset map for PC-relative branches.

  Returns:
      `Ok(bytes)`, `Err(IsaBinaryCodecFault)`, or `None` if `base` is not a scalar instruction.
  """
  if base in SOPP_OPCODES[gen]:
    return _encode_sopp_inst(inst, base, gen, gfx_arch, pc, labels)
  if base in SOP1_OPCODES[gen]:
    return _encode_sop1_inst(inst, base, gen, gfx_arch)

  ops = inst.operands

  if base in SOP2_OPCODES[gen]:
    if len(ops) != 3:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "SOP2 expects 3 operands.")
    sdst2 = _encode_sreg_code(ops[0], gen)
    sa = _encode_src9(ops[1], gen, is_float_op=False, allow_vgpr=False)
    sb = _encode_src9(ops[2], gen, is_float_op=False, allow_vgpr=False)
    if sdst2 is None or sa is None or sb is None or (sa[1] is not None and sb[1] is not None):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid SOP2 operands or dual 32-bit literals.")
    lit = sa[1] if sa[1] is not None else sb[1]
    w_sop2 = (
      0x80000000 | (SOP2_OPCODES[gen][base] << 23) | ((sdst2 & 0x7F) << 16) | ((sb[0] & 0xFF) << 8) | (sa[0] & 0xFF)
    )
    return Ok(struct.pack("<I", w_sop2) + (struct.pack("<I", lit) if lit is not None else b""))

  if base in SOPC_OPCODES:
    if len(ops) != 2:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "SOPC expects 2 operands.")
    ca = _encode_src9(ops[0], gen, is_float_op=False, allow_vgpr=False)
    cb = _encode_src9(ops[1], gen, is_float_op=False, allow_vgpr=False)
    if ca is None or cb is None or (ca[1] is not None and cb[1] is not None):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid SOPC operands.")
    lit_c = ca[1] if ca[1] is not None else cb[1]
    w_sopc = 0xBF000000 | (SOPC_OPCODES[base] << 16) | ((cb[0] & 0xFF) << 8) | (ca[0] & 0xFF)
    return Ok(struct.pack("<I", w_sopc) + (struct.pack("<I", lit_c) if lit_c is not None else b""))

  if base in SOPK_OPCODES[gen]:
    if len(ops) != 2 or not isinstance(ops[1], RdnaImmediate):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "SOPK expects (sdst, simm16).")
    sdst_k = _encode_sreg_code(ops[0], gen)
    if sdst_k is None:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid SOPK destination register.")
    w_sopk = 0xB0000000 | (SOPK_OPCODES[gen][base] << 23) | ((sdst_k & 0x7F) << 16) | (int(ops[1].value) & 0xFFFF)
    return Ok(struct.pack("<I", w_sopk))

  return None


def _encode_memory_inst(
  inst: RdnaInstruction,
  base: str,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, bytes] | None:
  """Encode `SMEM`, `DS`, 64-bit `GLOBAL` (`gfx10`/`gfx11`), or 96-bit `VGLOBAL` (`gfx12`).

  Args:
      inst: RDNA instruction CST node.
      base: Normalized lowercase base mnemonic.
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok(bytes)`, `Err(IsaBinaryCodecFault)`, or `None` if `base` is not a memory instruction.
  """
  ops = inst.operands
  ioff = _extract_offset_mod(inst)

  if base in SMEM_OPCODES:
    if len(ops) != 3 or not isinstance(ops[0], RdnaSGPR) or not isinstance(ops[1], RdnaSGPR):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "SMEM expects (sdata, sbase, imm_or_soff).")
    sm_op, _ = SMEM_OPCODES[base]
    off_val = int(ops[2].value) if isinstance(ops[2], RdnaImmediate) else ioff
    op_shift = 13 if gen == "gfx12" else 18
    w0 = 0xF4000000 | ((sm_op & 0xFF) << op_shift) | ((ops[0].index & 0x7F) << 6) | ((ops[1].index >> 1) & 0x3F)
    w1 = (null_sreg_code(gen) << 25) | (off_val & 0x1FFFFF)
    return Ok(struct.pack("<II", w0, w1))

  if base in DS_OPCODES:
    ds_op, _, is_load = DS_OPCODES[base]
    if len(ops) != 2 or not isinstance(ops[0], RdnaVGPR) or not isinstance(ops[1], RdnaVGPR):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "DS expects two VGPR operands.")
    w0_ds = 0xD8000000 | ((ds_op & 0xFF) << 18) | (ioff & 0xFFFF)
    w1_ds = (
      ((ops[1].index & 0xFF) | ((ops[0].index & 0xFF) << 24))
      if is_load
      else ((ops[0].index & 0xFF) | ((ops[1].index & 0xFF) << 8))
    )
    return Ok(struct.pack("<II", w0_ds, w1_ds))

  if base in GLOBAL_OPCODES[gen]:
    gl_op, _, is_load = GLOBAL_OPCODES[gen][base]
    if len(ops) != 3:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "GLOBAL expects 3 operands.")
    raw_addr = ops[1] if is_load else ops[0]
    if isinstance(raw_addr, RdnaMemory) and isinstance(raw_addr.base, RdnaVGPR):
      vaddr_reg = raw_addr.base
    elif isinstance(raw_addr, RdnaVGPR):
      vaddr_reg = raw_addr
    else:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "GLOBAL vaddr must be VGPR.")
    val_reg = ops[0] if is_load else ops[1]
    if not isinstance(val_reg, RdnaVGPR):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "GLOBAL data/dst must be VGPR.")
    saddr_code = _encode_sreg_code(ops[2], gen)
    if saddr_code is None:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "GLOBAL saddr must be SGPR pair or off.")

    if gen == "gfx12":
      # RDNA4 96-bit (12-byte) VGLOBAL encoding: [w0, w1, w2]
      vw0 = 0xEE000000 | ((gl_op & 0xFF) << 14) | (saddr_code & 0x7F)
      vw1 = (val_reg.index & 0xFF) if is_load else ((val_reg.index & 0xFF) << 23)
      vw2 = (vaddr_reg.index & 0xFF) | ((ioff & 0xFFFFFF) << 8)
      return Ok(struct.pack("<III", vw0, vw1, vw2))

    if gen == "gfx10":
      gw0 = 0xDC008000 | ((gl_op & 0x7F) << 18) | (ioff & 0x1FFF)
    else:
      gw0 = 0xDC020000 | ((gl_op & 0x7F) << 18) | (ioff & 0x1FFF)
    vdst = val_reg.index if is_load else 0
    vdata = 0 if is_load else val_reg.index
    gw1 = (vaddr_reg.index & 0xFF) | ((vdata & 0xFF) << 8) | ((saddr_code & 0x7F) << 16) | ((vdst & 0xFF) << 24)
    return Ok(struct.pack("<II", gw0, gw1))

  return None


def _has_vop3_modifiers(inst: RdnaInstruction) -> bool:
  """Check whether `inst` carries VOP3 source (`-`, `|...|`) or output (`clamp`, `omod:*`) modifiers.

  Args:
      inst: RDNA instruction CST node.

  Returns:
      `True` if 64-bit VOP3 promotion is required.
  """
  for op in inst.operands:
    if isinstance(op, (RdnaVGPR, RdnaSGPR, RdnaSpecialReg)) and (op.negated or op.absolute):
      return True
  return any(m.name.lower() == "clamp" or m.name.lower().startswith("omod:") for m in inst.modifiers)


def _encode_vop3_generic(
  inst: RdnaInstruction,
  op10: int,
  gen: RdnaGenKey,
  gfx_arch: str,
  *,
  sdst_override: int | None = None,
  src_ops: typing.Sequence[IsaNode] | None = None,
  vdst_code: int | None = None,
) -> Result[SwitcherooDomainError, bytes]:
  """Encode a 64-bit `VOP3` / `VOP3SD` instruction word pair.

  Args:
      inst: RDNA instruction CST node.
      op10: 10-bit VOP3 opcode (`0x000..0x3ff`).
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.
      sdst_override: Optional 7-bit scalar carry destination (`0x6a` for `v_add_co_u32`).
      src_ops: Optional explicit source operands (defaults to `inst.operands[1:]`).
      vdst_code: Optional explicit 8-bit `vdst` field.

  Returns:
      `Ok(8-byte VOP3 word)` or `Err(IsaBinaryCodecFault)`.
  """
  is_flt = "f32" in inst.opcode.lower() or "f16" in inst.opcode.lower()
  if vdst_code is None:
    if not inst.operands:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "Missing VOP3 destination.")
    op0 = inst.operands[0]
    if isinstance(op0, RdnaVGPR):
      vdst_code = op0.index
    else:
      sc0 = _encode_sreg_code(op0, gen)
      if sc0 is None:
        return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid VOP3 destination.")
      vdst_code = sc0

  sources = list(src_ops) if src_ops is not None else list(inst.operands[1:])
  enc_srcs: list[int] = [0x80, 0x80, 0x80]
  neg_mask = 0
  abs_mask = 0
  for idx, s_op in enumerate(sources[:3]):
    if isinstance(s_op, (RdnaVGPR, RdnaSGPR, RdnaSpecialReg)):
      if s_op.negated:
        neg_mask |= 1 << idx
      if s_op.absolute:
        abs_mask |= 1 << idx
    s_enc = _encode_src9(s_op, gen, is_float_op=is_flt, allow_vgpr=True)
    if s_enc is None or s_enc[1] is not None:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, f"Invalid or non-inline VOP3 source {idx}.")
    enc_srcs[idx] = s_enc[0]

  clmp = 1 if any(m.name.lower() == "clamp" for m in inst.modifiers) else 0
  sdst_or_abs = sdst_override if sdst_override is not None else abs_mask
  w0 = 0xD4000000 | ((op10 & 0x3FF) << 16) | (clmp << 15) | ((sdst_or_abs & 0x7F) << 8) | (vdst_code & 0xFF)
  w1 = (enc_srcs[0] & 0x1FF) | ((enc_srcs[1] & 0x1FF) << 9) | ((enc_srcs[2] & 0x1FF) << 18) | ((neg_mask & 0x7) << 29)
  return Ok(struct.pack("<II", w0, w1))


def _encode_dpp_inst(
  inst: RdnaInstruction,
  base: str,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, bytes]:
  """Encode a 64-bit `VOP_DPP` instruction (`src0 = 0xfa` + 32-bit DPP16 control word).

  Args:
      inst: DPP `RdnaInstruction`.
      base: Base mnemonic (`'v_add_f32_dpp'`, `'v_max_f32_dpp'`, `'v_mov_b32_dpp'`, etc.).
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok(8-byte DPP machine word)` or `Err(IsaBinaryCodecFault)`.
  """
  stem = base[:-4] if base.endswith("_dpp") else base
  ops = inst.operands
  dpp_ctrl = 0x111
  bound_ctrl = 1
  row_mask = 0xF
  bank_mask = 0xF
  for mod in inst.modifiers:
    tok = mod.name.strip().lower()
    if tok in MOD_TO_DPP_CTRL:
      dpp_ctrl = MOD_TO_DPP_CTRL[tok]
    elif tok.startswith("row_mask:"):
      row_mask = int(tok.split(":", 1)[1], 0) & 0xF
    elif tok.startswith("bank_mask:"):
      bank_mask = int(tok.split(":", 1)[1], 0) & 0xF
    elif tok.startswith("bound_ctrl:"):
      bound_ctrl = 1 if int(tok.split(":", 1)[1], 0) else 0

  if stem in VOP1_OPCODES:
    if len(ops) != 2 or not isinstance(ops[0], RdnaVGPR) or not isinstance(ops[1], RdnaVGPR):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "VOP1_DPP expects 2 VGPRs.")
    w0 = 0x7E0000FA | ((ops[0].index & 0xFF) << 17) | ((VOP1_OPCODES[stem] & 0xFF) << 9)
    src0_idx = ops[1].index
  elif stem in VOP2_OPCODES[gen]:
    if (
      len(ops) != 3
      or not isinstance(ops[0], RdnaVGPR)
      or not isinstance(ops[1], RdnaVGPR)
      or not isinstance(ops[2], RdnaVGPR)
    ):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "VOP2_DPP expects 3 VGPRs.")
    w0 = ((VOP2_OPCODES[gen][stem] & 0x3F) << 25) | ((ops[0].index & 0xFF) << 17) | ((ops[2].index & 0xFF) << 9) | 0xFA
    src0_idx = ops[1].index
  else:
    return _fault(gfx_arch, "encode_rdna", inst.opcode, f"Unsupported DPP mnemonic '{inst.opcode}'.")

  w1 = (
    (src0_idx & 0xFF)
    | ((dpp_ctrl & 0x1FF) << 8)
    | ((bound_ctrl & 0x1) << 19)
    | ((bank_mask & 0xF) << 24)
    | ((row_mask & 0xF) << 28)
  )
  return Ok(struct.pack("<II", w0, w1))


def _encode_vop1_or_vop2(
  inst: RdnaInstruction,
  base: str,
  sfx: str | None,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, bytes] | None:
  """Encode 32-bit/64-bit `VOP1` or `VOP2` instructions (with automatic VOP3 promotion when needed).

  Args:
      inst: RDNA instruction CST node.
      base: Normalized lowercase base mnemonic.
      sfx: Explicit suffix (`'_e32'`, `'_e64'`, or `None`).
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok(bytes)`, `Err(IsaBinaryCodecFault)`, or `None` if not VOP1/VOP2.
  """
  ops = inst.operands
  is_flt = "f32" in base or "f16" in base

  if base in VOP1_OPCODES:
    if len(ops) != 2:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "VOP1 expects 2 operands.")
    if sfx == "_e64" or _has_vop3_modifiers(inst):
      return _encode_vop3_generic(inst, 0x180 + VOP1_OPCODES[base], gen, gfx_arch)
    dst_idx = (
      _encode_sreg_code(ops[0], gen)
      if base == "v_readfirstlane_b32"
      else (ops[0].index if isinstance(ops[0], RdnaVGPR) else None)
    )
    s0_v1 = _encode_src9(ops[1], gen, is_float_op=is_flt, allow_vgpr=True)
    if dst_idx is None or s0_v1 is None:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid VOP1 operands.")
    w_v1 = 0x7E000000 | ((dst_idx & 0xFF) << 17) | ((VOP1_OPCODES[base] & 0xFF) << 9) | (s0_v1[0] & 0x1FF)
    return Ok(struct.pack("<I", w_v1) + (struct.pack("<I", s0_v1[1]) if s0_v1[1] is not None else b""))

  if base in VOP2_OPCODES[gen]:
    if sfx == "_e64" or _has_vop3_modifiers(inst):
      return _encode_vop3_generic(inst, 0x100 + VOP2_OPCODES[gen][base], gen, gfx_arch)
    if base in ("v_add_co_ci_u32", "v_sub_co_ci_u32"):
      if len(ops) != 5 or not isinstance(ops[0], RdnaVGPR) or not isinstance(ops[3], RdnaVGPR):
        return _fault(gfx_arch, "encode_rdna", inst.opcode, f"{base} expects (vdst, vcc_lo, src0, vsrc1, vcc_lo).")
      s0_ci = _encode_src9(ops[2], gen, is_float_op=False, allow_vgpr=True)
      if s0_ci is None:
        return _fault(gfx_arch, "encode_rdna", inst.opcode, f"Invalid src0 on {base}.")
      w_ci = (
        ((VOP2_OPCODES[gen][base] & 0x3F) << 25)
        | ((ops[0].index & 0xFF) << 17)
        | ((ops[3].index & 0xFF) << 9)
        | (s0_ci[0] & 0x1FF)
      )
      return Ok(struct.pack("<I", w_ci) + (struct.pack("<I", s0_ci[1]) if s0_ci[1] is not None else b""))
    if len(ops) < 3 or not isinstance(ops[0], RdnaVGPR) or not isinstance(ops[2], RdnaVGPR):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, f"VOP2 '{inst.opcode}' requires VGPR dst and vsrc1.")
    s0_v2 = _encode_src9(ops[1], gen, is_float_op=is_flt, allow_vgpr=True)
    if s0_v2 is None:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, f"Invalid src0 on '{inst.opcode}'.")
    w_v2 = (
      ((VOP2_OPCODES[gen][base] & 0x3F) << 25)
      | ((ops[0].index & 0xFF) << 17)
      | ((ops[2].index & 0xFF) << 9)
      | (s0_v2[0] & 0x1FF)
    )
    return Ok(struct.pack("<I", w_v2) + (struct.pack("<I", s0_v2[1]) if s0_v2[1] is not None else b""))

  return None


def _encode_valu_inst(
  inst: RdnaInstruction,
  base: str,
  sfx: str | None,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, bytes] | None:
  """Encode `VOP1`, `VOP2`, `VOPC`, `VOP_DPP`, `VOP3`, or `VOP3P` (`WMMA`) vector instructions.

  Args:
      inst: RDNA instruction CST node.
      base: Normalized lowercase base mnemonic.
      sfx: Explicit suffix (`'_e32'`, `'_e64'`, `'_dpp'`, or `None`).
      gen: Encoding generation key.
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok(bytes)`, `Err(IsaBinaryCodecFault)`, or `None` if unrecognized.
  """
  ops = inst.operands
  is_flt = "f32" in base or "f16" in base

  if sfx == "_dpp" or base.endswith("_dpp"):
    return _encode_dpp_inst(inst, base, gen, gfx_arch)

  if base in VOP3P_WMMA_OPCODES:
    if len(ops) != 4 or not all(isinstance(o, RdnaVGPR) for o in ops):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "WMMA expects 4 VGPR slice operands.")
    v_ops = [o for o in ops if isinstance(o, RdnaVGPR)]
    w0 = 0xCC004000 | ((VOP3P_WMMA_OPCODES[base] & 0x7F) << 16) | (v_ops[0].index & 0xFF)
    w1 = (
      ((256 + v_ops[1].index) & 0x1FF)
      | (((256 + v_ops[2].index) & 0x1FF) << 9)
      | (((256 + v_ops[3].index) & 0x1FF) << 18)
      | (0x3 << 27)
    )
    return Ok(struct.pack("<II", w0, w1))

  if base in VOP3_OPCODES[gen]:
    if base in ("v_add_co_u32", "v_sub_co_u32"):
      if len(ops) != 4:
        return _fault(gfx_arch, "encode_rdna", inst.opcode, f"{base} expects 4 operands.")
      sdst_c = _encode_sreg_code(ops[1], gen)
      if sdst_c is None:
        return _fault(gfx_arch, "encode_rdna", inst.opcode, f"Invalid carry destination on {base}.")
      return _encode_vop3_generic(inst, VOP3_OPCODES[gen][base], gen, gfx_arch, sdst_override=sdst_c, src_ops=ops[2:])
    return _encode_vop3_generic(inst, VOP3_OPCODES[gen][base], gen, gfx_arch)

  if base in VOPC_OPCODES[gen]:
    if len(ops) < 2:
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "VOPC expects 2 or 3 operands.")
    src_pair = list(ops) if len(ops) == 2 else list(ops[1:])
    dst_c = 0x6A if len(ops) == 2 else (_encode_sreg_code(ops[0], gen) or 0x6A)
    if sfx == "_e64" or dst_c != 0x6A or not isinstance(src_pair[1], RdnaVGPR) or _has_vop3_modifiers(inst):
      return _encode_vop3_generic(inst, VOPC_OPCODES[gen][base], gen, gfx_arch, vdst_code=dst_c, src_ops=src_pair)
    s0_c = _encode_src9(src_pair[0], gen, is_float_op=is_flt, allow_vgpr=True)
    if s0_c is None or not isinstance(src_pair[1], RdnaVGPR):
      return _fault(gfx_arch, "encode_rdna", inst.opcode, "Invalid VOPC operands.")
    w_vc = 0x7C000000 | ((VOPC_OPCODES[gen][base] & 0xFF) << 17) | ((src_pair[1].index & 0xFF) << 9) | (s0_c[0] & 0x1FF)
    return Ok(struct.pack("<I", w_vc) + (struct.pack("<I", s0_c[1]) if s0_c[1] is not None else b""))

  return _encode_vop1_or_vop2(inst, base, sfx, gen, gfx_arch)


def _encode_vopd_dual(
  dual: RdnaDualInstruction,
  gen: RdnaGenKey,
  gfx_arch: str,
) -> Result[SwitcherooDomainError, bytes]:
  """Encode a 64-bit (or 96-bit with literal) GFX11/GFX12 `RdnaDualInstruction` VOPD word.

  Args:
      dual: Dual-issue `RdnaDualInstruction` CST node (`op_x :: op_y`).
      gen: Encoding generation key (`'gfx11'` or `'gfx12'`).
      gfx_arch: Canonical GFX target name.

  Returns:
      `Ok(8- or 12-byte VOPD machine word)` or `Err(IsaBinaryCodecFault)`.
  """
  if gen == "gfx10":
    return _fault(gfx_arch, "encode_rdna", "VOPD", "VOPD dual-issue encoding is unsupported on gfx1030.")
  mx = dual.op_x.opcode.strip().lower()
  my = dual.op_y.opcode.strip().lower()
  opx = VOPD_OPCODES.get(mx)
  opy = VOPD_OPCODES.get(my)
  if opx is None or opy is None:
    return _fault(gfx_arch, "encode_rdna", f"{mx}::{my}", f"Unsupported VOPD opcode pair '{mx} :: {my}'.")

  ox = dual.op_x.operands
  oy = dual.op_y.operands
  if not ox or not oy or not isinstance(ox[0], RdnaVGPR) or not isinstance(oy[0], RdnaVGPR):
    return _fault(gfx_arch, "encode_rdna", f"{mx}::{my}", "VOPD destinations must be single VGPRs.")
  if (ox[0].index % 2) == (oy[0].index % 2):
    return _fault(gfx_arch, "encode_rdna", f"{mx}::{my}", "VOPD destinations must have opposite even/odd parity.")

  s0x = _encode_src9(ox[1], gen, is_float_op=True, allow_vgpr=True) if len(ox) > 1 else None
  s0y = _encode_src9(oy[1], gen, is_float_op=True, allow_vgpr=True) if len(oy) > 1 else None
  if s0x is None or s0y is None:
    return _fault(gfx_arch, "encode_rdna", f"{mx}::{my}", "Invalid VOPD src0 operand.")
  if s0x[1] is not None and s0y[1] is not None and s0x[1] != s0y[1]:
    return _fault(gfx_arch, "encode_rdna", f"{mx}::{my}", "VOPD supports at most one 32-bit literal value.")

  vs1x = 0 if mx == "v_dual_mov_b32" else (ox[2].index if (len(ox) > 2 and isinstance(ox[2], RdnaVGPR)) else -1)
  vs1y = 0 if my == "v_dual_mov_b32" else (oy[2].index if (len(oy) > 2 and isinstance(oy[2], RdnaVGPR)) else -1)
  if vs1x < 0 or vs1y < 0:
    return _fault(gfx_arch, "encode_rdna", f"{mx}::{my}", "VOPD vsrc1 must be a VGPR.")

  w0 = 0xC8000000 | ((opx & 0xF) << 22) | ((opy & 0x1F) << 17) | ((vs1x & 0xFF) << 9) | (s0x[0] & 0x1FF)
  w1 = ((ox[0].index & 0xFF) << 24) | (((oy[0].index >> 1) & 0x7F) << 17) | ((vs1y & 0xFF) << 9) | (s0y[0] & 0x1FF)
  lit = s0x[1] if s0x[1] is not None else s0y[1]
  return Ok(struct.pack("<II", w0, w1) + (struct.pack("<I", lit) if lit is not None else b""))


def encode_rdna_instruction(
  inst: RdnaNode,
  *,
  gfx_arch: str = "gfx1100",
  pc: int = 0,
  labels: typing.Mapping[str, int] | None = None,
) -> Result[SwitcherooDomainError, bytes]:
  """Encode a single `RdnaInstruction` or `RdnaDualInstruction` into little-endian machine bytes.

  Args:
      inst: RDNA instruction or dual-instruction CST node.
      gfx_arch: Target GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).
      pc: Byte offset of `inst` inside `.text` (used for PC-relative `SOPP` branches).
      labels: Optional mapping from label name to byte offset in `.text`.

  Returns:
      `Ok(4-, 8-, or 12-byte machine word)` or `Err(IsaBinaryCodecFault)`.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  if isinstance(prof_res, Err):
    return prof_res
  profile: GfxArchProfileSpec = prof_res.value
  gen = gfx_to_gen_key(profile.gfx_arch)

  if isinstance(inst, RdnaDualInstruction):
    return _encode_vopd_dual(inst, gen, profile.gfx_arch)
  if not isinstance(inst, RdnaInstruction):
    return _fault(profile.gfx_arch, "encode_rdna", None, f"Cannot binary-encode non-instruction {type(inst).__name__}.")

  spec, base, sfx = resolve_rdna_instruction_spec(inst.opcode)
  if spec is None or profile.gfx_arch not in spec.valid_archs:
    return _fault(
      profile.gfx_arch,
      "encode_rdna",
      inst.opcode,
      f"Instruction '{inst.opcode}' is unrecognized or illegal on '{profile.gfx_arch}'.",
    )

  salu_res = _encode_salu_or_sopp(inst, base, gen, profile.gfx_arch, pc, labels)
  if salu_res is not None:
    return salu_res

  mem_res = _encode_memory_inst(inst, base, gen, profile.gfx_arch)
  if mem_res is not None:
    return mem_res

  valu_res = _encode_valu_inst(inst, base, sfx, gen, profile.gfx_arch)
  if valu_res is not None:
    return valu_res

  return _fault(profile.gfx_arch, "encode_rdna", inst.opcode, f"No binary encoder entry for '{inst.opcode}'.")


def encode_rdna_program(
  nodes: typing.Sequence[RdnaNode],
  *,
  gfx_arch: str = "gfx1100",
) -> Result[SwitcherooDomainError, bytes]:
  """Assemble a full `RdnaNode` program into `.text` bytes with 2-pass PC-relative dword branch resolution.

  Args:
      nodes: Sequence of `RdnaNode` statements (labels, instructions, dual instructions, trivia).
      gfx_arch: Target GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).

  Returns:
      `Ok(encoded_text_bytes)` or `Err(SwitcherooDomainError)`.
  """
  prof_res = get_gfx_arch_profile(gfx_arch)
  if isinstance(prof_res, Err):
    return prof_res
  clean_arch = prof_res.value.gfx_arch

  # Pass 1: measure exact byte offset of every label and pre-encode non-branch instructions
  labels: dict[str, int] = {}
  pc = 0
  staged: list[tuple[RdnaNode, int, bytes | None]] = []
  for node in nodes:
    if isinstance(node, RdnaLabel):
      labels[node.name] = pc
    elif isinstance(node, RdnaInstruction) and resolve_rdna_instruction_spec(node.opcode)[1] in SOPP_BRANCH_OPS:
      staged.append((node, pc, None))
      pc += 4
    elif isinstance(node, (RdnaInstruction, RdnaDualInstruction)):
      enc1_res = encode_rdna_instruction(node, gfx_arch=clean_arch, pc=pc, labels=None)
      if isinstance(enc1_res, Err):
        return enc1_res
      staged.append((node, pc, enc1_res.value))
      pc += len(enc1_res.value)

  # Pass 2: resolve PC-relative dword branch offsets against complete label map
  out = bytearray()
  for inst_node, inst_pc, pre_bytes in staged:
    if pre_bytes is not None:
      out.extend(pre_bytes)
      continue
    enc_res = encode_rdna_instruction(inst_node, gfx_arch=clean_arch, pc=inst_pc, labels=labels)
    if isinstance(enc_res, Err):
      return enc_res
    out.extend(enc_res.value)
  return Ok(bytes(out))


def _domain_err_to_compiler_fault(err: SwitcherooDomainError, direction: str) -> CompilerDomainError:
  """Project `SwitcherooDomainError` into `ArchiveCodecFault` at the `CheckedIso` boundary.

  Args:
      err: Source domain error (`IsaBinaryCodecFault`).
      direction: Codec direction (`'encode'` or `'decode'`).

  Returns:
      `ArchiveCodecFault` wrapping `CodecError`.
  """
  detail = err.detail if isinstance(err, IsaBinaryCodecFault) else str(err)
  return ArchiveCodecFault(
    codec_error=CodecError(
      path=("rdna_binary", direction),
      expected="valid RDNA instruction word",
      actual_description=direction,
      message=detail,
    )
  )


def build_rdna_instruction_iso(
  gfx_arch: str = "gfx1100",
) -> CheckedIso[RdnaNode, bytes]:
  """Construct a `CheckedIso[RdnaNode, bytes]` witness for single-instruction RDNA binary round-trips.

  Args:
      gfx_arch: Target GFX architecture (`'gfx1030'`, `'gfx1100'`, `'gfx1150'`, `'gfx1200'`).

  Returns:
      `CheckedIso[RdnaNode, bytes]` isomorphism witness.
  """

  def _to_bytes(node: RdnaNode) -> Result[CompilerDomainError, bytes]:
    """Encode an `RdnaNode` instruction into machine bytes.

    Args:
        node: Source `RdnaNode`.

    Returns:
        `Ok(bytes)` or `Err(ArchiveCodecFault)`.
    """
    res = encode_rdna_instruction(node, gfx_arch=gfx_arch)
    if isinstance(res, Err):
      return Err(_domain_err_to_compiler_fault(res.error, "encode"))
    return Ok(res.value)

  def _from_bytes(raw: bytes) -> Result[CompilerDomainError, RdnaNode]:
    """Decode machine bytes back into an `RdnaNode` instruction, rejecting trailing garbage.

    Args:
        raw: Encoded RDNA instruction bytes.

    Returns:
        `Ok(RdnaNode)` or `Err(ArchiveCodecFault)`.
    """
    res = decode_rdna_instruction(raw, offset=0, gfx_arch=gfx_arch)
    if isinstance(res, Err):
      return Err(_domain_err_to_compiler_fault(res.error, "decode"))
    node, consumed = res.value
    if consumed != len(raw):
      return Err(
        ArchiveCodecFault(
          codec_error=CodecError(
            path=("rdna_binary", "decode"),
            expected=f"{consumed} bytes",
            actual_description=f"{len(raw)} bytes",
            message=f"Trailing {len(raw) - consumed} byte(s) after RDNA instruction.",
          )
        )
      )
    return Ok(node)

  return CheckedIso(to_target=_to_bytes, from_target=_from_bytes)
