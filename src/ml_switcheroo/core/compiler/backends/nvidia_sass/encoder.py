"""Pure-Python 128-Bit (16-Byte) NVIDIA SASS Binary Instruction Encoder & Decoder (`sm_80` - `sm_100`).

Encodes and decodes 128-bit SM80/SM89/SM90/SM100 SASS machine words `(word_lo: u64, word_hi: u64)`
with exact bitfield layout:

- `word_hi[63:41]` (bits `[127:105]`, 23 bits): Hardware Warp-Scheduler Control Word
  (`stall_count` `[44:41]`, `yield_flag` `[45]`, `write_barrier` `[48:46]`, `read_barrier` `[51:49]`,
  `wait_barrier_mask` `[57:52]`, `reuse_mask` `[61:58]`, `sm_gen_tag` `[63:62]`).
- `word_lo[11:0]` (12 bits): Primary hardware opcode ID (`SASS_OPCODE_IDS`).
- `word_lo[15:12]` + `word_hi[40]` (5 bits): Instruction predicate guard (`@P0`, `@!P1`, `@!UP0`).
- `word_lo[27:16]` (12 bits): Modifier chain index (`0..4095`).
- `word_lo[30:28]` (3 bits): Operand arity (`0..6`).
- `word_lo[31]` (1 bit): Encoding form selector (`0` = 6x12-bit Multi-Operand Form, `1` = 32-bit Immediate/Offset Form).
- Remaining 72 payload bits (`word_lo[63:32]` + `word_hi[39:0]`): Operand descriptors + 32-bit IEEE-754/int32/PC-rel immediate.
"""

from __future__ import annotations

import struct
import typing

from ml_switcheroo_compiler.contracts.iso import CheckedIso
from ml_switcheroo_compiler.core.errors import ArchiveCodecFault, CompilerDomainError
from ml_switcheroo_ir import CodecError, Err, Ok, Result

from ml_switcheroo.core.compiler.backends.nvidia_sass._encoder_tables import (
  _MASK_32,
  _MASK_64,
  ID_TO_SPECIAL_REG,
  INST_BYTE_WIDTH,
  SASS_ID_TO_OPCODE,
  SASS_OPCODE_IDS,
  SEED_MODIFIER_CHAINS,
  SPECIAL_REG_IDS,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass._encoder_tables import (
  FIXED_REG_9_MAP as _FIXED_REG_9_MAP,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass._encoder_tables import (
  PREFIXED_REG_9_BANKS as _PREFIXED_REG_9_BANKS,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass._encoder_tables import (
  SM_GEN_TAGS as _SM_GEN_TAGS,
)
from ml_switcheroo.core.compiler.backends.nvidia_sass.arch_profiles import (
  CANONICAL_SASS_SPECS,
  get_sm_arch_profile,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassControlCode,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassNode,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.errors import IsaBinaryCodecFault, SwitcherooDomainError

# Canonical pre-seeded modifier chains + deterministic dynamic registry (0 = no modifiers)
_MOD_CHAIN_TO_ID: dict[str, int] = {"": 0}
_ID_TO_MOD_CHAIN: dict[int, str] = {0: ""}

for _seed in SEED_MODIFIER_CHAINS:
  _nxt_id = len(_MOD_CHAIN_TO_ID)
  _MOD_CHAIN_TO_ID[_seed] = _nxt_id
  _ID_TO_MOD_CHAIN[_nxt_id] = _seed


def _intern_modifier_chain(mod_suffix: str) -> Result[IsaBinaryCodecFault, int]:
  """Resolve or assign a 12-bit modifier-chain ID (`0..4095`) for `mod_suffix`.

  Args:
      mod_suffix: Uppercase dot-prefixed modifier chain (e.g. `'.E.SYS'` or `''`).

  Returns:
      `Ok(mod_id)` or `Err(IsaBinaryCodecFault)` if table capacity (`4096`) is exceeded.
  """
  existing = _MOD_CHAIN_TO_ID.get(mod_suffix)
  if existing is not None:
    return Ok(existing)
  if len(_MOD_CHAIN_TO_ID) >= 4096:
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", mod_suffix, "Modifier table overflow (>4095)."))
  new_id = len(_MOD_CHAIN_TO_ID)
  _MOD_CHAIN_TO_ID[mod_suffix] = new_id
  _ID_TO_MOD_CHAIN[new_id] = mod_suffix
  return Ok(new_id)


def _pack_control_23(ctrl: NvidiaSassControlCode | None, sm_arch: str) -> int:
  """Pack `NvidiaSassControlCode` and `sm_arch` into the 23-bit control field `[127:105]`.

  Args:
      ctrl: Optional `NvidiaSassControlCode` (defaults to `stall=1`).
      sm_arch: Normalized SM architecture string.

  Returns:
      23-bit unsigned control word integer.
  """
  cc = ctrl if ctrl is not None else NvidiaSassControlCode(stall_count=1)
  stall = max(0, min(15, cc.stall_count))
  y_bit = 1 if cc.yield_flag else 0
  w_bar = cc.write_barrier if (cc.write_barrier is not None and 0 <= cc.write_barrier <= 5) else 7
  r_bar = cc.read_barrier if (cc.read_barrier is not None and 0 <= cc.read_barrier <= 5) else 7
  wait_m = cc.wait_barrier_mask & 0x3F
  reuse_m = cc.reuse_mask & 0xF
  sm_tag = _SM_GEN_TAGS.get(sm_arch, 0) & 0x3
  return stall | (y_bit << 4) | (w_bar << 5) | (r_bar << 8) | (wait_m << 11) | (reuse_m << 17) | (sm_tag << 21)


def _unpack_control_23(ctrl_23: int) -> NvidiaSassControlCode:
  """Unpack the 23-bit control field `[127:105]` into `NvidiaSassControlCode`.

  Args:
      ctrl_23: 23-bit unsigned control integer.

  Returns:
      Reconstructed `NvidiaSassControlCode`.
  """
  stall = ctrl_23 & 0xF
  y_flag = bool((ctrl_23 >> 4) & 0x1)
  w_raw = (ctrl_23 >> 5) & 0x7
  r_raw = (ctrl_23 >> 8) & 0x7
  wait_m = (ctrl_23 >> 11) & 0x3F
  reuse_m = (ctrl_23 >> 17) & 0xF
  return NvidiaSassControlCode(
    stall_count=stall,
    yield_flag=y_flag,
    write_barrier=w_raw if w_raw <= 5 else None,
    read_barrier=r_raw if r_raw <= 5 else None,
    wait_barrier_mask=wait_m,
  ).model_copy(update={"reuse_mask": reuse_m})


def _pack_guard_5(pred: NvidiaSassPredicate | None) -> Result[IsaBinaryCodecFault, int]:
  """Encode an optional guard predicate (`@P0..@P6`, `@PT`, `@!UP0..@!UP6`, `@UPT`) into 5 bits.

  Args:
      pred: Optional guard `NvidiaSassPredicate`.

  Returns:
      `Ok(5-bit integer)` where `0x07` denotes unguarded, or `Err(IsaBinaryCodecFault)`.
  """
  if pred is None:
    return Ok(0x07)
  up_name = pred.name.upper()
  neg_bit = 0x08 if pred.negated else 0x00
  if up_name == "PT":
    return Ok(0x17 | neg_bit)
  if up_name == "UPT":
    return Ok(0x1F if pred.negated else 0x17)
  if up_name.startswith("UP") and up_name[2:].isdigit():
    idx = int(up_name[2:])
    if 0 <= idx <= 6:
      return Ok(0x10 | neg_bit | idx)
  if up_name.startswith("P") and up_name[1:].isdigit():
    idx = int(up_name[1:])
    if 0 <= idx <= 6:
      return Ok(neg_bit | idx)
  return Err(
    IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", pred.name, f"Invalid guard predicate '{pred.name}'.")
  )


def _unpack_guard_5(guard_5: int) -> NvidiaSassPredicate | None:
  """Decode a 5-bit guard predicate field back into `NvidiaSassPredicate | None`.

  Args:
      guard_5: 5-bit guard integer.

  Returns:
      `NvidiaSassPredicate(is_guard=True)` or `None` when unguarded (`0x07`).
  """
  if guard_5 == 0x07:
    return None
  idx = guard_5 & 0x7
  neg = bool((guard_5 >> 3) & 0x1)
  ext = bool((guard_5 >> 4) & 0x1)
  if idx == 7:
    return NvidiaSassPredicate(name="PT", negated=neg, is_guard=True)
  prefix = "UP" if ext else "P"
  return NvidiaSassPredicate(name=f"{prefix}{idx}", negated=neg, is_guard=True)


def _encode_reg_9(reg: NvidiaSassRegister) -> Result[IsaBinaryCodecFault, int]:
  """Encode a register (`R0..R254/RZ`, `UR0..UR62/URZ`, `SR_*`, `B0..15`, `TMEM0..7`) into 9 bits.

  Args:
      reg: `NvidiaSassRegister` operand.

  Returns:
      `Ok(9-bit code)` or `Err(IsaBinaryCodecFault)`.
  """
  nm = reg.name.upper()
  fixed = _FIXED_REG_9_MAP.get(nm)
  if fixed is not None:
    return Ok(fixed)
  if nm in SPECIAL_REG_IDS:
    return Ok(320 + SPECIAL_REG_IDS[nm])
  for prefix, base_code, max_idx in _PREFIXED_REG_9_BANKS:
    if nm.startswith(prefix) and nm[len(prefix) :].isdigit():
      idx = int(nm[len(prefix) :])
      if 0 <= idx <= max_idx:
        return Ok(base_code + idx)
      break
  return Err(
    IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", reg.name, f"Unencodable SASS register '{reg.name}'.")
  )


def _decode_reg_9(code9: int) -> NvidiaSassRegister:
  """Decode a 9-bit register code back into an `NvidiaSassRegister`.

  Args:
      code9: 9-bit unsigned register identifier.

  Returns:
      Reconstructed `NvidiaSassRegister`.
  """
  if code9 == 255:
    return NvidiaSassRegister(name="RZ")
  if code9 == 424:
    return NvidiaSassRegister(name="RZS")
  if 0 <= code9 <= 254:
    return NvidiaSassRegister(name=f"R{code9}")
  if code9 == 319:
    return NvidiaSassRegister(name="URZ")
  if 256 <= code9 <= 318:
    return NvidiaSassRegister(name=f"UR{code9 - 256}")
  if 320 <= code9 <= 383:
    return NvidiaSassRegister(name=ID_TO_SPECIAL_REG.get(code9 - 320, "SR_TID.X"))
  if 384 <= code9 <= 399:
    return NvidiaSassRegister(name=f"B{code9 - 384}")
  if 400 <= code9 <= 407:
    return NvidiaSassRegister(name=f"TMEM{code9 - 400}")
  if code9 == 408:
    return NvidiaSassRegister(name="PT")
  if code9 == 409:
    return NvidiaSassRegister(name="UPT")
  if 410 <= code9 <= 416:
    return NvidiaSassRegister(name=f"P{code9 - 410}")
  return NvidiaSassRegister(name=f"UP{max(0, min(6, code9 - 417))}")


def _encode_pred_5(op: IsaNode) -> Result[IsaBinaryCodecFault, int]:
  """Encode a predicate operand (`P0..P6`, `PT`, `!PT`, `UP0..UP6`, `UPT`) into 5 bits.

  Args:
      op: Predicate, label-ref (`P0`), or register (`PT`) CST operand.

  Returns:
      `Ok(5-bit predicate code)` or `Err(IsaBinaryCodecFault)`.
  """
  neg = False
  name = ""
  if isinstance(op, NvidiaSassPredicate):
    neg = op.negated
    name = op.name.upper()
  elif isinstance(op, (NvidiaSassRegister, NvidiaSassLabel)):
    name = op.name.upper()
  else:
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, f"Expected predicate, got '{op}'."))

  n_bit = 0x08 if neg else 0x00
  if name == "PT":
    return Ok(n_bit | 0x07)
  if name == "UPT":
    return Ok(0x10 | n_bit | 0x07)
  if name.startswith("UP") and name[2:].isdigit() and 0 <= int(name[2:]) <= 6:
    return Ok(0x10 | n_bit | int(name[2:]))
  if name.startswith("P") and name[1:].isdigit() and 0 <= int(name[1:]) <= 6:
    return Ok(n_bit | int(name[1:]))
  return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", name, f"Invalid predicate operand '{name}'."))


def _decode_pred_5(code5: int) -> NvidiaSassPredicate:
  """Decode a 5-bit predicate operand code into `NvidiaSassPredicate(is_guard=False)`.

  Args:
      code5: 5-bit unsigned predicate descriptor.

  Returns:
      Decoded `NvidiaSassPredicate`.
  """
  idx = code5 & 0x7
  neg = bool((code5 >> 3) & 0x1)
  is_u = bool((code5 >> 4) & 0x1)
  if idx == 7:
    return NvidiaSassPredicate(name="UPT" if is_u else "PT", negated=neg, is_guard=False)
  return NvidiaSassPredicate(name=f"{'UP' if is_u else 'P'}{idx}", negated=neg, is_guard=False)


def _pack_imm32(val: int | float, *, is_float: bool) -> int:
  """Pack an integer or IEEE-754 float32 literal into an unsigned 32-bit integer.

  Args:
      val: Numeric immediate value.
      is_float: Whether `val` is a floating-point literal.

  Returns:
      32-bit unsigned integer bit pattern.
  """
  if is_float:
    packed: int = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return packed
  return int(val) & _MASK_32


def _unpack_imm32(bits32: int, *, is_float: bool, is_signed: bool = True) -> int | float:
  """Unpack a 32-bit unsigned integer bit pattern into `float` or `int`.

  Args:
      bits32: 32-bit unsigned integer payload.
      is_float: Whether to interpret `bits32` as IEEE-754 binary32 float.
      is_signed: Whether integer decoding should sign-extend bit 31.

  Returns:
      Decoded `float` or `int` value (`round(..., 6)` for float32 text fidelity).
  """
  if is_float:
    raw_f: float = struct.unpack("<f", struct.pack("<I", bits32 & _MASK_32))[0]
    return round(raw_f, 6)
  u32 = bits32 & _MASK_32
  if is_signed and (u32 & 0x80000000):
    return u32 - 0x100000000
  return u32


def _encode_slot_12_mem(op: NvidiaSassMemory) -> Result[IsaBinaryCodecFault, int]:
  """Encode a zero-offset register memory operand `[R]` / `[R.64]` / `[UR]` into a 12-bit Form-0 slot.

  Args:
      op: Memory CST operand.

  Returns:
      `Ok(12-bit slot)` or `Err(IsaBinaryCodecFault)`.
  """
  if op.offset not in (None, 0) or op.index_reg is not None or not isinstance(op.base, NvidiaSassRegister):
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "Memory offset requires Form-1."))
  r9_res = _encode_reg_9(op.base)
  if isinstance(r9_res, Err):
    return r9_res
  r9 = r9_res.value
  if op.base.mode_suffix == ".64" and r9 <= 254 and r9 % 2 == 0:
    return Ok((3 << 9) | (1 << 8) | r9)
  if not op.base.mode_suffix and r9 <= 255:
    return Ok((3 << 9) | r9)
  if not op.base.mode_suffix and 256 <= r9 <= 319:
    return Ok((1 << 9) | (1 << 8) | (r9 - 256))
  if not op.base.mode_suffix:
    return Ok((6 << 9) | r9)
  return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "Complex memory base."))


def _encode_slot_12(op: IsaNode) -> Result[IsaBinaryCodecFault, int]:
  """Encode a Form-0 (no 32-bit immediate) operand into a 12-bit descriptor.

  Args:
      op: Operand CST node.

  Returns:
      `Ok(12-bit integer)` if `op` fits in Form-0, else `Err(IsaBinaryCodecFault)`.
  """
  if isinstance(op, NvidiaSassRegister):
    if op.mode_suffix != "":
      return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", op.name, "Requires Form-1."))
    r9_res = _encode_reg_9(op)
    if isinstance(r9_res, Err):
      return r9_res
    r9 = r9_res.value
    if not op.negated and not op.absolute:
      return Ok(r9)
    if r9 <= 255 and op.absolute:
      return Ok((2 << 9) | ((1 if op.negated else 0) << 8) | r9)
    if r9 <= 255 and op.negated:
      return Ok((1 << 9) | r9)
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", op.name, "Modified non-GPR."))

  if isinstance(op, NvidiaSassMemory):
    return _encode_slot_12_mem(op)

  if isinstance(op, NvidiaSassPredicate):
    p5_res = _encode_pred_5(op)
    return Ok((4 << 9) | p5_res.value) if isinstance(p5_res, Ok) else p5_res

  if isinstance(op, NvidiaSassLabelRef):
    p5_try = _encode_pred_5(op)
    if isinstance(p5_try, Ok):
      return Ok((4 << 9) | p5_try.value)
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", op.name, "Branch label requires Form-1."))

  if (
    isinstance(op, NvidiaSassImmediate)
    and isinstance(op.value, int)
    and not isinstance(op.value, bool)
    and 0 <= op.value <= 255
  ):
    return Ok((5 << 9) | ((1 if op.is_hex else 0) << 8) | op.value)

  return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "Operand requires 32-bit Form-1."))


def _decode_slot_12(slot12: int, *, reuse: bool = False) -> NvidiaSassNode:
  """Decode a 12-bit Form-0 operand descriptor back into a SASS CST operand node.

  Args:
      slot12: 12-bit unsigned slot value.
      reuse: Whether `.reuse` flag is set for this source operand slot.

  Returns:
      Reconstructed `NvidiaSassNode` operand.
  """
  tag = (slot12 >> 9) & 0x7
  payload = slot12 & 0x1FF
  if tag == 0:
    return _decode_reg_9(payload).model_copy(update={"reuse": reuse})
  if tag == 1:
    if payload & 0x100:
      ur_reg = _decode_reg_9(256 + (payload & 0x3F))
      return NvidiaSassMemory(base=ur_reg, offset=None)
    return _decode_reg_9(payload & 0xFF).model_copy(update={"negated": True, "reuse": reuse})
  if tag == 2:
    neg = bool(payload & 0x100)
    return _decode_reg_9(payload & 0xFF).model_copy(update={"negated": neg, "absolute": True, "reuse": reuse})
  if tag == 3:
    is_64 = bool(payload & 0x100)
    base_reg = _decode_reg_9(payload & 0xFF).model_copy(update={"mode_suffix": ".64" if is_64 else ""})
    return NvidiaSassMemory(base=base_reg, offset=None)
  if tag == 4:
    return _decode_pred_5(payload & 0x1F)
  if tag == 6:
    return NvidiaSassMemory(base=_decode_reg_9(payload), offset=None)
  is_hex = bool(payload & 0x100)
  return NvidiaSassImmediate(value=payload & 0xFF, is_hex=is_hex)


def _encode_form1_payload(
  inst: NvidiaSassInstruction,
  pc: int,
  labels: typing.Mapping[str, int],
) -> Result[IsaBinaryCodecFault, tuple[int, int]]:
  """Encode a Form-1 (32-bit immediate / constant-bank / memory-offset / branch) 72-bit payload.

  Subform selector in `hi40[39:38]` (`2 bits`):

  - `0` (`<= 4` operands, general 32-bit immediate / cbank / memory offset / branch):
    `hi40[37:36]` = `imm_slot_idx` (`0..3`), `hi40[35:32]` = `imm_kind` (`0..15`),
    and 3 non-imm slots x 10 bits in `hi40[29:0]`.
  - `1` (`5..6` operands: `ISETP`/`FSETP`/`USETP`/`IADD3` 5-op with `imm32`/`cbank`, or `LOP3.LUT` 6-op):
    Packs predicate/imm8 slots + 2-3 register slots + `imm32`.

  Args:
      inst: Target `NvidiaSassInstruction`.
      pc: Byte offset of `inst` in `.text.<kernel>`.
      labels: Mapping from label name to byte PC offset.

  Returns:
      `Ok((imm32_u32, hi40_u40))` or `Err(IsaBinaryCodecFault)`.
  """
  ops = list(inst.operands)
  if len(ops) <= 4:
    return _encode_form1_up_to_4(ops, pc, labels)
  return _encode_form1_5_or_6(inst.opcode, ops)


def _classify_imm32_memory(op: NvidiaSassMemory) -> Result[IsaBinaryCodecFault, tuple[int, int, int] | None]:
  """Classify a Constant Bank or non-zero-offset memory operand into `(imm_kind, extra_10, imm32)`.

  Args:
      op: Memory CST operand.

  Returns:
      `Ok((imm_kind, extra_10, imm32))`, `Ok(None)` if zero-offset register memory, or `Err`.
  """
  if isinstance(op.base, str) and op.base.startswith(("c[", "cx[")):
    b_hex = op.base.split("[", 1)[1].rstrip("]")
    bank = int(b_hex, 16) & 0x1F
    off_val = op.offset if op.offset is not None else 0
    if op.index_reg is not None:
      r9_res = _encode_reg_9(op.index_reg)
      if isinstance(r9_res, Err):
        return r9_res
      if r9_res.value <= 255 and bank <= 3:
        return Ok((5, ((bank & 0x3) << 8) | r9_res.value, _pack_imm32(off_val, is_float=False)))
      return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "Unsupported indexed cbank."))
    extra_cb = bank | ((1 if op.negated else 0) << 5) | ((1 if op.absolute else 0) << 6)
    if op.offset is not None:
      extra_cb |= 1 << 7
    return Ok((4, extra_cb, _pack_imm32(off_val, is_float=False)))

  if not isinstance(op.base, NvidiaSassRegister) or (op.index_reg is None and op.offset in (None, 0)):
    return Ok(None)

  r9_res = _encode_reg_9(op.base)
  if isinstance(r9_res, Err):
    return r9_res
  off_val = op.offset if op.offset is not None else 0
  if op.index_reg is None:
    is_64 = 1 if op.base.mode_suffix == ".64" else 0
    return Ok((6, (is_64 << 9) | r9_res.value, _pack_imm32(off_val, is_float=False)))

  idx9_res = _encode_reg_9(op.index_reg)
  if isinstance(idx9_res, Err):
    return idx9_res
  if r9_res.value <= 30 and r9_res.value % 2 == 0 and 256 <= idx9_res.value <= 318:
    return Ok((7, ((idx9_res.value - 256) << 4) | (r9_res.value >> 1), _pack_imm32(off_val, is_float=False)))
  return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "Composite memory reg out of range."))


def _classify_imm32_operand(
  op: IsaNode,
  pc: int,
  labels: typing.Mapping[str, int],
) -> Result[IsaBinaryCodecFault, tuple[int, int, int] | None]:
  """Check if `op` requires the 32-bit `imm32` slot, returning `(imm_kind_4, extra_10, imm32)` or `None`.

  Args:
      op: Candidate operand CST node.
      pc: Current instruction byte PC.
      labels: Label-to-byte-PC symbol map.

  Returns:
      `Ok((imm_kind, extra_10, imm32))` if `op` uses `imm32`, `Ok(None)` if inlineable, or `Err`.
  """
  if isinstance(op, NvidiaSassImmediate):
    if isinstance(op.value, float):
      return Ok((2, 0, _pack_imm32(op.value, is_float=True)))
    if op.value < 0 or op.value > 255 or op.is_hex:
      return Ok((1, 1 if op.is_hex else 0, _pack_imm32(op.value, is_float=False)))
    return Ok(None)

  if isinstance(op, NvidiaSassLabelRef):
    if isinstance(_encode_pred_5(op), Ok):
      return Ok(None)
    if op.name not in labels:
      return Err(
        IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", op.name, f"Undefined branch label '{op.name}'.")
      )
    rel_bytes = labels[op.name] - (pc + INST_BYTE_WIDTH)
    extra = (1 if op.wrapped else 0) | (2 if op.name.startswith(".") else 0)
    return Ok((3, extra, _pack_imm32(rel_bytes, is_float=False)))

  if isinstance(op, NvidiaSassMemory):
    return _classify_imm32_memory(op)
  return Ok(None)


def _encode_slot_10(op: IsaNode) -> Result[IsaBinaryCodecFault, int]:
  """Encode a non-`imm32` operand in Form-1A into 10 bits (`0..1023`).

  - `0..511`: `_encode_reg_9` plain register
  - `512..767`: Negated GPR (`-R0..-RZ`)
  - `768..895`: Absolute GPR (`|R0|..|R127|`)
  - `896..927`: Predicate operand (`_encode_pred_5`)
  - `928..991`: Memory `[R0.64]..[R62.64]` (`even idx >> 1`, bit 5 = `is_plain_32bit_R0..R31`)
  - `992..1023`: Small integer immediate `0..31`

  Args:
      op: Non-`imm32` operand CST node.

  Returns:
      `Ok(10-bit integer)` or `Err(IsaBinaryCodecFault)`.
  """
  if isinstance(op, NvidiaSassRegister):
    r9_res = _encode_reg_9(op)
    if isinstance(r9_res, Err):
      return r9_res
    r9 = r9_res.value
    if not op.negated and not op.absolute:
      return Ok(r9)
    if op.negated and not op.absolute and r9 <= 255:
      return Ok(512 + r9)
    if op.absolute and not op.negated and r9 <= 127:
      return Ok(768 + r9)
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", op.name, "Register modifier exceeds 10-bit."))

  if isinstance(op, (NvidiaSassPredicate, NvidiaSassLabelRef)):
    p5_res = _encode_pred_5(op)
    if isinstance(p5_res, Err):
      return p5_res
    return Ok(896 + p5_res.value)

  if isinstance(op, NvidiaSassMemory) and isinstance(op.base, NvidiaSassRegister) and op.offset in (None, 0):
    r9_res = _encode_reg_9(op.base)
    if isinstance(r9_res, Err):
      return r9_res
    r9 = r9_res.value
    if op.base.mode_suffix == ".64" and r9 <= 62 and r9 % 2 == 0:
      return Ok(928 + (r9 >> 1))
    if not op.base.mode_suffix and r9 <= 31:
      return Ok(960 + r9)
    if not op.base.mode_suffix and 256 <= r9 <= 287:
      return Ok(800 + (r9 - 256))

  if isinstance(op, NvidiaSassImmediate) and isinstance(op.value, int) and 0 <= op.value <= 31:
    return Ok(992 + op.value)

  return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, f"Operand '{op}' exceeds 10-bit slot."))


def _decode_slot_10(slot10: int, *, reuse: bool = False) -> NvidiaSassNode:
  """Decode a 10-bit Form-1A operand descriptor back into a SASS CST operand.

  Args:
      slot10: 10-bit unsigned slot descriptor.
      reuse: Whether `.reuse` is set on this operand slot.

  Returns:
      Reconstructed `NvidiaSassNode`.
  """
  if slot10 <= 511:
    return _decode_reg_9(slot10).model_copy(update={"reuse": reuse})
  if slot10 <= 767:
    return _decode_reg_9(slot10 - 512).model_copy(update={"negated": True, "reuse": reuse})
  if 800 <= slot10 <= 831:
    return NvidiaSassMemory(base=_decode_reg_9(256 + (slot10 - 800)), offset=None)
  if slot10 <= 895:
    return _decode_reg_9(slot10 - 768).model_copy(update={"absolute": True, "reuse": reuse})
  if slot10 <= 927:
    return _decode_pred_5(slot10 - 896)
  if slot10 <= 959:
    r_idx = (slot10 - 928) << 1
    return NvidiaSassMemory(base=NvidiaSassRegister(name=f"R{r_idx}", mode_suffix=".64"), offset=None)
  if slot10 <= 991:
    return NvidiaSassMemory(base=NvidiaSassRegister(name=f"R{slot10 - 960}"), offset=None)
  return NvidiaSassImmediate(value=slot10 - 992, is_hex=False)


def _pack_form1_three_regs(
  other_ops: list[IsaNode],
  imm_pos: int,
  imm_kind: int,
  extra_10: int,
  imm32: int,
) -> Result[IsaBinaryCodecFault, tuple[int, int]]:
  """Pack Subform 1 (4-operand instruction with 3 plain register slots + 1 `imm32`/cbank slot).

  Args:
      other_ops: Three non-immediate operands.
      imm_pos: Operand index (`0..3`) of the `imm32` operand.
      imm_kind: Immediate kind code (`1..4`).
      extra_10: Auxiliary immediate flags.
      imm32: Packed 32-bit immediate integer.

  Returns:
      `Ok((imm32, hi40))` or `Err(IsaBinaryCodecFault)`.
  """
  if imm_kind in (5, 6, 7) or ((extra_10 & ~0x3F) != 0 and imm_kind != 4):
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "4-op Form-1 requires register operands."))
  regs9: list[int] = []
  for o_item in other_ops:
    if not isinstance(o_item, NvidiaSassRegister) or o_item.negated or o_item.absolute:
      return Err(
        IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "4-op Form-1 non-imm slots must be regs.")
      )
    r9_res = _encode_reg_9(o_item)
    if isinstance(r9_res, Err):
      return r9_res
    regs9.append(r9_res.value)

  extra_6 = (extra_10 & 0x7F) & 0x3F
  hi40 = (
    (1 << 38)
    | ((imm_pos & 0x3) << 36)
    | ((imm_kind & 0x7) << 33)
    | (extra_6 << 27)
    | (regs9[2] << 18)
    | (regs9[1] << 9)
    | regs9[0]
  )
  return Ok((imm32, hi40))


def _encode_form1_up_to_4(
  ops: list[IsaNode],
  pc: int,
  labels: typing.Mapping[str, int],
) -> Result[IsaBinaryCodecFault, tuple[int, int]]:
  """Encode Form-1 Subform 0/1 (`<= 4` operands with at most one `imm32`/offset/cbank/branch operand).

  Args:
      ops: Operand list (`len <= 4`).
      pc: Instruction byte PC.
      labels: Label byte PC table.

  Returns:
      `Ok((imm32, hi40))` or `Err(IsaBinaryCodecFault)`.
  """
  imm_pos = -1
  imm_kind = 0
  extra_10 = 0
  imm32 = 0

  for idx, op in enumerate(ops):
    cls_res = _classify_imm32_operand(op, pc, labels)
    if isinstance(cls_res, Err):
      return cls_res
    if cls_res.value is not None:
      if imm_pos != -1:
        return Err(
          IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "At most 1 32-bit immediate/cbank per SASS op.")
        )
      imm_pos = idx
      imm_kind, extra_10, imm32 = cls_res.value

  if imm_pos == -1:
    for idx in range(len(ops) - 1, -1, -1):
      cand = ops[idx]
      if isinstance(cand, NvidiaSassImmediate):
        imm_pos = idx
        imm_kind = 2 if isinstance(cand.value, float) else 1
        extra_10 = 1 if cand.is_hex else 0
        imm32 = _pack_imm32(cand.value, is_float=isinstance(cand.value, float))
        break

  if imm_pos == -1 or not (1 <= imm_kind <= 7):
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", None, "No Form-1 immediate operand found."))

  other_ops = [op for i, op in enumerate(ops) if i != imm_pos]
  if len(other_ops) <= 2:
    slots10: list[int] = []
    for o_item in other_ops:
      s_res = _encode_slot_10(o_item)
      if isinstance(s_res, Err):
        return s_res
      slots10.append(s_res.value)
    s0 = slots10[0] if len(slots10) > 0 else 0
    s1 = slots10[1] if len(slots10) > 1 else 0
    hi40 = ((imm_pos & 0x3) << 36) | ((imm_kind & 0x7) << 33) | ((extra_10 & 0x3FF) << 20) | (s1 << 10) | s0
    return Ok((imm32, hi40))

  return _pack_form1_three_regs(other_ops, imm_pos, imm_kind, extra_10, imm32)


def _encode_form1_setp(opcode: str, ops: list[IsaNode]) -> Result[IsaBinaryCodecFault, tuple[int, int]]:
  """Encode 5-operand `ISETP`/`FSETP`/`USETP` with 32-bit immediate or Constant Bank `srcB`.

  Args:
      opcode: Instruction opcode string.
      ops: 5-element operand list `[Pd0, Pd1, Ra, srcB, Ps]`.

  Returns:
      `Ok((imm32, hi40))` or `Err(IsaBinaryCodecFault)`.
  """
  p0_res = _encode_pred_5(ops[0])
  p1_res = _encode_pred_5(ops[1])
  ps_res = _encode_pred_5(ops[4])
  if isinstance(p0_res, Err):
    return p0_res
  if isinstance(p1_res, Err):
    return p1_res
  if isinstance(ps_res, Err):
    return ps_res
  if not isinstance(ops[2], NvidiaSassRegister):
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, "SETP op2 must be register."))
  ra_res = _encode_reg_9(ops[2])
  if isinstance(ra_res, Err):
    return ra_res
  cls_b = _classify_imm32_operand(ops[3], 0, {})
  if isinstance(cls_b, Err):
    return cls_b
  if cls_b.value is not None:
    ikind, extra, imm32 = cls_b.value
  elif isinstance(ops[3], NvidiaSassImmediate):
    ikind = 2 if isinstance(ops[3].value, float) else 1
    extra = 1 if ops[3].is_hex else 0
    imm32 = _pack_imm32(ops[3].value, is_float=isinstance(ops[3].value, float))
  else:
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, "Unsupported SETP op3."))
  hi40 = (
    (2 << 38)
    | ((ikind & 0x7) << 34)
    | ((extra & 0x3F) << 28)
    | (ps_res.value << 19)
    | (ra_res.value << 10)
    | (p1_res.value << 5)
    | p0_res.value
  )
  return Ok((imm32, hi40))


def _encode_form1_iadd3_5(opcode: str, ops: list[IsaNode]) -> Result[IsaBinaryCodecFault, tuple[int, int]]:
  """Encode 5-operand carry-producing `IADD3 Rd, Pd, Ra, imm32, Rc`.

  Args:
      opcode: Instruction opcode string.
      ops: 5-element operand list `[Rd, Pd, Ra, imm32, Rc]`.

  Returns:
      `Ok((imm32, hi40))` or `Err(IsaBinaryCodecFault)`.
  """
  if not (
    isinstance(ops[0], NvidiaSassRegister)
    and isinstance(ops[2], NvidiaSassRegister)
    and isinstance(ops[4], NvidiaSassRegister)
  ):
    return Err(
      IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, "5-op IADD3 expects Rd, Pd, Ra, imm, Rc.")
    )
  rd_r = _encode_reg_9(ops[0])
  pd_r = _encode_pred_5(ops[1])
  ra_r = _encode_reg_9(ops[2])
  rc_r = _encode_reg_9(ops[4])
  if isinstance(rd_r, Err):
    return rd_r
  if isinstance(ra_r, Err):
    return ra_r
  if isinstance(rc_r, Err):
    return rc_r
  if isinstance(pd_r, Err):
    return pd_r
  if not isinstance(ops[3], NvidiaSassImmediate) or isinstance(ops[3].value, float):
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, "5-op IADD3 op3 must be int immediate."))
  imm32 = _pack_imm32(ops[3].value, is_float=False)
  hex_b = 1 if ops[3].is_hex else 0
  hi40 = (2 << 38) | (1 << 37) | (hex_b << 36) | (pd_r.value << 27) | (rc_r.value << 18) | (ra_r.value << 9) | rd_r.value
  return Ok((imm32, hi40))


def _encode_form1_lop3(opcode: str, ops: list[IsaNode]) -> Result[IsaBinaryCodecFault, tuple[int, int]]:
  """Encode 6-operand `LOP3.LUT Rd, Ra, imm32, Rc, imm8_lut, Ps`.

  Args:
      opcode: Instruction opcode string.
      ops: 6-element operand list `[Rd, Ra, imm32, Rc, lut8, Ps]`.

  Returns:
      `Ok((imm32, hi40))` or `Err(IsaBinaryCodecFault)`.
  """
  if not (
    isinstance(ops[0], NvidiaSassRegister)
    and isinstance(ops[1], NvidiaSassRegister)
    and isinstance(ops[3], NvidiaSassRegister)
  ):
    return Err(
      IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, "LOP3 expects Rd, Ra, imm32, Rc, lut, Ps.")
    )
  rd_r = _encode_reg_9(ops[0])
  ra_r = _encode_reg_9(ops[1])
  rc_r = _encode_reg_9(ops[3])
  ps_r = _encode_pred_5(ops[5])
  if isinstance(rd_r, Err):
    return rd_r
  if isinstance(ra_r, Err):
    return ra_r
  if isinstance(rc_r, Err):
    return rc_r
  if isinstance(ps_r, Err):
    return ps_r
  if not (isinstance(ops[2], NvidiaSassImmediate) and isinstance(ops[4], NvidiaSassImmediate)):
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, "LOP3 op2 and op4 must be immediates."))
  if rd_r.value > 255 or ra_r.value > 255 or rc_r.value > 255:
    return Err(IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, "LOP3 Form-1 supports GPRs R0..RZ."))
  imm32 = _pack_imm32(int(ops[2].value), is_float=False)
  lut8 = int(ops[4].value) & 0xFF
  hex_b = 1 if ops[2].is_hex else 0
  hi40 = (
    (3 << 38) | (hex_b << 37) | (ps_r.value << 32) | (lut8 << 24) | (rc_r.value << 16) | (ra_r.value << 8) | rd_r.value
  )
  return Ok((imm32, hi40))


def _encode_form1_5_or_6(
  opcode: str,
  ops: list[IsaNode],
) -> Result[IsaBinaryCodecFault, tuple[int, int]]:
  """Dispatch 5- or 6-operand Form-1 instructions (`ISETP`/`FSETP`/`USETP`, `IADD3`, `LOP3`).

  Args:
      opcode: Instruction opcode string.
      ops: 5- or 6-element operand list.

  Returns:
      `Ok((imm32, hi40))` or `Err(IsaBinaryCodecFault)`.
  """
  base = opcode.split(".")[0].upper()
  if len(ops) == 5 and base in ("ISETP", "FSETP", "USETP"):
    return _encode_form1_setp(opcode, ops)
  if len(ops) == 5 and base in ("IADD3", "UIADD3"):
    return _encode_form1_iadd3_5(opcode, ops)
  if len(ops) == 6 and base in ("LOP3", "ULOP3"):
    return _encode_form1_lop3(opcode, ops)
  return Err(
    IsaBinaryCodecFault("nvidia_sass", "sm_80", "encode_128", opcode, f"Unsupported {len(ops)}-operand Form-1 layout.")
  )


def _decode_imm32_operand(imm_kind: int, extra: int, imm32: int, pc: int) -> NvidiaSassNode:
  """Reconstruct the `imm32`-backed operand in Form-1 from `(imm_kind, extra, imm32, pc)`.

  Args:
      imm_kind: 3-bit immediate class code (`1..7`).
      extra: Auxiliary 6- or 10-bit descriptor.
      imm32: Unsigned 32-bit immediate payload.
      pc: Instruction byte PC offset.

  Returns:
      Reconstructed `NvidiaSassNode` operand.
  """
  if imm_kind == 1:
    is_hex = bool(extra & 0x1)
    val = _unpack_imm32(imm32, is_float=False, is_signed=not is_hex)
    if is_hex and isinstance(val, int) and val >= 0x80000000 and (extra & 0x2):
      val -= 0x100000000
    return NvidiaSassImmediate(value=val, is_hex=is_hex)
  if imm_kind == 2:
    return NvidiaSassImmediate(value=_unpack_imm32(imm32, is_float=True), is_hex=False)
  if imm_kind == 3:
    rel = int(_unpack_imm32(imm32, is_float=False, is_signed=True))
    target_pc = pc + INST_BYTE_WIDTH + rel
    wrapped = bool(extra & 0x1)
    dot_p = bool(extra & 0x2)
    lbl_name = f".L_0x{target_pc:04x}" if dot_p else f"L_0x{target_pc:04x}"
    return NvidiaSassLabelRef(name=lbl_name, wrapped=wrapped)
  if imm_kind == 4:
    bank = extra & 0x1F
    neg = bool((extra >> 5) & 0x1)
    abs_f = bool((extra >> 6) & 0x1)
    off_i = int(_unpack_imm32(imm32, is_float=False, is_signed=True))
    return NvidiaSassMemory(base=f"c[{hex(bank)}]", offset=off_i, negated=neg, absolute=abs_f)
  if imm_kind == 5:
    bank = (extra >> 8) & 0x3
    idx_reg = _decode_reg_9(extra & 0xFF)
    off_i = int(_unpack_imm32(imm32, is_float=False, is_signed=True))
    return NvidiaSassMemory(base=f"c[{hex(bank)}]", offset=off_i if off_i != 0 else None, index_reg=idx_reg)
  if imm_kind == 6:
    is_64 = bool((extra >> 9) & 0x1)
    b_reg = _decode_reg_9(extra & 0x1FF).model_copy(update={"mode_suffix": ".64" if is_64 else ""})
    off_i = int(_unpack_imm32(imm32, is_float=False, is_signed=True))
    return NvidiaSassMemory(base=b_reg, offset=off_i if off_i != 0 else None)
  r_even = (extra & 0xF) << 1
  ur_i = (extra >> 4) & 0x3F
  off_i = int(_unpack_imm32(imm32, is_float=False, is_signed=True))
  return NvidiaSassMemory(
    base=NvidiaSassRegister(name=f"R{r_even}", mode_suffix=".64"),
    index_reg=NvidiaSassRegister(name=f"UR{ur_i}"),
    offset=off_i if off_i != 0 else None,
  )


def _decode_form1_operands(
  op_count: int,
  imm32: int,
  hi40: int,
  pc: int,
  reuse_mask: int,
  has_dest: bool,
) -> list[NvidiaSassNode]:
  """Decode Form-1 (`form_bit = 1`) 72-bit operand payload into `list[NvidiaSassNode]`.

  Args:
      op_count: Total operand count (`1..6`).
      imm32: 32-bit immediate payload (`word_lo[63:32]`).
      hi40: Upper 40-bit descriptor (`word_hi[39:0]`).
      pc: Instruction byte PC offset.
      reuse_mask: 4-bit source reuse bitmask.
      has_dest: Whether operand 0 is a destination slot.

  Returns:
      Ordered list of decoded `NvidiaSassNode` operands.
  """
  subform = (hi40 >> 38) & 0x3
  if subform == 0:
    imm_pos = (hi40 >> 36) & 0x3
    imm_kind = (hi40 >> 33) & 0x7
    extra_10 = (hi40 >> 20) & 0x3FF
    s_raw = [hi40 & 0x3FF, (hi40 >> 10) & 0x3FF]
    imm_node = _decode_imm32_operand(imm_kind, extra_10, imm32, pc)
    out: list[NvidiaSassNode] = []
    other_cursor = 0
    for idx in range(op_count):
      if idx == imm_pos:
        out.append(imm_node)
      else:
        src_slot = (idx - 1) if has_dest else idx
        r_flag = bool(reuse_mask & (1 << src_slot)) if 0 <= src_slot <= 2 else False
        out.append(_decode_slot_10(s_raw[other_cursor], reuse=r_flag))
        other_cursor += 1
    return out

  if subform == 1:
    imm_pos = (hi40 >> 36) & 0x3
    imm_kind = (hi40 >> 33) & 0x7
    extra_6 = (hi40 >> 27) & 0x3F
    if imm_kind == 4:
      extra_6 |= 1 << 7
    r_codes = [hi40 & 0x1FF, (hi40 >> 9) & 0x1FF, (hi40 >> 18) & 0x1FF]
    imm_node = _decode_imm32_operand(imm_kind, extra_6, imm32, pc)
    out1: list[NvidiaSassNode] = []
    rc = 0
    for idx in range(op_count):
      if idx == imm_pos:
        out1.append(imm_node)
      else:
        src_slot = (idx - 1) if has_dest else idx
        r_flag = bool(reuse_mask & (1 << src_slot)) if 0 <= src_slot <= 2 else False
        out1.append(_decode_reg_9(r_codes[rc]).model_copy(update={"reuse": r_flag}))
        rc += 1
    return out1

  if subform == 2:
    is_iadd3 = bool((hi40 >> 37) & 0x1)
    if not is_iadd3:
      ikind = (hi40 >> 34) & 0x7
      extra = (hi40 >> 28) & 0x3F
      ps = _decode_pred_5((hi40 >> 19) & 0x1F)
      ra = _decode_reg_9((hi40 >> 10) & 0x1FF).model_copy(update={"reuse": bool(reuse_mask & 1)})
      p1 = _decode_pred_5((hi40 >> 5) & 0x1F)
      p0 = _decode_pred_5(hi40 & 0x1F)
      op3 = _decode_imm32_operand(ikind, extra, imm32, pc)
      return [p0, p1, ra, op3, ps]
    hex_b = bool((hi40 >> 36) & 0x1)
    pd = _decode_pred_5((hi40 >> 27) & 0x1F)
    rc_reg = _decode_reg_9((hi40 >> 18) & 0x1FF)
    ra_reg = _decode_reg_9((hi40 >> 9) & 0x1FF).model_copy(update={"reuse": bool(reuse_mask & 2)})
    rd_reg = _decode_reg_9(hi40 & 0x1FF)
    imm_v = _unpack_imm32(imm32, is_float=False, is_signed=not hex_b)
    return [rd_reg, pd, ra_reg, NvidiaSassImmediate(value=imm_v, is_hex=hex_b), rc_reg]

  hex_b = bool((hi40 >> 37) & 0x1)
  ps_op = _decode_pred_5((hi40 >> 32) & 0x1F)
  lut8 = (hi40 >> 24) & 0xFF
  rc_g = _decode_reg_9((hi40 >> 16) & 0xFF)
  ra_g = _decode_reg_9((hi40 >> 8) & 0xFF).model_copy(update={"reuse": bool(reuse_mask & 1)})
  rd_g = _decode_reg_9(hi40 & 0xFF)
  imm_val = _unpack_imm32(imm32, is_float=False, is_signed=not hex_b)
  return [
    rd_g,
    ra_g,
    NvidiaSassImmediate(value=imm_val, is_hex=hex_b),
    rc_g,
    NvidiaSassImmediate(value=lut8, is_hex=True),
    ps_op,
  ]


def encode_instruction_128(
  inst: NvidiaSassInstruction,
  *,
  pc: int = 0,
  labels: typing.Mapping[str, int] | None = None,
  sm_arch: str = "sm_80",
) -> Result[SwitcherooDomainError, tuple[int, int]]:
  """Encode a single `NvidiaSassInstruction` into its 128-bit `(word_lo, word_hi)` binary representation.

  Args:
      inst: Instruction CST node to encode.
      pc: Byte offset (`16 * index`) of `inst` inside `.text.<kernel>`.
      labels: Optional dictionary mapping label identifiers to byte offsets in `.text.<kernel>`.
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).

  Returns:
      `Ok((word_lo, word_hi))` of 64-bit unsigned integers, or `Err(SwitcherooDomainError)`.
  """
  prof_res = get_sm_arch_profile(sm_arch)
  if isinstance(prof_res, Err):
    return prof_res
  clean_arch = prof_res.value.sm_arch

  raw_op = inst.opcode.strip().upper()
  parts = raw_op.split(".", 1)
  base = parts[0]
  mod_suffix = f".{parts[1]}" if len(parts) > 1 else ""

  opcode_12 = SASS_OPCODE_IDS.get(base)
  spec = CANONICAL_SASS_SPECS.get(base)
  if opcode_12 is None or spec is None:
    return Err(
      IsaBinaryCodecFault("nvidia_sass", clean_arch, "encode_128", inst.opcode, f"Unknown SASS mnemonic '{base}'.")
    )
  if clean_arch not in spec.valid_archs:
    return Err(
      IsaBinaryCodecFault(
        "nvidia_sass",
        clean_arch,
        "encode_128",
        inst.opcode,
        f"Instruction '{base}' is not supported on '{clean_arch}'.",
      )
    )

  op_count = len(inst.operands)
  if op_count > 6:
    return Err(
      IsaBinaryCodecFault("nvidia_sass", clean_arch, "encode_128", inst.opcode, f"Too many operands ({op_count} > 6).")
    )

  mod_res = _intern_modifier_chain(mod_suffix)
  if isinstance(mod_res, Err):
    return mod_res
  guard_res = _pack_guard_5(inst.predicate)
  if isinstance(guard_res, Err):
    return guard_res

  guard_5 = guard_res.value
  guard_lo4 = guard_5 & 0xF
  guard_hi1 = (guard_5 >> 4) & 0x1

  reuse_mask = inst.control_code.reuse_mask if inst.control_code is not None else 0
  for s_i in range(3):
    op_idx = (s_i + 1) if spec.has_dest_operand else s_i
    if op_idx < op_count:
      cand = inst.operands[op_idx]
      if isinstance(cand, NvidiaSassRegister) and cand.reuse:
        reuse_mask |= 1 << s_i

  eff_ctrl = (
    inst.control_code.model_copy(update={"reuse_mask": reuse_mask})
    if inst.control_code is not None
    else NvidiaSassControlCode(stall_count=1).model_copy(update={"reuse_mask": reuse_mask})
  )
  ctrl_23 = _pack_control_23(eff_ctrl, clean_arch)

  # Attempt Form-0 (6 x 12-bit inline slots) first
  slots12: list[int] = []
  form0_ok = True
  for op in inst.operands:
    s12_res = _encode_slot_12(op)
    if isinstance(s12_res, Err):
      form0_ok = False
      break
    slots12.append(s12_res.value)

  if form0_ok:
    payload_72 = 0
    for idx, s_val in enumerate(slots12):
      payload_72 |= (s_val & 0xFFF) << (12 * idx)
    lo_32 = payload_72 & _MASK_32
    hi_40 = (payload_72 >> 32) & 0xFFFFFFFFFF
    word_lo = (
      (opcode_12 & 0xFFF)
      | (guard_lo4 << 12)
      | ((mod_res.value & 0xFFF) << 16)
      | ((op_count & 0x7) << 28)
      | (0 << 31)
      | (lo_32 << 32)
    )
    word_hi = hi_40 | (guard_hi1 << 40) | (ctrl_23 << 41)
    return Ok((word_lo & _MASK_64, word_hi & _MASK_64))

  # Form-1 (32-bit immediate / cbank / memory offset / branch)
  f1_res = _encode_form1_payload(inst, pc, labels or {})
  if isinstance(f1_res, Err):
    return f1_res
  imm32, hi_40 = f1_res.value
  word_lo = (
    (opcode_12 & 0xFFF)
    | (guard_lo4 << 12)
    | ((mod_res.value & 0xFFF) << 16)
    | ((op_count & 0x7) << 28)
    | (1 << 31)
    | ((imm32 & _MASK_32) << 32)
  )
  word_hi = (hi_40 & 0xFFFFFFFFFF) | (guard_hi1 << 40) | (ctrl_23 << 41)
  return Ok((word_lo & _MASK_64, word_hi & _MASK_64))


def decode_instruction_128(
  word_lo: int,
  word_hi: int,
  *,
  pc: int = 0,
  sm_arch: str = "sm_80",
) -> Result[SwitcherooDomainError, NvidiaSassInstruction]:
  """Decode a 128-bit `(word_lo, word_hi)` machine word pair into an `NvidiaSassInstruction`.

  Args:
      word_lo: Low 64-bit little-endian instruction word (`[63:0]`).
      word_hi: High 64-bit little-endian instruction word (`[127:64]`).
      pc: Byte offset of this instruction inside `.text.<kernel>`.
      sm_arch: Target SM architecture context (``'sm_80'`` .. ``'sm_100'``).

  Returns:
      `Ok(NvidiaSassInstruction)` with decoded control codes and operands, or `Err(SwitcherooDomainError)`.
  """
  opcode_12 = word_lo & 0xFFF
  base = SASS_ID_TO_OPCODE.get(opcode_12)
  if base is None:
    return Err(
      IsaBinaryCodecFault(
        "nvidia_sass",
        sm_arch,
        "decode_128",
        None,
        f"Unrecognized 12-bit SASS opcode {hex(opcode_12)} at PC {hex(pc)}.",
      )
    )

  guard_5 = ((word_lo >> 12) & 0xF) | (((word_hi >> 40) & 0x1) << 4)
  mod_id = (word_lo >> 16) & 0xFFF
  mod_suffix = _ID_TO_MOD_CHAIN.get(mod_id)
  if mod_suffix is None:
    return Err(
      IsaBinaryCodecFault(
        "nvidia_sass",
        sm_arch,
        "decode_128",
        base,
        f"Unknown modifier chain ID {mod_id} on '{base}' at PC {hex(pc)}.",
      )
    )

  op_count = (word_lo >> 28) & 0x7
  form_bit = (word_lo >> 31) & 0x1
  lo_32 = (word_lo >> 32) & _MASK_32
  hi_40 = word_hi & 0xFFFFFFFFFF
  ctrl_23 = (word_hi >> 41) & 0x7FFFFF

  ctrl = _unpack_control_23(ctrl_23)
  pred = _unpack_guard_5(guard_5)
  spec = CANONICAL_SASS_SPECS[base]
  full_opcode = f"{base}{mod_suffix}"

  if form_bit == 0:
    payload_72 = lo_32 | (hi_40 << 32)
    operands: list[NvidiaSassNode] = []
    for idx in range(op_count):
      slot12 = (payload_72 >> (12 * idx)) & 0xFFF
      src_slot = (idx - 1) if spec.has_dest_operand else idx
      r_flag = bool(ctrl.reuse_mask & (1 << src_slot)) if 0 <= src_slot <= 2 else False
      operands.append(_decode_slot_12(slot12, reuse=r_flag))
  else:
    operands = _decode_form1_operands(op_count, lo_32, hi_40, pc, ctrl.reuse_mask, spec.has_dest_operand)

  return Ok(
    NvidiaSassInstruction(
      opcode=full_opcode,
      operands=operands,
      predicate=pred,
      control_code=ctrl,
      pc_offset=pc,
      binary_words=(word_lo & _MASK_64, word_hi & _MASK_64),
    )
  )


def encode_sass_program_128(
  nodes: typing.Sequence[NvidiaSassNode],
  *,
  sm_arch: str = "sm_80",
) -> Result[SwitcherooDomainError, tuple[bytes, tuple[int, ...]]]:
  """Assemble a full sequence of `NvidiaSassNode` statements into 16-byte-aligned `.text` bytes.

  Resolves all `NvidiaSassLabel` targets to byte PC offsets before encoding PC-relative branches
  and collects byte offsets of every `EXIT` instruction for `.nv.info` `EIATTR_EXIT_INSTR_OFFSETS`.

  Args:
      nodes: Ordered sequence of labels, comments, directives, and scheduled instructions.
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).

  Returns:
      `Ok((raw_text_bytes, exit_pc_offsets))` or `Err(SwitcherooDomainError)`.
  """
  labels: dict[str, int] = {}
  pc_cursor = 0
  inst_list: list[tuple[int, NvidiaSassInstruction]] = []

  for node in nodes:
    if isinstance(node, NvidiaSassLabel):
      labels[node.name] = pc_cursor
    elif isinstance(node, NvidiaSassInstruction):
      inst_list.append((pc_cursor, node))
      pc_cursor += INST_BYTE_WIDTH

  buf = bytearray()
  exit_offsets: list[int] = []
  for pc, inst in inst_list:
    enc_res = encode_instruction_128(inst, pc=pc, labels=labels, sm_arch=sm_arch)
    if isinstance(enc_res, Err):
      return enc_res
    w_lo, w_hi = enc_res.value
    buf.extend(struct.pack("<QQ", w_lo, w_hi))
    if inst.opcode.split(".")[0].upper() == "EXIT":
      exit_offsets.append(pc)

  return Ok((bytes(buf), tuple(exit_offsets)))


def decode_sass_program_128(
  text_bytes: bytes,
  *,
  sm_arch: str = "sm_80",
) -> Result[SwitcherooDomainError, list[NvidiaSassNode]]:
  """Disassemble `.text.<kernel>` 128-bit binary bytes into `NvidiaSassLabel` and `NvidiaSassInstruction` nodes.

  Automatically synthesizes `.L_0x<addr>` / `L_0x<addr>` branch labels at every targeted PC offset.

  Args:
      text_bytes: Raw `.text.<kernel>` machine code bytes (must be a multiple of 16 bytes).
      sm_arch: Target SM architecture (``'sm_80'`` .. ``'sm_100'``).

  Returns:
      `Ok(list[NvidiaSassNode])` or `Err(SwitcherooDomainError)`.
  """
  if len(text_bytes) % INST_BYTE_WIDTH != 0:
    return Err(
      IsaBinaryCodecFault(
        "nvidia_sass",
        sm_arch,
        "decode_128",
        None,
        f"SASS .text length ({len(text_bytes)} bytes) is not a multiple of 16 bytes.",
      )
    )

  decoded_by_pc: list[tuple[int, NvidiaSassInstruction]] = []
  branch_targets: dict[int, str] = {}

  for offset in range(0, len(text_bytes), INST_BYTE_WIDTH):
    w_lo, w_hi = struct.unpack_from("<QQ", text_bytes, offset)
    inst_res = decode_instruction_128(w_lo, w_hi, pc=offset, sm_arch=sm_arch)
    if isinstance(inst_res, Err):
      return inst_res
    inst = inst_res.value
    decoded_by_pc.append((offset, inst))
    if inst.opcode.split(".")[0].upper() == "BRA":
      for op in inst.operands:
        if isinstance(op, NvidiaSassLabelRef) and "0x" in op.name:
          hex_part = op.name.split("0x", 1)[1]
          target_pc = int(hex_part, 16)
          branch_targets[target_pc] = op.name

  statements: list[NvidiaSassNode] = []
  for pc, inst in decoded_by_pc:
    if pc in branch_targets:
      statements.append(NvidiaSassLabel(name=branch_targets[pc]))
    statements.append(inst)

  return Ok(statements)


def build_sass_instruction_128_iso(sm_arch: str = "sm_80") -> CheckedIso[NvidiaSassInstruction, bytes]:
  """Build a `CheckedIso[NvidiaSassInstruction, bytes]` witness for 128-bit binary instruction round-tripping.

  Args:
      sm_arch: Target SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).

  Returns:
      `CheckedIso[NvidiaSassInstruction, bytes]` encoding/decoding 16-byte instruction words.
  """

  def _to_bytes(inst: NvidiaSassInstruction) -> Result[CompilerDomainError, bytes]:
    """Encode `inst` into 16 little-endian bytes.

    Args:
        inst: Instruction CST node.

    Returns:
        `Ok(16-byte bytes)` or `Err(ArchiveCodecFault)`.
    """
    res = encode_instruction_128(inst, pc=0, sm_arch=sm_arch)
    if isinstance(res, Err):
      return Err(
        ArchiveCodecFault(
          codec_error=CodecError(
            path=("sass_128", inst.opcode),
            expected="valid 128-bit SASS instruction",
            actual_description=inst.to_text(),
            message=str(res.error),
          )
        )
      )
    w_lo, w_hi = res.value
    return Ok(struct.pack("<QQ", w_lo, w_hi))

  def _from_bytes(raw: bytes) -> Result[CompilerDomainError, NvidiaSassInstruction]:
    """Decode 16 little-endian bytes back into an `NvidiaSassInstruction`.

    Args:
        raw: 16-byte instruction buffer.

    Returns:
        `Ok(NvidiaSassInstruction)` or `Err(ArchiveCodecFault)`.
    """
    if len(raw) != INST_BYTE_WIDTH:
      return Err(
        ArchiveCodecFault(
          codec_error=CodecError(
            path=("sass_128",),
            expected="16 bytes",
            actual_description=f"{len(raw)} bytes",
            message="Invalid 128-bit SASS word length",
          )
        )
      )
    w_lo, w_hi = struct.unpack("<QQ", raw)
    res = decode_instruction_128(w_lo, w_hi, pc=0, sm_arch=sm_arch)
    if isinstance(res, Err):
      return Err(
        ArchiveCodecFault(
          codec_error=CodecError(
            path=("sass_128",),
            expected="valid 128-bit SASS opcode",
            actual_description=raw.hex(),
            message=str(res.error),
          )
        )
      )
    return Ok(res.value)

  return CheckedIso(to_target=_to_bytes, from_target=_from_bytes)


__all__ = [
  "ID_TO_SPECIAL_REG",
  "INST_BYTE_WIDTH",
  "SASS_ID_TO_OPCODE",
  "SASS_OPCODE_IDS",
  "SPECIAL_REG_IDS",
  "build_sass_instruction_128_iso",
  "decode_instruction_128",
  "decode_sass_program_128",
  "encode_instruction_128",
  "encode_sass_program_128",
]
