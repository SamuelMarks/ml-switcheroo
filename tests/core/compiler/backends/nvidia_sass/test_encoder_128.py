"""Unit tests for the 128-bit Binary NVIDIA SASS Instruction Encoder/Decoder & `CheckedIso`."""

from __future__ import annotations

import pytest
from ml_switcheroo_ir import Err, Ok

import ml_switcheroo.core.compiler.backends.nvidia_sass.encoder as enc_mod
from ml_switcheroo.core.compiler.backends.nvidia_sass.encoder import (
  SASS_OPCODE_IDS,
  _classify_imm32_memory,
  _classify_imm32_operand,
  _decode_imm32_operand,
  _decode_reg_9,
  _decode_slot_10,
  _encode_form1_5_or_6,
  _encode_form1_iadd3_5,
  _encode_form1_lop3,
  _encode_form1_setp,
  _encode_form1_up_to_4,
  _encode_pred_5,
  _encode_reg_9,
  _encode_slot_10,
  _encode_slot_12,
  _intern_modifier_chain,
  _pack_control_23,
  _pack_form1_three_regs,
  _pack_guard_5,
  _unpack_guard_5,
  build_sass_instruction_128_iso,
  decode_instruction_128,
  decode_sass_program_128,
  encode_instruction_128,
  encode_sass_program_128,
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
from ml_switcheroo.core.compiler.isa.cst import IsaComment


def test_encoder_register_predicate_guard_and_control_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify 9-bit register, 5-bit guard/predicate, 23-bit control, and modifier table helpers.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  # Control 23 None default and explicit barriers
  assert _pack_control_23(None, "sm_80") > 0
  ctrl = NvidiaSassControlCode(stall_count=6, yield_flag=True, write_barrier=1, read_barrier=2, wait_barrier_mask=0x5)
  assert _pack_control_23(ctrl, "sm_100") > 0

  # Guard 5 across P0..P6, PT, UP0..UP6, UPT, negated, None, and invalid
  for g_pred in (
    None,
    NvidiaSassPredicate(name="P0", is_guard=True),
    NvidiaSassPredicate(name="P5", negated=True, is_guard=True),
    NvidiaSassPredicate(name="PT", is_guard=True),
    NvidiaSassPredicate(name="PT", negated=True, is_guard=True),
    NvidiaSassPredicate(name="UP2", is_guard=True),
    NvidiaSassPredicate(name="UP4", negated=True, is_guard=True),
    NvidiaSassPredicate(name="UPT", is_guard=True),
    NvidiaSassPredicate(name="UPT", negated=True, is_guard=True),
  ):
    g_res = _pack_guard_5(g_pred)
    assert isinstance(g_res, Ok)
    _ = _unpack_guard_5(g_res.value)
  assert isinstance(_pack_guard_5(NvidiaSassPredicate(name="P9", is_guard=True)), Err)
  assert isinstance(_pack_guard_5(NvidiaSassPredicate(name="UP9", is_guard=True)), Err)
  assert isinstance(_pack_guard_5(NvidiaSassPredicate(name="BAD", is_guard=True)), Err)

  # Register 9 across every bank + decode + errors
  for r_name in ("RZ", "RZS", "URZ", "PT", "UPT", "R0", "R254", "UR0", "UR62", "SR_TID.X", "B3", "TMEM0", "P2", "UP3"):
    r_res = _encode_reg_9(NvidiaSassRegister(name=r_name))
    assert isinstance(r_res, Ok)
    assert _decode_reg_9(r_res.value).name == r_name
  assert isinstance(_encode_reg_9(NvidiaSassRegister(name="R300")), Err)
  assert isinstance(_encode_reg_9(NvidiaSassRegister(name="BOGUS")), Err)

  # Predicate 5 across NvidiaSassPredicate, LabelRef, Register, UP, UPT, negated, and invalid
  for p_op in (
    NvidiaSassPredicate(name="P1"),
    NvidiaSassPredicate(name="P2", negated=True),
    NvidiaSassPredicate(name="PT", negated=True),
    NvidiaSassPredicate(name="UP1"),
    NvidiaSassPredicate(name="UP2", negated=True),
    NvidiaSassPredicate(name="UPT"),
    NvidiaSassPredicate(name="UPT", negated=True),
    NvidiaSassLabelRef(name="P3"),
    NvidiaSassRegister(name="PT"),
    NvidiaSassRegister(name="PT", negated=True),
  ):
    assert isinstance(_encode_pred_5(p_op), Ok)
  assert isinstance(_encode_pred_5(NvidiaSassPredicate(name="P9")), Err)
  assert isinstance(_encode_pred_5(NvidiaSassPredicate(name="UP9")), Err)
  assert isinstance(_encode_pred_5(NvidiaSassLabelRef(name="L_LOOP")), Err)
  assert isinstance(_encode_pred_5(IsaComment(text="x")), Err)

  # Modifier chain interning + table full overflow
  assert isinstance(_intern_modifier_chain(".CUSTOM.NEW.MOD"), Ok)
  fake_full = {f".M{i}": i for i in range(4096)}
  monkeypatch.setattr(enc_mod, "_MOD_CHAIN_TO_ID", fake_full)
  assert isinstance(_intern_modifier_chain(".OVERFLOW_MOD"), Err)
  assert isinstance(
    encode_instruction_128(
      NvidiaSassInstruction(opcode="FADD.OVERFLOW_MOD2", operands=[NvidiaSassRegister(name="R0")] * 3)
    ),
    Err,
  )


def test_encoder_form0_and_form1_slots_and_subforms_roundtrip() -> None:
  """Verify Form-0 (`slot_12`) and Form-1 (`slot_10`, Subforms 0/1/2/3) round-trips and `Err` branches."""
  iso = build_sass_instruction_128_iso("sm_80")

  # Round-trip Form-0 & Form-1 instruction gallery
  gallery: list[NvidiaSassInstruction] = [
    # Form-0: negated, abs, neg-abs GPRs, [R4], [UR4], [TMEM0], small imm, reuse
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassRegister(name="R4", negated=True, reuse=True),
        NvidiaSassRegister(name="R6", negated=True, absolute=True),
      ],
    ),
    NvidiaSassInstruction(
      opcode="LDSM.16.M88.4",
      operands=[NvidiaSassRegister(name="R12"), NvidiaSassMemory(base=NvidiaSassRegister(name="R10"))],
    ),
    NvidiaSassInstruction(
      opcode="UTMALDG.2D",
      operands=[
        NvidiaSassMemory(base=NvidiaSassRegister(name="UR4")),
        NvidiaSassMemory(base=NvidiaSassRegister(name="UR6")),
        NvidiaSassRegister(name="UR8"),
        NvidiaSassRegister(name="UR10"),
      ],
    ),
    # Form-1 Subform 0: float32, negative int, large hex, c[0x0] neg/abs, indexed c[0x0][R2 + 0x10],
    # [R4.64 + 0x10], [R4.64 + UR2 + 0x10], plus 10-bit non-imm slots (-R4, |R6|, [UR4], [R4.64], [R4], P0, small imm)
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassRegister(name="R4", negated=True),
        NvidiaSassImmediate(value=3.5),
      ],
    ),
    NvidiaSassInstruction(
      opcode="FADD",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassRegister(name="R4", absolute=True),
        NvidiaSassMemory(base="c[0x0]", offset=0x160, negated=True, absolute=True),
      ],
    ),
    NvidiaSassInstruction(
      opcode="IADD3",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassRegister(name="R4"),
        NvidiaSassImmediate(value=-16),
      ],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassMemory(base="c[0x0]", index_reg=NvidiaSassRegister(name="R2"), offset=0x10),
      ],
    ),
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassMemory(
          base=NvidiaSassRegister(name="R4", mode_suffix=".64"),
          index_reg=NvidiaSassRegister(name="UR2"),
          offset=0x20,
        ),
      ],
    ),
    # Form-1 Subform 0/1/2: [R4.64 + 0x20], c[0x0] without offset, 4-op FFMA float, 5-op IADD3 with 0x400
    NvidiaSassInstruction(
      opcode="LDG.E",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassMemory(base=NvidiaSassRegister(name="R4", mode_suffix=".64"), offset=0x20),
      ],
    ),
    NvidiaSassInstruction(
      opcode="FFMA",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassRegister(name="R4"),
        NvidiaSassRegister(name="R6"),
        NvidiaSassImmediate(value=3.5),
      ],
    ),
    NvidiaSassInstruction(
      opcode="IADD3",
      operands=[
        NvidiaSassRegister(name="R12"),
        NvidiaSassPredicate(name="P1"),
        NvidiaSassRegister(name="R12"),
        NvidiaSassImmediate(value=0x400, is_hex=True),
        NvidiaSassRegister(name="RZ"),
      ],
    ),
    # Form-1 Subform 2: FSETP with float32 & ISETP with small int + 5-op IADD3
    NvidiaSassInstruction(
      opcode="FSETP.GT.AND",
      operands=[
        NvidiaSassPredicate(name="P0"),
        NvidiaSassPredicate(name="PT"),
        NvidiaSassRegister(name="R8"),
        NvidiaSassImmediate(value=1.25),
        NvidiaSassPredicate(name="PT"),
      ],
    ),
    # Form-1 Subform 3: 6-op LOP3.LUT with 32-bit hex mask
    NvidiaSassInstruction(
      opcode="LOP3.LUT",
      operands=[
        NvidiaSassRegister(name="R8"),
        NvidiaSassRegister(name="R4", reuse=True),
        NvidiaSassImmediate(value=0xFF00FF00, is_hex=True),
        NvidiaSassRegister(name="R6"),
        NvidiaSassImmediate(value=0xC0, is_hex=True),
        NvidiaSassPredicate(name="PT"),
      ],
    ),
  ]

  for inst in gallery:
    arch = "sm_90" if inst.opcode.startswith("UTMALDG") else "sm_80"
    arch_iso = build_sass_instruction_128_iso(arch) if arch != "sm_80" else iso
    b_res = arch_iso.to_target(inst)
    assert isinstance(b_res, Ok), f"Failed to encode {inst.to_text()}: {b_res}"
    d_res = arch_iso.from_target(b_res.value)
    assert isinstance(d_res, Ok), f"Failed to decode {inst.to_text()}: {d_res}"
    assert d_res.value.model_copy(update={"control_code": None}).to_text().strip() == inst.to_text().strip()
    assert arch_iso.to_target(d_res.value) == b_res

  # Slot-10 remaining branches ([UR4], [R4.64], [R4], P0, small int, and error paths)
  for s10_op in (
    NvidiaSassMemory(base=NvidiaSassRegister(name="UR4")),
    NvidiaSassMemory(base=NvidiaSassRegister(name="R4", mode_suffix=".64")),
    NvidiaSassMemory(base=NvidiaSassRegister(name="R4")),
    NvidiaSassPredicate(name="P1"),
    NvidiaSassImmediate(value=7),
  ):
    e10 = _encode_slot_10(s10_op)
    assert isinstance(e10, Ok)
    _ = _decode_slot_10(e10.value)

  assert isinstance(_encode_slot_10(NvidiaSassRegister(name="R300")), Err)
  assert isinstance(_encode_slot_10(NvidiaSassRegister(name="UR4", negated=True)), Err)
  assert isinstance(_encode_slot_10(NvidiaSassLabelRef(name="L_BR")), Err)
  assert isinstance(_encode_slot_10(NvidiaSassMemory(base=NvidiaSassRegister(name="R999"))), Err)
  assert isinstance(_encode_slot_10(NvidiaSassMemory(base=NvidiaSassRegister(name="R40"))), Err)
  assert isinstance(_encode_slot_10(NvidiaSassImmediate(value=999)), Err)
  assert isinstance(_classify_imm32_memory(NvidiaSassMemory(base="c[0x0]", offset=None)), Ok)
  assert _classify_imm32_memory(NvidiaSassMemory(base=NvidiaSassRegister(name="R4"))) == Ok(None)
  assert _classify_imm32_operand(NvidiaSassLabelRef(name="P0"), 0, {}) == Ok(None)

  # Slot-12 remaining branches
  assert isinstance(_encode_slot_12(NvidiaSassRegister(name="R4", mode_suffix=".64")), Err)
  assert isinstance(_encode_slot_12(NvidiaSassRegister(name="R999")), Err)
  assert isinstance(_encode_slot_12(NvidiaSassRegister(name="UR4", negated=True)), Err)
  assert isinstance(_encode_slot_12(NvidiaSassMemory(base=NvidiaSassRegister(name="R999"))), Err)
  assert isinstance(_encode_slot_12(NvidiaSassMemory(base=NvidiaSassRegister(name="R5", mode_suffix=".64"))), Err)
  assert isinstance(_encode_slot_12(NvidiaSassPredicate(name="P0")), Ok)
  assert isinstance(_encode_slot_12(NvidiaSassPredicate(name="P9")), Err)
  assert isinstance(_encode_slot_12(NvidiaSassLabelRef(name="P0")), Ok)
  assert isinstance(_encode_slot_12(IsaComment(text="c")), Err)

  # Memory imm32 classification edge/error branches
  assert isinstance(
    _classify_imm32_memory(NvidiaSassMemory(base="c[0x0]", index_reg=NvidiaSassRegister(name="R999"))), Err
  )
  assert isinstance(_classify_imm32_memory(NvidiaSassMemory(base="c[0x7]", index_reg=NvidiaSassRegister(name="R2"))), Err)
  assert isinstance(_classify_imm32_memory(NvidiaSassMemory(base=NvidiaSassRegister(name="R999"), offset=4)), Err)
  assert isinstance(
    _classify_imm32_memory(
      NvidiaSassMemory(base=NvidiaSassRegister(name="R4"), index_reg=NvidiaSassRegister(name="R999"), offset=4)
    ),
    Err,
  )
  assert isinstance(
    _classify_imm32_memory(
      NvidiaSassMemory(base=NvidiaSassRegister(name="R40"), index_reg=NvidiaSassRegister(name="UR2"), offset=4)
    ),
    Err,
  )
  # Negative hex immediate sign bit branch in _decode_imm32_operand
  neg_hex = _decode_imm32_operand(1, 0x3, 0xFFFFFFF0, 0)
  assert isinstance(neg_hex, NvidiaSassImmediate)
  assert neg_hex.value == -16


def test_encoder_error_branches_and_program_branches() -> None:
  """Verify all Form-1 validation errors, PC-relative `.L_` / wrapped branches, and `CheckedIso` faults."""
  r0 = NvidiaSassRegister(name="R0")
  r4 = NvidiaSassRegister(name="R4")
  p0 = NvidiaSassPredicate(name="P0")
  pt = NvidiaSassPredicate(name="PT")

  # _pack_form1_three_regs & _encode_form1_up_to_4 error branches
  assert isinstance(_pack_form1_three_regs([r0, r4, r0], 3, 6, 0, 0), Err)
  assert isinstance(_pack_form1_three_regs([r0, NvidiaSassRegister(name="R4", negated=True), r0], 3, 1, 0, 0), Err)
  assert isinstance(_pack_form1_three_regs([r0, NvidiaSassRegister(name="R999"), r0], 3, 1, 0, 0), Err)

  # 2 imm32 operands in one instruction -> Err
  assert isinstance(
    _encode_form1_up_to_4([r0, NvidiaSassImmediate(value=1000), NvidiaSassImmediate(value=2000)], 0, {}),
    Err,
  )
  # Forced Form-1 via R4.64 register + small immediate promotion + slot10 failure
  assert isinstance(
    _encode_form1_up_to_4([NvidiaSassRegister(name="R4", mode_suffix=".64")], 0, {}),
    Err,
  )
  assert isinstance(
    _encode_form1_up_to_4([NvidiaSassRegister(name="R4", mode_suffix=".64"), NvidiaSassImmediate(value=4)], 0, {}),
    Ok,
  )
  assert isinstance(
    _encode_form1_up_to_4([NvidiaSassRegister(name="R999"), NvidiaSassImmediate(value=1000)], 0, {}),
    Err,
  )

  # SETP / IADD3_5 / LOP3 / 5_or_6 error branches
  bad_p = NvidiaSassPredicate(name="P9")
  bad_r = NvidiaSassRegister(name="R999")
  imm_small = NvidiaSassImmediate(value=5)
  assert isinstance(_encode_form1_setp("ISETP", [bad_p, pt, r0, imm_small, pt]), Err)
  assert isinstance(_encode_form1_setp("ISETP", [p0, bad_p, r0, imm_small, pt]), Err)
  assert isinstance(_encode_form1_setp("ISETP", [p0, pt, r0, imm_small, bad_p]), Err)
  assert isinstance(_encode_form1_setp("ISETP", [p0, pt, imm_small, imm_small, pt]), Err)
  assert isinstance(_encode_form1_setp("ISETP", [p0, pt, bad_r, imm_small, pt]), Err)
  assert isinstance(_encode_form1_setp("ISETP", [p0, pt, r0, NvidiaSassLabelRef(name="UNDEF"), pt]), Err)
  assert isinstance(_encode_form1_setp("ISETP", [p0, pt, r0, r4, pt]), Err)
  assert isinstance(_encode_form1_setp("ISETP", [p0, pt, r0, imm_small, pt]), Ok)

  assert isinstance(_encode_form1_iadd3_5("IADD3", [imm_small, p0, r0, imm_small, r4]), Err)
  assert isinstance(_encode_form1_iadd3_5("IADD3", [bad_r, p0, r0, imm_small, r4]), Err)
  assert isinstance(_encode_form1_iadd3_5("IADD3", [r0, p0, bad_r, imm_small, r4]), Err)
  assert isinstance(_encode_form1_iadd3_5("IADD3", [r0, p0, r0, imm_small, bad_r]), Err)
  assert isinstance(_encode_form1_iadd3_5("IADD3", [r0, bad_p, r0, imm_small, r4]), Err)
  assert isinstance(_encode_form1_iadd3_5("IADD3", [r0, p0, r0, NvidiaSassImmediate(value=1.5), r4]), Err)

  assert isinstance(_encode_form1_lop3("LOP3", [imm_small, r0, imm_small, r4, imm_small, pt]), Err)
  assert isinstance(_encode_form1_lop3("LOP3", [bad_r, r0, imm_small, r4, imm_small, pt]), Err)
  assert isinstance(_encode_form1_lop3("LOP3", [r0, bad_r, imm_small, r4, imm_small, pt]), Err)
  assert isinstance(_encode_form1_lop3("LOP3", [r0, r0, imm_small, bad_r, imm_small, pt]), Err)
  assert isinstance(_encode_form1_lop3("LOP3", [r0, r0, imm_small, r4, imm_small, bad_p]), Err)
  assert isinstance(_encode_form1_lop3("LOP3", [r0, r0, r4, r4, imm_small, pt]), Err)
  assert isinstance(
    _encode_form1_lop3("LOP3", [NvidiaSassRegister(name="UR0"), r0, imm_small, r4, imm_small, pt]),
    Err,
  )
  assert isinstance(_encode_form1_5_or_6("FFMA", [r0, r0, r0, r0, imm_small]), Err)

  # Top-level encode_instruction_128 & decode_instruction_128 error branches
  valid_inst = NvidiaSassInstruction(opcode="EXIT", operands=[])
  assert isinstance(encode_instruction_128(valid_inst, sm_arch="sm_999"), Err)
  assert isinstance(encode_instruction_128(NvidiaSassInstruction(opcode="FAKEOP", operands=[])), Err)
  assert isinstance(encode_instruction_128(NvidiaSassInstruction(opcode="UTCMMA", operands=[]), sm_arch="sm_80"), Err)
  assert isinstance(encode_instruction_128(NvidiaSassInstruction(opcode="FADD", operands=[r0] * 7)), Err)
  assert isinstance(
    encode_instruction_128(NvidiaSassInstruction(opcode="EXIT", operands=[], predicate=bad_p)),
    Err,
  )
  assert isinstance(
    encode_instruction_128(NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name="MISSING")])),
    Err,
  )
  assert isinstance(decode_instruction_128(0xFFF, 0), Err)
  assert isinstance(decode_instruction_128(SASS_OPCODE_IDS["FADD"] | (0xFFE << 16), 0), Err)

  # Program encoding/decoding with `.L_`, wrapped `` `(L_target) ``, and immediate BRA
  prog: list[NvidiaSassNode] = [
    NvidiaSassLabel(name=".L_top"),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=".L_end", wrapped=True)], predicate=p0),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassImmediate(value=0x10, is_hex=True)], predicate=p0),
    NvidiaSassInstruction(opcode="BRA", operands=[NvidiaSassLabelRef(name=".L_top")]),
    NvidiaSassLabel(name=".L_end"),
    NvidiaSassInstruction(opcode="EXIT", operands=[]),
  ]
  enc_prog = encode_sass_program_128(prog, sm_arch="sm_80")
  assert isinstance(enc_prog, Ok)
  dec_prog = decode_sass_program_128(enc_prog.value[0], sm_arch="sm_80")
  assert isinstance(dec_prog, Ok)
  assert any(isinstance(n, NvidiaSassLabel) and n.name.startswith(".L_0x") for n in dec_prog.value)

  assert isinstance(
    encode_sass_program_128([NvidiaSassInstruction(opcode="FAKE", operands=[])], sm_arch="sm_80"),
    Err,
  )
  assert isinstance(decode_sass_program_128(b"\x00" * 7, sm_arch="sm_80"), Err)
  assert isinstance(decode_sass_program_128(b"\xff" * 16, sm_arch="sm_80"), Err)

  # CheckedIso error branches
  iso = build_sass_instruction_128_iso("sm_80")
  assert isinstance(iso.to_target(NvidiaSassInstruction(opcode="FAKE", operands=[])), Err)
  assert isinstance(iso.from_target(b"\x01\x02\x03"), Err)
  assert isinstance(iso.from_target(b"\xff" * 16), Err)
