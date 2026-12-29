"""Real `nvdisasm` / `cuobjdump --dump-sass` corpus and 100% branch tests for SASS CST & Parser."""

import pytest

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassControlCode,
  NvidiaSassDirective,
  NvidiaSassFunctionHeader,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
from ml_switcheroo.core.cst.base import Trivia


def test_real_nvdisasm_and_cuobjdump_corpus_parses_cleanly() -> None:
  """Verify real `nvdisasm` and `cuobjdump --dump-sass` multi-arch (`sm_80`..`sm_100`) dumps parse."""
  corpus = """
        Function : _Z6kernelPKfS0_Pfi
    .headerflags @"EF_CUDA_TEXMODE_UNIFIED EF_CUDA_64BIT_ADDRESS EF_CUDA_SM80 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM80)"
    .section .text._Z6kernelPKfS0_Pfi,"ax",@progbits
    .global _Z6kernelPKfS0_Pfi
    .type _Z6kernelPKfS0_Pfi,@function
    .other _Z6kernelPKfS0_Pfi,@"STO_CUDA_ENTRY STV_DEFAULT"
_Z6kernelPKfS0_Pfi:
        /*0000*/ [B------:R-:W-:Y:S01] MOV R1, c[0x0][0x28] ; /* 0x00000a00ff017624 */
        /*0010*/ [B------:R-:W0:-:S02] S2R R0, SR_TID.X ;
        /*0020*/ {!2,Y,W1,R2,SB0} S2UR UR0, SR_CTAID.X ;
        /*0030*/ ULDC.64 UR4, c[0x0][0x160] ;
        /*0040*/ IMAD R0, R3, c[0x0][0x0], R0 ;
        /*0050*/ ISETP.GE.AND P0, PT, R0, c[0x0][0x178], PT ;
        /*0060*/ @P0 EXIT ;
.L_x_0:
        /*0070*/ LDG.E R6, [R2.64] ;
        /*0080*/ LDG.E.128 R8, [R2.64+UR4+0x10] ;
        /*0090*/ LDG.E R7, [R2.64+UR4-0x10] ;
        /*00a0*/ LDG.E R7, [R2.64 + UR4 - 0x8] ;
        /*00b0*/ LDG.E R7, [R2.64 + UR4] ;
        /*00c0*/ LDG.E R7, [R2.64-0x4] ;
        /*00d0*/ MOV R9, c[0x0][R2 + 0x160] ;
        /*00e0*/ MOV R9, c[0x0][R2] ;
        /*00f0*/ FADD R10, R6, -c[0x0][0x160] ;
        /*0100*/ FADD R10, R6, |c[0x0][0x160]| ;
        /*0110*/ FADD R10, R6, -|c[0x0][0x160]| ;
        /*0120*/ FFMA R8, R2.reuse, |R3.reuse|, -|R8| ;
        /*0130*/ LOP3.LUT R5, R5, 0x7fffffff, RZ, 0xc0, !PT ;
        /*0140*/ FMNMX R1, R1, RZ, !PT ;
        /*0150*/ HMMA.16816.F32 R8, R2, R4, R8 ;
        /*0160*/ WGMMA.MMA_ASYNC.SYNC.ALIGN.M64N64K16.F32.F16.F16 R8, UR4, UR6, P0 ;
        /*0170*/ UTMALDG.2D [UR8], [UR4], UR10, UR11 ;
        /*0180*/ UTCMMA.16816.F32 TMEM0, UR4, UR6, P0 ;
        /*0190*/ STG.E.SYS [R4.64], R8 ;
        /*01a0*/ @!UP0 BRA `(.L_x_0) ;
        /*01b0*/ @P0 BRA .L_x_0 ;
        /*01c0*/ EXIT ;
  """
  mod = NvidiaSassParser(corpus).parse()
  assert any(isinstance(s, NvidiaSassFunctionHeader) and s.name == "_Z6kernelPKfS0_Pfi" for s in mod.statements)
  assert any(isinstance(s, NvidiaSassDirective) and s.name == "section" for s in mod.statements)
  assert any(isinstance(s, NvidiaSassLabel) and s.name == ".L_x_0" for s in mod.statements)

  insts = [s for s in mod.statements if isinstance(s, NvidiaSassInstruction)]
  assert len(insts) == 29
  assert insts[0].pc_offset == 0x0
  assert insts[1].pc_offset == 0x10
  assert insts[1].opcode == "S2R"
  assert insts[1].control_code is not None
  assert insts[1].control_code.write_barrier == 0
  assert insts[2].control_code is not None
  assert insts[2].control_code.yield_flag is True
  assert insts[2].control_code.write_barrier == 1
  assert insts[2].control_code.read_barrier == 2
  assert insts[2].control_code.wait_barrier_mask == 1


def test_control_code_and_cst_edge_rendering() -> None:
  """Verify `NvidiaSassControlCode`, `NvidiaSassMemory`, `NvidiaSassLabelRef`, and `NvidiaSassFunctionHeader`."""
  cc = NvidiaSassControlCode(
    stall_count=4,
    yield_flag=True,
    write_barrier=2,
    read_barrier=1,
    wait_barrier_mask=0b000101,
  )
  assert cc.to_text() == "[B0-2---:R1:W2:Y:S04]"
  parsed_cc = NvidiaSassControlCode.from_token_text("[B0-2---:R1:W2:Y:S04]")
  assert parsed_cc.wait_barrier_mask == 0b000101
  assert parsed_cc.read_barrier == 1
  assert parsed_cc.write_barrier == 2
  assert parsed_cc.yield_flag is True
  assert parsed_cc.stall_count == 4

  brace_cc = NvidiaSassControlCode.from_token_text("{!5,FOO}")
  assert brace_cc.stall_count == 5
  assert brace_cc.yield_flag is False

  with pytest.raises(ValueError, match="Unrecognized NVIDIA SASS control-code"):
    NvidiaSassControlCode.from_token_text("[INVALID]")

  cc_trailing = cc.model_copy(update={"trailing_trivia": [Trivia(" ")]})
  inst_cc = NvidiaSassInstruction(
    opcode="MOV",
    operands=[NvidiaSassRegister(name="R0"), NvidiaSassRegister(name="RZ")],
    predicate=NvidiaSassPredicate(name="P0", is_guard=True),
    control_code=cc_trailing,
  )
  assert inst_cc.to_text() == "[B0-2---:R1:W2:Y:S04] @P0 MOV R0, RZ;"

  inst_cc_no_trail = NvidiaSassInstruction(
    opcode="EXIT",
    operands=[],
    predicate=NvidiaSassPredicate(name="P0", is_guard=False),
    control_code=NvidiaSassControlCode(stall_count=5),
  )
  assert inst_cc_no_trail.to_text() == "[B------:R-:W-:-:S05] @P0 EXIT;"

  hdr = NvidiaSassFunctionHeader(name="_Z4mainv")
  assert hdr.to_text() == "Function : _Z4mainv"

  ref_wrapped = NvidiaSassLabelRef(name=".L_1", wrapped=True)
  assert ref_wrapped.to_text() == "`(.L_1)"
  ref_plain = NvidiaSassLabelRef(name=".L_1", wrapped=False)
  assert ref_plain.to_text() == ".L_1"

  idx_reg = NvidiaSassRegister(name="R2", mode_suffix=".X4")
  assert idx_reg.to_text() == "R2.X4"
  mem_cb_pos = NvidiaSassMemory(base="c[0x0]", offset=0x160, index_reg=idx_reg)
  assert mem_cb_pos.to_text() == "c[0x0][R2.X4 + 0x160]"
  mem_cb_neg = NvidiaSassMemory(base="c[0x0]", offset=-16, index_reg=idx_reg)
  assert mem_cb_neg.to_text() == "c[0x0][R2.X4 - 0x10]"
  mem_cb_zero = NvidiaSassMemory(base="c[0x0]", offset=None, index_reg=idx_reg)
  assert mem_cb_zero.to_text() == "c[0x0][R2.X4]"
  mem_cb_mod = NvidiaSassMemory(base="c[0x0]", offset=0x160, negated=True, absolute=True)
  assert mem_cb_mod.to_text() == "-|c[0x0][0x160]|"

  r64 = NvidiaSassRegister(name="R4", mode_suffix=".64")
  ur = NvidiaSassRegister(name="UR4")
  assert NvidiaSassMemory(base=r64, index_reg=ur, offset=16).to_text() == "[R4.64 + UR4 + 0x10]"
  assert NvidiaSassMemory(base=r64, index_reg=ur, offset=-16).to_text() == "[R4.64 + UR4 - 0x10]"
  assert NvidiaSassMemory(base=r64, index_reg=ur, offset=None).to_text() == "[R4.64 + UR4]"
