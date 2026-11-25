"""Test suite for nvidia sass frontend cst."""

import pytest

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassDirective,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassMemory,
  NvidiaSassModule,
  NvidiaSassNode,
  NvidiaSassOperand,
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.cst.base import Trivia


def test_nvidia_sass_register() -> None:
  """Verify `NvidiaSassRegister` handles nvidia SASS register as expected."""
  reg: NvidiaSassRegister = NvidiaSassRegister(name="R0")
  assert reg.to_text() == "R0"

  reg_neg: NvidiaSassRegister = NvidiaSassRegister(name="R1", negated=True)
  assert reg_neg.to_text() == "-R1"

  reg_abs: NvidiaSassRegister = NvidiaSassRegister(name="R2", absolute=True)
  assert reg_abs.to_text() == "|R2|"

  reg_neg_abs: NvidiaSassRegister = NvidiaSassRegister(name="R3", negated=True, absolute=True)
  assert reg_neg_abs.to_text() == "-|R3|"

  reg_trivia: NvidiaSassRegister = NvidiaSassRegister(
    name="R0", leading_trivia=[Trivia(" ")], trailing_trivia=[Trivia(" ")]
  )
  assert reg_trivia.to_text() == " R0 "


def test_nvidia_sass_predicate() -> None:
  """Verify `NvidiaSassPredicate` handles nvidia SASS predicate as expected."""
  pred: NvidiaSassPredicate = NvidiaSassPredicate(name="P0")
  assert pred.to_text() == "P0"

  pred_neg: NvidiaSassPredicate = NvidiaSassPredicate(name="P1", negated=True)
  assert pred_neg.to_text() == "!P1"

  pred_guard: NvidiaSassPredicate = NvidiaSassPredicate(name="P2", is_guard=True)
  assert pred_guard.to_text() == "@P2"

  pred_all: NvidiaSassPredicate = NvidiaSassPredicate(name="P3", negated=True, is_guard=True)
  assert pred_all.to_text() == "@!P3"

  pred_trivia: NvidiaSassPredicate = NvidiaSassPredicate(
    name="P0", leading_trivia=[Trivia(" ")], trailing_trivia=[Trivia(" ")]
  )
  assert pred_trivia.to_text() == " P0 "


def test_nvidia_sass_immediate() -> None:
  """Verify `NvidiaSassImmediate` handles nvidia SASS immediate as expected."""
  imm_int: NvidiaSassImmediate = NvidiaSassImmediate(value=42)
  assert imm_int.to_text() == "42"

  imm_hex: NvidiaSassImmediate = NvidiaSassImmediate(value=15, is_hex=True)
  assert imm_hex.to_text() == "0xf"

  imm_float_hex: NvidiaSassImmediate = NvidiaSassImmediate(value=15.0, is_hex=True)
  assert imm_float_hex.to_text() == "0xf"

  imm_trivia: NvidiaSassImmediate = NvidiaSassImmediate(
    value=42, leading_trivia=[Trivia(" ")], trailing_trivia=[Trivia(" ")]
  )
  assert imm_trivia.to_text() == " 42 "


def test_nvidia_sass_memory() -> None:
  """Verify `NvidiaSassMemory` handles nvidia SASS memory as expected."""
  # Constant bank
  mem_c_bank_offset: NvidiaSassMemory = NvidiaSassMemory(base="c[0x0]", offset=4)
  assert mem_c_bank_offset.to_text() == "c[0x0][0x4]"

  mem_c_bank_no_offset: NvidiaSassMemory = NvidiaSassMemory(base="c[0x0]")
  assert mem_c_bank_no_offset.to_text() == "c[0x0][0x0]"

  # Register based
  reg: NvidiaSassRegister = NvidiaSassRegister(name="R5")
  mem_reg_offset: NvidiaSassMemory = NvidiaSassMemory(base=reg, offset=16)
  assert mem_reg_offset.to_text() == "[R5 + 0x10]"

  mem_reg_no_offset: NvidiaSassMemory = NvidiaSassMemory(base=reg)
  assert mem_reg_no_offset.to_text() == "[R5]"

  mem_trivia: NvidiaSassMemory = NvidiaSassMemory(base=reg, leading_trivia=[Trivia(" ")], trailing_trivia=[Trivia(" ")])
  assert mem_trivia.to_text() == " [R5] "


def test_nvidia_sass_instruction() -> None:
  """Verify `NvidiaSassInstruction` raises `ValueError` during nvidia SASS instruction."""
  # Valid inst
  inst: NvidiaSassInstruction = NvidiaSassInstruction(
    opcode="MOV", operands=[NvidiaSassRegister(name="R0"), NvidiaSassImmediate(value=1)]
  )
  assert inst.to_text() == "MOV R0, 1;"

  # Validation fail
  with pytest.raises(ValueError, match="Invalid NVIDIA_SASS opcode"):
    NvidiaSassInstruction(opcode="MOV ")

  # With predicate
  pred: NvidiaSassPredicate = NvidiaSassPredicate(name="P0", is_guard=True)
  inst2: NvidiaSassInstruction = NvidiaSassInstruction(
    opcode="MOV", operands=[NvidiaSassRegister(name="R0")], predicate=pred
  )
  assert inst2.to_text() == "@P0 MOV R0;"

  # Test trivia logic
  pred_triv = pred.model_copy(update={"trailing_trivia": [Trivia(" ")]})
  inst3: NvidiaSassInstruction = NvidiaSassInstruction(
    opcode="MOV", operands=[NvidiaSassRegister(name="R0")], predicate=pred_triv
  )
  assert inst3.to_text() == "@P0 MOV R0;"

  inst3_comment = inst3.model_copy(update={"trailing_trivia": [Trivia(" // comment")]})
  assert inst3_comment.to_text() == "@P0 MOV R0 // comment"

  # Operands spacing logic
  op1: NvidiaSassRegister = NvidiaSassRegister(name="R0")
  op2: NvidiaSassRegister = NvidiaSassRegister(name="R1", leading_trivia=[Trivia(" ")])
  inst4: NvidiaSassInstruction = NvidiaSassInstruction(opcode="ADD", operands=[op1, op2])
  assert inst4.to_text() == "ADD R0 R1;"


def test_nvidia_sass_label() -> None:
  """Verify `NvidiaSassLabel` handles nvidia SASS label as expected."""
  lbl: NvidiaSassLabel = NvidiaSassLabel(name="L0")
  assert lbl.to_text() == "L0:"

  lbl_triv = lbl.model_copy(update={"leading_trivia": [Trivia(" ")], "trailing_trivia": [Trivia(" ")]})
  assert lbl_triv.to_text() == " L0: "


def test_nvidia_sass_directive() -> None:
  """Verify `NvidiaSassDirective` handles nvidia SASS directive as expected."""
  dir1: NvidiaSassDirective = NvidiaSassDirective(name="headerflags")
  assert dir1.to_text() == ".headerflags"

  dir2: NvidiaSassDirective = NvidiaSassDirective(name="reqntid", params=["128", "1", "1"])
  assert dir2.to_text() == ".reqntid 128, 1, 1"

  dir1_triv = dir1.model_copy(update={"leading_trivia": [Trivia(" ")], "trailing_trivia": [Trivia(" ")]})
  assert dir1_triv.to_text() == " .headerflags "


def test_nvidia_sass_comment() -> None:
  """Verify `NvidiaSassComment` handles nvidia SASS comment as expected."""
  comm: NvidiaSassComment = NvidiaSassComment(text="test")
  assert comm.to_text() == "// test"

  comm_triv = comm.model_copy(update={"leading_trivia": [Trivia(" ")], "trailing_trivia": [Trivia(" ")]})
  assert comm_triv.to_text() == " // test "


def test_nvidia_sass_module() -> None:
  """Verify `NvidiaSassModule` handles nvidia SASS module as expected."""
  mod: NvidiaSassModule = NvidiaSassModule(statements=[NvidiaSassLabel(name="L0")])
  assert mod.to_text() == "L0:"

  mod_triv = mod.model_copy(update={"leading_trivia": [Trivia(" ")], "trailing_trivia": [Trivia(" ")]})
  assert mod_triv.to_text() == " L0: "


def test_base_nodes() -> None:
  """Verify `NvidiaSassNode` handles base nodes as expected."""
  node: NvidiaSassNode = NvidiaSassNode()
  op: NvidiaSassOperand = NvidiaSassOperand()
  assert isinstance(node, NvidiaSassNode)
  assert isinstance(op, NvidiaSassOperand)
  assert isinstance(op, NvidiaSassNode)
  assert node.leading_trivia == []
  assert node.trailing_trivia == []
  assert op.leading_trivia == []
  assert op.trailing_trivia == []
