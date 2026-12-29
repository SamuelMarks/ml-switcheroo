"""NVIDIA SASS Assembly Printer supporting `NvidiaSassControlCode` annotations."""

import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassInstruction,
  NvidiaSassLabel,
)
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.core.compiler.isa.printer import IsaPrinter


class NvidiaSassPrinter(IsaPrinter):
  """Assembly printer specialized for NVIDIA SASS instructions, predicates, and scoreboard control codes.

  Attributes:
      emit_control_codes: Whether attached `NvidiaSassControlCode` prefixes (`[B------:R-:W-:Y:S04]`)
          should be rendered before instruction opcodes.
  """

  def __init__(
    self,
    indent: int = 4,
    operand_tab_stop: int = 16,
    upper_case_opcode: bool = True,
    *,
    emit_control_codes: bool = True,
  ) -> None:
    """Initialize the NVIDIA SASS assembly printer.

    Args:
        indent: Number of leading spaces for instructions (default: `4`).
        operand_tab_stop: Column tab stop for aligning instruction operands (default: `16`).
        upper_case_opcode: Whether to format instruction mnemonics in uppercase (default: `True`).
        emit_control_codes: Whether to render `NvidiaSassControlCode` prefixes when present (default: `True`).
    """
    super().__init__(
      indent=indent,
      operand_tab_stop=operand_tab_stop,
      upper_case_opcode=upper_case_opcode,
      instruction_terminator=";",
    )
    self.emit_control_codes: bool = emit_control_codes

  def _format_sass_instruction(self, node: NvidiaSassInstruction) -> str:
    """Format an `NvidiaSassInstruction` with optional control word, `@P` guard, and aligned operands.

    Args:
        node: Instruction CST node.

    Returns:
        Single formatted SASS instruction line.
    """
    opcode = node.opcode.upper() if self.upper_case_opcode else node.opcode.lower()
    prefix = " " * self.indent
    ctrl_prefix = f"{node.control_code.to_text()} " if (self.emit_control_codes and node.control_code is not None) else ""
    pred_str = str(node.predicate).strip() if node.predicate is not None else ""
    if pred_str and not pred_str.startswith("@"):
      pred_str = f"@{pred_str}"
    opcode_field = f"{pred_str} {opcode}" if pred_str else opcode
    if node.operands:
      operands_str = ", ".join(op.to_text().strip() for op in node.operands)
      padding = max(1, self.operand_tab_stop - len(opcode_field))
      return f"{prefix}{ctrl_prefix}{opcode_field}{' ' * padding}{operands_str}{self.instruction_terminator}"
    return f"{prefix}{ctrl_prefix}{opcode_field}{self.instruction_terminator}"

  @override
  def emit(self, nodes: typing.Sequence[IsaNode]) -> str:
    """Render a sequence of SASS CST nodes into formatted assembly text.

    Args:
        nodes: Sequence of `IsaNode` instances.

    Returns:
        Formatted assembly text ending with a newline.
    """
    lines: list[str] = []
    for node in nodes:
      if isinstance(node, NvidiaSassInstruction):
        lines.append(self._format_sass_instruction(node))
      elif isinstance(node, (NvidiaSassLabel, NvidiaSassComment)):
        lines.append(node.to_text())
      else:
        lines.append(self._fold.fold(node))
    return "\n".join(lines) + "\n"
