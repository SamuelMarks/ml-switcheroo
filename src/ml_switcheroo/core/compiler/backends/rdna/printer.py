"""AMD RDNA / AMDHSA Assembly Printer."""

from __future__ import annotations

import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaDualInstruction,
  RdnaInstruction,
  RdnaMetadataBlock,
)
from ml_switcheroo.core.compiler.isa.cst import IsaNode
from ml_switcheroo.core.compiler.isa.printer import IsaPrinter


class RdnaPrinter(IsaPrinter):
  """Assembly printer specialized for AMD RDNA / AMDHSA instructions, VOPD pairs, and metadata blocks."""

  def __init__(self, indent: int = 4, operand_tab_stop: int = 16, upper_case_opcode: bool = False) -> None:
    """Initialize the RDNA assembly printer.

    Args:
        indent: Number of leading spaces for instructions (default: `4`).
        operand_tab_stop: Column tab stop for aligning instruction operands (default: `16`).
        upper_case_opcode: Ignored; RDNA mnemonics are always emitted in lowercase.
    """
    _ = upper_case_opcode
    super().__init__(indent, operand_tab_stop, False, instruction_terminator="")

  def _format_single_rdna_inst(self, inst: RdnaInstruction, *, with_indent: bool) -> str:
    """Format a single `RdnaInstruction` including any space-separated trailing `modifiers`.

    Args:
        inst: Instruction CST node to format.
        with_indent: Whether to prepend `self.indent` leading spaces and tab-align operands.

    Returns:
        Formatted RDNA instruction string without trailing newline.
    """
    opcode = inst.opcode.lower()
    prefix = (" " * self.indent) if with_indent else ""
    ops_str = ", ".join(self._fold.fold(op).strip() for op in inst.operands)
    mods_str = " ".join(m.to_text().strip() for m in inst.modifiers)
    if ops_str:
      pad = (" " * max(1, self.operand_tab_stop - len(opcode))) if with_indent else " "
      body = f"{prefix}{opcode}{pad}{ops_str}"
    else:
      body = f"{prefix}{opcode}"
    return f"{body} {mods_str}" if mods_str else body

  def _format_node(self, node: IsaNode) -> str:
    """Format any `IsaNode` / `RdnaNode`, handling VOPD dual-issue, trailing modifiers, and metadata blocks.

    Args:
        node: Statement or operand CST node.

    Returns:
        Formatted assembly line or multi-line metadata block string.
    """
    if isinstance(node, RdnaDualInstruction):
      left = self._format_single_rdna_inst(node.op_x, with_indent=True)
      right = self._format_single_rdna_inst(node.op_y, with_indent=False)
      return f"{left} :: {right}"
    if isinstance(node, RdnaInstruction) and node.modifiers:
      return self._format_single_rdna_inst(node, with_indent=True)
    if isinstance(node, RdnaMetadataBlock):
      return node.to_text().strip("\r\n")
    return self._fold.fold(node)

  @override
  def emit(self, nodes: typing.Sequence[IsaNode]) -> str:
    """Render a sequence of RDNA CST nodes into formatted assembly text.

    Args:
        nodes: Sequence of `IsaNode` instances to render.

    Returns:
        Formatted assembly text string ending with a newline.
    """
    lines = [self._format_node(node) for node in nodes]
    nl = "\n"
    return nl.join(lines) + nl
