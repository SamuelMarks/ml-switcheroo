"""NVIDIA SASS Assembly Printer."""

from ml_switcheroo.core.compiler.isa.printer import IsaPrinter


class NvidiaSassPrinter(IsaPrinter):
  """Assembly printer specialized for NVIDIA SASS instructions with uppercase mnemonics."""

  def __init__(
    self,
    indent: int = 4,
    operand_tab_stop: int = 16,
    upper_case_opcode: bool = True,
  ) -> None:
    """Initialize the NVIDIA SASS assembly printer.

    Args:
        indent: Number of leading spaces for instructions (default: 4).
        operand_tab_stop: Column tab stop for aligning instruction operands (default: 16).
        upper_case_opcode: Whether to format instruction mnemonics in uppercase (default: True).
    """
    super().__init__(
      indent=indent,
      operand_tab_stop=operand_tab_stop,
      upper_case_opcode=upper_case_opcode,
      instruction_terminator=";",
    )
