"""Standardized Assembly Printer for Hardware ISAs via `RecursiveFold`."""

import typing
from collections.abc import Callable

from ml_switcheroo_ir import RecursiveFold

from ml_switcheroo.core.compiler.isa.cst import IsaComment, IsaInstruction, IsaLabel, IsaNode


@typing.runtime_checkable
class _PredicatedInstructionProtocol(typing.Protocol):
  """Protocol for ISA instruction nodes carrying a `predicate` attribute.

  Attributes:
      predicate: The predicate (`IsaNode | str | None`).
  """

  predicate: IsaNode | str | None


def make_isa_printer_fold(
  *,
  indent: int = 4,
  operand_tab_stop: int = 16,
  upper_case_opcode: bool = False,
  instruction_terminator: str = ";",
) -> RecursiveFold[IsaNode, str]:
  """Construct a `RecursiveFold[IsaNode, str]` formatting ISA CST nodes into assembly lines.

  Args:
      indent: Number of leading spaces for instructions.
      operand_tab_stop: Column tab stop for aligning instruction operands.
      upper_case_opcode: Whether to format instruction mnemonics in uppercase.
      instruction_terminator: Suffix appended after instructions (``";"`` for SASS, ``""`` for RDNA).

  Returns:
      `RecursiveFold[IsaNode, str]` witness folding any `IsaNode` to formatted assembly text.
  """

  def _step(node: IsaNode, recurse: Callable[[IsaNode], str]) -> str:
    """Format `node` recursively using `recurse` for nested operands.

    Args:
        node: Current `IsaNode` being rendered.
        recurse: Recursive child formatter.

    Returns:
        Formatted assembly text for `node`.
    """
    if isinstance(node, IsaLabel):
      return node.to_text()
    if isinstance(node, IsaInstruction):
      opcode = node.opcode.upper() if upper_case_opcode else node.opcode.lower()
      prefix = " " * indent
      pred = node.predicate if isinstance(node, _PredicatedInstructionProtocol) else None
      pred_str = str(pred).strip() if pred is not None else ""
      if pred_str and not pred_str.startswith("@"):
        pred_str = f"@{pred_str}"
      opcode_field = f"{pred_str} {opcode}" if pred_str else opcode
      if node.operands:
        operands_str = ", ".join(recurse(op).strip() for op in node.operands)
        padding = max(1, operand_tab_stop - len(opcode_field))
        return f"{prefix}{opcode_field}{' ' * padding}{operands_str}{instruction_terminator}"
      return f"{prefix}{opcode_field}{instruction_terminator}"
    if isinstance(node, IsaComment):
      return node.to_text()
    return node.to_text()

  return RecursiveFold(fold_step=_step)


class IsaPrinter:
  """Standardized Assembly Printer with configurable formatting backed by `RecursiveFold`."""

  def __init__(
    self,
    indent: int = 4,
    operand_tab_stop: int = 16,
    upper_case_opcode: bool = False,
    instruction_terminator: str = ";",
  ) -> None:
    """Initialize the ISA assembly printer.

    Args:
        indent: Number of leading spaces for instructions (default: 4).
        operand_tab_stop: Column tab stop for aligning instruction operands (default: 16).
        upper_case_opcode: Whether to format instruction mnemonics in uppercase (default: False).
        instruction_terminator: Suffix appended after instructions (default: ``";"``).
    """
    self.indent = indent
    self.operand_tab_stop = operand_tab_stop
    self.upper_case_opcode = upper_case_opcode
    self.instruction_terminator = instruction_terminator
    self._current_indent = 0
    self._fold: RecursiveFold[IsaNode, str] = make_isa_printer_fold(
      indent=indent,
      operand_tab_stop=operand_tab_stop,
      upper_case_opcode=upper_case_opcode,
      instruction_terminator=instruction_terminator,
    )

  def emit(self, nodes: typing.Sequence[IsaNode]) -> str:
    """Render a sequence of ISA CST nodes into formatted assembly text via `RecursiveFold`.

    Args:
        nodes: Sequence of IsaNode instances to render.

    Returns:
        Formatted assembly text string ending with a newline.
    """
    lines = [self._fold.fold(node) for node in nodes]
    nl = chr(10)
    return nl.join(lines) + nl
