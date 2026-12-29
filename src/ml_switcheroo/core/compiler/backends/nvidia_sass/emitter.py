"""NVIDIA_SASS Emitter (Backend).

Converts NVIDIA_SASS AST nodes into formatted assembly text.
"""

import typing

from ml_switcheroo.core.compiler.backends.nvidia_sass.printer import NvidiaSassPrinter
from ml_switcheroo.core.compiler.isa.cst import IsaNode


class NvidiaSassEmitter:
  """Convert NVIDIA_SASS AST nodes into textual assembly code.

  Attributes:
      emit_control_codes: Whether attached `NvidiaSassControlCode` prefixes should be emitted.
  """

  def __init__(self, *, emit_control_codes: bool = True) -> None:
    """Initialize `NvidiaSassEmitter`.

    Args:
        emit_control_codes: Whether scoreboard control-code annotations are rendered.
    """
    self.emit_control_codes: bool = emit_control_codes

  def emit(self, nodes: typing.Sequence[IsaNode]) -> str:
    """Generate the NVIDIA_SASS source string from a list of nodes.

    Args:
        nodes: Sequence of `IsaNode` CST nodes.

    Returns:
        Formatted NVIDIA_SASS source code string.
    """
    printer = NvidiaSassPrinter(emit_control_codes=self.emit_control_codes)
    return printer.emit(nodes)
