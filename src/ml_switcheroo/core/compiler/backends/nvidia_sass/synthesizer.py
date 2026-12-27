"""NVIDIA_SASS Synthesizer.

This module provides the "Middle-End" logic for the NVIDIA_SASS compiler pipeline.
"""

import typing

import libcst as cst
from ml_switcheroo_ir import AttributeValue
from typing_extensions import override

import ml_switcheroo.core.compiler.backends.nvidia_sass.macros as sass_macros
from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassNode,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator
from ml_switcheroo.core.compiler.isa.cst import (
  IsaComment,
  IsaImmediate,
  IsaInstruction,
  IsaLabel,
  IsaNode,
)
from ml_switcheroo.core.compiler.isa.synthesizer import IsaSynthesizer
from ml_switcheroo.core.rewriter.context import SemanticsProtocol

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

MAX_REGISTERS = 255
SASS_RESERVED_ABI_IDS: frozenset[int] = frozenset(range(8))
SASS_ABI_INPUT_IDS: tuple[int, ...] = (0, 1, 2, 3)


class NvidiaSassSynthesizer(IsaSynthesizer[NvidiaSassNode, NvidiaSassRegister]):
  """NVIDIA SASS Synthesizer inherited from unified base.

  Attributes:
      TARGET_NAME: The target name (`str`).
      ORPHAN_PREFIX: Dialect prefix used by `NvidiaSassLifter` for raw SASS instructions (`str`).
      COMMENT_CLS: The comment cls (`type[NvidiaSassComment]`).
      INSTRUCTION_CLS: The instruction cls (`type[NvidiaSassInstruction]`).
      LABEL_CLS: The label cls (`type[NvidiaSassLabel]`).
      IMMEDIATE_CLS: The immediate cls (`type[NvidiaSassImmediate]`).
      LABEL_COMMENT_PREFIX: The label comment prefix (`str`).
      EMIT_BEGIN_END_COMMENTS_IN_PY: The emit begin end comments in py (`bool`).
  """

  TARGET_NAME: str = "nvidia_sass"
  ORPHAN_PREFIX: str = "asm"
  COMMENT_CLS: type[IsaComment] = NvidiaSassComment
  INSTRUCTION_CLS: type[IsaInstruction] = NvidiaSassInstruction
  LABEL_CLS: type[IsaLabel] = NvidiaSassLabel
  IMMEDIATE_CLS: type[IsaImmediate] = NvidiaSassImmediate
  LABEL_COMMENT_PREFIX: str = "NvidiaSassLabel"
  EMIT_BEGIN_END_COMMENTS_IN_PY: bool = True

  def __init__(
    self,
    semantics: "SemanticsManager | SemanticsProtocol | None" = None,
    *,
    macros_yaml_path: str = "",
    macros_json_path: str = "",
  ) -> None:
    """Initialize the NVIDIA SASS synthesizer with a 255-register allocator and SASS macros.

    Args:
        semantics: ``SemanticsManager`` instance used to resolve operation variants.
        macros_yaml_path: Optional override YAML macro registry path for testing.
        macros_json_path: Optional override JSON macro registry path for testing.
    """
    if semantics is None:
      from ml_switcheroo.semantics.manager import SemanticsManager

      semantics = SemanticsManager()

    def reg_factory(idx: int) -> NvidiaSassRegister:
      """Construct an NvidiaSassRegister (`R{idx}`) for a physical register index.

      Args:
          idx: Zero-based physical register index.

      Returns:
          Constructed NvidiaSassRegister CST node.
      """
      return NvidiaSassRegister(name=f"R{idx}")

    allocator = GenericRegisterAllocator(
      MAX_REGISTERS,
      reg_factory,
      reserved_ids=SASS_RESERVED_ABI_IDS,
      abi_input_ids=SASS_ABI_INPUT_IDS,
    )

    super().__init__(
      semantics=semantics,
      allocator=allocator,
      macros_yaml_path=macros_yaml_path,
      macros_json_path=macros_json_path,
      macro_module=sass_macros,
      manifest_name="nvidia_sass_macros",
    )

  @override
  def _handle_custom_opcode(
    self,
    opcode: str,
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[NvidiaSassRegister] = (),
  ) -> list[NvidiaSassNode] | None:
    """Handle ``Macro.<Name>`` directives and comment-prefixed SASS opcodes.

    Args:
        opcode: Resolved SASS opcode string.
        node_id: Logical node identifier.
        node_attrs: Logical node attributes dictionary.
        input_regs: Resolved incoming source register operands.

    Returns:
        List of emitted ``NvidiaSassNode`` instances if handled, or ``None`` for standard ALU emission.
    """
    clean_macro: str | None = None
    if opcode.startswith("// Macro."):
      clean_macro = opcode[len("// Macro.") :].strip()
    elif opcode.startswith("Macro."):
      clean_macro = opcode[len("Macro.") :].strip()

    if clean_macro:
      expander = self.macro_registry.get(clean_macro) or self.macro_registry.get(clean_macro.lower())
      if expander is not None:
        return self._invoke_macro_expander(expander, node_id, node_attrs, input_regs)
      out: list[NvidiaSassNode] = []
      self._emit_unmapped_escape_hatch(out, clean_macro, node_id)
      return out

    if opcode.startswith("//"):
      out_cmt: list[NvidiaSassNode] = []
      self._emit_unmapped_escape_hatch(out_cmt, opcode, node_id)
      return out_cmt

    return None

  @override
  def _convert_instruction_to_py(self, inst: IsaInstruction) -> cst.SimpleStatementLine:
    """Convert a single NvidiaSassInstruction into a Python assignment or expression statement.

    Args:
        inst: The NvidiaSassInstruction CST node to convert.

    Returns:
        LibCST SimpleStatementLine invoking `nvidia_sass.<opcode>(...)`.
    """
    if not inst.operands:
      call = self._make_call(inst.opcode, [])
      return cst.SimpleStatementLine(body=[cst.Expr(value=call)])

    dest: IsaNode | None = None
    srcs: list[IsaNode] = []

    is_store = inst.opcode.startswith("ST")
    is_branch = inst.opcode in ["BRA", "BRX", "EXIT", "RET"]
    is_nop = inst.opcode == "NOP"

    if is_store or is_branch or is_nop:
      srcs = list(inst.operands)
    else:
      dest = inst.operands[0]
      srcs = list(inst.operands[1:])

    arg_nodes = [cst.Arg(value=self._convert_operand_to_py(op)) for op in srcs]
    predicate = inst.predicate if isinstance(inst, NvidiaSassInstruction) else None
    if predicate:
      arg_nodes.append(cst.Arg(keyword=cst.Name("predicate"), value=cst.SimpleString(f"'{predicate}'")))

    call = self._make_call(inst.opcode, arg_nodes)

    if dest:
      target_name = dest.name if isinstance(dest, NvidiaSassRegister) else str(dest)
      if not target_name.isidentifier():
        return cst.SimpleStatementLine(body=[cst.Expr(value=call)])
      assign = cst.Assign(targets=[cst.AssignTarget(target=cst.Name(target_name))], value=call)
      return cst.SimpleStatementLine(body=[assign])
    return cst.SimpleStatementLine(body=[cst.Expr(value=call)])

  @override
  def _convert_operand_to_py(self, op: IsaNode) -> cst.BaseExpression:
    """Convert an NvidiaSassOperand into a Python LibCST expression node.

    Args:
        op: The NvidiaSassOperand to convert.

    Returns:
        Corresponding LibCST Integer, Float, Name, or SimpleString expression.
    """
    if isinstance(op, NvidiaSassImmediate):
      return super()._convert_operand_to_py(op)

    raw = str(op)
    if raw.isalnum() and not raw.isdigit():
      return cst.Name(raw)
    return cst.SimpleString(f"'{raw}'")
