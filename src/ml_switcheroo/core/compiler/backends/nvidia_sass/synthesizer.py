"""NVIDIA_SASS Synthesizer.

Provides the middle-end lowering from `ProvenGraph[AcyclicSortedPhase]` into hardware-legal
NVIDIA SASS CST nodes (`sm_80` - `sm_100`), canonicalizing pseudo-opcodes (`FABS` -> `FADD |Ra|`,
`FMAX` -> `FMNMX !PT`, `FSUB` -> `FADD -Rb`), enforcing 3/4-operand ALU arity, and upgrading
warp-level `LayerNorm`, `RMSNorm`, `Softmax`, `SiLU`, and `LeakyReLU` expansions.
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
  NvidiaSassPredicate,
  NvidiaSassRegister,
)
from ml_switcheroo.core.compiler.frontends.nvidia_sass.parser import NvidiaSassParser
from ml_switcheroo.core.compiler.isa.allocator import GenericRegisterAllocator
from ml_switcheroo.core.compiler.isa.cst import (
  IsaComment,
  IsaImmediate,
  IsaInstruction,
  IsaLabel,
  IsaNode,
)
from ml_switcheroo.core.compiler.isa.synthesizer import IsaSynthesizer, MacroExpansionCallable
from ml_switcheroo.core.rewriter.context import SemanticsProtocol
from ml_switcheroo.exceptions import SyntaxParseError

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

MAX_REGISTERS = 255
# R0 = threadIdx, R1 = stack ptr (c[0x0][0x28]), R2:R3 = 64-bit scratch/output pair, R4:R5 & R6:R7 = even 64-bit ABI pairs
SASS_RESERVED_ABI_IDS: frozenset[int] = frozenset(range(8))
SASS_ABI_INPUT_IDS: tuple[int, ...] = (4, 6)

_PSEUDO_ALU_OPCODES: frozenset[str] = frozenset({"FABS", "FNEG", "FSUB", "FMAX", "FMIN", "FADD", "FMUL"})
_INLINE_ALU_MACROS: dict[str, str] = {"abs": "FABS", "neg": "FNEG", "sub": "FSUB"}

_UPGRADED_MACRO_OVERRIDES: dict[str, str] = {
  "LayerNorm": "expand_layernorm",
  "layernorm": "expand_layernorm",
  "RMSNorm": "expand_rmsnorm",
  "rmsnorm": "expand_rmsnorm",
  "Softmax": "expand_softmax",
  "softmax": "expand_softmax",
  "SiLU": "expand_silu",
  "silu": "expand_silu",
  "Swish": "expand_silu",
  "swish": "expand_silu",
  "LeakyReLU": "expand_leakyrelu",
  "leaky_relu": "expand_leakyrelu",
}


class NvidiaSassSynthesizer(IsaSynthesizer[NvidiaSassNode, NvidiaSassRegister]):
  """NVIDIA SASS Synthesizer inherited from unified base.

  Attributes:
      TARGET_NAME: Target dialect identifier (`'nvidia_sass'`).
      ORPHAN_PREFIX: Dialect prefix used by `NvidiaSassLifter` for raw SASS instructions (`'asm'`).
      COMMENT_CLS: Comment CST class.
      INSTRUCTION_CLS: Instruction CST class.
      LABEL_CLS: Label CST class.
      IMMEDIATE_CLS: Immediate CST class.
      LABEL_COMMENT_PREFIX: Prefix used when lifting labels to Python comments.
      EMIT_BEGIN_END_COMMENTS_IN_PY: Whether `BEGIN`/`END` block comments emit in Python lifting.
      target_arch: Target NVIDIA SM architecture (`'sm_80'`, `'sm_89'`, `'sm_90'`, `'sm_100'`).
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
    target_arch: str = "sm_80",
  ) -> None:
    """Initialize the NVIDIA SASS synthesizer with a 255-register allocator and SASS macros.

    Args:
        semantics: ``SemanticsManager`` instance used to resolve operation variants.
        macros_yaml_path: Optional override YAML macro registry path for testing.
        macros_json_path: Optional override JSON macro registry path for testing.
        target_arch: Target NVIDIA SM microarchitecture (default `'sm_80'`).
    """
    if semantics is None:
      from ml_switcheroo.semantics.manager import SemanticsManager

      semantics = SemanticsManager()

    self.target_arch: str = target_arch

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
    if not macros_yaml_path and not macros_json_path and self.macro_registry:
      for op_key, fn_name in _UPGRADED_MACRO_OVERRIDES.items():
        candidate = {
          "expand_layernorm": sass_macros.expand_layernorm,
          "expand_rmsnorm": sass_macros.expand_rmsnorm,
          "expand_softmax": sass_macros.expand_softmax,
          "expand_silu": sass_macros.expand_silu,
          "expand_leakyrelu": sass_macros.expand_leakyrelu,
        }[fn_name]
        self.macro_registry[op_key] = candidate

  def _try_restore_orphan_operands(
    self,
    opcode: str,
    node_attrs: typing.Mapping[str, AttributeValue],
  ) -> list[NvidiaSassNode] | None:
    """Rehydrate original operands for lifted `asm.<OP>` orphan nodes carrying `arg_0..arg_k` metadata.

    Args:
        opcode: Raw SASS opcode string.
        node_attrs: Node attribute mapping potentially carrying `arg_0`, `arg_1`, etc.

    Returns:
        Single-element list containing the rehydrated `NvidiaSassInstruction`, or `None`.
    """
    arg_tokens: list[str] = []
    idx = 0
    while f"arg_{idx}" in node_attrs:
      arg_tokens.append(str(node_attrs[f"arg_{idx}"]).strip().strip("'\""))
      idx += 1
    if not arg_tokens:
      return None
    line = f"{opcode} {', '.join(arg_tokens)};"
    try:
      parsed = NvidiaSassParser(line).parse()
    except SyntaxParseError:
      return None
    insts = [s for s in parsed.statements if isinstance(s, NvidiaSassInstruction)]
    if len(insts) == 1 and insts[0].opcode.upper() not in ("FABS", "FMAX", "FMIN", "FSUB", "FNEG"):
      return [insts[0]]
    return None

  def _legalize_pseudo_or_short_alu(
    self,
    opcode: str,
    node_id: str,
    input_regs: typing.Sequence[NvidiaSassRegister],
  ) -> list[NvidiaSassNode] | None:
    """Canonicalize pseudo-SASS opcodes (`FABS`, `FMAX`, `FSUB`) and pad under-saturated binary ALU arity.

    Args:
        opcode: Candidate SASS opcode string.
        node_id: Logical node identifier for destination GPR lookup.
        input_regs: Incoming source GPR operands.

    Returns:
        Single-element list of legal `NvidiaSassInstruction` if rewritten, else `None`.
    """
    up = opcode.upper()
    if up not in _PSEUDO_ALU_OPCODES:
      return None
    if up in ("FADD", "FMUL") and len(input_regs) >= 2:
      return None

    dst = self.allocator.get_register(node_id)
    rz = NvidiaSassRegister(name="RZ")
    ra = input_regs[0] if input_regs else NvidiaSassRegister(name="R4")

    if up == "FABS":
      return [NvidiaSassInstruction(opcode="FADD", operands=[dst, rz, NvidiaSassRegister(name=ra.name, absolute=True)])]
    if up == "FNEG":
      return [NvidiaSassInstruction(opcode="FADD", operands=[dst, rz, NvidiaSassRegister(name=ra.name, negated=True)])]
    if up == "FSUB":
      rb = input_regs[1] if len(input_regs) > 1 else rz
      return [NvidiaSassInstruction(opcode="FADD", operands=[dst, ra, NvidiaSassRegister(name=rb.name, negated=True)])]
    if up in ("FMAX", "FMIN"):
      rb = input_regs[1] if len(input_regs) > 1 else rz
      sel = NvidiaSassPredicate(name="PT", negated=(up == "FMAX"), is_guard=False)
      return [NvidiaSassInstruction(opcode="FMNMX", operands=[dst, ra, rb, sel])]
    if up == "FADD":
      src0 = input_regs[0] if input_regs else rz
      return [NvidiaSassInstruction(opcode="FADD", operands=[dst, src0, rz])]
    src0_mul = input_regs[0] if input_regs else rz
    return [NvidiaSassInstruction(opcode="FMUL", operands=[dst, src0_mul, NvidiaSassImmediate(value=1.0)])]

  @override
  def _invoke_macro_expander(
    self,
    expander: MacroExpansionCallable[NvidiaSassRegister, NvidiaSassNode],
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[NvidiaSassRegister],
  ) -> list[NvidiaSassNode]:
    """Invoke a SASS macro expander with `sm_arch` defaulted from `self.target_arch`.

    Args:
        expander: Macro expansion callable.
        node_id: Logical node identifier.
        node_attrs: Logical node attributes dictionary.
        input_regs: Resolved incoming source register operands.

    Returns:
        List of synthesized `NvidiaSassNode` elements.
    """
    merged_attrs: dict[str, AttributeValue] = {"sm_arch": self.target_arch, **dict(node_attrs)}
    return super()._invoke_macro_expander(expander, node_id, merged_attrs, input_regs)

  @override
  def _handle_custom_opcode(
    self,
    opcode: str,
    node_id: str,
    node_attrs: typing.Mapping[str, AttributeValue],
    input_regs: typing.Sequence[NvidiaSassRegister] = (),
  ) -> list[NvidiaSassNode] | None:
    """Handle ``Macro.<Name>`` directives, orphan rehydration, and pseudo-SASS ALU canonicalization.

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
      inline_pseudo = _INLINE_ALU_MACROS.get(clean_macro.lower())
      if inline_pseudo is not None:
        return self._legalize_pseudo_or_short_alu(inline_pseudo, node_id, input_regs)
      expander = self.macro_registry.get(clean_macro) or self.macro_registry.get(clean_macro.lower())
      if expander is not None:
        merged_attrs: dict[str, AttributeValue] = {"sm_arch": self.target_arch, **dict(node_attrs)}
        return self._invoke_macro_expander(expander, node_id, merged_attrs, input_regs)
      out: list[NvidiaSassNode] = []
      self._emit_unmapped_escape_hatch(out, clean_macro, node_id)
      return out

    if opcode.startswith("//"):
      out_cmt: list[NvidiaSassNode] = []
      self._emit_unmapped_escape_hatch(out_cmt, opcode, node_id)
      return out_cmt

    if " " in opcode:
      return None

    if not input_regs and "arg_0" not in node_attrs and opcode.upper() in ("EXIT", "RET", "NOP"):
      return [NvidiaSassInstruction(opcode=opcode.upper(), operands=[])]

    if not input_regs and "arg_0" in node_attrs:
      restored = self._try_restore_orphan_operands(opcode, node_attrs)
      if restored is not None:
        _ = self.allocator.get_register(node_id)
        return restored

    return self._legalize_pseudo_or_short_alu(opcode, node_id, input_regs)

  @override
  def _convert_instruction_to_py(self, inst: IsaInstruction) -> cst.SimpleStatementLine:
    """Convert a single NvidiaSassInstruction into a Python assignment or expression statement.

    Args:
        inst: The NvidiaSassInstruction CST node to convert.

    Returns:
        LibCST SimpleStatementLine invoking `nvidia_sass.<opcode>(...)`.
    """
    safe_opcode = inst.opcode.replace(".", "_")
    if not inst.operands:
      call = self._make_call(safe_opcode, [])
      return cst.SimpleStatementLine(body=[cst.Expr(value=call)])

    dest: IsaNode | None = None
    srcs: list[IsaNode] = []

    is_store = inst.opcode.startswith(("ST", "UTMASTG", "LDGSTS", "MBARRIER", "DEPBAR", "WARPGROUP", "FENCE", "BAR"))
    is_branch = inst.opcode.split(".")[0] in ("BRA", "BRX", "EXIT", "RET", "BSSY", "BSYNC", "WARPSYNC", "YIELD")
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

    call = self._make_call(safe_opcode, arg_nodes)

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
