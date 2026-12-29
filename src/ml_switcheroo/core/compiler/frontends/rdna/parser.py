"""Parser for the AMD RDNA / AMDHSA frontend.

Provides ``RdnaParser``, built on the table-driven :mod:`ml_switcheroo.core.compiler.isa.parser`
infrastructure to convert AMD RDNA / GCN / `llvm-objdump -d` / AMDHSA Code Object v5 assembly
text into a trivia-preserving Concrete Syntax Tree.
"""

from __future__ import annotations

import re
import typing

from lark import Token, Transformer, Tree
from lark.lexer import Lexer
from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.rdna.cst import (
  RdnaAGPR,
  RdnaComment,
  RdnaDirective,
  RdnaDualInstruction,
  RdnaImmediate,
  RdnaInstruction,
  RdnaLabel,
  RdnaLabelRef,
  RdnaMemory,
  RdnaMetadataBlock,
  RdnaModifier,
  RdnaModule,
  RdnaNode,
  RdnaOperand,
  RdnaSGPR,
  RdnaSpecialReg,
  RdnaVGPR,
)
from ml_switcheroo.core.compiler.isa.parser import (
  IsaChild,
  IsaDialectSpec,
  IsaLexer,
  IsaParser,
  IsaToken,
  IsaTransformerBase,
)
from ml_switcheroo.core.compiler.isa.parser import (
  get_trivia as _get_trivia,
)
from ml_switcheroo.core.compiler.isa.parser import (
  tok_val as _tok_val,
)
from ml_switcheroo.core.cst.base import Trivia
from ml_switcheroo.exceptions import SyntaxParseError

_SPECIAL_REG_IDENTIFIERS: frozenset[str] = frozenset(
  {
    "vcc",
    "vcc_lo",
    "vcc_hi",
    "exec",
    "exec_lo",
    "exec_hi",
    "scc",
    "m0",
    "null",
    "shared_base",
    "private_base",
  }
)

_BARE_MODIFIER_KEYWORDS: frozenset[str] = frozenset(
  {
    "off",
    "glc",
    "slc",
    "dlc",
    "clamp",
    "gds",
    "lds",
    "tfe",
    "nv",
    "nt",
    "sc0",
    "sc1",
    "mul2",
    "mul4",
    "div2",
  }
)

_OBJDUMP_LABEL_RE = re.compile(r"^\s*[0-9a-fA-F]{8,16}\s+<([a-zA-Z0-9_\.$]+)>:\s*$")
_OBJDUMP_BANNER_RE = re.compile(r"^\s*(?:Disassembly of section\s+.+:|.+:\s+file format\s+elf64-amdgpu.*)$")

TOKEN_REGEX: tuple[tuple[str, str], ...] = (
  ("BLOCK_COMMENT", r"/\*[\s\S]*?\*/"),
  ("COMMENT", r"(?:;|//)[^\x0a]*"),
  ("WS", "[\x20\x09\x0c\x0d\x0a]+"),
  ("DOUBLE_COLON", r"::"),
  ("HEX_NUMBER", r"0x[0-9a-fA-F]+"),
  ("NUMBER", r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"),
  ("STRING", '"(?:[^"\\x5c]|\\x5c.)*"'),
  ("AT_IDENT", r"@[a-zA-Z_][a-zA-Z0-9_]*"),
  ("HASH_IDENT", r"#[a-zA-Z_][a-zA-Z0-9_]*"),
  ("REG_IDENTIFIER", r"(?:ttmp|[sva])(?:\[\d+:\d+\]|\d+)"),
  ("MODIFIER", r"[a-zA-Z_][a-zA-Z0-9_\.]*(?::(?:\[[^\]]+\]|[^,\s\];/]+)|\([^)\s]*\))"),
  ("IDENTIFIER", r"[a-zA-Z_][a-zA-Z0-9_\.]*"),
  ("PUNCTUATION", r"[:,\[\]\+\-\(\)\.\|&]"),
  ("MISMATCH", r"."),
)

PUNCTUATION_MAP: dict[str, str] = {
  ";": "SEMI",
  ":": "COLON",
  ",": "COMMA",
  ".": "DOT",
  "[": "LBRACK",
  "]": "RBRACK",
  "+": "PLUS",
  "-": "MINUS",
  "(": "LPAREN",
  ")": "RPAREN",
  "|": "PIPE",
  "&": "AMP",
}

GRAMMAR: str = r"""
    ?start: module
    module: statement* [EOF_TRIVIA]

    ?statement: dual_instruction | instruction | directive | label | comment_stmt

    comment_stmt: COMMENT

    directive: DOT IDENTIFIER [directive_params]
    directive_params: param_list
    param_list: directive_param ([COMMA] directive_param)*
    ?directive_param: IDENTIFIER
                    | AT_IDENT
                    | HASH_IDENT
                    | DOT IDENTIFIER MINUS IDENTIFIER -> sym_diff_param
                    | DOT IDENTIFIER -> dot_ident_param
                    | NUMBER
                    | HEX_NUMBER
                    | MINUS NUMBER
                    | MINUS HEX_NUMBER
                    | PLUS NUMBER
                    | PLUS HEX_NUMBER
                    | MODIFIER
                    | STRING

    label: IDENTIFIER COLON
         | DOT IDENTIFIER COLON -> dot_label

    dual_instruction: instruction DOUBLE_COLON instruction

    instruction: IDENTIFIER [operands [trailing_modifiers]]

    trailing_modifiers: ([AMP] trailing_mod)+
    ?trailing_mod: MODIFIER -> modifier
                 | IDENTIFIER -> trailing_ident_mod

    operands: operand (COMMA operand)*

    ?operand: memory
            | modified_reg
            | register
            | immediate
            | MODIFIER -> modifier
            | IDENTIFIER -> ident_or_modifier

    modified_reg: PIPE reg_or_special PIPE -> abs_reg
                | MINUS PIPE reg_or_special PIPE -> neg_abs_reg
                | MINUS reg_or_special -> neg_reg

    ?reg_or_special: register | IDENTIFIER -> ident_or_modifier

    memory: LBRACK register RBRACK -> mem_reg
          | LBRACK register PLUS immediate RBRACK -> mem_reg_pos
          | LBRACK register MINUS immediate RBRACK -> mem_reg_neg

    register: REG_IDENTIFIER

    immediate: NUMBER -> imm_num
             | HEX_NUMBER -> imm_hex
             | MINUS NUMBER -> neg_num
             | MINUS HEX_NUMBER -> neg_hex
             | PLUS NUMBER -> pos_num
             | PLUS HEX_NUMBER -> pos_hex

    SEMI: ";"
    COLON: ":"
    DOUBLE_COLON: "::"
    COMMA: ","
    DOT: "."
    LBRACK: "["
    RBRACK: "]"
    LPAREN: "("
    RPAREN: ")"
    PLUS: "+"
    MINUS: "-"
    PIPE: "|"
    AMP: "&"

    IDENTIFIER: /.+/
    AT_IDENT: /.+/
    HASH_IDENT: /.+/
    REG_IDENTIFIER: /.+/
    NUMBER: /.+/
    HEX_NUMBER: /.+/
    STRING: /.+/
    COMMENT: /.+/
    MODIFIER: /.+/
    EOF_TRIVIA: /.*/
"""

RDNA_SPEC = IsaDialectSpec(
  token_regex=TOKEN_REGEX,
  punctuation_map=PUNCTUATION_MAP,
  grammar=GRAMMAR,
  emit_eof_trivia=True,
  line_by_line=True,
)

tok_regex: str = RDNA_SPEC.compiled_regex
RdnaChild: typing.TypeAlias = IsaChild


class RdnaToken(IsaToken):
  """Custom RDNA token carrying leading trivia."""

  __slots__ = ()


class RdnaLexer(IsaLexer[RdnaToken]):
  """Table-driven Lark lexer for AMD RDNA preserving trivia.

  Attributes:
      SPEC: AMD RDNA lexical and grammar dialect specification (`typing.ClassVar[IsaDialectSpec]`).
  """

  SPEC: typing.ClassVar[IsaDialectSpec] = RDNA_SPEC

  @override
  def _make_token(self, kind: str, value: str, leading: list[Trivia]) -> RdnaToken:
    """Create an ``RdnaToken`` with attached ``leading`` trivia.

    Args:
        kind: Token terminal type name.
        value: Matched token substring.
        leading: Leading trivia items.

    Returns:
        Constructed `RdnaToken` instance.
    """
    tok = RdnaToken(kind, value)
    tok.leading_trivia = list(leading)
    return tok


def _apply_vop3_flags(
  operand: RdnaChild,
  *,
  leading: list[Trivia],
  negated: bool,
  absolute: bool,
) -> RdnaOperand:
  """Attach VOP3 `negated` / `absolute` flags and `leading` trivia onto a parsed register operand.

  Args:
      operand: Parsed register or special-register CST node.
      leading: Leading trivia captured from the prefix `-` or `|` token.
      negated: Whether VOP3 negation (`-`) is present.
      absolute: Whether VOP3 absolute value (`|...|`) is present.

  Returns:
      Updated `RdnaOperand` carrying VOP3 source modifiers.
  """
  if isinstance(operand, (RdnaVGPR, RdnaSGPR, RdnaAGPR, RdnaSpecialReg)):
    return operand.model_copy(
      update={
        "leading_trivia": leading,
        "negated": negated or operand.negated,
        "absolute": absolute or operand.absolute,
      }
    )
  raw_name = operand.to_text().strip() if isinstance(operand, RdnaOperand) else _tok_val(operand).strip()
  return RdnaSpecialReg(name=raw_name, leading_trivia=leading, negated=negated, absolute=absolute)


class RdnaTransformer(
  IsaTransformerBase[
    RdnaNode,
    RdnaOperand,
    RdnaModule,
    RdnaComment,
    RdnaDirective,
    RdnaLabel,
    RdnaImmediate,
  ]
):
  """Transform parsed Lark trees into ``RdnaNode`` CST instances.

  Attributes:
      COMMENT_PREFIX_LEN: Comment prefix character count (`1` for `;`).
      STRIP_COMMENT_TEXT: Whether to strip leading/trailing whitespace from comment text (`bool`).
  """

  COMMENT_PREFIX_LEN: typing.ClassVar[int] = 1
  STRIP_COMMENT_TEXT: typing.ClassVar[bool] = False

  @override
  def _is_statement_node(self, value: IsaChild) -> typing.TypeGuard[RdnaNode]:
    """Check whether ``value`` is an ``RdnaNode``.

    Args:
        value: Candidate parse child.

    Returns:
        ``True`` if ``value`` is an ``RdnaNode``.
    """
    return isinstance(value, RdnaNode)

  @override
  def _is_operand_node(self, value: IsaChild) -> typing.TypeGuard[RdnaOperand]:
    """Check whether ``value`` is an ``RdnaOperand``.

    Args:
        value: Candidate parse child.

    Returns:
        ``True`` if ``value`` is an ``RdnaOperand``.
    """
    return isinstance(value, RdnaOperand)

  @override
  def _create_module(self, statements: list[RdnaNode], leading: list[Trivia]) -> RdnaModule:
    """Construct ``RdnaModule`` with ``statements`` and ``leading`` trivia.

    Args:
        statements: Parsed statement nodes.
        leading: Module leading trivia.

    Returns:
        Constructed `RdnaModule` node.
    """
    return RdnaModule(statements=statements, leading_trivia=leading)

  @override
  def _create_comment(self, text: str, leading: list[Trivia]) -> RdnaComment:
    """Construct ``RdnaComment`` with ``text`` and ``leading`` trivia.

    Args:
        text: Comment body text.
        leading: Leading trivia items.

    Returns:
        Constructed `RdnaComment` node.
    """
    return RdnaComment(text=text, leading_trivia=leading)

  @override
  def comment_stmt(self, children: typing.Sequence[IsaChild]) -> RdnaComment:
    """Transform a ``;`` or ``//`` comment token into an ``RdnaComment`` preserving prefix.

    Args:
        children: Single-element sequence containing the comment token.

    Returns:
        Constructed RDNA comment CST node.
    """
    raw_tok = _tok_val(children[0])
    leading = _get_trivia(children[0])
    if raw_tok.startswith("//"):
      return RdnaComment(text=raw_tok[2:], prefix="//", leading_trivia=leading)
    return self._create_comment(raw_tok[1:], leading)

  @override
  def _create_directive(self, name: str, params: list[str], leading: list[Trivia]) -> RdnaDirective:
    """Construct ``RdnaDirective`` with ``name``, ``params``, and ``leading`` trivia.

    Args:
        name: Directive identifier.
        params: Directive parameter strings.
        leading: Leading trivia items.

    Returns:
        Constructed `RdnaDirective` node.
    """
    return RdnaDirective(name=name, params=params, leading_trivia=leading)

  def dot_ident_param(self, children: typing.Sequence[RdnaChild]) -> str:
    """Collapse a `.name` directive parameter (e.g. `.rodata`) into a single string.

    Args:
        children: Dot token and identifier token.

    Returns:
        Dot-prefixed identifier string.
    """
    return f".{_tok_val(children[1])}"

  def sym_diff_param(self, children: typing.Sequence[RdnaChild]) -> str:
    """Collapse a `.Lfunc_end0-kernel` directive size expression into a single string.

    Args:
        children: Dot, end-label identifier, minus, and start-symbol identifier tokens.

    Returns:
        Formatted `.end-start` directive parameter string.
    """
    return f".{_tok_val(children[1])}-{_tok_val(children[3])}"

  @override
  def _create_label(self, name: str, leading: list[Trivia]) -> RdnaLabel:
    """Construct ``RdnaLabel`` with ``name`` and ``leading`` trivia.

    Args:
        name: Label identifier.
        leading: Leading trivia items.

    Returns:
        Constructed `RdnaLabel` node.
    """
    return RdnaLabel(name=name, leading_trivia=leading)

  def dot_label(self, children: typing.Sequence[RdnaChild]) -> RdnaLabel:
    """Transform a dot-prefixed local label (e.g. `.L_amdhsa_exit:`) into `RdnaLabel`.

    Args:
        children: Dot token, label identifier token, and colon token.

    Returns:
        Constructed `RdnaLabel` preserving the leading dot.
    """
    return RdnaLabel(name=f".{_tok_val(children[1])}", leading_trivia=_get_trivia(children[0]))

  @override
  def _create_immediate(self, value: int | float, is_hex: bool, leading: list[Trivia]) -> RdnaImmediate:
    """Construct ``RdnaImmediate`` with ``value``, ``is_hex``, and ``leading`` trivia.

    Args:
        value: Numeric immediate value.
        is_hex: Hexadecimal formatting flag.
        leading: Leading trivia items.

    Returns:
        Constructed `RdnaImmediate` node.
    """
    return RdnaImmediate(value=value, is_hex=is_hex, leading_trivia=leading)

  def trailing_modifiers(self, children: typing.Sequence[RdnaChild]) -> list[RdnaModifier]:
    """Collect space-separated (or `&`-joined) trailing `RdnaModifier` nodes.

    Args:
        children: Parsed trailing modifier nodes and optional `&` separator tokens.

    Returns:
        Ordered list of `RdnaModifier` instances.
    """
    return [c for c in children if isinstance(c, RdnaModifier)]

  def trailing_ident_mod(self, children: typing.Sequence[RdnaChild]) -> RdnaModifier:
    """Transform a bare trailing identifier modifier (e.g. `glc`, `slc`, `clamp`) into `RdnaModifier`.

    Args:
        children: Single identifier token.

    Returns:
        Constructed `RdnaModifier`.
    """
    return RdnaModifier(name=_tok_val(children[0]), leading_trivia=_get_trivia(children[0]))

  def instruction(self, children: typing.Sequence[RdnaChild]) -> RdnaInstruction:
    """Transform an instruction line into ``RdnaInstruction``.

    Args:
        children: Opcode token, optional operand list, and optional trailing modifier list.

    Returns:
        Constructed `RdnaInstruction` CST node.
    """
    opcode = _tok_val(children[0])
    leading = _get_trivia(children[0])
    operands: list[RdnaOperand] = []
    trailing_mods: list[RdnaModifier] = []
    for extra in children[1:]:
      if isinstance(extra, list):
        if not operands:
          operands = [op for op in extra if isinstance(op, RdnaOperand)]
        else:
          trailing_mods.extend(m for m in extra if isinstance(m, RdnaModifier))
    return RdnaInstruction(opcode=opcode, operands=operands, modifiers=trailing_mods, leading_trivia=leading)

  def dual_instruction(self, children: typing.Sequence[RdnaChild]) -> RdnaDualInstruction:
    """Transform a VOPD `op_x :: op_y` production into `RdnaDualInstruction`.

    Args:
        children: Left `RdnaInstruction`, `::` token, and right `RdnaInstruction`.

    Returns:
        Constructed `RdnaDualInstruction` CST node.
    """
    raw_x = children[0]
    raw_y = children[2]
    op_x = raw_x if isinstance(raw_x, RdnaInstruction) else RdnaInstruction(opcode=str(raw_x))
    op_y = raw_y if isinstance(raw_y, RdnaInstruction) else RdnaInstruction(opcode=str(raw_y))
    leading = list(op_x.leading_trivia)
    clean_x = op_x.model_copy(update={"leading_trivia": []})
    clean_y = op_y.model_copy(update={"leading_trivia": []})
    return RdnaDualInstruction(op_x=clean_x, op_y=clean_y, leading_trivia=leading)

  def abs_reg(self, children: typing.Sequence[RdnaChild]) -> RdnaOperand:
    """Transform `|reg|` VOP3 absolute source modifier.

    Args:
        children: Opening pipe, register/special operand, and closing pipe.

    Returns:
        Modified `RdnaOperand` with `absolute=True`.
    """
    return _apply_vop3_flags(children[1], leading=_get_trivia(children[0]), negated=False, absolute=True)

  def neg_abs_reg(self, children: typing.Sequence[RdnaChild]) -> RdnaOperand:
    """Transform `-|reg|` VOP3 negated absolute source modifier.

    Args:
        children: Minus token, opening pipe, register/special operand, and closing pipe.

    Returns:
        Modified `RdnaOperand` with `negated=True` and `absolute=True`.
    """
    return _apply_vop3_flags(children[2], leading=_get_trivia(children[0]), negated=True, absolute=True)

  def neg_reg(self, children: typing.Sequence[RdnaChild]) -> RdnaOperand:
    """Transform `-reg` VOP3 negated source modifier.

    Args:
        children: Minus token and register/special operand.

    Returns:
        Modified `RdnaOperand` with `negated=True`.
    """
    return _apply_vop3_flags(children[1], leading=_get_trivia(children[0]), negated=True, absolute=False)

  def _make_memory(self, children: typing.Sequence[RdnaChild], sign: int) -> RdnaMemory:
    """Construct an ``RdnaMemory`` operand with zero or signed immediate offset.

    Args:
        children: Bracket, base register, and optional sign/immediate children.
        sign: ``0`` for zero offset, ``1`` for positive offset, or ``-1`` for negative offset.

    Returns:
        Constructed `RdnaMemory` CST node.
    """
    leading = _get_trivia(children[0])
    base = children[1]
    base_reg: RdnaSGPR | RdnaVGPR | RdnaAGPR | RdnaSpecialReg | str = (
      base if isinstance(base, (RdnaSGPR, RdnaVGPR, RdnaAGPR, RdnaSpecialReg)) else str(base)
    )
    if sign == 0:
      offset = 0
    else:
      imm = children[3]
      offset = sign * (int(imm.value) if isinstance(imm, RdnaImmediate) else 0)
    return RdnaMemory(base=base_reg, offset=offset, leading_trivia=leading)

  def mem_reg(self, children: typing.Sequence[RdnaChild]) -> RdnaMemory:
    """Transform bracketed register memory access ``[v0]``.

    Args:
        children: Bracket and register children.

    Returns:
        Memory operand with zero offset.
    """
    return self._make_memory(children, sign=0)

  def mem_reg_pos(self, children: typing.Sequence[RdnaChild]) -> RdnaMemory:
    """Transform bracketed register memory access with positive offset ``[v0 + 4]``.

    Args:
        children: Bracket, register, plus, and immediate children.

    Returns:
        Memory operand with positive offset.
    """
    return self._make_memory(children, sign=1)

  def mem_reg_neg(self, children: typing.Sequence[RdnaChild]) -> RdnaMemory:
    """Transform bracketed register memory access with negative offset ``[v0 - 4]``.

    Args:
        children: Bracket, register, minus, and immediate children.

    Returns:
        Memory operand with negative offset.
    """
    return self._make_memory(children, sign=-1)

  def register(self, children: typing.Sequence[RdnaChild]) -> RdnaSGPR | RdnaVGPR | RdnaAGPR | RdnaSpecialReg:
    """Transform an SGPR, VGPR, AGPR, or `ttmp` register or register range token.

    Args:
        children: Register identifier token.

    Returns:
        Parsed scalar, vector, accumulator, or trap-temporary register operand.

    Raises:
        SyntaxParseError: If the register token does not match SGPR/VGPR/AGPR/`ttmp` syntax.
    """
    leading = _get_trivia(children[0])
    val = _tok_val(children[0])

    if re.match(r"^ttmp(?:\[\d+:\d+\]|\d+)$", val) is not None:
      return RdnaSpecialReg(name=val, leading_trivia=leading)

    match = re.match(r"^([sva])(?:\[(\d+):(\d+)\]|(\d+))$", val)
    if match is None:
      raise SyntaxParseError(f"Invalid RDNA register operand: '{val}'")

    bank = match.group(1)
    if match.group(2) and match.group(3):
      start = int(match.group(2))
      count = int(match.group(3)) - start + 1
    else:
      start = int(match.group(4))
      count = 1

    if bank == "s":
      return RdnaSGPR(index=start, count=count, leading_trivia=leading)
    if bank == "a":
      return RdnaAGPR(index=start, count=count, leading_trivia=leading)
    return RdnaVGPR(index=start, count=count, leading_trivia=leading)

  def imm_num(self, children: typing.Sequence[RdnaChild]) -> RdnaImmediate:
    """Transform an unsigned decimal or floating-point immediate.

    Args:
        children: Decimal number token.

    Returns:
        Immediate operand CST node.
    """
    return self._parse_immediate(_tok_val(children[0]), leading=_get_trivia(children[0]), is_hex=False, sign=1)

  def imm_hex(self, children: typing.Sequence[RdnaChild]) -> RdnaImmediate:
    """Transform an unsigned hexadecimal immediate.

    Args:
        children: Hexadecimal number token.

    Returns:
        Hexadecimal immediate operand CST node.
    """
    return self._parse_immediate(_tok_val(children[0]), leading=_get_trivia(children[0]), is_hex=True, sign=1)

  def neg_num(self, children: typing.Sequence[RdnaChild]) -> RdnaImmediate:
    """Transform a negative decimal or floating-point immediate.

    Args:
        children: Minus token and decimal number token.

    Returns:
        Negative immediate operand CST node.
    """
    return self._parse_immediate(_tok_val(children[1]), leading=_get_trivia(children[0]), is_hex=False, sign=-1)

  def neg_hex(self, children: typing.Sequence[RdnaChild]) -> RdnaImmediate:
    """Transform a negative hexadecimal immediate.

    Args:
        children: Minus token and hexadecimal number token.

    Returns:
        Negative hexadecimal immediate operand CST node.
    """
    return self._parse_immediate(_tok_val(children[1]), leading=_get_trivia(children[0]), is_hex=True, sign=-1)

  def pos_num(self, children: typing.Sequence[RdnaChild]) -> RdnaImmediate:
    """Transform an explicit ``+`` decimal or floating-point immediate.

    Args:
        children: Plus token and decimal number token.

    Returns:
        Positive immediate operand CST node.
    """
    return self._parse_immediate(_tok_val(children[1]), leading=_get_trivia(children[0]), is_hex=False, sign=1)

  def pos_hex(self, children: typing.Sequence[RdnaChild]) -> RdnaImmediate:
    """Transform an explicit ``+`` hexadecimal immediate.

    Args:
        children: Plus token and hexadecimal number token.

    Returns:
        Positive hexadecimal immediate operand CST node.
    """
    return self._parse_immediate(_tok_val(children[1]), leading=_get_trivia(children[0]), is_hex=True, sign=1)

  def modifier(self, children: typing.Sequence[RdnaChild]) -> RdnaModifier:
    """Transform an instruction modifier token (e.g. ``offset:4``, ``op_sel:[1,0]``).

    Args:
        children: Modifier token.

    Returns:
        Modifier operand CST node.
    """
    return RdnaModifier(name=_tok_val(children[0]), leading_trivia=_get_trivia(children[0]))

  def ident_or_modifier(
    self,
    children: typing.Sequence[RdnaChild],
  ) -> RdnaModifier | RdnaSpecialReg | RdnaLabelRef:
    """Transform an identifier operand into `RdnaModifier`, `RdnaSpecialReg`, or `RdnaLabelRef`.

    Args:
        children: Identifier token.

    Returns:
        `RdnaModifier` for bare modifiers (`off`, `glc`, `slc`, `clamp`), `RdnaSpecialReg` for
        hardware special registers (`vcc_lo`, `exec`, `null`, `m0`, `scc`), else `RdnaLabelRef`.
    """
    leading = _get_trivia(children[0])
    val = _tok_val(children[0])
    low = val.lower()
    if low in _BARE_MODIFIER_KEYWORDS:
      return RdnaModifier(name=val, leading_trivia=leading)
    if low in _SPECIAL_REG_IDENTIFIERS:
      return RdnaSpecialReg(name=val, leading_trivia=leading)
    return RdnaLabelRef(name=val, leading_trivia=leading)


_METADATA_BLOCK_PAIRS: dict[str, tuple[str, str]] = {
  ".amdhsa_kernel": ("amdhsa_kernel", ".end_amdhsa_kernel"),
  ".amdgpu_metadata": ("amdgpu_metadata", ".end_amdgpu_metadata"),
}


class RdnaParser(IsaParser[RdnaModule, RdnaNode]):
  """Facade for parsing AMD RDNA / AMDHSA / `llvm-objdump` source text into ``RdnaModule`` CSTs.

  Attributes:
      SPEC: AMD RDNA lexical and grammar dialect specification (`typing.ClassVar[IsaDialectSpec]`).
      LEXER_CLS: Lexer class bound to Lark Earley construction (`typing.ClassVar[type[Lexer]]`).
  """

  SPEC: typing.ClassVar[IsaDialectSpec] = RDNA_SPEC
  LEXER_CLS: typing.ClassVar[type[Lexer]] = RdnaLexer

  @override
  def _build_transformer(self) -> Transformer[Token, RdnaNode]:
    """Instantiate ``RdnaTransformer``.

    Returns:
        Dialect transformer instance.
    """
    return RdnaTransformer()

  @override
  def _empty_module(self, statements: list[RdnaNode] | None = None) -> RdnaModule:
    """Construct an ``RdnaModule``.

    Args:
        statements: Optional parsed statements.

    Returns:
        Constructed `RdnaModule` node.
    """
    return RdnaModule(statements=statements)

  @override
  def _validate_module(self, node: RdnaNode | Tree[Token]) -> tuple[RdnaModule, list[RdnaNode]]:
    """Validate that Lark reduction produced an ``RdnaModule``.

    Args:
        node: Root object produced by ``RdnaTransformer``.

    Returns:
        Validated module and its statement list.

    Raises:
        SyntaxParseError: If ``node`` is not an ``RdnaModule``.
    """
    if not isinstance(node, RdnaModule):
      raise SyntaxParseError(f"Expected RdnaModule root, got {type(node).__name__}")
    return node, list(node.statements)

  def _try_consume_metadata_block(
    self,
    lines: list[str],
    start_idx: int,
  ) -> tuple[RdnaMetadataBlock, int] | None:
    """Consume a multi-line `.amdhsa_kernel` or `.amdgpu_metadata` block starting at `start_idx`.

    Args:
        lines: Source lines split with line endings preserved.
        start_idx: Current 0-based line cursor.

    Returns:
        Pair `(RdnaMetadataBlock, next_line_idx)` if `lines[start_idx]` opens a metadata block, else `None`.

    Raises:
        SyntaxParseError: If the opened metadata block reaches EOF without its closing `.end_*` directive.
    """
    stripped = lines[start_idx].strip()
    first_tok = stripped.split()[0] if stripped else ""
    pair = _METADATA_BLOCK_PAIRS.get(first_tok)
    if pair is None:
      return None

    dir_name, close_tok = pair
    header = lines[start_idx].rstrip("\r\n")
    body: list[str] = []
    cursor = start_idx + 1
    while cursor < len(lines):
      cand = lines[cursor].rstrip("\r\n")
      if cand.strip() == close_tok:
        trailing = [Trivia("\n")] if lines[cursor].endswith("\n") else []
        block = RdnaMetadataBlock(
          directive_name=dir_name,
          header_line=header,
          body_lines=body,
          footer_line=cand,
          trailing_trivia=trailing,
        )
        return block, cursor + 1
      body.append(cand)
      cursor += 1
    raise SyntaxParseError(f"Unclosed AMDHSA metadata block '{first_tok}'; expected '{close_tok}'.")

  def _parse_plain_buffer(self, plain_lines: list[str]) -> list[RdnaNode]:
    """Delegate a contiguous span of plain RDNA lines to `IsaParser.parse`.

    Args:
        plain_lines: Contiguous lines containing no metadata blocks or `llvm-objdump` headers.

    Returns:
        Parsed `RdnaNode` list produced by `super().parse()`.
    """
    saved_code = self.code
    try:
      self.code = "".join(plain_lines)
      return list(super().parse().statements)
    finally:
      self.code = saved_code

  @override
  def parse(self) -> RdnaModule:
    """Parse ``self.code`` into an ``RdnaModule`` CST supporting AMDHSA blocks and `llvm-objdump -d`.

    Returns:
        Parsed `RdnaModule` CST root node.

    Raises:
        SyntaxParseError: If ``self.code`` contains invalid assembly syntax or unclosed blocks.
    """
    if not self.code.strip():
      return super().parse()

    lines = self.code.splitlines(keepends=True)
    statements: list[RdnaNode] = []
    plain_buf: list[str] = []
    open_comments = 0
    idx = 0
    while idx < len(lines):
      line = lines[idx]
      if open_comments == 0:
        meta_res = self._try_consume_metadata_block(lines, idx)
        if meta_res is not None:
          statements.extend(self._parse_plain_buffer(plain_buf))
          plain_buf = []
          meta_node, idx = meta_res
          statements.append(meta_node)
          continue

        raw_no_nl = line.rstrip("\r\n")
        m_lbl = _OBJDUMP_LABEL_RE.match(raw_no_nl)
        if m_lbl is not None:
          statements.extend(self._parse_plain_buffer(plain_buf))
          plain_buf = []
          trail = [Trivia("\n")] if line.endswith("\n") else []
          statements.append(RdnaLabel(name=m_lbl.group(1), trailing_trivia=trail))
          idx += 1
          continue
        if _OBJDUMP_BANNER_RE.match(raw_no_nl) is not None:
          statements.extend(self._parse_plain_buffer(plain_buf))
          plain_buf = []
          trail_b = [Trivia("\n")] if line.endswith("\n") else []
          statements.append(RdnaComment(text=f" {raw_no_nl.strip()}", trailing_trivia=trail_b))
          idx += 1
          continue

      plain_buf.append(line)
      open_comments = max(0, open_comments + line.count("/*") - line.count("*/"))
      idx += 1

    statements.extend(self._parse_plain_buffer(plain_buf))
    return self._empty_module(statements)


__all__ = [
  "RdnaAGPR",
  "RdnaComment",
  "RdnaDirective",
  "RdnaDualInstruction",
  "RdnaImmediate",
  "RdnaInstruction",
  "RdnaLabel",
  "RdnaLabelRef",
  "RdnaLexer",
  "RdnaMemory",
  "RdnaMetadataBlock",
  "RdnaModifier",
  "RdnaModule",
  "RdnaNode",
  "RdnaOperand",
  "RdnaParser",
  "RdnaSGPR",
  "RdnaSpecialReg",
  "RdnaToken",
  "RdnaTransformer",
  "RdnaVGPR",
  "Trivia",
  "_get_trivia",
]
