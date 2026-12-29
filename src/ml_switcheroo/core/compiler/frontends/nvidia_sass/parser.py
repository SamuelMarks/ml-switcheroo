"""NVIDIA_SASS Parser Implementation.

Provides ``NvidiaSassParser``, built on the table-driven :mod:`ml_switcheroo.core.compiler.isa.parser`
infrastructure to convert real `nvdisasm` / `cuobjdump --dump-sass` and synthesized NVIDIA SASS
assembly text into a trivia-preserving Concrete Syntax Tree.
"""

import re
import typing

from lark import Token, Transformer, Tree
from lark.lexer import Lexer
from typing_extensions import override

from ml_switcheroo.core.compiler.frontends.nvidia_sass.cst import (
  NvidiaSassComment,
  NvidiaSassControlCode,
  NvidiaSassDirective,
  NvidiaSassFunctionHeader,
  NvidiaSassImmediate,
  NvidiaSassInstruction,
  NvidiaSassLabel,
  NvidiaSassLabelRef,
  NvidiaSassMemory,
  NvidiaSassModule,
  NvidiaSassNode,
  NvidiaSassOperand,
  NvidiaSassPredicate,
  NvidiaSassRegister,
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

_REG_MODE_SUFFIXES: tuple[str, ...] = (".64", ".X4", ".X8", ".X16", ".H0", ".H1", ".B0", ".B1", ".B2", ".B3")
_PC_COMMENT_RE = re.compile(r"^/\*\s*([0-9a-fA-F]{4,8})\s*\*/$")

TOKEN_REGEX: tuple[tuple[str, str], ...] = (
  ("BLOCK_COMMENT", r"/\*[\s\S]*?\*/"),
  ("COMMENT", "//[^\x0a]*"),
  ("WS", "[\x20\x09\x0c\x0d\x0a]+"),
  ("CONTROL_CODE", r"\[B[0-5\-]{6}:R[0-5\-]:W[0-5\-]:[Y\-]:S\d{2}\]|\{!\d+(?:,[A-Za-z0-9_]+)*\}"),
  ("FUNC_HEADER", r"Function\s*:\s*[a-zA-Z_][a-zA-Z0-9_\.$]*"),
  ("DOT_LABEL", r"\.[a-zA-Z_][a-zA-Z0-9_\.$]*(?=\s*:)"),
  ("BRANCH_TARGET", r"`\([a-zA-Z_\.][a-zA-Z0-9_\.$]*\)"),
  ("HEX_NUMBER", r"-?0x[0-9a-fA-F]+"),
  ("NUMBER", r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"),
  ("STRING", '"(?:[^"\\x5c]|\\x5c.)*"'),
  (
    "REG_IDENTIFIER",
    r"(?:-\||\|-|-|\|)*(?:SR_[A-Za-z0-9_\.]+|U?R(?:\d+|Z)|RZS|UPT|PT|TMEM\d+|B(?:1[0-5]|\d))"
    r"(?:\.(?:64|reuse|X4|X8|X16|H0|H1|B0|B1|B2|B3))*\|?(?![a-zA-Z0-9_])",
  ),
  ("IDENTIFIER", r"[a-zA-Z_][a-zA-Z0-9_\.$]*"),
  ("PUNCTUATION", r"[;:,\.\[\]\+\-!@\|]"),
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
  "!": "BANG",
  "@": "AT",
  "|": "PIPE",
}

GRAMMAR: str = r"""
    ?start: module
    module: statement*

    ?statement: instruction | directive | label | dot_label | func_header | empty_statement | comment_stmt

    empty_statement: SEMI
    comment_stmt: COMMENT
    func_header: FUNC_HEADER

    directive: DOT IDENTIFIER [directive_params]
    directive_params: param_list
    param_list: directive_param (COMMA directive_param)*
    ?directive_param: STRING
                    | IDENTIFIER
                    | DOT IDENTIFIER -> dot_ident_param
                    | AT STRING -> at_string
                    | AT IDENTIFIER -> at_ident_param
                    | NUMBER
                    | HEX_NUMBER

    label: IDENTIFIER COLON
    dot_label: DOT_LABEL COLON

    instruction: [control_code] [predicate] IDENTIFIER [operands] [SEMI]

    control_code: CONTROL_CODE
    predicate: AT [BANG] (IDENTIFIER | REG_IDENTIFIER)

    operands: operand (COMMA operand)*

    ?operand: memory | register | immediate | predicate_operand | branch_target | dot_symbol | identifier

    memory: IDENTIFIER LBRACK HEX_NUMBER RBRACK LBRACK HEX_NUMBER RBRACK -> mem_bank
          | MINUS IDENTIFIER LBRACK HEX_NUMBER RBRACK LBRACK HEX_NUMBER RBRACK -> mem_bank_neg
          | PIPE IDENTIFIER LBRACK HEX_NUMBER RBRACK LBRACK HEX_NUMBER RBRACK PIPE -> mem_bank_abs
          | MINUS PIPE IDENTIFIER LBRACK HEX_NUMBER RBRACK LBRACK HEX_NUMBER RBRACK PIPE -> mem_bank_neg_abs
          | IDENTIFIER LBRACK HEX_NUMBER RBRACK LBRACK register PLUS immediate_val RBRACK -> mem_bank_reg_off
          | IDENTIFIER LBRACK HEX_NUMBER RBRACK LBRACK register RBRACK -> mem_bank_reg
          | IDENTIFIER LBRACK HEX_NUMBER RBRACK -> mem_bank_single
          | LBRACK register RBRACK -> mem_reg
          | LBRACK register PLUS immediate_val RBRACK -> mem_reg_offset
          | LBRACK register MINUS immediate_val RBRACK -> mem_reg_neg_offset
          | LBRACK register immediate_val RBRACK -> mem_reg_signed_imm
          | LBRACK register PLUS register RBRACK -> mem_reg_dual
          | LBRACK register PLUS register PLUS immediate_val RBRACK -> mem_reg_dual_offset
          | LBRACK register PLUS register MINUS immediate_val RBRACK -> mem_reg_dual_neg_offset
          | LBRACK register PLUS register immediate_val RBRACK -> mem_reg_dual_signed_imm

    register: REG_IDENTIFIER
    branch_target: BRANCH_TARGET
    dot_symbol: DOT IDENTIFIER

    predicate_operand: AT BANG IDENTIFIER -> pred_at_bang_id
                     | AT BANG REG_IDENTIFIER -> pred_at_bang_reg
                     | AT IDENTIFIER -> pred_at_id
                     | AT REG_IDENTIFIER -> pred_at_reg
                     | BANG IDENTIFIER -> pred_bang_id
                     | BANG REG_IDENTIFIER -> pred_bang_reg

    immediate: NUMBER | HEX_NUMBER
    ?immediate_val: NUMBER | HEX_NUMBER
    identifier: IDENTIFIER

    SEMI: ";"
    COLON: ":"
    COMMA: ","
    DOT: "."
    LBRACK: "["
    RBRACK: "]"
    PLUS: "+"
    MINUS: "-"
    BANG: "!"
    AT: "@"
    PIPE: "|"

    IDENTIFIER: /.+/
    REG_IDENTIFIER: /.+/
    CONTROL_CODE: /.+/
    FUNC_HEADER: /.+/
    DOT_LABEL: /.+/
    BRANCH_TARGET: /.+/
    NUMBER: /.+/
    HEX_NUMBER: /.+/
    STRING: /.+/
    COMMENT: /.+/
"""

NVIDIA_SASS_SPEC = IsaDialectSpec(
  token_regex=TOKEN_REGEX,
  punctuation_map=PUNCTUATION_MAP,
  grammar=GRAMMAR,
  emit_eof_trivia=False,
  line_by_line=False,
)

tok_regex: str = NVIDIA_SASS_SPEC.compiled_regex
SassChild: typing.TypeAlias = IsaChild


def _extract_pc_offset_from_trivia(leading: typing.Sequence[Trivia]) -> int | None:
  """Extract an instruction PC byte offset from `cuobjdump` `/*0010*/` leading block-comment trivia.

  Args:
      leading: Sequence of leading `Trivia` tokens on an instruction.

  Returns:
      Parsed integer PC byte offset if a `/*XXXX*/` comment is present, else `None`.
  """
  for item in leading:
    m = _PC_COMMENT_RE.match(item.text.strip())
    if m is not None:
      return int(m.group(1), 16)
  return None


def _parse_int_or_hex(raw: str) -> int:
  """Parse a decimal or hexadecimal immediate token string into an integer.

  Args:
      raw: Numeric literal string.

  Returns:
      Parsed signed integer value.
  """
  cleaned = raw.strip()
  return int(cleaned, 16 if "0x" in cleaned.lower() else 10)


class NvidiaSassToken(IsaToken):
  """Custom NVIDIA SASS token carrying leading trivia."""

  __slots__ = ()


class NvidiaSassLexer(IsaLexer[NvidiaSassToken]):
  """Table-driven Lark lexer for NVIDIA SASS preserving trivia.

  Attributes:
      SPEC: NVIDIA SASS lexical and grammar dialect specification.
  """

  SPEC: typing.ClassVar[IsaDialectSpec] = NVIDIA_SASS_SPEC

  @override
  def _make_token(self, kind: str, value: str, leading: list[Trivia]) -> NvidiaSassToken:
    """Create a ``NvidiaSassToken`` with attached ``leading`` trivia.

    Args:
        kind: Token terminal type name.
        value: Matched token substring.
        leading: Leading trivia items.

    Returns:
        NvidiaSassToken: Constructed token instance.
    """
    tok = NvidiaSassToken(kind, value)
    tok.leading_trivia = list(leading)
    return tok


class NvidiaSassTransformer(
  IsaTransformerBase[
    NvidiaSassNode,
    NvidiaSassOperand,
    NvidiaSassModule,
    NvidiaSassComment,
    NvidiaSassDirective,
    NvidiaSassLabel,
    NvidiaSassImmediate,
  ]
):
  """Transform parsed Lark trees into ``NvidiaSassNode`` CST instances.

  Attributes:
      COMMENT_PREFIX_LEN: Comment prefix character count (``2`` for ``//``).
      STRIP_COMMENT_TEXT: Whether to strip leading/trailing whitespace from comment text.
      HOIST_FIRST_STMT_TRIVIA: Whether to hoist first-statement leading trivia onto the module.
  """

  COMMENT_PREFIX_LEN: typing.ClassVar[int] = 2
  STRIP_COMMENT_TEXT: typing.ClassVar[bool] = True
  HOIST_FIRST_STMT_TRIVIA: typing.ClassVar[bool] = True

  @override
  def _is_statement_node(self, value: IsaChild) -> typing.TypeGuard[NvidiaSassNode]:
    """Check whether ``value`` is a ``NvidiaSassNode``.

    Args:
        value: Candidate parse child.

    Returns:
        bool: ``True`` if ``value`` is a ``NvidiaSassNode``.
    """
    return isinstance(value, NvidiaSassNode)

  @override
  def _is_operand_node(self, value: IsaChild) -> typing.TypeGuard[NvidiaSassOperand]:
    """Check whether ``value`` is a ``NvidiaSassOperand``.

    Args:
        value: Candidate parse child.

    Returns:
        bool: ``True`` if ``value`` is a ``NvidiaSassOperand``.
    """
    return isinstance(value, NvidiaSassOperand)

  @override
  def _create_module(self, statements: list[NvidiaSassNode], leading: list[Trivia]) -> NvidiaSassModule:
    """Construct ``NvidiaSassModule`` with ``statements`` and ``leading`` trivia.

    Args:
        statements: Parsed statement nodes.
        leading: Module leading trivia.

    Returns:
        NvidiaSassModule: Constructed module node.
    """
    return NvidiaSassModule(statements=statements, leading_trivia=leading)

  @override
  def _create_comment(self, text: str, leading: list[Trivia]) -> NvidiaSassComment:
    """Construct ``NvidiaSassComment`` with ``text`` and ``leading`` trivia.

    Args:
        text: Stripped comment text.
        leading: Leading trivia items.

    Returns:
        NvidiaSassComment: Constructed comment node.
    """
    return NvidiaSassComment(text=text, leading_trivia=leading)

  @override
  def _create_directive(self, name: str, params: list[str], leading: list[Trivia]) -> NvidiaSassDirective:
    """Construct ``NvidiaSassDirective`` with ``name``, ``params``, and ``leading`` trivia.

    Args:
        name: Directive identifier.
        params: Directive parameter strings.
        leading: Leading trivia items.

    Returns:
        NvidiaSassDirective: Constructed directive node.
    """
    return NvidiaSassDirective(name=name, params=params, leading_trivia=leading)

  @override
  def _create_label(self, name: str, leading: list[Trivia]) -> NvidiaSassLabel:
    """Construct ``NvidiaSassLabel`` with ``name`` and ``leading`` trivia.

    Args:
        name: Label identifier.
        leading: Leading trivia items.

    Returns:
        NvidiaSassLabel: Constructed label node.
    """
    return NvidiaSassLabel(name=name, leading_trivia=leading)

  @override
  def _create_immediate(self, value: int | float, is_hex: bool, leading: list[Trivia]) -> NvidiaSassImmediate:
    """Construct ``NvidiaSassImmediate`` with ``value``, ``is_hex``, and ``leading`` trivia.

    Args:
        value: Numeric immediate value.
        is_hex: Hexadecimal formatting flag.
        leading: Leading trivia items.

    Returns:
        NvidiaSassImmediate: Constructed immediate node.
    """
    return NvidiaSassImmediate(value=value, is_hex=is_hex, leading_trivia=leading)

  def empty_statement(self, children: typing.Sequence[SassChild]) -> None:
    """Discard standalone semicolon empty statements.

    Args:
        children: Semicolon token list.

    Returns:
        None: Empty statements produce no CST node.
    """
    _ = children
    return

  def func_header(self, children: typing.Sequence[SassChild]) -> NvidiaSassFunctionHeader:
    """Transform a `cuobjdump` `Function : <symbol>` header line.

    Args:
        children: Single `FUNC_HEADER` token sequence.

    Returns:
        Constructed `NvidiaSassFunctionHeader` CST node.
    """
    raw = _tok_val(children[0])
    sym = raw.split(":", 1)[1].strip()
    return NvidiaSassFunctionHeader(name=sym, leading_trivia=_get_trivia(children[0]))

  def dot_label(self, children: typing.Sequence[SassChild]) -> NvidiaSassLabel:
    """Transform a dot-prefixed branch target label declaration (`.L_x_0:`).

    Args:
        children: `DOT_LABEL` and `COLON` tokens.

    Returns:
        Constructed `NvidiaSassLabel` CST node.
    """
    return NvidiaSassLabel(name=_tok_val(children[0]), leading_trivia=_get_trivia(children[0]))

  def dot_ident_param(self, children: list[SassChild]) -> list[SassChild]:
    """Pass through `.ident` directive parameter tokens (e.g. `.text._Z6kernel`).

    Args:
        children: `DOT` and `IDENTIFIER` tokens.

    Returns:
        Unmodified token list.
    """
    return children

  def at_string(self, children: list[SassChild]) -> list[SassChild]:
    """Pass through ``@"..."`` directive parameter tokens.

    Args:
        children: ``AT`` and ``STRING`` tokens.

    Returns:
        list[SassChild]: Unmodified token list.
    """
    return children

  def at_ident_param(self, children: list[SassChild]) -> list[SassChild]:
    """Pass through `@identifier` directive parameter tokens (e.g. `@progbits`, `@function`).

    Args:
        children: `AT` and `IDENTIFIER` tokens.

    Returns:
        Unmodified token list.
    """
    return children

  def control_code(self, children: typing.Sequence[SassChild]) -> NvidiaSassControlCode:
    """Transform a bracketed or braced scheduler control-code prefix token.

    Args:
        children: Single `CONTROL_CODE` token sequence.

    Returns:
        Parsed `NvidiaSassControlCode` CST node.
    """
    return NvidiaSassControlCode.from_token_text(_tok_val(children[0]), leading_trivia=_get_trivia(children[0]))

  def instruction(self, children: typing.Sequence[SassChild]) -> NvidiaSassInstruction:
    """Transform an instruction line into a ``NvidiaSassInstruction``.

    Args:
        children: Optional control code, predicate guard, opcode token, operand list, and semicolon.

    Returns:
        NvidiaSassInstruction: Constructed instruction CST node.
    """
    ctrl: NvidiaSassControlCode | None = None
    predicate: NvidiaSassPredicate | None = None
    opcode = ""
    operands: list[NvidiaSassOperand] = []
    leading: list[Trivia] = []
    hoisted_from: str = ""

    for c in children:
      if c is not None:
        if isinstance(c, NvidiaSassControlCode):
          leading = list(c.leading_trivia)
          hoisted_from = "ctrl"
        elif isinstance(c, NvidiaSassPredicate):
          leading = list(c.leading_trivia)
          hoisted_from = "pred"
        else:
          leading = _get_trivia(c)
        break

    for c in children:
      if isinstance(c, NvidiaSassControlCode):
        ctrl = c.model_copy(update={"leading_trivia": []}) if hoisted_from == "ctrl" else c
      elif isinstance(c, NvidiaSassPredicate):
        predicate = c.model_copy(update={"leading_trivia": []}) if hoisted_from == "pred" else c
      elif isinstance(c, Token) and c.type == "IDENTIFIER":
        opcode = c.value
        op_trivia = _get_trivia(c)
        if op_trivia and predicate is not None:
          predicate = predicate.model_copy(update={"trailing_trivia": [*predicate.trailing_trivia, *op_trivia]})
        elif op_trivia and ctrl is not None:
          ctrl = ctrl.model_copy(update={"trailing_trivia": [*ctrl.trailing_trivia, *op_trivia]})
      elif isinstance(c, list):
        operands = [op for op in c if isinstance(op, NvidiaSassOperand)]

    pc_off = _extract_pc_offset_from_trivia(leading)
    return NvidiaSassInstruction(
      opcode=opcode,
      operands=operands,
      predicate=predicate,
      leading_trivia=leading,
      control_code=ctrl,
      pc_offset=pc_off,
    )

  def predicate(self, children: typing.Sequence[SassChild]) -> NvidiaSassPredicate:
    """Transform an ``@P0`` / ``@!P0`` / ``@!UP0`` instruction guard predicate.

    Args:
        children: ``AT``, optional ``BANG``, and predicate identifier tokens.

    Returns:
        NvidiaSassPredicate: Guard predicate CST node.
    """
    negated = False
    name = ""
    leading = _get_trivia(children[0])
    for c in children:
      if isinstance(c, Token) and c.type == "BANG":
        negated = True
      elif isinstance(c, Token) and c.type in ("IDENTIFIER", "REG_IDENTIFIER"):
        name = str(c.value)
    return NvidiaSassPredicate(name=name, negated=negated, is_guard=True, leading_trivia=leading)

  def _build_const_bank(
    self,
    children: typing.Sequence[SassChild],
    *,
    id_idx: int,
    negated: bool = False,
    absolute: bool = False,
  ) -> NvidiaSassMemory:
    """Construct a constant bank `NvidiaSassMemory` operand with optional sign/abs modifiers.

    Args:
        children: Matched grammar rule token sequence.
        id_idx: Index of the bank `IDENTIFIER` (`c` or `cx`) in `children`.
        negated: Whether `-` negation prefix was matched.
        absolute: Whether `|...|` absolute value pipes were matched.

    Returns:
        Constructed `NvidiaSassMemory` CST node.
    """
    leading = _get_trivia(children[0])
    base_name = _tok_val(children[id_idx])
    bank = int(_tok_val(children[id_idx + 2]), 16)
    offset = int(_tok_val(children[id_idx + 5]), 16)
    return NvidiaSassMemory(
      base=f"{base_name}[{hex(bank)}]",
      offset=offset,
      leading_trivia=leading,
      negated=negated,
      absolute=absolute,
    )

  def mem_bank(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform constant bank memory access ``c[0x0][0x4]``.

    Args:
        children: Bank identifier and hex index tokens.

    Returns:
        NvidiaSassMemory: Constant bank memory operand CST node.
    """
    return self._build_const_bank(children, id_idx=0)

  def mem_bank_neg(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform negated constant bank access ``-c[0x0][0x160]``.

    Args:
        children: Minus, bank identifier, and hex index tokens.

    Returns:
        Negated constant bank `NvidiaSassMemory` CST node.
    """
    return self._build_const_bank(children, id_idx=1, negated=True)

  def mem_bank_abs(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform absolute-value constant bank access ``|c[0x0][0x160]|``.

    Args:
        children: Pipes, bank identifier, and hex index tokens.

    Returns:
        Absolute-value constant bank `NvidiaSassMemory` CST node.
    """
    return self._build_const_bank(children, id_idx=1, absolute=True)

  def mem_bank_neg_abs(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform negated absolute-value constant bank access ``-|c[0x0][0x160]|``.

    Args:
        children: Minus, pipes, bank identifier, and hex index tokens.

    Returns:
        Negated absolute-value constant bank `NvidiaSassMemory` CST node.
    """
    return self._build_const_bank(children, id_idx=2, negated=True, absolute=True)

  def mem_bank_reg_off(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform indexed constant bank access ``c[0x0][R2 + 0x160]``.

    Args:
        children: Bank identifier, bank hex index, index register, and offset tokens.

    Returns:
        Indexed constant bank `NvidiaSassMemory` CST node.
    """
    leading = _get_trivia(children[0])
    bank = int(_tok_val(children[2]), 16)
    base_name = _tok_val(children[0])
    idx_reg = children[5] if isinstance(children[5], NvidiaSassRegister) else None
    c7 = children[7]
    off_tok = c7.children[0] if isinstance(c7, Tree) and c7.children else c7
    offset = _parse_int_or_hex(_tok_val(off_tok))
    return NvidiaSassMemory(
      base=f"{base_name}[{hex(bank)}]",
      offset=offset,
      leading_trivia=leading,
      index_reg=idx_reg,
    )

  def mem_bank_reg(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform register-indexed constant bank access ``c[0x0][R2]``.

    Args:
        children: Bank identifier, bank hex index, and index register tokens.

    Returns:
        Register-indexed constant bank `NvidiaSassMemory` CST node.
    """
    leading = _get_trivia(children[0])
    bank = int(_tok_val(children[2]), 16)
    base_name = _tok_val(children[0])
    idx_reg = children[5] if isinstance(children[5], NvidiaSassRegister) else None
    return NvidiaSassMemory(
      base=f"{base_name}[{hex(bank)}]",
      offset=None,
      leading_trivia=leading,
      index_reg=idx_reg,
    )

  def mem_bank_single(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform single-bracket bank memory access ``c[0x0]``.

    Args:
        children: Bank identifier and hex index tokens.

    Returns:
        NvidiaSassMemory: Single-bracket memory operand CST node.
    """
    leading = _get_trivia(children[0])
    bank = int(_tok_val(children[2]), 16)
    base_name = _tok_val(children[0])
    return NvidiaSassMemory(base=f"{base_name}[{hex(bank)}]", offset=None, leading_trivia=leading)

  def mem_reg(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform register-indirect memory access ``[R0]`` or ``[R2.64]``.

    Args:
        children: Bracket and base register children.

    Returns:
        NvidiaSassMemory: Register memory operand CST node.
    """
    leading = _get_trivia(children[0])
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    return NvidiaSassMemory(base=base_reg, offset=None, leading_trivia=leading)

  def _extract_imm_offset(self, node: SassChild, sign: int = 1) -> int:
    """Extract a signed integer byte offset from an `immediate_val` child node.

    Args:
        node: `Tree` or `Token` representing a numeric immediate offset.
        sign: Multiplicative sign (`1` or `-1`).

    Returns:
        Signed integer byte offset.
    """
    offset_tok = node.children[0] if isinstance(node, Tree) and node.children else node
    return sign * _parse_int_or_hex(_tok_val(offset_tok))

  def mem_reg_offset(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform register memory access with positive offset ``[R0 + 0x4]``.

    Args:
        children: Bracket, register, plus, and offset children.

    Returns:
        NvidiaSassMemory: Memory operand CST node.
    """
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    return NvidiaSassMemory(
      base=base_reg,
      offset=self._extract_imm_offset(children[3], sign=1),
      leading_trivia=_get_trivia(children[0]),
    )

  def mem_reg_neg_offset(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform register memory access with negative offset ``[R0 - 0x4]``.

    Args:
        children: Bracket, register, minus, and offset children.

    Returns:
        NvidiaSassMemory: Memory operand CST node.
    """
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    return NvidiaSassMemory(
      base=base_reg,
      offset=self._extract_imm_offset(children[3], sign=-1),
      leading_trivia=_get_trivia(children[0]),
    )

  def mem_reg_signed_imm(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform tight negative-offset register memory access ``[R0-0x4]``.

    Args:
        children: Bracket, register, and negative immediate token children.

    Returns:
        NvidiaSassMemory: Memory operand CST node.
    """
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    return NvidiaSassMemory(
      base=base_reg,
      offset=self._extract_imm_offset(children[2], sign=1),
      leading_trivia=_get_trivia(children[0]),
    )

  def mem_reg_dual(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform composite uniform+GPR memory access ``[R2.64 + UR4]``.

    Args:
        children: Bracket, primary register, plus, and secondary register children.

    Returns:
        Composite `NvidiaSassMemory` CST node.
    """
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    idx_reg = children[3] if isinstance(children[3], NvidiaSassRegister) else None
    return NvidiaSassMemory(
      base=base_reg,
      offset=None,
      leading_trivia=_get_trivia(children[0]),
      index_reg=idx_reg,
    )

  def mem_reg_dual_offset(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform composite uniform+GPR+offset access ``[R2.64 + UR4 + 0x10]``.

    Args:
        children: Bracket, primary register, plus, secondary register, plus, and offset children.

    Returns:
        Composite `NvidiaSassMemory` CST node with positive offset.
    """
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    idx_reg = children[3] if isinstance(children[3], NvidiaSassRegister) else None
    return NvidiaSassMemory(
      base=base_reg,
      offset=self._extract_imm_offset(children[5], sign=1),
      leading_trivia=_get_trivia(children[0]),
      index_reg=idx_reg,
    )

  def mem_reg_dual_neg_offset(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform composite uniform+GPR-offset access ``[R2.64 + UR4 - 0x10]``.

    Args:
        children: Bracket, primary register, plus, secondary register, minus, and offset children.

    Returns:
        Composite `NvidiaSassMemory` CST node with negative offset.
    """
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    idx_reg = children[3] if isinstance(children[3], NvidiaSassRegister) else None
    return NvidiaSassMemory(
      base=base_reg,
      offset=self._extract_imm_offset(children[5], sign=-1),
      leading_trivia=_get_trivia(children[0]),
      index_reg=idx_reg,
    )

  def mem_reg_dual_signed_imm(self, children: typing.Sequence[SassChild]) -> NvidiaSassMemory:
    """Transform tight composite uniform+GPR-offset access ``[R2.64+UR4-0x10]``.

    Args:
        children: Bracket, primary register, plus, secondary register, and signed immediate children.

    Returns:
        Composite `NvidiaSassMemory` CST node.
    """
    base = children[1]
    base_reg: str | NvidiaSassRegister = base if isinstance(base, NvidiaSassRegister) else str(base)
    idx_reg = children[3] if isinstance(children[3], NvidiaSassRegister) else None
    return NvidiaSassMemory(
      base=base_reg,
      offset=self._extract_imm_offset(children[4], sign=1),
      leading_trivia=_get_trivia(children[0]),
      index_reg=idx_reg,
    )

  def register(self, children: typing.Sequence[SassChild]) -> NvidiaSassRegister:
    """Transform a SASS register token supporting `-`, `|...|`, `.64`, `.X4/.X8/.X16`, and `.reuse`.

    Args:
        children: Register identifier token list.

    Returns:
        NvidiaSassRegister: Constructed register operand CST node.
    """
    leading = _get_trivia(children[0])
    val = _tok_val(children[0])
    negated = val.startswith(("-", "|-"))
    absolute = "|" in val
    cleaned = val.replace("-", "").replace("|", "")
    reuse = False
    if ".reuse" in cleaned:
      reuse = True
      cleaned = cleaned.replace(".reuse", "")

    mode_suffix = ""
    if not cleaned.startswith("SR_"):
      for sfx in _REG_MODE_SUFFIXES:
        if cleaned.endswith(sfx):
          mode_suffix = sfx
          cleaned = cleaned[: -len(sfx)]
          break

    return NvidiaSassRegister(
      name=cleaned,
      negated=negated,
      absolute=absolute,
      leading_trivia=leading,
      reuse=reuse,
      mode_suffix=mode_suffix,
    )

  def branch_target(self, children: typing.Sequence[SassChild]) -> NvidiaSassLabelRef:
    """Transform an `nvdisasm` wrapped branch target `` `(.L_x_0) `` into `NvidiaSassLabelRef`.

    Args:
        children: Single `BRANCH_TARGET` token sequence.

    Returns:
        Wrapped `NvidiaSassLabelRef` CST node.
    """
    raw = _tok_val(children[0]).strip()
    inner = raw[2:-1]
    return NvidiaSassLabelRef(name=inner, leading_trivia=_get_trivia(children[0]), wrapped=True)

  def dot_symbol(self, children: typing.Sequence[SassChild]) -> NvidiaSassLabelRef:
    """Transform an unwrapped dot-prefixed branch target `.L_x_0` into `NvidiaSassLabelRef`.

    Args:
        children: `DOT` and `IDENTIFIER` tokens.

    Returns:
        `NvidiaSassLabelRef` CST node.
    """
    return NvidiaSassLabelRef(name=f".{_tok_val(children[1])}", leading_trivia=_get_trivia(children[0]))

  def _operand_predicate(
    self,
    children: typing.Sequence[SassChild],
    *,
    name_idx: int,
    negated: bool,
  ) -> NvidiaSassPredicate:
    """Construct a non-guard ``NvidiaSassPredicate`` operand.

    Args:
        children: Matched predicate operand tokens.
        name_idx: Index of the identifier/register token in ``children``.
        negated: Whether ``!`` negation was matched.

    Returns:
        NvidiaSassPredicate: Predicate operand CST node.
    """
    return NvidiaSassPredicate(
      name=_tok_val(children[name_idx]),
      negated=negated,
      is_guard=False,
      leading_trivia=_get_trivia(children[0]),
    )

  def pred_at_bang_id(self, children: typing.Sequence[SassChild]) -> NvidiaSassPredicate:
    """Transform an ``@!identifier`` predicate operand.

    Args:
        children: Matched tokens.

    Returns:
        NvidiaSassPredicate: Negated predicate operand.
    """
    return self._operand_predicate(children, name_idx=2, negated=True)

  def pred_at_bang_reg(self, children: typing.Sequence[SassChild]) -> NvidiaSassPredicate:
    """Transform an ``@!register`` predicate operand.

    Args:
        children: Matched tokens.

    Returns:
        NvidiaSassPredicate: Negated predicate operand.
    """
    return self._operand_predicate(children, name_idx=2, negated=True)

  def pred_at_id(self, children: typing.Sequence[SassChild]) -> NvidiaSassPredicate:
    """Transform an ``@identifier`` predicate operand.

    Args:
        children: Matched tokens.

    Returns:
        NvidiaSassPredicate: Predicate operand.
    """
    return self._operand_predicate(children, name_idx=1, negated=False)

  def pred_at_reg(self, children: typing.Sequence[SassChild]) -> NvidiaSassPredicate:
    """Transform an ``@register`` predicate operand.

    Args:
        children: Matched tokens.

    Returns:
        NvidiaSassPredicate: Predicate operand.
    """
    return self._operand_predicate(children, name_idx=1, negated=False)

  def pred_bang_id(self, children: typing.Sequence[SassChild]) -> NvidiaSassPredicate:
    """Transform a ``!identifier`` predicate operand.

    Args:
        children: Matched tokens.

    Returns:
        NvidiaSassPredicate: Negated predicate operand.
    """
    return self._operand_predicate(children, name_idx=1, negated=True)

  def pred_bang_reg(self, children: typing.Sequence[SassChild]) -> NvidiaSassPredicate:
    """Transform a ``!register`` predicate operand.

    Args:
        children: Matched tokens.

    Returns:
        NvidiaSassPredicate: Negated predicate operand.
    """
    return self._operand_predicate(children, name_idx=1, negated=True)

  def immediate(self, children: typing.Sequence[SassChild]) -> NvidiaSassImmediate:
    """Transform a decimal, float, or hexadecimal immediate literal.

    Args:
        children: Immediate literal token.

    Returns:
        NvidiaSassImmediate: Constructed immediate operand CST node.
    """
    return self._parse_immediate(_tok_val(children[0]), leading=_get_trivia(children[0]))

  def identifier(self, children: typing.Sequence[SassChild]) -> NvidiaSassLabelRef:
    """Transform a branch/symbol identifier operand into ``NvidiaSassLabelRef``.

    Args:
        children: Identifier token.

    Returns:
        NvidiaSassLabelRef: Constructed label reference operand CST node without trailing colon.
    """
    return NvidiaSassLabelRef(name=_tok_val(children[0]), leading_trivia=_get_trivia(children[0]))


class NvidiaSassParser(IsaParser[NvidiaSassModule, NvidiaSassNode]):
  """Facade for parsing NVIDIA SASS source text into ``NvidiaSassModule`` CSTs.

  Attributes:
      SPEC: NVIDIA SASS lexical and grammar dialect specification.
      LEXER_CLS: Lexer class bound to Lark Earley construction.
  """

  SPEC: typing.ClassVar[IsaDialectSpec] = NVIDIA_SASS_SPEC
  LEXER_CLS: typing.ClassVar[type[Lexer]] = NvidiaSassLexer

  @override
  def _build_transformer(self) -> Transformer[Token, NvidiaSassNode]:
    """Instantiate ``NvidiaSassTransformer``.

    Returns:
        Transformer[Token, NvidiaSassNode]: Dialect transformer instance.
    """
    return NvidiaSassTransformer()

  @override
  def _empty_module(self, statements: list[NvidiaSassNode] | None = None) -> NvidiaSassModule:
    """Construct a ``NvidiaSassModule``.

    Args:
        statements: Optional parsed statements.

    Returns:
        NvidiaSassModule: Constructed module node.
    """
    return NvidiaSassModule(statements=statements)

  @override
  def _validate_module(self, node: NvidiaSassNode | Tree[Token]) -> tuple[NvidiaSassModule, list[NvidiaSassNode]]:
    """Validate that Lark reduction produced a ``NvidiaSassModule``.

    Args:
        node: Root object produced by ``NvidiaSassTransformer``.

    Returns:
        tuple[NvidiaSassModule, list[NvidiaSassNode]]: Validated module and its statement list.

    Raises:
        SyntaxParseError: If ``node`` is not a ``NvidiaSassModule``.
    """
    if not isinstance(node, NvidiaSassModule):
      raise SyntaxParseError(f"Expected NvidiaSassModule root, got {type(node).__name__}")
    return node, list(node.statements)


__all__ = [
  "NvidiaSassComment",
  "NvidiaSassControlCode",
  "NvidiaSassDirective",
  "NvidiaSassFunctionHeader",
  "NvidiaSassImmediate",
  "NvidiaSassInstruction",
  "NvidiaSassLabel",
  "NvidiaSassLabelRef",
  "NvidiaSassLexer",
  "NvidiaSassMemory",
  "NvidiaSassModule",
  "NvidiaSassOperand",
  "NvidiaSassParser",
  "NvidiaSassPredicate",
  "NvidiaSassRegister",
  "NvidiaSassToken",
  "NvidiaSassTransformer",
  "Trivia",
  "_get_trivia",
]
