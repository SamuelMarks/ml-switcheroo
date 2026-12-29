"""NVIDIA_SASS Concrete Syntax Tree (CST) Nodes.

Defines the strict, trivia-preserving data structures for the NVIDIA SASS syntax tree,
supporting Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100`)
`nvdisasm` / `cuobjdump` operands, 64-bit register pairs, uniform registers, operand
collector `.reuse` flags, and hardware warp-scheduler scoreboard control codes.
"""

import re
import typing

import pydantic
from typing_extensions import override

from ml_switcheroo.core.compiler.isa.cst import (
  CstFieldValue,
  IsaComment,
  IsaDirective,
  IsaImmediate,
  IsaInstruction,
  IsaLabel,
  IsaMemory,
  IsaModule,
  IsaNode,
  IsaOperand,
  IsaRegister,
  TriviaInput,
)

_CONTROL_CODE_BRACKET_RE = re.compile(
  r"^\[B(?P<wait>[0-5\-]{6}):R(?P<read>[0-5\-]):W(?P<write>[0-5\-]):(?P<yield>[Y\-]):S(?P<stall>\d{2})\]$"
)
_CONTROL_CODE_BRACE_RE = re.compile(r"^\{!(?P<stall>\d+)(?P<flags>(?:,[A-Za-z0-9_]+)*)\}$")


class NvidiaSassNode(IsaNode):
  """Abstract base class for all NVIDIA_SASS CST nodes."""

  def __init__(
    self,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize NvidiaSassNode.

    Args:
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Subclass field values forwarded to IsaNode.
    """
    super().__init__(leading_trivia=leading_trivia, trailing_trivia=trailing_trivia, **kwargs)


class NvidiaSassOperand(IsaOperand, NvidiaSassNode):
  """Base class for instruction operands (Registers, Immediates, Memory, Predicates, Labels)."""

  def __init__(
    self,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize NvidiaSassOperand.

    Args:
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Subclass field values forwarded to IsaOperand.
    """
    super().__init__(leading_trivia=leading_trivia, trailing_trivia=trailing_trivia, **kwargs)


class NvidiaSassControlCode(NvidiaSassNode):
  """Hardware warp-scheduler scoreboard control word (`[B------:R-:W-:Y:S04]`).

  Encodes the 23-bit scheduling control section `[127:105]` of a 128-bit SM70-SM100
  SASS instruction word: fixed-pipe stall cycles, warp yield flag, read/write dependency
  barrier allocation (`SB0..SB5`), and dependency barrier wait bitmask.

  Attributes:
      stall_count: Cycles to stall before issuing the next instruction (`0..15`).
      yield_flag: Whether the warp scheduler may switch to another ready warp (`Y`).
      write_barrier: Optional scoreboard barrier (`0..5`) set until destination write completes.
      read_barrier: Optional scoreboard barrier (`0..5`) set until source read completes.
      wait_barrier_mask: 6-bit mask (`0..0x3f`) of scoreboard barriers (`SB0..SB5`) awaited before issue.
      reuse_mask: 4-bit source operand collector reuse mask (`bit 0..3` for `src0..src3`).
  """

  stall_count: int = 1
  yield_flag: bool = False
  write_barrier: int | None = None
  read_barrier: int | None = None
  wait_barrier_mask: int = 0
  reuse_mask: int = 0

  def __init__(
    self,
    stall_count: int = 1,
    yield_flag: bool = False,
    write_barrier: int | None = None,
    read_barrier: int | None = None,
    wait_barrier_mask: int = 0,
    leading_trivia: TriviaInput = None,
  ) -> None:
    """Initialize NvidiaSassControlCode.

    Args:
        stall_count: Cycles to stall (`0..15`).
        yield_flag: Warp yield hint flag.
        write_barrier: Optional destination write barrier index (`0..5`).
        read_barrier: Optional source read barrier index (`0..5`).
        wait_barrier_mask: 6-bit barrier wait bitmask (`0..0x3f`).
        leading_trivia: Optional leading trivia items.
    """
    super().__init__(
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=[],
      stall_count=stall_count,
      yield_flag=yield_flag,
      write_barrier=write_barrier,
      read_barrier=read_barrier,
      wait_barrier_mask=wait_barrier_mask,
    )

  @classmethod
  def from_token_text(
    cls,
    raw: str,
    leading_trivia: TriviaInput = None,
  ) -> "NvidiaSassControlCode":
    """Parse a bracketed `[B0-----:R-:W0:Y:S04]` or braced `{!4,Y}` control-code token.

    Args:
        raw: Matched control-code token string.
        leading_trivia: Optional leading trivia attached to the token.

    Returns:
        Parsed `NvidiaSassControlCode` CST node.

    Raises:
        ValueError: If `raw` does not match a recognized control-code format.
    """
    stripped = raw.strip()
    m_brack = _CONTROL_CODE_BRACKET_RE.match(stripped)
    if m_brack is not None:
      wait_mask = 0
      for idx, ch in enumerate(m_brack.group("wait")):
        if ch != "-":
          wait_mask |= 1 << int(ch)
        else:
          _ = idx
      r_raw = m_brack.group("read")
      w_raw = m_brack.group("write")
      return cls(
        stall_count=int(m_brack.group("stall")),
        yield_flag=m_brack.group("yield") == "Y",
        write_barrier=int(w_raw) if w_raw != "-" else None,
        read_barrier=int(r_raw) if r_raw != "-" else None,
        wait_barrier_mask=wait_mask,
        leading_trivia=leading_trivia,
      )

    m_brace = _CONTROL_CODE_BRACE_RE.match(stripped)
    if m_brace is not None:
      flags = [f.strip().upper() for f in m_brace.group("flags").split(",") if f.strip()]
      yield_flag = "Y" in flags
      wait_mask = 0
      write_bar: int | None = None
      read_bar: int | None = None
      for fl in flags:
        if fl.startswith("W") and fl[1:].isdigit():
          write_bar = int(fl[1:])
        elif fl.startswith("R") and fl[1:].isdigit():
          read_bar = int(fl[1:])
        elif fl.startswith("SB") and fl[2:].isdigit():
          wait_mask |= 1 << int(fl[2:])
      return cls(
        stall_count=int(m_brace.group("stall")),
        yield_flag=yield_flag,
        write_barrier=write_bar,
        read_barrier=read_bar,
        wait_barrier_mask=wait_mask,
        leading_trivia=leading_trivia,
      )

    raise ValueError(f"Unrecognized NVIDIA SASS control-code token: '{raw}'")

  @override
  def to_text(self) -> str:
    """Render the control word in canonical `[B------:R-:W-:Y:S04]` notation.

    Returns:
        Formatted control-code annotation string.
    """
    res = "".join(t.text for t in self.leading_trivia)
    wait_str = "".join(str(b) if (self.wait_barrier_mask & (1 << b)) else "-" for b in range(6))
    r_str = f"R{self.read_barrier}" if self.read_barrier is not None else "R-"
    w_str = f"W{self.write_barrier}" if self.write_barrier is not None else "W-"
    y_str = "Y" if self.yield_flag else "-"
    s_str = f"S{self.stall_count:02d}"
    res += f"[B{wait_str}:{r_str}:{w_str}:{y_str}:{s_str}]"
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class NvidiaSassRegister(IsaRegister, NvidiaSassOperand):
  """Represent an NVIDIA SASS register operand (`R0`, `RZ`, `UR4`, `SR_TID.X`, `B0`, `TMEM0`).

  Supports arithmetic negation (`-R0`), absolute value (`|R0|`), 64-bit / scaled
  addressing suffixes (`.64`, `.X4`, `.X8`, `.X16`), and operand-collector `.reuse` hints.

  Attributes:
      name: Canonical register identifier (e.g., `"R0"`, `"RZ"`, `"UR4"`, `"SR_TID.X"`).
      negated: If `True`, prepends a negation sign (`"-R0"`).
      absolute: If `True`, wraps in absolute value pipes (`"|R0|"`).
      reuse: If `True`, appends the `.reuse` operand collector cache hint.
      mode_suffix: Optional addressing/subword suffix (`".64"`, `".X4"`, `".X8"`, `".X16"`).
  """

  name: str = ""
  negated: bool = False
  absolute: bool = False
  reuse: bool = False
  mode_suffix: str = ""

  def __init__(
    self,
    name: str = "",
    negated: bool = False,
    absolute: bool = False,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize NvidiaSassRegister.

    Args:
        name: The register identifier.
        negated: If True, prepends a negation sign.
        absolute: If True, wraps in absolute value pipes.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Optional `reuse` or `mode_suffix` fields forwarded to IsaRegister.
    """
    super().__init__(
      name=name,
      negated=negated,
      absolute=absolute,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
      **kwargs,
    )

  @override
  def to_text(self) -> str:
    """Render the register and its modifiers to literal SASS assembly text.

    Returns:
        Rendered register text.
    """
    res = "".join(t.text for t in self.leading_trivia)
    if self.negated:
      res += "-"
    core = f"{self.name}{self.mode_suffix}{'.reuse' if self.reuse else ''}"
    if self.absolute:
      res += f"|{core}|"
    else:
      res += core
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class NvidiaSassPredicate(NvidiaSassOperand):
  """Represent a warp or uniform predicate register (`@P0`, `!P1`, `@!UP0`, `PT`, `UPT`).

  Attributes:
      name: The predicate identifier (e.g., `"P0"`, `"PT"`, `"UP0"`, `"UPT"`).
      negated: If `True`, indicates logical NOT (`"!P0"`).
      is_guard: If `True`, rendered with an `'@'` instruction-guard prefix.
  """

  name: str = ""
  negated: bool = False
  is_guard: bool = False

  def __init__(
    self,
    name: str = "",
    negated: bool = False,
    is_guard: bool = False,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize NvidiaSassPredicate.

    Args:
        name: The predicate identifier.
        negated: Logical NOT flag.
        is_guard: Prefix `@` guard flag.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      name=name,
      negated=negated,
      is_guard=is_guard,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the predicate to its literal SASS assembly text.

    Returns:
        Rendered predicate text.
    """
    res = "".join(t.text for t in self.leading_trivia)
    if self.is_guard:
      res += "@"
    if self.negated:
      res += "!"
    res += self.name
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class NvidiaSassImmediate(IsaImmediate, NvidiaSassOperand):
  """Represent a literal numeric immediate value.

  Attributes:
      value: Numeric immediate value (`int` or `float`).
      is_hex: If `True`, renders in hexadecimal format (e.g., `"0x10"`).
  """

  value: int | float = 0
  is_hex: bool = False

  def __init__(
    self,
    value: int | float = 0,
    is_hex: bool = False,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize NvidiaSassImmediate.

    Args:
        value: Numeric immediate value.
        is_hex: Whether to render as hexadecimal.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      value=value,
      is_hex=is_hex,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )


class NvidiaSassMemory(IsaMemory, NvidiaSassOperand):
  """Represent a memory address or Constant Bank operand.

  Supports Constant Bank access (`c[0x0][0x160]`, `-c[0x0][0x160]`, `|c[0x0][0x160]|`,
  `c[0x0][R2 + 0x160]`), 64-bit register-pair global addressing (`[R2.64]`,
  `[R2.64 + 0x10]`), and uniform+GPR composite addressing (`[R2.64 + UR4 + 0x10]`).

  Attributes:
      base: Base register node or constant bank prefix string (e.g., `"c[0x0]"`).
      offset: Optional signed byte offset.
      index_reg: Optional secondary index/uniform register (`UR4`, `R2.X4`, etc.).
      negated: Whether the constant-bank value is negated (`-c[0x0][...]`).
      absolute: Whether the constant-bank value is wrapped in `|...|`.
  """

  base: str | NvidiaSassRegister = ""
  offset: int | None = None
  index_reg: NvidiaSassRegister | None = None
  negated: bool = False
  absolute: bool = False

  def __init__(
    self,
    base: str | NvidiaSassRegister = "",
    offset: int | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize NvidiaSassMemory.

    Args:
        base: Base register or constant bank string.
        offset: Optional signed byte offset.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Optional `index_reg`, `negated`, or `absolute` fields.
    """
    super().__init__(
      base_reg=None,
      base=base,
      offset=offset,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
      **kwargs,
    )

  def _render_const_bank(self, base_str: str) -> str:
    """Format a constant-bank memory operand (`c[bank][offset]` with optional `-` / `|...|`).

    Args:
        base_str: Rendered bank prefix (e.g. `"c[0x0]"`).

    Returns:
        Formatted constant-bank operand text.
    """
    if self.index_reg is not None:
      idx_str = self.index_reg.to_text().strip()
      if self.offset:
        inner = f"{idx_str} + {hex(self.offset)}" if self.offset > 0 else f"{idx_str} - {hex(-self.offset)}"
      else:
        inner = idx_str
    elif self.offset is not None:
      inner = hex(self.offset)
    else:
      inner = "0x0"

    core = f"{base_str}[{inner}]"
    if self.absolute:
      core = f"|{core}|"
    if self.negated:
      core = f"-{core}"
    return core

  @override
  def to_text(self) -> str:
    """Render the memory operand to its literal SASS assembly text.

    Returns:
        Rendered memory operand string.
    """
    res = "".join(t.text for t in self.leading_trivia)
    base_str = self.base.to_text() if isinstance(self.base, NvidiaSassRegister) else str(self.base)

    if isinstance(self.base, str) and self.base.startswith(("c[", "cx[")):
      res += self._render_const_bank(base_str)
    else:
      parts: list[str] = [base_str.strip() if self.index_reg is not None else base_str]
      if self.index_reg is not None:
        parts.append(f"+ {self.index_reg.to_text().strip()}")
      if self.offset:
        if self.offset > 0:
          parts.append(f"+ {hex(self.offset)}")
        else:
          parts.append(f"- {hex(-self.offset)}")
      res += f"[{' '.join(parts)}]"

    res += "".join(t.text for t in self.trailing_trivia)
    return res


class NvidiaSassInstruction(IsaInstruction, NvidiaSassNode):
  """Represent a single NVIDIA_SASS operation line.

  Attributes:
      opcode: Instruction mnemonic including dot modifiers (e.g., `"LDG.E"`, `"HMMA.16816.F32"`).
      operands: Ordered list of operand CST nodes.
      predicate: Optional instruction guard predicate (`@P0`, `@!UP0`).
      control_code: Optional warp-scheduler scoreboard control word.
      pc_offset: Optional byte offset in `.text.<kernel>` (`0x0000`, `0x0010`, ...).
      binary_words: Optional `(word_lo, word_hi)` 128-bit encoded machine word pair.
  """

  opcode: str = ""
  operands: list[IsaNode] = pydantic.Field(default_factory=list)
  predicate: NvidiaSassPredicate | None = None
  control_code: NvidiaSassControlCode | None = None
  pc_offset: int | None = None
  binary_words: tuple[int, int] | None = None

  def __init__(
    self,
    opcode: str = "",
    operands: typing.Sequence[NvidiaSassNode | IsaNode] | None = None,
    predicate: NvidiaSassPredicate | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize NvidiaSassInstruction.

    Args:
        opcode: Instruction mnemonic.
        operands: Sequence of operand CST nodes.
        predicate: Optional predicate guard.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Optional `control_code`, `pc_offset`, or `binary_words` fields.
    """
    super().__init__(
      opcode=opcode,
      operands=list(operands) if operands is not None else [],
      predicate=predicate,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
      **kwargs,
    )

  @override
  def _post_init(self) -> None:
    """Validate instruction post-initialization.

    Raises:
        ValueError: If `opcode` contains whitespace characters.
    """
    super()._post_init()
    if " " in self.opcode:
      raise ValueError("Invalid NVIDIA_SASS opcode")

  @override
  def to_text(self) -> str:
    """Render the instruction to its literal SASS assembly text.

    Returns:
        Rendered instruction text.
    """
    res = "".join(t.text for t in self.leading_trivia)
    if self.control_code is not None:
      cc_text = self.control_code.to_text()
      res += cc_text
      has_next_lead = bool(self.predicate and self.predicate.leading_trivia)
      if not self.control_code.trailing_trivia and not has_next_lead:
        res += " "

    if self.predicate:
      pred_text = self.predicate.to_text()
      stripped_pred = pred_text.lstrip()
      if stripped_pred and not stripped_pred.startswith("@"):
        lead_len = len(pred_text) - len(stripped_pred)
        pred_text = pred_text[:lead_len] + "@" + stripped_pred
      res += pred_text
      if not self.predicate.trailing_trivia:
        res += " "

    res += self.opcode

    for i, op in enumerate(self.operands):
      op_text = op.to_text()
      if not op.leading_trivia:
        res += (", " + op_text) if i > 0 else (" " + op_text)
      else:
        res += op_text

    if not self.trailing_trivia:
      res += ";"
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class NvidiaSassLabel(IsaLabel, NvidiaSassOperand):
  """Represent a jump target label declaration (`NAME:` or `.L_x_0:`).

  Attributes:
      name: The label identifier (without trailing colon).
  """

  name: str = ""

  def __init__(
    self,
    name: str = "",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize NvidiaSassLabel.

    Args:
        name: Label identifier.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Subclass field values forwarded to IsaLabel.
    """
    super().__init__(
      name=name,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
      **kwargs,
    )


class NvidiaSassLabelRef(NvidiaSassLabel):
  """Represent a branch/jump target label operand (`L_LOOP` or `` `(.L_x_0) ``).

  Attributes:
      name: The target label identifier.
      wrapped: If `True`, renders in `nvdisasm` `` `(<name>) `` branch-target syntax.
  """

  wrapped: bool = False

  def __init__(
    self,
    name: str = "",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    *,
    wrapped: bool = False,
  ) -> None:
    """Initialize NvidiaSassLabelRef.

    Args:
        name: Target label identifier.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        wrapped: Whether to format in `nvdisasm` `` `(<name>) `` wrapper notation.
    """
    super().__init__(
      name=name,
      leading_trivia=leading_trivia,
      trailing_trivia=trailing_trivia,
      wrapped=wrapped,
    )

  @override
  def to_text(self) -> str:
    """Render the branch target label reference without a trailing colon.

    Returns:
        Label identifier (or `` `(<name>) `` when `wrapped=True`) with surrounding trivia.
    """
    res = "".join(t.text for t in self.leading_trivia)
    res += f"`({self.name})" if self.wrapped else self.name
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class NvidiaSassFunctionHeader(NvidiaSassNode):
  """Represent a `cuobjdump --dump-sass` kernel banner (`Function : _Z6kernel...`).

  Attributes:
      name: Kernel function symbol identifier.
  """

  name: str = ""

  def __init__(
    self,
    name: str = "",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize NvidiaSassFunctionHeader.

    Args:
        name: Kernel function symbol identifier.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      name=name,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the `cuobjdump` function banner line.

    Returns:
        Formatted `Function : <name>` string with trivia.
    """
    res = "".join(t.text for t in self.leading_trivia)
    res += f"Function : {self.name}"
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class NvidiaSassDirective(IsaDirective, NvidiaSassNode):
  """Represent an assembler directive (`.headerflags`, `.section`, `.type`, `.global`).

  Attributes:
      name: Directive name without leading dot.
      params: List of string parameters.
  """

  def __init__(
    self,
    name: str = "",
    params: list[str] | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize NvidiaSassDirective.

    Args:
        name: Directive name.
        params: Optional list of string parameters.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      name=name,
      params=params,
      leading_trivia=leading_trivia,
      trailing_trivia=trailing_trivia,
    )


class NvidiaSassComment(IsaComment, NvidiaSassNode):
  """Represent a line comment (`// ...`).

  Attributes:
      text: Comment body content.
      prefix: Comment token prefix (`"//"`).
  """

  text: str = ""
  prefix: str = "//"

  def __init__(
    self,
    text: str = "",
    prefix: str = "//",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize NvidiaSassComment.

    Args:
        text: Comment text.
        prefix: Comment prefix.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      text=text,
      prefix=prefix,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )


class NvidiaSassModule(IsaModule[NvidiaSassNode], NvidiaSassNode):
  """Represent a complete NVIDIA_SASS code module.

  Attributes:
      statements: Ordered list of statement CST nodes in the module.
  """

  def __init__(
    self,
    statements: typing.Sequence[NvidiaSassNode] | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize NvidiaSassModule.

    Args:
        statements: List of statements in the module.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      statements=statements,
      leading_trivia=leading_trivia,
      trailing_trivia=trailing_trivia,
    )
