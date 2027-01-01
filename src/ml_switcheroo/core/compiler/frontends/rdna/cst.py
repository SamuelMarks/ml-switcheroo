"""RDNA Concrete Syntax Tree (CST) Nodes.

Defines strict, trivia-preserving data structures for the AMD RDNA / AMDHSA syntax tree,
supporting SGPR/VGPR/AGPR ranges, special hardware registers (`vcc_lo`, `exec_lo`, `null`, `m0`, `scc`),
VOP3 source modifiers (`-v1`, `|v1|`, `-|v1|`), space-separated trailing instruction modifiers
(`offset:16`, `glc`, `row_shr:1`, `op_sel:[1,0]`, `vmcnt(0)`), GFX11+ VOPD dual-issue (`::`) instructions,
and multi-line `.amdhsa_kernel` / `.amdgpu_metadata` Code Object v5 metadata blocks.
"""

from __future__ import annotations

import typing

import pydantic
from typing_extensions import override

from ml_switcheroo.core.compiler.isa.cst import (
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
from ml_switcheroo.core.cst.base import CstFieldValue, CSTNode


def _format_vop3_modifiers(core: str, *, negated: bool, absolute: bool) -> str:
  """Wrap an RDNA register or operand string with VOP3 `-` / `|...|` source modifiers.

  Args:
      core: Bare register or operand identifier (e.g. `'v1'`, `'s4'`, `'vcc_lo'`).
      negated: Whether VOP3 source negation (`-`) is applied.
      absolute: Whether VOP3 absolute value (`|...|`) is applied.

  Returns:
      Formatted operand string with VOP3 modifiers applied.
  """
  wrapped = f"|{core}|" if absolute else core
  return f"-{wrapped}" if negated else wrapped


class RdnaNode(IsaNode):
  """Abstract base class for all RDNA CST nodes."""

  def __init__(
    self,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize RdnaNode.

    Args:
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Subclass field values forwarded to IsaNode.
    """
    super().__init__(leading_trivia=leading_trivia, trailing_trivia=trailing_trivia, **kwargs)


class RdnaOperand(IsaOperand, RdnaNode):
  """Base class for instruction operands."""

  def __init__(
    self,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize RdnaOperand.

    Args:
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Subclass field values forwarded to IsaOperand.
    """
    super().__init__(leading_trivia=leading_trivia, trailing_trivia=trailing_trivia, **kwargs)


class RdnaLabelRef(RdnaOperand):
  """Represent a reference to a branch target or symbol label.

  Attributes:
      name: The label identifier (`str`).
  """

  name: str = ""

  def __init__(
    self,
    name: str = "",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    **kwargs: CstFieldValue,
  ) -> None:
    """Initialize RdnaLabelRef.

    Args:
        name: Label identifier.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        **kwargs: Additional subclass fields forwarded to RdnaOperand.
    """
    super().__init__(
      name=name,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
      **kwargs,
    )

  @override
  def to_text(self) -> str:
    """Render the label reference.

    Returns:
        Rendered text representation of the label reference.
    """
    res = "".join(t.text for t in self.leading_trivia)
    res += self.name
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaSpecialReg(RdnaLabelRef, IsaRegister):
  """Represent an AMDGPU special hardware register (`vcc_lo`, `exec_lo`, `null`, `m0`, `scc`, `ttmp0`).

  Inherits from both `RdnaLabelRef` and `IsaRegister` so existing label-ref AST assertions
  on bare special identifiers (`exec`) remain compatible while register-aware passes recognize it.

  Attributes:
      negated: Whether VOP3 source negation (`-`) is applied (`bool`).
      absolute: Whether VOP3 absolute value (`|...|`) is applied (`bool`).
  """

  negated: bool = False
  absolute: bool = False

  def __init__(
    self,
    name: str = "vcc_lo",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    *,
    negated: bool = False,
    absolute: bool = False,
  ) -> None:
    """Initialize RdnaSpecialReg.

    Args:
        name: Special register identifier (`'vcc_lo'`, `'exec_lo'`, `'null'`, `'m0'`, `'scc'`, etc.).
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        negated: Optional VOP3 negation modifier flag.
        absolute: Optional VOP3 absolute-value modifier flag.
    """
    super().__init__(
      name=name,
      negated=negated,
      absolute=absolute,
      leading_trivia=leading_trivia,
      trailing_trivia=trailing_trivia,
    )

  @override
  def to_text(self) -> str:
    """Render the special register with optional VOP3 modifiers.

    Returns:
        Rendered special register text.
    """
    res = "".join(t.text for t in self.leading_trivia)
    res += _format_vop3_modifiers(self.name, negated=self.negated, absolute=self.absolute)
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaSGPR(IsaRegister, RdnaOperand):
  """Represent a Scalar General Purpose Register (`s0..s105` or `s[lo:hi]`).

  Attributes:
      index: Starting register index (`int`).
      count: Contiguous register count; `> 1` renders `s[index:index+count-1]` (`int`).
      negated: Whether VOP3 source negation (`-`) is applied (`bool`).
      absolute: Whether VOP3 absolute value (`|...|`) is applied (`bool`).
  """

  index: int = 0
  count: int = 1
  negated: bool = False
  absolute: bool = False

  def __init__(
    self,
    index: int = 0,
    count: int = 1,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    *,
    negated: bool = False,
    absolute: bool = False,
  ) -> None:
    """Initialize RdnaSGPR.

    Args:
        index: Starting register index.
        count: Register count.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        negated: Optional VOP3 source negation flag.
        absolute: Optional VOP3 source absolute-value flag.
    """
    super().__init__(
      index=index,
      count=count,
      negated=negated,
      absolute=absolute,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the RdnaSGPR with optional VOP3 modifiers.

    Returns:
        Rendered text representation of the SGPR.
    """
    res = "".join(t.text for t in self.leading_trivia)
    core = f"s[{self.index}:{self.index + self.count - 1}]" if self.count > 1 else f"s{self.index}"
    res += _format_vop3_modifiers(core, negated=self.negated, absolute=self.absolute)
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaVGPR(IsaRegister, RdnaOperand):
  """Represent a Vector General Purpose Register (`v0..v255` or `v[lo:hi]`).

  Attributes:
      index: Starting register index (`int`).
      count: Contiguous register count; `> 1` renders `v[index:index+count-1]` (`int`).
      negated: Whether VOP3 source negation (`-`) is applied (`bool`).
      absolute: Whether VOP3 absolute value (`|...|`) is applied (`bool`).
  """

  index: int = 0
  count: int = 1
  negated: bool = False
  absolute: bool = False

  def __init__(
    self,
    index: int = 0,
    count: int = 1,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    *,
    negated: bool = False,
    absolute: bool = False,
  ) -> None:
    """Initialize RdnaVGPR.

    Args:
        index: Starting register index.
        count: Register count.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        negated: Optional VOP3 source negation flag.
        absolute: Optional VOP3 source absolute-value flag.
    """
    super().__init__(
      index=index,
      count=count,
      negated=negated,
      absolute=absolute,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the RdnaVGPR with optional VOP3 modifiers.

    Returns:
        Rendered text representation of the VGPR.
    """
    res = "".join(t.text for t in self.leading_trivia)
    core = f"v[{self.index}:{self.index + self.count - 1}]" if self.count > 1 else f"v{self.index}"
    res += _format_vop3_modifiers(core, negated=self.negated, absolute=self.absolute)
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaAGPR(IsaRegister, RdnaOperand):
  """Represent an Accumulator General Purpose Register (`a0..a255` or `a[lo:hi]`).

  Attributes:
      index: Starting accumulator register index (`int`).
      count: Contiguous register count; `> 1` renders `a[index:index+count-1]` (`int`).
      negated: Whether VOP3 source negation (`-`) is applied (`bool`).
      absolute: Whether VOP3 absolute value (`|...|`) is applied (`bool`).
  """

  index: int = 0
  count: int = 1
  negated: bool = False
  absolute: bool = False

  def __init__(
    self,
    index: int = 0,
    count: int = 1,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    *,
    negated: bool = False,
    absolute: bool = False,
  ) -> None:
    """Initialize RdnaAGPR.

    Args:
        index: Starting accumulator register index.
        count: Register count.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        negated: Optional VOP3 source negation flag.
        absolute: Optional VOP3 source absolute-value flag.
    """
    super().__init__(
      index=index,
      count=count,
      negated=negated,
      absolute=absolute,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the RdnaAGPR with optional VOP3 modifiers.

    Returns:
        Rendered text representation of the AGPR.
    """
    res = "".join(t.text for t in self.leading_trivia)
    core = f"a[{self.index}:{self.index + self.count - 1}]" if self.count > 1 else f"a{self.index}"
    res += _format_vop3_modifiers(core, negated=self.negated, absolute=self.absolute)
    res += "".join(t.text for t in self.trailing_trivia)
    return res


def c_SGPR(idx: int) -> RdnaSGPR:
  """Construct a single-dword `RdnaSGPR` at `idx`.

  Args:
      idx: Physical SGPR index (`0..105`).

  Returns:
      New `RdnaSGPR` instance.
  """
  return RdnaSGPR(index=idx)


def c_VGPR(idx: int) -> RdnaVGPR:
  """Construct a single-dword `RdnaVGPR` at `idx`.

  Args:
      idx: Physical VGPR index (`0..255`).

  Returns:
      New `RdnaVGPR` instance.
  """
  return RdnaVGPR(index=idx)


def c_AGPR(idx: int) -> RdnaAGPR:
  """Construct a single-dword `RdnaAGPR` at `idx`.

  Args:
      idx: Physical AGPR index (`0..255`).

  Returns:
      New `RdnaAGPR` instance.
  """
  return RdnaAGPR(index=idx)


RdnaReg: typing.TypeAlias = RdnaVGPR | RdnaSGPR | RdnaAGPR | RdnaSpecialReg


class RdnaImmediate(IsaImmediate, RdnaOperand):
  """Represent a literal numeric constant value.

  Attributes:
      value: Numeric integer or floating-point value (`int | float`).
      is_hex: Whether to format `value` in hexadecimal (`bool`).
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
    """Initialize RdnaImmediate.

    Args:
        value: Numeric value.
        is_hex: Whether to render as hex.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      value=value,
      is_hex=is_hex,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )


class RdnaModifier(RdnaOperand):
  """Represent an instruction modifier or attribute (`glc`, `off`, `offset:16`, `row_shr:1`, `op_sel:[1,0]`).

  Attributes:
      name: The modifier token string (`str`).
  """

  name: str = ""

  def __init__(
    self,
    name: str = "",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaModifier.

    Args:
        name: Modifier string.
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
    """Render the modifier.

    Returns:
        Rendered text representation of the modifier.
    """
    res = "".join(t.text for t in self.leading_trivia)
    res += self.name
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaMemory(IsaMemory, RdnaOperand):
  """Represent an RDNA memory address operand (`v[0:1]`, `s[4:5] offset:16`).

  Attributes:
      base: Base address register or string (`RdnaSGPR | RdnaVGPR | RdnaAGPR | IsaRegister | str`).
      offset: Optional immediate byte offset (`int | None`).
  """

  base: RdnaSGPR | RdnaVGPR | RdnaAGPR | IsaRegister | str = pydantic.Field(default_factory=lambda: c_VGPR(0))
  offset: int | None = None

  def __init__(
    self,
    base: RdnaSGPR | RdnaVGPR | RdnaAGPR | IsaRegister | str | None = None,
    offset: int | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaMemory.

    Args:
        base: Base register.
        offset: Byte offset.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      base=base if base is not None else c_VGPR(0),
      offset=offset,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the memory operand.

    Returns:
        Rendered text representation of the memory address.
    """
    res = "".join(t.text for t in self.leading_trivia)
    base_str = self.base.to_text() if isinstance(self.base, CSTNode) else str(self.base)
    res += base_str
    if self.offset is not None and self.offset != 0:
      res += f" offset:{self.offset}"
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaInstruction(IsaInstruction, RdnaNode):
  """Represent a single RDNA instruction statement.

  Attributes:
      opcode: Instruction mnemonic (`str`).
      operands: Comma-separated operand CST nodes (`list[IsaNode]`).
      modifiers: Space-separated trailing modifier CST nodes (`list[RdnaModifier]`).
  """

  opcode: str = ""
  operands: list[IsaNode] = pydantic.Field(default_factory=list)
  modifiers: list[RdnaModifier] = pydantic.Field(default_factory=list)

  def __init__(
    self,
    opcode: str = "",
    operands: typing.Sequence[RdnaNode | IsaNode] | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
    *,
    modifiers: typing.Sequence[RdnaModifier] | None = None,
  ) -> None:
    """Initialize RdnaInstruction.

    Args:
        opcode: Instruction mnemonic.
        operands: Optional list of comma-separated operand nodes.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
        modifiers: Optional sequence of space-separated trailing `RdnaModifier` nodes.
    """
    super().__init__(
      opcode=opcode,
      operands=list(operands) if operands is not None else [],
      modifiers=list(modifiers) if modifiers is not None else [],
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def _post_init(self) -> None:
    """Validate instruction post-initialization.

    Raises:
        ValueError: If the opcode contains spaces.
    """
    super()._post_init()
    if " " in self.opcode:
      raise ValueError("Invalid RDNA opcode")

  @override
  def to_text(self) -> str:
    """Render the instruction with comma-separated operands and space-separated trailing modifiers.

    Returns:
        Rendered text representation of the instruction.
    """
    res = "".join(t.text for t in self.leading_trivia)
    res += self.opcode

    for i, op in enumerate(self.operands):
      op_text = op.to_text()
      if not op.leading_trivia:
        if i > 0:
          res += ", " + op_text
        else:
          res += " " + op_text
      else:
        res += op_text

    for mod in self.modifiers:
      mod_text = mod.to_text()
      if not mod.leading_trivia:
        res += " " + mod_text
      else:
        res += mod_text

    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaDualInstruction(RdnaNode):
  """Represent a GFX11/GFX12 Wave32 VOPD dual-issue instruction (`op_x :: op_y`).

  Attributes:
      op_x: First (X-pipe) VOPD instruction (`RdnaInstruction`).
      op_y: Second (Y-pipe) VOPD instruction (`RdnaInstruction`).
  """

  op_x: RdnaInstruction = pydantic.Field(default_factory=lambda: RdnaInstruction(opcode="v_dual_mov_b32"))
  op_y: RdnaInstruction = pydantic.Field(default_factory=lambda: RdnaInstruction(opcode="v_dual_mov_b32"))

  def __init__(
    self,
    op_x: RdnaInstruction | None = None,
    op_y: RdnaInstruction | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaDualInstruction.

    Args:
        op_x: Primary X-pipe `RdnaInstruction`.
        op_y: Secondary Y-pipe `RdnaInstruction`.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      op_x=op_x if op_x is not None else RdnaInstruction(opcode="v_dual_mov_b32"),
      op_y=op_y if op_y is not None else RdnaInstruction(opcode="v_dual_mov_b32"),
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the VOPD dual-issue instruction pair joined with ``"::"``.

    Returns:
        Rendered VOPD dual-issue line.
    """
    res = "".join(t.text for t in self.leading_trivia)
    res += f"{self.op_x.to_text().strip()} :: {self.op_y.to_text().strip()}"
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaMetadataBlock(RdnaNode):
  """Represent a multi-line `.amdhsa_kernel` or `.amdgpu_metadata` AMDHSA Code Object v5 block.

  Attributes:
      directive_name: Block kind without leading dot (`'amdhsa_kernel'` or `'amdgpu_metadata'`).
      header_line: Opening directive line (`str`).
      body_lines: Ordered inner directive or YAML lines (`list[str]`).
      footer_line: Closing `.end_amdhsa_kernel` or `.end_amdgpu_metadata` line (`str`).
  """

  directive_name: str = "amdhsa_kernel"
  header_line: str = ".amdhsa_kernel switcheroo_kernel"
  body_lines: list[str] = pydantic.Field(default_factory=list)
  footer_line: str = ".end_amdhsa_kernel"

  def __init__(
    self,
    directive_name: str = "amdhsa_kernel",
    header_line: str = ".amdhsa_kernel switcheroo_kernel",
    body_lines: typing.Sequence[str] | None = None,
    footer_line: str = ".end_amdhsa_kernel",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaMetadataBlock.

    Args:
        directive_name: Block directive stem (`'amdhsa_kernel'` or `'amdgpu_metadata'`).
        header_line: Opening directive line.
        body_lines: Ordered body lines inside the block.
        footer_line: Closing `.end_*` directive line.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      directive_name=directive_name,
      header_line=header_line,
      body_lines=list(body_lines) if body_lines is not None else [],
      footer_line=footer_line,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )

  @override
  def to_text(self) -> str:
    """Render the multi-line metadata block to AMDHSA assembly text.

    Returns:
        Rendered multi-line metadata block string.
    """
    nl = "\n"
    res = "".join(t.text for t in self.leading_trivia)
    lines = [self.header_line, *self.body_lines, self.footer_line]
    res += nl.join(lines)
    res += "".join(t.text for t in self.trailing_trivia)
    return res


class RdnaLabel(IsaLabel, RdnaNode):
  """Represent a jump target label declaration.

  Attributes:
      name: The label identifier (`str`).
  """

  name: str = ""

  def __init__(
    self,
    name: str = "",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaLabel.

    Args:
        name: Label identifier.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      name=name,
      leading_trivia=leading_trivia if leading_trivia is not None else [],
      trailing_trivia=trailing_trivia if trailing_trivia is not None else [],
    )


class RdnaDirective(IsaDirective, RdnaNode):
  """Represent an assembler directive (e.g. `.amdgcn_target`, `.text`, `.p2align`)."""

  def __init__(
    self,
    name: str = "",
    params: list[str] | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaDirective.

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


class RdnaComment(IsaComment, RdnaNode):
  """Represent a line comment (`;` or `//`).

  Attributes:
      text: The comment body text (`str`).
      prefix: Comment token prefix (`';'` or `'//'`).
  """

  text: str = ""
  prefix: str = ";"

  def __init__(
    self,
    text: str = "",
    prefix: str = ";",
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaComment.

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


class RdnaModule(IsaModule[RdnaNode], RdnaNode):
  """Represent a complete RDNA assembly module."""

  def __init__(
    self,
    statements: typing.Sequence[RdnaNode] | None = None,
    leading_trivia: TriviaInput = None,
    trailing_trivia: TriviaInput = None,
  ) -> None:
    """Initialize RdnaModule.

    Args:
        statements: Ordered statements in the module.
        leading_trivia: Optional leading trivia.
        trailing_trivia: Optional trailing trivia.
    """
    super().__init__(
      statements=statements,
      leading_trivia=leading_trivia,
      trailing_trivia=trailing_trivia,
    )
