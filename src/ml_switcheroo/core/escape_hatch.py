"""Multi-Dialect Escape Hatch Mechanism for Untranslatable Code.

Provides closed algebraic data types (`LineCommentSyntax`, `BlockCommentSyntax`,
`DialectCommentSyntax`, `EscapeHatchNotice`) and the `EscapeHatch` protocol for
wrapping untranslatable statements or operations with standardized comment markers
and actionable completion hints across Python, C++, MLIR, StableHLO, SASS, RDNA,
WGSL, WAT, LaTeX/TikZ, and HTML targets.
"""

from __future__ import annotations

import dataclasses
import types
import typing

import libcst as cst
from typing_extensions import assert_never

from ml_switcheroo.core.diagnostics import Diagnostic, DiagnosticSeverity, SourceSpan

T = typing.TypeVar("T", bound=cst.CSTNode)

RAW_START_TAG: typing.Final[str] = "<SWITCHEROO_FAILED_TO_TRANS>"
RAW_END_TAG: typing.Final[str] = "</SWITCHEROO_FAILED_TO_TRANS>"


@dataclasses.dataclass(frozen=True, slots=True)
class LineCommentSyntax:
  """Single-line comment prefix for a target dialect (e.g. ``'#'``, ``'//'``, ``';'``, ``'%'``).

  Attributes:
      prefix: Leading single-line comment token.
  """

  prefix: str


@dataclasses.dataclass(frozen=True, slots=True)
class BlockCommentSyntax:
  """Delimited block comment syntax for markup dialects (e.g. ``'<!--'`` ... ``'-->'``).

  Attributes:
      open_delim: Opening block-comment token.
      close_delim: Closing block-comment token.
  """

  open_delim: str
  close_delim: str


DialectCommentSyntax: typing.TypeAlias = LineCommentSyntax | BlockCommentSyntax


@dataclasses.dataclass(frozen=True, slots=True)
class EscapeHatchNotice:
  """Structured diagnostic payload rendered into untranslatable target code blocks.

  Attributes:
      source_construct: Original source construct, API path, or operation identifier.
      target_dialect: Target framework, IR, or hardware dialect identifier.
      reason: Deterministic explanation of why automatic translation could not complete.
      hint: Optional actionable completion guidance for a human developer or LLM.
  """

  source_construct: str
  target_dialect: str
  reason: str
  hint: str | None = None


_PYTHON_COMMENT: typing.Final[LineCommentSyntax] = LineCommentSyntax("#")
_SLASH_COMMENT: typing.Final[LineCommentSyntax] = LineCommentSyntax("//")
_SEMICOLON_COMMENT: typing.Final[LineCommentSyntax] = LineCommentSyntax(";")
_WAT_COMMENT: typing.Final[LineCommentSyntax] = LineCommentSyntax(";;")
_TEX_COMMENT: typing.Final[LineCommentSyntax] = LineCommentSyntax("%")
_HTML_COMMENT: typing.Final[BlockCommentSyntax] = BlockCommentSyntax("<!--", "-->")

DIALECT_COMMENT_SYNTAX: typing.Final[typing.Mapping[str, DialectCommentSyntax]] = types.MappingProxyType(
  {
    "python": _PYTHON_COMMENT,
    "pytorch": _PYTHON_COMMENT,
    "cupy": _PYTHON_COMMENT,
    "dask": _PYTHON_COMMENT,
    "numba": _PYTHON_COMMENT,
    "dpnp": _PYTHON_COMMENT,
    "sparse": _PYTHON_COMMENT,
    "sparse_coo": _PYTHON_COMMENT,
    "awkward": _PYTHON_COMMENT,
    "pyarrow_compute": _PYTHON_COMMENT,
    "pure_python": _PYTHON_COMMENT,
    "ml_switcheroo_ir": _PYTHON_COMMENT,
    "c_slash": _SLASH_COMMENT,
    "wgsl": _SLASH_COMMENT,
    "llvm_cpp": _SLASH_COMMENT,
    "webgpu": _SLASH_COMMENT,
    "webgl": _SLASH_COMMENT,
    "cuda": _SLASH_COMMENT,
    "rocm": _SLASH_COMMENT,
    "metal": _SLASH_COMMENT,
    "onnx": _SLASH_COMMENT,
    "asm_semicolon": _SEMICOLON_COMMENT,
    "wat": _WAT_COMMENT,
    "wasm_simd": _WAT_COMMENT,
    "tex": _TEX_COMMENT,
    "html_dsl": _HTML_COMMENT,
  }
)


def resolve_dialect_comment_syntax(dialect: str) -> DialectCommentSyntax:
  """Resolve the canonical :data:`DialectCommentSyntax` for ``dialect``.

  Args:
      dialect: Target dialect or framework identifier (case-insensitive).

  Returns:
      Matching ``DialectCommentSyntax`` (defaults to ``LineCommentSyntax('#')``).
  """
  key = dialect.strip().lower()
  direct = DIALECT_COMMENT_SYNTAX.get(key)
  if direct is not None:
    return direct
  from ml_switcheroo.core.compiler.registry import get_registered_dialect_comment_syntax

  registered = get_registered_dialect_comment_syntax(key)
  return registered if registered is not None else _PYTHON_COMMENT


def format_comment_line(text: str, syntax: DialectCommentSyntax) -> str:
  """Format a single single-line text fragment using ``syntax``.

  Args:
      text: Single-line comment payload (without newline characters).
      syntax: Target ``DialectCommentSyntax`` sum-type member.

  Returns:
      Formatted comment line in the target dialect's syntax.
  """
  clean = text.replace("\r", " ").replace("\n", " ").strip()
  match syntax:
    case LineCommentSyntax(prefix=pfx):
      return f"{pfx} {clean}" if clean else pfx
    case BlockCommentSyntax(open_delim=op_tok, close_delim=cl_tok):
      safe = clean.replace(cl_tok, "")
      return f"{op_tok} {safe} {cl_tok}" if safe else f"{op_tok} {cl_tok}"
    case _ as unreachable:
      assert_never(unreachable)


def _split_clean_lines(raw: str) -> list[str]:
  """Split a potentially multi-line message into non-empty stripped lines.

  Args:
      raw: Raw message string.

  Returns:
      Non-empty stripped lines, or ``['Unspecified translation failure.']`` if blank.
  """
  lines = [part.strip() for part in raw.splitlines() if part.strip()]
  return lines if lines else ["Unspecified translation failure."]


class EscapeHatch:
  """Handle the multi-dialect "Pass-Through" escape-hatch protocol.

  Wraps untranslatable CST statements or non-Python target blocks with standardized
  ``<SWITCHEROO_FAILED_TO_TRANS>`` comment markers and actionable hints.

  Attributes:
      START_MARKER: Python leading comment marker indicating start of untranslated block.
      END_MARKER: Python trailing comment marker indicating end of untranslated block.
  """

  START_MARKER: str = f"# {RAW_START_TAG}"
  END_MARKER: str = f"# {RAW_END_TAG}"

  @staticmethod
  def count_hatches(code: str) -> int:
    """Count the number of Python ``# <SWITCHEROO_FAILED_TO_TRANS>`` blocks in ``code``.

    Args:
        code: Generated source text to inspect.

    Returns:
        Non-negative count of ``START_MARKER`` occurrences.
    """
    return code.count(EscapeHatch.START_MARKER)

  @staticmethod
  def count_hatches_any_dialect(code: str) -> int:
    """Count ``<SWITCHEROO_FAILED_TO_TRANS>`` blocks across all dialect comment syntaxes.

    Args:
        code: Generated source text in any target dialect.

    Returns:
        Non-negative count of escape-hatch start markers.
    """
    return max(code.count(RAW_START_TAG), code.count(EscapeHatch.START_MARKER))

  @staticmethod
  def to_diagnostic(
    reason: str,
    span: SourceSpan | None = None,
    *,
    recommendation: str = "",
  ) -> Diagnostic:
    """Construct a structured ``ESCAPE_HATCH`` :class:`Diagnostic` for ``reason``.

    Args:
        reason: Human-readable explanation of why transpilation fell back to an escape hatch.
        span: Optional source location span.
        recommendation: Optional remediation hint for human or LLM completion.

    Returns:
        Structured :class:`Diagnostic` with ``DiagnosticSeverity.ESCAPE_HATCH``.
    """
    return Diagnostic(
      code="ESCAPE_HATCH",
      severity=DiagnosticSeverity.ESCAPE_HATCH,
      message=reason,
      recommendation=recommendation,
      span=span,
    )

  @staticmethod
  def render_dialect_block(
    notice: EscapeHatchNotice,
    syntax: DialectCommentSyntax | None = None,
    *,
    preserved_code: str = "",
    extra_comment_lines: typing.Sequence[str] = (),
  ) -> str:
    """Render a multi-dialect ``<SWITCHEROO_FAILED_TO_TRANS>`` comment block.

    Args:
        notice: Structured :class:`EscapeHatchNotice` describing the untranslatable construct.
        syntax: Explicit :data:`DialectCommentSyntax` (resolved from ``notice.target_dialect`` when ``None``).
        preserved_code: Optional verbatim code or placeholder statement emitted inside the block.
        extra_comment_lines: Optional supplementary comment lines (e.g. ``'Unmapped Op: ...'``).

    Returns:
        Multi-line string containing start marker, reason/hint metadata, optional code, and end marker.
    """
    resolved_syntax = syntax if syntax is not None else resolve_dialect_comment_syntax(notice.target_dialect)
    out_lines: list[str] = [format_comment_line(RAW_START_TAG, resolved_syntax)]
    out_lines.extend(format_comment_line(extra, resolved_syntax) for extra in extra_comment_lines if extra.strip())
    if notice.source_construct.strip():
      out_lines.append(
        format_comment_line(
          f"Untranslated construct: '{notice.source_construct.strip()}' -> target '{notice.target_dialect}'",
          resolved_syntax,
        )
      )
    out_lines.extend(
      format_comment_line(f"Reason: {reason_line}", resolved_syntax) for reason_line in _split_clean_lines(notice.reason)
    )
    if notice.hint is not None and notice.hint.strip():
      out_lines.extend(
        format_comment_line(f"Hint: {hint_line}", resolved_syntax) for hint_line in _split_clean_lines(notice.hint)
      )
    if preserved_code.strip():
      out_lines.extend(preserved_code.rstrip("\n").splitlines())
    out_lines.append(format_comment_line(RAW_END_TAG, resolved_syntax))
    return "\n".join(out_lines)

  @staticmethod
  def attach_note(
    node: T,
    note: str,
  ) -> T | cst.SimpleStatementLine | cst.BaseCompoundStatement:
    """Attach a non-failing ``# [Switcheroo Note]: ...`` leading comment to a CST statement.

    Args:
        node: Statement CST node supporting ``leading_lines``.
        note: Advisory note text.

    Returns:
        Statement CST node with prepended advisory comment lines, or ``node`` unchanged if unsupported.
    """
    if not isinstance(node, (cst.SimpleStatementLine, cst.BaseCompoundStatement)):
      return node
    note_lines = [cst.EmptyLine(comment=cst.Comment(f"# [Switcheroo Note]: {line}")) for line in _split_clean_lines(note)]
    try:
      current_leading = list(node.leading_lines)
      return node.with_changes(leading_lines=[*note_lines, *current_leading])
    except (TypeError, AttributeError):
      return node

  @staticmethod
  def mark_failure(
    node: T,
    reason: str,
    *,
    hint: str | None = None,
  ) -> T | cst.FlattenSentinel[cst.BaseStatement]:
    """Attach escape-hatch failure comments to a statement node and append an ellipsis end marker.

    Args:
        node: The CST statement node (typically ``original_node``) to preserve verbatim.
        reason: Human-readable explanation of the translation failure.
        hint: Optional actionable completion hint for a human developer or LLM.

    Returns:
        A ``FlattenSentinel`` containing the marked statement and trailing ``...`` sentinel,
        or ``node`` unchanged if ``node`` is not a statement supporting ``leading_lines``.
    """
    if not isinstance(node, (cst.SimpleStatementLine, cst.BaseCompoundStatement)):
      return node

    header_lines: list[cst.EmptyLine] = [
      cst.EmptyLine(comment=cst.Comment(EscapeHatch.START_MARKER)),
      *(cst.EmptyLine(comment=cst.Comment(f"# Reason: {line}")) for line in _split_clean_lines(reason)),
    ]
    if hint is not None and hint.strip():
      header_lines.extend(cst.EmptyLine(comment=cst.Comment(f"# Hint: {line}")) for line in _split_clean_lines(hint))

    try:
      current_leading = list(node.leading_lines)
      marked_node: cst.BaseStatement = node.with_changes(leading_lines=[*header_lines, *current_leading])
    except (TypeError, AttributeError):
      return node

    footer_node = cst.SimpleStatementLine(
      body=[cst.Expr(value=cst.Ellipsis())],
      leading_lines=[cst.EmptyLine(comment=cst.Comment(EscapeHatch.END_MARKER))],
    )

    stmts: list[cst.BaseStatement] = [marked_node, footer_node]
    return cst.FlattenSentinel(stmts)


__all__ = [
  "DIALECT_COMMENT_SYNTAX",
  "RAW_END_TAG",
  "RAW_START_TAG",
  "BlockCommentSyntax",
  "DialectCommentSyntax",
  "EscapeHatch",
  "EscapeHatchNotice",
  "LineCommentSyntax",
  "format_comment_line",
  "resolve_dialect_comment_syntax",
]
