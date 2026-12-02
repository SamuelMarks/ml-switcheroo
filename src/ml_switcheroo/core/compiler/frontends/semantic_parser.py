"""Semantic RdnaComment Parser for ML-Switcheroo lifters.

This module provides a Lark-based parser for semantic comments generated during
compilation, allowing lifters to reconstruct high-level graphs from assembly
without relying on regex.
"""

import typing

import pydantic
from lark import Lark, Token, Transformer
from lark.exceptions import LarkError
from typing_extensions import override

from ml_switcheroo.core.compiler.ir import (
  Err,
  LogicalEdge,
  LogicalGraph,
  LogicalNode,
  Ok,
  ProvenGraph,
  Result,
  SchemaValidPhase,
  format_ir_domain_error,
)
from ml_switcheroo.core.compiler.proven_pipeline import lift_schema_valid
from ml_switcheroo.core.cst.base import Trivia as Trivia
from ml_switcheroo.errors import IrDomainFault
from ml_switcheroo.exceptions import FrontendError, SyntaxParseError


class SemanticMarker(pydantic.BaseModel):
  """Base class for all semantic markers.

  Attributes:
      leading_trivia: Leading whitespace or formatting before the marker.
  """

  model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

  leading_trivia: str = ""

  def to_text(self) -> str:
    """Reconstruct the original text representation of the marker.

    Returns:
        The reconstructed string representation.

    Raises:
        NotImplementedError: If the subclass does not implement this method.
    """
    raise NotImplementedError()


class SemanticInput(SemanticMarker):
  """Represent an Input marker.

  Attributes:
      name: The name of the input.
      kw_input_trivia: Optional trivia following the 'Input' keyword.
      name_trivia: Optional trivia following the name.
      tail: Optional trailing trivia/content.
  """

  name: str
  kw_input_trivia: Trivia | None = None
  name_trivia: Trivia | None = None
  tail: Trivia | None = None

  @override
  def to_text(self) -> str:
    """Reconstruct the original text of the Input marker.

    Returns:
        The reconstructed string representation.
    """
    parts = [self.leading_trivia, "Input"]
    if self.kw_input_trivia:
      parts.append(self.kw_input_trivia.text)
    parts.append(self.name)
    if self.name_trivia:
      parts.append(self.name_trivia.text)
    parts.append("->")
    if self.tail:
      parts.append(self.tail.text)
    return "".join(parts)


class SemanticBegin(SemanticMarker):
  """Represent a BEGIN block marker.

  Attributes:
      kind: The kind/type of the block.
      id: The identifier of the block.
      kw_begin_trivia: Optional trivia following the 'BEGIN' keyword.
      kind_trivia: Optional trivia following the kind.
      lparen_trivia: Optional trivia following the left parenthesis.
      id_trivia: Optional trivia following the identifier.
      tail: Optional trailing trivia/content.
  """

  kind: str
  id: str
  kw_begin_trivia: Trivia | None = None
  kind_trivia: Trivia | None = None
  lparen_trivia: Trivia | None = None
  id_trivia: Trivia | None = None
  tail: Trivia | None = None

  @override
  def to_text(self) -> str:
    """Reconstruct the original text of the BEGIN block marker.

    Returns:
        The reconstructed string representation.
    """
    parts = [self.leading_trivia, "BEGIN"]
    if self.kw_begin_trivia:
      parts.append(self.kw_begin_trivia.text)
    parts.append(self.kind)
    if self.kind_trivia:
      parts.append(self.kind_trivia.text)
    parts.append("(")
    if self.lparen_trivia:
      parts.append(self.lparen_trivia.text)
    parts.append(self.id)
    if self.id_trivia:
      parts.append(self.id_trivia.text)
    parts.append(")")
    if self.tail:
      parts.append(self.tail.text)
    return "".join(parts)


class SemanticEnd(SemanticMarker):
  """Represent an END block marker.

  Attributes:
      kind: The kind/type of the block.
      id: The identifier of the block.
      kw_end_trivia: Optional trivia following the 'END' keyword.
      kind_trivia: Optional trivia following the kind.
      lparen_trivia: Optional trivia following the left parenthesis.
      id_trivia: Optional trivia following the identifier.
      tail: Optional trailing trivia/content.
  """

  kind: str
  id: str
  kw_end_trivia: Trivia | None = None
  kind_trivia: Trivia | None = None
  lparen_trivia: Trivia | None = None
  id_trivia: Trivia | None = None
  tail: Trivia | None = None

  @override
  def to_text(self) -> str:
    """Reconstruct the original text of the END block marker.

    Returns:
        The reconstructed string representation.
    """
    parts = [self.leading_trivia, "END"]
    if self.kw_end_trivia:
      parts.append(self.kw_end_trivia.text)
    parts.append(self.kind)
    if self.kind_trivia:
      parts.append(self.kind_trivia.text)
    parts.append("(")
    if self.lparen_trivia:
      parts.append(self.lparen_trivia.text)
    parts.append(self.id)
    if self.id_trivia:
      parts.append(self.id_trivia.text)
    parts.append(")")
    if self.tail:
      parts.append(self.tail.text)
    return "".join(parts)


class SemanticUnmapped(SemanticMarker):
  """Represent an Unmapped Op marker.

  Attributes:
      api: The API/operation name.
      id: The identifier.
      kw_unmapped_trivia: Optional trivia following the 'Unmapped' keyword.
      kw_op_trivia: Optional trivia following the 'Op:' keyword.
      api_trivia: Optional trivia following the API name.
      lparen_trivia: Optional trivia following the left parenthesis.
      id_trivia: Optional trivia following the identifier.
      tail: Optional trailing trivia/content.
  """

  api: str
  id: str
  kw_unmapped_trivia: Trivia | None = None
  kw_op_trivia: Trivia | None = None
  api_trivia: Trivia | None = None
  lparen_trivia: Trivia | None = None
  id_trivia: Trivia | None = None
  tail: Trivia | None = None

  @override
  def to_text(self) -> str:
    """Reconstruct the original text of the Unmapped Op marker.

    Returns:
        The reconstructed string representation.
    """
    parts = [self.leading_trivia, "Unmapped"]
    if self.kw_unmapped_trivia:
      parts.append(self.kw_unmapped_trivia.text)
    parts.append("Op:")
    if self.kw_op_trivia:
      parts.append(self.kw_op_trivia.text)
    parts.append(self.api)
    if self.api_trivia:
      parts.append(self.api_trivia.text)
    parts.append("(")
    if self.lparen_trivia:
      parts.append(self.lparen_trivia.text)
    parts.append(self.id)
    if self.id_trivia:
      parts.append(self.id_trivia.text)
    parts.append(")")
    if self.tail:
      parts.append(self.tail.text)
    return "".join(parts)


class SemanticReturn(SemanticMarker):
  """Represent a Return marker.

  Attributes:
      tail: Optional trailing trivia/content.
  """

  tail: Trivia | None = None

  @override
  def to_text(self) -> str:
    """Reconstruct the original text of the Return marker.

    Returns:
        The reconstructed string representation.
    """
    parts = [self.leading_trivia, "Return:"]
    if self.tail:
      parts.append(self.tail.text)
    return "".join(parts)


SEMANTIC_GRAMMAR = r"""
    ?start: marker_start

    marker_start: [TRIVIA] marker

    ?marker: input | begin | end | unmapped | return_marker

    KW_INPUT: "Input"
    KW_BEGIN: "BEGIN"
    KW_END: "END"
    KW_UNMAPPED: "Unmapped"
    KW_OP: "Op:"
    KW_RETURN: "Return:"
    LPAREN: "("
    RPAREN: ")"
    ARROW: "->"

    TRIVIA: /[ \t\n\r]+/
    TAIL: /[\s\S]+/

    input: KW_INPUT [TRIVIA] CNAME [TRIVIA] ARROW [TAIL]
    begin: KW_BEGIN [TRIVIA] CNAME [TRIVIA] LPAREN [TRIVIA] CNAME [TRIVIA] RPAREN [TAIL]
    end: KW_END [TRIVIA] CNAME [TRIVIA] LPAREN [TRIVIA] CNAME [TRIVIA] RPAREN [TAIL]
    unmapped: KW_UNMAPPED [TRIVIA] KW_OP [TRIVIA] OP_NAME [TRIVIA] LPAREN [TRIVIA] CNAME [TRIVIA] RPAREN [TAIL]
    return_marker: KW_RETURN [TAIL]

    OP_NAME: /[a-zA-Z0-9_\.]+/

    %import common.CNAME
"""


def _opt_trivia(token: Token | None) -> Trivia | None:
  """Map a Lark Token into a Trivia object.

  Args:
      token: The Lark token to convert, or None.

  Returns:
      A Trivia object if the token is not None, otherwise None.
  """
  return Trivia(str(token)) if token is not None else None


class _SemanticTransformer(Transformer[Token, SemanticMarker]):
  """Transform parsed AST nodes into semantic marker instances."""

  def input(self, children: list[Token | None]) -> SemanticInput:
    """Transform an input rule into a SemanticInput.

    Args:
        children: A list of parsed tokens representing the input marker components.

    Returns:
        A populated SemanticInput instance.
    """
    return SemanticInput(
      name=str(children[2]),
      kw_input_trivia=_opt_trivia(children[1]),
      name_trivia=_opt_trivia(children[3]),
      tail=_opt_trivia(children[5]),
    )

  def begin(self, children: list[Token | None]) -> SemanticBegin:
    """Transform a begin rule into a SemanticBegin.

    Args:
        children: A list of parsed tokens representing the BEGIN block components.

    Returns:
        A populated SemanticBegin instance.
    """
    return SemanticBegin(
      kind=str(children[2]),
      id=str(children[6]),
      kw_begin_trivia=_opt_trivia(children[1]),
      kind_trivia=_opt_trivia(children[3]),
      lparen_trivia=_opt_trivia(children[5]),
      id_trivia=_opt_trivia(children[7]),
      tail=_opt_trivia(children[9]),
    )

  def end(self, children: list[Token | None]) -> SemanticEnd:
    """Transform an end rule into a SemanticEnd.

    Args:
        children: A list of parsed tokens representing the END block components.

    Returns:
        A populated SemanticEnd instance.
    """
    return SemanticEnd(
      kind=str(children[2]),
      id=str(children[6]),
      kw_end_trivia=_opt_trivia(children[1]),
      kind_trivia=_opt_trivia(children[3]),
      lparen_trivia=_opt_trivia(children[5]),
      id_trivia=_opt_trivia(children[7]),
      tail=_opt_trivia(children[9]),
    )

  def unmapped(self, children: list[Token | None]) -> SemanticUnmapped:
    """Transform an unmapped rule into a SemanticUnmapped.

    Args:
        children: A list of parsed tokens representing the unmapped marker components.

    Returns:
        A populated SemanticUnmapped instance.
    """
    return SemanticUnmapped(
      api=str(children[4]),
      id=str(children[8]),
      kw_unmapped_trivia=_opt_trivia(children[1]),
      kw_op_trivia=_opt_trivia(children[3]),
      api_trivia=_opt_trivia(children[5]),
      lparen_trivia=_opt_trivia(children[7]),
      id_trivia=_opt_trivia(children[9]),
      tail=_opt_trivia(children[11]),
    )

  def return_marker(self, children: list[Token | None]) -> SemanticReturn:
    """Transform a return_marker rule into a SemanticReturn.

    Args:
        children: A list of parsed tokens representing the return marker components.

    Returns:
        A populated SemanticReturn instance.
    """
    return SemanticReturn(
      tail=_opt_trivia(children[1]),
    )

  def marker_start(self, children: list[Token | SemanticMarker | None]) -> SemanticMarker:
    """Transform a marker_start rule into a SemanticMarker with leading trivia.

    Args:
        children: A list containing optional leading trivia and the semantic marker itself.

    Returns:
        The semantic marker with its leading trivia field populated.

    Raises:
        SyntaxParseError: If the parsed child is not a ``SemanticMarker`` instance.
    """
    m = children[1]
    if not isinstance(m, SemanticMarker):
      raise SyntaxParseError(f"Expected SemanticMarker, got {type(m).__name__}")
    return m.model_copy(update={"leading_trivia": str(children[0]) if children[0] else ""})


_CACHED_PARSER = None


class SemanticCommentParser:
  """Parse semantic comments.

  Attributes:
      parser: The Lark LALR parser instance.
  """

  def __init__(self) -> None:
    """Initialize the SemanticCommentParser and its underlying LALR parser."""
    global _CACHED_PARSER
    if _CACHED_PARSER is None:
      _CACHED_PARSER = Lark(SEMANTIC_GRAMMAR, parser="lalr")
    self.parser = _CACHED_PARSER

  def parse(self, text: str) -> SemanticMarker | None:
    """Parse a semantic comment string into a strongly typed marker.

    Args:
        text: The comment text to parse.

    Returns:
        A SemanticMarker instance if successfully parsed, None otherwise.
    """
    try:
      tree = self.parser.parse(text)
      transformer = _SemanticTransformer()
      marker: SemanticMarker = transformer.transform(tree)
      return marker
    except (LarkError, SyntaxParseError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
      return None

  def lift_to_proven_graph(
    self,
    comments: typing.Sequence[str],
    *,
    graph_name: str = "SemanticGraph",
  ) -> Result[FrontendError, ProvenGraph[SchemaValidPhase]]:
    """Lift a sequence of semantic comment lines into a ``ProvenGraph[SchemaValidPhase]``.

    Args:
        comments: Ordered sequence of assembly comment strings (without ``;``/``//`` prefix).
        graph_name: Name assigned to the constructed ``LogicalGraph``.

    Returns:
        ``Ok(ProvenGraph[SchemaValidPhase])`` on valid marker structure, or ``Err(FrontendError)``.
    """
    nodes: dict[str, LogicalNode] = {}
    edges: list[LogicalEdge] = []
    prev_id: str | None = None
    open_block: str | None = None

    for raw_line in comments:
      clean = raw_line.strip()
      if not clean:
        continue
      marker = self.parse(clean)
      if marker is None:
        return Err(FrontendError(f"Unrecognized semantic marker: {clean!r}"))
      if isinstance(marker, SemanticInput):
        nodes[marker.name] = LogicalNode(id=marker.name, op_type="Input")
        prev_id = marker.name
      elif isinstance(marker, SemanticBegin):
        nodes[marker.id] = LogicalNode(
          id=marker.id,
          op_type=marker.kind or "CustomOp",
        )
        if prev_id is not None and prev_id != marker.id:
          edges.append(LogicalEdge(source=prev_id, target=marker.id))
        open_block = marker.id
      elif isinstance(marker, SemanticEnd):
        if open_block is not None and marker.id != open_block:
          return Err(FrontendError(f"Mismatched END marker '{marker.id}' for BEGIN '{open_block}'"))
        prev_id = marker.id
        open_block = None
      elif isinstance(marker, SemanticUnmapped):
        nodes[marker.id] = LogicalNode(
          id=marker.id,
          op_type=marker.api or "UnmappedOp",
        )
        if prev_id is not None and prev_id != marker.id:
          edges.append(LogicalEdge(source=prev_id, target=marker.id))
        prev_id = marker.id
      else:
        nodes["output"] = LogicalNode(id="output", op_type="Output")
        if prev_id is not None:
          edges.append(LogicalEdge(source=prev_id, target="output"))

    if open_block is not None:
      return Err(FrontendError(f"Unclosed BEGIN marker '{open_block}'"))

    graph = LogicalGraph(name=graph_name, nodes=nodes, edges=edges)
    schema_res = lift_schema_valid(graph)
    if isinstance(schema_res, Ok):
      return Ok(schema_res.value)
    return Err(
      FrontendError(
        format_ir_domain_error(schema_res.error),
        domain_error=IrDomainFault(schema_res.error),
      )
    )


SemanticParser = SemanticCommentParser
