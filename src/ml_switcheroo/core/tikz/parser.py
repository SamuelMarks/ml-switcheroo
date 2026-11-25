"""TikZ Parser (CST Reconstruction).

This module provides the `TikzParser` which consumes raw LaTeX/TikZ source code
and reconstructs the `TikzGraph` representation using a formal Lark grammar.
"""

import os
import typing

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.compiler.ir import LogicalGraph

from lark import Lark, Token, Transformer, Tree
from lark.exceptions import LarkError

from ml_switcheroo.core.cst.base import Trivia
from ml_switcheroo.core.tikz.nodes import (
  TikzBaseNode,
  TikzEdge,
  TikzGraph,
  TikzNode,
  TikzOption,
  TikzTable,
  TikzTextNode,
  TriviaNode,
)
from ml_switcheroo.exceptions import SyntaxParseError

TikzAtom: typing.TypeAlias = TikzBaseNode | Tree[Token] | Token | str | None
TikzParsedChild: typing.TypeAlias = TikzAtom | list[TikzAtom]


class TikzTransformer(Transformer[Token, TikzParsedChild]):
  """Transform a parsed TikZ AST into TikZ CST components."""

  @staticmethod
  def _partition_top_level_children(
    children: list[TikzParsedChild],
  ) -> tuple[list[TikzAtom], list[TriviaNode], list[TriviaNode]]:
    """Separate flattened element atoms from outer leading and trailing ``TriviaNode`` items.

    Args:
        children: Raw parsed child list passed to ``start``.

    Returns:
        Tuple of ``(elements, leading_trivia, trailing_trivia)``.
    """
    elements: list[TikzAtom] = []
    leading: list[TriviaNode] = []
    trailing: list[TriviaNode] = []
    for c in children:
      if isinstance(c, list):
        elements.extend(c)
      elif isinstance(c, TriviaNode):
        (leading if not elements else trailing).append(c)
    return elements, leading, trailing

  def start(self, children: list[TikzParsedChild]) -> TikzGraph:
    """Process the root start rule.

    Args:
        children: A list of parsed elements, environments, or trivia nodes.

    Returns:
        The reconstructed TikzGraph representing the entire parsed structure.
    """
    elements, leading, trailing = self._partition_top_level_children(children)
    graph_children: list[TikzBaseNode] = []
    found_env = False
    ended_env = False
    options: list[TikzOption] = []

    for el in elements:
      if isinstance(el, TriviaNode):
        if not found_env:
          leading.append(el)
        elif ended_env:
          trailing.append(el)
        else:
          graph_children.append(el)
      elif isinstance(el, str):
        if el.startswith("\\begin{tikzpicture}"):
          found_env = True
          if "[" in el and "]" in el:
            opts_str = el.split("[")[1].split("]")[0]
            options.extend(TikzOption(key=o.strip()) for o in opts_str.split(","))
        elif el == "\\end{tikzpicture}":
          ended_env = True
      elif isinstance(el, TikzGraph):
        return el.model_copy(
          update={
            "leading_trivia": [Trivia(text=t.content, kind=t.kind) for t in leading] + el.leading_trivia,
            "trailing_trivia": el.trailing_trivia + [Trivia(text=t.content, kind=t.kind) for t in trailing],
          }
        )
      elif isinstance(el, (TikzNode, TikzEdge)):
        graph_children.append(el)

    return TikzGraph(children=graph_children, options=options, leading_trivia=leading, trailing_trivia=trailing)

  def element(self, children: list[TikzParsedChild]) -> list[TikzParsedChild]:
    """Process an element.

    Args:
        children: The parsed contents of the element.

    Returns:
        A list of processed child nodes or elements.
    """
    return children

  def TIKZ_ENV_BEGIN(self, token: Token) -> str:
    """Process a TIKZ_ENV_BEGIN token.

    Args:
        token: The raw token representing the environment start.

    Returns:
        The token value as a string.
    """
    return str(token)

  def TIKZ_ENV_END(self, token: Token) -> str:
    """Process a TIKZ_ENV_END token.

    Args:
        token: The raw token representing the environment end.

    Returns:
        The token value as a string.
    """
    return str(token)

  def NAME(self, token: Token) -> str:
    """Process a NAME token.

    Args:
        token: The parsed NAME token.

    Returns:
        The token value as a string.
    """
    return str(token)

  def OPTION(self, token: Token) -> TikzOption:
    """Process an OPTION token.

    Args:
        token: The parsed OPTION token.

    Returns:
        A TikzOption object parsed from the token content.
    """
    return TikzOption(key=str(token))

  def COORD(self, token: Token) -> str:
    """Process a COORD token.

    Args:
        token: The coordinate token.

    Returns:
        The coordinate value as a string.
    """
    return str(token)

  def ALIGN(self, token: Token) -> str:
    """Process an ALIGN token.

    Args:
        token: The alignment token.

    Returns:
        The alignment value as a string.
    """
    return str(token)

  def EDGE_OP(self, token: Token) -> str:
    """Process an EDGE_OP token.

    Args:
        token: The edge operator token.

    Returns:
        The edge operator value as a string.
    """
    return str(token)

  def trivia(self, tokens: list[Token]) -> TriviaNode:
    """Combine WS and COMMENT tokens into a TriviaNode.

    Args:
        tokens: A list of whitespace and/or comment tokens.

    Returns:
        A TriviaNode wrapper for the consolidated trivia content.
    """
    content = "".join(str(t) for t in tokens)
    return TriviaNode(content=content)

  def IGNORE_TEXT(self, token: Token) -> TriviaNode:
    """Process an IGNORE_TEXT token.

    Args:
        token: The raw IGNORE_TEXT token.

    Returns:
        A TriviaNode wrapping the ignored text.
    """
    return TriviaNode(content=str(token))

  def node(self, children: list[TikzParsedChild]) -> TikzNode:
    """Process a node declaration.

    Args:
        children: The parsed children components of a node, including
            coordinates, content, ID, options, and trivia.

    Returns:
        A TikzNode object populated with ID, options, content, coordinates,
        and trivia.
    """
    leading = []
    node_id = ""
    x = 0.0
    y = 0.0
    options = []
    content: str | TikzTable = ""
    trailing = []

    # State tracking
    found_node = False

    for c in children:
      if isinstance(c, TriviaNode):
        if not found_node:
          leading.append(c)
        else:
          trailing.append(c)
      elif isinstance(c, TikzOption):
        options.append(c)
      elif isinstance(c, str):
        # It's a token like \node or structural string from grammar, or a wrapped token
        if c == "\\node":
          found_node = True
        elif not node_id and c not in ["(", ")", "at", "[", "]", "{", "}", ";", "\\node"]:
          node_id = c
        elif c not in ["(", ")", "at", "[", "]", "{", "}", ";", "\\node"]:
          # COORD could be string
          parts = str(c).split(",")
          if len(parts) == 2:
            try:
              x = float(parts[0].strip())
              y = float(parts[1].strip())
            except ValueError:
              pass
      elif isinstance(c, TikzTable):
        content = c
      elif isinstance(c, Tree) and c.data == "text_content" and c.children:
        content = str(c.children[0])

    return TikzNode(
      node_id=node_id, x=x, y=y, content=content, options=options, leading_trivia=leading, trailing_trivia=trailing
    )

  def edge(self, children: list[TikzParsedChild]) -> TikzEdge:
    """Process an edge declaration.

    Args:
        children: The parsed components of an edge, including source,
            target, connector style, options, and trivia.

    Returns:
        A TikzEdge object mapping the source and target node identifiers.
    """
    leading = []
    source_id = ""
    target_id = ""
    options = []
    connector = "--"
    trailing = []

    found_draw = False

    for c in children:
      if isinstance(c, TriviaNode):
        if not found_draw:
          leading.append(c)
        else:
          trailing.append(c)
      elif isinstance(c, str):
        if c == "\\draw":
          found_draw = True
        elif c in ["--", "->"]:
          connector = c
        elif c not in ["(", ")", "[", "]", ";", "\\draw"]:
          if not source_id:
            source_id = c
          else:
            target_id = c
      elif isinstance(c, TikzOption):
        options.append(c)

    return TikzEdge(
      source_id=source_id,
      target_id=target_id,
      options=options,
      connector=connector,
      leading_trivia=leading,
      trailing_trivia=trailing,
    )

  def tabular(self, children: list[TikzParsedChild]) -> TikzTable:
    """Process a tabular.

    Args:
        children: The parsed tabular components including row elements and layout details.

    Returns:
        A TikzTable containing the alignment, rows, and parsed elements.
    """
    align = "c"
    rows: list[list[str | TikzTextNode]] = []
    leading: list[TriviaNode] = []
    trailing: list[TriviaNode] = []

    found_begin = False

    for c in children:
      if isinstance(c, TriviaNode):
        if not found_begin:
          leading.append(c)
        else:
          pass
      elif isinstance(c, str):
        if c == "\\begin{tabular}":
          found_begin = True
        elif c not in ["{", "}", "\\end{tabular}"]:
          align = c
      elif isinstance(c, Tree) and c.data == "tabular_row":
        current_row: list[str | TikzTextNode] = []
        for item in c.children:
          if isinstance(item, Tree):
            if item.data == "ignore":
              current_row.append(str(item.children[0]).replace("\\\\", "").strip())
            elif item.data == "meta":
              current_row.append(f"{item.children[0]}: {item.children[2]}")
            elif item.data == "kind":
              current_row.append(f"\\textbf{{{item.children[0]}}}")
            elif item.data == "id":
              current_row.append(f"\\textit{{{item.children[0]}}}")
        if current_row:
          rows.append(current_row)

    return TikzTable(align=align, rows=rows, leading_trivia=leading, trailing_trivia=trailing)

  def tabular_row(self, children: list[Tree[Token] | Token]) -> Tree[Token]:
    """Process a tabular row.

    Args:
        children: The cell components of the row.

    Returns:
        A Lark Tree representing the processed tabular row.
    """
    return Tree("tabular_row", children)

  def kind(self, children: list[Tree[Token] | Token]) -> Tree[Token]:
    """Process a kind node.

    Args:
        children: Children of the kind node.

    Returns:
        A Lark Tree representing the node's kind.
    """
    return Tree("kind", children)

  def id(self, children: list[Tree[Token] | Token]) -> Tree[Token]:
    """Process an id node.

    Args:
        children: Children of the id node.

    Returns:
        A Lark Tree representing the node's identifier.
    """
    return Tree("id", children)

  def meta(self, children: list[Tree[Token] | Token]) -> Tree[Token]:
    """Process a meta node.

    Args:
        children: Children of the meta node containing key-value pairings.

    Returns:
        A Lark Tree representing the metadata key-value structure.
    """
    return Tree("meta", children)

  def ignore(self, children: list[Tree[Token] | Token]) -> Tree[Token]:
    """Process an ignore node.

    Args:
        children: Children of the ignored node.

    Returns:
        A Lark Tree representing the ignored elements.
    """
    return Tree("ignore", children)


_CACHED_PARSER = None


class TikzParser:
  """Parse TikZ code into a TikzGraph (CST) using a formal Lark grammar."""

  def __init__(self, text: str) -> None:
    """Initialize parser and tokenize input.

    Args:
        text: The raw TikZ/LaTeX source code to parse.
    """
    self.text = text

    global _CACHED_PARSER
    if _CACHED_PARSER is None:
      grammar_path = os.path.join(os.path.dirname(__file__), "grammar.lark")
      with open(grammar_path, "r", encoding="utf-8") as f:
        self.grammar = f.read()
      _CACHED_PARSER = Lark(self.grammar, start="start", parser="earley")

    self.parser = _CACHED_PARSER

  def parse(self) -> TikzGraph:
    """Parse the input TikZ text and construct the graph.

    Returns:
        The reconstructed TikzGraph.

    Raises:
        ValueError: If the TikZ input fails Lark grammar parsing.
    """
    try:
      tree = self.parser.parse(self.text)
    except (LarkError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as e:
      # Re-raise SyntaxParseError (a ValueError subclass) for fuzzer/error handling tests
      raise SyntaxParseError(f"Failed to parse TikZ: {e}") from e

    transformer = TikzTransformer()
    res = transformer.transform(tree)
    if not isinstance(res, TikzGraph):
      raise SyntaxParseError(f"Expected TikzGraph root, got {type(res).__name__}")
    return res


def _logical_from_tikz_graph(tikz_graph: TikzGraph) -> "LogicalGraph":
  """Adapter to convert TikzGraph (CST) to LogicalGraph (IR).

  This function converts a structural TikZ Abstract Syntax Tree into the
  internal Intermediate Representation (LogicalGraph).

  Transitions:
  - TikzNode -> LogicalNode: The ID is preserved. If the content is a table,
    the bold text is used as the node `kind` and key-value pairs are stored
    as `metadata`.
  - TikzEdge -> LogicalEdge: The source and target IDs are extracted to map
    dataflow edges.
  - TriviaNode/TikzOption: Ignored during this conversion, as they represent
    styling and not logical operations.

  Args:
      tikz_graph: The parsed CST TikzGraph to convert.

  Returns:
      The reconstructed LogicalGraph IR representing the logical dataflow.
  """
  from ml_switcheroo.core.compiler.ir import LogicalGraph, LogicalNode

  l_graph = LogicalGraph()
  for child in tikz_graph.children:
    if isinstance(child, TikzNode):
      kind: str = "Unknown"
      metadata = {}
      if isinstance(child.content, TikzTable):
        for row in child.content.rows:
          if not row:
            continue
          item = row[0]
          if isinstance(item, str):
            if "\\textbf{" in item:
              kind = item.split("\\textbf{")[1].split("}")[0].strip()
            elif "\\textit{" in item:
              pass  # id
            elif ":" in item:
              k, v = item.split(":", 1)
              k = k.replace("\\_", "_").strip()
              v = v.replace("\\_", "_").replace("\\\\", "").strip()
              metadata[k] = v
      elif isinstance(child.content, str) and child.content:
        kind = child.content.strip()

      l_graph.nodes[child.node_id] = LogicalNode(id=child.node_id, op_type=kind, attributes=metadata)
    elif isinstance(child, TikzEdge):
      l_graph.add_edge(child.source_id, child.target_id)

  return l_graph
