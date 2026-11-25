"""Unit tests for core `Pretty`, `Eq`, and `Ord` typeclass witnesses."""

from ml_switcheroo_ir import Ordering

from ml_switcheroo.core.cst.base import CSTNode, Trivia
from ml_switcheroo.core.html.nodes import TextNode as HtmlTextNode
from ml_switcheroo.core.latex.nodes import ReturnNode as LatexReturnNode
from ml_switcheroo.core.mlir.cst import TypeNode as MlirTypeNode
from ml_switcheroo.core.mlir.types import FloatType, TensorType
from ml_switcheroo.core.tikz.nodes import TikzGraph, TikzOption
from ml_switcheroo.core.typeclass_instances import (
  EQ_CST_NODE,
  EQ_HTML_NODE,
  EQ_LATEX_NODE,
  EQ_MLIR_NODE,
  EQ_MLIR_TYPE,
  EQ_SEMANTIC_TIER,
  EQ_TIKZ_GRAPH,
  EQ_TRIVIA,
  ORD_SEMANTIC_TIER,
  PRETTY_CST_NODE,
  PRETTY_HTML_NODE,
  PRETTY_LATEX_NODE,
  PRETTY_MLIR_NODE,
  PRETTY_MLIR_TYPE,
  PRETTY_TIKZ_GRAPH,
  PRETTY_TRIVIA,
  semantic_tier_precedence,
  semantic_tier_sort_key,
)
from ml_switcheroo.enums import SemanticTier


class _SampleCstNode(CSTNode):
  """Minimal concrete `CSTNode` for testing `PRETTY_CST_NODE` and `EQ_CST_NODE`.

  Attributes:
      token: Literal token text.
  """

  token: str = ""

  def to_text(self) -> str:
    """Render token text with trivia.

    Returns:
        Rendered CST text.
    """
    return f"{self.leading_trivia_text()}{self.token}{self.trailing_trivia_text()}"


def test_pretty_and_eq_witnesses_for_cst_mlir_and_markup_nodes() -> None:
  """Verify `Pretty` and `Eq` witnesses across CST, Trivia, MLIR, LaTeX, HTML, and TikZ nodes."""
  t1 = Trivia("  ")
  t2 = Trivia("  ")
  t3 = Trivia(chr(10), kind="newline")
  assert PRETTY_TRIVIA.render(t1) == "  "
  assert EQ_TRIVIA.eq(t1, t2) is True
  assert EQ_TRIVIA.eq(t1, t3) is False

  c1 = _SampleCstNode(token="mov")
  c2 = _SampleCstNode(token="mov")
  c3 = _SampleCstNode(token="add")
  assert PRETTY_CST_NODE.render(c1) == "mov"
  assert EQ_CST_NODE.eq(c1, c2) is True
  assert EQ_CST_NODE.eq(c1, c3) is False

  mt1 = TensorType(FloatType("f32"), [2, 4])
  mt2 = TensorType(FloatType("f32"), [2, 4])
  mt3 = TensorType(FloatType("f16"), [2, 4])
  assert PRETTY_MLIR_TYPE.render(mt1) == "tensor<2x4xf32>"
  assert EQ_MLIR_TYPE.eq(mt1, mt2) is True
  assert EQ_MLIR_TYPE.eq(mt1, mt3) is False

  mn1 = MlirTypeNode("tensor<f32>")
  mn2 = MlirTypeNode("tensor<f32>")
  mn3 = MlirTypeNode("tensor<i32>")
  assert PRETTY_MLIR_NODE.render(mn1) == "tensor<f32>"
  assert EQ_MLIR_NODE.eq(mn1, mn2) is True
  assert EQ_MLIR_NODE.eq(mn1, mn3) is False

  ln1 = LatexReturnNode(target_id="out")
  ln2 = LatexReturnNode(target_id="out")
  ln3 = LatexReturnNode(target_id="alt")
  assert "out" in PRETTY_LATEX_NODE.render(ln1)
  assert EQ_LATEX_NODE.eq(ln1, ln2) is True
  assert EQ_LATEX_NODE.eq(ln1, ln3) is False

  hn1 = HtmlTextNode(content="hello")
  hn2 = HtmlTextNode(content="hello")
  hn3 = HtmlTextNode(content="world")
  assert "hello" in PRETTY_HTML_NODE.render(hn1)
  assert EQ_HTML_NODE.eq(hn1, hn2) is True
  assert EQ_HTML_NODE.eq(hn1, hn3) is False

  tg1 = TikzGraph(options=[TikzOption(key="scale", value="1")])
  tg2 = TikzGraph(options=[TikzOption(key="scale", value="1")])
  tg3 = TikzGraph()
  assert r"\begin{tikzpicture}[scale=1]" in PRETTY_TIKZ_GRAPH.render(tg1)
  assert EQ_TIKZ_GRAPH.eq(tg1, tg2) is True
  assert EQ_TIKZ_GRAPH.eq(tg1, tg3) is False


def test_ord_and_eq_semantic_tier_total_ordering() -> None:
  """Verify `ORD_SEMANTIC_TIER` and `EQ_SEMANTIC_TIER` satisfy antisymmetry and tier precedence."""
  assert semantic_tier_precedence(SemanticTier.NEURAL) == 3
  assert semantic_tier_precedence(SemanticTier.ARRAY_API) == 2
  assert semantic_tier_precedence(SemanticTier.EXTRAS) == 1
  assert semantic_tier_sort_key(SemanticTier.NEURAL) == (3, "neural")

  assert ORD_SEMANTIC_TIER.compare(SemanticTier.EXTRAS, SemanticTier.ARRAY_API) is Ordering.LT
  assert ORD_SEMANTIC_TIER.compare(SemanticTier.NEURAL, SemanticTier.ARRAY_API) is Ordering.GT
  assert ORD_SEMANTIC_TIER.compare(SemanticTier.NEURAL, SemanticTier.NEURAL) is Ordering.EQ
  assert ORD_SEMANTIC_TIER.lt(SemanticTier.ARRAY_API, SemanticTier.NEURAL_OPS) is True
  assert EQ_SEMANTIC_TIER.eq(SemanticTier.ARRAY_API, SemanticTier.NEURAL_OPS) is False
  assert EQ_SEMANTIC_TIER.eq(SemanticTier.NEURAL, SemanticTier.NEURAL) is True
