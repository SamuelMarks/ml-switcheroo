"""Unit tests for core `Pretty`, `Eq`, `Ord`, `RecursiveFold`, and `EndoRewrite` typeclass witnesses."""

import pydantic
from ml_switcheroo_ir import Ordering
from typing_extensions import override

from ml_switcheroo.core.compiler.backends.cpp.cst import (
  CppModule,
  IncludeDirective,
  TypeIdentifier,
  canonicalize_cpp_node,
)
from ml_switcheroo.core.compiler.isa.cst import (
  IsaComment,
  IsaDirective,
  IsaImmediate,
  IsaInstruction,
  IsaLabel,
  canonicalize_isa_node,
)
from ml_switcheroo.core.compiler.isa.printer import IsaPrinter, make_isa_printer_fold
from ml_switcheroo.core.cst import (
  CSTNode,
  Trivia,
  canonicalize_cst_trivia,
  iter_cst_children,
  map_cst_children,
)
from ml_switcheroo.core.html.nodes import HtmlDocument, canonicalize_html_tree
from ml_switcheroo.core.html.nodes import TextNode as HtmlTextNode
from ml_switcheroo.core.latex.nodes import (
  DocumentNode as LatexDocumentNode,
)
from ml_switcheroo.core.latex.nodes import (
  ReturnNode as LatexReturnNode,
)
from ml_switcheroo.core.latex.nodes import (
  canonicalize_latex_tree,
)
from ml_switcheroo.core.markup.cst import TextNode as MarkupTextNode
from ml_switcheroo.core.markup.cst import canonicalize_markup_trivia
from ml_switcheroo.core.mlir.cst import (
  BlockNode,
  ModuleNode,
  canonicalize_mlir_cst_trivia,
)
from ml_switcheroo.core.mlir.cst import (
  TypeNode as MlirTypeNode,
)
from ml_switcheroo.core.mlir.types import (
  ComplexType,
  FloatType,
  FunctionType,
  IntegerType,
  TensorType,
  canonicalize_mlir_type,
)
from ml_switcheroo.core.tikz.nodes import TikzGraph, TikzOption, canonicalize_tikz_tree
from ml_switcheroo.core.typeclass_instances import (
  CPP_NODE_ENDO_REWRITE,
  CPP_NODE_TEXT_FOLD,
  CST_NODE_COUNT_FOLD,
  CST_NODE_ENDO_REWRITE,
  CST_NODE_TEXT_FOLD,
  EQ_CST_NODE,
  EQ_HTML_NODE,
  EQ_LATEX_NODE,
  EQ_MLIR_NODE,
  EQ_MLIR_TYPE,
  EQ_SEMANTIC_TIER,
  EQ_TIKZ_GRAPH,
  EQ_TRIVIA,
  HTML_NODE_ENDO_REWRITE,
  HTML_NODE_RENDER_FOLD,
  ISA_NODE_ENDO_REWRITE,
  ISA_NODE_TEXT_FOLD,
  LATEX_NODE_ENDO_REWRITE,
  LATEX_NODE_RENDER_FOLD,
  MARKUP_NODE_ENDO_REWRITE,
  MARKUP_NODE_TEXT_FOLD,
  MLIR_NODE_ENDO_REWRITE,
  MLIR_NODE_TEXT_FOLD,
  MLIR_TYPE_ENDO_REWRITE,
  MLIR_TYPE_RENDER_FOLD,
  ORD_SEMANTIC_TIER,
  PRETTY_CST_NODE,
  PRETTY_HTML_NODE,
  PRETTY_LATEX_NODE,
  PRETTY_MLIR_NODE,
  PRETTY_MLIR_TYPE,
  PRETTY_TIKZ_GRAPH,
  PRETTY_TRIVIA,
  TIKZ_NODE_ENDO_REWRITE,
  TIKZ_NODE_RENDER_FOLD,
  semantic_tier_precedence,
  semantic_tier_sort_key,
)
from ml_switcheroo.enums import SemanticTier
from ml_switcheroo.testing.fuzzer.strategies import make_strategy_type_fold, strategies_from_spec
from ml_switcheroo.testing.fuzzer.type_parser import (
  PARSED_TYPE_ENDO_REWRITE,
  PARSED_TYPE_RENDER_FOLD,
  AnyType,
  CallableType,
  DictType,
  ListType,
  NoneType,
  OptionalType,
  PrimitiveType,
  TupleType,
  UnionType,
  canonicalize_parsed_type,
)
from ml_switcheroo.testing.fuzzer.type_parser import (
  TensorType as FuzzerTensorType,
)


class _SampleCstNode(CSTNode):
  """Minimal concrete `CSTNode` for testing `PRETTY_CST_NODE`, `EQ_CST_NODE`, and tuple/scalar folds.

  Attributes:
      token: Literal token text.
      child: Optional scalar child `CSTNode`.
      seq_children: Tuple of `CSTNode | str` children exercising tuple child mapping.
      list_children: List of `CSTNode | str` children exercising mixed list child mapping.
  """

  token: str = ""
  child: "_SampleCstNode | None" = None
  seq_children: tuple["_SampleCstNode | str", ...] = ()
  list_children: list["_SampleCstNode | str"] = pydantic.Field(default_factory=list)

  @override
  def to_text(self) -> str:
    """Render token text with trivia.

    Returns:
        Rendered CST text.
    """
    return f"{self.leading_trivia_text()}{self.token}{self.trailing_trivia_text()}"


_SampleCstNode.model_rebuild()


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
  assert semantic_tier_precedence(SemanticTier.ARRAY_API) == 1
  assert semantic_tier_precedence(SemanticTier.EXTRAS) == 14
  assert semantic_tier_sort_key(SemanticTier.NEURAL) == (3, "neural")

  assert ORD_SEMANTIC_TIER.compare(SemanticTier.ARRAY_API, SemanticTier.EXTRAS) is Ordering.LT
  assert ORD_SEMANTIC_TIER.compare(SemanticTier.NEURAL, SemanticTier.ARRAY_API) is Ordering.GT
  assert ORD_SEMANTIC_TIER.compare(SemanticTier.NEURAL, SemanticTier.NEURAL) is Ordering.EQ
  assert ORD_SEMANTIC_TIER.lt(SemanticTier.ARRAY_API, SemanticTier.NEURAL_OPS) is True
  assert EQ_SEMANTIC_TIER.eq(SemanticTier.ARRAY_API, SemanticTier.NEURAL_OPS) is False
  assert EQ_SEMANTIC_TIER.eq(SemanticTier.NEURAL, SemanticTier.NEURAL) is True


def test_recursive_folds_and_endo_rewrites_across_all_ast_hierarchies() -> None:
  """Verify `RecursiveFold`, `EndoRewrite`, and canonicalizers across CST, MLIR, Markup, ISA, C++, and Fuzzer."""
  # 1. Base CSTNode folds, tuple/list child mapping, and trivia canonicalization
  leaf_a = _SampleCstNode(token="a", leading_trivia=[Trivia(" ")])
  leaf_b = _SampleCstNode(token="b", trailing_trivia=[Trivia(" ")])
  leaf_c = _SampleCstNode(token="c")
  root = _SampleCstNode(
    token="root",
    leading_trivia=[Trivia("  ")],
    child=leaf_a,
    seq_children=(leaf_b, "raw"),
    list_children=[leaf_c, "raw_list"],
  )
  assert len(iter_cst_children(root, CSTNode)) == 3
  assert CST_NODE_COUNT_FOLD.fold(root) == 4
  assert CST_NODE_TEXT_FOLD.fold(leaf_a) == " a"
  assert map_cst_children(leaf_c, CSTNode, lambda n: n) is leaf_c

  stripped_root = canonicalize_cst_trivia(root)
  assert stripped_root.leading_trivia == []
  assert stripped_root.child is not None
  assert stripped_root.child.leading_trivia == []
  assert canonicalize_cst_trivia(stripped_root, CST_NODE_ENDO_REWRITE) == stripped_root

  # 2. MLIRType & MlirNode folds and canonicalizers
  fn_type = FunctionType(
    inputs=[
      TensorType(FloatType("f32"), [" 16 ", "  ", "N", 4]),
      ComplexType(FloatType("f64")),
      IntegerType(32),
    ],
    results=[TensorType(FloatType("f16"), None)],
  )
  canon_fn = canonicalize_mlir_type(fn_type)
  rendered_fn = MLIR_TYPE_RENDER_FOLD.fold(canon_fn)
  assert rendered_fn == "(tensor<16x?xNx4xf32>, complex<f64>, i32) -> tensor<*xf16>"
  # ComplexType rewrite fallback when non-FloatType returned
  rewritten_complex = MLIR_TYPE_ENDO_REWRITE.map_children(
    ComplexType(FloatType("f32")),
    lambda _t: IntegerType(32),
  )
  assert rewritten_complex == ComplexType(FloatType("f32"))

  mlir_mod = ModuleNode(body=BlockNode(leading_trivia=" "), leading_trivia="  ")
  canon_mlir = canonicalize_mlir_cst_trivia(mlir_mod)
  assert canon_mlir.leading_trivia == []
  assert canon_mlir.body.leading_trivia == []
  assert MLIR_NODE_TEXT_FOLD.fold(MLIR_NODE_ENDO_REWRITE.bottom_up(canon_mlir, lambda n: n)) == canon_mlir.to_text()

  # 3. Markup, HTML, LaTeX, and TikZ folds and canonicalizers
  markup_node = MarkupTextNode(content="hi", leading_trivia=" ")
  assert MARKUP_NODE_TEXT_FOLD.fold(markup_node) == " hi"
  assert canonicalize_markup_trivia(MARKUP_NODE_ENDO_REWRITE.bottom_up(markup_node, lambda n: n)).to_text() == "hi"

  html_doc = HtmlDocument(model_name="M", children=[HtmlTextNode(content="cell", leading_trivia=" ")], leading_trivia=" ")
  canon_html = canonicalize_html_tree(HTML_NODE_ENDO_REWRITE.bottom_up(html_doc, lambda n: n))
  assert canon_html.leading_trivia == []
  assert HTML_NODE_RENDER_FOLD.fold(canon_html) == "cell"

  latex_doc = LatexDocumentNode(children=[LatexReturnNode(target_id="y")])
  canon_latex = canonicalize_latex_tree(LATEX_NODE_ENDO_REWRITE.bottom_up(latex_doc, lambda n: n))
  assert "y" in LATEX_NODE_RENDER_FOLD.fold(canon_latex)

  tikz_graph = TikzGraph(options=[TikzOption(key="x", value="1", leading_trivia=" ")], leading_trivia=" ")
  canon_tikz = canonicalize_tikz_tree(TIKZ_NODE_ENDO_REWRITE.bottom_up(tikz_graph, lambda n: n))
  assert canon_tikz.leading_trivia == []
  assert r"\begin{tikzpicture}" in TIKZ_NODE_RENDER_FOLD.fold(canon_tikz)

  # 4. ISA CST, canonicalizer, and IsaPrinter RecursiveFold
  isa_inst = IsaInstruction(
    opcode="fadd",
    operands=[IsaImmediate(1.0, leading_trivia=" ")],
    leading_trivia=" ",
  )
  isa_noop = IsaInstruction(opcode="NOP")
  canon_upper = canonicalize_isa_node(isa_inst, upper_case_opcode=True)
  assert canon_upper.opcode == "FADD"
  assert canonicalize_isa_node(canon_upper, upper_case_opcode=True) == canon_upper
  assert "FADD" in ISA_NODE_TEXT_FOLD.fold(ISA_NODE_ENDO_REWRITE.bottom_up(canon_upper, lambda n: n))

  printer = IsaPrinter(indent=2, operand_tab_stop=8, upper_case_opcode=True)
  printed = printer.emit(
    [
      IsaLabel("entry"),
      isa_inst,
      isa_noop,
      IsaComment("done"),
      IsaDirective("text"),
    ]
  )
  assert "FADD" in printed
  assert "NOP;" in printed
  assert ".text" in printed
  assert make_isa_printer_fold(upper_case_opcode=False).fold(isa_noop).strip() == "nop;"

  # 5. C++ CST folds and canonicalizer
  cpp_mod = CppModule(includes=[IncludeDirective("cmath", system=True)], body=[TypeIdentifier("int")])
  canon_cpp = canonicalize_cpp_node(CPP_NODE_ENDO_REWRITE.bottom_up(cpp_mod, lambda n: n))
  assert "#include <cmath>" in CPP_NODE_TEXT_FOLD.fold(canon_cpp)

  # 6. Fuzzer ParsedTypeExpr EndoRewrite, RecursiveFold, canonicalizer, and strategy fold
  nested_type = UnionType(
    types=(
      UnionType(types=(PrimitiveType("int"), OptionalType(inner=NoneType()))),
      OptionalType(inner=ListType(inner=PrimitiveType("float"))),
      DictType(key_type=PrimitiveType("str"), value_type=CallableType()),
      TupleType(elements=(AnyType(), FuzzerTensorType(dims=("N",))), variadic=False),
      TupleType(elements=(), variadic=True),
    )
  )
  canon_parsed = canonicalize_parsed_type(nested_type)
  rendered_parsed = PARSED_TYPE_RENDER_FOLD.fold(canon_parsed)
  assert "Union[int, None," in rendered_parsed
  singleton_union = canonicalize_parsed_type(UnionType(types=(PrimitiveType("bool"),)))
  assert singleton_union == PrimitiveType("bool")
  assert PARSED_TYPE_ENDO_REWRITE.bottom_up(PrimitiveType("int"), lambda t: t) == PrimitiveType("int")

  strat = strategies_from_spec(canon_parsed, constraints=None, shared_dims={})
  assert strat is not None
  empty_var_tuple_strat = make_strategy_type_fold({"default": 7}).fold(TupleType(elements=(), variadic=True))
  assert empty_var_tuple_strat is not None
