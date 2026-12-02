"""Explicit `Pretty`, `Eq`, `Ord`, `RecursiveFold`, and `EndoRewrite` Typeclass Witnesses.

Provides lawful `ml_switcheroo_ir` witness instances for:
- Concrete Syntax Tree primitives (`CSTNode`, `Trivia`)
- MLIR types and CST nodes (`MLIRType`, `MlirNode`)
- Visual/Document markup ASTs (`MarkupNode`, `LatexNode`, `HtmlNode`, `TikzBaseNode`, `TikzGraph`)
- Hardware ISA and C++ CST trees (`IsaNode`, `CppNode`)
- Semantic specification tiers (`SemanticTier`)
"""

from __future__ import annotations

from ml_switcheroo_ir import EndoRewrite as EndoRewrite
from ml_switcheroo_ir import Eq, Ord, Pretty
from ml_switcheroo_ir import RecursiveFold as RecursiveFold
from ml_switcheroo_ir.typeclasses import (
  INT_ORD,
  STR_EQ,
  STR_ORD,
  contramap_eq,
  contramap_ord,
  lexical_pair_ord,
)

from ml_switcheroo.core.compiler.backends.cpp.cst import (
  CPP_NODE_ENDO_REWRITE as CPP_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.compiler.backends.cpp.cst import (
  CPP_NODE_TEXT_FOLD as CPP_NODE_TEXT_FOLD,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  CONFORMED_LOGICAL_GRAPH_EQ as CONFORMED_LOGICAL_GRAPH_EQ,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  CONFORMED_LOGICAL_GRAPH_PRETTY as CONFORMED_LOGICAL_GRAPH_PRETTY,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  CONFORMED_LOGICAL_NODE_EQ as CONFORMED_LOGICAL_NODE_EQ,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  FROZEN_TENSOR_ARCHIVE_EQ as FROZEN_TENSOR_ARCHIVE_EQ,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  SCALAR_TANGENT_EQ as SCALAR_TANGENT_EQ,
)
from ml_switcheroo.core.compiler.compiler_typeclasses import (
  SCALAR_TANGENT_MONOID as SCALAR_TANGENT_MONOID,
)
from ml_switcheroo.core.compiler.isa.cst import (
  ISA_NODE_ENDO_REWRITE as ISA_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.compiler.isa.cst import (
  ISA_NODE_TEXT_FOLD as ISA_NODE_TEXT_FOLD,
)
from ml_switcheroo.core.cst.base import (
  CST_NODE_COUNT_FOLD as CST_NODE_COUNT_FOLD,
)
from ml_switcheroo.core.cst.base import (
  CST_NODE_ENDO_REWRITE as CST_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.cst.base import (
  CST_NODE_TEXT_FOLD as CST_NODE_TEXT_FOLD,
)
from ml_switcheroo.core.cst.base import (
  CSTNode,
  Trivia,
)
from ml_switcheroo.core.html.nodes import (
  HTML_NODE_ENDO_REWRITE as HTML_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.html.nodes import (
  HTML_NODE_RENDER_FOLD as HTML_NODE_RENDER_FOLD,
)
from ml_switcheroo.core.html.nodes import (
  HtmlNode,
)
from ml_switcheroo.core.latex.nodes import (
  LATEX_NODE_ENDO_REWRITE as LATEX_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.latex.nodes import (
  LATEX_NODE_RENDER_FOLD as LATEX_NODE_RENDER_FOLD,
)
from ml_switcheroo.core.latex.nodes import (
  LatexNode,
)
from ml_switcheroo.core.markup.cst import (
  MARKUP_NODE_ENDO_REWRITE as MARKUP_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.markup.cst import (
  MARKUP_NODE_TEXT_FOLD as MARKUP_NODE_TEXT_FOLD,
)
from ml_switcheroo.core.mlir.cst import (
  MLIR_NODE_ENDO_REWRITE as MLIR_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.mlir.cst import (
  MLIR_NODE_TEXT_FOLD as MLIR_NODE_TEXT_FOLD,
)
from ml_switcheroo.core.mlir.cst import (
  MlirNode,
)
from ml_switcheroo.core.mlir.types import (
  MLIR_TYPE_ENDO_REWRITE as MLIR_TYPE_ENDO_REWRITE,
)
from ml_switcheroo.core.mlir.types import (
  MLIR_TYPE_RENDER_FOLD as MLIR_TYPE_RENDER_FOLD,
)
from ml_switcheroo.core.mlir.types import (
  MLIRType,
)
from ml_switcheroo.core.tikz.nodes import (
  TIKZ_NODE_ENDO_REWRITE as TIKZ_NODE_ENDO_REWRITE,
)
from ml_switcheroo.core.tikz.nodes import (
  TIKZ_NODE_RENDER_FOLD as TIKZ_NODE_RENDER_FOLD,
)
from ml_switcheroo.core.tikz.nodes import (
  TikzGraph,
)
from ml_switcheroo.enums import SemanticTier

_SEMANTIC_TIER_PRECEDENCE: dict[SemanticTier, int] = {
  SemanticTier.NEURAL: 3,
  SemanticTier.LAYER: 3,
  SemanticTier.MODEL: 3,
  SemanticTier.ARRAY_API: 2,
  SemanticTier.NEURAL_OPS: 2,
  SemanticTier.ACTIVATION: 2,
  SemanticTier.LOSS: 2,
  SemanticTier.OPTIMIZER: 2,
  SemanticTier.SCHEDULER: 2,
  SemanticTier.INITIALIZER: 2,
  SemanticTier.METRIC: 2,
  SemanticTier.DATALOADER: 1,
  SemanticTier.UTIL: 1,
  SemanticTier.EXTRAS: 1,
}


def semantic_tier_precedence(tier: SemanticTier) -> int:
  """Return the overlay precedence rank for `tier` (higher wins).

  Args:
      tier: `SemanticTier` enum member.

  Returns:
      Integer precedence rank (`1` for extras/utilities, `2` for math/ops, `3` for neural/layers).
  """
  return _SEMANTIC_TIER_PRECEDENCE.get(tier, 0)


def semantic_tier_sort_key(tier: SemanticTier) -> tuple[int, str]:
  """Project `tier` to a total, injective `(precedence, value)` pair for `Ord[SemanticTier]`.

  Args:
      tier: `SemanticTier` enum member.

  Returns:
      `(precedence_rank, canonical_tier_value)` tuple.
  """
  return (semantic_tier_precedence(tier), tier.value)


PRETTY_TRIVIA: Pretty[Trivia] = Pretty(render=lambda trivia: trivia.to_text())
PRETTY_CST_NODE: Pretty[CSTNode] = Pretty(render=lambda node: node.to_text())
PRETTY_MLIR_TYPE: Pretty[MLIRType] = Pretty(render=lambda mlir_type: mlir_type.to_string())
PRETTY_MLIR_NODE: Pretty[MlirNode] = Pretty(render=lambda node: node.to_text())
PRETTY_LATEX_NODE: Pretty[LatexNode] = Pretty(render=lambda node: node.to_latex())
PRETTY_HTML_NODE: Pretty[HtmlNode] = Pretty(render=lambda node: node.to_html())
PRETTY_TIKZ_GRAPH: Pretty[TikzGraph] = Pretty(render=lambda graph: graph.to_text())

EQ_TRIVIA: Eq[Trivia] = Eq(eq=lambda lhs, rhs: lhs == rhs)
EQ_CST_NODE: Eq[CSTNode] = Eq(eq=lambda lhs, rhs: lhs == rhs)
EQ_MLIR_TYPE: Eq[MLIRType] = contramap_eq(STR_EQ, lambda mlir_type: mlir_type.to_string())
EQ_MLIR_NODE: Eq[MlirNode] = contramap_eq(STR_EQ, lambda node: node.to_text())
EQ_LATEX_NODE: Eq[LatexNode] = contramap_eq(STR_EQ, lambda node: node.to_latex())
EQ_HTML_NODE: Eq[HtmlNode] = contramap_eq(STR_EQ, lambda node: node.to_html())
EQ_TIKZ_GRAPH: Eq[TikzGraph] = contramap_eq(STR_EQ, lambda graph: graph.to_text())

ORD_SEMANTIC_TIER: Ord[SemanticTier] = contramap_ord(
  lexical_pair_ord(INT_ORD, STR_ORD),
  semantic_tier_sort_key,
)
EQ_SEMANTIC_TIER: Eq[SemanticTier] = ORD_SEMANTIC_TIER.eq_witness

__all__ = [
  "CONFORMED_LOGICAL_GRAPH_EQ",
  "CONFORMED_LOGICAL_GRAPH_PRETTY",
  "CONFORMED_LOGICAL_NODE_EQ",
  "CPP_NODE_ENDO_REWRITE",
  "CPP_NODE_TEXT_FOLD",
  "CST_NODE_COUNT_FOLD",
  "CST_NODE_ENDO_REWRITE",
  "CST_NODE_TEXT_FOLD",
  "EQ_CST_NODE",
  "EQ_HTML_NODE",
  "EQ_LATEX_NODE",
  "EQ_MLIR_NODE",
  "EQ_MLIR_TYPE",
  "EQ_SEMANTIC_TIER",
  "EQ_TIKZ_GRAPH",
  "EQ_TRIVIA",
  "FROZEN_TENSOR_ARCHIVE_EQ",
  "HTML_NODE_ENDO_REWRITE",
  "HTML_NODE_RENDER_FOLD",
  "ISA_NODE_ENDO_REWRITE",
  "ISA_NODE_TEXT_FOLD",
  "LATEX_NODE_ENDO_REWRITE",
  "LATEX_NODE_RENDER_FOLD",
  "MARKUP_NODE_ENDO_REWRITE",
  "MARKUP_NODE_TEXT_FOLD",
  "MLIR_NODE_ENDO_REWRITE",
  "MLIR_NODE_TEXT_FOLD",
  "MLIR_TYPE_ENDO_REWRITE",
  "MLIR_TYPE_RENDER_FOLD",
  "ORD_SEMANTIC_TIER",
  "PRETTY_CST_NODE",
  "PRETTY_HTML_NODE",
  "PRETTY_LATEX_NODE",
  "PRETTY_MLIR_NODE",
  "PRETTY_MLIR_TYPE",
  "PRETTY_TIKZ_GRAPH",
  "PRETTY_TRIVIA",
  "SCALAR_TANGENT_EQ",
  "SCALAR_TANGENT_MONOID",
  "TIKZ_NODE_ENDO_REWRITE",
  "TIKZ_NODE_RENDER_FOLD",
  "EndoRewrite",
  "RecursiveFold",
  "semantic_tier_precedence",
  "semantic_tier_sort_key",
]
