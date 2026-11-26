"""Explicit `Pretty`, `Eq`, and `Ord` Typeclass Witness Dictionaries for Core AST & Domain Types.

Provides lawful `ml_switcheroo_ir` witness instances for:
- Concrete Syntax Tree primitives (`CSTNode`, `Trivia`)
- MLIR types and CST nodes (`MLIRType`, `MlirNode`)
- Visual/Document markup ASTs (`LatexNode`, `HtmlNode`, `TikzGraph`)
- Semantic specification tiers (`SemanticTier`)
"""

from __future__ import annotations

from ml_switcheroo_ir import Eq, Ord, Pretty
from ml_switcheroo_ir.typeclasses import (
  INT_ORD,
  STR_EQ,
  STR_ORD,
  contramap_eq,
  contramap_ord,
  lexical_pair_ord,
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
from ml_switcheroo.core.cst.base import CSTNode, Trivia
from ml_switcheroo.core.html.nodes import HtmlNode
from ml_switcheroo.core.latex.nodes import LatexNode
from ml_switcheroo.core.mlir.cst import MlirNode
from ml_switcheroo.core.mlir.types import MLIRType
from ml_switcheroo.core.tikz.nodes import TikzGraph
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
  """Return the coarse integer precedence rank for `tier`.

  Args:
      tier: `SemanticTier` enum member.

  Returns:
      Integer importance rank (`3` neural/stateful, `2` math/functional ops, `1` extras/utilities).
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
  "EQ_CST_NODE",
  "EQ_HTML_NODE",
  "EQ_LATEX_NODE",
  "EQ_MLIR_NODE",
  "EQ_MLIR_TYPE",
  "EQ_SEMANTIC_TIER",
  "EQ_TIKZ_GRAPH",
  "EQ_TRIVIA",
  "FROZEN_TENSOR_ARCHIVE_EQ",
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
  "semantic_tier_precedence",
  "semantic_tier_sort_key",
]
