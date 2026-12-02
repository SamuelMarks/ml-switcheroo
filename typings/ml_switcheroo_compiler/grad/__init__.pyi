"""Strict type stubs for `ml_switcheroo_compiler.grad` (v0.0.4)."""

from ml_switcheroo_compiler.grad.typeclasses import (
  SCALAR_TANGENT_EQ as SCALAR_TANGENT_EQ,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  SCALAR_TANGENT_MONOID as SCALAR_TANGENT_MONOID,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  DifferentiableOpDictionary as DifferentiableOpDictionary,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  GraphCotangentElem as GraphCotangentElem,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  ScalarTangentElem as ScalarTangentElem,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  TangentKind as TangentKind,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  UnconnectedGradients as UnconnectedGradients,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  build_graph_cotangent_monoid as build_graph_cotangent_monoid,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  is_symbolic_zero_node as is_symbolic_zero_node,
)
from ml_switcheroo_compiler.grad.typeclasses import (
  verify_jvp_vjp_adjoint_law as verify_jvp_vjp_adjoint_law,
)

__all__ = [
  "SCALAR_TANGENT_EQ",
  "SCALAR_TANGENT_MONOID",
  "DifferentiableOpDictionary",
  "GraphCotangentElem",
  "ScalarTangentElem",
  "TangentKind",
  "UnconnectedGradients",
  "build_graph_cotangent_monoid",
  "is_symbolic_zero_node",
  "verify_jvp_vjp_adjoint_law",
]
