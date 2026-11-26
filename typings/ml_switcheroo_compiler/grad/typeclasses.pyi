"""Strict type stubs for `ml_switcheroo_compiler.grad.typeclasses`."""

import dataclasses
import enum
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Eq, LogicalGraph, Monoid, Validation

class TangentKind(str, enum.Enum):
  """Discriminator tag for tangent and cotangent monoid elements."""

  ZERO = "zero"
  NO_TANGENT = "no_tangent"
  VALUE = "value"

@dataclasses.dataclass(frozen=True)
class ScalarTangentElem:
  """Scalar tangent/cotangent monoid element with `ZERO` identity and `NO_TANGENT` absorber."""

  kind: TangentKind
  value: float = ...

  @staticmethod
  def zero() -> ScalarTangentElem: ...
  @staticmethod
  def no_tangent() -> ScalarTangentElem: ...
  @staticmethod
  def of(val: float) -> ScalarTangentElem: ...

SCALAR_TANGENT_EQ: Eq[ScalarTangentElem]
SCALAR_TANGENT_MONOID: Monoid[ScalarTangentElem]

def is_symbolic_zero_node(graph: LogicalGraph, node_id: str) -> bool: ...

@dataclasses.dataclass(frozen=True)
class GraphCotangentElem:
  """Symbolic cotangent graph element with `ZERO` identity and `NO_TANGENT` absorber."""

  kind: TangentKind
  node_id: str | None = ...

  @staticmethod
  def zero() -> GraphCotangentElem: ...
  @staticmethod
  def no_tangent() -> GraphCotangentElem: ...
  @staticmethod
  def of_node(node_id: str) -> GraphCotangentElem: ...

def build_graph_cotangent_monoid(graph: LogicalGraph) -> Monoid[GraphCotangentElem]: ...

@dataclasses.dataclass(frozen=True)
class DifferentiableOpDictionary:
  """Haskell-style `Differentiable` typeclass dictionary with Minimal Complete Definitions (`jvp | vjp`)."""

  op_name: str
  primal_fn: Callable[[Sequence[float]], tuple[float, ...]]
  jvp_fn: Callable[[Sequence[float], Sequence[float]], tuple[float, ...]]
  vjp_fn: Callable[[Sequence[float], Sequence[float]], tuple[float, ...]]

  @staticmethod
  def from_jvp_and_vjp(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    jvp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
    vjp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary: ...
  @staticmethod
  def from_jvp_and_transpose(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    jvp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
    transpose_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary: ...
  @staticmethod
  def from_jvp(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    jvp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary: ...
  @staticmethod
  def from_vjp(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    vjp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary: ...

def verify_jvp_vjp_adjoint_law(
  op_dict: DifferentiableOpDictionary,
  primals: Sequence[float],
  tangent: Sequence[float],
  cotangent: Sequence[float],
  tol: float = ...,
) -> Validation[tuple[str, ...], float]: ...

__all__ = [
  "DifferentiableOpDictionary",
  "GraphCotangentElem",
  "SCALAR_TANGENT_EQ",
  "SCALAR_TANGENT_MONOID",
  "ScalarTangentElem",
  "TangentKind",
  "build_graph_cotangent_monoid",
  "is_symbolic_zero_node",
  "verify_jvp_vjp_adjoint_law",
]
