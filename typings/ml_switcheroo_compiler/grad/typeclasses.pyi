"""Strict type stubs for `ml_switcheroo_compiler.grad.typeclasses` (v0.0.4)."""

import dataclasses
import enum
import typing
from collections.abc import Callable, Sequence

from ml_switcheroo_ir import Eq, LogicalGraph, LogicalNode, Monoid, Validation

class UnconnectedGradients(str, enum.Enum):
  """Policy controlling representation of disconnected cotangent paths."""

  NONE = "none"
  ZERO = "zero"

class GraphJvpRuleProtocol(typing.Protocol):
  """Structural protocol for symbolic IR forward-mode JVP rules."""

  def __call__(
    self,
    *args: LogicalGraph | LogicalNode | Sequence[str] | str,
  ) -> str | tuple[str, ...] | UnconnectedGradients | None:
    """Emit tangent IR node(s) for a primal operation.

    Args:
        args: Primal `LogicalGraph`, `LogicalNode`, and tangent node IDs.

    Returns:
        Tangent node ID(s), `UnconnectedGradients`, or `None`.
    """
    ...

class GraphVjpRuleProtocol(typing.Protocol):
  """Structural protocol for symbolic IR reverse-mode VJP rules."""

  def __call__(
    self,
    graph: LogicalGraph,
    node: LogicalNode,
    cotangent: str,
    /,
  ) -> Sequence[str | UnconnectedGradients | None] | str:
    """Emit input cotangent IR node IDs for `node` given output `cotangent`.

    Args:
        graph: Target `LogicalGraph` receiving synthesized backward nodes.
        node: Primal `LogicalNode` being differentiated.
        cotangent: Upstream cotangent node ID.

    Returns:
        Per-input cotangent node IDs or single cotangent node ID.
    """
    ...

class TangentKind(str, enum.Enum):
  """Discriminator tag for tangent and cotangent monoid elements."""

  ZERO = "zero"
  NO_TANGENT = "no_tangent"
  VALUE = "value"

@dataclasses.dataclass(frozen=True)
class ScalarTangentElem:
  """Scalar tangent/cotangent monoid element with `ZERO` identity and `NO_TANGENT` absorber.

  Attributes:
      kind: `TangentKind` discriminator.
      value: Numeric scalar payload when `kind == TangentKind.VALUE`.
  """

  kind: TangentKind
  value: float = ...

  @staticmethod
  def zero() -> ScalarTangentElem:
    """Construct the additive identity `ZERO` tangent element.

    Returns:
        `ScalarTangentElem` with `kind == TangentKind.ZERO`.
    """

  @staticmethod
  def no_tangent() -> ScalarTangentElem:
    """Construct the non-differentiable `NO_TANGENT` element.

    Returns:
        `ScalarTangentElem` with `kind == TangentKind.NO_TANGENT`.
    """

  @staticmethod
  def of(val: float) -> ScalarTangentElem:
    """Construct a concrete `VALUE` tangent element carrying `val`.

    Args:
        val: Numeric tangent value.

    Returns:
        `ScalarTangentElem` wrapping `val`.
    """

SCALAR_TANGENT_EQ: Eq[ScalarTangentElem]
SCALAR_TANGENT_MONOID: Monoid[ScalarTangentElem]

def is_symbolic_zero_node(graph: LogicalGraph, node_id: str) -> bool:
  """Return `True` when `node_id` in `graph` is provably an all-zero constant or allocation.

  Args:
      graph: Computation `LogicalGraph` containing `node_id`.
      node_id: Candidate node identifier.

  Returns:
      True if `node_id` represents a symbolic zero tensor.
  """

@dataclasses.dataclass(frozen=True)
class GraphCotangentElem:
  """Symbolic cotangent graph element with `ZERO` identity and `NO_TANGENT` absorber.

  Attributes:
      kind: `TangentKind` discriminator.
      node_id: Optional cotangent `LogicalNode` ID when `kind == TangentKind.VALUE`.
  """

  kind: TangentKind
  node_id: str | None = ...

  @staticmethod
  def zero() -> GraphCotangentElem:
    """Construct symbolic `ZERO` cotangent identity element.

    Returns:
        `GraphCotangentElem` with `kind == TangentKind.ZERO`.
    """

  @staticmethod
  def no_tangent() -> GraphCotangentElem:
    """Construct symbolic `NO_TANGENT` cotangent element.

    Returns:
        `GraphCotangentElem` with `kind == TangentKind.NO_TANGENT`.
    """

  @staticmethod
  def from_node(graph: LogicalGraph, node_id: str) -> GraphCotangentElem:
    """Classify `node_id` in `graph` as symbolic `ZERO` or `VALUE(node_id)`.

    Args:
        graph: `LogicalGraph` containing `node_id`.
        node_id: Cotangent node identifier.

    Returns:
        Normalized `GraphCotangentElem`.
    """

def build_graph_cotangent_monoid(graph: LogicalGraph) -> Monoid[GraphCotangentElem]:
  """Build a `Monoid[GraphCotangentElem]` emitting `Add` nodes in `graph` only for non-zero cotangents.

  Args:
      graph: Target `LogicalGraph` for gradient fan-out accumulation.

  Returns:
      `Monoid[GraphCotangentElem]` bound to `graph`.
  """

@dataclasses.dataclass(frozen=True)
class DifferentiableOpDictionary:
  """Haskell-style `Differentiable` typeclass dictionary with Minimal Complete Definitions (`jvp | vjp`).

  Attributes:
      op_name: Canonical operation identifier.
      primal_fn: Numerical primal evaluation function.
      jvp_fn: Forward-mode directional derivative `(primals, tangents) -> output_tangents`.
      vjp_fn: Reverse-mode pullback `(primals, cotangents) -> input_cotangents`.
      jvp_rule: Optional symbolic graph JVP rule.
      vjp_rule: Optional symbolic graph VJP rule.
  """

  op_name: str
  primal_fn: Callable[[Sequence[float]], tuple[float, ...]]
  jvp_fn: Callable[[Sequence[float], Sequence[float]], tuple[float, ...]]
  vjp_fn: Callable[[Sequence[float], Sequence[float]], tuple[float, ...]]
  jvp_rule: GraphJvpRuleProtocol | None = ...
  vjp_rule: GraphVjpRuleProtocol | None = ...

  @staticmethod
  def from_graph_rules(
    op_name: str,
    *,
    jvp_rule: GraphJvpRuleProtocol | None = ...,
    vjp_rule: GraphVjpRuleProtocol | None = ...,
  ) -> DifferentiableOpDictionary:
    """Construct a symbolic graph rule dictionary for `op_name`.

    Args:
        op_name: Canonical operation identifier.
        jvp_rule: Optional symbolic JVP rule.
        vjp_rule: Optional symbolic VJP rule.

    Returns:
        Constructed `DifferentiableOpDictionary`.
    """

  def with_graph_rules(
    self,
    *,
    jvp_rule: GraphJvpRuleProtocol | None = ...,
    vjp_rule: GraphVjpRuleProtocol | None = ...,
  ) -> DifferentiableOpDictionary:
    """Attach symbolic `jvp_rule` / `vjp_rule` witnesses to this dictionary.

    Args:
        jvp_rule: Optional symbolic JVP rule.
        vjp_rule: Optional symbolic VJP rule.

    Returns:
        Updated `DifferentiableOpDictionary`.
    """

  @staticmethod
  def from_jvp_and_vjp(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    jvp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
    vjp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary:
    """Construct a dictionary from explicit `jvp_fn` and `vjp_fn` implementations.

    Args:
        op_name: Canonical operation identifier.
        primal_fn: Numerical primal callable.
        jvp_fn: Forward-mode JVP callable.
        vjp_fn: Reverse-mode VJP callable.

    Returns:
        Constructed `DifferentiableOpDictionary`.
    """

  @staticmethod
  def from_jvp_and_transpose(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    jvp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
    transpose_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary:
    """Construct a dictionary deriving `vjp_fn` from `jvp_fn` and linear `transpose_fn`.

    Args:
        op_name: Canonical operation identifier.
        primal_fn: Numerical primal callable.
        jvp_fn: Forward-mode JVP callable.
        transpose_fn: Linear transpose callable.

    Returns:
        Constructed `DifferentiableOpDictionary`.
    """

  @staticmethod
  def from_jvp(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    jvp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary:
    """Derive `vjp_fn` automatically by basis-probing `jvp_fn` (MCD `jvp`).

    Args:
        op_name: Canonical operation identifier.
        primal_fn: Numerical primal callable.
        jvp_fn: Forward-mode JVP callable.

    Returns:
        Derived `DifferentiableOpDictionary`.
    """

  @staticmethod
  def from_vjp(
    op_name: str,
    primal_fn: Callable[[Sequence[float]], Sequence[float]],
    vjp_fn: Callable[[Sequence[float], Sequence[float]], Sequence[float]],
  ) -> DifferentiableOpDictionary:
    """Derive `jvp_fn` automatically by basis-probing `vjp_fn` (MCD `vjp`).

    Args:
        op_name: Canonical operation identifier.
        primal_fn: Numerical primal callable.
        vjp_fn: Reverse-mode VJP callable.

    Returns:
        Derived `DifferentiableOpDictionary`.
    """

def verify_jvp_vjp_adjoint_law(
  op_dict: DifferentiableOpDictionary,
  primals: Sequence[float],
  tangent: Sequence[float],
  cotangent: Sequence[float],
  tol: float = ...,
) -> Validation[tuple[str, ...], float]:
  """Verify the Hilbert-space adjoint identity `<JVP(x, v), u> == <v, VJP(x, u)>`.

  Args:
      op_dict: `DifferentiableOpDictionary` under verification.
      primals: Evaluation point vector `x`.
      tangent: Primal tangent vector `v`.
      cotangent: Output cotangent vector `u`.
      tol: Maximum permitted absolute inner-product discrepancy.

  Returns:
      `Valid(abs_diff)` when adjoint duality holds within `tol`, else `Invalid(errors)`.
  """

__all__ = [
  "SCALAR_TANGENT_EQ",
  "SCALAR_TANGENT_MONOID",
  "DifferentiableOpDictionary",
  "GraphCotangentElem",
  "GraphJvpRuleProtocol",
  "GraphVjpRuleProtocol",
  "ScalarTangentElem",
  "TangentKind",
  "UnconnectedGradients",
  "build_graph_cotangent_monoid",
  "is_symbolic_zero_node",
  "verify_jvp_vjp_adjoint_law",
]
