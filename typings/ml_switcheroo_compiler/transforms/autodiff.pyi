"""Strict type stubs for `ml_switcheroo_compiler.transforms.autodiff` (v0.0.4)."""

from collections.abc import Sequence

from ml_switcheroo_compiler.core.errors import AutodiffFault
from ml_switcheroo_compiler.core.errors import MissingJVPRuleError as MissingJVPRuleError
from ml_switcheroo_compiler.grad.typeclasses import DifferentiableOpDictionary
from ml_switcheroo_ir import AcyclicSortedPhase, LogicalGraph, ProvenGraph, Result

def grad(
  graph: LogicalGraph,
  wrt: list[str] | str,
  output_id: str | Sequence[str] | None = ...,
  cotangent_id: str | Sequence[str] | dict[str, str] | None = ...,
) -> LogicalGraph:
  """Synthesize a reverse-mode gradient `LogicalGraph` with respect to `wrt`.

  Args:
      graph: Primal `LogicalGraph` to differentiate.
      wrt: Input node ID or list of input node IDs to differentiate with respect to.
      output_id: Target scalar/tensor output node ID(s) to backpropagate from.
      cotangent_id: Optional seed cotangent node ID(s).

  Returns:
      Augmented `LogicalGraph` whose outputs compute `d(output_id)/d(wrt)`.
  """

def grad_proven(
  graph: LogicalGraph,
  wrt: list[str],
  output_id: str | Sequence[str],
  cotangent_id: str | Sequence[str] | dict[str, str] | None = ...,
) -> Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]:
  """Synthesize a proven acyclic reverse-mode gradient graph purely via `Result`.

  Args:
      graph: Primal `LogicalGraph` to differentiate.
      wrt: List of input node IDs to differentiate with respect to.
      output_id: Target output node ID(s).
      cotangent_id: Optional seed cotangent node ID(s).

  Returns:
      `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(AutodiffFault)`.
  """

def jvp(
  graph: LogicalGraph,
  primals: list[str],
  tangents: list[str],
  outputs: list[str],
) -> LogicalGraph:
  """Synthesize a forward-mode JVP `LogicalGraph` along `tangents`.

  Args:
      graph: Primal `LogicalGraph` to linearize.
      primals: Primal input node IDs.
      tangents: Corresponding tangent input node IDs.
      outputs: Primal output node IDs whose directional derivatives are requested.

  Returns:
      Augmented `LogicalGraph` computing primal and tangent outputs.
  """

def jvp_proven(
  graph: LogicalGraph,
  primals: list[str],
  tangents: list[str],
  outputs: list[str],
) -> Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]:
  """Synthesize a proven acyclic forward-mode JVP graph purely via `Result`.

  Args:
      graph: Primal `LogicalGraph` to linearize.
      primals: Primal input node IDs.
      tangents: Corresponding tangent input node IDs.
      outputs: Primal output node IDs.

  Returns:
      `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(AutodiffFault)`.
  """

def hvp(
  graph: LogicalGraph,
  primals: list[str],
  tangents: list[str],
  outputs: list[str],
  mode: str = ...,
  projected_tangents: list[str] | None = ...,
) -> LogicalGraph:
  """Synthesize a Hessian-vector product `LogicalGraph`.

  Args:
      graph: Primal scalar-output `LogicalGraph`.
      primals: Primal parameter/input node IDs.
      tangents: Vector direction node IDs.
      outputs: Target scalar loss output node IDs.
      mode: Composition order (`"forward-over-reverse"` or `"reverse-over-forward"`).
      projected_tangents: Optional projected tangent node IDs.

  Returns:
      Synthesized HVP `LogicalGraph`.
  """

def hvp_proven(
  graph: LogicalGraph,
  primals: list[str],
  tangents: list[str],
  outputs: list[str],
  mode: str = ...,
  projected_tangents: list[str] | None = ...,
) -> Result[AutodiffFault, ProvenGraph[AcyclicSortedPhase]]:
  """Synthesize a proven acyclic Hessian-vector product graph purely via `Result`.

  Args:
      graph: Primal scalar-output `LogicalGraph`.
      primals: Primal parameter/input node IDs.
      tangents: Vector direction node IDs.
      outputs: Target scalar loss output node IDs.
      mode: Composition order (`"forward-over-reverse"` or `"reverse-over-forward"`).
      projected_tangents: Optional projected tangent node IDs.

  Returns:
      `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(AutodiffFault)`.
  """

def get_jvp_dictionary(op_type: str) -> DifferentiableOpDictionary | None:
  """Lookup registered symbolic `DifferentiableOpDictionary` for forward-mode `op_type`.

  Args:
      op_type: Canonical IR operation identifier.

  Returns:
      Registered `DifferentiableOpDictionary` or `None`.
  """

def get_vjp_dictionary(op_type: str) -> DifferentiableOpDictionary | None:
  """Lookup registered symbolic `DifferentiableOpDictionary` for reverse-mode `op_type`.

  Args:
      op_type: Canonical IR operation identifier.

  Returns:
      Registered `DifferentiableOpDictionary` or `None`.
  """

__all__ = [
  "MissingJVPRuleError",
  "get_jvp_dictionary",
  "get_vjp_dictionary",
  "grad",
  "grad_proven",
  "hvp",
  "hvp_proven",
  "jvp",
  "jvp_proven",
]
