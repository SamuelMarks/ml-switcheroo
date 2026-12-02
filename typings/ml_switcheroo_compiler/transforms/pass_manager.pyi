"""Strict type stubs for `ml_switcheroo_compiler.transforms.pass_manager` (v0.0.4)."""

import typing
from collections.abc import Callable

from ml_switcheroo_compiler.core.errors import CompilerDomainError
from ml_switcheroo_compiler.transforms.typeclasses import GroundingManifestArg, TypedCompilerPass
from ml_switcheroo_ir import (
  AcyclicSortedPhase,
  Endo,
  FullyVerifiedPhase,
  IRGraph,
  ProvenGraph,
  Result,
)

PassInputSpec: typing.TypeAlias = (
  TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]
  | Endo[ProvenGraph[AcyclicSortedPhase]]
  | Callable[[IRGraph], IRGraph | bool | None]
)

class PassManager:
  """Multi-pass iterative and Kleisli-composable IR graph optimization manager."""

  def __init__(self) -> None:
    """Initialize an empty `PassManager`."""

  def add_pass(self, ir_pass: PassInputSpec, name: str | None = ...) -> None:
    """Append `ir_pass` to the optimization pipeline.

    Args:
        ir_pass: `TypedCompilerPass`, `Endo`, or legacy `IRGraph` rewrite callable.
        name: Optional human-readable pass name.
    """

  def load_from_config(self, config_path: str | None = ..., opt_level: str | None = ...) -> None:
    """Populate standard optimization passes from configuration or `opt_level`.

    Args:
        config_path: Optional YAML/JSON pass configuration file path.
        opt_level: Optional optimization level preset (e.g. `"O1"`, `"O2"`, `"O3"`).
    """

  def validate(self, graph: IRGraph) -> None:
    """Validate structural invariants of `graph` at an imperative boundary.

    Args:
        graph: `IRGraph` to validate.
    """

  def to_typed_pass(self) -> TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]:
    """Export all registered passes as a single composed `TypedCompilerPass`.

    Returns:
        Composed `TypedCompilerPass[AcyclicSortedPhase, AcyclicSortedPhase]`.
    """

  def to_proven_endo(self) -> Endo[ProvenGraph[AcyclicSortedPhase]]:
    """Export all registered passes as a pure `Endo[ProvenGraph[AcyclicSortedPhase]]`.

    Returns:
        Composed `Endo[ProvenGraph[AcyclicSortedPhase]]`.
    """

  def run_proven(
    self,
    graph: IRGraph | ProvenGraph[AcyclicSortedPhase],
  ) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Execute registered passes purely returning `Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]`.

    Args:
        graph: Raw `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.

    Returns:
        `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(CompilerDomainError)`.
    """

  def run_checked(
    self,
    graph: IRGraph | ProvenGraph[AcyclicSortedPhase],
  ) -> Result[CompilerDomainError, ProvenGraph[AcyclicSortedPhase]]:
    """Execute registered passes with post-pass acyclicity verification.

    Args:
        graph: Raw `IRGraph` or `ProvenGraph[AcyclicSortedPhase]`.

    Returns:
        `Ok(ProvenGraph[AcyclicSortedPhase])` or `Err(CompilerDomainError)`.
    """

  @staticmethod
  def prove_grounded_pipeline(
    graph: IRGraph,
    snapshots_path: GroundingManifestArg = ...,
  ) -> Result[CompilerDomainError, ProvenGraph[FullyVerifiedPhase]]:
    """Prove acyclicity, schema, sharding, and grounding cumulatively on `graph`.

    Args:
        graph: Raw `IRGraph` to verify.
        snapshots_path: Optional snapshot manifest mapping, path, or `None`.

    Returns:
        `Ok(ProvenGraph[FullyVerifiedPhase])` or `Err(CompilerDomainError)`.
    """

  def run(self, graph: IRGraph) -> IRGraph:
    """Execute all registered passes once over `graph` at an imperative boundary.

    Args:
        graph: Input `IRGraph`.

    Returns:
        Transformed `IRGraph`.
    """

  def run_until_converged(self, graph: IRGraph, max_iterations: int = ...) -> IRGraph:
    """Iterate registered passes on `graph` until fixed-point convergence or `max_iterations`.

    Args:
        graph: Input `IRGraph`.
        max_iterations: Maximum fixpoint iterations.

    Returns:
        Converged `IRGraph`.
    """

__all__ = [
  "PassInputSpec",
  "PassManager",
]
