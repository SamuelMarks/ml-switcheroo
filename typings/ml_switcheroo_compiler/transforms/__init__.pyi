"""Strict type stubs for `ml_switcheroo_compiler.transforms` (v0.0.4)."""

from ml_switcheroo_compiler.transforms.pass_manager import PassManager as PassManager
from ml_switcheroo_compiler.transforms.typeclasses import (
  SCHEMA_PROOF_PASS as SCHEMA_PROOF_PASS,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  SHARDING_PROOF_PASS as SHARDING_PROOF_PASS,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  TypedCompilerPass as TypedCompilerPass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  build_grounding_proof_pass as build_grounding_proof_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  compose_typed_passes as compose_typed_passes,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  fixpoint_endo_pass as fixpoint_endo_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  lift_callable_to_typed_pass as lift_callable_to_typed_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  lift_endo_to_acyclic_pass as lift_endo_to_acyclic_pass,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  prove_full_graph_pipeline as prove_full_graph_pipeline,
)
from ml_switcheroo_compiler.transforms.typeclasses import (
  typed_pass_to_proven_endo as typed_pass_to_proven_endo,
)

__all__ = [
  "SCHEMA_PROOF_PASS",
  "SHARDING_PROOF_PASS",
  "PassManager",
  "TypedCompilerPass",
  "build_grounding_proof_pass",
  "compose_typed_passes",
  "fixpoint_endo_pass",
  "lift_callable_to_typed_pass",
  "lift_endo_to_acyclic_pass",
  "prove_full_graph_pipeline",
  "typed_pass_to_proven_endo",
]
