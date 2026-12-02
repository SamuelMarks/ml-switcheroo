"""Strict type stubs for `ml_switcheroo_compiler.backends` (v0.0.4)."""

from ml_switcheroo_compiler.backends.base_generator import (
  BaseGenerator as BaseGenerator,
)
from ml_switcheroo_compiler.backends.base_generator import (
  ClassBasedGenerator as ClassBasedGenerator,
)
from ml_switcheroo_compiler.backends.base_generator import (
  PythonStringGenerator as PythonStringGenerator,
)
from ml_switcheroo_compiler.backends.op_adt import (
  CanonicalOp as CanonicalOp,
)
from ml_switcheroo_compiler.backends.op_adt import (
  OpEvalDictionaries as OpEvalDictionaries,
)
from ml_switcheroo_compiler.backends.op_adt import (
  evaluate_canonical_op as evaluate_canonical_op,
)
from ml_switcheroo_compiler.backends.op_adt import (
  parse_node_to_canonical_op as parse_node_to_canonical_op,
)
from ml_switcheroo_compiler.backends.registry import (
  BackendName as BackendName,
)
from ml_switcheroo_compiler.backends.registry import (
  BackendRegistry as BackendRegistry,
)
from ml_switcheroo_compiler.backends.registry import (
  get_active_backend as get_active_backend,
)
from ml_switcheroo_compiler.backends.registry import (
  register_backend as register_backend,
)
from ml_switcheroo_compiler.backends.typeclasses import (
  PyTreeNodeTypeclass as PyTreeNodeTypeclass,
)

__all__ = [
  "BackendName",
  "BackendRegistry",
  "BaseGenerator",
  "CanonicalOp",
  "ClassBasedGenerator",
  "OpEvalDictionaries",
  "PyTreeNodeTypeclass",
  "PythonStringGenerator",
  "evaluate_canonical_op",
  "get_active_backend",
  "parse_node_to_canonical_op",
  "register_backend",
]
