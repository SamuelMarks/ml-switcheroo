"""Strict type stubs for `ml_switcheroo_compiler.interpreter` (v0.0.4)."""

from ml_switcheroo_compiler.interpreter.evaluator import evaluate_graph as evaluate_graph
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
  EvalEnv as EvalEnv,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
  build_tensor_core_eager_dictionary as build_tensor_core_eager_dictionary,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
  evaluate_graph_with_env as evaluate_graph_with_env,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
  evaluate_graph_with_typeclass as evaluate_graph_with_typeclass,
)
from ml_switcheroo_compiler.interpreter.typeclass_evaluator import (
  evaluate_tensor_graph as evaluate_tensor_graph,
)

__all__ = [
  "EvalEnv",
  "build_tensor_core_eager_dictionary",
  "evaluate_graph",
  "evaluate_graph_with_env",
  "evaluate_graph_with_typeclass",
  "evaluate_tensor_graph",
]
