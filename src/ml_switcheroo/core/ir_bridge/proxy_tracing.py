"""Live ``ProxyTensor`` Tracing and Shape-Inference Hook Utilities for ``ir_bridge``.

Provides ``_resolve_ir_dtype``, ``_run_shape_inference_hooks``, ``_eval_proxy_ast_expr``,
and ``trace_with_zero_proxy_tensors``.
"""

from __future__ import annotations

import ast
import importlib
import logging
import operator as _op
import typing
from collections.abc import Mapping, Sequence

from ml_switcheroo_ir import (
  DimensionType,
  DType,
  Err,
  LogicalGraph,
  LogicalNode,
  Ok,
  Result,
  ShapeUnificationError,
)
from ml_switcheroo_ir.shapes import (
  SymbolicConstraintTracker,
  SymConst,
  SymExpr,
  is_sym_expr,
  parse_symbolic_expr_result,
  substitute_sym_expr,
  sym_expr_simplify,
)

from ml_switcheroo.core.compiler.compiler_passes import ensure_compiler_and_zero_on_path
from ml_switcheroo.core.compiler.ir import canonicalize_compiler_graph
from ml_switcheroo.exceptions import GraphExtractionError, MLSwitcherooError


@typing.runtime_checkable
class _ShapeInferenceModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.transforms.passes.shape_inference`` module."""

  def shape_inference_pass(self, graph: LogicalGraph) -> LogicalGraph | None:
    """Run shape inference over ``graph``.

    Args:
        graph: Target ``LogicalGraph``.

    Returns:
        Optional updated ``LogicalGraph`` or None.
    """


@typing.runtime_checkable
class _LearnedShapesModuleProtocol(typing.Protocol):
  """Protocol for ``shape_inference`` modules exposing ``annotate_learned_shapes``."""

  def annotate_learned_shapes(
    self,
    graph: LogicalGraph,
    observed_shapes: typing.Mapping[str, list[int]],
  ) -> None:
    """Annotate observed runtime shapes onto ``graph``.

    Args:
        graph: Target ``LogicalGraph``.
        observed_shapes: Mapping from node identifier to concrete shape list.
    """


class _TracingStateProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.tracing.global_tracing_state``."""

  def start_tracing(self) -> None:
    """Start proxy tensor tracing."""
    ...

  def add_node(self, node: LogicalNode) -> None:
    """Add a node to the active graph.

    Args:
        node: ``LogicalNode`` to add.
    """
    ...

  def stop_tracing(self) -> LogicalGraph:
    """Stop proxy tensor tracing and return the traced ``LogicalGraph``.

    Returns:
        Traced ``LogicalGraph``.
    """
    ...


class _ProxyTensorProtocol(typing.Protocol):
  """Protocol for ``ProxyTensor`` instances.

  Attributes:
      id: Node identifier string.
      dtype: Data type string.
  """

  id: str
  dtype: str

  @property
  def shape(self) -> Sequence[int | str]:
    """Return covariant tensor shape dimensions.

    Returns:
        Sequence of integer or symbolic string dimensions.
    """
    ...


class _ProxyTensorCtorProtocol(typing.Protocol):
  """Protocol for ``ProxyTensor`` constructor."""

  def __call__(self, *, id: str, shape: Sequence[int | str], dtype: str) -> _ProxyTensorProtocol:
    """Construct a ``ProxyTensor`` instance.

    Args:
        id: Node identifier.
        shape: Tensor shape sequence.
        dtype: Data type string.

    Returns:
        ``ProxyTensor`` instance.
    """
    ...


@typing.runtime_checkable
class _TracingModuleProtocol(typing.Protocol):
  """Protocol for ``ml_switcheroo_compiler.tracing``.

  Attributes:
      global_tracing_state: The global tracing state (``_TracingStateProtocol | None``).
      ProxyTensor: The proxytensor (``_ProxyTensorCtorProtocol | None``).
  """

  global_tracing_state: _TracingStateProtocol | None
  ProxyTensor: _ProxyTensorCtorProtocol | None


def _resolve_ir_dtype(dtype_val: str | DType | None) -> DType:
  """Resolve a string or ``DType`` value into an ``ml_switcheroo_ir.DType`` enum.

  Args:
      dtype_val: String dtype identifier or ``DType``.

  Returns:
      Resolved ``DType`` enum member (defaults to ``DType.float32``).
  """
  if isinstance(dtype_val, DType):
    return dtype_val
  clean = str(dtype_val or "float32").strip().lower()
  for member in DType:
    if member.value == clean or member.name == clean:
      return member
  return DType.float32


def resolve_symbolic_shape_tuple(
  raw_shape: Sequence[DimensionType],
  bindings: Mapping[str, int] | None = None,
) -> Result[ShapeUnificationError, tuple[int | SymExpr, ...]]:
  """Parse and simplify `raw_shape` into closed `int | SymExpr` dimensions via `SymbolicSolver`.

  Args:
      raw_shape: Sequence of concrete integers, `SymExpr` nodes, or symbolic dimension strings.
      bindings: Optional concrete dimension variable bindings.

  Returns:
      `Ok(tuple[int | SymExpr, ...])` or `Err(ShapeUnificationError)`.
  """
  tracker = SymbolicConstraintTracker()
  for var_name, val in (bindings or {}).items():
    if isinstance(val, bool) or val <= 0:
      return Err(
        ShapeUnificationError(
          lhs=var_name,
          rhs=val,
          reason=f"Shape binding '{var_name}={val}' must be a positive integer.",
        )
      )
    tracker.add_constraint(var_name, val)
  solved = tracker.solve()

  normalized: list[int | SymExpr] = []
  for dim in raw_shape:
    if isinstance(dim, bool):
      return Err(ShapeUnificationError(lhs="bool", rhs="int", reason="Boolean is not a valid dimension."))
    if isinstance(dim, int):
      normalized.append(dim)
      continue
    if is_sym_expr(dim):
      sub_expr = sym_expr_simplify(substitute_sym_expr(dim, solved))
      normalized.append(sub_expr.value if isinstance(sub_expr, SymConst) else sub_expr)
      continue
    parsed = parse_symbolic_expr_result(str(dim).strip())
    if isinstance(parsed, Err):
      return Err(ShapeUnificationError(lhs=dim, rhs="SymExpr", reason=str(parsed.error)))
    sub_expr = sym_expr_simplify(substitute_sym_expr(parsed.value, solved))
    normalized.append(sub_expr.value if isinstance(sub_expr, SymConst) else sub_expr)
  return Ok(tuple(normalized))


def _run_shape_inference_hooks(
  graph: LogicalGraph,
  observed_shapes: typing.Mapping[str, list[int]],
) -> None:
  """Propagate shapes and invoke optional ``ml-switcheroo-compiler`` shape-inference hooks.

  Args:
      graph: Target ``LogicalGraph`` to annotate.
      observed_shapes: Concrete runtime tensor shapes keyed by symbol/node name.
  """
  try:
    from ml_switcheroo.core.compiler.ir import (
      SHAPE_CONSTANT_PROP_PASS,
      Ok,
      ProvenGraph,
      SchemaValidPhase,
      clone_logical_graph,
      run_proven_graph_pass,
    )

    proven_seed: ProvenGraph[SchemaValidPhase] = ProvenGraph.mint(
      clone_logical_graph(graph),
      ordered_nodes=tuple(graph.nodes.values()),
    )
    prop_res = run_proven_graph_pass(proven_seed, SHAPE_CONSTANT_PROP_PASS)
    if isinstance(prop_res, Ok):
      updated = prop_res.value.thaw()
      graph.replace_nodes(updated.nodes)
      graph.inputs = list(updated.inputs)
      graph.outputs = list(updated.outputs)
      graph.initializers = dict(updated.initializers)
    shape_inf_mod = importlib.import_module("ml_switcheroo_compiler.transforms.passes.shape_inference")
    if not isinstance(shape_inf_mod, _ShapeInferenceModuleProtocol) or not isinstance(
      shape_inf_mod, _LearnedShapesModuleProtocol
    ):
      raise ImportError("shape_inference module missing required hooks")
    shape_inf_mod.shape_inference_pass(graph)
    shape_inf_mod.annotate_learned_shapes(graph, observed_shapes)
  except (
    ImportError,
    ValueError,
    TypeError,
    KeyError,
    AttributeError,
    IndexError,
    RuntimeError,
    MLSwitcherooError,
  ) as exc:
    logging.getLogger(__name__).debug("Shape inference hook skipped: %s", exc)


_PROXY_BINOP_DISPATCH: dict[
  type[ast.operator],
  typing.Callable[
    [_ProxyTensorProtocol | int | float | str | bool | None, _ProxyTensorProtocol | int | float | str | bool | None],
    _ProxyTensorProtocol | int | float | str | bool | None,
  ],
] = {
  ast.Add: _op.add,
  ast.Sub: _op.sub,
  ast.Mult: _op.mul,
  ast.Div: _op.truediv,
  ast.FloorDiv: _op.floordiv,
  ast.Mod: _op.mod,
  ast.Pow: _op.pow,
  ast.MatMult: _op.matmul,
}


def _eval_proxy_ast_expr(
  node: ast.AST,
  env: dict[str, _ProxyTensorProtocol | int | float | str | bool | None],
) -> _ProxyTensorProtocol | int | float | str | bool | None:
  """Evaluate a Python AST expression on ``ProxyTensor`` inputs without ``compile``/``exec``.

  Args:
      node: Python ``ast.AST`` expression node.
      env: Local variable mapping.

  Returns:
      Evaluated ``ProxyTensor`` or scalar literal.

  Raises:
      GraphExtractionError: If ``node`` is not a supported ``ProxyTensor`` AST expression.
  """
  if isinstance(node, ast.Name):
    return env[node.id]
  if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (int, float, str, bool))):
    return node.value
  if not isinstance(node, ast.BinOp):
    raise GraphExtractionError(f"Unsupported proxy AST expression: {type(node).__name__}")
  op_fn = _PROXY_BINOP_DISPATCH.get(type(node.op))
  if op_fn is None:
    raise GraphExtractionError(f"Unsupported proxy AST binary operator: {type(node.op).__name__}")
  lhs = _eval_proxy_ast_expr(node.left, env)
  rhs = _eval_proxy_ast_expr(node.right, env)
  return op_fn(lhs, rhs)


def _execute_first_public_function(
  code: str,
  proxy_inputs: list[_ProxyTensorProtocol],
) -> None:
  """Execute the first top-level public function in ``code`` on ``proxy_inputs``.

  Args:
      code: Source Python code string.
      proxy_inputs: Initialized ``ProxyTensor`` argument list.

  Raises:
      RuntimeError: If a function body statement is not a non-empty ``return`` statement.
  """
  tree = ast.parse(code, filename="<zero_proxy_trace>")
  for stmt in tree.body:
    if isinstance(stmt, ast.FunctionDef) and not stmt.name.startswith("_"):
      arg_names = [a.arg for a in stmt.args.args]
      trace_ns: dict[str, _ProxyTensorProtocol | int | float | str | bool | None] = {
        arg_names[i]: proxy_inputs[i] for i in range(min(len(arg_names), len(proxy_inputs)))
      }
      for body_stmt in stmt.body:
        if isinstance(body_stmt, ast.Return) and body_stmt.value is not None:
          _eval_proxy_ast_expr(body_stmt.value, trace_ns)
        else:
          raise RuntimeError("Unsupported or raising statement in trace")
      break


def trace_with_zero_proxy_tensors(
  code: str,
  input_shapes: list[tuple[int, ...]],
  dtype: str = "float32",
  seed: int = 42,
) -> LogicalGraph | None:
  """Capture a live ``LogicalGraph`` using ``ml_switcheroo_compiler.tracing.state.global_tracing_state``.

  Args:
      code: Source Python code string.
      input_shapes: Inferred or configured input tensor shapes.
      dtype: Input tensor dtype string.
      seed: Deterministic random seed.

  Returns:
      Captured ``LogicalGraph`` if tracing succeeded and recorded nodes, otherwise None.
  """
  ensure_compiler_and_zero_on_path()
  try:
    tracing_mod = importlib.import_module("ml_switcheroo_compiler.tracing")
  except ImportError:
    return None

  if not isinstance(tracing_mod, _TracingModuleProtocol):
    return None
  global_state = tracing_mod.global_tracing_state
  proxy_cls = tracing_mod.ProxyTensor
  if global_state is None or proxy_cls is None:
    return None

  global_state.start_tracing()
  ir_dt = _resolve_ir_dtype(dtype)
  try:
    proxy_inputs: list[_ProxyTensorProtocol] = []
    for idx, shape in enumerate(input_shapes):
      node_id = f"input_{idx}" if idx > 0 else "x"
      global_state.add_node(LogicalNode(id=node_id, op_type="Input", shape_metadata=tuple(shape), dtype=ir_dt))
      proxy_inputs.append(proxy_cls(id=node_id, shape=list(shape), dtype=dtype))
    _execute_first_public_function(code, proxy_inputs)
  except (
    KeyError,
    ValueError,
    TypeError,
    AttributeError,
    IndexError,
    ZeroDivisionError,
    RuntimeError,
    MLSwitcherooError,
  ) as exc:
    logging.getLogger(__name__).debug("Zero proxy trace ended early: %s", exc)
  finally:
    traced_graph: LogicalGraph = global_state.stop_tracing()

  return canonicalize_compiler_graph(traced_graph) if traced_graph.nodes else None


__all__ = [
  "_LearnedShapesModuleProtocol",
  "_ProxyTensorCtorProtocol",
  "_ProxyTensorProtocol",
  "_ShapeInferenceModuleProtocol",
  "_TracingModuleProtocol",
  "_TracingStateProtocol",
  "_eval_proxy_ast_expr",
  "_resolve_ir_dtype",
  "_run_shape_inference_hooks",
  "resolve_symbolic_shape_tuple",
  "trace_with_zero_proxy_tensors",
]
