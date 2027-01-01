"""Forward method construction strategies."""

import typing

import libcst as cst
from libcst import matchers as m

from ml_switcheroo.core.compiler.backends.python_strategies.init import (
  _resolve_traits,
  apply_node_trivia_to_stmt,
  format_args_from_metadata,
)
from ml_switcheroo.core.compiler.backends.python_strategies.sharding import (
  format_partition_spec,
  format_partition_spec_tf,
  format_partition_spec_torch,
)
from ml_switcheroo.core.compiler.ir import LogicalNode, PartitionSpec

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.compiler.backends.python import PythonBackend
  from ml_switcheroo.semantics.manager import SemanticsManager
  from ml_switcheroo.semantics.schema import StructuralTraits


def _emit_jax_sharding(current_var: str, sharding: PartitionSpec) -> str:
  """Format a JAX sharding constraint statement.

  Args:
      current_var: Current tensor variable name.
      sharding: Sharding specification object.

  Returns:
      Formatted Python statement string.
  """
  spec_str = format_partition_spec(sharding)
  return f"{current_var} = jax.lax.with_sharding_constraint({current_var}, {spec_str})"


def _emit_torch_sharding(current_var: str, sharding: PartitionSpec) -> str:
  """Format a PyTorch DTensor distribute_tensor statement.

  Args:
      current_var: Current tensor variable name.
      sharding: Sharding specification object.

  Returns:
      Formatted Python statement string.
  """
  spec_str = format_partition_spec_torch(sharding)
  return f"{current_var} = distribute_tensor({current_var}, self.mesh, [{spec_str}])"


def _emit_tf_sharding(current_var: str, sharding: PartitionSpec) -> str:
  """Format a Keras/TensorFlow distribution layout comment statement.

  Args:
      current_var: Current tensor variable name.
      sharding: Sharding specification object.

  Returns:
      Formatted Python statement string.
  """
  spec_str = format_partition_spec_tf(sharding)
  return f"pass  # {current_var} = keras.distribution.layout({spec_str})"


def _emit_mlx_sharding(current_var: str, _sharding: PartitionSpec) -> str:
  """Format an MLX distributed sharding comment statement.

  Args:
      current_var: Current tensor variable name.
      _sharding: Sharding specification object.

  Returns:
      Formatted Python statement string.
  """
  return f"pass  # MLX: mx.distributed.shard({current_var})"


_SHARDING_STYLE_EMITTERS: dict[str, typing.Callable[[str, PartitionSpec], str]] = {
  "with_sharding_constraint": _emit_jax_sharding,
  "distribute_tensor": _emit_torch_sharding,
  "distribution_layout": _emit_tf_sharding,
  "distributed_shard": _emit_mlx_sharding,
}


@typing.runtime_checkable
class _FrameworkAliasesProtocol(typing.Protocol):
  """Protocol for semantics objects providing ``get_framework_aliases``."""

  def get_framework_aliases(self) -> dict[str, tuple[str, str]]:
    """Return mapping of framework keys to ``(module_path, alias_name)`` tuples.

    Returns:
        Framework alias dictionary.
    """
    ...


def _collapse_default_imported_alias(
  func_api: str,
  framework: str,
  semantics: "SemanticsManager | None",
  traits: "StructuralTraits",
) -> str:
  """Collapse ``func_api`` to its configured short alias when ``traits.default_imports`` binds that alias.

  For example, converts ``jax.numpy.abs`` -> ``jnp.abs`` when ``import jax.numpy as jnp``
  is in ``default_imports``, and ``mlx.core.abs`` -> ``mx.abs`` when ``import mlx.core as mx``
  is in ``default_imports`` (avoiding unbound root ``NameError`` on ``mlx``).

  Args:
      func_api: Resolved dotted target API string.
      framework: Target framework identifier.
      semantics: Optional ``SemanticsManager`` providing alias metadata.
      traits: Resolved ``StructuralTraits`` carrying ``default_imports``.

  Returns:
      Alias-collapsed API path string when bound by ``default_imports``, otherwise ``func_api``.
  """
  if not isinstance(semantics, _FrameworkAliasesProtocol) or "." not in func_api or not traits.default_imports:
    return func_api
  aliases = semantics.get_framework_aliases()
  if framework not in aliases:
    return func_api
  mod_path, alias_name = aliases[framework]
  if not mod_path or not alias_name or mod_path == alias_name:
    return func_api
  prefix = f"{mod_path}."
  if not func_api.startswith(prefix):
    return func_api
  alias_bound = any(imp.endswith((f" as {alias_name}", f" import {alias_name}")) for imp in traits.default_imports)
  if alias_bound:
    return f"{alias_name}.{func_api[len(prefix) :]}"
  return func_api


def build_forward(
  nodes: list[LogicalNode],
  framework: str,
  semantics: "SemanticsManager | None",
  traits: "StructuralTraits",
  backend: "PythonBackend | None" = None,
  *,
  stateless_function: bool = False,
) -> cst.FunctionDef:
  """Construct the forward/inference CST function node for a synthesized Python model or pure function.

  Args:
      nodes: Ordered list of LogicalNodes in the model graph.
      framework: Target framework identifier string.
      semantics: Optional SemanticsManager for operation variant resolution.
      traits: StructuralTraits for the target framework.
      backend: Optional PythonBackend instance providing layer statefulness checks.
      stateless_function: When ``True``, emits a top-level ``def forward(x):`` without ``self``.

  Returns:
      Constructed LibCST FunctionDef node for the model's inference method or pure function.
  """
  stmts: list[cst.BaseStatement] = []
  input_nodes = [n for n in nodes if n.op_type == "Input"]
  input_arg_name = "x"
  if input_nodes:
    inp_attrs = input_nodes[0].attributes
    input_arg_name = str(inp_attrs.get("name", input_nodes[0].id))

  current_var = input_arg_name
  var_map = {input_nodes[0].id: input_arg_name} if input_nodes else {}

  for node in nodes:
    op_type: str = str(node.op_type)
    if op_type == "Input":
      continue
    if op_type == "Output":
      ret_stmt = cst.ensure_type(cst.parse_statement(f"return {current_var}"), cst.SimpleStatementLine)
      stmts.append(apply_node_trivia_to_stmt(ret_stmt, node, include_runtime_comment=True))
      continue

    is_stateful = bool(backend._is_stateful_layer(node)) if backend is not None else False
    if is_stateful:
      line = f"{current_var} = self.{node.id}({current_var})"
      call_stmt = cst.ensure_type(cst.parse_statement(line), cst.SimpleStatementLine)
      stmts.append(apply_node_trivia_to_stmt(call_stmt, node, include_runtime_comment=True))
    else:
      resolved_traits = _resolve_traits(framework, traits)
      func_api: str = op_type
      if semantics is not None:
        from ml_switcheroo.semantics.resolution import query_resolve_operation, query_variant

        typed_var = query_variant(semantics, func_api, framework)
        if typed_var is not None and typed_var.api is not None:
          func_api = typed_var.api
        else:
          rev = query_resolve_operation(semantics, func_api)
          if rev is not None:
            abstract_id, _ = rev
            resolved_var = query_variant(semantics, abstract_id, framework)
            if resolved_var is not None and resolved_var.api is not None:
              func_api = resolved_var.api
      func_api = _collapse_default_imported_alias(func_api, framework, semantics, resolved_traits)

      args_str = current_var
      filtered_attrs = (
        {k: v for k, v in node.attributes.items() if not (k == "arg_0" and str(v) == current_var)}
        if node.attributes
        else None
      )
      extra_args = format_args_from_metadata(filtered_attrs)
      if extra_args:
        args_str += f", {extra_args}"
      line = f"{current_var} = {func_api}({args_str})"
      func_stmt = cst.ensure_type(cst.parse_statement(line), cst.SimpleStatementLine)
      stmts.append(apply_node_trivia_to_stmt(func_stmt, node, include_runtime_comment=True))

    resolved_traits = _resolve_traits(framework, traits)
    from ml_switcheroo.core.compiler.ir import extract_partition_spec

    sharding_val = extract_partition_spec(node.sharding)
    sharding_style = resolved_traits.sharding_style
    sharding_emitter = _SHARDING_STYLE_EMITTERS.get(sharding_style or "")
    if sharding_val is not None and sharding_emitter is not None:
      sharding_line = sharding_emitter(current_var, sharding_val)
      stmts.append(cst.parse_statement(sharding_line))

    var_map[node.id] = current_var

  if not stmts or not m.matches(stmts[-1], m.SimpleStatementLine(body=[m.Return()])):
    stmts.append(cst.parse_statement(f"return {current_var}"))

  resolved_traits_end = _resolve_traits(framework, traits)
  if stateless_function:
    return cst.FunctionDef(
      name=cst.Name("forward"),
      params=cst.Parameters(params=[cst.Param(name=cst.Name(input_arg_name))]),
      body=cst.IndentedBlock(body=stmts),
    )

  func_name = resolved_traits_end.forward_method if resolved_traits_end.forward_method else "forward"

  return cst.FunctionDef(
    name=cst.Name(func_name),
    params=cst.Parameters(
      params=[
        cst.Param(name=cst.Name("self")),
        cst.Param(name=cst.Name(input_arg_name)),
      ]
    ),
    body=cst.IndentedBlock(body=stmts),
  )
