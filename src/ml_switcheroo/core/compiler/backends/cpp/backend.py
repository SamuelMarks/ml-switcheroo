"""C++ Compiler Backend consuming ``ProvenGraph[AcyclicSortedPhase]``.

Translates acyclic, topologically sorted ``ProvenGraph[AcyclicSortedPhase]`` instances
into PyTorch C++ extension source modules via ``TorchCppExtensionGenerator`` and ``CppMapper``.
"""

from __future__ import annotations

import typing

from ml_switcheroo_ir import AttributeValue
from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.cpp.cst import (
  BinaryExpression,
  CppNode,
  Expression,
  Identifier,
  MethodCall,
  RawStatement,
  ReturnStatement,
  TypeIdentifier,
  VariableDeclaration,
)
from ml_switcheroo.core.compiler.backends.cpp.generator import TorchCppExtensionGenerator
from ml_switcheroo.core.compiler.backends.cpp.mapper import CppMapper
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, LogicalNode, ProvenGraph
from ml_switcheroo.core.escape_hatch import EscapeHatch, EscapeHatchNotice, LineCommentSyntax

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

_CPP_INTERNAL_TRIVIA_KEYS: typing.Final[frozenset[str]] = frozenset(
  {"leading_trivia", "trailing_trivia", "runtime_comment"}
)

_STATELESS_ATEN_CPP_OPS: typing.Final[dict[str, str]] = {
  "abs": "torch::abs",
  "acos": "torch::acos",
  "add": "torch::add",
  "asin": "torch::asin",
  "atan": "torch::atan",
  "bmm": "torch::bmm",
  "cat": "torch::cat",
  "ceil": "torch::ceil",
  "clamp": "torch::clamp",
  "clip": "torch::clamp",
  "concat": "torch::cat",
  "cos": "torch::cos",
  "cosh": "torch::cosh",
  "div": "torch::div",
  "divide": "torch::div",
  "dot": "torch::dot",
  "elu": "torch::elu",
  "erf": "torch::erf",
  "exp": "torch::exp",
  "flatten": "torch::flatten",
  "floor": "torch::floor",
  "gelu": "torch::gelu",
  "leakyrelu": "torch::leaky_relu",
  "leaky_relu": "torch::leaky_relu",
  "log": "torch::log",
  "log1p": "torch::log1p",
  "log_softmax": "torch::log_softmax",
  "logsoftmax": "torch::log_softmax",
  "matmul": "torch::matmul",
  "max": "torch::max",
  "maximum": "torch::maximum",
  "mean": "torch::mean",
  "min": "torch::min",
  "minimum": "torch::minimum",
  "mm": "torch::mm",
  "mul": "torch::mul",
  "multiply": "torch::mul",
  "neg": "torch::neg",
  "negate": "torch::neg",
  "pow": "torch::pow",
  "power": "torch::pow",
  "prod": "torch::prod",
  "reciprocal": "torch::reciprocal",
  "relu": "torch::relu",
  "reshape": "torch::reshape",
  "round": "torch::round",
  "rsqrt": "torch::rsqrt",
  "sigmoid": "torch::sigmoid",
  "sign": "torch::sign",
  "silu": "torch::silu",
  "sin": "torch::sin",
  "sinh": "torch::sinh",
  "softmax": "torch::softmax",
  "sqrt": "torch::sqrt",
  "square": "torch::square",
  "squeeze": "torch::squeeze",
  "sub": "torch::sub",
  "subtract": "torch::sub",
  "sum": "torch::sum",
  "tan": "torch::tan",
  "tanh": "torch::tanh",
  "transpose": "torch::transpose",
  "unsqueeze": "torch::unsqueeze",
  "where": "torch::where",
}

_STATEFUL_LAYER_OPS: typing.Final[frozenset[str]] = frozenset(
  {
    "batchnorm",
    "batchnorm1d",
    "batchnorm2d",
    "batchnorm3d",
    "conv",
    "conv1d",
    "conv2d",
    "conv3d",
    "convtranspose1d",
    "convtranspose2d",
    "convtranspose3d",
    "dense",
    "dropout",
    "embedding",
    "groupnorm",
    "gru",
    "instancenorm1d",
    "instancenorm2d",
    "layernorm",
    "lazyconv2d",
    "lazylinear",
    "linear",
    "lstm",
    "multiheadattention",
    "rmsnorm",
    "rnn",
  }
)

_FORWARDED_SCALAR_ATTR_KEYS: typing.Final[tuple[str, ...]] = (
  "arg_0",
  "arg_1",
  "arg_2",
  "dim",
  "axis",
  "start_dim",
  "end_dim",
  "min",
  "max",
  "keepdim",
)


class CppBackend(CompilerBackend):
  """Compiler backend emitting C++ PyTorch extension modules from ``ProvenGraph[AcyclicSortedPhase]``.

  Attributes:
      mapper: ``CppMapper`` translating abstract operator types to ``torch::*`` C++ symbols.
  """

  def __init__(self, semantics: "SemanticsManager | None" = None) -> None:
    """Initialize ``CppBackend`` with optional ``SemanticsManager``.

    Args:
        semantics: Optional ``SemanticsManager`` instance.
    """
    super().__init__(semantics=semantics)
    self.mapper: CppMapper = CppMapper()

  def _resolve_aten_symbol(self, op_type: str) -> str | None:
    """Resolve ``op_type`` into a grounded ATen C++ ``torch::*`` function or ``None`` if stateful/unmapped.

    Args:
        op_type: Logical operation type or qualified source API string.

    Returns:
        Grounded C++ function symbol (e.g. ``'torch::relu'``) or ``None`` when stateful or unknown.
    """
    leaf = op_type.split(".")[-1].lower()
    if leaf in _STATEFUL_LAYER_OPS:
      return None
    if leaf in _STATELESS_ATEN_CPP_OPS:
      return _STATELESS_ATEN_CPP_OPS[leaf]

    if self.semantics is not None:
      defn = self.semantics.get_definition(op_type) or self.semantics.get_definition(op_type.split(".")[-1])
      if defn is not None:
        _abs_id, details = defn
        variants = details.get("variants")
        if isinstance(variants, dict):
          cpp_var = variants.get("cpp")
          if isinstance(cpp_var, dict) and isinstance(cpp_var.get("api"), str):
            return str(cpp_var["api"])
          torch_var = variants.get("torch")
          if isinstance(torch_var, dict) and isinstance(torch_var.get("api"), str):
            t_api = str(torch_var["api"])
            if not t_api.startswith("torch.nn.") or t_api.startswith("torch.nn.functional."):
              t_leaf = t_api.split(".")[-1].lower()
              if t_leaf in _STATELESS_ATEN_CPP_OPS:
                return _STATELESS_ATEN_CPP_OPS[t_leaf]
              if t_api.startswith("torch.") and "." not in t_api[len("torch.") :]:
                return f"torch::{t_api[len('torch.') :]}"
    return None

  @staticmethod
  def _extract_scalar_attr_literals(attributes: typing.Mapping[str, AttributeValue]) -> list[Expression]:
    """Convert scalar numeric or boolean ``LogicalNode`` attributes into C++ literal ``Identifier`` arguments.

    Args:
        attributes: Node attribute mapping.

    Returns:
        Ordered list of C++ ``Expression`` tokens for recognized scalar parameters.
    """
    extra_args: list[Expression] = []
    for key in _FORWARDED_SCALAR_ATTR_KEYS:
      if key not in attributes:
        continue
      raw = attributes[key]
      if isinstance(raw, bool):
        extra_args.append(Identifier(name="true" if raw else "false"))
      elif isinstance(raw, (int, float)):
        extra_args.append(Identifier(name=str(raw)))
    return extra_args

  @staticmethod
  def _emit_cpp_escape_hatch(node: LogicalNode, srcs: list[str]) -> list[CppNode]:
    """Build C++ ``// <SWITCHEROO_FAILED_TO_TRANS>`` comment statements for an unlowerable node.

    Args:
        node: Untranslated ``LogicalNode``.
        srcs: Incoming operand variable names.

    Returns:
        List of ``RawStatement`` lines carrying the structured escape hatch.
    """
    leaf = node.op_type.split(".")[-1].lower()
    is_stateful = leaf in _STATEFUL_LAYER_OPS
    reason = (
      f"Stateful layer '{node.op_type}' requires parameter/weight tensors not passed to stateless forward()."
      if is_stateful
      else f"Operation '{node.op_type}' has no grounded ATen C++ lowering."
    )
    hint = (
      f"Pass weight/bias torch::Tensor parameters into forward() and call torch::nn::functional::{leaf}(...)."
      if is_stateful
      else f"Implement an explicit libtorch / ATen C++ expression computing '{node.id}' from ({', '.join(srcs)})."
    )
    notice = EscapeHatchNotice(
      source_construct=f"{node.op_type} ({node.id})",
      target_dialect="cpp",
      reason=reason,
      hint=hint,
    )
    rendered = EscapeHatch.render_dialect_block(notice, LineCommentSyntax("//"))
    return [RawStatement(code=line) for line in rendered.splitlines()]

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` into a C++ extension source file.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Rendered C++ source code string.
    """
    graph = proven.graph
    mod_name = graph.name or "switcheroo_cpp_ext"
    generator = TorchCppExtensionGenerator(module_name=mod_name)

    incoming_by_target: dict[str, list[tuple[int, int, str]]] = {}
    for edge_idx, edge in enumerate(graph.edges):
      incoming_by_target.setdefault(edge.target, []).append((edge.target_idx, edge_idx, edge.source))

    fn_args: list[dict[str, str]] = []
    body_stmts: list[CppNode] = []
    last_tensor_var: str = "x"

    for node in proven.ordered_nodes:
      srcs = list(node.inputs) if node.inputs else [s for _, _, s in sorted(incoming_by_target.get(node.id, []))]
      if node.op_type == "Input":
        fn_args.append({"name": node.id, "type": "torch::Tensor"})
        last_tensor_var = node.id
      elif node.op_type == "Output":
        if srcs:
          last_tensor_var = srcs[0]
      else:
        mapped_op = self.mapper.resolve_op(node.op_type)
        if mapped_op is not None and len(srcs) == 2:
          init_expr: Expression = BinaryExpression(
            left=Identifier(name=srcs[0]),
            operator=mapped_op,
            right=Identifier(name=srcs[1]),
          )
          body_stmts.append(
            VariableDeclaration(
              type_id=TypeIdentifier(name="torch::Tensor"),
              name=node.id,
              initializer=init_expr,
            )
          )
          last_tensor_var = node.id
          continue

        aten_fn = self._resolve_aten_symbol(node.op_type)
        if aten_fn is not None:
          call_args: list[Expression] = [Identifier(name=s) for s in srcs]
          call_args.extend(self._extract_scalar_attr_literals(node.attributes))
          body_stmts.append(
            VariableDeclaration(
              type_id=TypeIdentifier(name="torch::Tensor"),
              name=node.id,
              initializer=MethodCall(name=aten_fn, arguments=call_args),
            )
          )
          last_tensor_var = node.id
        else:
          body_stmts.extend(self._emit_cpp_escape_hatch(node, srcs))

    if not fn_args:
      fn_args.append({"name": "x", "type": "torch::Tensor"})

    body_stmts.append(ReturnStatement(value=Identifier(name=last_tensor_var)))
    fwd_func = generator.generate_forward_function(fn_args, body_stmts)
    return generator.build_module(fwd_func).to_text()


__all__ = ["CppBackend"]
