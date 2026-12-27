"""StableHLO Emitter Backend.

Translates Python CST to MLIR using the StableHLO dialect for math operations
and the Func/Builtin dialects for structure. It relies on the SemanticsManager
to map Python source APIs (like `torch.abs`) to StableHLO operations (like `stablehlo.abs`).
"""

import typing

import libcst as cst
from pydantic import JsonValue
from typing_extensions import override

from ml_switcheroo.core.cst.base import Trivia
from ml_switcheroo.core.mlir.cst import AttributeNode, BlockNode, OperationNode, RegionNode, TypeNode, ValueNode
from ml_switcheroo.core.mlir.emitter import PythonToMlirEmitter
from ml_switcheroo.core.mlir.emitter_expr import build_mlir_escape_trivia
from ml_switcheroo.core.mlir.type_inference import TypeInferencePass, parse_py_type_to_mlir
from ml_switcheroo.core.mlir.types import FloatType, FunctionType, TensorType
from ml_switcheroo.core.runtime_models import RuntimeTraceReport

_BUILTIN_BINOP_TO_STABLEHLO: typing.Final[dict[str, str]] = {
  "binop.add": "stablehlo.add",
  "binop.sub": "stablehlo.subtract",
  "binop.mul": "stablehlo.multiply",
  "binop.div": "stablehlo.divide",
  "binop.floordiv": "stablehlo.divide",
  "binop.mod": "stablehlo.remainder",
  "binop.pow": "stablehlo.power",
  "binop.matmul": "stablehlo.dot",
  "binop.and": "stablehlo.and",
  "binop.or": "stablehlo.or",
  "binop.xor": "stablehlo.xor",
  "binop.lshift": "stablehlo.shift_left",
  "binop.rshift": "stablehlo.shift_right_arithmetic",
}

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.dsl import FrameworkVariant, OperationDef
  from ml_switcheroo.semantics.manager import SemanticsManager


class LegacyDefinitionSemanticsProtocol(typing.Protocol):
  """Protocol for minimal semantics stubs exposing ``get_definition``."""

  def get_definition(self, name: str) -> tuple[str, dict[str, JsonValue]] | None:
    """Resolve ``name`` to ``(abstract_id, details_dict)``.

    Args:
        name: Source API string.

    Returns:
        ``(abstract_id, details_dict)`` tuple or ``None``.
    """
    ...


@typing.runtime_checkable
class _TypedOperationSemanticsProtocol(typing.Protocol):
  """Protocol for semantics managers supporting typed ``resolve_operation`` and ``get_variant``."""

  def resolve_operation(self, api_name: str) -> tuple[str, "OperationDef"] | None:
    """Resolve ``api_name`` into ``(abstract_id, OperationDef)``.

    Args:
        api_name: Source API string.

    Returns:
        ``(abstract_id, OperationDef)`` tuple or ``None``.
    """
    ...

  def get_variant(self, abstract_id: str, framework: str) -> "FrameworkVariant | None":
    """Look up typed ``FrameworkVariant`` for ``(abstract_id, framework)``.

    Args:
        abstract_id: Abstract operation identifier.
        framework: Target framework key.

    Returns:
        Typed ``FrameworkVariant`` or ``None``.
    """
    ...


class StableHloEmitter(PythonToMlirEmitter):
  """Specialized Emitter that produces StableHLO, Func, and Builtin dialect operations."""

  def __init__(
    self,
    semantics: "SemanticsManager | LegacyDefinitionSemanticsProtocol",
    runtime_trace: RuntimeTraceReport | None = None,
  ) -> None:
    """Initialize the emitter with access to the Semantic Knowledge Base and optional runtime trace.

    Args:
        semantics: The manager instance to use for API resolution.
        runtime_trace: Optional ``RuntimeTraceReport`` for interweaving ranked tensor types and trivia.

    """
    super().__init__(runtime_trace=runtime_trace)
    self.semantics = semantics

  @override
  def _emit_class_def(self, node: cst.ClassDef) -> OperationNode:
    """Map Python Class to 'builtin.module'.

    Args:
        node: LibCST ClassDef node.

    Returns:
        MLIR OperationNode representing a module.

    """
    self.ctx.enter_scope()
    # Standard MLIR uses @name syntax for symbols, but module ops usually
    # take a symbol name attribute if nested, or just define a scope.
    # We model it as a nested module for structural parity.
    name_attr = AttributeNode(name="sym_name", value=f'"{node.name.value}"')
    attributes = [name_attr]

    region = RegionNode(blocks=[self._emit_block(node.body)])
    op = OperationNode(name="module", attributes=attributes, regions=[region])
    self.ctx.exit_scope()
    return op

  @override
  def _emit_func_def(self, node: cst.FunctionDef) -> OperationNode:
    """Map Python Function to 'func.func'.

    Args:
        node: LibCST FunctionDef node.

    Returns:
        MLIR OperationNode representing the function.

    """
    self.ctx.enter_scope()
    func_name = node.name.value

    block_args = []
    initial_env = {}
    input_types = []
    is_inf = func_name not in ("__init__", "setup")
    in_idx = 0

    for param in node.params.params:
      if isinstance(param.name, cst.Name):
        p_name = param.name.value
        val = self.ctx.allocate_ssa(prefix=f"%{p_name}")
        self.ctx.declare(p_name, val)

        # Type mapping
        mlir_type = parse_py_type_to_mlir("tensor<*xf32>")
        if param.annotation:
          anno_str = self._annotation_to_string(param.annotation.annotation)
          mlir_type = parse_py_type_to_mlir(anno_str)
        elif (
          is_inf
          and p_name not in ("self", "cls", "rngs")
          and self.runtime_trace is not None
          and self.runtime_trace.executed
          and self.runtime_trace.input_shapes
        ):
          shape_idx = min(in_idx, len(self.runtime_trace.input_shapes) - 1)
          mlir_type = TensorType(
            element_type=FloatType("f32"),
            shape=[int(d) for d in self.runtime_trace.input_shapes[shape_idx]],
          )
          in_idx += 1

        initial_env[p_name] = mlir_type
        input_types.append(mlir_type)
        block_args.append((val, TypeNode(body=mlir_type.to_string())))

    # Pre-pass type inference
    infer_pass = TypeInferencePass(initial_env=initial_env)
    node.body.visit(infer_pass)

    body_block = self._emit_block(node.body, label="^entry").model_copy(update={"arguments": block_args})

    # Determine result types
    result_types = []
    mlir_res_types = []
    if node.returns:
      rt_str = self._annotation_to_string(node.returns.annotation)
      mlir_res_type = parse_py_type_to_mlir(rt_str)
      result_types.append(TypeNode(body=mlir_res_type.to_string()))
      mlir_res_types.append(mlir_res_type)
    elif is_inf and self.runtime_trace is not None and self.runtime_trace.executed and self.runtime_trace.output_shape:
      mlir_res_type = TensorType(
        element_type=FloatType("f32"),
        shape=[int(d) for d in self.runtime_trace.output_shape],
      )
      result_types.append(TypeNode(body=mlir_res_type.to_string()))
      mlir_res_types.append(mlir_res_type)
    elif infer_pass.return_types:
      for rt in infer_pass.return_types:
        result_types.append(TypeNode(body=rt.to_string()))
        mlir_res_types.append(rt)

    func_type = FunctionType(inputs=input_types, results=mlir_res_types)

    # FuncOp attributes
    attrs = [
      AttributeNode(name="sym_name", value=f'"{func_name}"'),
      AttributeNode(
        name="function_type",
        value=func_type.to_string(),
      ),
    ]

    op = OperationNode(
      name="func.func",
      name_trivia=[Trivia(f" @{func_name} ")],
      attributes=attrs,
      regions=[RegionNode(blocks=[body_block])],
      result_types=result_types,
      has_parens=False,
    )
    self.ctx.exit_scope()
    return op

  @override
  def _emit_while(self, node: cst.While) -> list[OperationNode]:
    """Map Python While to 'stablehlo.while'.

    Args:
        node: LibCST While node.

    Returns:
        List of operations.
    """
    ops = []

    # 1. Condition Region
    cond_block = BlockNode(label="")
    cond_val, expr_ops = self._emit_expression(node.test)
    cond_block.operations.extend(expr_ops)
    cond_block.operations.append(OperationNode(name="stablehlo.return", operands=[cond_val], has_parens=False))
    cond_region = RegionNode(blocks=[cond_block])

    # 2. Body Region
    body_block = self._emit_block(node.body)
    if not body_block.operations or body_block.operations[-1].name not in (
      "func.return",
      "sw.return",
      "stablehlo.return",
    ):
      body_block.operations.append(OperationNode(name="stablehlo.return", operands=[], has_parens=False))
    body_region = RegionNode(blocks=[body_block])

    while_op = OperationNode(
      name="stablehlo.while",
      operands=[],  # We would need to capture state here
      regions=[cond_region, body_region],
      result_types=[],
      has_parens=False,
    )
    ops.append(while_op)
    return ops

  @override
  def _emit_if(self, node: cst.If) -> list[OperationNode]:
    """Map Python If to 'stablehlo.if' or 'stablehlo.case'.

    Currently handles basic if and else mapping to regions.

    Args:
        node: LibCST If node.

    Returns:
        List of operations.
    """
    ops: list[OperationNode] = []
    # 1. Evaluate condition
    cond_val, expr_ops = self._emit_expression(node.test)
    ops.extend(expr_ops)

    # 2. Emit true branch region
    true_block = self._emit_block(node.body)

    # MLIR regions require a terminator. For now, we inject a dummy if none exists
    # A true implementation must track mutated state across branches.
    if not true_block.operations or true_block.operations[-1].name not in (
      "func.return",
      "sw.return",
      "stablehlo.return",
    ):
      true_block.operations.append(OperationNode(name="stablehlo.return", operands=[]))

    true_region = RegionNode(blocks=[true_block])
    regions = [true_region]

    # 3. Emit false branch region (if else exists)
    if node.orelse is not None:
      if isinstance(node.orelse, cst.Else):
        false_block = self._emit_block(node.orelse.body)
        if not false_block.operations or false_block.operations[-1].name not in (
          "func.return",
          "sw.return",
          "stablehlo.return",
        ):
          false_block.operations.append(OperationNode(name="stablehlo.return", operands=[]))
        false_region = RegionNode(blocks=[false_block])
        regions.append(false_region)
      elif isinstance(node.orelse, cst.If):
        # To be strictly compliant with stablehlo.if vs case, we handle elif as nested here
        # Safe cast as we checked isinstance
        false_block = BlockNode(label="", operations=self._emit_if(node.orelse))
        if not false_block.operations or false_block.operations[-1].name not in (
          "func.return",
          "sw.return",
          "stablehlo.return",
        ):
          false_block.operations.append(OperationNode(name="stablehlo.return", operands=[]))
        false_region = RegionNode(blocks=[false_block])
        regions.append(false_region)
    else:
      # stablehlo.if requires two regions. If no else, emit empty region
      empty_block = BlockNode(label="", operations=[OperationNode(name="stablehlo.return", operands=[])])
      regions.append(RegionNode(blocks=[empty_block]))

    # We assume no return values (mutations) for this basic parity step.
    if_op = OperationNode(
      name="stablehlo.if",
      operands=[cond_val],
      regions=regions,
      result_types=[],
      has_parens=False,
    )
    ops.append(if_op)
    return ops

  @override
  def _emit_return(self, node: cst.Return) -> list[OperationNode]:
    """Map Python Return to 'func.return'.

    Args:
        node: LibCST Return node.

    Returns:
        List of operations (expression evaluation + return).

    """
    ops = []
    operands = []
    if node.value:
      val, expr_ops = self._emit_expression(node.value)
      ops.extend(expr_ops)
      operands.append(val)

    op = OperationNode(name="func.return", operands=operands, has_parens=False)
    ops.append(op)
    return ops

  @override
  def _emit_expression(self, expr: cst.BaseExpression) -> tuple[ValueNode, list[OperationNode]]:
    """Override expression generation to intercept and resolve Semantic Operations.

    Args:
        expr: LibCST Expression node.

    Returns:
        Tuple of (Result Value, List of Ops).

    """
    if isinstance(expr, cst.Call):
      return self._emit_call(expr)

    # Delegate to base logic first
    val, ops = super()._emit_expression(expr)

    # Post-process the generated operations to resolve 'sw.op' to 'stablehlo.*'
    resolved_ops: list[OperationNode] = []
    for op in ops:
      if op.name == "sw.op":
        resolved_ops.append(self._resolve_sw_op(op))
      elif op.name == "sw.constant":
        resolved_ops.append(self._resolve_sw_constant(op))
      else:
        resolved_ops.append(op)

    return val, resolved_ops

  @override
  def _emit_import(self, node: cst.Import | cst.ImportFrom) -> OperationNode:
    """Ignore imports in MLIR generation.

    Args:
        node: The import node.

    Returns:
        A dummy OperationNode that will be filtered out.
    """
    return OperationNode(name="stablehlo.dummy_import", operands=[], attributes=[])

  @override
  def _emit_statement(self, stmt: cst.CSTNode) -> list[OperationNode]:
    """Emit a statement, filtering out dummy imports.

    Args:
        stmt: The statement node.

    Returns:
        A list of generated operations.
    """
    ops = super()._emit_statement(stmt)
    return [op for op in ops if op.name != "stablehlo.dummy_import" and op.name != "sw.import"]

  def _resolve_sw_constant(self, op: OperationNode) -> OperationNode:
    """Transform a ``'sw.constant'`` node into an immutable ``'stablehlo.constant'`` node.

    Args:
        op: The operation node to transform.

    Returns:
        Updated immutable ``OperationNode``.
    """
    val_attr = next((a for a in op.attributes if a.name == "value"), None)
    if val_attr is None:
      return op.model_copy(update={"name": "stablehlo.constant"})

    raw_val = val_attr.value
    if isinstance(raw_val, str) and raw_val.startswith('"') and raw_val.endswith('"'):
      raw_val = raw_val[1:-1]

    is_float = "." in str(raw_val)
    mlir_type = "tensor<f32>" if is_float else "tensor<i32>"
    new_attrs = [a.model_copy(update={"value": f"dense<{raw_val}>"}) if a is val_attr else a for a in op.attributes]
    new_res_types = list(op.result_types) if op.result_types else [TypeNode(body=mlir_type)]
    return op.model_copy(
      update={
        "name": "stablehlo.constant",
        "attributes": new_attrs,
        "result_types": new_res_types,
      }
    )

  def _resolve_sw_op(self, op: OperationNode) -> OperationNode:
    """Transform a ``'sw.op'`` node into an immutable ``'stablehlo.*'`` node, or annotate with an escape hatch.

    Args:
        op: The operation node to transform.

    Returns:
        Updated immutable ``OperationNode`` (with ``// <SWITCHEROO_FAILED_TO_TRANS>`` when unmapped).
    """
    type_attr = next((a for a in op.attributes if a.name == "type"), None)
    if not type_attr:
      return op

    api_name = str(type_attr.value).strip('"').strip("'")
    mapped_name = self._lookup_stablehlo_op(api_name)
    if not mapped_name:
      if any("<SWITCHEROO_FAILED_TO_TRANS>" in t.text for t in op.leading_trivia):
        return op
      hatch_triv = build_mlir_escape_trivia(
        source_construct=api_name,
        target_dialect="stablehlo",
        reason=f"Operation '{api_name}' has no grounded StableHLO dialect mapping.",
        hint=f"Register a 'stablehlo' variant for '{api_name}' or lower into primitive StableHLO tensor ops.",
      )
      return op.model_copy(update={"leading_trivia": [*hatch_triv, *op.leading_trivia]})

    new_attrs = [a for a in op.attributes if a.name != "type"]
    new_res_types = list(op.result_types) if op.result_types else [TypeNode(body="tensor<*xf32>")]
    return op.model_copy(
      update={
        "name": mapped_name,
        "attributes": new_attrs,
        "result_types": new_res_types,
        "has_parens": False,
      }
    )

  def _lookup_stablehlo_op(self, api_name: str) -> str | None:
    """Query the SemanticsManager (with built-in Python binary operator fallback) for StableHLO ops.

    Args:
        api_name: Logic API string (e.g. 'torch.abs', 'binop.add').

    Returns:
        StableHLO operation name (e.g. 'stablehlo.abs', 'stablehlo.add') or None.

    """
    sem_obj = self.semantics
    if not isinstance(sem_obj, _TypedOperationSemanticsProtocol):
      defn = sem_obj.get_definition(api_name)
      if defn:
        _abstract_id, details = defn
        raw_variants = details.get("variants")
        shlo_var = raw_variants.get("stablehlo") if isinstance(raw_variants, dict) else None
        if isinstance(shlo_var, dict):
          api = shlo_var.get("api")
          if api is not None:
            return str(api)
      return _BUILTIN_BINOP_TO_STABLEHLO.get(api_name)

    resolved = sem_obj.resolve_operation(api_name)
    if resolved is not None:
      abstract_id, op_def = resolved
      shlo_typed = sem_obj.get_variant(abstract_id, "stablehlo") or op_def.variants.get("stablehlo")
      if shlo_typed is not None and shlo_typed.api:
        return shlo_typed.api
    return _BUILTIN_BINOP_TO_STABLEHLO.get(api_name)

  def _map_py_type_to_mlir(self, type_str: str) -> str:
    """Map Python type strings to MLIR types.

    Args:
        type_str: Python Type Hint string.

    Returns:
        MLIR Type string (e.g. 'f32').

    """
    return parse_py_type_to_mlir(type_str).to_string()

  def _emit_call(self, expr: cst.Call) -> tuple[ValueNode, list[OperationNode]]:
    """Handle semantic calls mapping them to StableHLO with specific attribute processing.

    Args:
        expr: Call expression.

    Returns:
        Tuple of Result Value, List of Ops.
    """
    flat_name = self._flatten_attr(expr.func)
    stablehlo_name = None
    if flat_name:
      stablehlo_name = self._lookup_stablehlo_op(flat_name)

    if not stablehlo_name:
      # Fall back to default logic
      val, ops = super()._emit_expression(expr)
      resolved_ops = []
      for op in ops:
        if op.name == "sw.op":
          resolved_ops.append(self._resolve_sw_op(op))
        elif op.name == "sw.constant":
          resolved_ops.append(self._resolve_sw_constant(op))
        else:
          resolved_ops.append(op)
      return val, resolved_ops

    # Process as StableHLO operation
    ops = []
    operands = []
    attributes = []
    regions = []

    # Map kwargs to attributes and positional args to operands
    for arg in expr.args:
      if arg.keyword:
        kw = arg.keyword.value
        attr_val = self._extract_literal(arg.value)
        attributes.append(AttributeNode(name=kw, value=attr_val))
      else:
        # Handle lambdas or functions for higher-order ops like reduce

        if isinstance(arg.value, cst.Lambda):
          self.ctx.enter_scope()
          l_args = []
          for p in arg.value.params.params:
            pname = p.name.value
            pval = self.ctx.allocate_ssa(prefix=f"%{pname}")
            self.ctx.declare(pname, pval)
            l_args.append((pval, TypeNode(body="tensor<*xf32>")))

          # Emit the expression inside the lambda
          res_val, expr_ops = self._emit_expression(arg.value.body)
          lambda_block = BlockNode(
            label="^bb0",
            arguments=l_args,
            operations=[*expr_ops, OperationNode(name="stablehlo.return", operands=[res_val])],
          )
          regions.append(RegionNode(blocks=[lambda_block]))
          self.ctx.exit_scope()
        else:
          v, o = self._emit_expression(arg.value)
          ops.extend(o)
          operands.append(v)

    # Add any StableHLO-specific formatting (e.g., dense element attributes)
    processed_attrs = []
    leading_triv: list[Trivia] = []
    for attr in attributes:
      if attr.value == "%untranslated":
        leading_triv.extend(
          build_mlir_escape_trivia(
            source_construct=f"{stablehlo_name}({attr.name}=...)",
            target_dialect="stablehlo",
            reason=f"Dynamic non-literal keyword argument '{attr.name}' cannot be encoded as a static MLIR attribute.",
            hint=f"Evaluate '{attr.name}' to a constant literal or pass it as a dynamic SSA operand.",
          )
        )
        processed_attrs.append(AttributeNode(name=attr.name, value='"untranslated"'))
      elif isinstance(attr.value, list):
        # E.g., padding=[1, 1] -> dense<[1, 1]>
        val_str = f"dense<[{', '.join(str(x) for x in attr.value)}]>"
        processed_attrs.append(AttributeNode(name=attr.name, value=val_str, type_annotation="tensor<2xi64>"))
      elif isinstance(attr.value, bool):
        processed_attrs.append(AttributeNode(name=attr.name, value="true" if attr.value else "false"))
      elif isinstance(attr.value, str):
        processed_attrs.append(AttributeNode(name=attr.name, value=f'"{attr.value}"'))
      else:
        processed_attrs.append(AttributeNode(name=attr.name, value=str(attr.value)))

    result = self.ctx.allocate_ssa()
    op = OperationNode(
      name=stablehlo_name,
      results=[result],
      operands=operands,
      attributes=processed_attrs,
      regions=regions,
      result_types=[TypeNode(body="tensor<*xf32>")],
      leading_trivia=leading_triv,
      has_parens=False,
    )
    ops.append(op)
    return result, ops

  def _extract_literal(self, node: cst.CSTNode) -> JsonValue:
    """Extract python literal from CST node.

    Args:
        node: The CST node containing a literal value.

    Returns:
        The extracted Python literal value, or ``'%untranslated'`` sentinel for dynamic expressions.
    """
    if isinstance(node, cst.Name) and node.value in ("True", "False"):
      return node.value == "True"
    if isinstance(node, cst.Integer):
      return int(node.value)
    if (
      isinstance(node, cst.UnaryOperation)
      and isinstance(node.operator, cst.Minus)
      and isinstance(node.expression, cst.Integer)
    ):
      return -int(node.expression.value)
    if isinstance(node, cst.Float):
      return float(node.value)
    if isinstance(node, cst.SimpleString):
      return node.value.strip("\"'")
    if isinstance(node, (cst.List, cst.Tuple)):
      return [self._extract_literal(el.value) for el in node.elements]
    return "%untranslated"
