"""Python Snippet Emitter.

This module provides the `PythonSnippetEmitter`, a specialized backend component
designed to generate atomic Python statements (CST nodes) from LogicalNodes.

Unlike `PythonBackend` which synthesizes entire modules/classes, this emitter
focuses on generating individual:
1.  **Initialization Statements**: `self.layer = LayerClass(...)`
2.  **Execution Statements**: `output = self.layer(input)`
3.  **Expressions**: `self.layer(input)` or `func(input)`

This is used by the ``GraphPatcher`` to surgically insert new code for
nodes created during Graph Optimization (e.g. Fused Operations).
"""

import typing

import libcst as cst
from ml_switcheroo_ir import AttributeValue

from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, LogicalNode, ProvenGraph
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.exceptions import BackendEmissionError, SyntaxParseError
from ml_switcheroo.frameworks.base import get_adapter
from ml_switcheroo.semantics.schema import StructuralTraits


class PythonSnippetEmitter:
  """Generate isolated Python statements from LogicalNodes.

  Adapts generation logic based on the target framework's ``StructuralTraits``
  to ensure idiomatic code (e.g., injecting `rngs` when required, resolving layer
  and functional namespace prefixes).

  Attributes:
      framework: Resolved target framework key.
      traits: Resolved ``StructuralTraits`` for ``framework``.
      diagnostics: Accumulated escape-hatch diagnostic messages from emission failures.
  """

  def __init__(self, framework: str = "") -> None:
    """Initialize the snippet emitter.

    Args:
        framework: Target framework key (defaults to primary registered framework).

    """
    from ml_switcheroo.config import default_source_framework

    resolved_fw = framework or default_source_framework()
    self.framework: str = resolved_fw
    adapter = get_adapter(resolved_fw)
    self.traits: StructuralTraits = adapter.structural_traits if adapter is not None else StructuralTraits()
    self.diagnostics: list[str] = []
    self._last_expr_error: str | None = None

  def _consume_last_expr_error(self) -> str | None:
    """Return and reset ``_last_expr_error`` captured during ``emit_expression``.

    Returns:
        Captured expression emission error string, or ``None`` if emission succeeded.
    """
    err = self._last_expr_error
    self._last_expr_error = None
    return err

  @staticmethod
  def _hatch_leading_lines(reason: str, hint: str) -> list[cst.EmptyLine]:
    """Build single-line escape-hatch leading comment lines for a degraded CST statement.

    Args:
        reason: Diagnostic reason string (may span multiple lines).
        hint: Actionable completion hint string (may span multiple lines).

    Returns:
        List of ``cst.EmptyLine`` comment headers bounded by ``EscapeHatch`` markers.
    """
    reason_lines = [part.strip() for part in reason.splitlines() if part.strip()] or ["Unspecified emission failure."]
    hint_lines = [part.strip() for part in hint.splitlines() if part.strip()]
    out: list[cst.EmptyLine] = [cst.EmptyLine(comment=cst.Comment(EscapeHatch.START_MARKER), newline=cst.Newline())]
    out.extend(cst.EmptyLine(comment=cst.Comment(f"# Reason: {line}"), newline=cst.Newline()) for line in reason_lines)
    out.extend(cst.EmptyLine(comment=cst.Comment(f"# Hint: {line}"), newline=cst.Newline()) for line in hint_lines)
    out.append(cst.EmptyLine(comment=cst.Comment(EscapeHatch.END_MARKER), newline=cst.Newline()))
    return out

  def emit_init(self, node: LogicalNode) -> cst.SimpleStatementLine:
    """Generate the initialization statement for a stateful layer.

    Args:
        node: The logical node describing the layer.

    Returns:
        A LibCST statement node representing `self.id = Kind(...)`.

    """
    if not self._is_stateful_layer(node):
      return cst.SimpleStatementLine(body=[cst.Pass()])

    kind = self._resolve_api_name(node.op_type)
    func_node = cst.parse_expression(kind)

    args_list = self._build_args_from_metadata(node.attributes)

    if self.traits.requires_rng_in_init and not any(
      isinstance(a.keyword, cst.Name) and a.keyword.value == "rngs" for a in args_list
    ):
      # Needs rngs=rngs, inject it directly if it doesn't already exist.
      args_list.append(cst.Arg(keyword=cst.Name("rngs"), equal=cst.AssignEqual(), value=cst.Name("rngs")))

    call_node = cst.Call(func=func_node, args=args_list)
    assign_target = cst.AssignTarget(target=cst.Attribute(value=cst.Name("self"), attr=cst.Name(node.id)))
    assign = cst.Assign(targets=[assign_target], value=call_node)
    if self.traits.module_base is None and self.traits.fallback_module_base is None:
      reason = f"Stateful layer '{node.op_type}' cannot be initialized on stateless target '{self.framework}'."
      hint = f"Pass explicit weight/bias arrays instead of stateful attribute 'self.{node.id}'."
      self.diagnostics.append(reason)
      return cst.SimpleStatementLine(body=[assign], leading_lines=self._hatch_leading_lines(reason, hint))

    return cst.SimpleStatementLine(body=[assign])

  def emit_call(
    self,
    node: LogicalNode,
    input_vars: list[str],
    output_var: str,
  ) -> cst.SimpleStatementLine:
    """Generate the execution call statement (Assignment).

    Args:
        node: The logical node.
        input_vars: List of variable names to pass as arguments.
        output_var: Variable name to assign the result to.

    Returns:
        A LibCST statement node (Assign).

    """
    if node.op_type == "Input":
      if input_vars and input_vars[0] != output_var:
        return cst.SimpleStatementLine(
          body=[cst.Assign(targets=[cst.AssignTarget(target=cst.Name(output_var))], value=cst.Name(input_vars[0]))]
        )
      return cst.SimpleStatementLine(body=[cst.Pass()])

    self._last_expr_error = None
    call_expr = self.emit_expression(node, input_vars)
    leading: list[cst.EmptyLine] = []
    expr_err = self._consume_last_expr_error()
    if expr_err is not None:
      leading = self._hatch_leading_lines(
        expr_err,
        f"Provide a valid '{self.framework}' call expression for '{node.op_type}'.",
      )

    return cst.SimpleStatementLine(
      body=[cst.Assign(targets=[cst.AssignTarget(target=cst.Name(output_var))], value=call_expr)],
      leading_lines=leading,
    )

  def emit_expression(self, node: LogicalNode, input_vars: list[str]) -> cst.BaseExpression:
    """Generate the function call expression (without assignment).

    Records an escape-hatch diagnostic on ``self.diagnostics`` and returns ``cst.Ellipsis()``
    if ``node`` or ``input_vars`` cannot be parsed into valid Python CST nodes.

    Args:
        node: The logical node.
        input_vars: List of input variable names.

    Returns:
        A LibCST expression node (``cst.Call`` or ``cst.Ellipsis`` on syntax error).

    """
    try:
      func_node: cst.BaseExpression
      if self._is_stateful_layer(node):
        func_node = cst.Attribute(value=cst.Name("self"), attr=cst.Name(node.id))
      else:
        func_name = self._resolve_api_name(node.op_type)
        func_node = cst.parse_expression(func_name)

      args_list = [cst.Arg(value=cst.parse_expression(v)) for v in input_vars]

      attrs = node.attributes
      if not self._is_stateful_layer(node) and attrs:
        extra_args = self._build_args_from_metadata(attrs)
        args_list.extend(extra_args)

      return cst.Call(func=func_node, args=args_list)
    except (cst.ParserSyntaxError, SyntaxError, ValueError, TypeError, BackendEmissionError, SyntaxParseError) as exc:
      reason = f"Failed to synthesize Python expression for '{node.op_type}' ({node.id}): {exc}"
      self.diagnostics.append(reason)
      self._last_expr_error = reason
      return cst.Ellipsis()

  def _is_stateful_layer(self, node: LogicalNode) -> bool:
    """Determine if a logical node represents a stateful layer.

    Args:
        node: The logical node to check.

    Returns:
        True if stateful, False otherwise.
    """
    op_type = node.op_type
    if op_type in ["Input", "Output"]:
      return False
    if op_type.startswith("func_") or "functional" in op_type or "ops" in op_type:
      return False
    leaf = op_type.split(".")[-1]
    return bool(leaf and leaf[0].isupper())

  def _resolve_api_name(self, kind: str) -> str:
    """Resolve the API name based on the framework.

    Args:
        kind: The original kind string.

    Returns:
        The resolved fully qualified API string.
    """
    if "." in kind:
      return kind

    clean_kind = kind
    if kind.startswith("func_"):
      clean_kind = kind[5:]

    layer_pref = self.traits.layer_namespace_prefix
    func_pref = self.traits.functional_namespace_prefix
    if layer_pref and clean_kind[0].isupper():
      return f"{layer_pref}.{clean_kind}"
    if func_pref and not clean_kind[0].isupper():
      return f"{func_pref}.{clean_kind}"

    return clean_kind

  def _build_args_from_metadata(self, metadata: typing.Mapping[str, AttributeValue] | None) -> list[cst.Arg]:
    """Build libcst arguments from node metadata.

    Args:
        metadata: The dictionary of metadata values.

    Returns:
        A list of libcst Arg nodes.
    """
    if not metadata:
      return []
    args_list = []
    for key in sorted(metadata.keys()):
      val = str(metadata[key])
      val_node = cst.parse_expression(val)
      if key.startswith("arg_"):
        args_list.append(cst.Arg(value=val_node))
      else:
        args_list.append(cst.Arg(keyword=cst.Name(key), equal=cst.AssignEqual(), value=val_node))
    return args_list

  def emit_proven_statements(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
  ) -> list[cst.SimpleStatementLine]:
    """Emit ordered execution statements for all compute nodes in a ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Ordered list of ``cst.SimpleStatementLine`` statements.
    """
    stmts: list[cst.SimpleStatementLine] = []
    for node in proven.ordered_nodes:
      if node.op_type in ("Input", "Output"):
        continue
      stmts.append(self.emit_call(node, list(node.inputs), node.id))
    return stmts
