"""Graph Patcher for AST Surgery.

This module implements the execution phase of the Graph-Guided Rewriting pipeline.
It applies a set of topological mutations (Deletions, Replacements) generated
by the ``GraphDiffer`` to the concrete syntax tree (CST) of the source code.

It bridges the gap between the Abstract Logical Graph and the physical source code
by using **Provenance Tracking** to locate the exact CST nodes corresponding
to graph nodes, and the **Snippet Emitter** to generate valid replacement code.
"""

import typing

import libcst as cst
import pydantic
from typing_extensions import override

from ml_switcheroo.core.compiler.ir import LogicalNode
from ml_switcheroo.exceptions import DialectLoweringError


class SnippetEmitterProtocol(typing.Protocol):
  """Protocol for snippet emitter used by GraphPatcher."""

  def emit_init(self, node: LogicalNode) -> cst.SimpleStatementLine:
    """Emit initialization statement for a LogicalNode.

    Args:
        node: LogicalNode to emit.

    Returns:
        Emitted SimpleStatementLine.
    """
    ...

  def emit_call(self, node: LogicalNode, input_vars: list[str], output_var: str) -> cst.SimpleStatementLine:
    """Emit call statement for a LogicalNode.

    Args:
        node: LogicalNode to emit.
        input_vars: Input variable names.
        output_var: Output variable name.

    Returns:
        Emitted SimpleStatementLine.
    """
    ...

  def emit_expression(self, node: LogicalNode, input_vars: list[str]) -> cst.BaseExpression:
    """Emit expression node for a LogicalNode.

    Args:
        node: LogicalNode to emit.
        input_vars: Input variable names.

    Returns:
        Emitted BaseExpression.
    """
    ...


class PatchAction(pydantic.BaseModel):
  """Base class for patch instructions.

  Attributes:
      node_id: The identifier of the logical node in the graph targeted by the action.
  """

  model_config = pydantic.ConfigDict(extra="forbid", arbitrary_types_allowed=True)

  node_id: str = ""


class DeleteAction(PatchAction):
  """Instruction to remove a node from the AST.

  Used for nodes that have been fused into others or pruned.
  """


class ReplaceAction(PatchAction):
  """Instruction to replace an existing node with a new code snippet.

  Commonly used for:
  1. Replacing a sequence anchor (e.g. Conv2d) with a Fused Block.
  2. Swapping layer definitions in `__init__`.

  Attributes:
      new_node: The logical definition of the new component.
      input_vars: List of variable names to pass as arguments.
      output_var: The variable name to assign result to.
      is_init: If True, uses `emit_init` logic (assignments).
               If False, uses `emit_call` logic (executions).
      is_stateful: Explicit statefulness provenance derived from `OperationDef.op_type == OpType.CLASS`.
  """

  new_node: LogicalNode | pydantic.BaseModel | None = None
  input_vars: list[str] = pydantic.Field(default_factory=list)
  output_var: str = "x"
  is_init: bool = False
  is_stateful: bool = False


class GraphPatcher(cst.CSTTransformer):
  """LibCST Transformer that applies graph optimizations to source code.

  It builds a reverse-lookup map of the Provenance Registry to identify
  CST nodes by object identity, then checks against the Transformation Plan
  during traversal to apply Deletes or Replacements.
  """

  def __init__(
    self,
    plan: typing.Sequence[PatchAction],
    provenance: dict[str, cst.CSTNode],
    emitter: SnippetEmitterProtocol,
  ) -> None:
    """Initialize the patcher.

    Args:
        plan: Ordered sequence of actions to perform.
        provenance: Mapping of LogicalNode ID -> Original CST Node.
        emitter: Logic for synthesizing new Python code.
    """
    self.plan: list[PatchAction] = list(plan)
    self.provenance = provenance
    self.emitter = emitter

    # Index actions for O(1) lookup during traversal
    # Map: id(CSTNode) -> List[PatchAction]
    # One node might trigger multiple actions (e.g. if one ID maps to Init and Call)
    # But wait, provenance maps ID -> Node. One ID maps to one Node?
    # Actually GraphExtractor maps ID -> Node.
    # If 'conv1' is used in init and forward, GraphExtractor usually picks one primary definition?
    # GraphExtractor `node_map` currently maps ID -> Definition (Init) OR Call (Forward) depending on phase.
    # It overwrites. This is a limitation of simple provenance.
    # Ideally, we need ID -> {InitNode, CallNode}.
    # For this implementation, we assume we map by ID. If we encounter a node, we check if there's an action.

    # Improvement: Provenance map should support multiple contexts or keys?
    # Or Actions distinguish init/call.
    # Actions distinguish is_init.
    # We need to map `id(node)` to the specific action.
    # But provenance only gives `node_id` -> `cst_node`.
    # If `node_id` is used for both init and call, provenance only stores ONE.
    # GraphExtractor in phase 1 implementation overwrote node_map entries?
    # "self.node_map[attr_name] = node" (Init)
    # "self.node_map[layer_name] = context_node" (Call - function)
    # "self.node_map[ext_id] = arg" (Input)

    # If a layer has both Init and Call, GraphExtractor only tracked the Init?
    # No, `_analyze_layer_def` tracks init. `_analyze_call_expression` tracks functional/ephemeral nodes.
    # For Stateful layers, `provenance` in GraphExtractor `layer_registry` stores the *logical* node.
    # The `node_map` stores CST anchor.
    # Currently the extractor implementation only stored ONE cst anchor per ID.
    # So deleting a stateful layer deletes its Init, but not its Call?
    # We need to support patching based on the ID available.
    # For now, let's assume the Patcher acts on what is in Provenance.

    self._action_map: dict[int, PatchAction] = {}
    self._build_action_index()

  def _build_action_index(self) -> None:
    """Correlate Plan IDs with CST Nodes via Provenance.

    Populates ``_action_map`` keying by ``id(node)``. Supports both single-site
    provenance (``node_id -> cst_node``) and dual init/call provenance
    (``node_id -> init_cst_node`` and ``f"{node_id}:call" -> call_cst_node``).
    """
    for action in self.plan:
      node_id = action.node_id
      call_key = f"{node_id}:call"
      if isinstance(action, ReplaceAction) and not action.is_init and call_key in self.provenance:
        self._action_map[id(self.provenance[call_key])] = action
      elif node_id in self.provenance:
        self._action_map[id(self.provenance[node_id])] = action
      if isinstance(action, DeleteAction) and call_key in self.provenance:
        self._action_map[id(self.provenance[call_key])] = action

  # --- Statement Level Hooks ---

  @override
  def leave_Assign(
    self, original_node: cst.Assign, updated_node: cst.Assign
  ) -> cst.BaseSmallStatement | cst.FlattenSentinel[cst.BaseSmallStatement] | cst.RemovalSentinel:
    """Intercept Assignment statements (e.g. `self.conv = ...`, `y = func(x)`).

    Args:
        original_node: The original CST Assign node before transformation.
        updated_node: The updated CST Assign node after potential child transformations.

    Returns:
        The replaced Assign node, SimpleStatementLine, or RemovalSentinel if deleted.
    """
    res = self._handle_node(original_node, updated_node)
    if isinstance(res, (cst.BaseSmallStatement, cst.FlattenSentinel, cst.RemovalSentinel)):
      return res
    return updated_node

  @override
  def leave_Expr(
    self, original_node: cst.Expr, updated_node: cst.Expr
  ) -> cst.BaseSmallStatement | cst.FlattenSentinel[cst.BaseSmallStatement] | cst.RemovalSentinel:
    """Intercept Expression statements (e.g. `func(x)` without assignment).

    Args:
        original_node: The original CST Expr node before transformation.
        updated_node: The updated CST Expr node after potential child transformations.

    Returns:
        The replaced Expr node, SimpleStatementLine, or RemovalSentinel if deleted.
    """
    res = self._handle_node(original_node, updated_node)
    if isinstance(res, (cst.BaseSmallStatement, cst.FlattenSentinel, cst.RemovalSentinel)):
      return res
    return updated_node

  @override
  def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.BaseExpression:
    """Intercept Call expressions to apply expression-level graph replacements.

    Args:
        original_node: The original CST Call node before transformation.
        updated_node: The updated CST Call node after potential child transformations.

    Returns:
        The replaced Call expression, BaseExpression, or RemovalSentinel if deleted.
    """
    res = self._handle_node(original_node, updated_node)
    if isinstance(res, cst.BaseExpression):
      return res
    return updated_node

  @override
  def leave_SimpleStatementLine(
    self, original_node: cst.SimpleStatementLine, updated_node: cst.SimpleStatementLine
  ) -> cst.SimpleStatementLine | cst.RemovalSentinel:
    """Clean up statements that became empty due to children deletion.

    Args:
        original_node: The original CST SimpleStatementLine node.
        updated_node: The updated CST SimpleStatementLine node.

    Returns:
        The cleaned SimpleStatementLine, or a RemovalSentinel if empty.
    """
    # If logic removed the inner assign/expr, `updated_node.body` is empty list
    if not updated_node.body:
      return cst.RemoveFromParent()
    return updated_node

  def _handle_node(
    self, original: cst.CSTNode, updated: cst.CSTNode
  ) -> cst.CSTNode | cst.RemovalSentinel | cst.FlattenSentinel[cst.BaseSmallStatement]:
    """Core dispatch logic for performing patch mutations.

    Identifies if a node matches an action in the index, then dispatches
    either deletion or substitution based replacement.

    Args:
        original: The original CST node being processed.
        updated: The updated CST node from normal LibCST traversal.

    Returns:
        The newly generated CST structure, the original updated node, or a RemovalSentinel.

    Raises:
        DialectLoweringError: If a ``ReplaceAction`` does not carry a valid ``LogicalNode``.
    """
    oid = id(original)
    if oid not in self._action_map:
      return updated

    action = self._action_map[oid]

    if isinstance(action, DeleteAction):
      return cst.RemoveFromParent()

    if isinstance(action, ReplaceAction):
      if not isinstance(action.new_node, LogicalNode):
        raise DialectLoweringError(f"ReplaceAction requires LogicalNode, got {type(action.new_node).__name__}.")
      if action.is_init:
        # Initialization (Statement) replacement
        new_stmt = self.emitter.emit_init(action.new_node)
        return self._unwrap_stmt_if_nested(original, new_stmt)
      # Execution logic
      # Replacing Call/Expr/Assign

      # Check if context expects Expression or Statement
      is_expr_context = isinstance(original, (cst.Call, cst.BaseExpression)) and not isinstance(
        original, (cst.Expr, cst.Assign)
      )

      if is_expr_context:
        expr_res: cst.BaseExpression = self.emitter.emit_expression(action.new_node, action.input_vars)
        return expr_res
      # Statement-like replacement
      new_stmt = self.emitter.emit_call(action.new_node, action.input_vars, action.output_var)
      return self._unwrap_stmt_if_nested(original, new_stmt)

    return updated

  def _unwrap_stmt_if_nested(
    self, context_node: cst.CSTNode, new_stmt: cst.SimpleStatementLine
  ) -> cst.SimpleStatementLine | cst.FlattenSentinel[cst.BaseSmallStatement]:
    """Support: If we are replacing a node that is already inside a SimpleStatementLine body list.

    (like Assign or Expr), we should return the inner component to avoid double wrapping.

    Args:
        context_node: The parent/original node determining the structural context.
        new_stmt: The newly emitted statement line structure.

    Returns:
        A FlattenSentinel containing the unwrapped inner body nodes if applicable,
        or the original new_stmt object.
    """
    if isinstance(context_node, (cst.Assign, cst.Expr)) and new_stmt.body:
      # Return FlattenSentinel of the inner nodes
      return cst.FlattenSentinel(new_stmt.body)

    return new_stmt
