"""Symbol Table and Type Inference Analysis with Control Flow Support.

This module provides a static analysis pass to infer variable types and scopes
before rewriting occurs. It builds a mapping of AST nodes to inferred type objects,
allowing the rewriter to make decisions based on the semantic type of a variable
(e.g., "is this a Tensor?") rather than just its lexical name.

The `SymbolTableAnalyzer` visitor populates a `SymbolTable` by tracking:
1.  **Imports**: Mapping module aliases to `ModuleType`.
2.  **Assignments**: Propagating types from RHS to LHS.
3.  **Scopes**: Handling nested function/class definitions.
4.  **Control Flow**: Handling type ambiguity in branches (Phi nodes) via Union types.
"""

import dataclasses
import typing

import libcst as cst

from ml_switcheroo.analysis.symbol_types import (
  FunctionSymbolType,
  ModuleSymbolType,
  Scope,
  SymbolType,
  TensorSymbolType,
  resolve_tensor_framework,
  union_symbol_types,
)
from ml_switcheroo.core.scanners import get_full_name
from ml_switcheroo.enums import SemanticTier
from ml_switcheroo.exceptions import CSTValidationError

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


class SymbolTable:
  """Container for static analysis results that maps CST nodes to inferred symbol types."""

  def __init__(self) -> None:
    """Initialize an empty symbol table mapping."""
    self._node_types: dict[cst.CSTNode, SymbolType] = {}

  def record_type(self, node: cst.CSTNode, sym_type: SymbolType) -> None:
    """Associate a libcst CSTNode with its inferred SymbolType.

    Args:
        node: The CST node for which to record type information.
        sym_type: The determined type of the given AST node.

    """
    self._node_types[node] = sym_type

  def get_type(self, node: cst.CSTNode) -> SymbolType | None:
    """Retrieve the inferred SymbolType for a specific CSTNode.

    Args:
        node: The CST node whose type needs to be looked up.

    Returns:
        The stored SymbolType if found, or None if no type has been recorded for the node.
    """
    return self._node_types.get(node)


class SymbolTableAnalyzer(cst.CSTVisitor):
  """Static analysis pass that populates a SymbolTable by traversing a libcst AST.

  This analyzer uses a bottom-up, post-order traversal to propagate types and
  track module imports, variable assignments, scoped entities, and control flow branching.
  """

  def __init__(self, semantics: "SemanticsManager"):
    """Initialize the symbol table analyzer with a semantics manager and root scope.

    Args:
        semantics: Reference to semantic knowledge base for type inference rules.

    """
    self.semantics = semantics
    self.table = SymbolTable()
    self.root_scope = Scope(name="global")
    self.current_scope = self.root_scope

  # --- Scoping ---

  def visit_ClassDef(self, node: cst.ClassDef) -> None:
    """Enter class scope, creating and pushing a new nested scope.

    Args:
        node: The ClassDef CST node representing the class definition.

    """
    self.current_scope = Scope(parent=self.current_scope, name=f"class_{node.name.value}")

  def leave_ClassDef(self, node: cst.ClassDef) -> None:
    """Exit the class scope, restoring the parent scope.

    Args:
        node: The ClassDef CST node representing the class definition.

    Raises:
        CSTValidationError: If the active class scope has no parent scope.
    """
    if self.current_scope.parent is None:
      raise CSTValidationError("Cannot exit ClassDef scope: already at root scope.")
    self.current_scope = self.current_scope.parent

  def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Enter a function scope, creating and pushing a new nested scope.

    Args:
        node: The FunctionDef CST node representing the function definition.

    """
    self.current_scope = Scope(parent=self.current_scope, name=f"func_{node.name.value}")

  def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Exit the function scope, restoring the parent scope and recording ``FunctionSymbolType``.

    Args:
        node: The FunctionDef CST node representing the function definition.

    Raises:
        CSTValidationError: If the active function scope has no parent scope.
    """
    if self.current_scope.parent is None:
      raise CSTValidationError("Cannot exit FunctionDef scope: already at root scope.")
    self.current_scope = self.current_scope.parent
    prefix = self.current_scope.name
    qual_name = f"{prefix.removeprefix('class_')}.{node.name.value}" if prefix.startswith("class_") else node.name.value
    self.table.record_type(node, FunctionSymbolType(qualified_name=qual_name))

  # --- Control Flow Support ---

  def visit_If(self, node: cst.If) -> bool:
    """Handle branching logic for an If node.

    This method takes snapshots of the active symbol table state prior to visiting the
    then and else branches, traverses both branches manually, and merges the resulting symbol
    mappings into the current scope via Union types.

    Args:
        node: The If CST node representing the conditional statement.

    Returns:
        False to indicate that manual AST traversal has been performed and the default
        visitor traversal should be bypassed for this node.
    """
    # 1. Visit Test
    node.test.visit(self)

    # 2. Snapshot
    start_state = self.current_scope.snapshot()

    # 3. Visit Body
    node.body.visit(self)
    body_state = self.current_scope.snapshot()

    # 4. Restore for Else
    self.current_scope.symbols = start_state.copy()

    # 5. Visit Else
    # Note: orelse can contain an 'if' (elif) or 'else' block
    if node.orelse:
      node.orelse.visit(self)

    else_state = self.current_scope.snapshot()

    # 6. Merge
    self.current_scope.symbols = self._merge_states(body_state, else_state)

    return False  # Manual traversal done

  def visit_For(self, node: cst.For) -> bool:
    """Handle looping logic for a For node, managing potential type ambiguity.

    Since loops can execute zero or many times, this method merges the symbols before the loop with the
    symbols after visiting the loop's body and orelse blocks, using Union types where necessary.

    Args:
        node: The For CST node representing the loop.

    Returns:
        False to indicate that manual AST traversal has been performed and the default
        visitor traversal should be bypassed for this node.
    """
    # Visit Iterator parts
    node.iter.visit(self)
    node.target.visit(self)

    start_state = self.current_scope.snapshot()

    # Visit Body
    node.body.visit(self)

    if node.orelse:
      node.orelse.visit(self)

    end_state = self.current_scope.snapshot()

    # Merge start (0 iterations case) with end (N iterations case)
    self.current_scope.symbols = self._merge_states(start_state, end_state)
    return False

  def visit_While(self, node: cst.While) -> bool:
    """Handle loop logic for a While node, managing potential type ambiguity.

    This method merges the symbols in the scope before executing the loop with the symbols in the scope after
    traversing the loop's body and orelse blocks.

    Args:
        node: The While CST node representing the while loop.

    Returns:
        False to indicate that manual AST traversal has been performed and the default
        visitor traversal should be bypassed for this node.
    """
    node.test.visit(self)
    start_state = self.current_scope.snapshot()
    node.body.visit(self)
    if node.orelse:
      node.orelse.visit(self)
    end_state = self.current_scope.snapshot()
    self.current_scope.symbols = self._merge_states(start_state, end_state)
    return False

  def leave_IfExp(self, node: cst.IfExp) -> None:
    """Infer and records the symbol type for a ternary conditional expression (A if C else B).

    Args:
        node: The IfExp CST node representing the ternary expression.

    """
    t1 = self.table.get_type(node.body)
    t2 = self.table.get_type(node.orelse)

    if t1 and t2:
      merged = self._make_union(t1, t2)
      self.table.record_type(node, merged)
    elif t1:
      self.table.record_type(node, t1)
    elif t2:
      self.table.record_type(node, t2)

  def _merge_states(self, state_a: dict[str, SymbolType], state_b: dict[str, SymbolType]) -> dict[str, SymbolType]:
    """Merge two symbol dictionary states, generating UnionType for conflicting variables.

    When a symbol exists in both states but with different types, this method creates a UnionType
    containing both types. If a symbol is present in only one branch, we optimistically retain its type.

    Args:
        state_a: The first symbol state dictionary mapping names to SymbolType.
        state_b: The second symbol state dictionary mapping names to SymbolType.

    Returns:
        A merged symbol dictionary representing the unified state.
    """
    merged = {}
    all_keys = set(state_a.keys()) | set(state_b.keys())

    for k in all_keys:
      in_a = k in state_a
      in_b = k in state_b

      if in_a and in_b:
        val_a = state_a[k]
        val_b = state_b[k]
        if val_a == val_b:
          merged[k] = val_a
        else:
          merged[k] = self._make_union(val_a, val_b)
      elif in_a:
        merged[k] = state_a[k]
      else:
        merged[k] = state_b[k]

    return merged

  def _make_union(self, t1: SymbolType, t2: SymbolType) -> SymbolType:
    """Create a deduplicated, flattened union ``SymbolType`` from two given ``SymbolType``s.

    Args:
        t1: The first ``SymbolType``.
        t2: The second ``SymbolType``.

    Returns:
        Canonical ``SymbolType`` merged via :func:`union_symbol_types`.
    """
    return union_symbol_types((t1, t2))

  # --- Definition Tracking ---

  def leave_Import(self, node: cst.Import) -> None:
    """Track imported modules and binds their alias names to ModuleSymbolType instances in the current scope.

    Args:
        node: The Import CST node representing the import statement.

    """
    for alias in node.names:
      full_path = get_full_name(alias.name)
      bind_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "")
        if alias.asname
        else full_path.split(".")[0]
      )
      self.current_scope.set(bind_name, ModuleSymbolType(path=full_path))

  def leave_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Track relative/from imports and binds imported names in the current scope.

    Args:
        node: The ImportFrom CST node representing the from-import statement.

    """
    if not node.module:
      return
    base_mod = get_full_name(node.module)

    if isinstance(node.names, cst.ImportStar):
      return

    for alias in node.names:
      import_name = alias.name.value if isinstance(alias.name, cst.Name) else ""
      bind_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "") if alias.asname else import_name
      )
      full_path = f"{base_mod}.{import_name}"
      self.current_scope.set(bind_name, ModuleSymbolType(path=full_path))

  def leave_Assign(self, node: cst.Assign) -> None:
    """Propagate and binds the inferred type from the right-hand side of an assignment to the targets.

    Args:
        node: The Assign CST node representing the assignment statement.

    """
    rhs_type = self.table.get_type(node.value)
    if not rhs_type:
      return

    for target in node.targets:
      # Handle simple name assignment: x = ...
      if isinstance(target.target, cst.Name):
        name = target.target.value
        self.current_scope.set(name, rhs_type)
        self.table.record_type(target.target, rhs_type)
      # Handle attributes: self.x = ...
      elif isinstance(target.target, cst.Attribute):
        self.table.record_type(target.target, rhs_type)

  # --- Usage Resolution ---

  def leave_Name(self, node: cst.Name) -> None:
    """Look up a variable's type by name in the active scopes and records it on the CST node.

    Args:
        node: The Name CST node representing the variable usage.

    """
    sym_type = self.current_scope.get(node.value)
    if sym_type:
      self.table.record_type(node, sym_type)

  def leave_Attribute(self, node: cst.Attribute) -> None:
    """Resolve and records attribute types based on the receiver's inferred type.

    For module receivers, resolves sub-module or property paths.

    Args:
        node: The Attribute CST node representing the attribute access.

    """
    base_type = self.table.get_type(node.value)
    if isinstance(base_type, ModuleSymbolType):
      new_path = f"{base_type.path}.{node.attr.value}"
      self.table.record_type(node, ModuleSymbolType(path=new_path))

  def leave_Call(self, node: cst.Call) -> None:
    """Infer and records the return type of a call expression using semantics definitions.

    It handles function calls on modules/callables as well as methods invoked on tensors or unions of tensors.

    Args:
        node: The Call CST node representing the function or method call.

    """
    api_path: str | None = None

    # Case A: Called on a Module or Function (e.g. torch.randn)
    func_type = self.table.get_type(node.func)
    match func_type:
      case ModuleSymbolType(path=path):
        api_path = path
      case FunctionSymbolType(qualified_name=qualified_name):
        api_path = qualified_name
      case _:
        if isinstance(node.func, cst.Attribute):
          receiver_type = self.table.get_type(node.func.value)
          if receiver_type is not None:
            fw = resolve_tensor_framework(receiver_type)
            if fw is not None:
              method = node.func.attr.value
              api_path = f"{fw}.Tensor.{method}"

    if api_path:
      definition = self.semantics.get_definition(api_path)

      # Fallback: Loose lookup if strict match fails but matches naming convention
      if not definition and "Tensor" in api_path:
        leaf_method = api_path.split(".")[-1]
        definition = self.semantics.get_definition(leaf_method)

      if definition:
        op_id, details = definition
        ret_type = details.get("return_type", "Any")

        key_origins = self.semantics._key_origins or {}
        tier: SemanticTier | str = key_origins.get(op_id, "")
        tier_val = tier.value if isinstance(tier, SemanticTier) else str(tier).lower()

        tensor_tiers = {
          SemanticTier.ARRAY_API.value,
          SemanticTier.NEURAL.value,
          SemanticTier.NEURAL_OPS.value,
        }
        if ret_type in ["Tensor", "Array"] or tier_val in tensor_tiers:
          fw_hint = api_path.split(".")[0]
          self.table.record_type(node, TensorSymbolType(framework=fw_hint))


@dataclasses.dataclass(frozen=True, slots=True)
class FrozenSymbolTable:
  """Immutable snapshot of CST-node-to-`SymbolType` bindings produced by `analyze_symbol_table`.

  Attributes:
      bindings: Immutable tuple of `(cst_node, symbol_type)` bindings.
  """

  bindings: tuple[tuple[cst.CSTNode, SymbolType], ...] = ()

  def get_type(self, node: cst.CSTNode) -> SymbolType | None:
    """Look up the `SymbolType` recorded for `node` by object identity or structural equality.

    Args:
        node: Target LibCST node.

    Returns:
        Inferred `SymbolType` if present, else `None`.
    """
    for bound_node, sym_type in self.bindings:
      if bound_node is node or bound_node.deep_equals(node):
        return sym_type
    return None


def analyze_symbol_table(
  module: cst.Module,
  semantics: "SemanticsManager",
) -> FrozenSymbolTable:
  """Pure functional symbol table inference returning a frozen `FrozenSymbolTable`.

  Args:
      module: Parsed LibCST `Module` to analyze.
      semantics: `SemanticsManager` catalog for API return-type inference.

  Returns:
      Immutable `FrozenSymbolTable`.
  """
  analyzer = SymbolTableAnalyzer(semantics)
  module.visit(analyzer)
  return FrozenSymbolTable(bindings=tuple(analyzer.table._node_types.items()))
