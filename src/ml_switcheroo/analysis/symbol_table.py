"""Symbol Table and Type Inference Analysis via `SYMBOL_TYPE_BOUNDED_LATTICE` and `Monoid` Witnesses.

Infers variable, module, callable, and tensor `SymbolType` lattice elements across
lexical scopes and control-flow joins (`if`/`else`, `for`, `while`, ternary `IfExp`)
using `SYMBOL_ENV_MONOID` (`dict_monoid(Semigroup(SYMBOL_TYPE_BOUNDED_LATTICE.join))`)
and pure `Result[SwitcherooDomainError, FrozenSymbolTable]` outcomes.
"""

from __future__ import annotations

import dataclasses
import typing

import libcst as cst
from ml_switcheroo_ir import Err, Monoid, Ok, Result, Semigroup
from ml_switcheroo_ir.typeclasses import dict_monoid
from typing_extensions import override

from ml_switcheroo.analysis.symbol_types import (
  SYMBOL_TYPE_BOUNDED_LATTICE,
  FunctionSymbolType,
  ModuleSymbolType,
  Scope,
  SymbolType,
  TensorSymbolType,
  make_function_symbol_type,
  make_module_symbol_type,
  make_tensor_symbol_type,
  resolve_tensor_framework,
  union_symbol_types,
)
from ml_switcheroo.core.scanners import get_full_name
from ml_switcheroo.enums import SemanticTier
from ml_switcheroo.errors import CstSyntaxFault, SwitcherooDomainError
from ml_switcheroo.exceptions import raise_switcheroo_boundary

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager

SYMBOL_ENV_MONOID: Monoid[dict[str, SymbolType]] = dict_monoid(Semigroup(combine=SYMBOL_TYPE_BOUNDED_LATTICE.join))


class SymbolTable:
  """Container mapping CST nodes to inferred `SymbolType` lattice elements."""

  def __init__(self) -> None:
    """Initialize an empty symbol table mapping."""
    self._node_types: dict[cst.CSTNode, SymbolType] = {}
    self._name_types: dict[str, SymbolType] = {}

  def record_type(self, node: cst.CSTNode, sym_type: SymbolType) -> None:
    """Associate `node` with its inferred `sym_type`.

    Args:
        node: CST node for which to record type information.
        sym_type: Inferred `SymbolType` element.
    """
    self._node_types[node] = sym_type
    if isinstance(node, cst.Name):
      self._name_types[node.value] = sym_type

  def get_type(self, node: cst.CSTNode) -> SymbolType | None:
    """Retrieve the inferred `SymbolType` for `node`.

    Falls back to identifier lookup when an earlier CST pass cloned a `cst.Name` node.

    Args:
        node: CST node whose type is queried.

    Returns:
        Stored `SymbolType` if recorded, else `None`.
    """
    direct = self._node_types.get(node)
    if direct is not None:
      return direct
    if isinstance(node, cst.Name):
      return self._name_types.get(node.value)
    return None


class SymbolTableAnalyzer(cst.CSTVisitor):
  """Static CST analyzer populating a `SymbolTable` via `SYMBOL_ENV_MONOID` dataflow joins.

  Attributes:
      semantics: Semantic knowledge base for API return-type inference.
      table: Populated `SymbolTable` instance.
      root_scope: Global root `Scope`.
      current_scope: Active lexical `Scope`.
  """

  semantics: SemanticsManager
  table: SymbolTable
  root_scope: Scope
  current_scope: Scope

  def __init__(self, semantics: SemanticsManager, *, raise_on_fault: bool = True) -> None:
    """Initialize the symbol table analyzer with `semantics` and root scope.

    Args:
        semantics: Semantic knowledge base for type inference rules.
        raise_on_fault: Whether scope-unbalance faults raise immediately via boundary projection.
    """
    self.semantics = semantics
    self.table = SymbolTable()
    self.root_scope = Scope(name="global")
    self.current_scope = self.root_scope
    self._fault: SwitcherooDomainError | None = None
    self._raise_on_fault: bool = raise_on_fault

  @override
  def visit_ClassDef(self, node: cst.ClassDef) -> None:
    """Enter class scope by pushing a nested `Scope`.

    Args:
        node: `ClassDef` CST node.
    """
    self.current_scope = Scope(parent=self.current_scope, name=f"class_{node.name.value}")

  @override
  def leave_ClassDef(self, node: cst.ClassDef) -> None:
    """Exit class scope restoring parent scope (projecting fault at boundary if unbalanced).

    Args:
        node: `ClassDef` CST node.
    """
    if self.current_scope.parent is None:
      fault = CstSyntaxFault(
        source_path=None,
        line=None,
        column=None,
        detail="Cannot exit ClassDef scope: already at root scope.",
      )
      self._fault = fault
      if self._raise_on_fault:
        raise_switcheroo_boundary(Err(fault))
      return
    self.current_scope = self.current_scope.parent

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Enter function scope by pushing a nested `Scope` and seeding annotated tensor parameters.

    Args:
        node: `FunctionDef` CST node.
    """
    self.current_scope = Scope(parent=self.current_scope, name=f"func_{node.name.value}")
    for param in node.params.params:
      if param.annotation is not None and isinstance(param.name, cst.Name):
        ann_name = get_full_name(param.annotation.annotation)
        if ann_name.endswith((".Tensor", ".Array", ".ndarray")):
          root = ann_name.split(".")[0]
          mod_sym = self.current_scope.get(root)
          fw = mod_sym.path.split(".")[0] if isinstance(mod_sym, ModuleSymbolType) else root
          tensor_sym = make_tensor_symbol_type(fw)
          self.current_scope.set(param.name.value, tensor_sym)
          self.table.record_type(param.name, tensor_sym)

  @override
  def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Exit function scope and record `FunctionSymbolType` with validated `ApiPath`.

    Args:
        node: `FunctionDef` CST node.
    """
    if self.current_scope.parent is None:
      fault = CstSyntaxFault(
        source_path=None,
        line=None,
        column=None,
        detail="Cannot exit FunctionDef scope: already at root scope.",
      )
      self._fault = fault
      if self._raise_on_fault:
        raise_switcheroo_boundary(Err(fault))
      return
    self.current_scope = self.current_scope.parent
    prefix = self.current_scope.name
    qual_name = f"{prefix.removeprefix('class_')}.{node.name.value}" if prefix.startswith("class_") else node.name.value
    self.table.record_type(node, make_function_symbol_type(qual_name))

  @override
  def visit_If(self, node: cst.If) -> bool:
    """Snapshot scope across `if`/`else` branches and join states via `SYMBOL_ENV_MONOID`.

    Args:
        node: `If` CST node.

    Returns:
        `False` because manual traversal of `test`, `body`, and `orelse` is performed.
    """
    node.test.visit(self)
    start_state = self.current_scope.snapshot()

    node.body.visit(self)
    body_state = self.current_scope.snapshot()

    self.current_scope.symbols = start_state.copy()
    if node.orelse:
      node.orelse.visit(self)
    else_state = self.current_scope.snapshot()

    self.current_scope.symbols = self._merge_states(body_state, else_state)
    return False

  @override
  def visit_For(self, node: cst.For) -> bool:
    """Join pre-loop and post-loop environments via `SYMBOL_ENV_MONOID`.

    Args:
        node: `For` CST node.

    Returns:
        `False` because manual traversal is performed.
    """
    node.iter.visit(self)
    node.target.visit(self)
    start_state = self.current_scope.snapshot()
    node.body.visit(self)
    if node.orelse:
      node.orelse.visit(self)
    end_state = self.current_scope.snapshot()
    self.current_scope.symbols = self._merge_states(start_state, end_state)
    return False

  @override
  def visit_While(self, node: cst.While) -> bool:
    """Join pre-while and post-while environments via `SYMBOL_ENV_MONOID`.

    Args:
        node: `While` CST node.

    Returns:
        `False` because manual traversal is performed.
    """
    node.test.visit(self)
    start_state = self.current_scope.snapshot()
    node.body.visit(self)
    if node.orelse:
      node.orelse.visit(self)
    end_state = self.current_scope.snapshot()
    self.current_scope.symbols = self._merge_states(start_state, end_state)
    return False

  @override
  def leave_IfExp(self, node: cst.IfExp) -> None:
    """Infer ternary `IfExp` symbol type via `SYMBOL_TYPE_BOUNDED_LATTICE.join`.

    Args:
        node: `IfExp` CST node.
    """
    t1 = self.table.get_type(node.body)
    t2 = self.table.get_type(node.orelse)
    if t1 and t2:
      self.table.record_type(node, self._make_union(t1, t2))
    elif t1:
      self.table.record_type(node, t1)
    elif t2:
      self.table.record_type(node, t2)

  def _merge_states(
    self,
    state_a: dict[str, SymbolType],
    state_b: dict[str, SymbolType],
  ) -> dict[str, SymbolType]:
    """Combine two symbol environments via `SYMBOL_ENV_MONOID`.

    Args:
        state_a: First symbol state dictionary.
        state_b: Second symbol state dictionary.

    Returns:
        Unified symbol state dictionary joining shared keys via `SYMBOL_TYPE_BOUNDED_LATTICE.join`.
    """
    return SYMBOL_ENV_MONOID.combine(state_a, state_b)

  def _make_union(self, t1: SymbolType, t2: SymbolType) -> SymbolType:
    """Join two `SymbolType` elements via `SYMBOL_TYPE_BOUNDED_LATTICE.join`.

    Args:
        t1: First `SymbolType`.
        t2: Second `SymbolType`.

    Returns:
        Canonical joined `SymbolType`.
    """
    return union_symbol_types((t1, t2))

  @override
  def leave_Import(self, node: cst.Import) -> None:
    """Bind imported modules to validated `ModuleSymbolType` instances in `self.current_scope`.

    Args:
        node: `Import` CST node.
    """
    for alias in node.names:
      full_path = get_full_name(alias.name)
      bind_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "")
        if alias.asname
        else full_path.split(".")[0]
      )
      self.current_scope.set(bind_name, make_module_symbol_type(full_path))

  @override
  def leave_ImportFrom(self, node: cst.ImportFrom) -> None:
    """Bind `from x import y` names to validated `ModuleSymbolType` instances.

    Args:
        node: `ImportFrom` CST node.
    """
    if not node.module or isinstance(node.names, cst.ImportStar):
      return
    base_mod = get_full_name(node.module)
    for alias in node.names:
      import_name = alias.name.value if isinstance(alias.name, cst.Name) else ""
      bind_name = (
        (alias.asname.name.value if isinstance(alias.asname.name, cst.Name) else "") if alias.asname else import_name
      )
      self.current_scope.set(bind_name, make_module_symbol_type(f"{base_mod}.{import_name}"))

  @override
  def leave_Assign(self, node: cst.Assign) -> None:
    """Propagate inferred RHS `SymbolType` onto assignment targets.

    Args:
        node: `Assign` CST node.
    """
    rhs_type = self.table.get_type(node.value)
    if not rhs_type:
      return

    for target in node.targets:
      if isinstance(target.target, cst.Name):
        name = target.target.value
        self.current_scope.set(name, rhs_type)
        self.table.record_type(target.target, rhs_type)
      elif isinstance(target.target, cst.Attribute):
        self.table.record_type(target.target, rhs_type)

  @override
  def leave_Name(self, node: cst.Name) -> None:
    """Record lexical `SymbolType` of `node.value` when bound in `self.current_scope`.

    Args:
        node: `Name` CST node.
    """
    sym_type = self.current_scope.get(node.value)
    if sym_type:
      self.table.record_type(node, sym_type)

  @override
  def leave_Attribute(self, node: cst.Attribute) -> None:
    """Resolve nested module attribute paths onto `ModuleSymbolType`.

    Args:
        node: `Attribute` CST node.
    """
    base_type = self.table.get_type(node.value)
    if isinstance(base_type, ModuleSymbolType):
      self.table.record_type(node, make_module_symbol_type(f"{base_type.path}.{node.attr.value}"))

  @override
  def leave_BinaryOperation(self, node: cst.BinaryOperation) -> None:
    """Propagate tensor `SymbolType` across binary arithmetic expressions.

    Args:
        node: `BinaryOperation` CST node.
    """
    lhs = self.table.get_type(node.left)
    rhs = self.table.get_type(node.right)
    for cand in (lhs, rhs):
      if cand is not None and resolve_tensor_framework(cand) is not None:
        self.table.record_type(node, cand)
        return

  @override
  def leave_Call(self, node: cst.Call) -> None:
    """Infer and record `TensorSymbolType` on `node` from `self.semantics` return-type/tier metadata.

    Args:
        node: `Call` CST node.
    """
    api_path: str | None = None
    func_type = self.table.get_type(node.func)
    match func_type:
      case ModuleSymbolType(path=path):
        api_path = str(path)
      case FunctionSymbolType(qualified_name=qualified_name):
        api_path = str(qualified_name)
      case _:
        if isinstance(node.func, cst.Attribute):
          receiver_type = self.table.get_type(node.func.value)
          if receiver_type is not None:
            fw = resolve_tensor_framework(receiver_type)
            if fw is not None:
              api_path = f"{fw}.Tensor.{node.func.attr.value}"

    if api_path:
      definition = self.semantics.get_definition(api_path)
      if not definition and "Tensor" in api_path:
        definition = self.semantics.get_definition(api_path.split(".")[-1])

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
        if ret_type in ("Tensor", "Array") or tier_val in tensor_tiers:
          fw_hint = api_path.split(".")[0]
          self.table.record_type(node, make_tensor_symbol_type(fw_hint))
          return
      if ".optim." in api_path:
        fw_hint = api_path.split(".")[0]
        self.table.record_type(node, make_module_symbol_type(f"{fw_hint}.optim.Optimizer"))
        return
    _ = TensorSymbolType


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


def analyze_symbol_table_result(
  module: cst.Module,
  semantics: SemanticsManager,
) -> Result[SwitcherooDomainError, FrozenSymbolTable]:
  """Pure symbol table inference returning `Result[SwitcherooDomainError, FrozenSymbolTable]`.

  Args:
      module: Parsed LibCST `Module` to analyze.
      semantics: `SemanticsManager` catalog for API return-type inference.

  Returns:
      `Ok(FrozenSymbolTable)` or `Err(SwitcherooDomainError)`.
  """
  analyzer = SymbolTableAnalyzer(semantics, raise_on_fault=False)
  module.visit(analyzer)
  if analyzer._fault is not None:
    return Err(analyzer._fault)
  return Ok(FrozenSymbolTable(bindings=tuple(analyzer.table._node_types.items())))


def analyze_symbol_table(
  module: cst.Module,
  semantics: SemanticsManager,
) -> FrozenSymbolTable:
  """Symbol table inference returning a frozen `FrozenSymbolTable` (projecting faults at boundary).

  Args:
      module: Parsed LibCST `Module` to analyze.
      semantics: `SemanticsManager` catalog for API return-type inference.

  Returns:
      Immutable `FrozenSymbolTable`.
  """
  return raise_switcheroo_boundary(analyze_symbol_table_result(module, semantics))


__all__ = [
  "SYMBOL_ENV_MONOID",
  "FrozenSymbolTable",
  "SymbolTable",
  "SymbolTableAnalyzer",
  "analyze_symbol_table",
  "analyze_symbol_table_result",
]
