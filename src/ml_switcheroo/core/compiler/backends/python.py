"""Python code synthesis backend for compiling LogicalGraph IR into Python CST modules."""

import typing

import libcst as cst
from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend, coerce_to_acyclic_proven
from ml_switcheroo.core.compiler.backends.python_strategies.forward import build_forward
from ml_switcheroo.core.compiler.backends.python_strategies.imports import generate_imports
from ml_switcheroo.core.compiler.backends.python_strategies.init import _resolve_traits, build_init
from ml_switcheroo.core.compiler.ir import AcyclicSortedPhase, LogicalGraph, LogicalNode, ProvenGraph
from ml_switcheroo.core.escape_hatch import EscapeHatch
from ml_switcheroo.frameworks.base import get_adapter
from ml_switcheroo.semantics.schema import StructuralTraits

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


class ClassBodyReplacer(cst.CSTTransformer):
  """Transformer to swap __init__ and forward methods in a target class."""

  def __init__(
    self,
    target_class: str,
    new_init: cst.FunctionDef,
    new_forward: cst.FunctionDef,
  ) -> None:
    """Initialize ClassBodyReplacer.

    Args:
        target_class: The name of the class to replace.
        new_init: The AST node for the new __init__ method.
        new_forward: The AST node for the new forward method.
    """
    self.target_class = target_class
    self.new_init = new_init
    self.new_forward = new_forward
    self.found = False

  @override
  def leave_ClassDef(self, original_node: cst.ClassDef, updated_node: cst.ClassDef) -> cst.ClassDef:
    """Process and modify a class definition.

    Args:
        original_node: The original CST ClassDef node.
        updated_node: The updated CST ClassDef node.

    Returns:
        The modified CST ClassDef node.
    """
    if original_node.name.value == self.target_class:
      self.found = True

      # Handle one-line classes "class A: pass" which LibCST parses as SimpleStatementSuite
      current_body = updated_node.body
      stmts_list: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = []

      if isinstance(current_body, cst.SimpleStatementSuite):
        # Convert inline body to block statements
        # Inline bodies contain SmallStatements (e.g. Pass, Expr).
        # We wrap them in SimpleStatementLine logic.
        stmts_list.extend(cst.SimpleStatementLine(body=[small_stmt]) for small_stmt in current_body.body)
      else:
        stmts_list = [s for s in current_body.body if isinstance(s, (cst.SimpleStatementLine, cst.BaseCompoundStatement))]

      new_body_stmts: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = []
      replacements = {
        "__init__": self.new_init,
        "forward": self.new_forward,
        "call": self.new_forward,
        "__call__": self.new_forward,
      }
      injected = set()

      # Filter out old methods and replace
      for stmt in stmts_list:
        if isinstance(stmt, cst.FunctionDef):
          fname = stmt.name.value
          if fname in replacements:
            # Only inject replacement once per function key
            if fname not in injected:
              new_body_stmts.append(replacements[fname])
              injected.add(fname)
            # Skip original dict items
          else:
            new_body_stmts.append(stmt)
        else:
          new_body_stmts.append(stmt)

      # Inject missing required methods
      if "__init__" not in injected:
        new_body_stmts.insert(0, self.new_init)

      inference_hit = any(x in injected for x in ["forward", "call", "__call__"])
      if not inference_hit:
        new_body_stmts.append(self.new_forward)

      # Ensure we return an IndentedBlock even if source was SimpleStatementSuite
      new_block = cst.IndentedBlock(body=new_body_stmts)
      return updated_node.with_changes(body=new_block)

    return updated_node


class PythonBackend(CompilerBackend):
  """Synthesize a Python CST Module from a LogicalGraph.

  Attributes:
      ALLOW_CYCLE_FALLBACK: Permits weight-tied stateful layer reuse via legacy ``compile``.
  """

  ALLOW_CYCLE_FALLBACK: bool = True

  def __init__(self, framework: str = "", semantics: "SemanticsManager | None" = None) -> None:
    """Initialize PythonBackend with target framework and semantics manager.

    Args:
        framework: Target framework identifier (defaults to primary registered framework).
        semantics: Optional SemanticsManager instance for resolving API variants.
    """
    from ml_switcheroo.config import default_source_framework

    resolved_fw = framework or default_source_framework()
    self.framework = resolved_fw
    self.semantics = semantics
    adapter = get_adapter(resolved_fw)
    self.traits: StructuralTraits = adapter.structural_traits if adapter else StructuralTraits()

  def _is_stateful_layer(self, node: LogicalNode) -> bool:
    """Check whether a LogicalNode represents a stateful neural layer.

    Args:
        node: The LogicalNode to inspect.

    Returns:
        True if the node is a stateful layer, False otherwise.
    """
    from ml_switcheroo.core.compiler.backends.python_strategies.init import is_stateful_layer

    return is_stateful_layer(node)

  def _generate_layer_init(self, node: LogicalNode) -> cst.SimpleStatementLine:
    """Generate the LibCST layer initialization statement for a LogicalNode.

    Args:
        node: The LogicalNode representing the layer to initialize.

    Returns:
        Generated LibCST SimpleStatementLine for initializing the layer.
    """
    from ml_switcheroo.core.compiler.backends.python_strategies.init import generate_layer_init

    return generate_layer_init(node, self.framework, self.semantics)

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` to a Python module string.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        Python source code string.
    """
    name = proven.graph.name if proven.graph.name else "SwitcherooNet"
    return self.generate_proven(proven, class_name=name)

  def generate(
    self,
    graph: LogicalGraph | ProvenGraph[AcyclicSortedPhase],
    class_name: str = "SwitcherooNet",
    original_tree: cst.Module | None = None,
  ) -> str:
    """Generate code for the given graph and class name.

    Args:
        graph: ``LogicalGraph`` or ``ProvenGraph[AcyclicSortedPhase]`` to compile.
        class_name: The name for the generated Python class.
        original_tree: An optional parsed CST tree to patch.

    Returns:
        The generated Python source code string.
    """
    proven = coerce_to_acyclic_proven(graph, allow_cycle_fallback=True)
    return self.generate_proven(proven, class_name=class_name, original_tree=original_tree)

  def generate_proven(
    self,
    proven: ProvenGraph[AcyclicSortedPhase],
    class_name: str = "SwitcherooNet",
    original_tree: cst.Module | None = None,
  ) -> str:
    """Generate Python CST code directly from a ``ProvenGraph[AcyclicSortedPhase]``.

    Args:
        proven: Phantom-typed acyclic graph proof witness.
        class_name: Name for the generated Python class.
        original_tree: Optional parsed CST tree to patch.

    Returns:
        Generated Python source code string.
    """
    ordered_nodes = list(proven.ordered_nodes)
    resolved_traits = _resolve_traits(self.framework, self.traits)
    raw_base = resolved_traits.module_base or resolved_traits.fallback_module_base
    has_stateful = any(self._is_stateful_layer(n) for n in ordered_nodes)

    if original_tree:
      init_func = build_init(ordered_nodes, self.framework, self.semantics, resolved_traits)
      forward_func = build_forward(ordered_nodes, self.framework, self.semantics, resolved_traits, self)
      replacer = ClassBodyReplacer(class_name, init_func, forward_func)
      new_tree = original_tree.visit(replacer)
      if replacer.found:
        return new_tree.code

    body: list[cst.SimpleStatementLine | cst.BaseCompoundStatement] = []
    body.extend(generate_imports(self.framework))

    if raw_base is None and not has_stateful:
      pure_forward = build_forward(
        ordered_nodes,
        self.framework,
        self.semantics,
        resolved_traits,
        self,
        stateless_function=True,
      )
      body.append(pure_forward.with_changes(leading_lines=[cst.EmptyLine(indent=False, newline=cst.Newline())]))
      return cst.Module(body=body).code

    init_func = build_init(ordered_nodes, self.framework, self.semantics, resolved_traits)
    forward_func = build_forward(ordered_nodes, self.framework, self.semantics, resolved_traits, self)

    if raw_base is None:
      class_leading = [
        cst.EmptyLine(indent=False, newline=cst.Newline()),
        cst.EmptyLine(comment=cst.Comment(EscapeHatch.START_MARKER), newline=cst.Newline()),
        cst.EmptyLine(
          comment=cst.Comment(
            f"# Reason: Target framework '{self.framework}' has no stateful Module base class for '{class_name}'."
          ),
          newline=cst.Newline(),
        ),
        cst.EmptyLine(
          comment=cst.Comment(
            f"# Hint: Refactor stateful attributes into explicit '{self.framework}' parameter arrays/PyTrees."
          ),
          newline=cst.Newline(),
        ),
        cst.EmptyLine(comment=cst.Comment(EscapeHatch.END_MARKER), newline=cst.Newline()),
      ]
      class_bases: list[cst.Arg] = []
    else:
      base_class = raw_base
      short_pref_rule = resolved_traits.module_base_short_prefix
      if short_pref_rule and base_class.startswith(short_pref_rule[0]):
        base_class = short_pref_rule[1] + base_class[len(short_pref_rule[0]) :]

      override_rule = resolved_traits.model_base_override
      if override_rule and base_class in (override_rule[0], "keras.Layer"):
        base_class = override_rule[1]

      class_leading = [cst.EmptyLine(indent=False, newline=cst.Newline())]
      class_bases = [cst.Arg(value=cst.parse_expression(base_class))]

    class_def = cst.ClassDef(
      name=cst.Name(class_name),
      bases=class_bases,
      lpar=cst.MaybeSentinel.DEFAULT,
      rpar=cst.MaybeSentinel.DEFAULT,
      leading_lines=class_leading,
      body=cst.IndentedBlock(
        body=[
          init_func,
          forward_func.with_changes(leading_lines=[cst.EmptyLine(indent=False, newline=cst.Newline())]),
        ]
      ),
    )

    body.append(class_def)
    return cst.Module(body=body).code
