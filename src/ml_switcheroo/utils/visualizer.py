"""AST Visualization Utility.

This module provides the `MermaidGenerator`, a LibCST visitor that traverses
an Abstract Syntax Tree and converts it into a Mermaid.js Graph diagram.
It is used to generate "Before" and "After" snapshots of the code structure
during transpilation for debugging and documentation.

The generator applies specific branding colors and handles complex node
representation (like dotted imports) robustly.
"""

import logging
import typing
import uuid

import libcst as cst
from typing_extensions import override


class MermaidGenerator(cst.CSTVisitor):
  """Generate a Mermaid Graph TD string from a CST Node tree.

  It traverses the tree and emits nodes and edges formatted with specific
  branding colors.

  Attributes:
      COLORS (typing.ClassVar[dict[str, str]]): A dictionary mapping color names to hex codes for branding.
      STYLES (str): The Mermaid style definition block applied to the graphs.
  """

  # Branding Colors (WCAG 2.1 AA >= 4.5:1 Contrast)
  COLORS: typing.ClassVar[dict[str, str]] = {
    "blue": "#1967d2",
    "green": "#188038",
    "yellow": "#f9ab00",
    "red": "#c5221f",
    "navy": "#20344b",
    "white": "#ffffff",
    "halftone_blue": "#57caff",
    "halftone_green": "#5cdb6d",
    "halftone_yellow": "#ffd427",
    "halftone_red": "#ff7daf",
  }

  # Mermaid Style Definitions
  STYLES = f"""
    %% Styles
    classDef default font-family:'Google Sans Normal',color:{COLORS["navy"]},stroke:{COLORS["navy"]};
    classDef modNode fill:{COLORS["navy"]},stroke:{COLORS["navy"]},color:{COLORS["white"]},rx:5px,font-family:'Google Sans Medium';
    classDef classNode fill:{COLORS["red"]},stroke:{COLORS["navy"]},color:{COLORS["white"]},rx:5px,font-family:'Google Sans Medium';
    classDef funcNode fill:{COLORS["blue"]},stroke:{COLORS["navy"]},color:{COLORS["white"]},rx:5px,font-family:'Google Sans Medium';
    classDef callNode fill:{COLORS["green"]},stroke:{COLORS["navy"]},stroke-width:2px,color:{COLORS["white"]},rx:5px,font-family:'Roboto Mono Normal';
    classDef stmtNode fill:{COLORS["white"]},stroke:{COLORS["navy"]},stroke-dasharray: 2 2,color:{COLORS["navy"]},font-family:'Roboto Mono Normal';
    classDef argNode fill:{COLORS["yellow"]},stroke:{COLORS["navy"]},color:{COLORS["navy"]},rx:2px,font-size:10px;
    classDef impNode fill:{COLORS["halftone_blue"]},stroke:{COLORS["navy"]},color:{COLORS["navy"]},rx:5px;
    classDef valNode fill:{COLORS["halftone_red"]},stroke:{COLORS["navy"]},color:{COLORS["navy"]},rx:5px;
    """

  def __init__(self) -> None:
    """Initialize the generator with empty buffers and default structures."""
    self.nodes: list[str] = []
    self.edges: list[str] = []
    self.stack: list[str] = []
    # Dummy module used for code generation logic
    self._renderer = cst.Module([])

  def generate(self, tree: cst.CSTNode) -> str:
    """Convert a CST Node into a Mermaid graph definition string.

    Args:
        tree (cst.CSTNode): The root node of the tree to visualize.

    Returns:
        str: A complete Mermaid.js graph definition including styles.

    """
    self.nodes = []
    self.edges = []
    self.stack = []

    # Start traversal
    tree.visit(self)

    return f"graph TD\n{self.STYLES}\n" + "\n".join(self.nodes + self.edges)

  def _add_node(self, label: str, style_class: str = "default") -> str:
    """Support to register a node in the graph and link it to its parent.

    Args:
        label (str): Text display for the node.
        style_class (str): CSS class for styling (defined in STYLES).

    Returns:
        str: The unique ID generated for this node.

    """
    node_id = f"n{uuid.uuid4().hex[:8]}"
    # Clean label for strict Mermaid compliance (escape HTML entities & quotes)
    raw_clean = label.replace('"', "'").replace("\n", " ").strip()
    if len(raw_clean) > 40:
      raw_clean = raw_clean[:37] + "..."
    clean_label = raw_clean.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    self.nodes.append(f'{node_id}["{clean_label}"]:::{style_class}')

    # Link to parent if traversing recursively
    if self.stack:
      parent = self.stack[-1]
      self.edges.append(f"{parent} --> {node_id}")

    return node_id

  def _node_to_str(self, node: cst.CSTNode) -> str:
    """Robustly extracts a string representation of a Name, Attribute, or complex expression.

    Avoids LibCST code generation for simple cases to prevent crashes on detached nodes.

    Args:
        node (cst.CSTNode): The node to stringify.

    Returns:
        str: The code string.

    """
    if isinstance(node, cst.Name):
      return node.value
    if isinstance(node, cst.Attribute):
      return f"{self._node_to_str(node.value)}.{node.attr.value}"
    if isinstance(node, cst.Integer):
      return node.value
    if isinstance(node, cst.Float):
      # Casting to str is safe
      return str(node.value)
    if isinstance(node, cst.SimpleString):
      # Strip quotes for display
      return node.value.strip("'").strip('"')

    # Fallback to code generator for complex expressions (e.g. calls, tuples)
    try:
      return self._renderer.code_for_node(node).strip()
    except (cst.CSTValidationError, ValueError, TypeError, AttributeError, RuntimeError):
      return f"<{type(node).__name__}>"

  @override
  def visit_Module(self, node: cst.Module) -> bool | None:
    """Visit Module root.

    Args:
        node (cst.Module): The module node being visited.

    Returns:
        Optional[bool]: True to visit children, False/None otherwise.
    """
    uid = self._add_node("Module", "modNode")
    self.stack.append(uid)
    return True

  @override
  def leave_Module(self, node: cst.Module) -> None:
    """Leave Module root.

    Args:
        node (cst.Module): The module node being left.
    """
    if self.stack:
      self.stack.pop()

  @override
  def visit_ClassDef(self, node: cst.ClassDef) -> bool | None:
    """Visit Class Definitions.

    Args:
        node (cst.ClassDef): The class definition node being visited.

    Returns:
        Optional[bool]: True to visit children, False/None otherwise.
    """
    uid = self._add_node(f"Class: {node.name.value}", "classNode")
    self.stack.append(uid)
    return True

  @override
  def leave_ClassDef(self, node: cst.ClassDef) -> None:
    """Leave Class Definitions.

    Args:
        node (cst.ClassDef): The class definition node being left.
    """
    if self.stack:
      self.stack.pop()

  @override
  def visit_FunctionDef(self, node: cst.FunctionDef) -> bool | None:
    """Visit Function Definitions.

    Args:
        node (cst.FunctionDef): The function definition node being visited.

    Returns:
        Optional[bool]: True to visit children, False/None otherwise.
    """
    uid = self._add_node(f"Def: {node.name.value}", "funcNode")
    self.stack.append(uid)
    return True

  @override
  def leave_FunctionDef(self, node: cst.FunctionDef) -> None:
    """Leave Function Definitions.

    Args:
        node (cst.FunctionDef): The function definition node being left.
    """
    if self.stack:
      self.stack.pop()

  @override
  def visit_Call(self, node: cst.Call) -> bool | None:
    """Visit Function Calls.

    Args:
        node (cst.Call): The function call node being visited.

    Returns:
        Optional[bool]: True to visit arguments, False/None otherwise.
    """
    # Helper to get name
    try:
      name = self._node_to_str(node.func)
      name = "Call" if "(" in name else f"Call: {name}()"
    except (cst.CSTValidationError, ValueError, TypeError, AttributeError, RuntimeError):
      name = "Call"

    uid = self._add_node(name, "callNode")
    self.stack.append(uid)
    return True  # Visit args

  @override
  def leave_Call(self, node: cst.Call) -> None:
    """Leave Function Calls.

    Args:
        node (cst.Call): The function call node being left.
    """
    if self.stack:
      self.stack.pop()

  @override
  def visit_Arg(self, node: cst.Arg) -> bool | None:
    """Visit Arguments inside a Call.

    Args:
        node (cst.Arg): The argument node being visited.

    Returns:
        Optional[bool]: True to recurse into complex value nodes, False if simple literal.
    """
    # Try to summarize arg key
    label = f"{node.keyword.value}=" if node.keyword else "arg"

    # Check for simple literals to inline them into the Arg label
    is_simple = False
    val_code = ""
    if isinstance(node.value, (cst.Name, cst.Integer, cst.Float, cst.SimpleString)):
      try:
        val_code = self._node_to_str(node.value)
        if label == "arg":
          label = val_code
        else:
          label += val_code
        is_simple = True
      except (cst.CSTValidationError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        logging.getLogger(__name__).debug("Arg visualization label fallback: %s", exc)

    # Always add node and push to stack to maintain symmetry for leave_Arg
    uid = self._add_node(label, "argNode")
    self.stack.append(uid)

    return not is_simple

  @override
  def leave_Arg(self, node: cst.Arg) -> None:
    """Leave Arguments.

    Args:
        node (cst.Arg): The argument node being left.
    """
    if self.stack:
      self.stack.pop()

  @override
  def visit_Import(self, node: cst.Import) -> bool | None:
    """Visit Import statements (collapsing them into single nodes).

    Args:
        node (cst.Import): The import statement node being visited.

    Returns:
        Optional[bool]: False to avoid recursing further.
    """
    names = [n.name.value for n in node.names if isinstance(n.name, cst.Name)]
    if not names:
      names = ["..."]
    self._add_node(f"Import {', '.join(names)}", "impNode")
    return False

  @override
  def visit_ImportFrom(self, node: cst.ImportFrom) -> bool | None:
    """Visit From-Import statements (collapsed).

    Args:
        node (cst.ImportFrom): The import-from statement node being visited.

    Returns:
        Optional[bool]: False to avoid recursing further.
    """
    mod = self._node_to_str(node.module) if node.module else "."
    names: list[str] = []
    if isinstance(node.names, cst.ImportStar):
      names.append("*")
    else:
      names.extend(str(n.name.value) for n in node.names if isinstance(n.name, cst.Name))

    display_names = ", ".join(names[:3])
    if len(names) > 3:
      display_names += "..."

    self._add_node(f"From {mod} Import {display_names}", "impNode")
    return False

  @override
  def visit_Assign(self, node: cst.Assign) -> bool | None:
    """Visit Assignment statements.

    Args:
        node (cst.Assign): The assignment statement node being visited.

    Returns:
        Optional[bool]: True to visit children.
    """
    uid = self._add_node("Assign (=)", "stmtNode")
    self.stack.append(uid)
    return True

  @override
  def leave_Assign(self, node: cst.Assign) -> None:
    """Leave Assignment statements.

    Args:
        node (cst.Assign): The assignment statement node being left.
    """
    if self.stack:
      self.stack.pop()

  @override
  def visit_SimpleString(self, node: cst.SimpleString) -> bool | None:
    """Visit Strings to allow visualizing constant values directly in the graph.

    Args:
        node (cst.SimpleString): The simple string node being visited.

    Returns:
        Optional[bool]: False as this is a leaf node and has no children to visit.
    """
    val = self._node_to_str(node)
    self._add_node(val, "valNode")
    # Leaf node - don't stack
    # wait, add_node adds edge. If we don't push stack, children of THIS node (if any) won't link.
    # Strings don't have children.
    return False
