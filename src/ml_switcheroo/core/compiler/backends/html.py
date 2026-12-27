"""HTML Visualizer Backend.

This module provides the `HtmlBackend` for rendering a `LogicalGraph` into a static
HTML/CSS Grid representation. It generates visual block diagrams of the model's
architecture.

Note: This compiler target generates static diagrams. It is completely independent
of the 'Time-Travel' WASM interactive demo, which is a separate Sphinx documentation
extension (`ml_switcheroo.sphinx_ext`) and not an artifact produced by this backend.
"""

import typing

from typing_extensions import override

from ml_switcheroo.core.compiler.backend import CompilerBackend
from ml_switcheroo.core.compiler.backends.python_strategies.init import _INTERNAL_TRIVIA_KEYS
from ml_switcheroo.core.compiler.ir import (
  AcyclicSortedPhase,
  LogicalEdge,
  LogicalGraph,
  LogicalNode,
  ProvenGraph,
  topological_sort,
)
from ml_switcheroo.core.html.nodes import GridBox as GridBox
from ml_switcheroo.core.html.nodes import HtmlDocument as HtmlDocument
from ml_switcheroo.core.html.nodes import SvgArrow as SvgArrow

if typing.TYPE_CHECKING:
  from ml_switcheroo.semantics.manager import SemanticsManager


class HtmlBackend(CompilerBackend):
  """Orchestrate the conversion of Logical Graphs to the HTML visual DSL.

  Attributes:
      ALLOW_CYCLE_FALLBACK: Permits cycle-resilient layout ordering on visual diagrams.
  """

  ALLOW_CYCLE_FALLBACK: bool = True

  # Layout Constants
  ROW_HEIGHT = 80
  GAP_HEIGHT = 0

  def __init__(self, semantics: "SemanticsManager | None" = None) -> None:
    """Initialize the HTML backend.

    Args:
        semantics: Unused semantics manager (for protocol compatibility).

    """
    super().__init__(semantics=semantics)

  @override
  def compile_proven(self, proven: ProvenGraph[AcyclicSortedPhase]) -> str:
    """Compile a ``ProvenGraph[AcyclicSortedPhase]`` into an HTML string document.

    Args:
        proven: Phantom-typed acyclic graph proof witness.

    Returns:
        HTML string.
    """
    graph = proven.graph
    children = self._layout_nodes(proven.ordered_nodes, edges=graph.edges)
    model_name = graph.name if graph.name and graph.name != "GeneratedNet" else "ConvNet"
    doc = HtmlDocument(model_name=model_name, children=children)
    return doc.to_html()

  def _format_args(self, metadata: dict[str, str]) -> str:
    """Format metadata dict into string.

    Args:
        metadata: Node metadata arguments.

    Returns:
        Formatted argument string.
    """
    parts = []
    for k, v in metadata.items():
      if k in _INTERNAL_TRIVIA_KEYS:
        continue
      if k.startswith("arg_"):
        parts.append(str(v))
      else:
        parts.append(f"{k}={v}")
    return ", ".join(parts)

  def _is_stateful(self, node: LogicalNode) -> bool:
    """Check if a node is stateful/parametric.

    Args:
        node: The node to check.

    Returns:
        True if the node is stateful, False otherwise.
    """
    node_op_type: str = node.op_type
    if node_op_type in ["Input", "Output"]:
      return False
    if node.id.startswith("func_"):
      return False
    if node_op_type.startswith("func_"):
      return False
    # Heuristic: Upper case kinds are layers/stateful
    return node_op_type[0].isupper()

  def _clean_kind(self, kind: str) -> str:
    """Clean operation kind string.

    Args:
        kind: The original operation kind.

    Returns:
        The cleaned operation kind string.
    """
    if kind.startswith("func_"):
      kind = kind[5:]
    if "." in kind:
      kind = kind.split(".")[-1]
    return kind.capitalize()

  def _create_arrow(self, start_row: int, end_row: int, arrow_type: str = "seq") -> SvgArrow:
    """Create for SvgArrows based on row distance.

    Args:
        start_row: The starting row index.
        end_row: The ending row index.
        arrow_type: Type of arrow to create ('def', 'data', 'seq').

    Returns:
        A generated SvgArrow.
    """
    if arrow_type == "def":
      # Red -> Blue (Right and Down)
      return SvgArrow(
        x1=0,
        y1=0,
        x2=60,
        y2=80,
        style_class="s-red",
        marker_end="url(#mr)",
        parent_style="left:100%; top:60px;",
      )

    if arrow_type == "data":
      # Blue -> Green (Straight Right)
      return SvgArrow(
        x1=0,
        y1=0,
        x2=60,
        y2=0,
        style_class="s-green",
        marker_end="url(#mg)",
        parent_style="left:100%; top:40px;",
      )

    if arrow_type == "seq":
      # Blue -> Blue (Down)
      row_delta = end_row - start_row
      # Formula: 50 + (delta-1)*(box+gap) = 50 + (d-1)*120
      # Assuming row height + gap ~ 120 pixels? Based on ROW_HEIGHT=80.
      # Using derived constant from visual testing.
      y_len = 50 + (row_delta - 1) * 120

      return SvgArrow(
        x1=0,
        y1=0,
        x2=0,
        y2=y_len,
        style_class="s-blue",
        marker_end="url(#mb)",
        parent_style="top:80px; left:50%;",
      )

    return SvgArrow(x1=0, y1=0, x2=0, y2=0)

  def _layout_graph(self, graph: LogicalGraph) -> list[GridBox]:
    """Calculate grid positions for nodes in ``graph``.

    Args:
        graph: The logical graph.

    Returns:
        A list of GridBox elements representing the layout.
    """
    return self._layout_nodes(topological_sort(graph), edges=graph.edges)

  def _layout_nodes(
    self,
    ordered: typing.Sequence[LogicalNode],
    edges: typing.Sequence[LogicalEdge] = (),
  ) -> list[GridBox]:
    """Calculate grid positions for topologically ordered ``LogicalNode`` entries.

    Args:
        ordered: Topologically ordered sequence of ``LogicalNode`` items.
        edges: Graph edges used to display multi-input DAG dependencies.

    Returns:
        A list of GridBox elements representing the layout.
    """
    boxes = []
    current_row = 2  # Row 1 is Headers
    last_blue_row = -1  # Track last operation box

    flow_nodes = [n for n in ordered if n.op_type not in ("Input", "Output")]

    if not flow_nodes:
      # Render empty? Or input only?
      return []

    incoming_by_target: dict[str, list[tuple[int, int, str]]] = {}
    for edge_idx, edge in enumerate(edges):
      incoming_by_target.setdefault(edge.target, []).append((edge.target_idx, edge_idx, edge.source))

    current_z = 1000

    for i, node in enumerate(flow_nodes):
      is_stateful = self._is_stateful(node)
      op_row = current_row
      node_op_type: str = str(node.op_type)
      node_attrs = {str(k): str(v) for k, v in node.attributes.items()}
      ordered_srcs = [src for _, _, src in sorted(incoming_by_target.get(node.id, []))]

      if is_stateful:
        # 1. Attribute Box (Red)
        disp_kind = self._clean_kind(node_op_type)
        mem_box = GridBox(
          row=current_row,
          col=1,
          css_class="box r",
          header_text=f"{node.id}: {disp_kind}",
          code_text=self._format_args(node_attrs),
          z_index=current_z,
        )
        current_z -= 1
        mem_box.arrows.append(self._create_arrow(0, 0, "def"))
        boxes.append(mem_box)
        op_row = current_row + 1

      # 2. Operation Box (Blue)
      multi_in_prefix = ", ".join(ordered_srcs) if len(ordered_srcs) > 1 else ""
      if is_stateful:
        op_label = f"Call ({node.id})"
        op_args = f"args: {multi_in_prefix}" if multi_in_prefix else "args: x"
      else:
        op_label = self._clean_kind(node_op_type)
        fmt_args = self._format_args(node_attrs)
        combined = ", ".join(part for part in (multi_in_prefix, fmt_args) if part)
        op_args = f"args: {combined}" if combined else "args: x"

      op_box = GridBox(
        row=op_row,
        col=2,
        css_class="box b",
        header_text=op_label,
        code_text=op_args,
        z_index=current_z,
      )
      current_z -= 1

      # Sequential Arrow (Blue)
      if i == 0:
        op_box.arrows.append(
          SvgArrow(
            x1=0,
            y1=0,
            x2=0,
            y2=50,
            style_class="s-blue",
            marker_end="url(#mb)",
            parent_style="top:-52px; left:50%;",
          )
        )
      else:
        arrow = self._create_arrow(last_blue_row, op_row, "seq")
        for b in boxes:
          if b.row == last_blue_row and "box b" in b.css_class:
            b.arrows.append(arrow)
            break

      op_box.arrows.append(self._create_arrow(0, 0, "data"))
      boxes.append(op_box)
      last_blue_row = op_row

      # 3. Data Box (Green)
      shape_text = (
        f"[{', '.join(str(d) for d in node.shape_metadata)}]"
        if isinstance(node.shape_metadata, tuple) and node.shape_metadata
        else "[_]"
      )
      data_box = GridBox(
        row=op_row,
        col=3,
        css_class="box g",
        header_text=f"out_{node.id}",
        body_text=shape_text,
        z_index=current_z,
      )
      current_z -= 1
      boxes.append(data_box)

      step = 2 if is_stateful else 1
      current_row += step

    # 4. Return Bubble
    return_row = current_row
    arrow = self._create_arrow(last_blue_row, return_row, "seq")

    for b in boxes:
      if b.row == last_blue_row and "box b" in b.css_class:
        b.arrows.append(arrow)
        break

    return_circle = GridBox(
      row=return_row,
      col=2,
      css_class="circ",
      header_text="Return",
      z_index=current_z,
    )
    boxes.append(return_circle)

    return boxes
