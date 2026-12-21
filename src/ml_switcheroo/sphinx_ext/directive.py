"""Sphinx Directives for embedding the WASM Demo and Mermaid Diagrams.

Contains `SwitcherooDemo` and `MermaidDiagramDirective`, rendering interactive
transpiler controls and accessible client-side Mermaid diagram containers.
"""

import html

from docutils import nodes
from docutils.parsers.rst import Directive
from typing_extensions import override

from ml_switcheroo.sphinx_ext.registry import scan_registry
from ml_switcheroo.sphinx_ext.rendering import render_demo_html


class MermaidDiagramDirective(Directive):
  """Sphinx Directive rendering fenced ``mermaid`` diagrams into ``.switcheroo-mermaid`` blocks.

  Emits ``<div class="switcheroo-mermaid">`` rather than ``<pre class="mermaid">`` so
  ``sphinx-immaterial``'s closed-Shadow-DOM ``pre.mermaid`` hook does not race with or
  override diagram styles.

  Attributes:
      has_content: Whether the directive accepts nested diagram source lines.
  """

  has_content: bool = True

  @override
  def run(self) -> list[nodes.raw]:
    """Render the Mermaid diagram body into an HTML-escaped ``.switcheroo-mermaid`` raw node.

    Returns:
        Single-element list containing the ``nodes.raw`` HTML node, or an empty list when
        the directive body contains only whitespace.
    """
    diagram_src = "\n".join(self.content).strip()
    if not diagram_src:
      return []
    escaped_src = html.escape(diagram_src, quote=False)
    rendered = f'<div class="switcheroo-mermaid" role="img" aria-label="Architecture diagram">{escaped_src}</div>'
    return [nodes.raw("", rendered, format="html")]


class SwitcherooDemo(Directive):
  """Sphinx Directive to embed the interactive WASM demo.

  Usage:
      .. switcheroo_demo::

  Attributes:
      has_content: Whether the directive accepts nested body lines.
  """

  has_content: bool = True

  @override
  def run(self) -> list[nodes.raw]:
    """Execute execution entry point for the directive.

    1. Scans the registry for frameworks and examples.
    2. Renders the HTML template with dynamic dropdowns.

    Returns:
        List[nodes.raw]: A list containing the raw HTML node.

    """
    hierarchy, examples_json, tier_metadata_json = scan_registry()
    html = render_demo_html(hierarchy, examples_json, tier_metadata_json)
    return [nodes.raw("", html, format="html")]
