"""Sphinx Extension for ML-Switcheroo.

This package provides custom Sphinx directives and hooks to generate
interactive documentation, including:
1.  **WASM Demo**: Embeds a client-side transpiler demo (Pyodide).
2.  **Auto-Docs**: Automatically generates API reference pages for the
    Abstract Operations defined in the Semantic Knowledge Base.
3.  **Visualization**: Injects assets for TikZ and AST rendering on demo pages.
"""

import os
import typing

import sphinx
from docutils import nodes

from ml_switcheroo import __version__
from ml_switcheroo.sphinx_ext.autogen_ops import generate_op_docs
from ml_switcheroo.sphinx_ext.directive import MermaidDiagramDirective, SwitcherooDemo
from ml_switcheroo.sphinx_ext.hooks import add_static_path, copy_wheel_and_reqs

MERMAID_JS_FILES: tuple[str, ...] = (
  "mermaid.min.js",
  "mermaid_render.js",
)

DEMO_CSS_FILES: tuple[str, ...] = (
  "https://cdnjs.cloudflare.com/ajax/libs/codemirror/6.65.7/codemirror.min.css",
  "https://tikzjax.com/v1/fonts.css",
  "switcheroo_demo.css",
  "trace_graph.css",
)

DEMO_JS_FILES: tuple[str, ...] = (
  "https://cdnjs.cloudflare.com/ajax/libs/codemirror/6.65.7/codemirror.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/codemirror/6.65.7/mode/python/python.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/codemirror/6.65.7/mode/xml/xml.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/codemirror/6.65.7/mode/javascript/javascript.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/codemirror/6.65.7/mode/css/css.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/codemirror/6.65.7/mode/htmlmixed/htmlmixed.min.js",
  "trace_render.js",
  "webgpu_runner.js",
  "wasm_runner.js",
  "switcheroo_demo.js",
)


def inject_demo_page_assets(
  app: "sphinx.application.Sphinx",
  pagename: str,
  templatename: str,
  context: typing.Mapping[str, str | int | bool | None],
  doctree: nodes.Node | None,
) -> None:
  """Conditionally register Mermaid and WASM demo CSS/JS assets on pages that require them.

  Args:
      app: Active Sphinx application instance.
      pagename: Logical page name being rendered.
      templatename: HTML template filename.
      context: Jinja2 template rendering context dictionary.
      doctree: Resolved Docutils document tree, if present.
  """
  _ = (pagename, templatename, doctree)
  body = context.get("body")
  if not isinstance(body, str):
    return
  has_demo = "switcheroo-wasm-root" in body
  has_mermaid = "switcheroo-mermaid" in body
  if has_demo or has_mermaid:
    for mmd_js in MERMAID_JS_FILES:
      app.add_js_file(mmd_js)
  if has_demo:
    for css_file in DEMO_CSS_FILES:
      app.add_css_file(css_file)
    for js_file in DEMO_JS_FILES:
      app.add_js_file(js_file)


def setup(app: "sphinx.application.Sphinx") -> dict[str, str | bool]:
  """Sphinx Extension Setup Hook.

  Registers directives, connects build events, and adds static assets.

  Args:
      app: The Sphinx application object being configured.

  Returns:
      A dictionary containing extension metadata, including its version and
      parallel execution safety flags.
  """
  # --- Directives ---
  app.add_directive("switcheroo_demo", SwitcherooDemo)
  app.add_directive("mermaid", MermaidDiagramDirective)

  # --- Docs UI Assets (Operation Vertical Tabs) ---
  app.add_css_file("op_tabs.css")
  app.add_js_file("op_tabs.js")

  # --- Build Hooks ---
  # 1. Register static path
  app.connect("builder-inited", add_static_path)
  # 2. Inject heavy interactive demo assets only on pages containing switcheroo_demo
  app.connect("html-page-context", inject_demo_page_assets)
  # 3. Copy WASM Wheel
  app.connect("build-finished", copy_wheel_and_reqs)
  # 4. Generate Operation Docs
  if os.environ.get("BUILD_ALL_DOCS") == "1":
    app.connect("builder-inited", generate_op_docs)

  return {
    "version": __version__,
    "parallel_read_safe": True,
    "parallel_write_safe": True,
  }
