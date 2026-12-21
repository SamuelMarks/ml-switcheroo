"""Test suite for the Sphinx extension `__init__` module."""

import os
import typing
from unittest import mock

from pydantic import JsonValue
from sphinx.application import Sphinx

from ml_switcheroo.sphinx_ext import inject_demo_page_assets, setup


class EventCallbackProtocol(typing.Protocol):
  """Protocol for Sphinx event callbacks."""

  __name__: str


class MockApp:
  """Test double `MockApp` recording directives, assets, and event connections."""

  def __init__(self) -> None:
    """Initializes the MockApp instance."""
    self.directives: dict[str, type] = {}
    self.css_files: list[str] = []
    self.js_files: list[tuple[str | None, dict[str, JsonValue]]] = []
    self.events: list[tuple[str, EventCallbackProtocol]] = []
    self.sphinx_app: mock.MagicMock = mock.MagicMock(spec=Sphinx)
    self.sphinx_app.add_directive.side_effect = self.add_directive
    self.sphinx_app.add_css_file.side_effect = self.add_css_file
    self.sphinx_app.add_js_file.side_effect = self.add_js_file
    self.sphinx_app.connect.side_effect = self.connect

  def add_directive(self, name: str, directive: type) -> None:
    """Record a registered Sphinx directive.

    Args:
        name: Directive name.
        directive: Directive class.
    """
    self.directives[name] = directive

  def add_css_file(self, filename: str) -> None:
    """Record a registered CSS filename.

    Args:
        filename: CSS path or URL.
    """
    self.css_files.append(filename)

  def add_js_file(self, filename: str | None, **kwargs: JsonValue) -> None:
    """Record a registered JS filename and options.

    Args:
        filename: JS path or URL.
        **kwargs: Additional script attributes.
    """
    self.js_files.append((filename, kwargs))

  def connect(self, event: str, callback: EventCallbackProtocol) -> None:
    """Record an event listener registration.

    Args:
        event: Sphinx event name.
        callback: Listener callable.
    """
    self.events.append((event, callback))


@mock.patch.dict(os.environ, {"BUILD_ALL_DOCS": "1"})
def test_setup_build_all() -> None:
  """Verify `setup` registers directives, operation tab assets, and conditional demo hooks."""
  app = MockApp()
  result = setup(app.sphinx_app)
  assert result["version"]
  assert result["parallel_read_safe"] is True
  assert result["parallel_write_safe"] is True
  assert "switcheroo_demo" in app.directives
  assert "mermaid" in app.directives
  assert "op_tabs.css" in app.css_files
  assert any((js[0] == "op_tabs.js" for js in app.js_files))

  event_names: list[str] = [e[0] for e in app.events]
  assert "builder-inited" in event_names
  assert "html-page-context" in event_names
  assert "build-finished" in event_names
  connected_funcs: list[str] = [e[1].__name__ for e in app.events]
  assert "generate_op_docs" in connected_funcs
  assert "inject_demo_page_assets" in connected_funcs


def test_inject_demo_page_assets_conditional() -> None:
  """Verify `inject_demo_page_assets` injects CodeMirror and demo scripts only on demo pages."""
  app = MockApp()

  # Non-demo, non-mermaid page: no demo or mermaid assets added
  inject_demo_page_assets(app.sphinx_app, "ops/Abs_", "page.html", {"body": "<p>Regular op page</p>"}, None)
  inject_demo_page_assets(app.sphinx_app, "ops/Empty", "page.html", {"body": None}, None)
  assert app.css_files == []
  assert app.js_files == []

  # Mermaid-only page: only local Mermaid scripts injected
  inject_demo_page_assets(
    app.sphinx_app,
    "ARCHITECTURE",
    "page.html",
    {"body": '<div class="switcheroo-mermaid">flowchart TD</div>'},
    None,
  )
  assert app.css_files == []
  assert [js[0] for js in app.js_files] == ["mermaid.min.js", "mermaid_render.js"]

  # Demo page containing switcheroo-wasm-root: both Mermaid and full demo CSS/JS assets injected
  app.js_files.clear()
  inject_demo_page_assets(
    app.sphinx_app,
    "index",
    "page.html",
    {"body": '<div id="switcheroo-wasm-root"></div>'},
    None,
  )
  assert any("codemirror.min.css" in css for css in app.css_files)
  assert "switcheroo_demo.css" in app.css_files
  assert any(js[0] == "mermaid.min.js" for js in app.js_files)
  assert any(js[0] == "mermaid_render.js" for js in app.js_files)
  assert any(js[0] is not None and "codemirror.min.js" in js[0] for js in app.js_files)
  assert any(js[0] == "switcheroo_demo.js" for js in app.js_files)


@mock.patch.dict(os.environ, clear=True)
def test_setup_default_no_docs() -> None:
  """Verify `setup` omits `generate_op_docs` when `BUILD_ALL_DOCS` is unset."""
  app = MockApp()
  setup(app.sphinx_app)
  connected_funcs: list[str] = [e[1].__name__ for e in app.events]
  assert "generate_op_docs" not in connected_funcs
