"""Test suite for doc renderer."""

from pydantic import JsonValue

from ml_switcheroo.utils.doc_renderer import OpPageRenderer


def test_render_rst_full() -> None:
  """Verify `OpPageRenderer` emits complete RST and WAI-ARIA tab markup."""
  renderer: OpPageRenderer = OpPageRenderer()
  context: dict[str, JsonValue] = {
    "name": "Abs",
    "description": "Computes absolute value.",
    "args": ["x: Array", "y"],
    "variants": [
      {
        "framework": "Torch",
        "api": "torch.abs",
        "doc_url": "https://pytorch.org",
        "sharding_supported": True,
        "implementation_type": "Direct API",
        "notes": "Some notes",
      },
      {
        "framework": "JAX",
        "api": "jnp.abs",
        "doc_url": None,
        "sharding_supported": False,
        "implementation_type": "Plugin (fallback)",
        "notes": None,
      },
    ],
  }

  rst: str = renderer.render_rst(context)
  assert "Abs" in rst
  assert "Computes absolute value." in rst
  assert "x: Array" in rst
  assert "Torch" in rst
  assert "JAX" in rst
  assert "torch.abs" in rst
  assert "jnp.abs" in rst


def test_render_rst_trailing_underscore_escaped() -> None:
  """Verify `OpPageRenderer` escapes trailing underscores in RST titles so Docutils renders `Abs_`."""
  renderer: OpPageRenderer = OpPageRenderer()
  context: dict[str, JsonValue] = {
    "name": "Abs_",
    "description": "In-place absolute value.",
    "args": ["x: Tensor"],
    "variants": [],
  }
  rst: str = renderer.render_rst(context)
  lines = rst.splitlines()
  assert lines[0] == r"Abs\_"
  assert lines[1] == "====="
  assert "``Abs_(x: Tensor)``" in rst


def test_render_rst_no_variants_no_args() -> None:
  """Verify `OpPageRenderer` handles empty variants and arguments."""
  renderer: OpPageRenderer = OpPageRenderer()
  context: dict[str, JsonValue] = {"name": "Dummy", "description": "Dummy desc.", "args": [], "variants": []}

  rst: str = renderer.render_rst(context)
  assert "Dummy" in rst
  assert "Dummy desc." in rst


def test_rst_header_structure() -> None:
  """Verify `OpPageRenderer` emits `Linear` header structure."""
  renderer: OpPageRenderer = OpPageRenderer()
  context: dict[str, JsonValue] = {
    "name": "Linear",
    "description": "Linear transformation.",
    "args": ["in: int", "out: int"],
    "variants": [{"framework": "Torch", "api": "torch.nn.Linear"}],
  }
  rst: str = renderer.render_rst(context)
  assert "Linear" in rst


def test_rst_args_block() -> None:
  """Verify `OpPageRenderer` formats the abstract signature block."""
  renderer: OpPageRenderer = OpPageRenderer()
  context: dict[str, JsonValue] = {
    "name": "Linear",
    "description": "Linear transformation.",
    "args": ["in: int", "out: int"],
    "variants": [],
  }
  rst: str = renderer.render_rst(context)
  assert "in: int, out: int" in rst


def test_html_injection() -> None:
  """Verify `OpPageRenderer` emits `raw:: html` directive."""
  renderer: OpPageRenderer = OpPageRenderer()
  context: dict[str, JsonValue] = {
    "name": "Linear",
    "description": "Linear transformation.",
    "args": ["in: int", "out: int"],
    "variants": [{"framework": "Torch", "api": "torch.nn.Linear"}],
  }
  rst: str = renderer.render_rst(context)
  assert "raw:: html" in rst


def test_html_tabs_content_and_escaping() -> None:
  """Verify `_render_html_tabs` emits whitespace-free HTML5 IDs, ARIA roles, and escaped entities."""
  renderer: OpPageRenderer = OpPageRenderer()
  assert renderer._slugify_id("!!!") == "fw"
  variants: list[dict[str, JsonValue]] = [
    {
      "framework": "PyTorch",
      "api": "torch.nn.Linear",
      "implementation_type": "Direct Mapping",
      "doc_url": "http://torch.docs/Linear",
    },
    {
      "framework": "JAX (no framework)",
      "api": "jnp.less",
      "implementation_type": "Infix (<)",
      "doc_url": None,
    },
  ]
  html: str = renderer._render_html_tabs(variants)
  assert 'role="tablist"' in html
  assert 'id="op-tab-PyTorch-0"' in html
  assert 'id="op-panel-PyTorch-0"' in html
  assert 'id="op-panel-JAX-no-framework-1"' in html
  assert "Infix (&lt;)" in html
  assert "Infix (<)" not in html
  assert ">PyTorch</button>" in html
  assert ">JAX (no framework)</button>" in html
  assert 'rel="noopener noreferrer"' in html
  assert '<a href="http://torch.docs/Linear"' in html
  assert "op_tabs.js" not in html

  jax_block_start: int = html.find('id="op-panel-JAX-no-framework-1"')
  jax_block: str = html[jax_block_start:]
  assert "Official Docs" not in jax_block


def test_sanitize_description_asterisks_and_backticks() -> None:
  """Verify escaping of asterisks, trailing underscores, and backticks in descriptions."""
  renderer: OpPageRenderer = OpPageRenderer()
  assert renderer._sanitize_description("") == ""
  assert (
    renderer._sanitize_description("where(condition, input, other, *, out=None)")
    == r"where(condition, input, other, \*, out=None)"
  )
  assert renderer._sanitize_description("load(f, *, **kwargs)") == r"load(f, \*, \*\*kwargs)"
  assert renderer._sanitize_description("Wraps XLA's `Slice") == "Wraps XLA's `Slice`"
  assert renderer._sanitize_description("Power: :math:`x^y * z`") == "Power: :math:`x^y * z`"
  assert renderer._sanitize_description("Autogenerated definition for Acos_") == r"Autogenerated definition for Acos\_"
  assert renderer._sanitize_description("See torch.Tensor.share_memory_.") == r"See torch.Tensor.share_memory\_."
  assert renderer._sanitize_description("Sample (`Link 1`_ `Link 2`_).") == r"Sample (`Link 1`\_ `Link 2`\_)."
  explicit_target: str = "See `Link 1`_\n\n.. _Link 1: https://example.com"
  assert renderer._sanitize_description(explicit_target) == explicit_target
