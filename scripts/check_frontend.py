#!/usr/bin/env python3
"""Frontend Syntax, Accessibility (WCAG 2.1 AA), and HTML Contract Gate.

Verifies that the Sphinx documentation extension and static web frontend assets maintain:
1. Valid JavaScript syntax across `src/ml_switcheroo/sphinx_ext/static/*.js` (`node --check`).
2. Valid Python AST syntax inside the embedded `PYTHON_BRIDGE` script in `switcheroo_demo.js`.
3. Valid HTML5 `id` attributes (unique, non-empty, whitespace-free), explicit `<button type="...">`,
   accessible form labels (`<label>` or `aria-label`), WAI-ARIA tab attributes, and `<script>` breakout
   prevention across `render_demo_html()` and `OpPageRenderer`.
4. WCAG 2.1 AA minimum 4.5:1 contrast ratios across Mermaid and UI foreground/background pairs.
"""

import ast
import re
import shutil
import subprocess
import sys
import typing
from html.parser import HTMLParser
from pathlib import Path

from typing_extensions import override

sys.path.insert(0, str((Path(__file__).resolve().parent.parent / "src")))

from ml_switcheroo.sphinx_ext.hooks import sanitize_mermaid_bundle
from ml_switcheroo.sphinx_ext.rendering import render_demo_html
from ml_switcheroo.utils.doc_renderer import OpPageRenderer

_PYTHON_BRIDGE_RE: typing.Final[re.Pattern[str]] = re.compile(r"const PYTHON_BRIDGE = `([\s\S]*?)`;")
_MERMAID_CLASSDEF_RE: typing.Final[re.Pattern[str]] = re.compile(
  r"classDef\s+(\w+)\s+fill:\s*(#[0-9a-fA-F]{3,6}).*?color:\s*(#[0-9a-fA-F]{3,6})"
)


class _ControlRecord(typing.NamedTuple):
  """Captured metadata for a parsed HTML form control.

  Attributes:
      tag: Lowercased HTML tag name.
      elem_id: Element `id` attribute, if present.
      has_aria_label: Whether `aria-label` or `aria-labelledby` is non-empty.
      inside_label: Whether the control is nested inside an enclosing `<label>`.
  """

  tag: str
  elem_id: str | None
  has_aria_label: bool
  inside_label: bool


class _ButtonRecord(typing.NamedTuple):
  """Captured metadata for a parsed `<button>` element.

  Attributes:
      elem_id: Optional `id` attribute of the button.
      button_type: Explicit `type` attribute value, if present.
      has_aria_label: Whether `aria-label` is non-empty.
      text_parts: Mutable list accumulating visible text inside the button.
  """

  elem_id: str | None
  button_type: str | None
  has_aria_label: bool
  text_parts: list[str]


class _HtmlAccessibilityParser(HTMLParser):
  """Streaming HTML5 structural and WAI-ARIA contract validator.

  Attributes:
      errors: Accumulated validation error descriptions.
      seen_ids: Set of encountered `id` attribute values.
      label_fors: Set of `for` target IDs declared on `<label>` elements.
      controls: Collected form controls requiring accessible names.
      buttons: Collected `<button>` records.
  """

  def __init__(self, source_label: str) -> None:
    """Initialize the HTML accessibility parser.

    Args:
        source_label: Human-readable label identifying the HTML source under audit.
    """
    super().__init__(convert_charrefs=True)
    self._source_label: str = source_label
    self._label_depth: int = 0
    self._script_depth: int = 0
    self._active_buttons: list[_ButtonRecord] = []
    self.errors: list[str] = []
    self.seen_ids: set[str] = set()
    self.label_fors: set[str] = set()
    self.controls: list[_ControlRecord] = []
    self.buttons: list[_ButtonRecord] = []

  def _check_id_attr(self, attr_map: dict[str, str | None], tag: str) -> str | None:
    """Validate uniqueness and HTML5 whitespace rules on an element `id` attribute.

    Args:
        attr_map: Parsed tag attribute dictionary.
        tag: HTML tag name.

    Returns:
        Normalized `id` string if present, otherwise `None`.
    """
    if "id" not in attr_map:
      return None
    raw_id = attr_map.get("id") or ""
    if not raw_id or any(ch.isspace() for ch in raw_id):
      self.errors.append(f"[{self._source_label}] Invalid HTML5 id {raw_id!r} on <{tag}> (empty or contains whitespace)")
      return raw_id
    if raw_id in self.seen_ids:
      self.errors.append(f"[{self._source_label}] Duplicate HTML id {raw_id!r} on <{tag}>")
    self.seen_ids.add(raw_id)
    return raw_id

  @override
  def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
    """Inspect opening HTML tags for ID validity, labels, buttons, and ARIA tab attributes.

    Args:
        tag: Lowercased HTML tag name.
        attrs: Sequence of `(name, value)` attribute pairs.
    """
    if tag == "script":
      self._script_depth += 1
      return

    attr_map: dict[str, str | None] = dict(attrs)
    elem_id = self._check_id_attr(attr_map, tag)

    if tag == "label":
      self._label_depth += 1
      for_target = (attr_map.get("for") or "").strip()
      if for_target:
        self.label_fors.add(for_target)

    has_aria = bool((attr_map.get("aria-label") or "").strip() or (attr_map.get("aria-labelledby") or "").strip())

    if tag in ("select", "textarea") or (tag == "input" and (attr_map.get("type") or "text").lower() != "hidden"):
      self.controls.append(
        _ControlRecord(
          tag=tag,
          elem_id=elem_id,
          has_aria_label=has_aria,
          inside_label=self._label_depth > 0,
        )
      )

    if tag == "button":
      rec = _ButtonRecord(
        elem_id=elem_id,
        button_type=attr_map.get("type"),
        has_aria_label=has_aria,
        text_parts=[],
      )
      self._active_buttons.append(rec)
      self.buttons.append(rec)

    if attr_map.get("role") == "tab":
      if attr_map.get("aria-selected") not in ("true", "false"):
        self.errors.append(f"[{self._source_label}] Tab element {elem_id!r} missing valid aria-selected")
      if not (attr_map.get("aria-controls") or "").strip():
        self.errors.append(f"[{self._source_label}] Tab element {elem_id!r} missing aria-controls")

  @override
  def handle_endtag(self, tag: str) -> None:
    """Track closing `<script>`, `<label>`, and `<button>` scopes.

    Args:
        tag: Lowercased HTML closing tag name.
    """
    if tag == "script" and self._script_depth > 0:
      self._script_depth -= 1
      return
    if tag == "label" and self._label_depth > 0:
      self._label_depth -= 1
    elif tag == "button" and self._active_buttons:
      self._active_buttons.pop()

  @override
  def handle_data(self, data: str) -> None:
    """Accumulate visible text inside active `<button>` elements.

    Args:
        data: Character data segment.
    """
    if self._script_depth == 0 and self._active_buttons:
      self._active_buttons[-1].text_parts.append(data)

  def finalize(self) -> list[str]:
    """Complete post-parse cross-reference checks for labels and button semantics.

    Returns:
        List of all detected HTML/accessibility contract violations.
    """
    for ctrl in self.controls:
      has_for_label = ctrl.elem_id is not None and ctrl.elem_id in self.label_fors
      if not (ctrl.has_aria_label or ctrl.inside_label or has_for_label):
        self.errors.append(f"[{self._source_label}] Unlabeled <{ctrl.tag}> control (id={ctrl.elem_id!r})")

    for btn in self.buttons:
      if btn.button_type not in ("button", "submit", "reset"):
        self.errors.append(f"[{self._source_label}] <button id={btn.elem_id!r}> missing explicit type attribute")
      visible_text = "".join(btn.text_parts).strip()
      if not (btn.has_aria_label or visible_text):
        self.errors.append(f"[{self._source_label}] <button id={btn.elem_id!r}> has no accessible name")

    return list(self.errors)


def relative_luminance(hex_color: str) -> float:
  """Compute WCAG 2.1 relative luminance for a 3-digit or 6-digit `#RRGGBB` hex color.

  Args:
      hex_color: Hex color string starting with `#`.

  Returns:
      Relative luminance in `[0.0, 1.0]`.

  Raises:
      ValueError: If `hex_color` is not a 3-digit or 6-digit hex color.
  """
  clean = hex_color.strip().lstrip("#")
  if len(clean) == 3:
    clean = "".join(ch * 2 for ch in clean)
  if len(clean) != 6:
    raise ValueError(f"Expected 3- or 6-hex-digit color, got {hex_color!r}")

  channels: list[float] = []
  for offset in (0, 2, 4):
    srgb = int(clean[offset : offset + 2], 16) / 255.0
    linear = srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4
    channels.append(linear)
  return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(fg_hex: str, bg_hex: str) -> float:
  """Calculate the WCAG 2.1 contrast ratio between two hex colors.

  Args:
      fg_hex: Foreground hex color string.
      bg_hex: Background hex color string.

  Returns:
      Contrast ratio in `[1.0, 21.0]`.
  """
  lum_a = relative_luminance(fg_hex)
  lum_b = relative_luminance(bg_hex)
  lighter = max(lum_a, lum_b)
  darker = min(lum_a, lum_b)
  return (lighter + 0.05) / (darker + 0.05)


def check_js_syntax(static_dir: Path, node_binary: str | None = None) -> list[str]:
  """Validate JavaScript syntax for all `*.js` files inside `static_dir` using Node.js.

  Args:
      static_dir: Path to `src/ml_switcheroo/sphinx_ext/static`.
      node_binary: Optional explicit path to `node` executable (auto-detected when `None`).

  Returns:
      List of syntax error messages (empty when all JS files are valid).
  """
  js_files = sorted(static_dir.glob("*.js"))
  if not js_files:
    return [f"No JavaScript files found in {static_dir}"]

  resolved_node = node_binary if node_binary is not None else shutil.which("node")
  if not resolved_node:
    return []

  errors: list[str] = []
  for js_file in js_files:
    proc = subprocess.run(
      [resolved_node, "--check", str(js_file)],
      capture_output=True,
      text=True,
      check=False,
    )
    if proc.returncode != 0:
      detail = (proc.stderr or proc.stdout).strip()
      errors.append(f"JS syntax error in {js_file.name}: {detail}")
  return errors


def check_python_bridge_ast(demo_js_path: Path) -> list[str]:
  """Extract `PYTHON_BRIDGE` from `switcheroo_demo.js` and validate its Python AST.

  Args:
      demo_js_path: Filesystem path to `switcheroo_demo.js`.

  Returns:
      List of errors if `PYTHON_BRIDGE` is missing or invalid Python syntax.
  """
  if not demo_js_path.exists():
    return [f"Missing demo script: {demo_js_path}"]

  content = demo_js_path.read_text(encoding="utf-8")
  match = _PYTHON_BRIDGE_RE.search(content)
  if match is None:
    return [f"Could not locate `const PYTHON_BRIDGE = `...`;` in {demo_js_path.name}"]

  # Unescape JS template-literal `\\n` sequences to match runtime string passed to Pyodide
  py_source = match.group(1).replace("\\\\n", "\\n")
  try:
    ast.parse(py_source, filename="PYTHON_BRIDGE")
  except SyntaxError as exc:
    return [f"SyntaxError in embedded PYTHON_BRIDGE (line {exc.lineno}): {exc.msg}"]
  return []


def check_html_accessibility(html_text: str, source_label: str) -> list[str]:
  """Validate HTML5 IDs, form labels, button types, and WAI-ARIA tab contracts.

  Args:
      html_text: Rendered HTML snippet to audit.
      source_label: Identifier for diagnostic messages.

  Returns:
      List of detected accessibility or HTML5 contract violations.
  """
  parser = _HtmlAccessibilityParser(source_label)
  parser.feed(html_text)
  return parser.finalize()


def check_mermaid_and_ui_contrast(index_md_path: Path) -> list[str]:
  """Verify WCAG 2.1 AA (>= 4.5:1) contrast across Mermaid diagrams and key UI color pairs.

  Args:
      index_md_path: Path to `docs/index.md`.

  Returns:
      List of contrast violation messages.
  """
  errors: list[str] = []
  ui_pairs: tuple[tuple[str, str, str], ...] = (
    ("Primary button (.md-btn-primary)", "#ffffff", "#1565c0"),
    ("Accent button (.md-btn-accent)", "#ffffff", "#c51162"),
    ("Active tab (.tab-label)", "#1565c0", "#ffffff"),
    ("Loading status (.status-loading)", "#994400", "#fff3e0"),
    ("Dynamic badge (.badge-dynamic)", "#8c4b00", "#fff8e1"),
    ("Match tag (.tag-match)", "#1b5e20", "#e8f5e9"),
    ("CRT line numbers (.CodeMirror-linenumber)", "#00aa2b", "#050102"),
  )

  for label, fg, bg in ui_pairs:
    ratio = contrast_ratio(fg, bg)
    if ratio < 4.5:
      errors.append(f"WCAG AA contrast failure on {label}: {ratio:.2f}:1 (< 4.5:1)")

  if index_md_path.exists():
    md_text = index_md_path.read_text(encoding="utf-8")
    for cls_name, bg_hex, fg_hex in _MERMAID_CLASSDEF_RE.findall(md_text):
      ratio = contrast_ratio(fg_hex, bg_hex)
      if ratio < 4.5:
        errors.append(
          f"WCAG AA contrast failure in docs/index.md Mermaid classDef {cls_name} ({fg_hex} on {bg_hex}): {ratio:.2f}:1"
        )
  return errors


def check_rendered_templates() -> list[str]:
  """Audit rendered HTML from `render_demo_html` and `OpPageRenderer` for XSS and a11y compliance.

  Returns:
      List of detected HTML, escaping, or accessibility errors.
  """
  errors: list[str] = []
  demo_html = render_demo_html(
    {"alpha_root": [{"key": "alpha_child", "label": "Alpha Child"}]},
    '{"xss_test": {"code": "</script><!--"}}',
    '{"alpha_root": ["neural"]}',
  )
  script_header = demo_html.split('<div class="demo-header">', 1)[0]
  # Exactly one legitimate closing </script> may appear in the inline globals block
  if script_header.count("</script>") != 1:
    errors.append("Unescaped </script> breakout detected in render_demo_html inline JSON block")

  errors.extend(check_html_accessibility(demo_html, "render_demo_html"))

  op_renderer = OpPageRenderer()
  tabs_html = op_renderer._render_html_tabs(
    [
      {
        "framework": "JAX (no framework)",
        "key": "jax",
        "api": "jax.numpy.abs",
        "implementation_type": "Infix (<)",
        "doc_url": "https://jax.readthedocs.io/en/latest/",
      },
      {
        "framework": "PaxML / Praxis",
        "key": "paxml",
        "api": "praxis.layers.Linear",
        "implementation_type": "Direct Mapping",
        "doc_url": None,
      },
    ]
  )
  if "Infix (<)" in tabs_html:
    errors.append("Unescaped `<` detected in OpPageRenderer._render_html_tabs output")
  errors.extend(check_html_accessibility(tabs_html, "OpPageRenderer"))
  return errors


def check_mermaid_bundle_sanitizer(staged_mermaid_path: Path | None = None) -> list[str]:
  """Verify ``sanitize_mermaid_bundle`` strips post-return dead statements in ``mermaid.min.js``.

  Args:
      staged_mermaid_path: Optional path to a staged ``docs/_static/mermaid.min.js`` file.

  Returns:
      List of detected unreachable post-return pattern violations.
  """
  errors: list[str] = []
  sample = (
    'switch(x){case 6:return this.begin("a"),24;break;case 7:if(!p())return;return "ID";break;default:break}'
    "function f(){return g();var h}function fast(t){return a(),t;(0,eval)(t)}"
  )
  sanitized = sanitize_mermaid_bundle(sample)
  if (
    ";break;case " in sanitized or ";break;default:" in sanitized or ";var h" in sanitized or ";(0,eval)(t)" in sanitized
  ):
    errors.append("sanitize_mermaid_bundle failed to strip unreachable Jison break, hoisted var, or Chevrotain eval")

  if staged_mermaid_path is not None and staged_mermaid_path.exists():
    raw_bundle = staged_mermaid_path.read_text(encoding="utf-8")
    if sanitize_mermaid_bundle(raw_bundle) != raw_bundle:
      errors.append(f"Unsanitized post-return statements remain in {staged_mermaid_path}")
  return errors


def run_frontend_audit(repo_root: Path | None = None, node_binary: str | None = None) -> list[str]:
  """Execute all frontend syntax, AST, HTML/ARIA, and WCAG AA contrast checks.

  Args:
      repo_root: Optional repository root override (defaults to parent of `scripts/`).
      node_binary: Optional explicit `node` binary path override.

  Returns:
      Combined list of all detected issues across checks.
  """
  root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
  static_dir = root / "src" / "ml_switcheroo" / "sphinx_ext" / "static"
  demo_js = static_dir / "switcheroo_demo.js"
  index_md = root / "docs" / "index.md"
  staged_mmd = root / "docs" / "_static" / "mermaid.min.js"

  issues: list[str] = []
  issues.extend(check_js_syntax(static_dir, node_binary=node_binary))
  issues.extend(check_python_bridge_ast(demo_js))
  issues.extend(check_rendered_templates())
  issues.extend(check_mermaid_and_ui_contrast(index_md))
  issues.extend(check_mermaid_bundle_sanitizer(staged_mmd))
  return issues


def main() -> int:
  """CLI entrypoint running the frontend verification gate.

  Returns:
      Exit status `0` when all checks pass, or `1` when violations are found.
  """
  issues = run_frontend_audit()
  if issues:
    for item in issues:
      print(f"❌ {item}", file=sys.stderr)
    return 1
  print("✅ Frontend syntax, PYTHON_BRIDGE AST, ARIA/HTML5, and WCAG AA contrast checks passed.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
