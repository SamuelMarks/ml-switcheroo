"""Tests for `scripts/check_frontend.py`."""

import shutil
import subprocess
from pathlib import Path
from unittest import mock

import pytest

import scripts.check_frontend as check_frontend


def test_relative_luminance_and_contrast() -> None:
  """Verify WCAG 2.1 luminance and contrast calculations across 3-digit, 6-digit, and invalid hex codes."""
  assert check_frontend.relative_luminance("#000") == pytest.approx(0.0)
  assert check_frontend.relative_luminance("#ffffff") == pytest.approx(1.0)
  assert check_frontend.contrast_ratio("#ffffff", "#000000") == pytest.approx(21.0)
  assert check_frontend.contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)

  with pytest.raises(ValueError, match="Expected 3- or 6-hex-digit color"):
    check_frontend.relative_luminance("#12345")


def test_check_js_syntax_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `check_js_syntax` handles empty folders, missing Node, valid JS, and syntax errors.

  Args:
      tmp_path: Pytest temporary path fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  # 1. Empty directory
  assert check_frontend.check_js_syntax(tmp_path) == [f"No JavaScript files found in {tmp_path}"]

  good_js = tmp_path / "good.js"
  good_js.write_text("const x = 1 + 2;\n", encoding="utf-8")

  # 2. Node binary missing
  monkeypatch.setattr(shutil, "which", lambda _name: None)
  assert check_frontend.check_js_syntax(tmp_path, node_binary=None) == []

  # 3. Node check succeeds
  ok_proc = subprocess.CompletedProcess(args=["node"], returncode=0, stdout="", stderr="")
  monkeypatch.setattr(subprocess, "run", lambda *a, **kw: ok_proc)
  assert check_frontend.check_js_syntax(tmp_path, node_binary="/usr/bin/node") == []

  # 4. Node check fails (stderr and stdout fallback)
  fail_proc = subprocess.CompletedProcess(args=["node"], returncode=1, stdout="fallback out", stderr="")
  monkeypatch.setattr(subprocess, "run", lambda *a, **kw: fail_proc)
  errs = check_frontend.check_js_syntax(tmp_path, node_binary="/usr/bin/node")
  assert len(errs) == 1
  assert "fallback out" in errs[0]


def test_check_python_bridge_ast_branches(tmp_path: Path) -> None:
  """Verify `check_python_bridge_ast` catches missing files, missing constants, and invalid Python ASTs.

  Args:
      tmp_path: Pytest temporary path fixture.
  """
  missing = tmp_path / "missing.js"
  assert "Missing demo script" in check_frontend.check_python_bridge_ast(missing)[0]

  no_bridge = tmp_path / "no_bridge.js"
  no_bridge.write_text("const OTHER = 1;\n", encoding="utf-8")
  assert "Could not locate" in check_frontend.check_python_bridge_ast(no_bridge)[0]

  bad_bridge = tmp_path / "bad_bridge.js"
  bad_bridge.write_text("const PYTHON_BRIDGE = `\ndef broken(:\n`;\n", encoding="utf-8")
  errs = check_frontend.check_python_bridge_ast(bad_bridge)
  assert len(errs) == 1
  assert "SyntaxError in embedded PYTHON_BRIDGE" in errs[0]

  valid_bridge = tmp_path / "valid_bridge.js"
  valid_bridge.write_text('const PYTHON_BRIDGE = `\nx = "\\\\n".join(["a", "b"])\n`;\n', encoding="utf-8")
  assert check_frontend.check_python_bridge_ast(valid_bridge) == []


def test_check_html_accessibility_violations() -> None:
  """Verify `check_html_accessibility` detects whitespace IDs, duplicate IDs, missing labels, buttons, and tabs."""
  bad_html = """
  <div>
    <script>const raw = "<input id='ignored spaces'>";</script>
    <div id="bad id"></div>
    <div id="dup"></div>
    <span id="dup"></span>
    <label for="">Empty for</label>
    <label for="labeled-input">Valid Label</label>
    <input type="text" id="labeled-input">
    <input type="hidden" name="csrf" value="1">
    <select id="unlabeled-select"><option>A</option></select>
    <button id="no-type">Click</button>
    <button type="button" id="empty-btn">   </button>
    <button type="button" role="tab" id="bad-tab">Tab Text</button>
  </div>
  """
  errors = check_frontend.check_html_accessibility(bad_html, "test_snippet")
  joined = "\n".join(errors)
  assert "Invalid HTML5 id 'bad id'" in joined
  assert "Duplicate HTML id 'dup'" in joined
  assert "Unlabeled <select> control (id='unlabeled-select')" in joined
  assert "<button id='no-type'> missing explicit type attribute" in joined
  assert "<button id='empty-btn'> has no accessible name" in joined
  assert "Tab element 'bad-tab' missing valid aria-selected" in joined
  assert "Tab element 'bad-tab' missing aria-controls" in joined


def test_check_mermaid_and_ui_contrast_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `check_mermaid_and_ui_contrast` detects low-contrast Mermaid nodes and UI pairs.

  Args:
      tmp_path: Pytest temporary path fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  # Missing file branch
  assert check_frontend.check_mermaid_and_ui_contrast(tmp_path / "missing.md") == []

  # Low-contrast Mermaid classDef
  bad_md = tmp_path / "index.md"
  bad_md.write_text("classDef badNode fill: #f9ab00, color: #ffffff;\n", encoding="utf-8")
  errs = check_frontend.check_mermaid_and_ui_contrast(bad_md)
  assert len(errs) == 1
  assert "badNode" in errs[0]

  # Low-contrast UI pair branch
  monkeypatch.setattr(check_frontend, "contrast_ratio", lambda _fg, _bg: 2.0)
  ui_errs = check_frontend.check_mermaid_and_ui_contrast(tmp_path / "missing.md")
  assert any("Primary button" in e for e in ui_errs)


def test_check_rendered_templates_breakout_branches(monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `check_rendered_templates` flags unescaped `</script>` and `<` regressions.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
  """
  assert check_frontend.check_rendered_templates() == []

  from ml_switcheroo.utils.doc_renderer import OpPageRenderer

  monkeypatch.setattr(
    check_frontend,
    "render_demo_html",
    lambda *_a: '<script>bad = "</script>";</script><div class="demo-header"></div>',
  )
  with mock.patch.object(OpPageRenderer, "_render_html_tabs", return_value="<span>Infix (<)</span>"):
    errs = check_frontend.check_rendered_templates()
  assert any("Unescaped </script>" in e for e in errs)
  assert any("Unescaped `<`" in e for e in errs)


def test_run_frontend_audit_and_main(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
  """Verify `run_frontend_audit` and `main` return expected exit codes and output.

  Args:
      monkeypatch: Pytest monkeypatch fixture.
      capsys: Pytest stdout/stderr capture fixture.
  """
  assert check_frontend.main() == 0
  out, _ = capsys.readouterr()
  assert "passed" in out

  monkeypatch.setattr(check_frontend, "run_frontend_audit", lambda: ["simulated failure"])
  assert check_frontend.main() == 1
  _, err = capsys.readouterr()
  assert "simulated failure" in err


def test_check_mermaid_bundle_sanitizer_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Verify `check_mermaid_bundle_sanitizer` covers missing, clean, dirty, and broken-sanitizer branches.

  Args:
      tmp_path: Pytest temporary path fixture.
      monkeypatch: Pytest monkeypatch fixture.
  """
  assert check_frontend.check_mermaid_bundle_sanitizer(None) == []
  assert check_frontend.check_mermaid_bundle_sanitizer(tmp_path / "missing.js") == []

  clean_bundle = tmp_path / "clean_mermaid.min.js"
  clean_bundle.write_text(
    "switch(x){case 6:return 24;default:break}function f(){return g()}function fast(t){return a(),t}",
    encoding="utf-8",
  )
  assert check_frontend.check_mermaid_bundle_sanitizer(clean_bundle) == []

  dirty_bundle = tmp_path / "dirty_mermaid.min.js"
  dirty_bundle.write_text("switch(x){case 6:return 24;break;default:break}", encoding="utf-8")
  dirty_errs = check_frontend.check_mermaid_bundle_sanitizer(dirty_bundle)
  assert len(dirty_errs) == 1
  assert "Unsanitized post-return statements remain" in dirty_errs[0]

  monkeypatch.setattr(check_frontend, "sanitize_mermaid_bundle", lambda raw: raw)
  broken_errs = check_frontend.check_mermaid_bundle_sanitizer(None)
  assert any("sanitize_mermaid_bundle failed" in e for e in broken_errs)
