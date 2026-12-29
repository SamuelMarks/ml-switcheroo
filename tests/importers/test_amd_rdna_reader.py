"""Comprehensive unit tests for `ml_switcheroo.importers.amd_rdna_reader` (100% branch coverage)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from ml_switcheroo_ir import Err, Ok

from ml_switcheroo.importers import AmdRdnaHtmlParser, AmdRdnaSpecImporter


def test_amd_rdna_spec_importer_html_monadic_and_fallbacks(tmp_path: Path) -> None:
  """Verify `AmdRdnaSpecImporter.parse_file`, `parse_file_monadic`, latin-1 fallback, and conflict resolution.

  Args:
      tmp_path: Pytest temporary directory fixture.
  """
  importer = AmdRdnaSpecImporter()
  missing = tmp_path / "missing_rdna.html"
  assert importer.parse_file(missing) == {}
  missing_m = importer.parse_file_monadic(missing).run(None).outcome
  assert isinstance(missing_m, Err)

  html_doc = """
  <html>
  <body>
    <table>
      <tbody>
        <tr><td>Mnemonic</td><td>Description</td></tr>
        <tr><td>s_add_i32</td><td>FP32 Add integer fallback</td></tr>
        <tr><td>v_add_f32_e32</td><td>Floating-point add two VGPRs (FP32)</td></tr>
        <tr><td>v_mul_f32</td><td>FP32 multiply</td></tr>
        <tr><td>v_wmma_f32_16x16x16_f16</td><td>Wave matrix multiply-accumulate</td></tr>
        <tr><td>v_custom_cvt_i2f</td><td>Convert integer to FP32</td></tr>
        <tr><td>v_custom_cvt_f2i</td><td>Convert FP32 to integer</td></tr>
        <tr><td>v_custom_xor</td><td>Bitwise XOR operation</td></tr>
        <tr><td>ds_swizzle_b32</td><td>Unmapped custom LDS swizzle</td></tr>
        <tr><td>ds_swizzle_b32</td><td>Unmapped custom LDS swizzle non-f32</td></tr>
        <tr><td>ds_swizzle_b32</td><td>Unmapped custom LDS swizzle f32</td></tr>
        <tr><td>NOT A MNEMONIC</td><td>Ignored invalid row</td></tr>
        <tr><td>only_one_col</td></tr>
      </tbody>
    </table>
  </body>
  </html>
  """
  html_file = tmp_path / "rdna_isa.html"
  html_file.write_text(html_doc, encoding="utf-8")

  res = importer.parse_file(html_file)
  assert res["Add"]["api"] == "v_add_f32_e32"
  assert res["Mul"]["api"] == "v_mul_f32"
  assert res["MatMul"]["api"] == "v_wmma_f32_16x16x16_f16"
  assert res["CastFloat"]["api"] == "v_custom_cvt_i2f"
  assert res["CastInt"]["api"] == "v_custom_cvt_f2i"
  assert res["BitwiseXor"]["api"] == "v_custom_xor"
  assert res["DsSwizzleB32"]["api"] == "ds_swizzle_b32"

  ok_m = importer.parse_file_monadic(html_file).run(None).outcome
  assert isinstance(ok_m, Ok)
  assert "MatMul" in ok_m.value

  # Exercise UnicodeDecodeError -> latin-1 fallback and table without <tbody>
  no_tbody = "<table><tr><td>v_sub_f32</td><td>Floating-point subtract</td></tr></table>"
  parser = AmdRdnaHtmlParser()
  parser.feed("<p>outside cell</p>" + no_tbody)
  assert parser.extracted_ops == [("v_sub_f32", "Floating-point subtract")]

  latin_path = tmp_path / "latin_rdna.html"
  latin_path.write_bytes(b"\xff" + no_tbody.encode("latin-1"))
  with patch.object(Path, "read_text", side_effect=[UnicodeDecodeError("utf-8", b"", 0, 1, "bad"), no_tbody]) as m_rd:
    res_lat = importer.parse_file(latin_path)
    assert res_lat["Sub"]["api"] == "v_sub_f32"
    assert m_rd.call_count == 2
