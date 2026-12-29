"""Importer for AMD RDNA / AMDGCN ISA Reference Documentation (HTML).

Parses official AMD RDNA2 / RDNA3 / RDNA4 ISA reference HTML tables to extract
instruction mnemonics (`v_*`, `s_*`, `ds_*`, `global_*`) and descriptions, normalizing
them into ML-Switcheroo Abstract Operation definitions (`Add`, `Mul`, `MatMul`, etc.)
symmetrically to `NvidiaSassSpecImporter`.
"""

from __future__ import annotations

import re
import typing
from html.parser import HTMLParser
from pathlib import Path

from typing_extensions import override

from ml_switcheroo.utils.console import log_error, log_info, log_success

if typing.TYPE_CHECKING:
  from ml_switcheroo.core.monad import CompileM
  from ml_switcheroo.errors import SwitcherooDomainError

_RDNA_MNEMONIC_RE = re.compile(r"^(?:v|s|ds|global|flat|buffer)_[a-z0-9_]+$", re.IGNORECASE)


class AmdRdnaHtmlParser(HTMLParser):
  """State-machine HTML parser extracting AMD RDNA ISA instruction tables.

  Attributes:
      in_table: Whether parser is currently inside a `<table>` element (`bool`).
      in_tbody: Whether parser is currently inside a `<tbody>` element (`bool`).
      in_row: Whether parser is currently inside a `<tr>` element (`bool`).
      in_cell: Whether parser is currently inside a `<td>` element (`bool`).
      current_row_cells: Accumulated cell strings for the active table row (`list[str]`).
      extracted_ops: Extracted `(lowercase_mnemonic, description)` pairs (`list[tuple[str, str]]`).
      cell_buffer: Character accumulator for the active `<td>` element (`str`).
  """

  def __init__(self) -> None:
    """Initialize the HTML parser state machine and table buffers."""
    super().__init__()
    self.in_table: bool = False
    self.in_tbody: bool = False
    self.in_row: bool = False
    self.in_cell: bool = False
    self.current_row_cells: list[str] = []
    self.extracted_ops: list[tuple[str, str]] = []
    self.cell_buffer: str = ""

  @override
  def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
    """Track entry into `<table>`, `<tbody>`, `<tr>`, and `<td>` elements.

    Args:
        tag: HTML tag name.
        attrs: HTML attribute `(name, value)` pairs.
    """
    _ = attrs
    if tag == "table":
      self.in_table = True
    elif tag == "tbody" and self.in_table:
      self.in_tbody = True
    elif tag == "tr" and (self.in_tbody or self.in_table):
      self.in_row = True
      self.current_row_cells = []
    elif tag == "td" and self.in_row:
      self.in_cell = True
      self.cell_buffer = ""

  @override
  def handle_endtag(self, tag: str) -> None:
    """Finalize cells and record valid RDNA `(mnemonic, description)` rows.

    Args:
        tag: Closing HTML tag name.
    """
    if tag == "td" and self.in_cell:
      self.in_cell = False
      clean_text = " ".join(self.cell_buffer.split())
      self.current_row_cells.append(clean_text)
    elif tag == "tr" and self.in_row:
      self.in_row = False
      if len(self.current_row_cells) >= 2:
        raw_op = self.current_row_cells[0].strip()
        desc = self.current_row_cells[1].strip()
        if raw_op and desc and _RDNA_MNEMONIC_RE.match(raw_op) is not None:
          self.extracted_ops.append((raw_op.lower(), desc))
    elif tag == "tbody":
      self.in_tbody = False
    elif tag == "table":
      self.in_table = False

  @override
  def handle_data(self, data: str) -> None:
    """Append character data inside active `<td>` cells.

    Args:
        data: Character text inside an HTML element.
    """
    if self.in_cell:
      self.cell_buffer += data


class AmdRdnaSpecImporter:
  """Facade for importing, parsing, and normalizing AMD RDNA ISA HTML specifications."""

  _DIRECT_MNEMONIC_MAP: typing.ClassVar[dict[str, str]] = {
    "v_add_f32": "Add",
    "v_sub_f32": "Sub",
    "v_mul_f32": "Mul",
    "v_fmac_f32": "FusedMultiplyAdd",
    "v_fma_f32": "FusedMultiplyAdd",
    "v_max_f32": "Max",
    "v_max_num_f32": "Max",
    "v_min_f32": "Min",
    "v_min_num_f32": "Min",
    "v_exp_f32": "Exp2",
    "v_log_f32": "Log2",
    "v_rcp_f32": "Reciprocal",
    "v_rsq_f32": "Rsqrt",
    "v_sqrt_f32": "Sqrt",
    "v_wmma_f32_16x16x16_f16": "MatMul",
    "v_wmma_f32_16x16x16_bf16": "MatMul",
    "v_permlane16_b32": "WavePermute",
  }

  _DESCRIPTION_MAP: typing.ClassVar[tuple[tuple[str, str], ...]] = (
    ("floating-point add", "Add"),
    ("fp32 add", "Add"),
    ("floating-point subtract", "Sub"),
    ("fp32 subtract", "Sub"),
    ("floating-point multiply", "Mul"),
    ("fp32 multiply", "Mul"),
    ("fused multiply-add", "FusedMultiplyAdd"),
    ("wave matrix multiply-accumulate", "MatMul"),
    ("matrix multiply", "MatMul"),
    ("reciprocal square root", "Rsqrt"),
    ("reciprocal", "Reciprocal"),
    ("base-2 exponent", "Exp2"),
    ("base-2 logarithm", "Log2"),
    ("bitwise and", "BitwiseAnd"),
    ("bitwise xor", "BitwiseXor"),
    ("lane permute", "WavePermute"),
  )

  def parse_file(self, html_path: Path) -> dict[str, dict[str, str]]:
    """Parse an HTML file containing AMD RDNA ISA documentation.

    Args:
        html_path: Path to the `.html` file containing AMD RDNA documentation.

    Returns:
        Dictionary mapping abstract operation names (or `PascalCase` mnemonics) to `{'api': mnemonic}`.
    """
    if not html_path.exists():
      log_error(f"File not found: {html_path}")
      return {}

    log_info(f"Parsing AMD RDNA Spec: {html_path.name}...")

    try:
      content = html_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
      content = html_path.read_text(encoding="latin-1")

    parser = AmdRdnaHtmlParser()
    parser.feed(content)

    mappings: dict[str, dict[str, str]] = {}
    for opcode, desc in parser.extracted_ops:
      abstract_id = self._infer_abstract_op(opcode, desc)
      key = abstract_id if abstract_id is not None else "".join(part.capitalize() for part in opcode.split("_"))
      entry = {"api": opcode, "_description": desc}
      if key in mappings:
        prev_api = mappings[key]["api"]
        if ("_f32" in opcode and "_f32" not in prev_api) or (
          "f32" in desc.lower() and "f32" not in mappings[key]["_description"].lower()
        ):
          mappings[key] = entry
      else:
        mappings[key] = entry

    log_success(f"Extracted {len(mappings)} AMD RDNA instructions.")
    return {k: {"api": v["api"]} for k, v in mappings.items()}

  def parse_file_monadic(
    self,
    html_path: Path,
  ) -> "CompileM[None, dict[str, dict[str, str]], SwitcherooDomainError]":
    """Parse AMD RDNA HTML specification inside `CompileM[None, dict[str, dict[str, str]], SwitcherooDomainError]`.

    Args:
        html_path: Path to the `.html` file containing AMD RDNA documentation.

    Returns:
        `CompileM` yielding extracted instruction mappings or failing with `SemanticLookupFault`.
    """
    from ml_switcheroo.core.monad import CompileM
    from ml_switcheroo.errors import SemanticLookupFault

    if not html_path.exists():
      return CompileM.fail(
        SemanticLookupFault(
          op_or_api=str(html_path),
          framework="rdna",
          detail=f"AMD RDNA HTML specification not found: {html_path}",
        )
      )
    return CompileM.pure(self.parse_file(html_path))

  def _infer_abstract_op(self, opcode: str, desc: str) -> str | None:
    """Derive the canonical Abstract Operation ID from an RDNA mnemonic and description.

    Args:
        opcode: Lowercase RDNA opcode string (e.g. `'v_add_f32'`, `'v_wmma_f32_16x16x16_f16'`).
        desc: Instruction description text.

    Returns:
        Matched Abstract Operation string or `None`.
    """
    base = opcode[:-4] if opcode.endswith(("_e32", "_e64", "_dpp")) else opcode
    direct = self._DIRECT_MNEMONIC_MAP.get(base)
    if direct is not None:
      return direct

    desc_low = desc.lower()
    if "convert" in desc_low and "integer" in desc_low and ("fp32" in desc_low or "float" in desc_low):
      flt_pos = desc_low.find("fp32") if "fp32" in desc_low else desc_low.find("float")
      return "CastFloat" if desc_low.find("integer") < flt_pos else "CastInt"

    for pattern, abstract_name in self._DESCRIPTION_MAP:
      if pattern in desc_low:
        return abstract_name

    return None
