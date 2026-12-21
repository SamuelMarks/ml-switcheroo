"""Documentation Page Renderer.

This module converts the dictionary View Model (produced by `DocContextBuilder`)
into final ReStructuredText (RST) content. It embeds WAI-ARIA compliant HTML/CSS/JS
logic to create an interactive, keyboard-accessible "Vertical Tabs" layout for
displaying framework variants side-by-side.
"""

import html
import re
import textwrap
import typing

from ml_switcheroo.enums import RuntimeTensorOrValue


class OpPageRenderer:
  """Render RST/HTML for a single Operation documentation page."""

  def _sanitize_description(self, desc: str) -> str:
    """Sanitize operation description for ReStructuredText safety.

    Escapes unescaped asterisks and trailing identifier underscores outside
    of code/math backticks, escapes targetless backtick hyperlink suffixes,
    and ensures balanced backticks.

    Args:
        desc: Raw description string.

    Returns:
        Sanitized description string safe for RST rendering.
    """
    if not desc:
      return desc
    if desc.count("`") % 2 != 0:
      desc = desc + "`"
    parts = desc.split("`")
    for i in range(0, len(parts), 2):
      parts[i] = re.sub(r"(?<!\\)\*", r"\*", parts[i])
      parts[i] = re.sub(r"(\w)_(?=\s|$|[.,;:!?)])", r"\1\\_", parts[i])
    sanitized = "`".join(parts)
    if ".. _" not in desc:
      sanitized = re.sub(r"`_(?=\s|$|[.,;:!?)])", r"`\\_", sanitized)
    return sanitized

  def _slugify_id(self, raw_value: str) -> str:
    """Convert an arbitrary framework key or display name into a valid HTML5 ID token.

    Args:
        raw_value: Raw framework identifier or display label.

    Returns:
        Whitespace-free ASCII slug safe for HTML `id` and ARIA IDREF attributes.
    """
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_value).strip("-")
    return slug if slug else "fw"

  def render_rst(self, context: typing.Mapping[str, RuntimeTensorOrValue]) -> str:
    """Generate the full .rst content for the operation.

    Args:
        context: View Model dict containing name, description, args, and variants.

    Returns:
        str: ReStructuredText source string.
    """
    op_name = str(context["name"])
    raw_desc = context.get("description", "")
    desc = self._sanitize_description(str(raw_desc) if isinstance(raw_desc, str) else "")
    raw_args = context["args"]
    args = raw_args if isinstance(raw_args, list) else []
    raw_variants = context.get("variants", [])
    variants = [v for v in raw_variants if isinstance(v, dict)] if isinstance(raw_variants, list) else []

    # 1. Header Block (escape trailing underscore so Docutils does not treat e.g. Abs_ as a link)
    rst_title = f"{op_name[:-1]}\\_" if op_name.endswith("_") else op_name
    underline = "=" * len(rst_title)
    rst = [
      rst_title,
      underline,
      "",
      desc,
      "",
    ]

    # 2. Signature Block
    if args:
      rst.append("**Abstract Signature:**")
      rst.append("")
      args_str = ", ".join(
        [(a if isinstance(a, str) else str(a.get("name", "")) if isinstance(a, dict) else "") for a in args]
      )
      rst.append(f"``{op_name}({args_str})``")
      rst.append("")

    # 3. Variants (Interactive Accessible HTML Block)
    if variants:
      rst.append(".. raw:: html")
      rst.append("")
      html_block = self._render_html_tabs(variants)
      indented_html = textwrap.indent(html_block, "    ")
      rst.append(indented_html)
      rst.append("")
    else:
      rst.append("*No implementations mapped.*")

    return "\n".join(rst)

  def _render_html_tabs(self, variants: typing.Sequence[typing.Mapping[str, RuntimeTensorOrValue]]) -> str:
    """Generate WAI-ARIA compliant HTML structure for the vertical tabs UI.

    Args:
        variants: Sequence of framework variant dictionaries.

    Returns:
        str: HTML block string.
    """
    nav_buttons: list[str] = []
    panes: list[str] = []

    for idx, v in enumerate(variants):
      is_first = idx == 0
      active_cls = " active" if is_first else ""
      aria_selected = "true" if is_first else "false"
      tab_index = "0" if is_first else "-1"
      hidden_attr = "" if is_first else " hidden"

      raw_fw = str(v["framework"])
      key_val = v.get("key")
      raw_key = key_val if isinstance(key_val, str) and key_val else raw_fw
      raw_api = str(v["api"])
      raw_impl = str(v.get("implementation_type", "Unknown"))
      link = v.get("doc_url")

      slug = self._slugify_id(raw_key)
      tab_id = f"op-tab-{slug}-{idx}"
      panel_id = f"op-panel-{slug}-{idx}"

      fw_escaped = html.escape(raw_fw, quote=True)
      api_escaped = html.escape(raw_api, quote=True)
      impl_escaped = html.escape(raw_impl, quote=True)

      btn = (
        f'<button type="button" role="tab" id="{tab_id}" class="op-tab-btn{active_cls}" '
        f'aria-selected="{aria_selected}" aria-controls="{panel_id}" tabindex="{tab_index}" '
        f"onclick=\"openOpTab(event, '{panel_id}')\">{fw_escaped}</button>"
      )
      nav_buttons.append(btn)

      details: list[str] = [
        f"<h4>{fw_escaped}</h4>",
        f'<div class="op-detail-row"><span class="label">API:</span> <code>{api_escaped}</code></div>',
        f'<div class="op-detail-row"><span class="label">Strategy:</span> <span>{impl_escaped}</span></div>',
      ]

      if isinstance(link, str) and link:
        safe_link = html.escape(link, quote=True)
        aria_doc = html.escape(
          f"Official {raw_fw} documentation for {raw_api} (opens in new tab)",
          quote=True,
        )
        details.append(
          f'<div class="op-detail-row"><a href="{safe_link}" target="_blank" rel="noopener noreferrer" '
          f'class="op-doc-link" aria-label="{aria_doc}">Official Docs <span aria-hidden="true">↗</span></a></div>'
        )

      pane = (
        f'<div role="tabpanel" id="{panel_id}" aria-labelledby="{tab_id}" tabindex="0" '
        f'class="op-tab-pane{active_cls}"{hidden_attr}>{"".join(details)}</div>'
      )
      panes.append(pane)

    return f"""
<div class="op-tabs-container">
  <div class="op-tabs-nav" role="tablist" aria-label="Framework implementations" aria-orientation="vertical">
    {"".join(nav_buttons)}
  </div>
  <div class="op-tabs-content">
    {"".join(panes)}
  </div>
</div>
"""
