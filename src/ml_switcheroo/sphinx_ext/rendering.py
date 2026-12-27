"""HTML Rendering logic for the WASM demo.

This module provides utility functions to construct and render the accessible,
WAI-ARIA compliant HTML interface and dropdown elements for the live ML Switcheroo
WebAssembly transpiler demo.
"""

import html
import json
import os
from collections import defaultdict
from pathlib import Path

from ml_switcheroo.config import get_framework_priority_order
from ml_switcheroo.frameworks import get_adapter
from ml_switcheroo.sphinx_ext.types import HierarchyMap

# Categorization Map based on Architecture Diagram
FRAMEWORK_GROUPS = {
  # Level 1
  "torch": "Level 1: High-Level",
  "mlx": "Level 1: High-Level",
  "tensorflow": "Level 1: High-Level",
  "keras": "Level 1: High-Level",
  # Level 2
  "jax": "Level 2: Numerics",
  "numpy": "Level 2: Numerics",
  # Level 0
  "html": "Level 0: Representations",
  "tikz": "Level 0: Representations",
  "latex_dsl": "Level 0: Representations",
  # Level 3
  "mlir": "Level 3: Standard IR",
  "stablehlo": "Level 3: Standard IR",
  "ir": "Level 3: Standard IR",
  "ml_switcheroo_ir": "Level 3: Standard IR",
  # Level 4
  "nvidia_sass": "Level 4: ASM",
  "rdna": "Level 4: ASM",
}

GROUP_ORDER = [
  "Level 1: High-Level",
  "Level 2: Numerics",
  "Level 0: Representations",
  "Level 3: Standard IR",
  "Level 4: ASM",
  "Other",
]


def _safe_inline_json(raw_json: str) -> str:
  """Escape closing script tags and HTML comment openers inside inline `<script>` JSON payloads.

  Args:
      raw_json: Serialized JSON string.

  Returns:
      Script-context-safe JSON literal string.
  """
  return raw_json.replace("</", "<\\/").replace("<!--", "<\\!--")


def render_demo_html(hierarchy: HierarchyMap, examples_json: str, tier_metadata_json: str) -> str:
  """Construct the full HTML block for the switcheroo demo.

  Args:
      hierarchy: A dictionary mapping root frameworks to their list of flavours.
      examples_json: A JSON string containing preloaded code examples.
      tier_metadata_json: A JSON string containing framework tier metadata.

  Returns:
      The fully rendered HTML block as a string.
  """
  root_dir = Path(__file__).parents[3]
  dist_dir = root_dir / "dist"
  wheel_name = "ml_switcheroo-latest-py3-none-any.whl"

  if dist_dir.exists():
    wheels = list(dist_dir.glob("*.whl"))
    if wheels:
      latest = sorted(wheels, key=os.path.getmtime)[-1]
      wheel_name = latest.name

  priority_order = get_framework_priority_order()
  available_roots = set(hierarchy.keys())

  def_source = "torch" if "torch" in available_roots else priority_order[0] if priority_order else "source_placeholder"

  if "jax" in available_roots and def_source != "jax":
    def_target = "jax"
  else:
    candidates = [fw for fw in priority_order if fw != def_source]
    def_target = candidates[0] if candidates else def_source

  primary_opts = _render_primary_options(hierarchy)
  safe_def_src = html.escape(def_source, quote=True)
  safe_def_tgt = html.escape(def_target, quote=True)

  opts_src = primary_opts.replace(f'value="{safe_def_src}"', f'value="{safe_def_src}" selected')
  opts_tgt = primary_opts.replace(f'value="{safe_def_tgt}"', f'value="{safe_def_tgt}" selected')

  src_flavours_html = _render_flavour_dropdown("src", hierarchy, def_source)
  tgt_flavours_html = _render_flavour_dropdown("tgt", hierarchy, def_target)

  safe_wheel_name = html.escape(wheel_name, quote=True)
  safe_examples = _safe_inline_json(examples_json)
  safe_tiers = _safe_inline_json(tier_metadata_json)
  safe_hierarchy = _safe_inline_json(json.dumps(hierarchy))

  return f"""
        <div id="switcheroo-wasm-root" class="switcheroo-material-card" data-wheel="{safe_wheel_name}">
            <script>
                window.SWITCHEROO_PRELOADED_EXAMPLES = {safe_examples};
                window.SWITCHEROO_FRAMEWORK_TIERS = {safe_tiers};
                window.SWITCHEROO_HIERARCHY = {safe_hierarchy};
            </script>

            <div class="demo-header">
                <div>
                    <h3 class="demo-title">Live Transpiler Demo</h3>
                    <small class="demo-subtitle">Client-side WebAssembly Engine</small>
                </div>
                <span id="engine-status" class="status-badge" role="status" aria-live="polite">Offline</span>
            </div>

            <!-- Splash Screen -->
            <div id="demo-splash" class="splash-screen">
                <p>Initialize the engine to translate code between frameworks locally.</p>
                <button type="button" id="btn-load-engine" class="md-btn md-btn-primary">
                    <span aria-hidden="true">⚡</span> Initialize Engine
                </button>
            </div>

            <div id="demo-interface" style="display:none;">

                <!-- Main Interface -->
                <div id="main-interface-content" class="active">
                    <!-- Toolbar -->
                    <div class="translate-toolbar" role="group" aria-label="Framework selection">
                        <div class="select-wrapper">
                            <select id="select-src" class="material-select" aria-label="Source framework">{opts_src}</select>
                            <div id="src-flavour-region" class="flavour-region">
                                {src_flavours_html}
                            </div>
                        </div>
                        <button type="button" id="btn-swap" class="swap-icon-btn" title="Swap Languages" aria-label="Swap source and target frameworks"><span aria-hidden="true">⇄</span></button>
                        <div class="select-wrapper">
                            <select id="select-tgt" class="material-select" aria-label="Target framework">{opts_tgt}</select>
                            <div id="tgt-flavour-region" class="flavour-region">
                                {tgt_flavours_html}
                            </div>
                        </div>
                    </div>

                    <!-- Examples -->
                    <div class="example-toolbar">
                        <label for="select-example" class="label">Load Example:</label>
                        <select id="select-example" class="material-select-sm">
                            <option value="" disabled selected>-- Select a Pattern --</option>
                        </select>
                    </div>

                    <!-- Editors -->
                    <div class="editor-grid">
                        <div class="editor-group source-group">
                            <label for="code-source" class="sr-only">Source framework code</label>
                            <textarea id="code-source" spellcheck="false" class="material-input" aria-describedby="editor-kbd-hint" placeholder="Source code...">import torch
import torch.nn as nn

class Model(nn.Module):
    def forward(self, x):
        return torch.abs(x)</textarea>
                        </div>
                        <div class="editor-group target-group">
                            <label for="code-target" class="sr-only">Translated target framework code</label>
                            <textarea id="code-target" readonly class="material-input output-bg" placeholder="Translation..."></textarea>
                        </div>
                    </div>
                    <div id="editor-kbd-hint" class="editor-kbd-hint" aria-live="polite">
                        Keyboard: <code>Tab</code> indents &middot; Press <code>Esc</code> then <code>Tab</code> to leave source editor &middot; <code>Ctrl+M</code> toggles Tab focus mode
                    </div>

                    <!-- Controls -->
                    <div class="controls-bar">
                        <button type="button" id="btn-retro" class="icon-btn" title="Matrix Mode" aria-label="Toggle Matrix CRT theme" aria-pressed="false"><span aria-hidden="true">🕶️</span></button>

                        <label class="on-device-field" title="Choose between 1:1 CST whitespace/comment preservation (default) and multi-pass compiler optimization">
                            <span>Mode:</span>
                            <select id="select-conversion-mode" class="material-select-sm">
                                <option value="preserve_trivia" selected>1:1 Preserve Whitespace &amp; Trivia (Default)</option>
                                <option value="optimized">Optimised Mode (Multi-Pass: Constant Folding, CSE, DCE, Fusion)</option>
                            </select>
                        </label>

                        <label id="opt-level-wrapper" class="on-device-field" style="display:none;" title="Multi-pass optimization level for ml-switcheroo-compiler PassManager">
                            <span>Opt Level:</span>
                            <select id="select-opt-level" class="material-select-sm">
                                <option value="O0">O0 (Canonicalization Only)</option>
                                <option value="O1">O1 (Constant Folding + DCE)</option>
                                <option value="O2" selected>O2 (Default: CSE + Fusion + Scheduling)</option>
                                <option value="O3">O3 (Aggressive: Mixed Precision + Tiling + Vectorization + SPMD)</option>
                            </select>
                        </label>

                        <label class="md-switch" title="Execute forward and backward passes on-device in-browser via zero-* and ml-switcheroo-compiler">
                            <input type="checkbox" id="chk-on-device-exec">
                            <div class="md-switch-track" aria-hidden="true">
                                <div class="md-switch-thumb"></div>
                            </div>
                            <span class="md-switch-text"><span aria-hidden="true">⚡</span> Run Fwd &amp; Bwd On-Device (<code>zero-*</code>)</span>
                        </label>

                        <label class="md-switch" title="Enable automatic distributed sharding annotations and optimizations (e.g. QKV fusions, jax.sharding)">
                            <input type="checkbox" id="chk-enable-sharding">
                            <div class="md-switch-track" aria-hidden="true">
                                <div class="md-switch-thumb"></div>
                            </div>
                            <span class="md-switch-text">Sharding</span>
                        </label>

                        <button type="button" id="btn-convert" class="md-btn md-btn-accent" disabled>Run Translation</button>
                    </div>

                    <!-- On-Device Forward & Backward Execution Config Panel -->
                    <div id="on-device-config-bar" class="on-device-config-bar" style="display:none;">
                        <div class="on-device-config-row">
                            <label class="on-device-field">
                                <span>Execution Backend:</span>
                                <select id="select-exec-backend" class="material-select-sm">
                                    <optgroup label="Web Native (In-Browser)">
                                        <option value="webgpu" selected>WebGPU (Web Native — Default)</option>
                                        <option value="wasm_simd">WASM SIMD (128-bit WebAssembly)</option>
                                        <option value="webgl">WebGL2 (Fragment Shader)</option>
                                        <option value="pyodide">Pyodide (zero-* + Compiler Evaluator)</option>
                                        <option value="auto">Auto (WebGPU &rarr; WASM &rarr; Pyodide)</option>
                                        <option value="onnx">Edge ONNX</option>
                                        <option value="stablehlo">Edge StableHLO</option>
                                    </optgroup>
                                    <optgroup label="Hardware Accelerators (ml-switcheroo-compiler)">
                                        <option value="cuda">NVIDIA CUDA / PTX</option>
                                        <option value="rocm">AMD ROCm / HIP</option>
                                        <option value="metal">Apple Metal (MSL)</option>
                                        <option value="llvm_cpp">LLVM C++</option>
                                    </optgroup>
                                    <optgroup label="Array &amp; Framework Runtimes (ml-switcheroo-compiler)">
                                        <option value="jax">JAX</option>
                                        <option value="pytorch">PyTorch</option>
                                        <option value="mlx">Apple MLX</option>
                                        <option value="tensorflow">TensorFlow</option>
                                        <option value="keras">Keras 3</option>
                                        <option value="numpy">NumPy</option>
                                        <option value="cupy">CuPy</option>
                                        <option value="dask">Dask Array</option>
                                        <option value="numba">Numba JIT</option>
                                        <option value="dpnp">Intel DPNP</option>
                                        <option value="sparse">PyData Sparse (COO)</option>
                                        <option value="awkward">Awkward Array</option>
                                        <option value="pyarrow_compute">PyArrow Compute</option>
                                        <option value="pure_python">Pure Python</option>
                                    </optgroup>
                                </select>
                            </label>
                            <label class="on-device-field">
                                <span>Input Preset:</span>
                                <select id="select-input-preset" class="material-select-sm">
                                    <option value="" selected>Auto-infer from AST</option>
                                    <option value="2, 16">MLP Batch: (2, 16)</option>
                                    <option value="2, 3, 8, 8">CNN NCHW: (2, 3, 8, 8)</option>
                                    <option value="2, 8, 32">Sequence Tokens: (2, 8, 32)</option>
                                </select>
                            </label>
                            <label class="on-device-field">
                                <span>Input Shape:</span>
                                <input type="text" id="input-tensor-shape" class="material-select-sm" placeholder="Auto (e.g. 2, 16)" value="">
                            </label>
                            <label class="on-device-field">
                                <span>DType:</span>
                                <select id="select-input-dtype" class="material-select-sm">
                                    <option value="float32" selected>float32</option>
                                    <option value="float16">float16</option>
                                    <option value="int32">int32</option>
                                </select>
                            </label>
                            <label class="on-device-field">
                                <span>Seed:</span>
                                <input type="number" id="input-random-seed" class="material-select-sm" value="42" style="width:64px;">
                            </label>
                            <label class="on-device-field">
                                <span>Loss Reduction:</span>
                                <select id="select-loss-reduction" class="material-select-sm">
                                    <option value="sum" selected>sum</option>
                                    <option value="mean">mean</option>
                                    <option value="l2">l2</option>
                                </select>
                            </label>
                        </div>
                        <div class="on-device-config-row on-device-toggles">
                            <label title="Inject inline forward shape and backward gradient L2 norm comments into target code">
                                <input type="checkbox" id="chk-inject-annotations" checked> Inline Shape/Grad Comments
                            </label>
                            <label title="Inject executable runtime shape assertions (e.g. chex.assert_shape) into target code">
                                <input type="checkbox" id="chk-inject-assertions"> Emit Shape Assertions
                            </label>
                            <label title="Synthesize explicit target-framework backward/VJP function from the autodiff LogicalGraph">
                                <input type="checkbox" id="chk-emit-bwd-code"> Emit Target Backward/VJP Code
                            </label>
                        </div>
                    </div>

                    <!-- Accessible WAI-ARIA Output Tabs -->
                    <div class="output-tabs">
                        <div class="output-tablist" role="tablist" aria-label="Translation output views">
                            <button type="button" role="tab" id="tab-trace" class="tab-label active" aria-selected="true" aria-controls="panel-trace" tabindex="0"><span class="tab-icon" aria-hidden="true">⏱️</span> Time Travel</button>
                            <button type="button" role="tab" id="tab-runtime" class="tab-label" aria-selected="false" aria-controls="panel-runtime" tabindex="-1"><span class="tab-icon" aria-hidden="true">🔬</span> Runtime &amp; Gradients</button>
                            <button type="button" role="tab" id="tab-console" class="tab-label" aria-selected="false" aria-controls="panel-console" tabindex="-1"><span class="tab-icon" aria-hidden="true">💻</span> Logs</button>
                            <button type="button" role="tab" id="tab-mermaid" class="tab-label" aria-selected="false" aria-controls="panel-mermaid" tabindex="-1"><span class="tab-icon" aria-hidden="true">🌳</span> Graph</button>
                            <button type="button" role="tab" id="tab-render" class="tab-label" aria-selected="false" aria-controls="panel-render" tabindex="-1" hidden><span class="tab-icon" aria-hidden="true">📐</span> Render</button>
                            <button type="button" role="tab" id="tab-weights" class="tab-label" aria-selected="false" aria-controls="panel-weights" tabindex="-1" hidden><span class="tab-icon" aria-hidden="true">🏋️</span> Weight Script</button>
                        </div>

                        <!-- Content: Trace & Time Travel -->
                        <div class="tab-panel active" role="tabpanel" id="panel-trace" aria-labelledby="tab-trace" tabindex="0">
                            <div class="time-travel-bar">
                                <div class="tt-controls">
                                    <button type="button" id="btn-tt-prev" class="icon-btn" title="Step Back" aria-label="Previous AST snapshot" disabled><span aria-hidden="true">⏪</span></button>
                                    <input type="range" id="tt-slider" min="0" max="0" value="0" class="tt-slider" aria-label="AST snapshot timeline" disabled>
                                    <button type="button" id="btn-tt-next" class="icon-btn" title="Step Forward" aria-label="Next AST snapshot" disabled><span aria-hidden="true">⏩</span></button>
                                </div>
                                <div class="tt-info">
                                    <span id="tt-phase-label" class="tt-phase" role="status" aria-live="polite">Waiting...</span>
                                </div>
                                <details class="tt-config">
                                    <summary>Pipeline Config</summary>
                                    <div class="tt-config-menu">
                                        <div class="tt-config-item">
                                            <label title="Enable Strict Mode (Fail on unknown symbols)">
                                                <input type="checkbox" id="chk-strict-mode"> Strict Mode
                                            </label>
                                        </div>
                                        <div class="tt-config-item">
                                            <label title="Enable Import Fixer logic (Pruning/Injection)">
                                                <input type="checkbox" id="chk-opt-imports" checked> Import Fixer
                                            </label>
                                        </div>
                                        <div class="tt-config-item">
                                            <label title="Enable Graph Fusion/Optimization (Experimental)">
                                                <input type="checkbox" id="chk-opt-graph"> Graph Opt
                                            </label>
                                        </div>
                                    </div>
                                </details>
                            </div>
                            <div id="trace-visualizer" class="trace-container"></div>
                        </div>

                        <!-- Content: Runtime & Gradients -->
                        <div class="tab-panel" role="tabpanel" id="panel-runtime" aria-labelledby="tab-runtime" tabindex="0" hidden>
                            <div id="runtime-summary-badges" class="runtime-summary-badges">
                                <em class="muted-placeholder">Enable "⚡ Run Fwd &amp; Bwd On-Device" and click Run Translation to inspect forward shapes and backward gradients.</em>
                            </div>
                            <div id="runtime-impasse-card" class="runtime-impasse-card" style="display:none;"></div>
                            <div id="runtime-telemetry-table" class="runtime-telemetry-table"></div>
                            <div id="runtime-param-grads-table" class="runtime-param-grads-table"></div>
                            <div id="runtime-ir-inspector" class="runtime-ir-inspector" style="display:none;">
                                <div class="runtime-ir-inspector-header">
                                    <h4>Shared <code>ml-switcheroo-ir</code> &amp; Autodiff Graph Inspector</h4>
                                    <label for="select-ir-inspector-view" class="sr-only">Select IR or autodiff inspector view</label>
                                    <select id="select-ir-inspector-view" class="material-select-sm" aria-label="Select IR or autodiff inspector view">
                                        <option value="forward_ir_python" selected>Forward LogicalGraph (ml-switcheroo-ir Python)</option>
                                        <option value="backward_ir_python">Backward VJP LogicalGraph (ml-switcheroo-ir Python)</option>
                                        <option value="synthesized_backward_code">Synthesized Target Backward/VJP Code</option>
                                        <option value="backend_kernel">Emitted Backend Kernel (WebGPU / WASM / CUDA / Metal / ...)</option>
                                        <option value="backward_mermaid">Backward Autodiff Mermaid DAG</option>
                                    </select>
                                </div>
                                <pre id="runtime-ir-inspector-code" class="runtime-ir-inspector-code" tabindex="0"></pre>
                            </div>
                        </div>

                        <!-- Content: Console -->
                        <div class="tab-panel" role="tabpanel" id="panel-console" aria-labelledby="tab-console" tabindex="0" hidden>
                            <pre id="console-output" role="log" aria-live="polite" tabindex="0">Waiting for engine...</pre>
                        </div>

                        <!-- Content: Mermaid -->
                        <div class="tab-panel" role="tabpanel" id="panel-mermaid" aria-labelledby="tab-mermaid" tabindex="0" hidden>
                            <div id="ast-mermaid-target" class="mermaid-target-box" role="region" aria-label="AST Graph Diagram">
                                <em class="muted-placeholder">Run a translation to generate the AST graph.</em>
                            </div>
                        </div>

                        <!-- Content: Render (TikZ / HTML) -->
                        <div class="tab-panel" role="tabpanel" id="panel-render" aria-labelledby="tab-render" tabindex="0" hidden>
                            <div id="tikz-output-container" class="tikz-container" role="region" aria-label="Visual Model Diagram">
                                <em class="muted-placeholder">Select 'TikZ' or 'HTML' as target framework and run translation.</em>
                            </div>
                        </div>

                        <!-- Content: Weight Script -->
                        <div class="tab-panel" role="tabpanel" id="panel-weights" aria-labelledby="tab-weights" tabindex="0" hidden>
                            <div class="weight-script-container">
                                <label for="code-weights" class="sr-only">Generated weight migration script</label>
                                <textarea id="code-weights" readonly class="material-input output-bg" placeholder="Migration script will appear here..."></textarea>
                            </div>
                        </div>
                    </div>
                </div>

            </div>
        </div>
        """


def _render_primary_options(hierarchy: HierarchyMap) -> str:
  """Render the top-level `<option>` elements for root frameworks.

  Organizes frameworks into `<optgroup>` categories based on their semantic level.

  Args:
      hierarchy: A dictionary mapping root frameworks to their list of flavours.

  Returns:
      An HTML string containing grouped option elements.
  """
  grouped: dict[str, list[str]] = defaultdict(list)

  priorities = get_framework_priority_order()
  roots = list(hierarchy.keys())
  sorted_roots = sorted(roots, key=lambda x: priorities.index(x) if x in priorities else 999)

  for root in sorted_roots:
    group_name = FRAMEWORK_GROUPS.get(root, "Other")
    grouped[group_name].append(root)

  html_parts: list[str] = []

  for group_name in GROUP_ORDER:
    if group_name not in grouped:
      continue

    members = grouped[group_name]
    safe_group = html.escape(group_name, quote=True)
    html_parts.append(f'<optgroup label="{safe_group}">')
    for root in members:
      adapter = get_adapter(root)
      raw_label = str(adapter.display_name) if adapter is not None and adapter.display_name else root.capitalize()
      safe_root = html.escape(root, quote=True)
      safe_label = html.escape(raw_label, quote=True)
      html_parts.append(f'<option value="{safe_root}">{safe_label}</option>')
    html_parts.append("</optgroup>")

  return "\n".join(html_parts)


def _render_flavour_dropdown(side: str, hierarchy: HierarchyMap, active_root: str) -> str:
  """Render the secondary dropdown for Framework Flavours.

  Emits active options cleanly without relying on `<option style="display:none">`
  (which Safari/WebKit ignores), while carrying `data-parent` metadata.

  Args:
      side: The interface side, typically `"src"` (source) or `"tgt"` (target).
      hierarchy: A dictionary mapping root frameworks to their list of flavours.
      active_root: The active framework root whose flavours are initially visible.

  Returns:
      An HTML string containing the secondary dropdown element.
  """
  children = list(hierarchy.get(active_root, []))
  if children and active_root == "jax" and all(c.get("key") != "" for c in children):
    children = [{"key": "", "label": "None (JAX Core — No Framework)"}, *children]
  style = "display:inline-block;" if children else "display:none;"
  aria_lbl = "Source framework flavour" if side == "src" else "Target framework flavour"
  safe_side = html.escape(side, quote=True)

  opts: list[str] = []
  if not children:
    opts.append('<option value="" disabled selected data-parent="">No Flavours</option>')
  else:
    safe_parent = html.escape(active_root, quote=True)
    for i, child in enumerate(children):
      sel = " selected" if i == 0 else ""
      safe_key = html.escape(child["key"], quote=True)
      safe_label = html.escape(child["label"], quote=True)
      opts.append(f'<option value="{safe_key}" data-parent="{safe_parent}"{sel}>{safe_label}</option>')

  return f"""
        <select id="{safe_side}-flavour" class="material-select-sm flavour-select" aria-label="{aria_lbl}" style="{style}">
            {"".join(opts)}
        </select>
        """
