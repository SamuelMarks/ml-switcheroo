/**
 * @fileoverview Client-side controller for the ml-switcheroo WASM & On-Device interactive demo.
 *
 * Capabilities:
 * - Pyodide Engine Management (WASM) + `wheels.json` (`zero-*` & `ml-switcheroo-compiler` installation).
 * - On-Device Forward & Backward Pass execution (Pyodide `zero-*`, WebGPU WGSL, and WASM SIMD).
 * - Accessible CodeMirror Editors (WCAG 2.1.2 `Esc` + `Ctrl+M` Tab-escape), WAI-ARIA Output Tabs,
 *   Trace Graph Visualization, Weight Script Generation, sandboxed HTML/TikZ rendering, and Time Travel.
 */

// Global State
let pyodide = null;
let srcEditor = null;
let tgtEditor = null;
let weightEditor = null;
let EXAMPLES = {};
let FW_TIERS = {};
let HIERARCHY = {};
let tikzLoaded = false;
let timeTravel = null;
let latestRuntimeTrace = null;
let tabMovesFocusPersistently = false;
let escapeUnlockedTabOnce = false;

const DEFAULT_TIKZJAX_URL = "https://tikzjax.com/v1/tikzjax.js";

/**
 * Python bridge script executed inside Pyodide to run `ASTEngine`, on-device
 * forward/backward tracing, and weight script generation.
 */
const PYTHON_BRIDGE = `
import json
import traceback
import pathlib
import sys
from pydantic import BaseModel
from rich.console import Console
from ml_switcheroo.core.engine import ASTEngine
from ml_switcheroo.config import (
    ConversionMode,
    ExecutionBackend,
    LossReduction,
    OptimizationLevel,
    RuntimeConfig,
    parse_input_shapes_string,
)
from ml_switcheroo.semantics.manager import SemanticsManager
from ml_switcheroo.utils.console import set_console

class BridgePayload(BaseModel):
    source_code: str = ""
    src_fw: str = "torch"
    tgt_fw: str = "jax"
    src_flavour: str | None = None
    tgt_flavour: str | None = None
    conversion_mode: str = "preserve_trivia"
    opt_level: str = "O2"
    strict_mode: bool = False
    enable_sharding: bool = False
    enable_graph_opt: bool = False
    enable_import_fixer: bool = True
    enable_on_device: bool = False
    exec_backend: str = "webgpu"
    input_shape: str = ""
    input_dtype: str = "float32"
    random_seed: int = 42
    loss_reduction: str = "sum"
    inject_annotations: bool = True
    inject_assertions: bool = False
    emit_bwd_code: bool = False
    observed_shapes: dict[str, list[int]] | None = None

process_log = Console(record=True, force_terminal=False, width=120)
set_console(process_log)

response = {}

try:
    if "GLOBAL_SEMANTICS" not in globals():
        GLOBAL_SEMANTICS = SemanticsManager()
    semantics = GLOBAL_SEMANTICS
    payload = BridgePayload.model_validate_json(js_bridge_payload_json)

    src_flavour = payload.src_flavour if payload.src_flavour else None
    tgt_flavour = payload.tgt_flavour if payload.tgt_flavour else None

    real_source = src_flavour if src_flavour else payload.src_fw
    real_target = tgt_flavour if tgt_flavour else payload.tgt_fw

    raw_mode = payload.conversion_mode or "preserve_trivia"
    raw_opt_level = payload.opt_level or "O2"
    opt_graph = (raw_mode == "optimized") or payload.enable_graph_opt

    config = RuntimeConfig(
        source_framework=payload.src_fw,
        target_framework=payload.tgt_fw,
        source_flavour=src_flavour,
        target_flavour=tgt_flavour,
        strict_mode=payload.strict_mode,
        mode=ConversionMode(raw_mode),
        opt_level=OptimizationLevel(raw_opt_level),
        enable_graph_optimization=opt_graph,
        enable_import_fixer=payload.enable_import_fixer,
        enable_sharding=payload.enable_sharding,
        enable_on_device_execution=payload.enable_on_device,
        execution_backend=ExecutionBackend(payload.exec_backend or "webgpu"),
        input_shapes=parse_input_shapes_string(payload.input_shape),
        input_dtype=payload.input_dtype or "float32",
        random_seed=payload.random_seed,
        loss_reduction=LossReduction(payload.loss_reduction or "sum"),
        inject_runtime_annotations=payload.inject_annotations,
        inject_shape_assertions=payload.inject_assertions,
        emit_backward_code=payload.emit_bwd_code,
        observed_runtime_shapes=payload.observed_shapes,
    )

    print(f"Running AST Engine ({real_source} -> {real_target})...")
    engine = ASTEngine(semantics=semantics, config=config)
    result = engine.run(payload.source_code)

    if result.success:
        print("Transpilation successful.")
    else:
        print("Transpilation failed with errors.")

    weight_script_code = ""
    ir_targets = {"mlir", "stablehlo", "tikz", "latex_dsl", "html"}

    if result.success and real_target not in ir_targets:
        try:
            f_src = pathlib.Path("/tmp/src_model.py")
            f_src.write_text(payload.source_code, encoding="utf-8")
            f_out = pathlib.Path("/tmp/migration_script.py")

            from ml_switcheroo.cli.handlers.convert_weights import WeightScriptGenerator

            wgen = WeightScriptGenerator(semantics, config)
            success = wgen.generate(f_src, f_out)

            if success and f_out.exists():
                weight_script_code = f_out.read_text(encoding="utf-8")
        except Exception as e:
            print(f"Weight Gen Error: {e}")

    response = {
        "code": result.code,
        "logs": process_log.export_text(),
        "is_success": result.success,
        "errors": result.errors,
        "trace_events": result.trace_events,
        "weight_script": weight_script_code,
        "runtime_trace": result.runtime_trace.model_dump() if result.runtime_trace else None,
    }
except Exception as e:
    err_str = traceback.format_exc()
    combined_logs = "\\n".join([process_log.export_text(), f"CRITICAL PYTHON ERROR: {e}", err_str])
    response = {
        "code": "",
        "logs": combined_logs,
        "is_success": False,
        "errors": [str(e)],
        "trace_events": [],
        "weight_script": "",
        "runtime_trace": None,
    }

json_output = json.dumps(response)
`;

/**
 * Escapes arbitrary strings for safe HTML interpolation.
 *
 * @param {unknown} raw - Raw value to escape.
 * @returns {string} HTML-entity-escaped string.
 */
function escapeHtml(raw) {
    return String(raw ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

/**
 * Resolves a relative `_static/` asset filename against Sphinx 8 `data-content_root`
 * (with fallback to legacy `DOCUMENTATION_OPTIONS.URL_ROOT`).
 *
 * @param {string} filename - Asset filename inside `_static/`.
 * @returns {string} Resolved URL path to the static asset.
 */
function getStaticPath(filename) {
    const htmlRoot = document.documentElement
        ? document.documentElement.getAttribute("data-content_root")
        : null;
    const legacyRoot = (typeof DOCUMENTATION_OPTIONS !== "undefined" && DOCUMENTATION_OPTIONS.URL_ROOT)
        ? DOCUMENTATION_OPTIONS.URL_ROOT
        : null;
    const root = htmlRoot || legacyRoot || "./";
    const safeRoot = root.endsWith("/") ? root : `${root}/`;
    return `${safeRoot}_static/${filename}`;
}

/**
 * Initializes the Pyodide WASM environment and installs `ml_switcheroo`,
 * `ml_switcheroo_compiler`, and bundled `zero-*` wheels from `_static/wheels.json`.
 *
 * @returns {Promise<void>} Resolves when engine initialization finishes.
 */
async function initEngine() {
    const rootEl = document.getElementById("switcheroo-wasm-root");
    const statusEl = document.getElementById("engine-status");
    const btnLoad = document.getElementById("btn-load-engine");
    const splashEl = document.getElementById("demo-splash");
    const interfaceEl = document.getElementById("demo-interface");
    if (!rootEl || !statusEl || !btnLoad || !splashEl || !interfaceEl) return;

    const wheelName = rootEl.dataset.wheel || "ml_switcheroo-0.0.6-py3-none-any.whl";

    statusEl.textContent = "Downloading...";
    statusEl.className = "status-badge status-loading";
    rootEl.setAttribute("aria-busy", "true");
    btnLoad.disabled = true;

    try {
        if (!window.loadPyodide) {
            await loadScript("https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.js");
        }
        if (!pyodide) pyodide = await loadPyodide();

        if (!tikzLoaded) {
            const localTikzUrl = getStaticPath("tikzjax/tikzjax.js");
            try {
                await loadScript(localTikzUrl);
                tikzLoaded = true;
            } catch (_tiErr) {
                try {
                    await loadScript(DEFAULT_TIKZJAX_URL);
                    tikzLoaded = true;
                } catch (_cdnErr) {
                    tikzLoaded = false;
                }
            }
        }

        const isInstalled = pyodide.runPython(`
import importlib.util
importlib.util.find_spec("ml_switcheroo") is not None
        `);

        if (!isInstalled) {
            statusEl.textContent = "Fetching Requirements...";
            await pyodide.loadPackage("micropip");
            const micropip = pyodide.pyimport("micropip");

            try {
                const reqRes = await fetch(getStaticPath("requirements.txt"));
                if (reqRes.ok) {
                    const reqText = await reqRes.text();
                    const reqs = reqText.split(/\r?\n/)
                        .map((l) => l.trim())
                        .filter((l) => l && !l.startsWith("#") && !l.includes("git+"))
                        .map((l) => {
                            if (l.includes(" @ ")) {
                                const parts = l.split(" @ ");
                                const spec = parts[1].trim().split(";")[0].trim();
                                if (!spec.startsWith("http")) {
                                    const url = new URL(getStaticPath(spec), window.location.href).href;
                                    return `${parts[0]} @ ${url}`;
                                } else if (spec.includes("github.com") && spec.includes(".whl")) {
                                    const filename = spec.split("/").pop().split("?")[0];
                                    const url = new URL(getStaticPath(filename), window.location.href).href;
                                    return `${parts[0]} @ ${url}`;
                                }
                            }
                            return l;
                        });
                    await micropip.install("numpy");
                    for (const req of reqs) {
                        try {
                            if (req.includes(".whl") || req.includes(" @ ")) {
                                await micropip.install(req, false, false);
                            } else {
                                await micropip.install(req);
                            }
                        } catch (_reqErr) {
                            try {
                                await micropip.install(req, false, false);
                            } catch (fallbackErr) {
                                console.warn("Failed to install requirement:", req, fallbackErr);
                            }
                        }
                    }
                } else {
                    await micropip.install(["numpy", "pydantic", "rich", "libcst"]);
                }
            } catch (_e) {
                await micropip.install(["numpy", "pydantic", "rich", "libcst"]);
            }

            try {
                const wheelsRes = await fetch(getStaticPath("wheels.json"));
                if (wheelsRes.ok) {
                    const manifest = await wheelsRes.json();
                    const wheelList = Array.isArray(manifest.wheels) ? manifest.wheels : [];
                    statusEl.textContent = "Installing zero-* Stack...";
                    for (const whlFile of wheelList) {
                        const whlUrl = new URL(getStaticPath(whlFile), window.location.href).href;
                        try {
                            await micropip.install(whlUrl, false, false);
                        } catch (_wErr) {
                            console.warn("Optional wheel install skipped:", whlFile);
                        }
                    }
                }
            } catch (_manifestErr) {
                // wheels.json is optional when running minimal docs build
            }

            statusEl.textContent = "Installing Engine...";
            const wheelUrl = new URL(getStaticPath(wheelName), window.location.href).href;
            try {
                await micropip.install(wheelUrl, false, false);
            } catch (_instErr) {
                await micropip.install(wheelUrl);
            }
        }

        splashEl.style.display = "none";
        interfaceEl.style.display = "block";

        if (window.SWITCHEROO_PRELOADED_EXAMPLES) EXAMPLES = window.SWITCHEROO_PRELOADED_EXAMPLES;
        if (window.SWITCHEROO_FRAMEWORK_TIERS) FW_TIERS = window.SWITCHEROO_FRAMEWORK_TIERS;
        if (window.SWITCHEROO_HIERARCHY) HIERARCHY = window.SWITCHEROO_HIERARCHY;

        initEditors();
        initExampleSelector();
        initFrameworkListeners();
        initOnDeviceControls();
        initOutputTabs();
        initDetailsEscapeClose();
        updateRenderTabVisibility();

        if (window.TimeTravelController) {
            timeTravel = new window.TimeTravelController({
                onUpdateCode: (code) => {
                    if (tgtEditor) {
                        tgtEditor.setValue(code);
                        const tgtSel = document.getElementById("select-tgt");
                        const mode = (tgtSel && tgtSel.value === "html") ? "htmlmixed" : "python";
                        tgtEditor.setOption("mode", mode);
                    }
                },
                onUpdateGraph: (mermaidStr) => renderMermaid(mermaidStr)
            });
        }

        statusEl.textContent = "Ready";
        statusEl.className = "status-badge status-ready";
        const btnConvert = document.getElementById("btn-convert");
        if (btnConvert) btnConvert.disabled = false;

        if (typeof mermaid !== "undefined" && !window.__switcherooMermaidInitialized) {
            mermaid.initialize({ startOnLoad: false, theme: "neutral", securityLevel: "strict" });
            window.__switcherooMermaidInitialized = true;
        }
    } catch (err) {
        console.error(err);
        statusEl.textContent = "Load Failed";
        statusEl.className = "status-badge status-error";
        btnLoad.disabled = false;
    } finally {
        rootEl.setAttribute("aria-busy", "false");
    }
}

/**
 * Updates the visible and screen-reader status hint for `#code-source` Tab handling.
 *
 * @returns {void}
 */
function updateEditorKeyboardHint() {
    const hintEl = document.getElementById("editor-kbd-hint");
    if (!hintEl) return;
    if (tabMovesFocusPersistently) {
        hintEl.innerHTML = "Keyboard: <strong>Tab moves focus</strong> &middot; Press <code>Ctrl+M</code> to restore Tab indentation";
    } else if (escapeUnlockedTabOnce) {
        hintEl.innerHTML = "Keyboard: <strong>Tab unlocked</strong> &middot; Press <code>Tab</code> or <code>Shift+Tab</code> now to leave editor";
    } else {
        hintEl.innerHTML = "Keyboard: <code>Tab</code> indents &middot; Press <code>Esc</code> then <code>Tab</code> to leave source editor &middot; <code>Ctrl+M</code> toggles Tab focus mode";
    }
}

/**
 * Builds the CodeMirror `extraKeys` map for `#code-source` honoring WCAG 2.1.2 Tab escape state.
 *
 * @returns {Object} CodeMirror `extraKeys` mapping.
 */
function buildSourceExtraKeys() {
    const unlocked = tabMovesFocusPersistently || escapeUnlockedTabOnce;
    const toggleFn = (cm) => {
        tabMovesFocusPersistently = !tabMovesFocusPersistently;
        escapeUnlockedTabOnce = false;
        cm.setOption("extraKeys", buildSourceExtraKeys());
        updateEditorKeyboardHint();
    };
    const keys = {
        "Ctrl-M": toggleFn,
        "Shift-Ctrl-M": toggleFn,
        "Esc": (cm) => {
            escapeUnlockedTabOnce = true;
            cm.setOption("extraKeys", buildSourceExtraKeys());
            updateEditorKeyboardHint();
        }
    };
    if (unlocked) {
        keys["Tab"] = false;
        keys["Shift-Tab"] = false;
    }
    return keys;
}

/**
 * Initializes CodeMirror instances for Source, Target, and Weights with screen-reader labels
 * and WCAG 2.1.2 keyboard escape bindings.
 *
 * @returns {void}
 */
function initEditors() {
    if (srcEditor) {
        srcEditor.refresh();
        if (tgtEditor) tgtEditor.refresh();
        if (weightEditor) weightEditor.refresh();
        return;
    }
    const baseOpts = { mode: "python", lineNumbers: true, viewportMargin: Infinity, theme: "default" };
    const readOnlyKeys = { Tab: false, "Shift-Tab": false };

    srcEditor = CodeMirror.fromTextArea(document.getElementById("code-source"), {
        ...baseOpts,
        readOnly: false,
        screenReaderLabel: "Source framework code editor",
        extraKeys: buildSourceExtraKeys()
    });

    srcEditor.on("keydown", (cm, evt) => {
        if (escapeUnlockedTabOnce && !tabMovesFocusPersistently) {
            if (evt.key === "Tab") {
                escapeUnlockedTabOnce = false;
                setTimeout(() => {
                    cm.setOption("extraKeys", buildSourceExtraKeys());
                    updateEditorKeyboardHint();
                }, 0);
            } else if (evt.key !== "Escape" && evt.key !== "Shift") {
                escapeUnlockedTabOnce = false;
                cm.setOption("extraKeys", buildSourceExtraKeys());
                updateEditorKeyboardHint();
            }
        }
    });

    srcEditor.on("blur", (cm) => {
        if (escapeUnlockedTabOnce) {
            escapeUnlockedTabOnce = false;
            cm.setOption("extraKeys", buildSourceExtraKeys());
            updateEditorKeyboardHint();
        }
    });

    tgtEditor = CodeMirror.fromTextArea(document.getElementById("code-target"), {
        ...baseOpts,
        readOnly: true,
        screenReaderLabel: "Translated target framework code",
        extraKeys: readOnlyKeys
    });

    const weightEl = document.getElementById("code-weights");
    if (weightEl) {
        weightEditor = CodeMirror.fromTextArea(weightEl, {
            ...baseOpts,
            readOnly: true,
            screenReaderLabel: "Generated weight migration script",
            extraKeys: readOnlyKeys
        });
    }
}

/**
 * Populates the Example dropdown from the loaded registry.
 *
 * @returns {void}
 */
function initExampleSelector() {
    const sel = document.getElementById("select-example");
    if (!sel) return;
    sel.innerHTML = '<option value="" disabled>-- Select a Pattern --</option>';

    const sortedKeys = Object.keys(EXAMPLES).sort();
    for (const key of sortedKeys) {
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = EXAMPLES[key].label;
        sel.appendChild(opt);
    }
    sel.onchange = (e) => loadExample(e.target.value);

    if (sortedKeys.length > 0) {
        const preferred = sortedKeys.find((k) => k.includes("torch") && k.includes("neural"));
        const defKey = preferred || sortedKeys[0];
        sel.value = defKey;
        loadExample(defKey);
    }
}

/**
 * Attaches event listeners for the On-Device execution toggle, Conversion Mode selector,
 * Optimization Level selector, input preset selector, and IR Inspector view selector.
 *
 * @returns {void}
 */
function initOnDeviceControls() {
    const chkOnDevice = document.getElementById("chk-on-device-exec");
    const configBar = document.getElementById("on-device-config-bar");
    const presetSel = document.getElementById("select-input-preset");
    const shapeInput = document.getElementById("input-tensor-shape");
    const modeSel = document.getElementById("select-conversion-mode");
    const optWrapper = document.getElementById("opt-level-wrapper");
    const chkOptGraph = document.getElementById("chk-opt-graph");
    const inspectorSel = document.getElementById("select-ir-inspector-view");

    if (chkOnDevice && configBar) {
        chkOnDevice.addEventListener("change", () => {
            configBar.style.display = chkOnDevice.checked ? "block" : "none";
        });
    }
    if (presetSel && shapeInput) {
        presetSel.addEventListener("change", () => {
            shapeInput.value = presetSel.value;
        });
    }
    if (modeSel && optWrapper) {
        modeSel.addEventListener("change", () => {
            const isOpt = modeSel.value === "optimized";
            optWrapper.style.display = isOpt ? "inline-flex" : "none";
            if (chkOptGraph) chkOptGraph.checked = isOpt;
        });
    }
    if (chkOptGraph && modeSel && optWrapper) {
        chkOptGraph.addEventListener("change", () => {
            modeSel.value = chkOptGraph.checked ? "optimized" : "preserve_trivia";
            optWrapper.style.display = chkOptGraph.checked ? "inline-flex" : "none";
        });
    }
    if (inspectorSel) {
        inspectorSel.addEventListener("change", () => {
            updateIrInspectorView(latestRuntimeTrace);
        });
    }
}

/**
 * Synchronizes the child `<option>` list for `#src-flavour` or `#tgt-flavour`
 * without using `<option style="display:none">` (ensuring Safari/WebKit compatibility).
 *
 * @param {"src"|"tgt"} side - Selector side identifier.
 * @returns {void}
 */
function syncFlavourDropdown(side) {
    const sel = document.getElementById(`select-${side}`);
    const region = document.getElementById(`${side}-flavour-region`);
    const flavourSel = document.getElementById(`${side}-flavour`);
    if (!sel || !region || !flavourSel) return;

    const rootValue = sel.value;
    const rawChildren = Array.isArray(HIERARCHY[rootValue]) ? HIERARCHY[rootValue] : [];
    const children =
        rawChildren.length > 0 && rootValue === "jax" && !rawChildren.some((c) => c.key === "")
            ? [{ key: "", label: "None (JAX Core — No Framework)" }, ...rawChildren]
            : rawChildren;
    const previousValue = flavourSel.value;
    flavourSel.innerHTML = "";

    if (children.length > 0) {
        let matchedPrev = false;
        children.forEach((child, idx) => {
            const opt = document.createElement("option");
            opt.value = child.key;
            opt.textContent = child.label;
            opt.setAttribute("data-parent", rootValue);
            if (child.key === previousValue) {
                opt.selected = true;
                matchedPrev = true;
            } else if (!matchedPrev && idx === 0) {
                opt.selected = true;
            }
            flavourSel.appendChild(opt);
        });
        region.style.display = "inline-block";
        flavourSel.style.display = "inline-block";
    } else {
        const emptyOpt = document.createElement("option");
        emptyOpt.value = "";
        emptyOpt.disabled = true;
        emptyOpt.selected = true;
        emptyOpt.textContent = "No Flavours";
        flavourSel.appendChild(emptyOpt);
        region.style.display = "none";
        flavourSel.style.display = "none";
    }
}

/**
 * Attaches event listeners for framework dropdowns.
 *
 * @returns {void}
 */
function initFrameworkListeners() {
    const srcSel = document.getElementById("select-src");
    const tgtSel = document.getElementById("select-tgt");
    if (srcSel) {
        srcSel.addEventListener("change", () => {
            syncFlavourDropdown("src");
            updateRenderTabVisibility();
        });
    }
    if (tgtSel) {
        tgtSel.addEventListener("change", () => {
            syncFlavourDropdown("tgt");
            updateRenderTabVisibility();
        });
    }
    syncFlavourDropdown("src");
    syncFlavourDropdown("tgt");
    updateRenderTabVisibility();
}

/**
 * Activates a WAI-ARIA output tab by tab button ID and reveals its panel.
 *
 * @param {string} tabId - Element ID of the `<button role="tab">`.
 * @param {boolean} [moveFocus=false] - Whether to focus the activated tab button.
 * @returns {void}
 */
function activateOutputTab(tabId, moveFocus = false) {
    const tablist = document.querySelector(".output-tablist");
    if (!tablist) return;

    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const targetBtn = tabs.find((btn) => btn.id === tabId && !btn.hidden) || tabs.find((btn) => !btn.hidden);
    if (!targetBtn) return;

    const activePanelId = targetBtn.getAttribute("aria-controls") || "";
    tabs.forEach((btn) => {
        const isCurrent = btn === targetBtn;
        btn.classList.toggle("active", isCurrent);
        btn.setAttribute("aria-selected", isCurrent ? "true" : "false");
        btn.setAttribute("tabindex", isCurrent ? "0" : "-1");
    });

    const panels = document.querySelectorAll('.output-tabs [role="tabpanel"]');
    panels.forEach((panel) => {
        const isTarget = panel.id === activePanelId;
        panel.classList.toggle("active", isTarget);
        panel.hidden = !isTarget;
    });

    if (targetBtn.id === "tab-weights" && weightEditor) {
        setTimeout(() => weightEditor.refresh(), 20);
    }
    if (moveFocus) {
        targetBtn.focus();
    }
}

/**
 * Wires click and `ArrowLeft`/`ArrowRight`/`Home`/`End` keyboard navigation on `.output-tablist`.
 *
 * @returns {void}
 */
function initOutputTabs() {
    const tablist = document.querySelector(".output-tablist");
    if (!tablist) return;

    tablist.querySelectorAll('[role="tab"]').forEach((btn) => {
        btn.addEventListener("click", () => activateOutputTab(btn.id, false));
    });

    tablist.addEventListener("keydown", (evt) => {
        const visibleTabs = Array.from(tablist.querySelectorAll('[role="tab"]')).filter((b) => !b.hidden);
        if (visibleTabs.length === 0) return;

        const currentIdx = visibleTabs.indexOf(evt.target);
        if (currentIdx === -1) return;

        let nextIdx = -1;
        if (evt.key === "ArrowRight") {
            nextIdx = (currentIdx + 1) % visibleTabs.length;
        } else if (evt.key === "ArrowLeft") {
            nextIdx = (currentIdx - 1 + visibleTabs.length) % visibleTabs.length;
        } else if (evt.key === "Home") {
            nextIdx = 0;
        } else if (evt.key === "End") {
            nextIdx = visibleTabs.length - 1;
        }

        if (nextIdx !== -1) {
            evt.preventDefault();
            activateOutputTab(visibleTabs[nextIdx].id, true);
        }
    });
}

/**
 * Closes `<details class="tt-config">` on `Escape` and returns focus to its `<summary>`.
 *
 * @returns {void}
 */
function initDetailsEscapeClose() {
    const detailsEl = document.querySelector("details.tt-config");
    if (!detailsEl) return;
    detailsEl.addEventListener("keydown", (evt) => {
        if (evt.key === "Escape" && detailsEl.open) {
            evt.preventDefault();
            detailsEl.open = false;
            const summary = detailsEl.querySelector("summary");
            if (summary) summary.focus();
        }
    });
}

/**
 * Toggles visibility of the visual Render tab based on selected frameworks.
 *
 * @returns {void}
 */
function updateRenderTabVisibility() {
    const srcSel = document.getElementById("select-src");
    const tgtSel = document.getElementById("select-tgt");
    const tabRender = document.getElementById("tab-render");
    if (!srcSel || !tgtSel || !tabRender) return;

    const srcFw = srcSel.value;
    const tgtFw = tgtSel.value;
    const isVisual = (srcFw === "tikz" || tgtFw === "tikz" || srcFw === "html" || tgtFw === "html");

    tabRender.hidden = !isVisual;
    if (!isVisual && tabRender.getAttribute("aria-selected") === "true") {
        activateOutputTab("tab-trace", false);
    }
}

/**
 * Loads a preconfigured code example into the editor and selects its frameworks.
 *
 * @param {string} key - Example key in `EXAMPLES`.
 * @returns {void}
 */
function loadExample(key) {
    const ex = EXAMPLES[key];
    if (!ex || !srcEditor || !tgtEditor) return;
    srcEditor.setValue(ex.code);
    tgtEditor.setValue("");

    if (weightEditor) weightEditor.setValue("");

    const srcSelect = document.getElementById("select-src");
    const tgtSelect = document.getElementById("select-tgt");
    setSelectValue(srcSelect, ex.srcFw);
    if (tgtSelect) {
        for (const opt of tgtSelect.options) opt.disabled = false;
        setSelectValue(tgtSelect, ex.tgtFw);
    }

    syncFlavourDropdown("src");
    syncFlavourDropdown("tgt");
    updateRenderTabVisibility();

    setSelectValue(document.getElementById("src-flavour"), ex.srcFlavour || "");
    setSelectValue(document.getElementById("tgt-flavour"), ex.tgtFlavour || "");

    if (typeof ex.enableOnDevice === "boolean") {
        const chkOnDevice = document.getElementById("chk-on-device-exec");
        const configBar = document.getElementById("on-device-config-bar");
        if (chkOnDevice) {
            chkOnDevice.checked = ex.enableOnDevice;
            if (configBar) configBar.style.display = ex.enableOnDevice ? "block" : "none";
        }
    }
    if (ex.inputShape) {
        const shapeInput = document.getElementById("input-tensor-shape");
        if (shapeInput) shapeInput.value = ex.inputShape;
    }
}

/**
 * Sets the selected option of a `<select>` element by value.
 *
 * @param {HTMLSelectElement|null} el - Select element to update.
 * @param {string} val - Option value to select.
 * @returns {void}
 */
function setSelectValue(el, val) {
    if (!el) return;
    for (let i = 0; i < el.options.length; i++) {
        if (el.options[i].value === val) {
            el.selectedIndex = i;
            break;
        }
    }
}

/**
 * Swaps the source and target frameworks, flavours, and non-empty editor contents.
 *
 * @returns {void}
 */
function swapContext() {
    const s = document.getElementById("select-src");
    const t = document.getElementById("select-tgt");
    if (!s || !t) return;

    const sf = document.getElementById("src-flavour");
    const tf = document.getElementById("tgt-flavour");
    const sfReg = document.getElementById("src-flavour-region");
    const tfReg = document.getElementById("tgt-flavour-region");
    const sfVisibleVal = (sf && sfReg && sfReg.style.display !== "none") ? sf.value : null;
    const tfVisibleVal = (tf && tfReg && tfReg.style.display !== "none") ? tf.value : null;

    [s.value, t.value] = [t.value, s.value];

    syncFlavourDropdown("src");
    syncFlavourDropdown("tgt");
    updateRenderTabVisibility();

    if (tfVisibleVal !== null && sf) setSelectValue(sf, tfVisibleVal);
    if (sfVisibleVal !== null && tf) setSelectValue(tf, sfVisibleVal);

    if (srcEditor && tgtEditor) {
        const tgtCode = tgtEditor.getValue();
        if (tgtCode.trim().length > 0) {
            const srcCode = srcEditor.getValue();
            srcEditor.setValue(tgtCode);
            tgtEditor.setValue(srcCode);
        }
    }
}

/**
 * Highlights or unhighlights a source editor line when hovering or focusing a trace event.
 *
 * @param {{lineno?: number}} event - Trace event metadata containing `lineno`.
 * @param {boolean} active - True when pointer/focus enters, false when leaving.
 * @returns {void}
 */
function updateLineHighlight(event, active) {
    if (!srcEditor || !event.lineno) return;
    const ln = event.lineno - 1;
    const method = active ? "addLineClass" : "removeLineClass";
    srcEditor[method](ln, "background", "cm-trace-highlight");
}

/**
 * Toggles the Retro CRT / Matrix visual theme on `document.body` and updates `aria-pressed`.
 *
 * @returns {void}
 */
function toggleRetroMode() {
    const isActive = document.body.classList.toggle("crt-mode");
    const btnRetro = document.getElementById("btn-retro");
    if (btnRetro) {
        btnRetro.setAttribute("aria-pressed", isActive ? "true" : "false");
    }
}

/**
 * Dynamically loads an external JavaScript file via a `<script>` tag.
 *
 * @param {string} src - Script URL to load.
 * @returns {Promise<Event>} Promise resolving on script load.
 */
function loadScript(src) {
    return new Promise((res, rej) => {
        const s = document.createElement("script");
        s.src = src;
        s.async = true;
        s.onload = res;
        s.onerror = rej;
        document.head.appendChild(s);
    });
}

/**
 * Renders a Mermaid graph into the AST visualization tab using strict security mode.
 *
 * @param {string} graphDef - Mermaid graph definition string.
 * @returns {Promise<void>} Resolves when SVG is rendered.
 */
async function renderMermaid(graphDef) {
    const element = document.getElementById("ast-mermaid-target");
    if (!element) return;

    if (!graphDef || graphDef.trim() === "") {
        element.innerHTML = '<em class="muted-placeholder">No graph data available.</em>';
        return;
    }

    element.textContent = "Rendering graph...";

    try {
        if (typeof mermaid === "undefined") {
            element.textContent = "Mermaid library not loaded.";
            return;
        }

        const uniqueId = `mermaid-graph-${Date.now()}`;
        const result = await mermaid.render(uniqueId, graphDef);
        element.innerHTML = result.svg;
    } catch (e) {
        console.error("Mermaid Render Fail", e);
        const safeErr = escapeHtml(e && e.message ? e.message : String(e));
        element.innerHTML = `<div class="render-error-banner" role="alert"><strong>Graph Render Error:</strong><br/>${safeErr}</div>`;
    }
}

/**
 * Renders HTML DSL output inside a sandboxed, opaque-origin iframe in the Render tab.
 *
 * @param {string} htmlCode - Generated HTML DSL string.
 * @returns {void}
 */
function renderHtmlDSL(htmlCode) {
    const container = document.getElementById("tikz-output-container");
    if (!container) return;

    container.innerHTML = "";
    const iframe = document.createElement("iframe");
    iframe.setAttribute("sandbox", "");
    iframe.setAttribute("title", "Rendered HTML Model Architecture Diagram");
    iframe.style.width = "100%";
    iframe.style.height = "100%";
    iframe.style.minHeight = "400px";
    iframe.style.border = "none";
    iframe.srcdoc = htmlCode;
    container.appendChild(iframe);
}

/**
 * Renders TikZ code safely inside the Render tab using DOM `textContent`.
 *
 * @param {string} tikzCode - Generated TikZ LaTeX string.
 * @returns {void}
 */
function renderTikZ(tikzCode) {
    const container = document.getElementById("tikz-output-container");
    if (!container) return;
    container.innerHTML = "";
    const scriptEl = document.createElement("script");
    scriptEl.type = "text/tikz";
    scriptEl.textContent = tikzCode;
    container.appendChild(scriptEl);
}

/**
 * Executes emitted WebGPU WGSL or WASM SIMD forward and backward kernels in-browser
 * and captures hardware-observed tensor shapes.
 *
 * @param {Object|null} runtimeTrace - `RuntimeTraceReport` object from Python.
 * @param {string} preferredBackend - Selected backend ('auto', 'pyodide', 'webgpu', 'wasm_simd').
 * @returns {Promise<Object<string, Array<number>>>} Captured hardware shape dictionary.
 */
async function executeHardwareForwardBackward(runtimeTrace, preferredBackend) {
    if (!runtimeTrace || !runtimeTrace.forward_kernel_code) {
        return {};
    }
    const inMeta = runtimeTrace.ir_inputs_meta || {};
    const outMeta = runtimeTrace.ir_outputs_meta || {};

    if (preferredBackend === "wasm_simd" && window.runWasmCompute) {
        const fwdRes = await window.runWasmCompute(runtimeTrace.forward_kernel_code, inMeta, outMeta);
        if (runtimeTrace.backward_kernel_code && window.runWasmBackward) {
            await window.runWasmBackward(runtimeTrace.backward_kernel_code, inMeta, outMeta);
        }
        return window.captureWasmTensorShapes ? window.captureWasmTensorShapes(fwdRes) : {};
    }

    if ((preferredBackend === "webgpu" || preferredBackend === "auto") && window.runWebGPUCompute) {
        const fwdRes = await window.runWebGPUCompute(runtimeTrace.forward_kernel_code, inMeta, outMeta);
        if (runtimeTrace.backward_kernel_code && window.runWebGPUBackward) {
            await window.runWebGPUBackward(runtimeTrace.backward_kernel_code, inMeta, outMeta);
        }
        return window.captureRuntimeShapes ? window.captureRuntimeShapes(fwdRes) : {};
    }

    return {};
}

/**
 * Updates the Shared `ml-switcheroo-ir` & Autodiff Graph Inspector panel based on the selected view.
 *
 * @param {Object|null} runtimeTrace - `RuntimeTraceReport` payload from `ConversionResult`.
 * @returns {void}
 */
function updateIrInspectorView(runtimeTrace) {
    const inspectorBox = document.getElementById("runtime-ir-inspector");
    const viewSel = document.getElementById("select-ir-inspector-view");
    const codePre = document.getElementById("runtime-ir-inspector-code");
    if (!inspectorBox || !viewSel || !codePre) return;

    if (!runtimeTrace || !runtimeTrace.executed) {
        inspectorBox.style.display = "none";
        codePre.textContent = "";
        return;
    }

    inspectorBox.style.display = "block";
    const view = viewSel.value;
    if (view === "forward_ir_python") {
        codePre.textContent = runtimeTrace.forward_ir_python || "# No forward LogicalGraph captured.";
    } else if (view === "backward_ir_python") {
        codePre.textContent = runtimeTrace.backward_ir_python || "# No backward VJP LogicalGraph captured.";
    } else if (view === "synthesized_backward_code") {
        codePre.textContent = runtimeTrace.synthesized_backward_code || "# No target backward/VJP code synthesized.";
    } else if (view === "backend_kernel") {
        const fwdK = runtimeTrace.forward_kernel_code || "";
        const bwdK = runtimeTrace.backward_kernel_code || "";
        codePre.textContent = `// === Forward Kernel (${runtimeTrace.backend_used}) ===\n${fwdK}\n\n// === Backward VJP Kernel (${runtimeTrace.backend_used}) ===\n${bwdK}`;
    } else if (view === "backward_mermaid") {
        codePre.textContent = runtimeTrace.backward_mermaid || "graph TD;";
    }
}

/**
 * Renders the On-Device Forward & Backward Pass telemetry into `#panel-runtime`
 * with full HTML-entity escaping.
 *
 * @param {Object|null} runtimeTrace - `RuntimeTraceReport` payload from `ConversionResult`.
 * @returns {void}
 */
function renderRuntimeTelemetry(runtimeTrace) {
    latestRuntimeTrace = runtimeTrace;
    const badgesEl = document.getElementById("runtime-summary-badges");
    const impasseEl = document.getElementById("runtime-impasse-card");
    const tableEl = document.getElementById("runtime-telemetry-table");
    const paramEl = document.getElementById("runtime-param-grads-table");

    if (!badgesEl || !impasseEl || !tableEl || !paramEl) return;

    if (!runtimeTrace || !runtimeTrace.executed) {
        const errMsg = (runtimeTrace && runtimeTrace.error)
            ? `On-Device Execution Error: ${escapeHtml(runtimeTrace.error)}`
            : 'Enable "⚡ Run Fwd &amp; Bwd On-Device" and click Run Translation to inspect forward shapes and backward gradients.';
        badgesEl.innerHTML = `<em class="muted-placeholder">${errMsg}</em>`;
        impasseEl.style.display = "none";
        tableEl.innerHTML = "";
        paramEl.innerHTML = "";
        updateIrInspectorView(null);
        return;
    }

    const inShapesStr = escapeHtml((runtimeTrace.input_shapes || []).map((s) => `(${s.join(", ")})`).join("; "));
    const outShapeStr = escapeHtml(`(${(runtimeTrace.output_shape || []).join(", ")})`);
    const lossStr = runtimeTrace.loss_value !== null && runtimeTrace.loss_value !== undefined
        ? Number(runtimeTrace.loss_value).toFixed(4)
        : "N/A";
    const gradNormStr = runtimeTrace.total_grad_norm !== null && runtimeTrace.total_grad_norm !== undefined
        ? Number(runtimeTrace.total_grad_norm).toExponential(3)
        : "N/A";
    const modeLabel = runtimeTrace.conversion_mode === "optimized"
        ? `Optimised (${escapeHtml(runtimeTrace.opt_level || "O2")})`
        : "1:1 Preserve Trivia";
    const passesCount = Array.isArray(runtimeTrace.executed_passes) ? runtimeTrace.executed_passes.length : 0;
    const memBytes = Number(runtimeTrace.estimated_memory_bytes || 0);
    const commBytes = Number(runtimeTrace.estimated_comm_bytes || 0);
    const finiteBadge = runtimeTrace.finite_check_passed
        ? '<span class="rt-badge rt-badge-ok">✓ All Finite (zero_chex)</span>'
        : '<span class="rt-badge rt-badge-warn">⚠ NaN/Inf Detected</span>';

    badgesEl.innerHTML = `
        <span class="rt-badge"><strong>Mode:</strong> ${modeLabel} (${passesCount} passes)</span>
        <span class="rt-badge"><strong>Backend:</strong> ${escapeHtml(runtimeTrace.backend_used)}</span>
        <span class="rt-badge"><strong>Input Shape:</strong> <code>${inShapesStr}</code></span>
        <span class="rt-badge"><strong>Fwd Output Shape:</strong> <code>${outShapeStr}</code></span>
        <span class="rt-badge"><strong>Scalar Loss:</strong> <code>${escapeHtml(lossStr)}</code></span>
        <span class="rt-badge"><strong>Total Grad L2 Norm:</strong> <code>${escapeHtml(gradNormStr)}</code></span>
        <span class="rt-badge"><strong>Est. Memory:</strong> <code>${memBytes} B</code></span>
        <span class="rt-badge"><strong>Collective Comm:</strong> <code>${commBytes} B</code></span>
        ${finiteBadge}
    `;

    updateIrInspectorView(runtimeTrace);

    const impasseItems = [];
    const ctors = runtimeTrace.resolved_constructors || {};
    for (const lname of Object.keys(ctors)) {
        const c = ctors[lname];
        impasseItems.push(
            `<li><strong>Lazy Constructor Concretized:</strong> <code>self.${escapeHtml(c.layer_name)}</code> (<code>${escapeHtml(c.op_type)}</code>) &rarr; inferred <code>in_features=${escapeHtml(c.inferred_in_features)}</code></li>`
        );
    }
    const nodes = Object.values(runtimeTrace.node_telemetry || {});
    for (const n of nodes) {
        if (n.is_dynamic) {
            const shapeTxt = escapeHtml((n.output_shape || []).join(", "));
            impasseItems.push(
                `<li><strong>Data-Dependent Shape Resolved:</strong> <code>${escapeHtml(n.var_name)}</code> (line ${escapeHtml(n.lineno || "-")}) &rarr; concrete shape <code>(${shapeTxt})</code> (${escapeHtml(n.dynamic_reason || "dynamic")})</li>`
            );
        }
    }
    for (const br of (runtimeTrace.resolved_branches || [])) {
        impasseItems.push(
            `<li><strong>Value-Dependent Branch Resolved:</strong> line ${escapeHtml(br.lineno)} (<code>${escapeHtml(br.condition_src)}</code>) &rarr; taken=<code>${escapeHtml(br.taken_branch)}</code></li>`
        );
    }
    const loops = runtimeTrace.loop_trip_counts || {};
    for (const ln of Object.keys(loops)) {
        impasseItems.push(
            `<li><strong>Dynamic Loop Trip Count:</strong> line ${escapeHtml(ln)} &rarr; <code>${escapeHtml(loops[ln])}</code> iteration(s)</li>`
        );
    }

    if (impasseItems.length > 0) {
        impasseEl.style.display = "block";
        impasseEl.innerHTML = `
            <div class="impasse-title"><span aria-hidden="true">🔓</span> Static Analysis Limits Resolved On-Device</div>
            <ul class="impasse-list">${impasseItems.join("")}</ul>
        `;
    } else {
        impasseEl.style.display = "none";
    }

    if (nodes.length > 0) {
        const rowsHtml = nodes.map((n) => {
            const inStr = escapeHtml((n.input_shapes || []).map((s) => `(${s.join(", ")})`).join(", ") || "-");
            const outStr = escapeHtml(`(${(n.output_shape || []).join(", ")})`);
            const dynBadge = n.is_dynamic
                ? `<span class="badge-dynamic" title="${escapeHtml(n.dynamic_reason || "")}">Dynamic</span>`
                : '<span class="badge-static">Static</span>';
            const gShape = escapeHtml(n.grad_shape ? `(${n.grad_shape.join(", ")})` : "-");
            const gNorm = (n.grad_norm !== null && n.grad_norm !== undefined)
                ? escapeHtml(Number(n.grad_norm).toExponential(3))
                : "-";
            return `<tr>
                <td>L${escapeHtml(n.lineno || "-")}: <code>${escapeHtml(n.var_name)}</code></td>
                <td><code>${escapeHtml(n.op_type)}</code></td>
                <td><code>${inStr}</code></td>
                <td><code>${outStr}</code> (${escapeHtml(n.dtype)})</td>
                <td>${dynBadge}</td>
                <td><code>${gShape}</code></td>
                <td><code>${gNorm}</code></td>
            </tr>`;
        }).join("");

        tableEl.innerHTML = `
            <h4>Forward &amp; Backward Activation Telemetry</h4>
            <table class="rt-table">
                <thead>
                    <tr>
                        <th scope="col">Line / Var</th>
                        <th scope="col">Operation</th>
                        <th scope="col">Input Shapes</th>
                        <th scope="col">Forward Output Shape</th>
                        <th scope="col">Resolution</th>
                        <th scope="col">Backward Grad Shape</th>
                        <th scope="col">Grad L2 Norm</th>
                    </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
            </table>
        `;
    } else {
        tableEl.innerHTML = "";
    }

    const paramGrads = runtimeTrace.parameter_gradients || {};
    const paramNorms = runtimeTrace.parameter_grad_norms || {};
    const pKeys = Object.keys(paramGrads);
    if (pKeys.length > 0) {
        const pRows = pKeys.map((pk) => {
            const pShape = escapeHtml(`(${(paramGrads[pk] || []).join(", ")})`);
            const pNorm = paramNorms[pk] !== undefined ? escapeHtml(Number(paramNorms[pk]).toExponential(3)) : "-";
            return `<tr>
                <td><code>${escapeHtml(pk)}</code></td>
                <td><code>${pShape}</code></td>
                <td><code>${pNorm}</code></td>
            </tr>`;
        }).join("");
        paramEl.innerHTML = `
            <h4>Parameter &amp; Input Gradients (Reverse-Mode Autodiff)</h4>
            <table class="rt-table">
                <thead>
                    <tr>
                        <th scope="col">Parameter / Tensor</th>
                        <th scope="col">Gradient Shape</th>
                        <th scope="col">Gradient L2 Norm</th>
                    </tr>
                </thead>
                <tbody>${pRows}</tbody>
            </table>
        `;
    } else {
        paramEl.innerHTML = "";
    }
}

/**
 * Executes the main translation and optional on-device forward/backward pass in Pyodide.
 *
 * @returns {Promise<void>} Resolves when transpilation and rendering complete.
 */
async function runTranspilation() {
    if (!pyodide || !srcEditor) return;
    const rootEl = document.getElementById("switcheroo-wasm-root");
    const consoleEl = document.getElementById("console-output");
    const btn = document.getElementById("btn-convert");
    if (!consoleEl || !btn) return;
    const srcCode = srcEditor.getValue();

    if (!srcCode.trim()) {
        consoleEl.textContent = "Source code is empty.";
        return;
    }

    btn.disabled = true;
    btn.textContent = "Running...";
    if (rootEl) rootEl.setAttribute("aria-busy", "true");
    consoleEl.textContent = "Processing...";

    const srcFw = document.getElementById("select-src").value;
    const tgtFw = document.getElementById("select-tgt").value;
    let srcFlav = "", tgtFlav = "";
    const srcReg = document.getElementById("src-flavour-region");
    const tgtReg = document.getElementById("tgt-flavour-region");
    if (srcReg && srcReg.style.display !== "none") srcFlav = document.getElementById("src-flavour").value;
    if (tgtReg && tgtReg.style.display !== "none") tgtFlav = document.getElementById("tgt-flavour").value;

    const conversionMode = document.getElementById("select-conversion-mode")?.value || "preserve_trivia";
    const optLevel = document.getElementById("select-opt-level")?.value || "O2";
    const optStrictMode = !!document.getElementById("chk-strict-mode")?.checked;
    const optSharding = !!document.getElementById("chk-enable-sharding")?.checked;
    const optGraph = (conversionMode === "optimized") || !!document.getElementById("chk-opt-graph")?.checked;
    const optImports = !!document.getElementById("chk-opt-imports")?.checked;

    const chkOnDevice = document.getElementById("chk-on-device-exec");
    const optOnDevice = chkOnDevice ? !!chkOnDevice.checked : false;
    const execBackend = document.getElementById("select-exec-backend")?.value || "webgpu";
    const inputShape = document.getElementById("input-tensor-shape")?.value || "";
    const inputDtype = document.getElementById("select-input-dtype")?.value || "float32";
    const randomSeed = document.getElementById("input-random-seed")?.value || "42";
    const lossReduction = document.getElementById("select-loss-reduction")?.value || "sum";
    const injectAnnotations = document.getElementById("chk-inject-annotations")
        ? !!document.getElementById("chk-inject-annotations").checked
        : true;
    const injectAssertions = document.getElementById("chk-inject-assertions")
        ? !!document.getElementById("chk-inject-assertions").checked
        : false;
    const emitBwdCode = document.getElementById("chk-emit-bwd-code")
        ? !!document.getElementById("chk-emit-bwd-code").checked
        : false;

    try {
        const bridgePayload = {
            source_code: srcCode,
            src_fw: srcFw,
            tgt_fw: tgtFw,
            src_flavour: srcFlav || null,
            tgt_flavour: tgtFlav || null,
            conversion_mode: conversionMode,
            opt_level: optLevel,
            strict_mode: optStrictMode,
            enable_sharding: optSharding,
            enable_graph_opt: optGraph,
            enable_import_fixer: optImports,
            enable_on_device: optOnDevice,
            exec_backend: execBackend,
            input_shape: inputShape,
            input_dtype: inputDtype,
            random_seed: parseInt(randomSeed, 10) || 42,
            loss_reduction: lossReduction,
            inject_annotations: injectAnnotations,
            inject_assertions: injectAssertions,
            emit_bwd_code: emitBwdCode,
            observed_shapes: null,
        };
        pyodide.globals.set("js_bridge_payload_json", JSON.stringify(bridgePayload));

        await pyodide.runPythonAsync(PYTHON_BRIDGE);

        let result = JSON.parse(pyodide.globals.get("json_output"));

        if (optOnDevice && result.runtime_trace) {
            const hwShapes = await executeHardwareForwardBackward(result.runtime_trace, execBackend);
            if (Object.keys(hwShapes).length > 0) {
                bridgePayload.observed_shapes = hwShapes;
                pyodide.globals.set("js_bridge_payload_json", JSON.stringify(bridgePayload));
                await pyodide.runPythonAsync(PYTHON_BRIDGE);
                result = JSON.parse(pyodide.globals.get("json_output"));
            }
            renderRuntimeTelemetry(result.runtime_trace);
            if (result.runtime_trace && result.runtime_trace.executed) {
                activateOutputTab("tab-runtime", false);
            }
        } else {
            renderRuntimeTelemetry(null);
        }

        tgtEditor.setValue(result.code);

        if (weightEditor) {
            weightEditor.setValue(result.weight_script || "# No weight script generated.");
        }

        tgtEditor.setOption("mode", tgtFw === "html" ? "htmlmixed" : "python");

        setTimeout(() => {
            tgtEditor.refresh();
            if (weightEditor) weightEditor.refresh();
        }, 50);

        const tabWeights = document.getElementById("tab-weights");
        if (tabWeights) {
            const hasWeights = Boolean(result.weight_script && result.weight_script.length > 20);
            tabWeights.hidden = !hasWeights;
            if (!hasWeights && tabWeights.getAttribute("aria-selected") === "true") {
                activateOutputTab("tab-trace", false);
            }
        }

        if (result.is_success) {
            consoleEl.textContent = `✅ Success!\n\n--- Engine Logs ---\n${result.logs}`;

            if (tgtFw === "tikz" || srcFw === "tikz") {
                activateOutputTab("tab-render", false);
                setTimeout(() => renderTikZ(result.code), 150);
            } else if (tgtFw === "html" || srcFw === "html") {
                activateOutputTab("tab-render", false);
                renderHtmlDSL(result.code);
            }
        } else {
            consoleEl.textContent = `❌ Error\n\n${result.logs}`;
        }

        if (result.trace_events) {
            if (window.TraceGraph) {
                new window.TraceGraph("trace-visualizer", updateLineHighlight).render(result.trace_events);
            }
            if (timeTravel) {
                timeTravel.loadEvents(result.trace_events);
            }
        }
    } catch (err) {
        console.error("Transpilation JS Error", err);
        consoleEl.textContent += `\n❌ JS Runtime Error:\n${err}`;
    } finally {
        btn.disabled = false;
        btn.textContent = "Run Translation";
        if (rootEl) rootEl.setAttribute("aria-busy", "false");
    }
}

document.addEventListener("DOMContentLoaded", () => {
    if (!document.getElementById("switcheroo-wasm-root")) return;
    document.getElementById("btn-load-engine")?.addEventListener("click", initEngine);
    document.getElementById("btn-convert")?.addEventListener("click", runTranspilation);
    document.getElementById("btn-swap")?.addEventListener("click", swapContext);
    document.getElementById("btn-retro")?.addEventListener("click", toggleRetroMode);
});
