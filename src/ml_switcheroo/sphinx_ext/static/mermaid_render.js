/**
 * @fileoverview Accessible client-side Mermaid.js v12 diagram renderer for ml-switcheroo docs.
 *
 * Renders `.switcheroo-mermaid` containers emitted by `MermaidDiagramDirective` without
 * colliding with `sphinx-immaterial`'s closed-Shadow-DOM `pre.mermaid` observer, and
 * re-renders diagrams automatically when switching between light and slate color palettes.
 */

let switcherooMermaidCounter = 0;

/**
 * Escapes HTML special characters for safe error banner interpolation.
 *
 * @param {unknown} raw - Raw text to escape.
 * @returns {string} HTML-entity-escaped string.
 */
function escapeMermaidErrorHtml(raw) {
    return String(raw ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

/**
 * Resolves the active Mermaid theme name from `sphinx-immaterial`'s `data-md-color-scheme`.
 *
 * @returns {"dark"|"neutral"} Mermaid theme identifier.
 */
function detectMermaidTheme() {
    if (document.body && document.body.getAttribute("data-md-color-scheme") === "slate") {
        return "dark";
    }
    return "neutral";
}

/**
 * Initializes `window.mermaid` and renders all `.switcheroo-mermaid` blocks on the page.
 *
 * @returns {Promise<void>} Resolves once all diagrams finish rendering.
 */
async function renderSwitcherooMermaidDiagrams() {
    if (typeof mermaid === "undefined") {
        return;
    }
    if (document.fonts && document.fonts.ready) {
        try {
            await document.fonts.ready;
        } catch (_fontErr) {
            // Proceed with fallback font metrics if FontFaceSet readiness rejects
        }
    }

    const activeTheme = detectMermaidTheme();
    mermaid.initialize({
        startOnLoad: false,
        theme: activeTheme,
        securityLevel: "strict",
    });
    window.__switcherooMermaidInitialized = true;
    window.__switcherooMermaidTheme = activeTheme;

    const containers = Array.from(document.querySelectorAll(".switcheroo-mermaid"));
    for (const el of containers) {
        const rawSource = el.dataset.mermaidSource !== undefined
            ? el.dataset.mermaidSource
            : (el.textContent || "");
        if (el.dataset.mermaidSource === undefined) {
            el.dataset.mermaidSource = rawSource;
        }
        const trimmed = rawSource.trim();
        if (!trimmed) {
            continue;
        }

        try {
            const renderId = `switcheroo-mmd-${switcherooMermaidCounter++}`;
            const result = await mermaid.render(renderId, trimmed);
            el.innerHTML = result.svg;
            el.setAttribute("data-mermaid-rendered", "true");
        } catch (err) {
            const detail = escapeMermaidErrorHtml(err && err.message ? err.message : String(err));
            el.innerHTML = `<div class="render-error-banner" role="alert"><strong>Diagram Render Error:</strong><br/>${detail}</div>`;
            el.setAttribute("data-mermaid-rendered", "error");
        }
    }
}

document.addEventListener("DOMContentLoaded", () => {
    void renderSwitcherooMermaidDiagrams();

    if (typeof MutationObserver !== "undefined" && document.body) {
        const observer = new MutationObserver(() => {
            const nextTheme = detectMermaidTheme();
            if (nextTheme !== window.__switcherooMermaidTheme) {
                void renderSwitcherooMermaidDiagrams();
            }
        });
        observer.observe(document.body, {
            attributes: true,
            attributeFilter: ["data-md-color-scheme"],
        });
    }
});
