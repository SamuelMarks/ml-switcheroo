/**
 * @fileoverview Accessible switching and keyboard navigation logic for the
 * Vertical Framework Tabs documentation UI (`role="tablist"`).
 *
 * Supports multiple `.op-tabs-container` instances per page, mouse clicks,
 * and WAI-ARIA keyboard navigation (`ArrowDown`, `ArrowUp`, `ArrowRight`,
 * `ArrowLeft`, `Home`, `End`).
 */

/**
 * Activates a specific tab button and its associated tabpanel within its container.
 *
 * @param {HTMLElement} tabBtn - The `<button role="tab">` element to activate.
 * @param {string} [explicitPanelId] - Optional panel ID override.
 * @param {boolean} [moveFocus=false] - Whether to move DOM focus to `tabBtn`.
 * @returns {void}
 */
function activateOpTabElement(tabBtn, explicitPanelId, moveFocus = false) {
    if (!tabBtn) return;
    const container = tabBtn.closest(".op-tabs-container");
    if (!container) return;

    const panelId = explicitPanelId || tabBtn.getAttribute("aria-controls") || "";
    const tabs = container.querySelectorAll(".op-tab-btn");
    const panes = container.querySelectorAll(".op-tab-pane");

    tabs.forEach((btn) => {
        const isCurrent = btn === tabBtn;
        btn.classList.toggle("active", isCurrent);
        btn.setAttribute("aria-selected", isCurrent ? "true" : "false");
        btn.setAttribute("tabindex", isCurrent ? "0" : "-1");
    });

    panes.forEach((pane) => {
        const isTarget = pane.id === panelId;
        pane.classList.toggle("active", isTarget);
        pane.hidden = !isTarget;
        pane.style.display = isTarget ? "block" : "none";
    });

    if (moveFocus) {
        tabBtn.focus();
    }
}

/**
 * Event handler invoked when clicking a framework tab button.
 *
 * @param {Event} evt - DOM click event.
 * @param {string} tabName - Target panel element ID.
 * @returns {void}
 */
function openOpTab(evt, tabName) {
    if (!evt || !evt.currentTarget) return;
    activateOpTabElement(evt.currentTarget, tabName, false);
}

document.addEventListener("keydown", (evt) => {
    const target = evt.target;
    if (!(target instanceof HTMLElement) || !target.classList.contains("op-tab-btn")) {
        return;
    }
    const nav = target.closest(".op-tabs-nav");
    if (!nav) return;

    const tabs = Array.from(nav.querySelectorAll(".op-tab-btn"));
    if (tabs.length === 0) return;

    const currentIdx = tabs.indexOf(target);
    if (currentIdx === -1) return;

    let nextIdx = -1;
    if (evt.key === "ArrowDown" || evt.key === "ArrowRight") {
        nextIdx = (currentIdx + 1) % tabs.length;
    } else if (evt.key === "ArrowUp" || evt.key === "ArrowLeft") {
        nextIdx = (currentIdx - 1 + tabs.length) % tabs.length;
    } else if (evt.key === "Home") {
        nextIdx = 0;
    } else if (evt.key === "End") {
        nextIdx = tabs.length - 1;
    }

    if (nextIdx !== -1) {
        evt.preventDefault();
        const nextBtn = tabs[nextIdx];
        activateOpTabElement(nextBtn, nextBtn.getAttribute("aria-controls") || "", true);
    }
});

if (typeof window !== "undefined") {
    window.openOpTab = openOpTab;
}
