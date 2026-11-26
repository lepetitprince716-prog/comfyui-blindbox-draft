// Zero-build native ES Module ComfyUI frontend extension for
// comfyui-blindbox-draft:
// - Dedicated giant pure-visual 32-tile progressive preview wall on
//   BlindBoxPreviewWall (decoupled from sampler parameters, with 8x4 / 6x6 / 4x8
//   grid toggles, 1-click Fullscreen Wall mode, DNA Lightbox, click multi-select
//   auto-sync to DraftPickAndEnhance, and Abort Now).
// - Compact live status bar on AnimaMultiPromptBatchDraft so parameter controls
//   stay uncluttered.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const STYLE_ID = "comfyui-blindbox-wall-styles";

function injectStyles() {
    if (document.getElementById(STYLE_ID)) return;
    const style = document.createElement("style");
    style.id = STYLE_ID;
    style.textContent = `
.bb-wall-root {
    display: flex;
    flex-direction: column;
    gap: 8px;
    width: 100%;
    height: 100%;
    box-sizing: border-box;
    padding: 10px;
    background: #12141a;
    border: 1px solid #2a2f3d;
    border-radius: 8px;
    color: #e6e9f2;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12px;
    overflow: hidden;
}
.bb-wall-root.bb-fullscreen {
    position: fixed !important;
    inset: 14px !important;
    width: auto !important;
    height: auto !important;
    z-index: 99990 !important;
    padding: 14px !important;
    border: 1px solid #3b82f6 !important;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.85) !important;
    background: #0e1016 !important;
}
.bb-mini-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    width: 100%;
    box-sizing: border-box;
    padding: 5px 8px;
    background: #141821;
    border: 1px solid #2a2f3d;
    border-radius: 6px;
    color: #cbd5e1;
    font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 11px;
}
.bb-wall-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding-bottom: 6px;
    border-bottom: 1px solid #252a36;
    flex: 0 0 auto;
}
.bb-wall-meta {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
.bb-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    background: #1e2330;
    border: 1px solid #30374a;
    color: #cfd6e8;
}
.bb-pill.running { background: #1d2d44; border-color: #3b82f6; color: #93c5fd; }
.bb-pill.done { background: #163326; border-color: #22c55e; color: #86efac; }
.bb-pill.aborted { background: #3b2416; border-color: #f59e0b; color: #fcd34d; }
.bb-wall-actions {
    display: flex;
    align-items: center;
    gap: 5px;
}
.bb-btn {
    padding: 3px 9px;
    border-radius: 5px;
    border: 1px solid #353c4f;
    background: #1d222e;
    color: #e2e8f0;
    font-size: 11px;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.bb-btn:hover { background: #2a3142; border-color: #4b556d; }
.bb-btn.primary { background: #1c2d4a; border-color: #3b82f6; color: #bfdbfe; }
.bb-btn.primary:hover { background: #243b61; }
.bb-btn.danger { background: #3b1c22; border-color: #ef4444; color: #fca5a5; }
.bb-btn.danger:hover { background: #52232c; }
.bb-wall-grid {
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    grid-auto-rows: max-content;
    gap: 8px;
    overflow-y: auto;
    padding-right: 4px;
    flex: 1 1 auto;
    min-height: 0;
    align-content: start;
    align-items: start;
}
.bb-wall-grid.cols-6 {
    grid-template-columns: repeat(6, minmax(0, 1fr));
}
.bb-wall-grid.cols-4 {
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
}
.bb-tile {
    position: relative;
    width: 100%;
    align-self: start;
    box-sizing: border-box;
    border-radius: 6px;
    overflow: hidden;
    background: linear-gradient(135deg, #1b1f2a 25%, #232836 50%, #1b1f2a 75%);
    background-size: 200% 200%;
    border: 2px solid #252b38;
    cursor: pointer;
    user-select: none;
    transition: border-color 0.15s ease, transform 0.12s ease, box-shadow 0.15s ease;
}
.bb-tile::before {
    content: "";
    display: block;
    padding-top: 133.3333%;
}
.bb-tile.pending {
    animation: bbShimmer 1.8s infinite linear;
}
@keyframes bbShimmer {
    0% { background-position: 100% 0; }
    100% { background-position: -100% 0; }
}
.bb-tile:hover {
    border-color: #60a5fa;
    transform: translateY(-1px);
}
.bb-tile.selected {
    border-color: #10b981;
    box-shadow: 0 0 0 2px rgba(16, 185, 129, 0.35);
}
.bb-tile img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
    opacity: 0;
    transition: filter 0.35s ease, opacity 0.25s ease;
}
.bb-tile.stage-preview img {
    opacity: 0.92;
    filter: blur(2.4px) saturate(0.95);
}
.bb-tile.stage-final img {
    opacity: 1;
    filter: blur(0px);
}
.bb-tile-num {
    position: absolute;
    top: 4px;
    left: 4px;
    padding: 1px 5px;
    border-radius: 4px;
    background: rgba(10, 12, 18, 0.8);
    color: #f8fafc;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.02em;
    pointer-events: none;
}
.bb-tile-rarity {
    position: absolute;
    top: 4px;
    right: 4px;
    padding: 1px 5px;
    border-radius: 4px;
    font-size: 9px;
    font-weight: 700;
    pointer-events: none;
}
.bb-rarity-N { background: rgba(71, 85, 105, 0.85); color: #e2e8f0; }
.bb-rarity-R { background: rgba(37, 99, 235, 0.85); color: #dbeafe; }
.bb-rarity-SR { background: rgba(147, 51, 234, 0.88); color: #f3e8ff; }
.bb-rarity-SSR { background: rgba(217, 119, 6, 0.92); color: #fef3c7; }
.bb-tile-chip {
    position: absolute;
    left: 3px;
    right: 3px;
    bottom: 3px;
    padding: 2px 5px;
    border-radius: 4px;
    background: rgba(10, 12, 18, 0.78);
    color: #cbd5e1;
    font-size: 9px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    pointer-events: none;
}
.bb-tile-check {
    position: absolute;
    bottom: 24px;
    right: 5px;
    width: 20px;
    height: 20px;
    border-radius: 999px;
    background: #10b981;
    color: #06281c;
    font-size: 12px;
    font-weight: 800;
    display: none;
    align-items: center;
    justify-content: center;
    pointer-events: none;
}
.bb-tile.selected .bb-tile-check { display: flex; }
.bb-tile-zoom {
    position: absolute;
    bottom: 24px;
    left: 5px;
    padding: 2px 5px;
    border-radius: 4px;
    border: none;
    background: rgba(15, 23, 42, 0.84);
    color: #e2e8f0;
    font-size: 11px;
    cursor: pointer;
    opacity: 0;
    transition: opacity 0.15s ease;
}
.bb-tile:hover .bb-tile-zoom { opacity: 1; }
.bb-lightbox {
    position: fixed;
    inset: 0;
    z-index: 99999;
    background: rgba(8, 10, 15, 0.88);
    backdrop-filter: blur(4px);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
}
.bb-lightbox-card {
    display: flex;
    flex-direction: row;
    gap: 18px;
    max-width: 1020px;
    max-height: 92vh;
    background: #151922;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 16px;
    color: #e2e8f0;
    overflow: auto;
}
.bb-lightbox-img {
    max-height: 82vh;
    max-width: 580px;
    border-radius: 6px;
    object-fit: contain;
    background: #0b0d12;
}
.bb-lightbox-info {
    display: flex;
    flex-direction: column;
    gap: 10px;
    min-width: 260px;
    max-width: 380px;
    font-size: 12px;
}
.bb-lightbox-prompt {
    background: #0d1017;
    border: 1px solid #263042;
    border-radius: 6px;
    padding: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    line-height: 1.45;
    max-height: 280px;
    overflow-y: auto;
    word-break: break-word;
}
`;
    document.head.appendChild(style);
}

const ALL_WALL_CONTROLLERS = new Set();
const ALL_SAMPLER_BARS = new Set();

function formatTileNum(slotIdx) {
    return String(slotIdx + 1).padStart(2, "0");
}

function findDownstreamNodes(sourceNode, targetClass) {
    const graph = app.graph;
    if (!graph || !sourceNode) return [];
    const found = new Set();
    const visited = new Set();
    const queue = [sourceNode];

    while (queue.length > 0) {
        const cur = queue.shift();
        if (!cur || visited.has(cur.id)) continue;
        visited.add(cur.id);
        if (cur !== sourceNode && cur.comfyClass === targetClass) {
            found.add(cur);
            continue;
        }
        if (Array.isArray(cur.outputs)) {
            for (const out of cur.outputs) {
                if (!out || !Array.isArray(out.links)) continue;
                for (const linkId of out.links) {
                    const link = graph.links?.[linkId];
                    if (!link) continue;
                    const next = graph.getNodeById?.(link.target_id);
                    if (next && !visited.has(next.id)) {
                        queue.push(next);
                    }
                }
            }
        }
    }
    return Array.from(found);
}

function findEnhanceTargets(wallNode) {
    const direct = findDownstreamNodes(wallNode, "DraftPickAndEnhance");
    if (direct.length > 0) return direct;
    const graph = app.graph;
    if (!graph || !Array.isArray(graph._nodes)) return [];
    return graph._nodes.filter((n) => n && n.comfyClass === "DraftPickAndEnhance");
}

function setNodeWidgetValue(node, name, value) {
    if (!node || !Array.isArray(node.widgets)) return;
    const w = node.widgets.find((item) => item.name === name);
    if (!w) return;
    w.value = value;
    if (typeof w.callback === "function") {
        try {
            w.callback(value, app.canvas, node);
        } catch (_) {}
    }
    node.setDirtyCanvas?.(true, true);
}

function openLightbox(tileState, onToggleSelect) {
    const overlay = document.createElement("div");
    overlay.className = "bb-lightbox";

    const card = document.createElement("div");
    card.className = "bb-lightbox-card";
    card.addEventListener("click", (e) => e.stopPropagation());

    const img = document.createElement("img");
    img.className = "bb-lightbox-img";
    img.src = tileState.image || "";

    const info = document.createElement("div");
    info.className = "bb-lightbox-info";

    const title = document.createElement("div");
    title.style.fontWeight = "700";
    title.style.fontSize = "14px";
    title.textContent = `[#${formatTileNum(tileState.slot_idx)}] ${tileState.rarity || "N"}${tileState.wildcard ? " ★ Wildcard" : ""} — ${tileState.group_label || "Base"}`;

    const meta = document.createElement("div");
    meta.style.color = "#94a3b8";
    meta.textContent = `Seed: ${tileState.seed ?? "-"} | Shift: ${tileState.shift ?? "-"} | Stage: ${tileState.stage || "pending"}`;

    const loraBox = document.createElement("div");
    loraBox.style.color = "#a5f3fc";
    loraBox.textContent = tileState.lora_chips?.length
        ? `LoRAs: ${tileState.lora_chips.join(" + ")}`
        : "LoRAs: Tags Only";

    const promptBox = document.createElement("div");
    promptBox.className = "bb-lightbox-prompt";
    promptBox.textContent = tileState.prompt || "(No prompt recorded yet)";

    const btnRow = document.createElement("div");
    btnRow.style.display = "flex";
    btnRow.style.gap = "8px";
    btnRow.style.flexWrap = "wrap";

    const pickBtn = document.createElement("button");
    pickBtn.className = "bb-btn";
    pickBtn.textContent = tileState.selected ? "Unselect Tile" : "Select for Enhance";
    pickBtn.onclick = () => {
        onToggleSelect(tileState.slot_idx);
        pickBtn.textContent = tileState.selected ? "Unselect Tile" : "Select for Enhance";
    };

    const copyBtn = document.createElement("button");
    copyBtn.className = "bb-btn";
    copyBtn.textContent = "Copy Prompt";
    copyBtn.onclick = async () => {
        try {
            await navigator.clipboard.writeText(tileState.prompt || "");
            copyBtn.textContent = "Copied!";
            setTimeout(() => { copyBtn.textContent = "Copy Prompt"; }, 1200);
        } catch (_) {}
    };

    const closeBtn = document.createElement("button");
    closeBtn.className = "bb-btn";
    closeBtn.textContent = "Close";
    closeBtn.onclick = () => overlay.remove();

    btnRow.append(pickBtn, copyBtn, closeBtn);
    info.append(title, meta, loraBox, promptBox, btnRow);
    card.append(img, info);
    overlay.append(card);
    overlay.addEventListener("click", () => overlay.remove());
    document.body.appendChild(overlay);
}

class BlindBoxWallController {
    constructor(node) {
        this.node = node;
        this.runId = "";
        this.count = 32;
        this.completedCount = 0;
        this.selectedSlots = new Set();
        this.tiles = new Map();
        this.colsModes = [8, 6, 4];
        this.colsIdx = 0;
        this.isFullscreen = false;
        this._origParent = null;
        this._origNextSibling = null;
        this._escHandler = (e) => {
            if (e.key === "Escape" && this.isFullscreen) {
                this.toggleFullscreen(false);
            }
        };

        this.root = document.createElement("div");
        this.root.className = "bb-wall-root";

        this.bar = document.createElement("div");
        this.bar.className = "bb-wall-bar";

        this.metaBox = document.createElement("div");
        this.metaBox.className = "bb-wall-meta";

        this.statusPill = document.createElement("span");
        this.statusPill.className = "bb-pill";
        this.statusPill.textContent = "Idle — Run Sampler to stream 32 tiles";

        this.pickPill = document.createElement("span");
        this.pickPill.className = "bb-pill";
        this.pickPill.textContent = "Picked: none";

        this.metaBox.append(this.statusPill, this.pickPill);

        this.actionsBox = document.createElement("div");
        this.actionsBox.className = "bb-wall-actions";

        this.colsBtn = document.createElement("button");
        this.colsBtn.className = "bb-btn";
        this.colsBtn.textContent = "8 cols";
        this.colsBtn.title = "Cycle grid size: 8 cols / 6 cols / 4 cols (bigger tiles)";
        this.colsBtn.onclick = () => {
            this.colsIdx = (this.colsIdx + 1) % this.colsModes.length;
            const cols = this.colsModes[this.colsIdx];
            this.grid.classList.remove("cols-6", "cols-4");
            if (cols === 6) this.grid.classList.add("cols-6");
            if (cols === 4) this.grid.classList.add("cols-4");
            this.colsBtn.textContent = `${cols} cols`;
        };

        this.fsBtn = document.createElement("button");
        this.fsBtn.className = "bb-btn primary";
        this.fsBtn.textContent = "⛶ Fullscreen";
        this.fsBtn.title = "Expand 32-tile wall across full window (Esc to exit)";
        this.fsBtn.onclick = () => this.toggleFullscreen(!this.isFullscreen);

        this.clearBtn = document.createElement("button");
        this.clearBtn.className = "bb-btn";
        this.clearBtn.textContent = "Clear";
        this.clearBtn.onclick = () => {
            this.selectedSlots.clear();
            for (const st of this.tiles.values()) {
                st.selected = false;
                st.el.classList.remove("selected");
            }
            this.syncToEnhanceNodes();
        };

        this.abortBtn = document.createElement("button");
        this.abortBtn.className = "bb-btn danger";
        this.abortBtn.textContent = "Abort";
        this.abortBtn.title = "Stop early — completed tiles stay persisted for instant Enhance";
        this.abortBtn.onclick = () => api.interrupt();

        this.actionsBox.append(this.colsBtn, this.fsBtn, this.clearBtn, this.abortBtn);
        this.bar.append(this.metaBox, this.actionsBox);

        this.grid = document.createElement("div");
        this.grid.className = "bb-wall-grid";

        this.root.append(this.bar, this.grid);
        this.resetGrid(32, []);
    }

    toggleFullscreen(enable) {
        if (enable === this.isFullscreen) return;
        this.isFullscreen = enable;
        if (enable) {
            this._origParent = this.root.parentNode;
            this._origNextSibling = this.root.nextSibling;
            document.body.appendChild(this.root);
            this.root.classList.add("bb-fullscreen");
            this.fsBtn.textContent = "✕ Exit Fullscreen";
            window.addEventListener("keydown", this._escHandler);
        } else {
            window.removeEventListener("keydown", this._escHandler);
            this.root.classList.remove("bb-fullscreen");
            if (this._origParent) {
                if (this._origNextSibling && this._origNextSibling.parentNode === this._origParent) {
                    this._origParent.insertBefore(this.root, this._origNextSibling);
                } else {
                    this._origParent.appendChild(this.root);
                }
            }
            this.fsBtn.textContent = "⛶ Fullscreen";
        }
    }

    dispose() {
        if (this.isFullscreen) {
            this.toggleFullscreen(false);
        }
        window.removeEventListener("keydown", this._escHandler);
    }

    resetGrid(count, cardsMeta) {
        this.count = Math.max(1, count || 32);
        this.completedCount = 0;
        this.selectedSlots.clear();
        this.tiles.clear();
        this.grid.innerHTML = "";

        const metaBySlot = new Map();
        for (const c of cardsMeta || []) {
            metaBySlot.set(c.slot_idx, c);
        }

        for (let slot = 0; slot < this.count; slot++) {
            const meta = metaBySlot.get(slot) || {};
            const el = document.createElement("div");
            el.className = "bb-tile pending";

            const img = document.createElement("img");
            img.alt = `Tile #${formatTileNum(slot)}`;

            const num = document.createElement("span");
            num.className = "bb-tile-num";
            num.textContent = `#${formatTileNum(slot)}`;

            const rarity = document.createElement("span");
            const rVal = meta.rarity || "N";
            rarity.className = `bb-tile-rarity bb-rarity-${rVal}`;
            rarity.textContent = meta.wildcard ? `${rVal}★` : rVal;

            const chip = document.createElement("span");
            chip.className = "bb-tile-chip";
            chip.textContent = meta.group_label || "waiting...";

            const check = document.createElement("span");
            check.className = "bb-tile-check";
            check.textContent = "✓";

            const zoomBtn = document.createElement("button");
            zoomBtn.className = "bb-tile-zoom";
            zoomBtn.textContent = "🔍";
            zoomBtn.title = "Inspect full image, prompt & LoRAs";

            el.append(img, num, rarity, chip, check, zoomBtn);

            const state = {
                slot_idx: slot,
                card_idx: meta.card_idx ?? slot,
                group_label: meta.group_label || "",
                rarity: rVal,
                wildcard: !!meta.wildcard,
                seed: meta.seed,
                shift: meta.shift,
                lora_chips: meta.lora_chips || [],
                prompt: meta.prompt || "",
                stage: "pending",
                image: "",
                selected: false,
                el,
                img,
                chip,
                rarityEl: rarity,
            };

            el.addEventListener("click", () => this.toggleSelect(slot));
            el.addEventListener("dblclick", (e) => {
                e.stopPropagation();
                openLightbox(state, (s) => this.toggleSelect(s));
            });
            zoomBtn.addEventListener("click", (e) => {
                e.stopPropagation();
                openLightbox(state, (s) => this.toggleSelect(s));
            });

            this.tiles.set(slot, state);
            this.grid.append(el);
        }
        this.updatePickPill();
    }

    toggleSelect(slotIdx) {
        const st = this.tiles.get(slotIdx);
        if (!st) return;
        if (this.selectedSlots.has(slotIdx)) {
            this.selectedSlots.delete(slotIdx);
            st.selected = false;
            st.el.classList.remove("selected");
        } else {
            this.selectedSlots.add(slotIdx);
            st.selected = true;
            st.el.classList.add("selected");
        }
        this.updatePickPill();
        this.syncToEnhanceNodes();
    }

    updatePickPill() {
        const sorted = Array.from(this.selectedSlots).sort((a, b) => a - b);
        this.pickPill.textContent = sorted.length
            ? `Picked: ${sorted.map((s) => `#${formatTileNum(s)}`).join(", ")}`
            : "Picked: none";
    }

    syncToEnhanceNodes() {
        const sorted = Array.from(this.selectedSlots).sort((a, b) => a - b);
        const indicesStr = sorted.map((s) => String(s + 1)).join(",");
        const targets = findEnhanceTargets(this.node);
        for (const target of targets) {
            if (indicesStr) {
                setNodeWidgetValue(target, "selected_indices", indicesStr);
            }
            if (this.runId) {
                setNodeWidgetValue(target, "run_id_fallback", this.runId);
            }
        }
    }

    onRunStart(data) {
        this.runId = data.run_id || "";
        this.resetGrid(data.count || 32, data.cards || []);
        this.statusPill.className = "bb-pill running";
        this.statusPill.textContent = `Dealing 0/${this.count} · Chaos ${data.chaos ?? "?"} · ${data.groups ?? 1} LoRA grp`;
        this.syncToEnhanceNodes();
    }

    onTile(data) {
        const slot = data.slot_idx;
        const st = this.tiles.get(slot);
        if (!st) return;
        const wasFinal = st.stage === "final";

        st.stage = data.stage || "preview";
        st.image = data.image || st.image;
        st.group_label = data.group_label || st.group_label;
        st.lora_chips = data.lora_chips || st.lora_chips;
        st.prompt = data.prompt || st.prompt;
        st.seed = data.seed ?? st.seed;
        st.shift = data.shift ?? st.shift;

        if (data.image) {
            st.img.src = data.image;
        }
        st.el.classList.remove("pending", "stage-preview", "stage-final");
        st.el.classList.add(st.stage === "final" ? "stage-final" : "stage-preview");
        st.chip.textContent =
            st.stage === "final"
                ? st.group_label || "Ready"
                : `step ${data.step}/${data.total_steps} · ${st.group_label || ""}`;

        if (st.stage === "final" && !wasFinal) {
            this.completedCount += 1;
            this.statusPill.className = "bb-pill running";
            this.statusPill.textContent = `Dealing ${this.completedCount}/${this.count}`;
        }
    }

    onRunDone(data) {
        this.runId = data.run_id || this.runId;
        const doneCount = Array.isArray(data.completed_slots) ? data.completed_slots.length : this.completedCount;
        if (data.status === "aborted") {
            this.statusPill.className = "bb-pill aborted";
            this.statusPill.textContent = `Aborted · ${doneCount}/${this.count} saved (${data.elapsed_s ?? "?"}s)`;
        } else {
            this.statusPill.className = "bb-pill done";
            this.statusPill.textContent = `Done · ${doneCount}/${this.count} in ${data.elapsed_s ?? "?"}s (cache misses: ${data.lora_cache_misses ?? 0})`;
        }
        this.syncToEnhanceNodes();
    }
}

class SamplerStatusBarController {
    constructor(node) {
        this.node = node;
        this.count = 32;
        this.done = 0;

        this.root = document.createElement("div");
        this.root.className = "bb-mini-bar";

        this.label = document.createElement("span");
        this.label.textContent = "Sampler ready · connect BlindBox 32-Tile Preview Wall";

        const abortBtn = document.createElement("button");
        abortBtn.className = "bb-btn danger";
        abortBtn.textContent = "Abort";
        abortBtn.onclick = () => api.interrupt();

        this.root.append(this.label, abortBtn);
    }

    onRunStart(data) {
        this.count = data.count || 32;
        this.done = 0;
        this.label.textContent = `Dealing 0/${this.count} · ${data.groups ?? 1} LoRA grp`;
    }

    onTile(data) {
        if (data.stage === "final") {
            this.done = Math.min(this.count, this.done + 1);
            this.label.textContent = `Dealing ${this.done}/${this.count}...`;
        }
    }

    onRunDone(data) {
        const doneCount = Array.isArray(data.completed_slots) ? data.completed_slots.length : this.done;
        this.label.textContent =
            data.status === "aborted"
                ? `Aborted (${doneCount}/${this.count} saved)`
                : `Done ${doneCount}/${this.count} in ${data.elapsed_s ?? "?"}s`;
    }
}

function dispatchEvent(methodName, detail) {
    if (!detail) return;
    const samplerId = detail.node_id ? String(detail.node_id) : "";
    const graph = app.graph;
    const samplerNode =
        samplerId && graph
            ? graph.getNodeById?.(Number(samplerId)) || graph.getNodeById?.(samplerId)
            : null;

    // 1. Update compact status bar on the emitting sampler node
    if (samplerNode && samplerNode._blindboxBar) {
        samplerNode._blindboxBar[methodName](detail);
    } else if (!samplerId) {
        for (const bar of ALL_SAMPLER_BARS) {
            bar[methodName](detail);
        }
    }

    // 2. Route live tile stream to downstream connected BlindBoxPreviewWall node(s)
    let delivered = false;
    if (samplerNode) {
        const walls = findDownstreamNodes(samplerNode, "BlindBoxPreviewWall");
        for (const wNode of walls) {
            if (wNode._blindboxWall) {
                wNode._blindboxWall[methodName](detail);
                delivered = true;
            }
        }
    }
    // Fallback: broadcast to all BlindBoxPreviewWall nodes on the active graph
    if (!delivered) {
        const graphWalls = Array.isArray(graph?._nodes)
            ? graph._nodes.filter((n) => n && n._blindboxWall).map((n) => n._blindboxWall)
            : [];
        const targets = graphWalls.length > 0 ? graphWalls : Array.from(ALL_WALL_CONTROLLERS);
        for (const ctrl of targets) {
            ctrl[methodName](detail);
        }
    }
}

app.registerExtension({
    name: "comfyui.blindbox.draft.wall",
    async setup() {
        injectStyles();
        api.addEventListener("blindbox.run_start", (ev) => dispatchEvent("onRunStart", ev.detail));
        api.addEventListener("blindbox.draft_tile", (ev) => dispatchEvent("onTile", ev.detail));
        api.addEventListener("blindbox.run_done", (ev) => dispatchEvent("onRunDone", ev.detail));
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name === "BlindBoxPreviewWall") {
            const origCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const ret = origCreated ? origCreated.apply(this, arguments) : undefined;
                injectStyles();
                const ctrl = new BlindBoxWallController(this);
                this._blindboxWall = ctrl;
                ALL_WALL_CONTROLLERS.add(ctrl);

                if (typeof this.addDOMWidget === "function") {
                    this.addDOMWidget("blindbox_preview_wall", "custom", ctrl.root, {
                        serialize: false,
                        hideOnZoom: false,
                    });
                }
                this.setSize([1200, 880]);
                return ret;
            };

            const origRemoved = nodeType.prototype.onRemoved;
            nodeType.prototype.onRemoved = function () {
                if (this._blindboxWall) {
                    this._blindboxWall.dispose?.();
                    ALL_WALL_CONTROLLERS.delete(this._blindboxWall);
                }
                return origRemoved ? origRemoved.apply(this, arguments) : undefined;
            };
            return;
        }

        if (nodeData.name === "AnimaMultiPromptBatchDraft") {
            const origCreated = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const ret = origCreated ? origCreated.apply(this, arguments) : undefined;
                injectStyles();
                const bar = new SamplerStatusBarController(this);
                this._blindboxBar = bar;
                ALL_SAMPLER_BARS.add(bar);

                if (typeof this.addDOMWidget === "function") {
                    this.addDOMWidget("blindbox_sampler_status", "custom", bar.root, {
                        serialize: false,
                        hideOnZoom: false,
                    });
                }
                this.setSize([380, 380]);
                return ret;
            };

            const origRemoved = nodeType.prototype.onRemoved;
            nodeType.prototype.onRemoved = function () {
                if (this._blindboxBar) {
                    ALL_SAMPLER_BARS.delete(this._blindboxBar);
                }
                return origRemoved ? origRemoved.apply(this, arguments) : undefined;
            };
        }
    },
});
