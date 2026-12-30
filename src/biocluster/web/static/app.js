/* Bio Cluster web app.
   The server (web/server.py) runs the same pipeline code as the desktop app;
   this script is only the interface. No framework and no build step: plain
   DOM, Plotly for the two charts. */
"use strict";

/* ======================================================================
   Utilities
   ====================================================================== */
const $ = (sel, root = document) => root.querySelector(sel);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  let value;
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
      else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
      else if (k === "value") value = v;
      else if (k === "checked" || k === "disabled" || k === "selected" || k === "open") el[k] = !!v;
      else el.setAttribute(k, v === true ? "" : v);
    }
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  if (value !== undefined) el.value = value;
  return el;
}

const ICONS = {
  folder: '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
  play: '<polygon points="6 3 20 12 6 21 6 3"/>',
  stop: '<rect width="14" height="14" x="5" y="5" rx="2"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2m-7.07-14.07 1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
  moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
  undo: '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>',
  redo: '<path d="M21 7v6h-6"/><path d="M3 17a9 9 0 0 1 9-9 9 9 0 0 1 6 2.3l3 2.7"/>',
  save: '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
  upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" x2="12" y1="3" y2="15"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>',
  globe: '<circle cx="12" cy="12" r="10"/><path d="M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20"/><path d="M2 12h20"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  bang: '<path d="M12 7v6"/><path d="M12 17h.01"/>',
  alert: '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
  cpu: '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
  sparkles: '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>',
  search: '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
  chevR: '<path d="m9 18 6-6-6-6"/>',
  chevL: '<path d="m15 18-6-6 6-6"/>',
  refresh: '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>',
  external: '<path d="M15 3h6v6"/><path d="M10 14 21 3"/><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>',
  trash: '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>',
  image: '<rect width="18" height="18" x="3" y="3" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>',
  layers: '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
  drive: '<line x1="22" x2="2" y1="12" y2="12"/><path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/><line x1="6" x2="6.01" y1="16" y2="16"/>',
  clock: '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
  arrowR: '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
  arrowUp: '<path d="m5 12 7-7 7 7"/><path d="M12 19V5"/>',
  table: '<path d="M12 3v18"/><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/>',
  chart: '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
  noise: '<circle cx="12" cy="12" r="9" stroke-dasharray="3.2 3.2"/>',
  ban: '<circle cx="12" cy="12" r="10"/><path d="m4.9 4.9 14.2 14.2"/>',
  reset: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
  file: '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/>',
  database: '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
  tag: '<path d="M12.586 2.586A2 2 0 0 0 11.172 2H4a2 2 0 0 0-2 2v7.172a2 2 0 0 0 .586 1.414l8.704 8.704a2.426 2.426 0 0 0 3.42 0l6.58-6.58a2.426 2.426 0 0 0 0-3.42z"/><circle cx="7.5" cy="7.5" r=".5" fill="currentColor"/>',
  target: '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
  sliders: '<line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/>',
};

function icon(name, size = 16, sw = 2) {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  s.setAttribute("viewBox", "0 0 24 24");
  s.setAttribute("width", size);
  s.setAttribute("height", size);
  s.setAttribute("fill", "none");
  s.setAttribute("stroke", "currentColor");
  s.setAttribute("stroke-width", sw);
  s.setAttribute("stroke-linecap", "round");
  s.setAttribute("stroke-linejoin", "round");
  s.setAttribute("aria-hidden", "true");
  s.innerHTML = ICONS[name] || "";
  return s;
}

async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: { "X-BioCluster": "1" } };
  if (opts.body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(opts.body);
  }
  const res = await fetch(path, init);
  let data = null;
  try { data = await res.json(); } catch (e) { /* not JSON */ }
  if (!res.ok) {
    const err = new Error((data && data.error) || `Request failed (${res.status})`);
    err.trace = data && data.trace;
    throw err;
  }
  return data;
}

const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString("en-US"));
const fmtPct = (x, d = 1) => (x == null ? "—" : `${(x * 100).toFixed(d)}%`);
const basename = (p) => String(p).split(/[\\/]/).pop();
const isNum = (v) => typeof v === "number" && isFinite(v);
function fnum(v) {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return isFinite(n) ? n : null;
}
const clamp01 = (x) => Math.max(0, Math.min(1, x));
const cssVar = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

function store(key, val) { try { localStorage.setItem(key, JSON.stringify(val)); } catch (e) { /* storage off */ } }
function recall(key) { try { return JSON.parse(localStorage.getItem(key)); } catch (e) { return null; } }

function download(name, text, type = "text/csv") {
  const url = URL.createObjectURL(new Blob([text], { type: type + ";charset=utf-8" }));
  const a = h("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function toCSV(columns, rows) {
  const esc = (v) => {
    if (v === null || v === undefined) return "";
    const s = String(v);
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.join(","), ...rows.map((r) => columns.map((c) => esc(r[c])).join(","))].join("\r\n") + "\r\n";
}

/* ---------- Toasts and dialogs ---------- */
function toast(msg, kind = "good", action) {
  const t = h("div", { class: `toast ${kind}`, role: "status" },
    icon(kind === "bad" ? "alert" : kind === "info" ? "info" : "check", 16),
    h("div", null, msg, action ? h("div", { style: { marginTop: "8px" } },
      h("button", { class: "btn sm accent", onclick: () => { action.run(); t.remove(); } }, action.label)) : null));
  $("#toasts").append(t);
  setTimeout(() => t.remove(), action ? 14000 : 5200);
}

function dialog({ title, body, buttons, size = "sm" }) {
  return new Promise((resolve) => {
    const close = (v) => { bd.remove(); document.removeEventListener("keydown", onKey); resolve(v); };
    const onKey = (e) => { if (e.key === "Escape") close(null); };
    const foot = h("div", { class: "modal-foot" },
      buttons.map((b) => h("button", { class: `btn ${b.class || ""}`, onclick: () => close(b.value) }, b.label)));
    const bd = h("div", { class: "modal-backdrop", onclick: (e) => { if (e.target === bd) close(null); } },
      h("div", { class: `modal ${size}`, role: "dialog", "aria-modal": "true", "aria-label": title },
        h("div", { class: "modal-head" }, h("h3", null, title)),
        h("div", { class: "modal-body" }, body),
        foot));
    document.body.append(bd);
    document.addEventListener("keydown", onKey);
    const primary = foot.querySelector(".btn.primary, .btn.danger, .btn.accent, .btn.special");
    (primary || foot.lastChild).focus();
  });
}

function showError(title, err) {
  const body = [h("p", { style: { margin: "0 0 10px", whiteSpace: "pre-line" } }, err.message || String(err))];
  if (err.trace) body.push(h("details", null, h("summary", { style: { cursor: "pointer", color: "var(--ink-3)" } }, "Technical details"), h("pre", null, err.trace)));
  return dialog({ title, body, buttons: [{ label: "Close", value: true, class: "primary" }], size: "" });
}

const confirmBox = (title, text, okLabel = "OK", okClass = "primary") =>
  dialog({ title, body: h("p", { style: { margin: 0 } }, text),
    buttons: [{ label: "Cancel", value: false, class: "ghost" }, { label: okLabel, value: true, class: okClass }] });

/* ---------- Hover tooltips ([data-tip]) ---------- */
(function tooltips() {
  let bubble = null;
  const show = (el) => {
    hide();
    bubble = h("div", { class: "tip-bubble", role: "tooltip" }, el.dataset.tip);
    document.body.append(bubble);
    const r = el.getBoundingClientRect();
    const b = bubble.getBoundingClientRect();
    let top = r.bottom + 8;
    if (top + b.height > innerHeight - 8) top = r.top - b.height - 8;
    const left = Math.min(Math.max(8, r.left + r.width / 2 - b.width / 2), innerWidth - b.width - 8);
    Object.assign(bubble.style, { top: `${top}px`, left: `${left}px` });
  };
  const hide = () => { if (bubble) { bubble.remove(); bubble = null; } };
  document.addEventListener("mouseover", (e) => { const t = e.target.closest("[data-tip]"); if (t) show(t); });
  document.addEventListener("mouseout", (e) => { if (e.target.closest("[data-tip]")) hide(); });
  document.addEventListener("focusin", (e) => { const t = e.target.closest("[data-tip]"); if (t) show(t); });
  document.addEventListener("focusout", hide);
  document.addEventListener("scroll", hide, true);
})();

const tip = (text) => h("span", { class: "tip", tabindex: "0", "data-tip": text, "aria-label": text }, icon("info", 13));

/* ======================================================================
   State
   ====================================================================== */
const TIERS = {
  auto_accept: { label: "Auto-accepted", short: "Auto", icon: "check", color: "--good", symbol: "circle" },
  review: { label: "Review", short: "Review", icon: "bang", color: "--warning", symbol: "diamond" },
  human_required: { label: "Human required", short: "Human", icon: "x", color: "--critical", symbol: "x" },
};
const TIER_PRIO = { human_required: 0, review: 1, auto_accept: 2 };
const SEED_AWARE = new Set(["kmeans", "spectral", "gmm"]);
const POOL_OPTIONS = [
  ["", "Model default"],
  ["token", "CLS token (subject small in frame)"],
  ["avg", "Mean patches (subject fills frame)"],
];
const POOL_TIP = "How the per-patch features become one vector.\n\nCLS token: a learned summary that can attend selectively and ignore background. Better for ordinary photos where the subject is small in the frame (measured +0.097 ARI on full-frame CUB).\n\nMean patches: every patch counts equally, background included. Better when images are already cropped to the subject (measured +0.041 ARI on bbox-cropped CUB).\n\nThese do not stack: cropping removes the background that CLS pooling exists to suppress. Pick one based on your images.";

const S = {
  sys: null,
  form: null,
  job: null,
  polling: false,
  result: null,
  byCluster: new Map(),
  ann: null,
  selected: null,
  hovered: null,
  colorMode: "highlight",
  showNoise: true,
  distView: "chart",
  tab: "results",
  // verify
  vCluster: null,
  vFilter: "all",
  vSearch: "",
  vShown: 60,
  decisions: {},
  undo: [],
  redo: [],
  gbif: false,
  // history
  hist: { rows: [], dataset: "All", grouped: true, sort: null, selectedKey: null },
};

/* ======================================================================
   Settings panel
   ====================================================================== */
function defaultParams(schema) {
  const o = {};
  for (const p of schema) o[p.key] = p.default;
  return o;
}

function defaultForm() {
  const sys = S.sys;
  const rparams = {}, cparams = {};
  for (const [m, sch] of Object.entries(sys.reduction)) rparams[m] = defaultParams(sch);
  for (const [m, sch] of Object.entries(sys.clustering)) cparams[m] = defaultParams(sch);
  return {
    folder: "", has_labels: false, model: sys.models[0].key, pool: "",
    reduction: "umap", rparams, clustering: "hdbscan", cparams,
    device: sys.devices[0].value, batch_size: sys.default_batch, num_workers: 0, seed: 42,
    ann: { source: "folder", taxonomy_csv: "",
      weights: { text_margin: 0.35, membership_probability: 0.25, cluster_agreement: 0.25, taxonomic_consistency: 0.15 },
      review_threshold: 0.55, human_threshold: 0.7 },
  };
}

function loadForm() {
  const d = defaultForm();
  const saved = recall("bc-form") || {};
  const f = Object.assign({}, d, saved);
  f.rparams = Object.assign({}, d.rparams);
  f.cparams = Object.assign({}, d.cparams);
  for (const m of Object.keys(d.rparams)) f.rparams[m] = Object.assign({}, d.rparams[m], (saved.rparams || {})[m]);
  for (const m of Object.keys(d.cparams)) f.cparams[m] = Object.assign({}, d.cparams[m], (saved.cparams || {})[m]);
  f.ann = Object.assign({}, d.ann, saved.ann || {});
  f.ann.weights = Object.assign({}, d.ann.weights, (saved.ann || {}).weights || {});
  if (!S.sys.models.some((m) => m.key === f.model)) f.model = d.model;
  if (!S.sys.devices.some((x) => x.value === f.device)) f.device = d.device;
  if (!(f.reduction in d.rparams)) f.reduction = d.reduction;
  if (!(f.clustering in d.cparams)) f.clustering = d.clustering;
  S.form = f;
}
const saveForm = () => store("bc-form", S.form);

function modelInfo(key) { return S.sys.models.find((m) => m.key === key) || S.sys.models[0]; }

function paramControl(p, values, onChange) {
  const id = `p-${Math.random().toString(36).slice(2, 8)}`;
  let input;
  if (p.type === "choice") {
    input = h("select", { class: "control", id, onchange: (e) => onChange(p.key, e.target.value) },
      p.options.map((o) => h("option", { value: o }, o)));
    input.value = values[p.key];
  } else {
    input = h("input", { class: "control", id, type: "number", min: p.min, max: p.max,
      step: p.type === "float" ? p.step : 1, value: values[p.key],
      onchange: (e) => {
        let v = Number(e.target.value);
        if (!isFinite(v)) v = p.default;
        v = Math.min(Math.max(v, p.min), p.max);
        if (p.type === "int") v = Math.round(v); else v = Math.round(v * 100) / 100;
        e.target.value = v;
        onChange(p.key, v);
      } });
  }
  return h("div", { class: "field-row" },
    h("label", { class: "label", for: id }, h("code", null, p.key), tip(p.hint)), input);
}

function seedScope() {
  const f = S.form;
  const usesRed = f.reduction !== "none";
  const usesClu = SEED_AWARE.has(f.clustering);
  if (usesRed && usesClu) return ["Affects reduction and clustering.", ""];
  if (usesRed) return [`Affects reduction only (${f.clustering} is deterministic).`, ""];
  if (usesClu) return ["Affects clustering only.", ""];
  return [`Not used (${f.clustering} is deterministic, no reduction).`, "warn"];
}

function section(step, title, summaryValue, body, open = true) {
  const chev = icon("chevR", 14);
  chev.classList.add("chev");
  return h("details", { class: "section", open },
    h("summary", null, h("span", { class: "step" }, step), title,
      h("span", { class: "sum-value" }, summaryValue || ""), chev),
    h("div", { class: "section-body" }, body));
}

function renderSettings() {
  const f = S.form, sys = S.sys;
  const root = $("#settings");
  const openState = [...root.querySelectorAll("details.section")].map((d) => d.open);
  const isOpen = (i) => (openState.length ? openState[i] : true);
  const set = (k, v, rerender = false) => { f[k] = v; saveForm(); if (rerender) renderSettings(); updateRunButton(); };

  const folderBox = h("div", { class: `path-box ${f.folder ? "set" : ""}` }, icon("folder", 16),
    h("span", null, f.folder || "No folder selected"));

  const data = section(1, "Data", f.folder ? basename(f.folder) : "", [
    folderBox,
    h("button", { class: "btn block", onclick: async () => {
      const p = await openBrowser({ mode: "folder", start: f.folder });
      if (p) set("folder", p, true);
    } }, icon("folder", 15), f.folder ? "Change folder" : "Browse image folder"),
    h("label", { class: "check" },
      h("input", { type: "checkbox", checked: f.has_labels, onchange: (e) => set("has_labels", e.target.checked) }),
      h("span", null, "Folder has ground-truth labels (subfolders) ",
        tip("Check this if your images are organized into subfolders representing their true classes."))),
  ], isOpen(0));

  const timm = modelInfo(f.model).timm;
  const extract = section(2, "Feature extraction", modelInfo(f.model).label.split(" (")[0], [
    h("div", { class: "field" }, h("label", { class: "label" }, "Model"),
      h("select", { class: "control", value: f.model, onchange: (e) => set("model", e.target.value, true) },
        sys.models.map((m) => h("option", { value: m.key }, m.label)))),
    timm ? h("div", { class: "field" }, h("label", { class: "label" }, "Pooling", tip(POOL_TIP)),
      h("select", { class: "control", value: f.pool, onchange: (e) => set("pool", e.target.value) },
        POOL_OPTIONS.map(([v, l]) => h("option", { value: v }, l)))) : null,
    modelInfo(f.model).has_text ? null : h("div", { class: "note" }, "Vision-only model: annotation needs a BioCLIP or CLIP model."),
    h("button", { class: "btn block", onclick: importEmbeddings,
      "data-tip": "Use embeddings extracted earlier or on another computer instead of extracting them here.\n\nChoose the image folder first and set Model to the model that made the file. Run pipeline then skips extraction for that folder." },
      icon("file", 15), "Import embeddings (.npz)"),
  ], isOpen(1));

  const rp = f.rparams[f.reduction];
  const reduce = section(3, "Dimensionality reduction", f.reduction, [
    h("div", { class: "field" }, h("label", { class: "label" }, "Method"),
      h("select", { class: "control", value: f.reduction, onchange: (e) => set("reduction", e.target.value, true) },
        Object.keys(sys.reduction).map((m) => h("option", { value: m }, m)))),
    sys.reduction[f.reduction].map((p) => paramControl(p, rp, (k, v) => { rp[k] = v; saveForm(); })),
  ], isOpen(2));

  const cp = f.cparams[f.clustering];
  const cluSummary = f.clustering + (cp.n_clusters ? ` · ${cp.n_clusters}` : "");
  const cluster = section(4, "Clustering", cluSummary, [
    h("div", { class: "field" }, h("label", { class: "label" }, "Method"),
      h("select", { class: "control", value: f.clustering, onchange: (e) => set("clustering", e.target.value, true) },
        Object.keys(sys.clustering).map((m) => h("option", { value: m }, m)))),
    sys.clustering[f.clustering].map((p) => paramControl(p, cp, (k, v) => { cp[k] = v; saveForm(); renderSettingsSummaries(); })),
  ], isOpen(3));

  const numField = (label, key, min, max, hint) => h("div", { class: "field-row" },
    h("label", { class: "label" }, label, hint ? tip(hint) : null),
    h("input", { class: "control", type: "number", min, max, step: 1, value: f[key],
      onchange: (e) => {
        const v = Math.min(Math.max(Math.round(Number(e.target.value) || 0), min), max);
        e.target.value = v;
        set(key, v);
      } }));

  const hw = section(5, "Hardware", sys.devices.find((d) => d.value === f.device)?.value.toUpperCase(), [
    h("div", { class: "field" }, h("label", { class: "label" }, "Device"),
      h("select", { class: "control", value: f.device, onchange: (e) => set("device", e.target.value, true) },
        sys.devices.map((d) => h("option", { value: d.value }, d.label)))),
    numField("Batch size", "batch_size", 1, 1024,
      "Images sent to the model at once. Larger is faster until GPU memory runs out; on Windows an overflow spills into slow shared memory without an error.\n\nThe value also shifts features slightly at floating-point level, so keep it fixed across runs you compare."),
    numField("Workers", "num_workers", 0, 64,
      "Recorded with each run. The extractor currently loads images on a single thread, so this does not change speed or results."),
  ], isOpen(4));

  const [scope, scopeCls] = seedScope();
  const exec = section(6, "Reproducibility", `seed ${f.seed}`, [
    numField("Random seed", "seed", 0, 999999, "Seeds Python, NumPy and PyTorch so the same settings reproduce the same result."),
    h("div", { class: `note ${scopeCls}`, id: "seed-scope" }, scope),
  ], isOpen(5));

  const fs = h("fieldset", { id: "settings-fields", style: { border: 0, padding: 0, margin: 0, minWidth: 0, display: "flex", flexDirection: "column", gap: "12px" } },
    data, extract, reduce, cluster, hw, exec);
  fs.disabled = isBusy();
  root.replaceChildren(fs);
  updateRunButton();
}

async function importEmbeddings() {
  const f = S.form;
  if (!f.folder) { toast("Choose the image folder the embeddings were made from first.", "info"); return; }
  const file = await openBrowser({ mode: "npz", start: f.folder });
  if (!file) return;
  const ok = await confirmBox("Import embeddings",
    `Use ${basename(file)} as the ${modelInfo(f.model).label} embeddings of ${f.folder}? ` +
    "The file must come from this model: embeddings from another model give wrong clusters and wrong species names. " +
    "Only import files from a source you trust.", "Import");
  if (!ok) return;
  startJob("/api/import-embeddings", { folder: f.folder, npz: file, model: f.model, pool: f.pool });
}

function renderSettingsSummaries() {
  const secs = $("#settings").querySelectorAll("details.section .sum-value");
  const cp = S.form.cparams[S.form.clustering];
  if (secs[3]) secs[3].textContent = S.form.clustering + (cp.n_clusters ? ` · ${cp.n_clusters}` : "");
}

/* ======================================================================
   Folder / file browser
   ====================================================================== */
function splitPath(p) {
  if (!p) return [];
  const parts = p.split(/[\\/]+/).filter(Boolean);
  const out = [];
  let acc = "";
  parts.forEach((part, i) => {
    if (i === 0 && /^[A-Za-z]:$/.test(part)) acc = part + "\\";
    else if (i === 0 && p.startsWith("/")) acc = "/" + part;
    else acc = acc.endsWith("\\") || acc.endsWith("/") ? acc + part : acc + (acc.includes("\\") ? "\\" : "/") + part;
    out.push({ name: part, path: acc });
  });
  return out;
}

function openBrowser({ mode, start }) {
  return new Promise((resolve) => {
    let cur = null;
    const picksFile = mode !== "folder";
    const fileKind = mode === "csv" ? "CSV" : ".npz";
    const title = { csv: "Choose taxonomy CSV", npz: "Choose embedding file (.npz)" }[mode] || "Choose image folder";
    const body = h("div");
    const info = h("span", { class: "note", style: { marginRight: "auto", alignSelf: "center" } });
    const selectBtn = h("button", { class: "btn primary", onclick: () => close(cur && cur.path) }, icon("check", 15), "Use this folder");
    if (picksFile) selectBtn.hidden = true;
    const close = (v) => { bd.remove(); document.removeEventListener("keydown", onKey); resolve(v || null); };
    const onKey = (e) => { if (e.key === "Escape") close(null); };
    const bd = h("div", { class: "modal-backdrop", onclick: (e) => { if (e.target === bd) close(null); } },
      h("div", { class: "modal", role: "dialog", "aria-modal": "true", "aria-label": title },
        h("div", { class: "modal-head" }, icon(picksFile ? "file" : "folder", 18), h("h3", null, title)),
        h("div", { class: "modal-body" }, body),
        h("div", { class: "modal-foot" }, info,
          h("button", { class: "btn ghost", onclick: () => close(null) }, "Cancel"), selectBtn)));
    document.body.append(bd);
    document.addEventListener("keydown", onKey);

    const item = (ico, name, sub, onclick) => h("button", { class: "fs-item", onclick }, icon(ico, 17), h("span", null, name), sub ? h("span", { class: "sub" }, sub) : null);

    async function go(path) {
      body.classList.add("dim");
      let d;
      try { d = await api(`/api/browse?path=${encodeURIComponent(path || "")}${picksFile ? `&files=${mode}` : ""}`); }
      catch (e) { body.classList.remove("dim"); toast(e.message, "bad"); if (path) go(""); return; }
      body.classList.remove("dim");
      cur = d;
      const crumbs = h("div", { class: "crumbs" },
        h("button", { onclick: () => go("") }, "This PC"),
        splitPath(d.path).map((c) => [h("span", { class: "sep" }, icon("chevR", 12)), h("button", { onclick: () => go(c.path) }, c.name)]));
      const blocks = [crumbs];
      if (!d.path) {
        if (d.recent && d.recent.length && !picksFile) {
          blocks.push(h("div", { class: "fs-section" }, "Recent folders"),
            h("div", { class: "fs-list", style: { marginBottom: "16px" } },
              d.recent.map((r) => item("clock", r.name, r.path, () => go(r.path)))));
        }
        blocks.push(h("div", { class: "fs-section" }, "Drives"),
          h("div", { class: "fs-list" }, d.dirs.map((r) => item("drive", r.name, null, () => go(r.path)))));
      } else {
        const list = h("div", { class: "fs-list" });
        if (d.parent !== null) list.append(item("arrowUp", "Up one level", null, () => go(d.parent)));
        d.dirs.forEach((r) => list.append(item("folder", r.name, null, () => go(r.path))));
        if (picksFile) d.files.forEach((r) => list.append(item("file", r.name, null, () => close(r.path))));
        if (!d.dirs.length && !(picksFile && d.files.length)) list.append(h("div", { class: "fs-empty" }, picksFile ? `No subfolders or ${fileKind} files here.` : "No subfolders here."));
        blocks.push(list);
      }
      body.replaceChildren(...blocks);
      selectBtn.disabled = !d.path;
      info.textContent = d.path
        ? (picksFile ? `${d.files.length} ${fileKind} file${d.files.length === 1 ? "" : "s"} here`
          : `${fmtInt(d.n_images)} image${d.n_images === 1 ? "" : "s"} directly in this folder · ${d.dirs.length} subfolder${d.dirs.length === 1 ? "" : "s"}`)
        : "";
    }
    go(start || "");
  });
}

/* ======================================================================
   Jobs
   ====================================================================== */
const isBusy = () => !!(S.job && S.job.status === "running");

function updateRunButton() {
  const btn = $("#run-btn");
  btn.replaceChildren();
  btn.disabled = false;
  if (isBusy()) {
    if (S.job.kind === "annotate") {
      btn.className = "btn lg block";
      btn.disabled = true;
      btn.append(icon("sparkles", 17), "Annotating...");
    } else if (S.job.kind === "names") {
      btn.className = "btn lg block";
      btn.disabled = true;
      btn.append(icon("file", 16), "Checking names...");
    } else if (S.job.kind === "import") {
      btn.className = "btn lg block";
      btn.disabled = true;
      btn.append(icon("file", 16), "Importing embeddings...");
    } else {
      btn.className = "btn danger lg block";
      btn.append(icon("stop", 16), "Cancel");
    }
  } else {
    btn.className = "btn primary lg block";
    btn.append(icon("play", 16), "Run pipeline");
    btn.disabled = !S.form || !S.form.folder;
  }
  const fs = $("#settings-fields");
  if (fs) fs.disabled = isBusy();
}

function renderJob() {
  const j = S.job;
  const bar = $("#run-progress");
  const status = $("#run-status");
  const el = $("#run-elapsed");
  if (j && j.status === "running") {
    bar.firstChild.style.width = `${Math.max(2, j.progress)}%`;
    bar.classList.toggle("indeterminate", j.progress === 0);
    status.textContent = j.message;
    el.textContent = `${Math.floor(j.elapsed / 60)}:${String(Math.floor(j.elapsed % 60)).padStart(2, "0")}`;
  } else {
    bar.classList.remove("indeterminate");
    bar.firstChild.style.width = j && j.status === "done" ? "100%" : "0%";
    el.textContent = j && j.elapsed ? `${j.elapsed.toFixed(1)}s` : "";
    if (!j) status.textContent = S.form && S.form.folder ? "Ready" : "Choose an image folder to begin.";
    else if (j.status === "done") status.textContent = j.kind === "pipeline" && S.result
      ? `Done: ${fmtInt(S.result.n_images)} images → ${S.result.n_clusters} clusters` : j.message;
    else if (j.status === "cancelled") status.textContent = "Cancelled.";
    else if (j.status === "error") status.textContent = "Error occurred.";
  }
  updateRunButton();
  if (S.tab === "verify") updateAnnotateStatus();
}

async function startJob(path, body) {
  try {
    await api(path, { method: "POST", body });
  } catch (e) {
    showError("Could not start", e);
    return;
  }
  S.job = { kind: "", status: "running", progress: 0, message: "Starting...", elapsed: 0 };
  renderJob();
  pollJob();
}

async function pollJob() {
  if (S.polling) return;
  S.polling = true;
  try {
    for (;;) {
      const { job } = await api("/api/job");
      S.job = job;
      renderJob();
      if (!job || job.status !== "running") break;
      await sleep(400);
    }
  } catch (e) {
    toast(`Lost contact with the server: ${e.message}`, "bad");
  }
  S.polling = false;
  await onJobEnd(S.job);
}

async function onJobEnd(job) {
  if (!job) return;
  if (job.status === "error") {
    const titles = { annotate: "Annotation error", names: "Name check failed", report: "Web report error", import: "Import failed" };
    showError(titles[job.kind] || "Pipeline error", { message: job.error, trace: job.trace });
    if (S.tab === "verify") renderVerify();
    return;
  }
  if (job.status === "cancelled") { toast("Cancelled.", "info"); if (S.tab === "verify") renderVerify(); return; }
  if (job.kind === "pipeline") {
    await loadResult();
    S.ann = null;
    resetReview();
    renderResults();
    renderVerify();
    switchTab("results");
    loadHistory().then(renderHistory);
    renderJob();
  } else if (job.kind === "annotate") {
    switchTab("verify");
    await loadAnnotation(true);
    renderResults();
  } else if (job.kind === "names") {
    const { check } = await api("/api/check-names");
    renderVerify();
    if (check) await reviewNames(check);
  } else if (job.kind === "report") {
    toast(job.message, "good", { label: "Open report", run: () => window.open("/report", "_blank") });
    renderVerify();
  } else if (job.kind === "import") {
    toast(job.message);
  }
}

async function cancelJob() {
  try { await api("/api/cancel", { method: "POST", body: {} }); } catch (e) { /* job already over */ }
}

$("#run-btn").addEventListener("click", () => {
  if (isBusy()) { cancelJob(); return; }
  const f = S.form;
  startJob("/api/run", {
    folder: f.folder, has_labels: f.has_labels, model: f.model, pool: f.pool,
    reduction: f.reduction, reduction_params: f.rparams[f.reduction],
    clustering: f.clustering, clustering_params: f.cparams[f.clustering],
    device: f.device, batch_size: f.batch_size, num_workers: f.num_workers, seed: f.seed,
  });
});

/* ======================================================================
   Result loading
   ====================================================================== */
async function loadResult() {
  const { result } = await api("/api/result");
  const changed = !S.result || !result || S.result.token !== result.token;
  S.result = result;
  S.byCluster = new Map();
  if (result) {
    result.cluster.forEach((c, i) => {
      if (!S.byCluster.has(c)) S.byCluster.set(c, []);
      S.byCluster.get(c).push(i);
    });
  }
  if (changed) { S.selected = null; S.hovered = null; S.vCluster = null; }
}

const imgURL = (i, s = 220) => `/img/${S.result.token}/${i}?s=${s}`;

/* ======================================================================
   Results view
   ====================================================================== */
const METRIC_INFO = {
  ARI: ["Adjusted Rand Index (ARI)", "Range: -1 to 1. Higher is better. 1.0 = perfect match with ground truth. 0 = random.", (v) => v.toFixed(4)],
  NMI: ["Normalized Mutual Info (NMI)", "Range: 0 to 1. Higher is better. Measures shared information between predicted clusters and true labels.", (v) => v.toFixed(4)],
  "Hungarian Accuracy": ["Hungarian Accuracy", "Range: 0% to 100%. Higher is better. Optimal one-to-one assignment of clusters to true classes.", (v) => `${(v * 100).toFixed(2)}%`],
  "Silhouette Score": ["Silhouette Score", "Range: -1 to 1. Higher is better. Measures how tightly packed clusters are vs. how well-separated they are.", (v) => v.toFixed(4)],
  "Calinski-Harabasz": ["Calinski-Harabasz Index", "No fixed range. Higher is better. Ratio of between-cluster to within-cluster dispersion.", (v) => v.toFixed(1)],
  "Davies-Bouldin": ["Davies-Bouldin Index", "Range: 0 to ∞. Lower is better. Average similarity between each cluster and its most similar neighbour.", (v) => v.toFixed(4)],
};

// Same thresholds as theme.status_for; unbounded metrics get no status.
function statusFor(metric, v) {
  if (!isNum(v)) return null;
  let good, fair;
  if (["ARI", "NMI", "Hungarian", "Hungarian Accuracy"].includes(metric)) [good, fair] = [0.8, 0.5];
  else if (metric === "Silhouette" || metric === "Silhouette Score") [good, fair] = [0.5, 0.25];
  else return null;
  return v >= good ? "good" : v >= fair ? "warning" : "critical";
}
const STATUS_TEXT = { good: ["check", "Good"], warning: ["bang", "Fair"], critical: ["x", "Poor"] };
function statusPill(kind, text) {
  if (!kind) return null;
  const [ic, label] = STATUS_TEXT[kind];
  return h("span", { class: `status ${kind}` }, icon(ic, 12, 3), text || label);
}

function kpi(label, value, foot, hint) {
  return h("div", { class: "kpi" },
    h("div", { class: "kpi-label" }, label, hint ? tip(hint) : null),
    h("div", { class: "kpi-value" }, value),
    h("div", { class: "kpi-foot" }, foot));
}

function emptyState(title, text, steps) {
  const art = h("div", { "aria-hidden": "true" });
  art.innerHTML = '<svg viewBox="0 0 120 80" width="120" height="80"><g fill="var(--series-1)"><circle cx="30" cy="30" r="6" opacity=".9"/><circle cx="42" cy="22" r="4" opacity=".5"/><circle cx="22" cy="44" r="4" opacity=".5"/><circle cx="38" cy="40" r="3" opacity=".35"/></g><g fill="var(--mark)"><circle cx="82" cy="48" r="7" opacity=".8"/><circle cx="96" cy="38" r="4" opacity=".5"/><circle cx="72" cy="60" r="4" opacity=".5"/><circle cx="92" cy="60" r="3" opacity=".4"/><circle cx="60" cy="18" r="3" opacity=".35"/></g></svg>';
  return h("div", { class: "empty" },
    h("div", null, art,
      h("h2", null, title), h("p", null, text),
      steps ? h("div", { class: "empty-steps" }, steps.map((s, i) => h("span", null, h("b", null, i + 1), s))) : null));
}

function renderResults() {
  const v = $("#view-results");
  const r = S.result;
  if (!r) {
    v.replaceChildren(emptyState("Discover the species in your images",
      "Bio Cluster groups unlabeled images by visual similarity using a biology foundation model, then helps you name and verify each group.",
      ["Choose an image folder", "Pick a model and clustering method", "Run the pipeline"]));
    return;
  }
  const s = r.settings;
  const m = r.metrics;
  const noisePct = r.n_images ? r.n_noise / r.n_images : 0;
  if (!S.ann) S.colorMode = "highlight";

  const head = h("div", { class: "page-head" },
    h("div", null,
      h("h1", { class: "page-title" }, r.dataset),
      h("div", { class: "page-meta" },
        h("span", { class: "pill" }, icon("image", 13), `${fmtInt(r.n_images)} images`),
        h("span", { class: "pill" }, icon("cpu", 13), modelInfo(r.model).label),
        h("span", { class: "pill" }, icon("layers", 13), `${s.reduction} → ${s.clustering}`),
        h("span", { class: "pill" }, `seed ${s.seed}`),
        r.from_cache ? h("span", { class: "pill", "data-tip": "Features for this folder and model were already extracted, so the GPU step was skipped." }, icon("database", 13), "Cached features") : null)),
    h("div", { class: "spacer" }),
    h("button", { class: "btn", onclick: exportResults }, icon("download", 15), "Export CSV"));

  const tiles = [
    kpi("Images", fmtInt(r.n_images), r.true ? `${fmtInt(r.class_names.length)} labelled classes` : "Unlabelled folder"),
    kpi("Clusters", fmtInt(r.n_clusters), `mean ${(r.n_clusters ? (r.n_images - r.n_noise) / r.n_clusters : 0).toFixed(1)} images each`),
    kpi("Noise", h("span", null, fmtInt(r.n_noise), h("small", null, fmtPct(noisePct))),
      noisePct >= 0.1 ? statusPill("warning", "Excluded from ARI / NMI / Hungarian")
        : r.n_noise ? "Images left out of every cluster" : "Every image is in a cluster",
      "Images the clustering method could not place in any cluster. Density methods (HDBSCAN, DBSCAN) produce them; ARI, NMI and Hungarian accuracy are computed on the remaining images only."),
  ];
  const keys = m.type === "external" ? ["ARI", "NMI", "Hungarian Accuracy"] : ["Silhouette Score", "Calinski-Harabasz", "Davies-Bouldin"];
  for (const k of keys) {
    const [label, hint, fmt] = METRIC_INFO[k];
    const val = m[k];
    const foot = isNum(val)
      ? statusPill(statusFor(k, val)) || h("span", null, k === "Davies-Bouldin" ? "Lower is better" : "Higher is better")
      : String(val || "").replace(/^N\/A\s*/, "").replace(/[()]/g, "");
    tiles.push(kpi(label, isNum(val) ? fmt(val) : "N/A", foot, hint));
  }
  const kpis = h("div", { class: "kpis" }, tiles);

  // Projection card
  const projDiv = h("div", { class: "plot plot-proj", id: "plot-proj" });
  const colorSeg = h("div", { class: "seg", role: "group", "aria-label": "Point colour" },
    h("button", { "aria-pressed": String(S.colorMode === "highlight"), onclick: () => { S.colorMode = "highlight"; renderResults(); } }, icon("target", 13), "Clusters"),
    h("button", { "aria-pressed": String(S.colorMode === "tier"), disabled: !S.ann,
      "data-tip": S.ann ? "Colour each image by its confidence tier." : "Available after annotation (Verify tab).",
      onclick: () => { S.colorMode = "tier"; renderResults(); } }, icon("sparkles", 13), "Confidence"));
  const noiseToggle = r.n_noise ? h("label", { class: "switch" },
    h("input", { type: "checkbox", checked: S.showNoise, onchange: (e) => { S.showNoise = e.target.checked; drawProjection(); } }), "Noise") : null;
  const legend = S.colorMode === "tier" && S.ann
    ? Object.values(TIERS).map((t) => h("span", { class: "legend-swatch" }, h("span", { class: `status ${t.color.slice(2)}` }, icon(t.icon, 12, 3), t.label)))
    : [h("span", { class: "legend-swatch" }, h("i", { style: { background: "var(--series-1)", opacity: 0.4 } }), "Image"),
      h("span", { class: "legend-swatch" }, h("i", { style: { background: "var(--series-1)", boxShadow: "0 0 0 2px var(--surface), 0 0 0 3px var(--series-1)" } }), "Highlighted cluster")];
  if (r.n_noise && S.showNoise) legend.push(h("span", { class: "legend-swatch" }, h("i", { class: "open" }), "Noise"));
  const proj = h("div", { class: "card" },
    h("div", { class: "card-head" },
      h("div", null, h("h2", { class: "card-title" }, "2-D projection"),
        h("p", { class: "card-sub" }, "Hover a point to preview the image and light up its cluster. Click to select. Scroll to zoom.")),
      h("div", { class: "spacer" }), noiseToggle, colorSeg),
    h("div", { class: "card-body", style: { paddingBottom: "6px" } }, projDiv),
    h("div", { class: "chart-foot" }, legend));

  const inspector = h("div", { class: "card inspector", id: "inspector" });

  // Distribution card
  const distBody = h("div", { class: "card-body", id: "dist-body" });
  const dist = h("div", { class: "card" },
    h("div", { class: "card-head" },
      h("div", null, h("h2", { class: "card-title" }, "Images per cluster"),
        h("p", { class: "card-sub" }, "Largest first. Click a bar to select that cluster.")),
      h("div", { class: "spacer" }),
      h("div", { class: "seg", role: "group", "aria-label": "Distribution view" },
        h("button", { "aria-pressed": String(S.distView === "chart"), onclick: () => { S.distView = "chart"; drawDistribution(); refreshSegs(); } }, icon("chart", 13), "Chart"),
        h("button", { "aria-pressed": String(S.distView === "table"), onclick: () => { S.distView = "table"; drawDistribution(); refreshSegs(); } }, icon("table", 13), "Table"))),
    distBody,
    r.n_noise ? h("div", { class: "chart-foot" }, `Noise: ${fmtInt(r.n_noise)} images (${fmtPct(noisePct)}) are not shown.`) : null);
  function refreshSegs() {
    dist.querySelectorAll(".seg button").forEach((b, i) => b.setAttribute("aria-pressed", String((i === 0) === (S.distView === "chart"))));
  }

  v.replaceChildren(head, kpis, h("div", { class: "results-grid" }, proj, inspector), dist);
  drawProjection();
  drawDistribution();
  renderInspector();
}

function plotColors() {
  return {
    ink: cssVar("--ink"), ink2: cssVar("--ink-2"), ink3: cssVar("--ink-3"), grid: cssVar("--grid"),
    border: cssVar("--border"), surface: cssVar("--surface"), mark: cssVar("--mark"),
    series: cssVar("--series-1"), good: cssVar("--good"), warning: cssVar("--warning"), critical: cssVar("--critical"),
    font: cssVar("--font"),
  };
}

const PLOT_CONFIG = {
  responsive: true, displaylogo: false, scrollZoom: true,
  modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines", "hoverClosestCartesian", "hoverCompareCartesian"],
};

function emphasisCluster() { return S.hovered !== null ? S.hovered : S.selected; }

function drawProjection() {
  const div = $("#plot-proj");
  if (!div || !S.result) return;
  const r = S.result, c = plotColors();
  const traces = [];
  const pick = (idx) => ({ x: idx.map((i) => r.x[i]), y: idx.map((i) => r.y[i]), customdata: idx });
  const clustered = [], noise = [];
  r.cluster.forEach((cid, i) => (cid === -1 ? noise : clustered).push(i));
  const base = { type: "scattergl", mode: "markers", hoverinfo: "none" };

  if (S.colorMode === "tier" && S.ann) {
    for (const [k, t] of Object.entries(TIERS)) {
      const idx = clustered.filter((i) => S.ann.tier[i] === k);
      traces.push({ ...base, ...pick(idx), name: t.label,
        marker: { color: c[t.color.slice(2)], symbol: t.symbol, size: k === "human_required" ? 7 : 6.5, opacity: 0.85, line: { width: 0 } } });
    }
  } else {
    traces.push({ ...base, ...pick(clustered), name: "Images", marker: { color: c.series, size: 6, opacity: 0.32, line: { width: 0 } } });
  }
  if (S.showNoise && noise.length) {
    traces.push({ ...base, ...pick(noise), name: "Noise", marker: { color: c.mark, symbol: "circle-open", size: 6, opacity: 0.9, line: { width: 1.2 } } });
  }
  // Emphasis layer, filled in by updateEmphasis().
  traces.push({ ...base, x: [], y: [], customdata: [], name: "Highlighted",
    marker: S.colorMode === "tier" && S.ann
      ? { color: c.ink, symbol: "circle-open", size: 12, line: { width: 2 } }
      : { color: c.series, size: 10, opacity: 1, line: { color: c.surface, width: 2 } } });

  const layout = {
    margin: { l: 4, r: 4, t: 4, b: 4 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    xaxis: { visible: false }, yaxis: { visible: false, scaleanchor: undefined },
    showlegend: false, hovermode: "closest", hoverdistance: 24, dragmode: "zoom",
    font: { family: c.font, color: c.ink2 }, uirevision: r.token,
  };
  Plotly.react(div, traces, layout, { ...PLOT_CONFIG, toImageButtonOptions: { filename: `biocluster_${r.dataset}_projection`, scale: 2 } });
  if (!div._bound) {
    div._bound = true;
    div.on("plotly_hover", (e) => {
      const p = e.points && e.points[0];
      if (!p || p.customdata == null) return;
      const i = p.customdata;
      setHovered(S.result.cluster[i]);
      showHoverCard(i, e.event);
    });
    div.on("plotly_unhover", () => { hideHoverCard(); setHovered(null); });
    div.on("plotly_click", (e) => {
      const p = e.points && e.points[0];
      if (!p || p.customdata == null) return;
      const cid = S.result.cluster[p.customdata];
      S.selected = S.selected === cid ? null : cid;
      updateEmphasis();
    });
  }
  updateEmphasis();
}

// Hover emphasis is coalesced to one update per frame, and clearing it waits
// a moment: restyling a chart under the cursor can fire a stray unhover, and
// acting on it at once would make the highlight flicker on and off.
let emphRaf = 0, unhoverTimer = 0;
function setHovered(cid) {
  clearTimeout(unhoverTimer);
  if (cid === null) {
    unhoverTimer = setTimeout(() => applyHovered(null), 90);
    return;
  }
  applyHovered(cid);
}
function applyHovered(cid) {
  if (S.hovered === cid) return;
  S.hovered = cid;
  cancelAnimationFrame(emphRaf);
  emphRaf = requestAnimationFrame(updateEmphasis);
}

function updateEmphasis() {
  const r = S.result;
  if (!r) return;
  const cid = emphasisCluster();
  const proj = $("#plot-proj");
  if (proj && proj.data) {
    const idx = cid === null || (cid === -1 && !S.showNoise) ? [] : (S.byCluster.get(cid) || []);
    // A cluster's images often sit almost on one spot, so the highlight alone
    // can read as a single dot. A direct label pointing at its centre says
    // which cluster is lit without the reader having to find it.
    const annotations = [];
    if (idx.length && cid !== -1) {
      const c = plotColors();
      const cx = idx.reduce((s, i) => s + r.x[i], 0) / idx.length;
      const cy = idx.reduce((s, i) => s + r.y[i], 0) / idx.length;
      annotations.push({ x: cx, y: cy, xref: "x", yref: "y", text: `Cluster ${cid}`, showarrow: true,
        arrowhead: 0, arrowwidth: 1.5, arrowcolor: c.ink2, ax: 36, ay: -36, standoff: 7,
        bgcolor: c.surface, bordercolor: c.border, borderpad: 4,
        font: { color: c.ink, size: 12, family: c.font } });
    }
    Plotly.update(proj, { x: [idx.map((i) => r.x[i])], y: [idx.map((i) => r.y[i])], customdata: [idx] },
      { annotations }, [proj.data.length - 1]);
  }
  const dist = $("#plot-dist");
  if (dist && dist.data) {
    const c = plotColors();
    const ids = dist.data[0].customdata;
    Plotly.restyle(dist, { "marker.color": [ids.map((id) => (cid === null ? c.series : id === cid ? c.series : c.mark))],
      "marker.opacity": [ids.map((id) => (cid === null || id === cid ? 1 : 0.45))] }, [0]);
  }
  const tbl = $("#dist-table");
  if (tbl) tbl.querySelectorAll("tbody tr").forEach((tr) => tr.classList.toggle("selected", Number(tr.dataset.id) === cid));
  renderInspector();
}

function clusterSizes() {
  const out = [];
  for (const [cid, idx] of S.byCluster) if (cid !== -1) out.push({ id: cid, n: idx.length });
  out.sort((a, b) => b.n - a.n || a.id - b.id);
  return out;
}

function clusterAI(cid) {
  if (!S.ann) return null;
  const idx = S.byCluster.get(cid);
  if (!idx || !idx.length) return null;
  const i = idx[0];
  return { ai: S.ann.ai[i], ai2: S.ann.ai2[i], margin: S.ann.margin ? S.ann.margin[i] : null,
    tier: cid === -1 ? null : S.ann.cluster_tier[String(cid)] };
}

function drawDistribution() {
  const body = $("#dist-body");
  if (!body || !S.result) return;
  const sizes = clusterSizes();
  const total = S.result.n_images;
  if (S.distView === "table") {
    const rows = sizes.map((s) => {
      const a = clusterAI(s.id);
      return h("tr", { "data-id": s.id, onclick: () => { S.selected = S.selected === s.id ? null : s.id; updateEmphasis(); } },
        h("td", null, `Cluster ${s.id}`), h("td", { class: "num" }, fmtInt(s.n)), h("td", { class: "num" }, fmtPct(s.n / total)),
        S.ann ? h("td", null, a && a.ai) : null,
        S.ann ? h("td", null, a && a.tier ? tierChip(a.tier) : "") : null);
    });
    body.replaceChildren(h("div", { class: "table-wrap", style: { maxHeight: "300px", borderTop: 0 } },
      h("table", { class: "data", id: "dist-table" },
        h("thead", null, h("tr", null, h("th", null, "Cluster"), h("th", { class: "num" }, "Images"), h("th", { class: "num" }, "Share"),
          S.ann ? h("th", null, "AI label") : null, S.ann ? h("th", null, "Tier") : null)),
        h("tbody", null, rows))));
    updateEmphasis();
    return;
  }
  const div = h("div", { class: "plot plot-dist", id: "plot-dist" });
  body.replaceChildren(div);
  const c = plotColors();
  const many = sizes.length > 40;
  Plotly.react(div, [{
    type: "bar", x: sizes.map((s) => String(s.id)), y: sizes.map((s) => s.n), customdata: sizes.map((s) => s.id),
    marker: { color: c.series, line: { width: 0 } },
    hovertemplate: "<b>Cluster %{customdata}</b><br>%{y} images<extra></extra>",
  }], {
    margin: { l: 50, r: 8, t: 6, b: many ? 34 : 44 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    bargap: sizes.length > 80 ? 0.08 : 0.2, barcornerradius: 3,
    xaxis: { type: "category", showticklabels: !many, tickfont: { size: 11, color: c.ink3 }, linecolor: c.border,
      title: { text: many ? `${sizes.length} clusters, largest first` : "Cluster", font: { size: 12, color: c.ink3 } }, fixedrange: true },
    yaxis: { title: { text: "Images", font: { size: 12, color: c.ink3 } }, gridcolor: c.grid, zeroline: false,
      tickfont: { size: 11, color: c.ink3 }, fixedrange: true },
    hoverlabel: { bgcolor: c.surface, bordercolor: c.border, font: { color: c.ink, family: c.font, size: 12 } },
    font: { family: c.font, color: c.ink2 },
  }, { ...PLOT_CONFIG, scrollZoom: false, displayModeBar: false });
  div.on("plotly_click", (e) => {
    const p = e.points && e.points[0];
    if (!p) return;
    S.selected = S.selected === p.customdata ? null : p.customdata;
    updateEmphasis();
  });
  div.on("plotly_hover", (e) => { const p = e.points && e.points[0]; if (p) setHovered(p.customdata); });
  div.on("plotly_unhover", () => setHovered(null));
  updateEmphasis();
}

function tierChip(tier) {
  const t = TIERS[tier];
  if (!t) return null;
  return h("span", { class: `status ${t.color.slice(2)}` }, icon(t.icon, 12, 3), t.label);
}

function renderInspector() {
  const el = $("#inspector");
  if (!el || !S.result) return;
  const r = S.result;
  const cid = emphasisCluster();
  if (cid === null || !S.byCluster.has(cid)) {
    el.replaceChildren(h("div", { class: "card-head" }, h("h2", { class: "card-title" }, "Cluster details")),
      h("div", { class: "empty-mini" }, icon("target", 28, 1.6), h("p", null, "Hover or click a cluster in the map or the chart to see its images and makeup here.")));
    return;
  }
  const idx = S.byCluster.get(cid);
  const a = clusterAI(cid);
  const rows = [["Images", `${fmtInt(idx.length)} (${fmtPct(idx.length / r.n_images)})`]];
  if (a && cid !== -1) {
    rows.push(["AI label", a.ai || "—"]);
    if (a.ai2) rows.push(["Runner-up", a.ai2]);
  }
  let comp = null;
  if (r.true) {
    const counts = new Map();
    idx.forEach((i) => counts.set(r.true[i], (counts.get(r.true[i]) || 0) + 1));
    const top = [...counts.entries()].sort((x, y) => y[1] - x[1]).slice(0, 4);
    rows.push(["True classes", fmtInt(counts.size)]);
    comp = h("div", { class: "comp" },
      h("div", { class: "note", style: { fontWeight: 600 } }, "Ground-truth makeup"),
      top.map(([name, n]) => h("div", { class: "comp-row" },
        h("div", { class: "bar", title: name }, h("span", { style: { width: `${(100 * n) / idx.length}%` } }), h("em", null, name)),
        h("b", null, fmtPct(n / idx.length, 0)))));
  }
  const thumbs = h("div", { class: "thumbs-strip" },
    idx.slice(0, 8).map((i, k) => h("img", { src: imgURL(i, 160), alt: basename(r.paths[i]), loading: "lazy",
      onclick: () => openLightbox(idx, k) })));
  const pinned = S.selected === cid;
  el.replaceChildren(
    h("div", { class: "card-head" },
      h("div", null, h("div", { class: "note", style: { fontWeight: 700, letterSpacing: ".05em" } }, pinned ? "SELECTED" : "HOVERED"),
        h("div", { class: "insp-id" }, cid === -1 ? "Noise" : `Cluster ${cid}`)),
      h("div", { class: "spacer" }), a && a.tier ? tierChip(a.tier) : null),
    h("div", { class: "card-body" },
      h("dl", { class: "insp-rows" }, rows.map(([k, v]) => [h("dt", null, k), h("dd", { title: v }, v)])),
      comp, thumbs,
      h("div", { style: { display: "flex", gap: "8px", flexWrap: "wrap" } },
        h("button", { class: "btn accent sm", onclick: () => { S.vCluster = cid; S.vShown = 60; switchTab("verify"); } }, "Review in Verify", icon("arrowR", 14)),
        pinned ? h("button", { class: "btn ghost sm", onclick: () => { S.selected = null; updateEmphasis(); } }, "Clear") : null)));
}

/* ---------- Hover preview card ---------- */
function showHoverCard(i, ev) {
  const card = $("#hover-card");
  const r = S.result;
  const img = card.querySelector("img");
  const want = imgURL(i, 200);
  if (img.getAttribute("src") !== want) img.src = want;
  const cid = r.cluster[i];
  const lines = [h("b", null, cid === -1 ? "Noise" : `Cluster ${cid}`), h("span", null, basename(r.paths[i]))];
  if (r.true) lines.push(h("span", null, `True: ${r.true[i]}`));
  if (S.ann && cid !== -1) lines.push(h("span", null, `AI: ${S.ann.ai[i]}`));
  card.querySelector(".hc-text").replaceChildren(...lines);
  card.hidden = false;
  if (ev) {
    const w = 196, hgt = card.offsetHeight || 230;
    let x = ev.clientX + 18, y = ev.clientY + 18;
    if (x + w > innerWidth - 8) x = ev.clientX - w - 18;
    if (y + hgt > innerHeight - 8) y = ev.clientY - hgt - 18;
    card.style.left = `${x}px`;
    card.style.top = `${Math.max(8, y)}px`;
  }
}
function hideHoverCard() { $("#hover-card").hidden = true; }

/* ---------- CSV export (same columns as the desktop export) ---------- */
function exportResults() {
  const r = S.result;
  const cols = ["path", "filename", "cluster_id", "cluster_label"];
  if (r.true) cols.push("true_class");
  if (S.ann) cols.push("ai_annotation", "ai_second_choice", "margin", "combined_uncertainty", "confidence_tier");
  const rows = r.paths.map((p, i) => {
    const o = { path: p, filename: basename(p), cluster_id: r.cluster[i], cluster_label: r.cluster[i] === -1 ? "Noise" : String(r.cluster[i]) };
    if (r.true) o.true_class = r.true[i];
    if (S.ann) Object.assign(o, { ai_annotation: S.ann.ai[i], ai_second_choice: S.ann.ai2[i],
      margin: S.ann.margin ? S.ann.margin[i] : "", combined_uncertainty: S.ann.combined ? S.ann.combined[i] : "",
      confidence_tier: S.ann.tier[i] });
    return o;
  });
  download("cluster_results.csv", toCSV(cols, rows));
  toast(`Exported ${fmtInt(rows.length)} rows to cluster_results.csv`);
}

/* ======================================================================
   Verify view: annotation + review
   ====================================================================== */
async function loadAnnotation(prompt) {
  const { annotation } = await api("/api/annotation");
  S.ann = annotation && S.result && annotation.token === S.result.token ? annotation : null;
  if (!S.ann) { renderVerify(); return; }
  // One decision per image, seeded from the AI result (noise -> noise).
  resetReview();
  S.result.paths.forEach((p, i) => {
    S.decisions[p] = { final: S.ann.ai[i], status: S.result.cluster[i] === -1 ? "noise" : "species" };
  });
  renderVerify();
  if (prompt && S.ann.autosave_exists) offerRestore();    // not awaited: never blocks rendering
}

async function offerRestore() {
  const ok = await confirmBox("Restore corrections?", "Found autosaved corrections for this dataset. Restore them?", "Restore");
  if (!ok) return;
  try {
    const { decisions } = await api("/api/autosave");
    if (decisions) Object.assign(S.decisions, decisions);
    toast("Corrections restored.");
  } catch (e) { toast(e.message, "bad"); }
  renderVerify();
}

function resetReview() {
  S.decisions = {};
  S.undo = [];
  S.redo = [];
  S.vFilter = "all";
  S.vShown = 60;
}

function updateAnnotateStatus() {
  const el = $("#annot-status");
  const btn = $("#annot-btn");
  if (!el || !btn) return;
  const j = S.job;
  if (j && j.status === "running" && (j.kind === "annotate" || j.kind === "names")) {
    el.textContent = `${j.message} (${j.progress}%)`;
    btn.disabled = true;
  } else if (j && j.status === "running" && j.kind === "report") {
    el.textContent = j.message;
    btn.disabled = true;
  } else {
    btn.disabled = !S.result || !S.result.has_text || isBusy();
    if (S.ann) {
      const c = S.ann.counts;
      el.textContent = `Done: ${c.auto_accept} auto · ${c.review} review · ${c.human_required} human`;
    } else el.textContent = "";
  }
  const rep = $("#report-btn");
  if (rep) rep.disabled = isBusy();
}

function annotationCard() {
  const r = S.result, a = S.form.ann;
  const save = () => saveForm();
  const canFolder = !!r.class_names;
  if (!canFolder && a.source === "folder" && a.taxonomy_csv) a.source = "csv";
  const srcSeg = h("div", { class: "seg", role: "group", "aria-label": "Candidate species source" },
    h("button", { "aria-pressed": String(a.source === "folder"), onclick: () => { a.source = "folder"; save(); renderVerify(); } }, "Folder labels"),
    h("button", { "aria-pressed": String(a.source === "csv"), onclick: () => { a.source = "csv"; save(); renderVerify(); } }, "Taxonomy CSV"));
  const csvPicker = a.source === "csv" ? [
    h("div", { class: `path-box ${a.taxonomy_csv ? "set" : ""}` }, icon("file", 15), h("span", null, a.taxonomy_csv || "No CSV selected")),
    h("button", { class: "btn sm", onclick: async () => {
      const start = a.taxonomy_csv ? a.taxonomy_csv.replace(/[\\/][^\\/]*$/, "") : S.result.settings.folder;
      const p = await openBrowser({ mode: "csv", start });
      if (!p) return;
      toast("Reading the species list...", "info");
      try {
        const { text } = await api(`/api/species-list?path=${encodeURIComponent(p)}`);
        a.taxonomy_csv = p; a.list_text = text; save(); renderVerify();
      } catch (e) { showError("This list cannot be used", e); }
    } }, icon("file", 14), "Browse taxonomy CSV"),
    h("div", { class: "note" }, a.taxonomy_csv && a.list_text ? a.list_text
      : "Any list works: names only, or with order, family, genus, species and common name."),
  ] : [h("div", { class: `note ${canFolder ? "" : "warn"}` }, canFolder
    ? `${fmtInt(r.class_names.length)} species from the folder's subfolder names.`
    : "Needs 'Folder has ground-truth labels' on when the pipeline runs. Otherwise choose a taxonomy CSV.")];

  const nChanged = Object.keys(nameChanges()).length;
  const nameCheck = [
    h("button", { class: "btn sm", disabled: isBusy() || !r.has_text || (a.source === "csv" ? !a.taxonomy_csv : !canFolder),
      onclick: () => { S.namesFor = namesKey(); startJob("/api/check-names", { source: a.source, taxonomy_csv: a.taxonomy_csv }); } },
    icon("search", 14), "Check names"),
    h("div", { class: "note" }, nChanged
      ? [`${fmtInt(nChanged)} names are given to the model as you agreed. `,
        h("button", { class: "btn sm ghost", onclick: () => { a.names = null; save(); renderVerify(); } }, "Undo")]
      : "Optional. Compares your names with the Tree of Life and GBIF. Nothing changes until you agree."),
  ];

  const num = (obj, key, hint) => h("input", { class: "control", type: "number", min: 0, max: 1, step: 0.05, value: obj[key], "aria-label": hint,
    onchange: (e) => { const v = Math.round(clamp01(Number(e.target.value) || 0) * 100) / 100; e.target.value = v; obj[key] = v; save(); } });
  const W = a.weights;
  const weights = h("div", { class: "weights" },
    h("span", null, "S  semantic ", tip("Semantic (text margin) weight")), num(W, "text_margin", "Semantic weight"),
    h("span", null, "P  spatial ", tip("Spatial (membership / silhouette) weight")), num(W, "membership_probability", "Spatial weight"),
    h("span", null, "A  agreement ", tip("Cluster-agreement weight")), num(W, "cluster_agreement", "Agreement weight"),
    h("span", null, "T  taxonomic ", tip("Taxonomic-consistency weight")), num(W, "taxonomic_consistency", "Taxonomic weight"));
  const thresholds = h("div", { class: "weights" },
    h("span", null, "Review threshold ", tip("combined >= this -> 'review'")), num(a, "review_threshold", "Review threshold"),
    h("span", null, "Human threshold ", tip("combined >= this -> 'human_required'")), num(a, "human_threshold", "Human threshold"));

  const hasText = r.has_text;
  const card = h("details", { class: "card", open: !S.ann, id: "annot-card" },
    h("summary", { class: "card-head", style: { paddingBottom: "14px", cursor: "pointer", listStyle: "none" } },
      icon("sparkles", 18),
      h("div", null, h("h2", { class: "card-title" }, "Zero-shot annotation"),
        h("p", { class: "card-sub" }, S.ann ? "Annotated. Open to change the settings and run it again."
          : "Name every cluster by matching it against candidate species, with an uncertainty tier per image.")),
      h("div", { class: "spacer" }),
      S.ann ? h("span", { class: "status good" }, icon("check", 12, 3), "Annotated") : null),
    h("div", { class: "card-body", style: { paddingTop: 0 } },
      h("div", { class: "ann-grid" },
        h("div", null, h("h4", null, "Candidate species"), h("div", { style: { display: "flex", flexDirection: "column", gap: "9px", alignItems: "flex-start" } }, srcSeg, csvPicker, nameCheck)),
        h("div", null, h("h4", null, "Uncertainty signal weights"), weights, h("div", { class: "note", style: { marginTop: "6px" } }, "Need not sum to 1; they are normalised by their total.")),
        h("div", null, h("h4", null, "Confidence tiers"), thresholds,
          h("div", { class: "note", style: { marginTop: "6px" } }, "Images with combined uncertainty below the review threshold are auto-accepted."))),
      h("div", { class: "toolbar", style: { marginTop: "16px", paddingTop: "14px", borderTop: "1px solid var(--border)" } },
        h("button", { class: "btn special", id: "annot-btn", disabled: !hasText || isBusy(), onclick: runAnnotation }, icon("sparkles", 15), S.ann ? "Annotate again" : "Annotate clusters"),
        h("span", { class: "note", id: "annot-status" }),
        h("div", { style: { flex: 1 } }),
        h("span", { class: "note" }, hasText ? `Text encoder: ${modelInfo(r.model).label}, the model that produced these features.`
          : `${modelInfo(r.model).label} has no text encoder. Re-run with a BioCLIP or CLIP model.`))));
  return card;
}

/* The name changes the user agreed to belong to one species list. */
function namesKey() {
  const a = S.form.ann;
  return a.source === "csv" ? `csv:${a.taxonomy_csv}` : `folder:${S.result.settings.folder}`;
}
function nameChanges() {
  const n = S.form.ann.names;
  return n && S.result && n.key === namesKey() ? n.changes : {};
}

/* Shows what the Tree of Life and GBIF say; only the ticked names change. */
async function reviewNames(check) {
  const list = check.suggestions;
  const boxes = list.map((s) => h("input", { type: "checkbox", checked: s.sure, "aria-label": `Use ${s.tree_of_life} for ${s.yours}` }));
  const all = h("input", { type: "checkbox", "aria-label": "Tick all", onchange: (e) => boxes.forEach((b) => { b.checked = e.target.checked; }) });
  const body = h("div", null,
    h("p", { style: { margin: "0 0 10px" } }, check.summary),
    check.gbif_failed ? h("p", { class: "note warn" }, "GBIF could not be reached for some names, so older names may be missing here.") : null,
    list.length ? h("div", { class: "names-table" }, h("table", { class: "data" },
      h("thead", null, h("tr", null, h("th", null, all), h("th", null, "Your name"), h("th", null, "Tree of Life"), h("th", null, "GBIF"), h("th", null, "Why"))),
      h("tbody", null, list.map((s, i) => h("tr", { onclick: (e) => { if (e.target !== boxes[i]) boxes[i].checked = !boxes[i].checked; } },
        h("td", null, boxes[i]), h("td", null, s.yours), h("td", null, s.tree_of_life), h("td", null, s.gbif || "–"),
        h("td", null, h("span", { class: `status ${s.sure ? "neutral" : "warning"}` }, s.why))))))) : null,
    check.not_found.length ? h("details", { style: { marginTop: "12px" } },
      h("summary", { style: { cursor: "pointer" } }, `${fmtInt(check.not_found.length)} names without a suggestion stay as they are`),
      h("ul", { class: "note" }, check.not_found.map((n) => h("li", null, `${n.label}: ${n.why}`)))) : null,
    h("p", { class: "note", style: { margin: "12px 0 0" } }, check.note));
  const ok = await dialog({ title: "Check names", body, size: "wide",
    buttons: list.length ? [{ label: "Keep my names", value: false, class: "ghost" }, { label: "Use the ticked names", value: true, class: "primary" }]
      : [{ label: "Close", value: null, class: "primary" }] });
  if (ok === null) return;
  const changes = {};
  if (ok) list.forEach((s, i) => { if (boxes[i].checked) changes[s.label] = s.new; });
  S.form.ann.names = { key: S.namesFor || namesKey(), changes };
  saveForm();
  renderVerify();
}

function runAnnotation() {
  const a = S.form.ann;
  const w = a.weights;
  if (w.text_margin + w.membership_probability + w.cluster_agreement + w.taxonomic_consistency <= 0) {
    toast("At least one uncertainty weight must be greater than 0.", "bad");
    return;
  }
  startJob("/api/annotate", { source: a.source, taxonomy_csv: a.taxonomy_csv, weights: w,
    review_threshold: a.review_threshold, human_threshold: a.human_threshold, name_changes: nameChanges() });
}

/* ---------- Decisions: undo / redo / autosave ---------- */
let autosaveTimer = 0;
function snapshot() {
  S.undo.push(JSON.stringify(S.decisions));
  if (S.undo.length > 200) S.undo.shift();
  S.redo = [];
}
function afterChange(rerender = true) {
  clearTimeout(autosaveTimer);
  autosaveTimer = setTimeout(() => {
    api("/api/autosave", { method: "POST", body: { decisions: S.decisions } }).catch((e) => toast(`Autosave failed: ${e.message}`, "bad"));
  }, 500);
  updateUndoRedo();
  if (rerender) renderClusterDetail();
  renderClusterList();
}
function updateUndoRedo() {
  const u = $("#undo-btn"), r = $("#redo-btn");
  if (u) u.disabled = !S.undo.length;
  if (r) r.disabled = !S.redo.length;
}
function undo() { if (!S.undo.length) return; S.redo.push(JSON.stringify(S.decisions)); S.decisions = JSON.parse(S.undo.pop()); afterChange(); }
function redo() { if (!S.redo.length) return; S.undo.push(JSON.stringify(S.decisions)); S.decisions = JSON.parse(S.redo.pop()); afterChange(); }

const pathAt = (i) => S.result.paths[i];
function setImageLabel(i, text, rerender = false) {
  text = (text || "").trim();
  if (!text) return;
  snapshot();
  S.decisions[pathAt(i)] = { final: text, status: "species" };
  afterChange(rerender);
}
function setImageStatus(i, status) {
  snapshot();
  const d = Object.assign({ final: "" }, S.decisions[pathAt(i)]);
  d.status = status;
  S.decisions[pathAt(i)] = d;
  afterChange();
}
function resetImage(i) {
  snapshot();
  S.decisions[pathAt(i)] = { final: S.ann.ai[i], status: "species" };
  afterChange();
}
function clusterIdx() { return S.byCluster.get(S.vCluster) || []; }
function confirmCluster() {
  snapshot();
  clusterIdx().forEach((i) => { S.decisions[pathAt(i)] = { final: S.ann.ai[i], status: "species" }; });
  afterChange();
  toast(`Confirmed the AI label for ${clusterIdx().length} images.`);
}
function confirmRunnerUp() {
  const idx = clusterIdx();
  const runner = idx.length ? S.ann.ai2[idx[0]] : "";
  if (!runner) { toast("This cluster has no runner-up species.", "info"); return; }
  snapshot();
  idx.forEach((i) => { S.decisions[pathAt(i)] = { final: runner, status: "species" }; });
  afterChange();
}
function relabelCluster(label) {
  label = (label || "").trim();
  if (!label) { toast("Type or pick a species to apply.", "info"); return; }
  snapshot();
  clusterIdx().forEach((i) => { S.decisions[pathAt(i)] = { final: label, status: "species" }; });
  afterChange();
}
function markCluster(status) {
  snapshot();
  clusterIdx().forEach((i) => {
    const d = Object.assign({ final: "" }, S.decisions[pathAt(i)]);
    d.status = status;
    S.decisions[pathAt(i)] = d;
  });
  afterChange();
}

function saveSession() {
  if (!Object.keys(S.decisions).length) { toast("Run annotation first.", "info"); return; }
  download("review_session.json", JSON.stringify({ decisions: S.decisions }, null, 2), "application/json");
}
function loadSession() {
  const input = h("input", { type: "file", accept: ".json,application/json" });
  input.onchange = async () => {
    const file = input.files[0];
    if (!file) return;
    try {
      const data = JSON.parse(await file.text());
      const dec = data && typeof data === "object" ? (data.decisions || data) : null;
      if (!dec || typeof dec !== "object" || Array.isArray(dec)) throw new Error("not a session file");
      snapshot();
      S.decisions = {};
      for (const [k, v] of Object.entries(dec)) S.decisions[String(k)] = v;
      afterChange();
      toast(`Loaded ${Object.keys(S.decisions).length} decisions from session.`);
    } catch (e) { showError("Load failed", e); }
  };
  input.click();
}
function exportDecisions() {
  const entries = Object.entries(S.decisions);
  if (!entries.length) { toast("Run annotation first.", "info"); return; }
  download("decisions.csv", toCSV(["file_path", "final_label", "status"],
    entries.map(([p, d]) => ({ file_path: p, final_label: d.final || "", status: d.status || "species" }))));
  toast(`${fmtInt(entries.length)} decisions exported. Compatible with the pipeline's apply_decisions().`);
}
function generateReport() {
  startJob("/api/report", { gbif: S.gbif });
}

/* ---------- Verify rendering ---------- */
function orderedClusters() {
  const r = S.result;
  let names = [...S.byCluster.keys()];
  const tierOf = (c) => (S.ann ? S.ann.cluster_tier[String(c)] : null);
  if (S.ann) {
    names.sort((a, b) => (a === -1 ? 1 : b === -1 ? -1 : (TIER_PRIO[tierOf(a)] ?? 3) - (TIER_PRIO[tierOf(b)] ?? 3) || a - b));
  } else {
    names.sort((a, b) => (a === -1 ? -1 : b === -1 ? 1 : a - b));
  }
  const f = S.vFilter;
  if (f === "noise") names = names.filter((c) => c === -1);
  else if (f !== "all" && S.ann) names = names.filter((c) => c !== -1 && tierOf(c) === f);
  const q = S.vSearch.trim().toLowerCase();
  if (q) {
    names = names.filter((c) => {
      if (String(c) === q || (c === -1 && "noise".startsWith(q))) return true;
      const a = clusterAI(c);
      if (a && a.ai && a.ai.toLowerCase().includes(q)) return true;
      if (r.true) return (S.byCluster.get(c) || []).some((i) => r.true[i].toLowerCase().includes(q));
      return false;
    });
  }
  return names;
}

function tierIcon(tier) {
  const t = TIERS[tier];
  if (!t) return h("span", { class: `tier-ico ${tier === "noise" ? "noise" : "none"}` }, icon(tier === "noise" ? "noise" : "image", 11, 2.4));
  return h("span", { class: `tier-ico ${tier}`, title: t.label }, icon(t.icon, 11, 3));
}

function renderVerify() {
  const v = $("#view-verify");
  if (!S.result) {
    v.replaceChildren(emptyState("Nothing to verify yet", "Run the pipeline first. Then annotate the clusters here and review every image, worst-first."));
    return;
  }
  const blocks = [annotationCard()];
  if (S.ann) {
    const c = S.ann.counts;
    const acc = [];
    if (S.ann.overall_acc != null) acc.push(h("span", { class: "pill", "data-tip": "Share of non-noise images whose AI label matches their true class." },
      "Image accuracy ", h("b", null, fmtPct(S.ann.overall_acc)), ` (${S.ann.overall_acc_n[0]}/${S.ann.overall_acc_n[1]})`));
    if (S.ann.cluster_acc != null) acc.push(h("span", { class: "pill", "data-tip": "A cluster counts as correct when its AI label matches the majority true class of its images." },
      "Cluster accuracy ", h("b", null, fmtPct(S.ann.cluster_acc)), ` (${S.ann.cluster_acc_n[0]}/${S.ann.cluster_acc_n[1]})`));
    blocks.push(h("div", { class: "toolbar" },
      h("div", { class: "tier-chips" },
        Object.entries(TIERS).map(([k, t]) => h("span", { class: `status ${t.color.slice(2)}`, style: { fontSize: "12.5px", padding: "3px 10px 3px 8px" } },
          icon(t.icon, 13, 3), `${fmtInt(c[k])} ${t.short.toLowerCase()}`))),
      acc,
      h("div", { style: { flex: 1 } }),
      h("button", { class: "btn sm", id: "undo-btn", onclick: undo, "data-tip": "Undo" }, icon("undo", 14), "Undo"),
      h("button", { class: "btn sm", id: "redo-btn", onclick: redo, "data-tip": "Redo" }, icon("redo", 14), "Redo"),
      h("span", { class: "sep" }),
      h("button", { class: "btn sm", onclick: saveSession }, icon("save", 14), "Save session"),
      h("button", { class: "btn sm", onclick: loadSession }, icon("upload", 14), "Load session"),
      h("button", { class: "btn sm", onclick: exportDecisions }, icon("download", 14), "Export decisions"),
      h("span", { class: "sep" }),
      h("label", { class: "switch", "data-tip": "Show photographs of each proposed species from GBIF beside its cluster in the report.\n\nSends species names only, never images. Stores URLs, so the report needs a connection when opened.\n\nGBIF photographs are contributor-submitted and not necessarily expert-verified: they support a visual comparison, not a determination." },
        h("input", { type: "checkbox", checked: S.gbif, onchange: (e) => { S.gbif = e.target.checked; } }), "GBIF photos"),
      h("button", { class: "btn sm accent", id: "report-btn", disabled: isBusy(), onclick: generateReport }, icon("globe", 14), "Web report")));
  }
  const listCard = h("div", { class: "card cluster-list-card" },
    h("div", { class: "cluster-list-head" },
      h("div", { class: "search" }, icon("search", 14),
        h("input", { class: "control", placeholder: "Search cluster or species", value: S.vSearch, "aria-label": "Search clusters",
          oninput: (e) => { S.vSearch = e.target.value; renderClusterList(); } })),
      h("div", { class: "filter-chips", role: "group", "aria-label": "Filter by tier" },
        [["all", "All"], ["human_required", "Human"], ["review", "Review"], ["auto_accept", "Auto"], ["noise", "Noise"]].map(([k, l]) =>
          h("button", { class: "fchip", "aria-pressed": String(S.vFilter === k), disabled: !S.ann && k !== "all",
            onclick: () => { S.vFilter = k; renderClusterList(); } }, k !== "all" ? tierIcon(k) : null, l)))),
    h("div", { class: "cluster-list", id: "cluster-list" }));
  blocks.push(h("div", { class: "verify-split" }, listCard, h("div", { id: "cluster-detail", style: { display: "flex", flexDirection: "column", gap: "16px", minWidth: 0 } })));
  v.replaceChildren(...blocks);
  if (S.ann) {
    const dl = h("datalist", { id: "cands" }, S.ann.candidates.map((cname) => h("option", { value: cname })));
    v.append(dl);
  }
  updateUndoRedo();
  updateAnnotateStatus();
  renderClusterList();
  renderClusterDetail();
}

function renderClusterList() {
  const list = $("#cluster-list");
  if (!list) return;
  const names = orderedClusters();
  const before = S.vCluster;
  if (!names.includes(S.vCluster)) S.vCluster = names.length ? names[0] : null;
  if (S.vCluster !== before) { S.vShown = 60; renderClusterDetail(); }
  document.querySelectorAll(".filter-chips .fchip").forEach((b, i) => {
    b.setAttribute("aria-pressed", String(["all", "human_required", "review", "auto_accept", "noise"][i] === S.vFilter));
  });
  if (!names.length) { list.replaceChildren(h("div", { class: "fs-empty" }, "No clusters match.")); return; }
  list.replaceChildren(...names.map((cid) => {
    const a = clusterAI(cid);
    const n = (S.byCluster.get(cid) || []).length;
    const edited = S.ann && (S.byCluster.get(cid) || []).some((i) => isEdited(i));
    return h("button", { class: "citem", "aria-current": String(cid === S.vCluster),
      onclick: () => { S.vCluster = cid; S.vShown = 60; renderClusterList(); renderClusterDetail(); $("#cluster-detail").scrollIntoView({ block: "nearest" }); } },
      tierIcon(cid === -1 ? "noise" : a && a.tier),
      h("span", { class: "cname" }, cid === -1 ? "Noise" : `Cluster ${cid}`, edited ? h("span", { style: { color: "var(--accent)", marginLeft: "6px" }, title: "Edited" }, "•") : null),
      h("span", { class: "csize" }, fmtInt(n)),
      a && cid !== -1 ? h("span", { class: "clabel" }, a.ai) : null);
  }));
  const cur = list.querySelector('[aria-current="true"]');
  if (cur) cur.scrollIntoView({ block: "nearest" });
}

function isEdited(i) {
  const d = S.decisions[pathAt(i)];
  if (!d || !S.ann) return false;
  const seedStatus = S.result.cluster[i] === -1 ? "noise" : "species";
  return d.final !== S.ann.ai[i] || d.status !== seedStatus;
}

function meter(label, value, hint) {
  return h("div", { class: "signal", "data-tip": hint },
    h("div", { class: "signal-top" }, label, h("b", null, value.toFixed(2))),
    h("div", { class: "meter" }, h("span", { style: { width: `${clamp01(value) * 100}%` } })));
}

function renderClusterDetail() {
  const host = $("#cluster-detail");
  if (!host) return;
  const cid = S.vCluster;
  if (cid === null) { host.replaceChildren(h("div", { class: "card card-body" }, "No clusters match this filter.")); return; }
  const idx = S.byCluster.get(cid) || [];
  const a = clusterAI(cid);
  const ann = S.ann && cid !== -1 ? S.ann : null;

  const title = h("div", { class: "cluster-title-row" },
    h("h2", null, cid === -1 ? "Noise" : `Cluster ${cid}`),
    h("span", { class: "pill" }, `${fmtInt(idx.length)} images`),
    ann && a.tier ? tierChip(a.tier) : null);
  const headBits = [title];
  if (ann) {
    const caccs = idx.map((i) => S.ann.correct[i]).filter((x) => x !== null && x !== undefined);
    headBits.push(h("div", { class: "ai-line" },
      h("span", null, "AI: ", h("b", null, a.ai || "—")),
      a.ai2 ? h("span", null, "Runner-up: ", h("b", null, a.ai2), isNum(a.margin) ? ` (Δ${a.margin.toFixed(3)})` : "") : null,
      caccs.length ? h("span", null, "Accuracy: ", h("b", null, `${Math.round((100 * caccs.filter(Boolean).length) / caccs.length)}%`)) : null));
    const mean = (arr) => (arr ? idx.reduce((s, i) => s + (arr[i] || 0), 0) / Math.max(idx.length, 1) : 0);
    const sem = mean(S.ann.S), spa = mean(S.ann.P), agr = mean(S.ann.A), tax = mean(S.ann.T);
    const conf = clamp01(1 - (spa * 0.5 + agr * 0.5));
    headBits.push(h("div", { class: "signals" },
      meter("S semantic", sem, "Cluster mean of the semantic (text margin) uncertainty. 0-1, higher is worse."),
      meter("P spatial", spa, "Cluster mean of the spatial (membership) uncertainty. 0-1, higher is worse."),
      meter("A agreement", agr, "Cluster mean of the agreement uncertainty. 0-1, higher is worse."),
      meter("T taxonomic", tax, "Cluster mean of the taxonomic-consistency uncertainty. 0-1, higher is worse."),
      h("div", { class: "signal", "data-tip": "Cluster conf = cluster cohesion = 1 - (P*0.5 + A*0.5), from the cluster-mean spatial and agreement signals. Separate from each image's annotation confidence on the cards." },
        h("div", { class: "signal-top" }, "Cluster conf", h("b", null, `${Math.round(conf * 100)}%`)),
        h("div", { class: "meter" }, h("span", { style: { width: `${conf * 100}%`, background: "var(--series-1)" } })))));
    const refs = [];
    for (const [lab, tag] of [[a.ai, "Reference: top-1"], [a.ai2, "Reference: runner-up"]]) {
      const ix = lab && S.ann.refs[lab];
      if (ix && ix.length) refs.push(h("div", { class: "ref-group" }, h("h5", null, `${tag} · ${lab}`),
        h("div", { class: "ref-imgs" }, ix.map((i, k) => h("img", { src: imgURL(i, 160), alt: lab, loading: "lazy", onclick: () => openLightbox(ix, k) })))));
    }
    if (refs.length) headBits.push(h("div", { class: "refs" }, refs));
    const relabelInput = h("input", { class: "control", list: "cands", placeholder: "Species for the whole cluster", "aria-label": "Species for the whole cluster",
      onkeydown: (e) => { if (e.key === "Enter") relabelCluster(e.target.value); } });
    headBits.push(h("div", { class: "cluster-actions" },
      h("button", { class: "btn sm primary", onclick: confirmCluster }, icon("check", 14), "Confirm cluster (AI)"),
      h("button", { class: "btn sm", onclick: confirmRunnerUp, disabled: !a.ai2 }, icon("arrowR", 14), "Confirm runner-up"),
      h("span", { class: "sep", style: { width: "1px", height: "22px", background: "var(--border)" } }),
      relabelInput,
      h("button", { class: "btn sm", onclick: () => relabelCluster(relabelInput.value) }, icon("tag", 14), "Apply to cluster"),
      h("span", { class: "sep", style: { width: "1px", height: "22px", background: "var(--border)" } }),
      h("button", { class: "btn sm", onclick: () => markCluster("noise") }, icon("noise", 14), "All noise"),
      h("button", { class: "btn sm", onclick: () => markCluster("junk") }, icon("ban", 14), "All junk")));
  }
  const head = h("div", { class: "card" }, h("div", { class: "card-body cluster-head" }, headBits));

  const shown = idx.slice(0, S.vShown);
  const gallery = h("div", { class: "gallery" }, shown.map((i, k) => imageCard(i, idx, k)));
  const more = idx.length > S.vShown
    ? h("div", { class: "more-row" }, h("button", { class: "btn accent", onclick: () => { S.vShown += 60; renderClusterDetail(); } },
      `Show 60 more (${fmtInt(idx.length - S.vShown)} remaining)`)) : null;
  host.replaceChildren(head, gallery, more);
}

function imageCard(i, idxList, k) {
  const r = S.result;
  const path = pathAt(i);
  const cid = r.cluster[i];
  const ann = S.ann && cid !== -1 ? S.ann : null;
  const dec = S.decisions[path];
  const status = dec ? dec.status : null;
  const flagged = status === "noise" || status === "junk";
  const tier = ann ? ann.tier[i] : "";
  const img = h("img", { src: imgURL(i, 260), alt: basename(path), loading: "lazy",
    onerror: (e) => e.target.replaceWith(h("span", { class: "broken" }, "Corrupt image")) });
  const meta = [];
  if (r.true) {
    const ok = ann ? ann.correct[i] : null;
    meta.push(h("div", { class: "truth", title: r.true[i] }, h("span", null, `True: ${r.true[i]}`),
      ok === true ? h("span", { class: "mark-ok" }, icon("check", 12, 3), "correct") : ok === false ? h("span", { class: "mark-bad" }, icon("x", 12, 3), "wrong") : null));
  }
  meta.push(h("div", { class: "fname", title: path }, basename(path)));
  if (ann) {
    const cu = ann.combined ? ann.combined[i] || 0 : 0;
    const t = TIERS[tier];
    const rv = S.ann.settings ? S.ann.settings.review_threshold : 0.55;
    const hu = S.ann.settings ? S.ann.settings.human_threshold : 0.7;
    meta.push(h("div", { class: "conf", "data-tip": `conf = 1 - combined uncertainty (unc).\nTier is decided from unc vs thresholds:\n  unc < ${rv.toFixed(2)}  -> auto_accept\n  ${rv.toFixed(2)} <= unc < ${hu.toFixed(2)}  -> review\n  unc >= ${hu.toFixed(2)}  -> human_required` },
      h("span", null, h("b", null, `${Math.round(clamp01(1 - cu) * 100)}%`), ` conf · unc ${cu.toFixed(2)}`),
      t ? h("span", { class: `status ${t.color.slice(2)}` }, icon(t.icon, 11, 3), t.short) : null));
    const f2 = (arr) => (arr ? (arr[i] || 0).toFixed(2) : "–");
    meta.push(h("div", { class: "sig", "data-tip": "Per-image uncertainty (0-1, higher = worse): S semantic, P spatial, A agreement, T taxonomic" },
      `S${f2(ann.S)} P${f2(ann.P)} A${f2(ann.A)} T${f2(ann.T)}`));
    const ai1 = ann.ai[i], ai2 = ann.ai2[i];
    meta.push(h("div", { class: "row-btns" },
      h("button", { class: "btn", "data-tip": ai1, onclick: () => setImageLabel(i, ai1, true) }, icon("check", 12, 2.6), "top-1"),
      ai2 ? h("button", { class: "btn", "data-tip": ai2, onclick: () => setImageLabel(i, ai2, true) }, icon("arrowR", 12, 2.6), "runner-up") : null));
    meta.push(h("input", { class: "control relabel", list: "cands", value: dec ? dec.final : ai1, "aria-label": "Relabel this image", title: "Relabel this image (type or pick a species)",
      onchange: (e) => setImageLabel(i, e.target.value, false) }));
    meta.push(h("div", { class: "row-btns" },
      h("button", { class: "btn", onclick: () => setImageStatus(i, "noise") }, icon("noise", 12), "noise"),
      h("button", { class: "btn", onclick: () => setImageStatus(i, "junk") }, icon("ban", 12), "junk"),
      h("button", { class: "btn", onclick: () => resetImage(i) }, icon("reset", 12), "reset")));
  }
  return h("div", { class: `icard ${tier} ${ann && flagged ? "flagged" : ""}` },
    ann && flagged ? h("span", { class: "flag-badge" }, icon(status === "noise" ? "noise" : "ban", 11, 2.6), status.toUpperCase()) : null,
    ann && isEdited(i) && !flagged ? h("span", { class: "edited-dot", title: "Edited" }) : null,
    h("div", { class: "thumb", onclick: () => openLightbox(idxList, k) }, img),
    h("div", { class: "meta" }, meta));
}

/* ======================================================================
   Lightbox
   ====================================================================== */
function openLightbox(list, pos) {
  if (!list || !list.length) return;
  const r = S.result;
  const img = h("img", { alt: "" });
  const cap = h("div", { class: "cap" });
  const show = () => {
    const i = list[pos];
    img.src = imgURL(i, 1600);
    const bits = [basename(r.paths[i]), h("span", null, `  ·  ${r.cluster[i] === -1 ? "Noise" : `Cluster ${r.cluster[i]}`}`)];
    if (r.true) bits.push(h("span", null, `  ·  True: ${r.true[i]}`));
    if (S.ann && r.cluster[i] !== -1) bits.push(h("span", null, `  ·  AI: ${S.ann.ai[i]}`));
    bits.push(h("span", null, `  ·  ${pos + 1} / ${list.length}`));
    cap.replaceChildren(...bits);
  };
  const close = () => { lb.remove(); document.removeEventListener("keydown", onKey); };
  const step = (d) => { pos = (pos + d + list.length) % list.length; show(); };
  const onKey = (e) => {
    if (e.key === "Escape") close();
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === "ArrowLeft") step(-1);
  };
  const lb = h("div", { class: "lightbox", role: "dialog", "aria-modal": "true", "aria-label": "Image viewer",
    onclick: (e) => { if (e.target === lb) close(); } },
    img, cap,
    list.length > 1 ? h("button", { class: "lb-btn lb-prev", "aria-label": "Previous image", onclick: () => step(-1) }, icon("chevL", 22)) : null,
    list.length > 1 ? h("button", { class: "lb-btn lb-next", "aria-label": "Next image", onclick: () => step(1) }, icon("chevR", 22)) : null,
    h("button", { class: "lb-btn lb-close", "aria-label": "Close", onclick: close }, icon("x", 20)));
  document.body.append(lb);
  document.addEventListener("keydown", onKey);
  show();
}

/* ======================================================================
   History
   ====================================================================== */
async function loadHistory() {
  try {
    const d = await api("/api/history");
    S.hist.rows = d.rows;
    S.hist.path = d.path;
  } catch (e) { S.hist.rows = []; }
  const c = $("#hist-count");
  c.textContent = S.hist.rows.length;
  c.hidden = !S.hist.rows.length;
}

function rowScore(row) {
  const ari = fnum(row.ARI);
  if (ari !== null) return [ari, ari.toFixed(3), "ARI"];
  const sil = fnum(row.Silhouette);
  if (sil !== null) return [sil, sil.toFixed(3), "Silhouette"];
  return [null, "—", "score"];
}
const fmtTs = (ts) => (String(ts).includes("T") ? String(ts).replace("T", " ").slice(0, 16) : String(ts));
const pipelineStr = (row) => `${row.reduction || "?"} → ${row.clustering || "?"}`;
function paramsStr(js) {
  let d = {};
  try { d = JSON.parse(js || "{}"); } catch (e) { d = {}; }
  const s = Object.entries(d).map(([k, v]) => `${k}=${v}`).join(", ");
  return s || "default";
}
function scoreColor(score, metric) {
  const st = statusFor(metric, score);
  return st ? `var(--${st})` : "var(--ink-2)";
}

function bestRow(rows) {
  const ari = rows.filter((r) => fnum(r.ARI) !== null);
  if (ari.length) return ari.reduce((a, b) => (fnum(b.ARI) > fnum(a.ARI) ? b : a));
  const sil = rows.filter((r) => fnum(r.Silhouette) !== null);
  return sil.length ? sil.reduce((a, b) => (fnum(b.Silhouette) > fnum(a.Silhouette) ? b : a)) : null;
}

function std(vals) {
  if (vals.length < 2) return 0;
  const m = vals.reduce((a, b) => a + b, 0) / vals.length;
  return Math.sqrt(vals.reduce((a, b) => a + (b - m) ** 2, 0) / (vals.length - 1));
}

function groupByConfig(rows) {
  const groups = new Map();
  rows.forEach((r) => { if (!groups.has(r._config)) groups.set(r._config, []); groups.get(r._config).push(r); });
  const out = [];
  for (const [key, runs] of groups) {
    const scores = runs.map((r) => rowScore(r)[0]).filter((x) => x !== null);
    const mean = scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : null;
    const rep = runs.reduce((a, b) => ((rowScore(b)[0] ?? -Infinity) > (rowScore(a)[0] ?? -Infinity) ? b : a));
    const avg = (k) => { const v = runs.map((r) => fnum(r[k])).filter((x) => x !== null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
    out.push({ key, runs, rep, mean, std: std(scores), n: runs.length, clusters: avg("n_clusters"), noise: avg("noise_pct") });
  }
  out.sort((a, b) => (b.mean ?? -Infinity) - (a.mean ?? -Infinity));
  out.forEach((g, i) => { g.rank = i + 1; });
  return out;
}

function renderHistory() {
  const v = $("#view-history");
  const H = S.hist;
  const all = H.rows;
  const datasets = [...new Set(all.map((r) => r.dataset).filter(Boolean))].sort();
  if (H.dataset !== "All" && !datasets.includes(H.dataset)) H.dataset = "All";
  const view = H.dataset === "All" ? all : all.filter((r) => r.dataset === H.dataset);
  const best = bestRow(view);
  const nCfg = new Set(all.map((r) => r._config)).size;

  let hero;
  if (best) {
    const [score, stext, metric] = rowScore(best);
    hero = h("div", { class: "card hero", style: { borderLeftColor: scoreColor(score, metric) } },
      h("div", { class: "grow" }, h("div", { class: "eyebrow" }, "LEADING CONFIGURATION"),
        h("div", { class: "hero-name" }, `${best.model} · ${pipelineStr(best)}`),
        h("div", { class: "hero-sub" }, `${best.dataset} · ${best.n_clusters} clusters · ${fmtTs(best.timestamp)}`)),
      h("div", { class: "hstat" }, h("div", { class: "cap" }, metric.toUpperCase()), h("div", { class: "val", style: { color: scoreColor(score, metric) } }, stext)),
      h("div", { class: "hstat" }, h("div", { class: "cap" }, "RUNS"), h("div", { class: "val" }, fmtInt(all.length))),
      h("div", { class: "hstat" }, h("div", { class: "cap" }, "CONFIGS"), h("div", { class: "val" }, fmtInt(nCfg))));
  } else {
    hero = h("div", { class: "card hero" }, h("div", { class: "grow" }, h("div", { class: "eyebrow" }, "LEADING CONFIGURATION"),
      h("div", { class: "hero-name" }, "No runs yet"), h("div", { class: "hero-sub" }, "Run the pipeline and every result is tracked here.")));
  }

  const head = h("div", { class: "page-head" },
    h("div", null, h("h1", { class: "page-title" }, "Run history"),
      h("p", { class: "card-sub", style: { marginTop: "4px" } }, "Every run from the desktop and web apps, from one shared log.")),
    h("div", { class: "spacer" }),
    h("div", { class: "toolbar" },
      h("label", { class: "label" }, "Dataset",
        h("select", { class: "control", style: { width: "200px", marginLeft: "6px" }, value: H.dataset,
          onchange: (e) => { H.dataset = e.target.value; H.selectedKey = null; renderHistory(); } },
          ["All", ...datasets].map((d) => h("option", { value: d }, d)))),
      h("label", { class: "switch", "data-tip": "One row per configuration, scored as the mean ± standard deviation across its seeds." },
        h("input", { type: "checkbox", checked: H.grouped, onchange: (e) => { H.grouped = e.target.checked; H.selectedKey = null; H.sort = null; renderHistory(); } }),
        "Group by config"),
      h("button", { class: "btn sm", onclick: async () => { await loadHistory(); renderHistory(); toast("History refreshed."); } }, icon("refresh", 14), "Refresh"),
      h("button", { class: "btn sm", onclick: async () => {
        try { const d = await api("/api/history/open", { method: "POST", body: {} }); if (!d.ok) toast(d.path, "info"); }
        catch (e) { toast(e.message, "bad"); }
      } }, icon("external", 14), "Open folder")));

  const items = H.grouped ? groupByConfig(view) : view.slice().reverse().map((r) => ({ run: r, key: `run-${r._uid}` }));
  if (H.grouped) items.forEach((g) => { g.key = `cfg-${g.key}`; });

  const cols = H.grouped
    ? [["#", "rank", true], ["Dataset", "dataset"], ["Model", "model"], ["Pipeline", "pipeline"], ["Score", "score", true], ["n", "n", true], ["Clusters", "clusters", true], ["Noise %", "noise", true]]
    : [["Date", "date"], ["Dataset", "dataset"], ["Model", "model"], ["Pipeline", "pipeline"], ["Score", "score", true], ["Clusters", "clusters", true], ["Noise %", "noise", true]];
  const val = (it, k) => {
    const r = it.run || it.rep;
    switch (k) {
      case "rank": return it.rank;
      case "date": return r.timestamp;
      case "dataset": return r.dataset;
      case "model": return r.model;
      case "pipeline": return pipelineStr(r);
      case "score": return it.run ? rowScore(r)[0] : it.mean;
      case "n": return it.n;
      case "clusters": return it.run ? fnum(r.n_clusters) : it.clusters;
      case "noise": return it.run ? fnum(r.noise_pct) : it.noise;
      default: return null;
    }
  };
  if (H.sort) {
    const { key, dir } = H.sort;
    items.sort((a, b) => {
      const x = val(a, key), y = val(b, key);
      if (x === y) return 0;
      if (x === null || x === undefined) return 1;
      if (y === null || y === undefined) return -1;
      return (x > y ? 1 : -1) * dir;
    });
  }
  if (!H.selectedKey || !items.some((it) => it.key === H.selectedKey)) {
    const b = best && items.find((it) => (it.run ? it.run === best : it.runs.includes(best)));
    H.selectedKey = (H.grouped ? items[0] : b || items[0])?.key || null;
  }

  const thead = h("thead", null, h("tr", null, cols.map(([label, key, num]) => h("th", {
    class: num ? "num" : "", "aria-sort": H.sort && H.sort.key === key ? (H.sort.dir > 0 ? "ascending" : "descending") : null,
    onclick: () => { H.sort = H.sort && H.sort.key === key ? { key, dir: -H.sort.dir } : { key, dir: num ? -1 : 1 }; renderHistory(); },
  }, label, H.sort && H.sort.key === key ? h("span", { class: "arrow" }, H.sort.dir > 0 ? "▲" : "▼") : null))));
  const tbody = h("tbody", null, items.map((it) => {
    const r = it.run || it.rep;
    const [score, stext, metric] = it.run ? rowScore(r) : [it.mean, it.mean !== null ? `${it.mean.toFixed(3)} ± ${it.std.toFixed(3)}` : "—", rowScore(it.rep)[2]];
    const noise = val(it, "noise");
    const noiseCell = h("td", { class: "num", style: noise !== null && noise >= 10 ? { color: "var(--warning)", fontWeight: 700 } : null,
      "data-tip": noise !== null && noise >= 10 ? `${noise.toFixed(1)}% of images were labelled noise and are excluded from ARI/NMI/Hungarian: the score describes only the remaining images.` : null },
      noise === null ? "—" : noise.toFixed(2));
    const cells = H.grouped
      ? [h("td", null, it.rank), h("td", null, r.dataset), h("td", null, r.model), h("td", { "data-tip": `Reduction: ${r.reduction} (${paramsStr(r.reduction_params)})\nClustering: ${r.clustering} (${paramsStr(r.clustering_params)})` }, pipelineStr(r)),
        h("td", { class: "num" }, h("span", { class: "score", style: { color: scoreColor(score, metric) } }, stext)), h("td", { class: "num" }, it.n),
        h("td", { class: "num" }, it.clusters === null ? "—" : it.clusters.toFixed(1)), noiseCell]
      : [h("td", null, fmtTs(r.timestamp)), h("td", null, r.dataset), h("td", null, r.model), h("td", { "data-tip": `Reduction: ${r.reduction} (${paramsStr(r.reduction_params)})\nClustering: ${r.clustering} (${paramsStr(r.clustering_params)})` }, pipelineStr(r)),
        h("td", { class: "num" }, h("span", { class: "score", style: { color: scoreColor(score, metric) } }, stext)),
        h("td", { class: "num" }, fnum(r.n_clusters) === null ? "—" : fmtInt(r.n_clusters)), noiseCell];
    return h("tr", { class: [it.key === H.selectedKey ? "selected" : "", !H.grouped && r === best ? "best" : "", H.grouped && it.rank === 1 ? "best" : ""].join(" "),
      onclick: () => { H.selectedKey = it.key; renderHistory(); } }, cells);
  }));
  const table = h("div", { class: "card hist-table-card" },
    items.length ? h("div", { class: "table-wrap", style: { borderTop: 0 } }, h("table", { class: "data" }, thead, tbody))
      : h("div", { class: "fs-empty", style: { padding: "40px" } }, "No runs recorded yet."));

  const sel = items.find((it) => it.key === H.selectedKey);
  const details = h("div", { class: "card details" }, h("div", { class: "card-body" }, sel ? historyDetails(sel) : h("p", { class: "note" }, "Select a run to see its full configuration and metrics.")));
  v.replaceChildren(head, hero, h("div", { class: "hist-split" }, table, details));
}

function historyDetails(it) {
  const dl = (pairs) => h("dl", null, pairs.map(([k, val]) => [h("dt", null, k), h("dd", null, val === "" || val === null || val === undefined ? "—" : val)]));
  const r = it.run || it.rep;
  const actions = h("div", { class: "toolbar", style: { marginTop: "18px" } },
    h("button", { class: "btn accent sm", onclick: () => applySettings(r) }, icon("sliders", 14), "Apply settings"),
    h("button", { class: "btn sm", onclick: () => deleteHistory(it) }, icon("trash", 14), "Delete"));
  const metricVal = (v) => { const n = fnum(v); return n === null ? v : String(Number(n.toFixed(4))); };
  if (it.run) {
    return [
      h("div", { class: "card-title" }, `${r.model} · ${pipelineStr(r)}`),
      h("p", { class: "card-sub", style: { marginBottom: "14px" } }, fmtTs(r.timestamp)),
      dl([["Dataset", r.dataset], ["Images", r.n_images], ["Clusters", `${r.n_clusters || "?"} (${r.noise_pct || "0"}% noise)`],
        ["Device", r.device], ["Labeled", r.labeled], ["Reduction", `${r.reduction} (${paramsStr(r.reduction_params)})`],
        ["Clustering", `${r.clustering} (${paramsStr(r.clustering_params)})`], ["Seed", r.seed],
        ["Batch size", r.batch_size]]),
      h("h4", null, "Metrics"),
      dl([["ARI", metricVal(r.ARI)], ["NMI", metricVal(r.NMI)], ["Hungarian", metricVal(r.Hungarian)], ["Silhouette", metricVal(r.Silhouette)],
        ["Calinski-Harabasz", metricVal(r.Calinski_Harabasz)], ["Davies-Bouldin", metricVal(r.Davies_Bouldin)]]),
      actions];
  }
  const ms = [];
  for (const [k, label] of [["ARI", "ARI"], ["NMI", "NMI"], ["Hungarian", "Hungarian"], ["Silhouette", "Silhouette"], ["Calinski_Harabasz", "Calinski-Harabasz"], ["Davies_Bouldin", "Davies-Bouldin"]]) {
    const vals = it.runs.map((x) => fnum(x[k])).filter((x) => x !== null);
    if (!vals.length) continue;
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    ms.push([label, `${mean.toFixed(4)} ± ${std(vals).toFixed(4)}  (n=${vals.length})`]);
  }
  const struct = [];
  for (const [k, label, d] of [["n_clusters", "Clusters found", 1], ["noise_pct", "Noise %", 2]]) {
    const vals = it.runs.map((x) => fnum(x[k])).filter((x) => x !== null);
    if (!vals.length) continue;
    const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
    const mx = Math.max(...vals);
    struct.push([label, h("span", null, `${mean.toFixed(d)} ± ${std(vals).toFixed(d)}  (min ${Math.min(...vals)}, max ${mx})`,
      k === "noise_pct" && mx >= 10 ? h("span", { style: { color: "var(--warning)", display: "block", fontWeight: 600 } }, `max ${mx.toFixed(1)}%: ARI ignores noise points`) : null)]);
  }
  const seeds = it.runs.slice().sort((a, b) => String(a.seed).localeCompare(String(b.seed), undefined, { numeric: true }))
    .map((x) => [`seed ${x.seed}`, `${rowScore(x)[1]}${x.n_clusters ? `  (${x.n_clusters} clusters, ${x.noise_pct}% noise)` : ""}`]);
  return [
    h("div", { class: "card-title" }, `${r.model} · ${pipelineStr(r)}`),
    h("p", { class: "card-sub", style: { marginBottom: "14px" } }, `${r.dataset} · ${it.n} run(s)`),
    dl([["Reduction", `${r.reduction} (${paramsStr(r.reduction_params)})`], ["Clustering", `${r.clustering} (${paramsStr(r.clustering_params)})`], ["Device", r.device]]),
    h("h4", null, "Metrics (mean ± std)"), dl(ms),
    h("h4", null, "Cluster structure (mean ± std)"), dl(struct),
    h("h4", null, "Runs by seed"), dl(seeds),
    actions];
}

function applySettings(row) {
  const f = S.form;
  if (S.sys.models.some((m) => m.key === row.model)) f.model = row.model;
  if (S.sys.devices.some((d) => d.value === row.device)) f.device = row.device;
  if (row.reduction in S.sys.reduction) f.reduction = row.reduction;
  if (row.clustering in S.sys.clustering) f.clustering = row.clustering;
  const seed = fnum(row.seed);
  if (seed !== null) f.seed = Math.round(seed);
  const merge = (store, js) => {
    let d = {};
    try { d = JSON.parse(js || "{}"); } catch (e) { d = {}; }
    for (const [k, v] of Object.entries(d)) if (k in store) store[k] = typeof store[k] === "number" ? Number(v) : String(v);
  };
  merge(f.rparams[f.reduction], row.reduction_params);
  merge(f.cparams[f.clustering], row.clustering_params);
  saveForm();
  renderSettings();
  toast(`Applied settings from run: ${row.model} + ${row.reduction} + ${row.clustering}. Press Run pipeline to reproduce.`);
}

async function deleteHistory(it) {
  const uids = it.run ? [it.run._uid] : it.runs.map((r) => r._uid);
  const ok = await confirmBox("Delete from history?", it.run ? "Remove this run from the history?" : `Delete all ${uids.length} run(s) of this configuration?`, "Delete", "danger");
  if (!ok) return;
  try {
    await api("/api/history/delete", { method: "POST", body: { uids } });
    S.hist.selectedKey = null;
    await loadHistory();
    renderHistory();
    toast(`Deleted ${uids.length} run${uids.length === 1 ? "" : "s"}.`);
  } catch (e) { showError("Delete failed", e); }
}

/* ======================================================================
   Tabs, theme, start-up
   ====================================================================== */
function switchTab(name) {
  S.tab = name;
  document.querySelectorAll(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
  for (const n of ["results", "verify", "history"]) $(`#view-${n}`).hidden = n !== name;
  if (name === "verify") renderVerify();
  if (name === "results") {
    // Charts drawn while their tab was hidden were sized to nothing.
    drawProjection();
    drawDistribution();
    for (const id of ["#plot-proj", "#plot-dist"]) { const d = $(id); if (d && d.data) Plotly.Plots.resize(d); }
  }
  hideHoverCard();
  $(".main").scrollTop = 0;
}
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));

function effectiveTheme() {
  const t = document.documentElement.dataset.theme;
  if (t) return t;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
function paintThemeButton() {
  const b = $("#theme-toggle");
  b.replaceChildren(icon(effectiveTheme() === "dark" ? "sun" : "moon", 17));
}
$("#theme-toggle").addEventListener("click", () => {
  const next = effectiveTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("bc-theme", next); } catch (e) { /* storage off */ }
  paintThemeButton();
  if (S.result) { drawProjection(); drawDistribution(); }
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { paintThemeButton(); if (S.result) { drawProjection(); drawDistribution(); } });

async function init() {
  paintThemeButton();
  try {
    S.sys = await api("/api/system");
  } catch (e) {
    document.body.replaceChildren(h("div", { class: "empty", style: { margin: "40px" } },
      h("div", null, h("h2", null, "Cannot reach the Bio Cluster server"), h("p", null, e.message))));
    return;
  }
  loadForm();
  const pill = $("#device-pill");
  pill.replaceChildren(icon("cpu", 13), S.sys.gpu || "CPU only");
  renderSettings();
  await Promise.all([loadResult(), loadHistory()]);
  if (S.result) await loadAnnotation(true);    // before the first draw, so it draws once
  else renderVerify();
  renderResults();
  renderHistory();
  S.job = S.sys.job;
  renderJob();
  if (S.job && S.job.status === "running") pollJob();
}
init();
