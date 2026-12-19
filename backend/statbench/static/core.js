// Shared pieces: DOM helpers, the project (owned by the browser), server calls, dialogs.
import { L } from "./i18n.js";

export const $ = (id) => document.getElementById(id);

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else if (k === "checked") el.checked = !!v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat(3)) {
    if (kid === null || kid === undefined || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

/** replaceChildren that skips null / false, so `cond && node` can be used inline. */
export function put(el, ...kids) {
  el.replaceChildren(...kids.flat(3).filter((k) => k !== null && k !== undefined && k !== false));
  return el;
}

// ---------------------------------------------------------------- project
const LS_KEY = "statbench.project.v1";
export const S = {
  project: null,
  sel: null, // {kind: 'table'|'info'|'analysis'|'graph', id}
  meta: { models: [], palettes: { okabe: ["#0072B2"] }, markers: ["o"], fonts: [], version: "" },
  history: [], // previously viewed sheets, for the "go back" button
  render: () => {},
};

export function newProject() {
  return { format: 2, name: L("無題のプロジェクト", "Untitled project"), seq: 1, tables: [], infos: [], analyses: [], graphs: [], layouts: [] };
}
export const uid = (p) => `${p}${S.project.seq++}`;
export const tableOf = (id) => S.project.tables.find((t) => t.id === id);
export const analysisOf = (id) => S.project.analyses.find((a) => a.id === id);
export const graphOf = (id) => S.project.graphs.find((g) => g.id === id);
export const layoutOfId = (id) => (S.project.layouts || []).find((l) => l.id === id);
export const infoOf = (id) => S.project.infos.find((g) => g.id === id);
export const SECTIONS = [
  ["table", "tables", L("データ表", "Data Tables")],
  ["info", "infos", L("情報", "Info")],
  ["analysis", "analyses", L("結果", "Results")],
  ["graph", "graphs", L("グラフ", "Graphs")],
  ["layout", "layouts", L("レイアウト", "Layouts")],
];
export function sheetOf(sel) {
  if (!sel) return null;
  return { table: tableOf, info: infoOf, analysis: analysisOf, graph: graphOf, layout: layoutOfId }[sel.kind]?.(sel.id) || null;
}
/** All sheets in navigator order, as {kind, id}. */
export function allSheets() {
  const p = S.project;
  return [...p.tables.map((x) => ({ kind: "table", id: x.id })), ...p.infos.map((x) => ({ kind: "info", id: x.id })),
    ...p.analyses.map((x) => ({ kind: "analysis", id: x.id })), ...p.graphs.map((x) => ({ kind: "graph", id: x.id })),
    ...(p.layouts || []).map((x) => ({ kind: "layout", id: x.id }))];
}
/** The sheets linked to this one: its data table and everything made from that table. */
export function familyOf(sel) {
  const s = sheetOf(sel);
  if (!s) return new Set();
  const tid = sel.kind === "table" ? s.id : s.tableId;
  const out = new Set();
  if (!tid) return out;
  out.add(tid);
  S.project.analyses.filter((a) => a.tableId === tid).forEach((a) => out.add(a.id));
  S.project.graphs.filter((g) => g.tableId === tid).forEach((g) => out.add(g.id));
  S.project.infos.filter((i) => i.tableId === tid).forEach((i) => out.add(i.id));
  return out;
}

let saveTimer = null;
export function touch() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    try { localStorage.setItem(LS_KEY, JSON.stringify(S.project)); } catch (e) { /* storage unavailable */ }
  }, 400);
}
export function loadSaved() {
  try { return JSON.parse(localStorage.getItem(LS_KEY)); } catch (e) { return null; }
}
export function status(msg) { const el = $("status"); if (el) el.textContent = msg || ""; }
export function select(kind, id) {
  if (S.sel && (S.sel.kind !== kind || S.sel.id !== id)) S.history.push(S.sel);
  S.sel = { kind, id };
  S.render();
}

// ---------------------------------------------------------------- tables
export const letter = (i) => { let s = ""; i += 1; while (i > 0) { s = String.fromCharCode(65 + ((i - 1) % 26)) + s; i = Math.floor((i - 1) / 26); } return s; };
export function normalize(t) {
  // keep the grid rectangular and leave empty rows at the bottom to type into
  const rows = Math.max(14, lastUsedRow(t) + 3);
  while (t.values.length < rows) t.values.push([]);
  while (t.rowLabels.length < t.values.length) t.rowLabels.push("");
  if (t.xFormat === "err") { t.xErr = t.xErr || []; while (t.xErr.length < t.values.length) t.xErr.push(""); }
  for (const row of t.values) {
    while (row.length < t.groups.length) row.push([]);
    row.length = t.groups.length;
    for (let j = 0; j < row.length; j++) {
      const c = row[j] || [];
      while (c.length < t.nrep) c.push("");
      c.length = t.nrep;
      row[j] = c;
    }
  }
}
export function lastUsedRow(t) {
  for (let r = t.values.length - 1; r >= 0; r--) {
    const hasVal = (t.values[r] || []).some((c) => (c || []).some((v) => v !== "" && v != null));
    if (hasVal || (t.rowLabels[r] ?? "") !== "") return r + 1;
  }
  return 0;
}
/** Names used for the data sets: the column title, or "Group A" when it is blank. */
export function groupNames(t) {
  const seen = {};
  return (t.groups || []).map((g, i) => {
    let name = (g || "").trim() || L(`群 ${letter(i)}`, `Group ${letter(i)}`);
    seen[name] = (seen[name] || 0) + 1;
    if (seen[name] > 1) name = `${name} (${letter(i)})`;
    return name;
  });
}
/** What the server gets: only the used rows; optionally only some data sets (by index). */
export function payload(t, datasets) {
  const n = lastUsedRow(t);
  const names = groupNames(t);
  const used = usedDatasets(t);
  const keep = datasets && datasets.length ? datasets.filter((i) => used.includes(i)) : used;
  const out = {
    type: t.type, nrep: t.nrep, groups: keep.map((i) => names[i]), rowLabels: t.rowLabels.slice(0, n),
    values: t.values.slice(0, n).map((row) => keep.map((i) => row[i])),
  };
  // data entry formats: X as numbers with errors / dates / elapsed times, Y as mean and error
  for (const k of ["xFormat", "yFormat", "xUnit", "xOrigin"]) if (t[k]) out[k] = t[k];
  if (t.xFormat === "err") out.xErr = (t.xErr || []).slice(0, n);
  return out;
}
/** Indices of the data sets (columns) that hold at least one value. */
export function usedDatasets(t) {
  const out = [];
  (t.groups || []).forEach((_, j) => { if ((t.values || []).some((row) => (row[j] || []).some((v) => v !== "" && v != null))) out.push(j); });
  return out;
}
/** Keep one empty data set at the right end to type into (as a spreadsheet does). */
export function ensureSpare(t) {
  const used = usedDatasets(t);
  const last = t.groups.length - 1;
  const min = t.type === "column" ? 3 : 2;
  while (t.groups.length < min || used.includes(t.groups.length - 1) || (t.groups[t.groups.length - 1] || "").trim() !== "") t.groups.push("");
  // drop surplus empty, untitled data sets at the end (keep one spare)
  while (t.groups.length > min && !used.includes(t.groups.length - 1) && !used.includes(t.groups.length - 2)
    && (t.groups[t.groups.length - 1] || "").trim() === "" && (t.groups[t.groups.length - 2] || "").trim() === "") {
    t.groups.pop();
    t.values.forEach((row) => { row.length = Math.min(row.length, t.groups.length); });
  }
  if (t.groups.length - 1 !== last) normalize(t);
}
export function edited(t) { t.rev = (t.rev || 0) + 1; touch(); }
/** A value that is typed in but excluded from analyses and graphs ends with "*", as in "43*". */
export const isExcluded = (s) => /\*\s*$/.test(String(s ?? ""));
export const isNum = (s) => {
  const v = String(s ?? "").trim().replace(/\*\s*$/, "").replace(/,/g, "");
  return v === "" || isFinite(Number(v));
};

// ---------------------------------------------------------------- server
const DOWN = () => L("TycheStat のサーバに接続できません。アプリが終了している場合は、アイコンからもう一度起動してください(作業内容はブラウザに保存されています)。",
  "Cannot reach the TycheStat server. If the app has stopped, start it again from its icon (your work is kept in the browser).");
export async function api(path, body) {
  let res;
  try {
    res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) {
    status(DOWN());
    throw new Error(DOWN());
  }
  if (!res.ok) {
    let msg = L(`サーバエラー (${res.status})`, `Server error (${res.status})`);
    try { msg = (await res.json()).error || msg; } catch (e) { /* not JSON */ }
    throw new Error(msg);
  }
  return res;
}
export function download(blob, name) {
  const a = h("a", { href: URL.createObjectURL(blob), download: name });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}
export const safeName = (s) => (s || "tychestat").replace(/[\\/:*?"<>|]+/g, "_");

// ---------------------------------------------------------------- form pieces
export function field(label, control, row) {
  return h("div", { class: `field${row ? " row" : ""}` }, row ? [control, h("label", {}, label)] : [h("label", {}, label), control]);
}
export function selectEl(value, options, onchange, attrs) {
  const el = h("select", { ...(attrs || {}), onchange: (e) => onchange(e.target.value) },
    ...options.map(([v, l, disabled]) => h("option", { value: v, disabled: !!disabled }, l)));
  el.value = value ?? "";
  return el;
}
let radioSeq = 0;
/** A group of radio buttons; options are [value, label, disabled?, hint?]. */
export function radios(value, options, onchange) {
  const name = `r${radioSeq++}`;
  return h("div", { class: "radios" }, ...options.map(([v, label, disabled, hint]) => h("label", { class: disabled ? "off" : null, title: hint || null },
    h("input", { type: "radio", name, checked: String(v) === String(value), disabled: !!disabled, onchange: () => onchange(v) }), h("span", {}, label))));
}
export function check(label, checked, onchange, attrs) {
  return h("label", { class: "check" }, h("input", { type: "checkbox", checked, ...(attrs || {}), onchange: (e) => onchange(e.target.checked) }), h("span", {}, label));
}
export function group(title, ...kids) {
  return h("fieldset", { class: "group" }, h("legend", {}, title), ...kids);
}
/** A tab strip over panes; `build(key)` returns the content of a tab. */
export function tabs(items, active, build, onswitch) {
  const pane = h("div", { class: "tabpane" });
  const strip = h("div", { class: "tabstrip" });
  const show = (key) => {
    put(strip, ...items.map(([k, label]) => h("button", { class: k === key ? "on" : null, onclick: () => { if (onswitch) onswitch(k); show(k); } }, label)));
    put(pane, build(key));
  };
  show(active || items[0][0]);
  return h("div", { class: "tabs" }, strip, pane);
}

// ---------------------------------------------------------------- dialogs and menus
/** A modal dialog. `buttons`: [{label, primary, keep, onclick}]; a button closes the dialog unless keep is set
 *  or its onclick returns false. Returns {close, el, body}. */
export function dialog({ title, body, buttons, width, onclose }) {
  const el = h("dialog", { class: "dlg" });
  const close = () => { el.close(); };
  el.addEventListener("close", () => { el.remove(); if (onclose) onclose(); });
  const bar = h("div", { class: "dlg-buttons" }, ...(buttons || [{ label: L("閉じる", "Close") }]).map((b) =>
    h("button", { class: b.primary ? "primary" : null, disabled: !!b.disabled, onclick: async () => { const r = b.onclick ? await b.onclick() : undefined; if (!b.keep && r !== false) close(); } }, b.label)));
  const bodyEl = h("div", { class: "dlg-body" }, body);
  if (width) el.style.width = `min(${width}px, 94vw)`;
  el.append(h("div", { class: "dlg-title" }, title), bodyEl, bar);
  document.body.append(el);
  el.showModal();
  return { close, el, body: bodyEl };
}
/** A small drop-down / context menu at a screen position. items: [label, fn, disabled?] or null for a separator. */
export function menu(x, y, items) {
  document.querySelectorAll(".menu-pop").forEach((m) => m.remove());
  const el = h("div", { class: "menu-pop" }, ...items.map((it) => (it === null ? h("hr") :
    h("button", { disabled: !!it[2], onclick: () => { el.remove(); it[1](); } }, it[0]))));
  document.body.append(el);
  const r = el.getBoundingClientRect();
  el.style.left = `${Math.max(4, Math.min(x, window.innerWidth - r.width - 6))}px`;
  el.style.top = `${Math.max(4, Math.min(y, window.innerHeight - r.height - 6))}px`;
  setTimeout(() => {
    const off = (e) => { if (!el.contains(e.target)) { el.remove(); document.removeEventListener("mousedown", off, true); } };
    document.addEventListener("mousedown", off, true);
  });
  return el;
}
export function menuUnder(button, items) {
  const r = button.getBoundingClientRect();
  return menu(r.left, r.bottom + 2, items);
}

// Tell the server this page is open (a server started in the background stops when no page is).
let pingFailed = false;
setInterval(async () => {
  try {
    await fetch("/api/ping", { cache: "no-store" });
    if (pingFailed) { pingFailed = false; status(""); }
  } catch (e) {
    pingFailed = true;
    status(DOWN());
  }
}, 30000);
