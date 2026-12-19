// Layouts: pages with graphs arranged in a grid.
// A layout holds references to graphs, so it changes when they (or their data) change.
import { L } from "./i18n.js";
import { h, put, S, uid, graphOf, touch, status, select, api, download, safeName, dialog, field, selectEl, radios, check, group } from "./core.js";
import { graphBody } from "./graph.js";

export const layoutOf = (id) => (S.project.layouts || []).find((l) => l.id === id);

const ARRANGEMENTS = [[1, 1], [1, 2], [2, 1], [2, 2], [1, 3], [3, 1], [2, 3], [3, 2], [3, 3], [4, 2], [2, 4], [4, 3]];
const PAPERS = [["A4", "A4"], ["Letter", "Letter"]];

function defaultPage() {
  return { paper: "A4", orientation: "portrait", rows: 2, cols: 2, title: "", labels: "upper", labelSize: 14, fit: "keep", marginMm: 12, gapMm: 6, dpi: 300 };
}

/** The New Layout dialog: page, arrangement of the places, and whether to fill them with graphs. */
export function newLayoutDialog() {
  const st = { ...defaultPage(), fill: S.project.graphs.length > 0, from: S.project.graphs[0]?.id || "" };
  const body = h("div");
  const draw = () => put(body,
    group(L("ページ", "Page"),
      field(L("用紙:", "Paper:"), selectEl(st.paper, PAPERS, (v) => { st.paper = v; })),
      radios(st.orientation, [["portrait", L("縦", "Portrait")], ["landscape", L("横", "Landscape")]], (v) => { st.orientation = v; })),
    group(L("グラフの配置", "Arrangement of graphs"),
      h("div", { class: "arrangements" }, ...ARRANGEMENTS.map(([r, c]) => h("button", { class: `arr${st.rows === r && st.cols === c ? " on" : ""}`, title: `${r} x ${c}`,
        onclick: () => { st.rows = r; st.cols = c; draw(); } },
      h("span", { class: "mini", style: `grid-template-columns:repeat(${c},1fr)` }, ...Array.from({ length: r * c }, () => h("i")))))),
      h("p", { class: "hint" }, L(`${st.rows} 行 × ${st.cols} 列`, `${st.rows} row(s) x ${st.cols} column(s)`))),
    group(L("始め方", "Start with"),
      radios(st.fill ? "fill" : "empty", [["empty", L("空の枠で始める", "Empty placeholders")],
        ["fill", L("このグラフから順にグラフを置く", "Fill the placeholders with graphs, starting with"), !S.project.graphs.length]], (v) => { st.fill = v === "fill"; draw(); }),
      st.fill && selectEl(st.from, S.project.graphs.map((g) => [g.id, g.name]), (v) => { st.from = v; })));
  draw();
  dialog({
    title: L("新しいレイアウト", "Create New Layout"), width: 520, body,
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: "OK", primary: true, onclick: () => {
      const n = (S.project.layouts || []).length + 1;
      const slots = Array.from({ length: st.rows * st.cols }, () => null);
      if (st.fill) {
        const start = Math.max(0, S.project.graphs.findIndex((g) => g.id === st.from));
        S.project.graphs.slice(start, start + slots.length).forEach((g, i) => { slots[i] = g.id; });
      }
      const { fill, from, ...page } = st;
      const lay = { id: uid("l"), name: L(`レイアウト ${n}`, `Layout ${n}`), page, slots };
      S.project.layouts = S.project.layouts || [];
      S.project.layouts.push(lay);
      touch();
      select("layout", lay.id);
    } }],
  });
}

async function layoutBody(lay, format, preview) {
  const items = [];
  for (const id of lay.slots) {
    const g = id && graphOf(id);
    items.push(g ? await graphBody(g, "svg") : null);
  }
  return { page: lay.page, items: items.map((it) => (it ? { table: it.table, spec: it.spec } : null)), format, preview };
}

export async function exportLayout(lay, format) {
  try {
    const res = await api("/api/layout", await layoutBody(lay, format, false));
    download(await res.blob(), `${safeName(lay.name)}.${format}`);
  } catch (err) { status(err.message); }
}

function placeGraphDialog(lay, index, redraw) {
  let choice = lay.slots[index] || "";
  dialog({
    title: L("レイアウトにグラフを置く", "Place Graph in Layout"), width: 440,
    body: h("div", {}, field(L("グラフ:", "Graph:"), selectEl(choice, [["", L("(空き)", "(empty)")], ...S.project.graphs.map((g) => [g.id, g.name])], (v) => { choice = v; }))),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: "OK", primary: true, onclick: () => { lay.slots[index] = choice || null; touch(); redraw(); } }],
  });
}

/** Keep the list of places in step with rows x cols (graphs beyond the grid are dropped from the end). */
function resize(lay) {
  const n = lay.page.rows * lay.page.cols;
  while (lay.slots.length < n) lay.slots.push(null);
  lay.slots.length = n;
}

export function renderLayout(main, lay) {
  resize(lay);
  const p = lay.page;
  const img = h("img", { alt: L("レイアウト", "Layout"), draggable: "false" });
  const errBox = h("div");
  let boxes = [], seq = 0, timer = null;
  const draw = async () => {
    const my = ++seq;
    try {
      const res = await api("/api/layout", await layoutBody(lay, "svg", true));
      const blob = await res.blob();
      if (my !== seq) return;
      boxes = JSON.parse(res.headers.get("X-Slot-Boxes") || "[]");
      if (img.src) URL.revokeObjectURL(img.src);
      img.src = URL.createObjectURL(blob);
      img.style.display = "";
      put(errBox);
    } catch (err) { if (my === seq) { img.style.display = "none"; put(errBox, h("div", { class: "error" }, err.message)); } }
  };
  const changed = () => { touch(); clearTimeout(timer); timer = setTimeout(draw, 250); };
  const redrawAll = () => renderLayout(main, lay);
  img.addEventListener("load", () => {
    // fit the page beside the settings (and, for portrait pages, mostly within the window height)
    const wrap = img.closest(".page-wrap");
    const avail = Math.max(280, (wrap ? wrap.clientWidth : 800) - 8);
    const byHeight = (window.innerHeight - 150) * (img.naturalWidth / img.naturalHeight);
    img.style.width = `${Math.round(Math.min(avail, Math.max(byHeight, avail * 0.6)) * (S.zoom || 1))}px`;
  });
  const slotAt = (e) => {
    const r = img.getBoundingClientRect();
    const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    return boxes.findIndex(([l, t, rr, b]) => fx >= l && fx <= rr && fy >= t && fy <= b);
  };
  img.addEventListener("dblclick", (e) => {
    const i = slotAt(e);
    if (i < 0) return;
    const g = lay.slots[i] && graphOf(lay.slots[i]);
    if (g && !e.shiftKey) select("graph", g.id); // double-click a placed graph to go to it
    else placeGraphDialog(lay, i, redrawAll);
  });
  img.addEventListener("dragover", (e) => { if ([...e.dataTransfer.types].includes("text/x-tychestat-graph")) e.preventDefault(); });
  img.addEventListener("drop", (e) => {
    const id = e.dataTransfer.getData("text/x-tychestat-graph");
    const i = slotAt(e);
    if (!id || i < 0) return;
    e.preventDefault();
    lay.slots[i] = id; touch(); redrawAll();
  });
  const letter = (i) => {
    let n = 0;
    for (let k = 0; k < i; k++) if (lay.slots[k] && graphOf(lay.slots[k])) n++;
    const s = String.fromCharCode(65 + (n % 26));
    return p.labels === "lower" ? s.toLowerCase() : s;
  };
  const num = (k, ph, v) => h("input", { type: "text", inputmode: "decimal", value: p[k] ?? "", placeholder: ph, oninput: (e) => { const x = Number(e.target.value); if (e.target.value.trim() === "" ) delete p[k]; else if (isFinite(x)) p[k] = v ? v(x) : x; changed(); } });
  const form = h("div", { class: "panel form wide layout-form" },
    h("h3", {}, L("レイアウトの設定", "Format Layout")),
    group(L("ページ", "Page"),
      h("div", { class: "pair" }, selectEl(p.paper, PAPERS, (v) => { p.paper = v; changed(); }),
        selectEl(p.orientation, [["portrait", L("縦", "Portrait")], ["landscape", L("横", "Landscape")]], (v) => { p.orientation = v; changed(); })),
      field(L("ページのタイトル:", "Page title:"), h("input", { type: "text", value: p.title || "", oninput: (e) => { p.title = e.target.value; changed(); } })),
      field(L("余白 / パネルの間隔 (mm):", "Margin / Space between graphs (mm):"), h("div", { class: "pair" }, num("marginMm", "12"), num("gapMm", "6")))),
    group(L("グラフの配置", "Arrangement of graphs"),
      field(L("行 × 列:", "Rows x columns:"), h("div", { class: "pair" },
        selectEl(String(p.rows), [1, 2, 3, 4, 5, 6].map((n) => [String(n), String(n)]), (v) => { p.rows = Number(v); resize(lay); touch(); redrawAll(); }),
        selectEl(String(p.cols), [1, 2, 3, 4, 5, 6].map((n) => [String(n), String(n)]), (v) => { p.cols = Number(v); resize(lay); touch(); redrawAll(); }))),
      radios(p.fit || "keep", [["keep", L("各グラフの大きさのまま置く", "Keep each graph's own size")], ["fill", L("枠いっぱいに広げる", "Stretch graphs to fill their places")]], (v) => { p.fit = v; changed(); }),
      h("div", { class: "slots" }, ...lay.slots.map((id, i) => h("div", { class: "slot" },
        h("b", {}, `${Math.floor(i / p.cols) + 1}-${(i % p.cols) + 1}`),
        selectEl(id && graphOf(id) ? id : "", [["", L("(空き)", "(empty)")], ...S.project.graphs.map((g) => [g.id, g.name])], (v) => { lay.slots[i] = v || null; touch(); redrawAll(); }),
        h("span", { class: "hint" }, id && graphOf(id) && p.labels !== "none" ? letter(i) : ""))))),
    group(L("パネルの記号", "Panel labels"),
      radios(p.labels || "upper", [["upper", "A, B, C …"], ["lower", "a, b, c …"], ["none", L("付けない", "None")]], (v) => { p.labels = v; touch(); redrawAll(); }),
      field(L("文字の大きさ (pt):", "Size (pt):"), num("labelSize", "14"))),
    group(L("書き出し", "Export"), field(L("PNG の解像度 (dpi):", "PNG resolution (dpi):"), num("dpi", "300"))),
    h("p", { class: "hint" }, L("ページ上の枠をダブルクリックするとグラフを置けます(置いたグラフはそのグラフへ移動。Shift を押しながらで入れ替え)。ナビゲータのグラフを枠へドラッグしても置けます。",
      "Double-click a place on the page to put a graph there (on a placed graph: go to it; with Shift: replace it). Graphs can also be dragged from the Navigator onto a place.")));
  put(main, h("div", { class: "sheet-layout" },
    h("div", { class: "toolbar" }, h("span", { class: "spacer" }),
      h("button", { onclick: () => exportLayout(lay, "pdf") }, "PDF"), h("button", { onclick: () => exportLayout(lay, "svg") }, "SVG"), h("button", { onclick: () => exportLayout(lay, "png") }, "PNG")),
    h("div", { class: "cols" }, form, h("div", { class: "page-wrap" }, errBox, h("div", { class: "page" }, img)))));
  draw();
}
