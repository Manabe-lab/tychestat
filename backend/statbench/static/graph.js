// Graphs: the sheet, Change Graph Type, Format Graph, Format Axes, pairwise comparison lines.
// A data table gets a graph automatically, its kind is chosen on the first
// visit, and double-clicking the graph (or an axis) opens the format dialogs.
import { L } from "./i18n.js";
import {
  h, put, S, uid, tableOf, analysisOf, touch, status, select, payload, groupNames, usedDatasets, letter, api, download, safeName,
  dialog, field, selectEl, radios, check, group, tabs,
} from "./core.js";
import { runAnalysis } from "./analyze.js";
import { TYPE_NAME, refreshDerived } from "./table.js";

const STYLE_KEY = "statbench.graphStyle.v1";
// keys that describe one particular graph rather than a reusable look
const NOT_STYLE = new Set(["title", "xLabel", "yLabel", "yMin", "yMax", "xMin", "xMax", "yStep", "xStep", "hLines", "groupStyle", "style", "error", "showPoints", "connect", "pairLines", "yLog", "xLog", "comparisons", "curves"]);

function baseSpec(t) {
  const spec = { error: "sd", showPoints: t.type !== "xy", palette: "okabe", bracketLabel: "stars", hideNs: false, legend: true };
  if (t.type === "column") spec.style = "scatter";
  if (t.type === "xy") { spec.error = "sem"; spec.connect = false; }
  if (t.type === "contingency") { spec.error = "none"; spec.showPoints = false; }
  try { Object.assign(spec, JSON.parse(localStorage.getItem(STYLE_KEY)) || {}); } catch (e) { /* no saved style */ }
  return spec;
}
/** The graph every new data table gets; its kind is chosen on the first visit. */
export function autoGraph(t) {
  const g = { id: uid("g"), name: t.name, tableId: t.id, analysisId: null, spec: baseSpec(t), typeChosen: false };
  S.project.graphs.push(g);
  return g;
}

// ---------------------------------------------------------------- kinds of graph
const TYPES = {
  column: [
    { tab: L("個々の値", "Individual values"), items: [
      ["scatter", L("散布図", "Scatter plot"), { style: "scatter", showPoints: true, pairLines: false }],
      ["scatterbar", L("棒つきの散布図", "Scatter plot with bar"), { style: "bar", showPoints: true, pairLines: false }],
      ["beforeafter", L("前後の比較(同じ行を線で結ぶ)", "Before-after"), { style: "scatter", showPoints: true, pairLines: true }]] },
    { tab: L("箱ひげとバイオリン", "Box and violin"), items: [
      ["box", L("箱ひげ図", "Box and whiskers"), { style: "box", showPoints: false, pairLines: false }],
      ["violin", L("バイオリン図", "Violin plot"), { style: "violin", showPoints: false, pairLines: false }]] },
    { tab: L("平均/中央値と誤差", "Mean/median & error"), items: [
      ["bar", L("棒グラフ", "Column bar graph"), { style: "bar", showPoints: false, pairLines: false }],
      ["meanerr", L("平均と誤差範囲", "Column mean with error bars"), { style: "scatter", showPoints: false, pairLines: false }]] },
  ],
  xy: [{ tab: null, items: [
    ["points", L("点のみ", "Points only"), { connect: false, showPoints: false, errorIfNone: "sem" }],
    ["pointsline", L("点と結ぶ線", "Points & connecting line"), { connect: true, showPoints: false, errorIfNone: "sem" }],
    ["replicates", L("個々の反復値", "Individual replicates"), { connect: false, showPoints: true, error: "none" }]] }],
  grouped: [
    { tab: L("個々の値", "Individual values"), items: [
      ["scatterbar", L("棒つきの散布図(横に並べる)", "Interleaved scatter with bars"), { style: "", showPoints: true }]] },
    { tab: L("要約データ", "Summary data"), items: [
      ["bar", L("棒グラフ(横に並べる)", "Interleaved bars"), { style: "", showPoints: false }],
      ["line", L("折れ線(行ごとの平均)", "Line graph of row means"), { style: "line", showPoints: false }],
      ["stacked", L("積み上げ棒", "Stacked bars"), { style: "stacked", showPoints: false }]] },
  ],
  contingency: [{ tab: null, items: [["bars", L("棒グラフ(横に並べる)", "Interleaved bars"), { style: "", showPoints: false, error: "none" }]] }],
  survival: [{ tab: null, items: [
    ["ticks", L("階段状(打ち切りに目盛り)", "Staircase with ticks"), { censorTicks: true, survError: "" }],
    ["ci", L("階段状と 95% 信頼区間", "Staircase with 95% CI"), { censorTicks: true, survError: "ci" }],
    ["plain", L("階段状(目盛りなし)", "Staircase"), { censorTicks: false, survError: "" }]] }],
  parts: [{ tab: null, items: [["pie", L("円グラフ", "Pie chart"), { donut: false }], ["donut", L("ドーナツグラフ", "Donut chart"), { donut: true }]] }],
  nested: [{ tab: null, items: [["scatter", L("副列ごとの散布図と平均", "Scatter plot by subcolumn, with means"), { style: "", showPoints: true }],
    // SuperPlot (Lord et al. 2020): values coloured by biological replicate (subcolumn), replicate means, mean and error of those means
    ["superplot", L("SuperPlot(反復ごとに色分け、反復の平均、その平均と誤差)", "SuperPlot (colored by replicate, replicate means, their mean and error)"), { style: "superplot", showPoints: true }]] }],
  multiple: [{ tab: null, items: [ // graphs of Multiple-variables tables (variables chosen in Format Graph)
    ["mvscatter", L("散布図(カテゴリ別)/ バブルプロット", "Scatter plot by category / bubble plot"), { style: "scatter", showPoints: true }],
    ["mvbar", L("棒グラフ(カテゴリ別)", "Bar graph by category"), { style: "bar", showPoints: true }],
    ["mvbox", L("箱ひげ図(カテゴリ別)", "Box and whiskers by category"), { style: "box", showPoints: false }],
    ["mvviolin", L("バイオリン図(カテゴリ別)", "Violin plot by category"), { style: "violin", showPoints: false }]] }],
};
const SUMMARY_PLOTS = new Set(["column", "xy", "grouped"]); // graph kinds whose "Plot" choice (mean with SD ...) applies
const PLOTS = [["sd", L("平均と SD", "Mean with SD")], ["sem", L("平均と SEM", "Mean with SEM")], ["ci95", L("平均と 95% CI", "Mean with 95% CI")],
  ["geo_sd", L("幾何平均と幾何 SD(対数軸向け)", "Geometric mean with geometric SD (for log axes)")], ["geo_ci", L("幾何平均と 95% CI(対数軸向け)", "Geometric mean with 95% CI (for log axes)")],
  ["median_iqr", L("中央値と四分位範囲", "Median with interquartile range")], ["none", L("平均のみ", "Mean")]];
function applyType(spec, apply) {
  const out = { ...spec };
  for (const [k, v] of Object.entries(apply)) {
    if (k === "errorIfNone") { if (out.error === "none") out.error = v; } else if (v === "") delete out[k]; else out[k] = v;
  }
  return out;
}
function currentType(t, spec) {
  for (const grp of TYPES[t.type]) {
    for (const [key, , apply] of grp.items) {
      const same = Object.entries(apply).every(([k, v]) => k === "errorIfNone" || (k === "error" ? spec.error === v : (spec[k] ?? (k === "style" ? "" : false)) === v));
      if (same && !(key !== "replicates" && t.type === "xy" && spec.error === "none")) return key;
    }
  }
  return TYPES[t.type][0].items[0][0];
}

// ---------------------------------------------------------------- drawing
/** The data a graph shows: its data table, or, for a graph of an analysis result (for example a
 * frequency distribution or an ROC curve), the table in the last result of that analysis. */
/** The graph of a result that a graph sheet shows (results with several graphs pick theirs by key). */
function resultGraph(res, g) {
  if (g.resultKey && res.graphs) return res.graphs.find((x) => x.key === g.resultKey) || null;
  return res.graph || null;
}
export function tableFor(g) {
  if (!g.fromResult) return tableOf(g.tableId);
  const a = analysisOf(g.analysisId);
  const r = a && a.result && resultGraph(a.result, g);
  if (!r) return { id: g.tableId, name: a ? a.name : "", type: "xy", groups: [], nrep: 1, rowLabels: [], values: [], xTitle: "" };
  return { ...r.table, id: g.tableId, name: a.name, xTitle: r.table.xTitle || "" };
}
export async function graphBody(g, format, specOverride) {
  if (g.fromResult) {
    const a = analysisOf(g.analysisId);
    if (!a) throw new Error(L("このグラフの元の解析が削除されています。", "The analysis of this graph was deleted."));
    await runAnalysis(a);
    const rg = a.result && resultGraph(a.result, g);
    if (!rg) throw new Error(a.error || L("解析の結果がありません。", "The analysis has no result."));
    const tr_ = rg.table;
    return { table: { ...tr_, values: tr_.values }, spec: { ...rg.spec, ...(specOverride || g.spec) }, format };
  }
  const t = tableFor(g);
  if (t && t.derived) await refreshDerived(t);
  const spec = { ...(specOverride || g.spec) };
  const a = g.analysisId && analysisOf(g.analysisId);
  if (a && !specOverride) {
    await runAnalysis(a);
    if (a.result) {
      spec.curves = a.result.curves || [];
      if (spec.showPairwise !== false) spec.comparisons = a.result.comparisons || [];
      if (spec.bracketLabel === "letters" && a.result.letters) spec.letters = a.result.letters; // compact letter display
      else delete spec.letters;
    }
  }
  if (t.type === "survival" && !spec.codes) { // the same death / censored codes as the table's survival analysis
    const sa = S.project.analyses.find((x) => x.tableId === t.id && x.entry === "survival");
    if (sa) spec.codes = { event_code: sa.options.event_code, censor_code: sa.options.censor_code };
  }
  return { table: payload(t), spec, format };
}
let redrawCurrent = null; // set by the graph sheet; dialogs call it for a live preview
export async function exportGraph(g, format) {
  try {
    const res = await api("/api/plot", await graphBody(g, format));
    download(await res.blob(), `${safeName(g.name)}.${format}`);
  } catch (err) { status(err.message); }
}
export function renderGraph(main, g) {
  const t = tableFor(g);
  const img = h("img", { alt: L("グラフ", "Graph"), draggable: "false" });
  const errBox = h("div");
  let box = null, seqNo = 0, timer = null;
  const draw = async () => {
    const my = ++seqNo;
    try {
      const res = await api("/api/plot", await graphBody(g, "svg"));
      const blob = await res.blob();
      if (my !== seqNo) return;
      box = (res.headers.get("X-Plot-Box") || "").split(",").map(Number);
      if (img.src) URL.revokeObjectURL(img.src);
      img.src = URL.createObjectURL(blob);
      img.style.display = "";
      put(errBox);
    } catch (err) { if (my === seqNo) { img.style.display = "none"; put(errBox, h("div", { class: "error" }, err.message)); } }
  };
  img.addEventListener("load", () => { img.style.width = ""; img.style.width = `${Math.round(img.naturalWidth * 1.6 * (S.zoom || 1))}px`; });
  redrawCurrent = () => { clearTimeout(timer); timer = setTimeout(draw, 200); };
  img.addEventListener("dblclick", (e) => {
    const r = img.getBoundingClientRect();
    const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
    if (!box || box.length !== 4 || t.type === "parts") return formatGraphDialog(g);
    const [l, top, right, bottom] = box;
    if (fx < l && fy <= bottom + 0.02) return formatAxesDialog(g, "y");
    if (fy > bottom && fx <= right + 0.02) return formatAxesDialog(g, "x");
    if (fy < top && fx >= l && fx <= right) return formatAxesDialog(g, "titles");
    return formatGraphDialog(g);
  });
  put(main, h("div", { class: "sheet-graph" }, errBox, h("div", { class: "page" }, img),
    h("div", { class: "hint" }, L("グラフをダブルクリックすると書式を変更できます(軸の上なら軸の書式、タイトルの位置なら文字の設定)。",
      "Double-click the graph to format it (on an axis for Format Axes, at the title for titles and fonts)."), ` — ${L("データ", "Data")}: ${t.name}`)));
  draw();
  if (!g.typeChosen) changeGraphTypeDialog(g, true);
}

// ---------------------------------------------------------------- Change Graph Type / New Graph
export function changeGraphTypeDialog(g, firstVisit) {
  const t = tableFor(g);
  const before = JSON.stringify(g.spec);
  const st = { key: currentType(t, g.spec), plot: g.spec.error || "sd" };
  const groups = TYPES[t.type];
  let tab = groups.findIndex((grp) => grp.items.some(([k]) => k === st.key));
  const strip = h("div", { class: "thumbs" }), caption = h("div", { class: "thumb-caption" }), preview = h("img", { class: "type-preview", alt: "" });
  const tabsEl = h("div", { class: "tabstrip" });
  const specFor = (apply) => { const s = applyType(SUMMARY_PLOTS.has(t.type) ? { ...g.spec, error: st.plot } : { ...g.spec }, apply); if (apply.error) s.error = apply.error; return s; };
  const thumb = async (el, apply) => {
    try {
      const res = await api("/api/plot", await graphBody(g, "svg", { ...specFor(apply), widthMm: 46, heightMm: 38, fontSize: 5.5, title: "", xLabel: "", yLabel: "", legend: false }));
      el.src = URL.createObjectURL(await res.blob());
    } catch (e) { /* the preview below shows the error */ }
  };
  const draw = () => {
    put(tabsEl, ...groups.map((grp, i) => grp.tab && h("button", { class: i === tab ? "on" : null, onclick: () => { tab = i; st.key = groups[i].items[0][0]; draw(); } }, grp.tab)));
    put(strip, ...groups[tab].items.map(([key, label, apply]) => {
      const im = h("img", { alt: label });
      thumb(im, apply);
      return h("button", { class: `thumb${key === st.key ? " on" : ""}`, title: label, onclick: () => { st.key = key; draw(); } }, im);
    }));
    const item = groups.flatMap((grp) => grp.items).find(([k]) => k === st.key);
    put(caption, item[1]);
    api("/api/plot", { table: payload(t), spec: { ...specFor(item[2]), comparisons: [], curves: [] }, format: "svg" })
      .then((r) => r.blob()).then((b) => { preview.src = URL.createObjectURL(b); }).catch(() => {});
  };
  draw();
  dialog({
    title: L("グラフの種類を変更", "Change Graph Type"), width: 620,
    body: h("div", { class: "graphtype" },
      field(L("グラフのファミリー:", "Graph family:"), selectEl(t.type, [[t.type, TYPE_NAME[t.type]]], () => {}, { disabled: true })),
      tabsEl, strip, caption,
      SUMMARY_PLOTS.has(t.type) && field(L("プロット:", "Plot:"), selectEl(st.plot, PLOTS, (v) => { st.plot = v; draw(); })),
      h("div", { class: "fhead" }, L("プレビュー", "Preview")), h("div", { class: "preview-box" }, preview)),
    buttons: [{ label: L("キャンセル", "Cancel"), onclick: () => { g.spec = JSON.parse(before); if (firstVisit) { g.typeChosen = true; touch(); } } },
      { label: "OK", primary: true, onclick: () => {
        const item = groups.flatMap((grp) => grp.items).find(([k]) => k === st.key);
        g.spec = specFor(item[2]);
        g.typeChosen = true;
        touch();
        if (redrawCurrent) redrawCurrent();
      } }],
  });
}
export function newGraphDialog(t) {
  if (!t) return;
  const analyses = S.project.analyses.filter((a) => a.tableId === t.id);
  const st = { analysisId: analyses.length ? analyses[analyses.length - 1].id : "" };
  dialog({
    title: L("新しいグラフの作成", "Create New Graph"), width: 460,
    body: h("div", {}, group(L("プロットするデータセット", "Data sets to plot"),
      field(L("表:", "Table:"), selectEl(t.id, [[t.id, t.name]], () => {}, { disabled: true })),
      field(L("重ねる解析(回帰曲線・対比較):", "Analysis to show (fitted curves, comparisons):"), selectEl(st.analysisId, [["", L("なし", "None")], ...analyses.map((a) => [a.id, a.name])], (v) => { st.analysisId = v; }))),
      h("p", { class: "hint" }, L("グラフの種類は、次の画面で選びます。", "The kind of graph is chosen in the next dialog."))),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: "OK", primary: true, onclick: () => {
      const n = S.project.graphs.filter((x) => x.tableId === t.id).length;
      const g = autoGraph(t);
      g.suffix = n ? `(${n + 1})` : "";
      g.analysisId = st.analysisId || null;
      touch();
      select("graph", g.id);
    } }],
  });
}

// ---------------------------------------------------------------- format dialogs
/** Controls bound to the graph's spec; every change redraws the graph behind the dialog. */
function binder(g) {
  const s = g.spec;
  const changed = () => { touch(); if (redrawCurrent) redrawCurrent(); };
  const set = (k, v) => { if (v === "" || v === null || v === undefined) delete s[k]; else s[k] = v; changed(); };
  return {
    s, changed, set,
    num: (k, ph) => h("input", { type: "text", inputmode: "decimal", value: s[k] ?? "", placeholder: ph ?? L("自動", "Auto"), title: L(`空欄 = ${ph ?? "自動"}`, `Blank = ${ph ?? "Auto"}`),
      oninput: (e) => { const v = e.target.value.trim(); e.target.classList.toggle("bad", v !== "" && !isFinite(Number(v))); set(k, v); } }),
    text: (k, ph) => h("input", { type: "text", value: s[k] ?? "", placeholder: ph || "", oninput: (e) => set(k, e.target.value) }),
    sel: (k, options) => selectEl(s[k] ?? options[0][0], options, (v) => set(k, v)),
    chk: (k, label, dflt) => check(label, s[k] ?? !!dflt, (v) => { s[k] = v; changed(); }),
  };
}
function formatShell(g, title, tabList, active, extraButtons) {
  const before = JSON.stringify(g.spec), beforeAnalysis = g.analysisId;
  const d = dialog({
    title, width: 520,
    body: tabs(tabList.map(([k, label]) => [k, label]), active || tabList[0][0], (k) => h("div", { class: "params" }, tabList.find(([key]) => key === k)[2]())),
    buttons: [...(extraButtons || []),
      { label: L("キャンセル", "Cancel"), onclick: () => { g.spec = JSON.parse(before); g.analysisId = beforeAnalysis; touch(); if (redrawCurrent) redrawCurrent(); } },
      { label: "OK", primary: true }],
  });
  d.el.classList.add("dlg-side"); // keep the graph visible while formatting
  return d;
}
const MARKER_LABEL = { o: L("● 丸", "● Circle"), s: L("■ 四角", "■ Square"), "^": L("▲ 三角", "▲ Triangle"), D: L("◆ ひし形", "◆ Diamond"), v: L("▼ 逆三角", "▼ Down triangle"), P: L("✚ 十字", "✚ Plus"), X: L("✖ バツ", "✖ Cross"), "*": L("★ 星", "★ Star") };
const LINES = [["", L("実線", "Solid")], ["--", L("破線", "Dashed")], [":", L("点線", "Dotted")], ["-.", L("一点鎖線", "Dash-dot")]];

export function formatGraphDialog(g, active) {
  const t = tableFor(g);
  const b = binder(g);
  const s = g.spec;
  const xy = t.type === "xy", col = t.type === "column", grp = t.type === "grouped" || t.type === "contingency";
  const surv = t.type === "survival", pie = t.type === "parts";
  const nestedT = t.type === "nested", curvesT = t.type === "survcurves"; // nested tables (SuperPlot option); step curves of a result (cumulative incidence, Cox)
  const names = groupNames(t), used = usedDatasets(t);
  s.groupStyle = s.groupStyle || {};
  const gs = (name) => (s.groupStyle[name] = s.groupStyle[name] || {});
  const setG = (name, k, v) => { if (v === "" || v === null || v === false) delete gs(name)[k]; else gs(name)[k] = v; b.changed(); };
  const fromAnalysis = g.fromResult && analysisOf(g.analysisId);
  const resultSpec = ((fromAnalysis && fromAnalysis.result && resultGraph(fromAnalysis.result, g)) || {}).spec || {};
  const hasArrows = (resultSpec.arrows || []).length > 0; // loading arrows of a PCA biplot
  let dataSet = "all";
  const appearance = () => {
    const boxEl = h("div");
    const draw = () => {
      const pal = S.meta.palettes[s.palette || "okabe"] || S.meta.palettes.okabe;
      const one = dataSet === "all" ? null : names[Number(dataSet)];
      const idx = one === null ? 0 : used.indexOf(Number(dataSet));
      const st = one === null ? {} : (s.groupStyle[one] || {});
      const color = one !== null && h("input", { type: "color", value: st.color || pal[idx % pal.length], oninput: (e) => setG(one, "color", e.target.value) });
      if (t.type === "multiple") { // bubble plots / graphs of Multiple-variables tables
        const vars = used.map((i) => [names[i], `${letter(i)}:${names[i]}`]);
        const none = [["", L("(なし)", "(none)")]];
        return put(boxEl,
          group(L("変数", "Variables"),
            field(L("X:", "X:"), b.sel("mvX", vars)), field(L("Y:", "Y:"), b.sel("mvY", vars)),
            field(L("色(数値の X のとき):", "Color (numeric X):"), b.sel("mvColor", [...none, ...vars])), field(L("点の大きさ(数値の X のとき):", "Symbol size (numeric X):"), b.sel("mvSize", [...none, ...vars])),
            h("p", { class: "hint" }, L("X が文字の列(カテゴリ)なら水準ごとの列のグラフ、数値ならバブルプロット(散布図)になります。", "A text (categorical) X gives a graph with one column per level; a numeric X gives a bubble (scatter) plot."))),
          group(L("カテゴリ別のグラフの形", "Shape (categorical X)"), field(L("形:", "Shape:"), b.sel("style", [["scatter", L("散布図", "Scatter plot")], ["bar", L("棒グラフ", "Bar graph")], ["box", L("箱ひげ図", "Box and whiskers")], ["violin", L("バイオリン図", "Violin plot")]]))),
          field(L("配色:", "Color scheme:"), h("div", { class: "pair" }, selectEl(s.palette || "okabe", SCHEMES.filter(([k]) => S.meta.palettes[k]), (v) => { setScheme(g, v); draw(); }), swatches(s.palette || "okabe"))),
          field(L("点の大きさ:", "Symbol size:"), b.num("markerSize", "6")), b.chk("hulls", L("色の群ごとに凸包で囲む", "Convex hulls around each color group"), false),
          b.chk("legend", L("凡例を表示", "Show legend"), true));
      }
      if (pie) {
        return put(boxEl,
          field(L("配色:", "Color scheme:"), h("div", { class: "pair" }, selectEl(s.palette || "okabe", SCHEMES.filter(([k]) => S.meta.palettes[k]), (v) => { setScheme(g, v); draw(); }), swatches(s.palette || "okabe"))),
          group(L("円グラフ", "Pie chart"),
            field(L("描くデータセット:", "Data set to plot:"), b.sel("pieColumn", used.map((i) => [names[i], `${letter(i)}:${names[i]}`]))),
            b.chk("donut", L("ドーナツ型にする", "Donut (hole in the middle)"), false),
            field(L("ラベル:", "Labels:"), b.sel("pieLabels", [["percent", L("百分率(名前は凡例)", "Percentages (names in the legend)")], ["names", L("名前", "Names")], ["both", L("名前と百分率", "Names and percentages")], ["none", L("なし(凡例のみ)", "None (legend only)")]])),
            field(L("百分率の小数の桁数:", "Decimals of the percentages:"), b.num("pieDecimals", "0")),
            field(L("扇の境界:", "Borders:"), b.sel("pieEdge", [["white", L("白", "White")], ["black", L("黒", "Black")]])),
            field(L("境界線の太さ (pt):", "Border thickness (pt):"), b.num("barEdge", "0.8"))),
          h("p", { class: "hint" }, L("扇の色は行(分類)の順に配色から取ります。", "Slices take the colors of the scheme in the order of the rows (categories).")));
      }
      if (surv) {
        return put(boxEl,
          dataSet === "all" && field(L("配色:", "Color scheme:"), h("div", { class: "pair" }, selectEl(s.palette || "okabe", SCHEMES.filter(([k]) => S.meta.palettes[k]), (v) => { setScheme(g, v); draw(); }), swatches(s.palette || "okabe"))),
          field(L("データセット:", "Data set:"), selectEl(dataSet, [["all", L("--すべてのデータセットを変更--", "--Change ALL data sets--")], ...used.map((i) => [String(i), `${t.name}:${letter(i)}:${names[i]}`])], (v) => { dataSet = v; draw(); })),
          group(L("生存曲線", "Survival curves"),
            field(L("表示:", "Show results as:"), b.sel("survScale", [["percent", L("百分率", "Percents")], ["fraction", L("割合", "Fractions")]])),
            field(L("誤差範囲:", "Error bars:"), b.sel("survError", [["", L("なし", "None")], ["ci", L("95% 信頼区間(帯)", "95% CI (band)")]])),
            b.chk("censorTicks", L("打ち切りを目盛りで表示", "Show censored subjects as ticks"), true),
            b.chk("riskTable", L("グラフの下に Number at risk(リスク集合の大きさ)の表を付ける", "Show Number at Risk table below the graph"), false),
            b.chk("riskCensored", L("表に打ち切りの累積数も入れる", "Also show the cumulative number censored in the table"), false),
            field(L("線の太さ (pt) / 目盛りの大きさ:", "Line thickness (pt) / Tick size:"), h("div", { class: "pair" }, b.num("lineWidth", "1.4"), b.num("markerSize", "5.5"))),
            one !== null && field(L("色:", "Color:"), h("span", {}, color, h("button", { class: "small", title: L("配色の既定の色に戻す", "Back to the color scheme"), onclick: () => { setG(one, "color", ""); draw(); } }, "↺"))),
            one !== null && field(L("線の種類:", "Pattern:"), selectEl(st.line || "", LINES, (v) => setG(one, "line", v)))),
          group(L("そのほかのオプション", "Additional options"), b.chk("legend", L("凡例を表示", "Show legend"), true)));
      }
      if (curvesT) { // step curves computed by an analysis: cumulative incidence (with confidence bands), estimated survival of a Cox model
        const bands = ((t.curves || [])[0] || {}).lo != null;
        return put(boxEl,
          field(L("配色:", "Color scheme:"), h("div", { class: "pair" }, selectEl(s.palette || "okabe", SCHEMES.filter(([k]) => S.meta.palettes[k]), (v) => { setScheme(g, v); draw(); }), swatches(s.palette || "okabe"))),
          group(L("曲線", "Curves"),
            field(L("表示:", "Show results as:"), b.sel("survScale", [["percent", L("百分率", "Percents")], ["fraction", L("割合", "Fractions")]])),
            bands && field(L("誤差範囲:", "Error bars:"), b.sel("survError", [["", L("なし", "None")], ["ci", L("信頼区間(帯)", "Confidence interval (band)")]])),
            field(L("線の太さ (pt):", "Line thickness (pt):"), b.num("lineWidth", "1.4"))),
          group(L("そのほかのオプション", "Additional options"), b.chk("legend", L("凡例を表示", "Show legend"), true)));
      }
      if (nestedT && s.style === "superplot") { // SuperPlot: colours are those of the biological replicates (subcolumns), not of the data sets
        return put(boxEl,
          field(L("配色(反復ごとの色):", "Color scheme (one color per replicate):"), h("div", { class: "pair" },
            selectEl(s.palette || "okabe", SCHEMES.filter(([k]) => S.meta.palettes[k]), (v) => { setScheme(g, v); draw(); }), swatches(s.palette || "okabe"))),
          group(L("スタイル", "Style"),
            field(L("外観:", "Appearance:"), selectEl(s.style ?? "", [["", L("副列ごとの散布図と平均", "Scatter plot by subcolumn, with means")], ["superplot", "SuperPlot"]], (v) => { b.set("style", v); draw(); })),
            field(L("反復の平均のまとめ方:", "Summary of the replicate means:"), b.sel("error", [["sd", L("平均と SD", "Mean with SD")], ["sem", L("平均と SEM", "Mean with SEM")], ["ci95", L("平均と 95% CI", "Mean with 95% CI")], ["none", L("平均のみ", "Mean")]])),
            h("p", { class: "hint" }, L("副列 = 生物学的な反復(実験・個体)、その中の値 = 技術的な反復や細胞です。小さい点は個々の値、大きい印は反復ごとの平均で、同じ番号の副列はどの列でも同じ色です。線と誤差範囲は「反復の平均」の平均と SD / SEM で、N は反復の数です(Lord ら 2020)。検定は入れ子の t 検定 / 入れ子の一元配置分散分析で行います。",
              "Subcolumns = biological replicates (experiments, animals); the values in one = technical replicates or cells. Small points are the individual values, large markers the mean of each replicate; a subcolumn number has the same color in every column. The line and error bars are the mean and SD / SEM of the replicate means, so N is the number of replicates (Lord et al. 2020). Test with the nested t test / nested one-way ANOVA."))),
          group(L("記号", "Symbols"),
            b.chk("showPoints", L("個々の値を小さい点で表示", "Show the individual values as small points"), true),
            field(L("個々の値の大きさ / 不透明度 (0〜1):", "Size of the individual values / Opacity (0-1):"), h("div", { class: "pair" }, b.num("markerSize", "3"), b.num("pointAlpha", "0.45"))),
            field(L("反復の平均の大きさ / 縁の太さ (pt):", "Size of the replicate means / Border thickness (pt):"), h("div", { class: "pair" }, b.num("superMeanSize", "9"), b.num("markerEdge", "0.8"))),
            field(L("個々の値の横の散らし幅 (0〜0.45):", "Horizontal spread of the individual values (0-0.45):"), b.num("jitter", "0.28")),
            b.chk("superShapes", L("反復ごとに記号の形も変える", "Also use a different symbol shape for each replicate"), false)),
          group(L("線と誤差範囲", "Line and error bars"),
            field(L("平均の線の太さ (pt) / 長さ (0〜1):", "Mean line thickness (pt) / Length (0-1):"), h("div", { class: "pair" }, b.num("meanWidth", "1.2"), b.num("meanLen", "0.6"))),
            field(L("誤差範囲の太さ / 横棒の長さ (pt):", "Error bar thickness / Cap length (pt):"), h("div", { class: "pair" }, b.num("errWidth", "0.9"), b.num("capSize", "5")))),
          group(L("そのほかのオプション", "Additional options"), b.chk("legend", L("反復の凡例を表示", "Show a legend of the replicates"), true)));
      }
      put(boxEl,
        dataSet === "all" && field(L("配色:", "Color scheme:"), h("div", { class: "pair" },
          selectEl(s.palette || "okabe", SCHEMES.filter(([k]) => S.meta.palettes[k]), (v) => { setScheme(g, v); draw(); }), swatches(s.palette || "okabe"))),
        field(L("データセット:", "Data set:"), selectEl(dataSet, [["all", L("--すべてのデータセットを変更--", "--Change ALL data sets--")], ...used.map((i) => [String(i), `${t.name}:${letter(i)}:${names[i]}`])], (v) => { dataSet = v; draw(); })),
        group(L("スタイル", "Style"),
          col && field(L("外観:", "Appearance:"), b.sel("style", [["scatter", L("散布図", "Scatter dot plot")], ["bar", L("棒", "Bar")], ["box", L("箱ひげ", "Box and whiskers")], ["violin", L("バイオリン", "Violin plot")]])),
          nestedT && field(L("外観:", "Appearance:"), selectEl(s.style ?? "", [["", L("副列ごとの散布図と平均", "Scatter plot by subcolumn, with means")], ["superplot", "SuperPlot"]], (v) => { b.set("style", v); draw(); })),
          grp && field(L("外観:", "Appearance:"), selectEl(s.style ?? "", [["", L("棒", "Bar")], ["line", L("折れ線", "Line")], ["stacked", L("積み上げ棒", "Stacked bars")]],
            (v) => { b.set("style", v); draw(); })),
          grp && s.style === "stacked" && field(L("積み上げ方:", "Stacking:"), b.sel("stackBy", [["", L("行ごとに 1 本、列(データセット)を積む", "One bar per row, data sets stacked")],
            ["rows", L("列(データセット)ごとに 1 本、行を積む", "One bar per data set, rows stacked")]])),
          field(col && (s.style || "scatter") === "scatter" ? L("線の位置:", "Line at:") : L("プロット:", "Plot:"), b.sel("error", PLOTS))),
        group(L("記号", "Symbols"),
          b.chk("showPoints", xy ? L("個々の反復値も点で表示", "Also show each replicate") : L("個々の値を記号で表示", "Show symbols for individual values"), !xy),
          one !== null && field(L("色:", "Color:"), h("span", {}, color, h("button", { class: "small", title: L("配色の既定の色に戻す", "Back to the color scheme"), onclick: () => { setG(one, "color", ""); draw(); } }, "↺"))),
          one !== null && field(L("形:", "Shape:"), selectEl(st.marker || "", [["", L("自動", "Auto")], ...S.meta.markers.map((m) => [m, MARKER_LABEL[m] || m])], (v) => setG(one, "marker", v))),
          one === null && h("p", { class: "hint" }, L("色と形は、上の「データセット」で 1 つ選ぶと個別に変えられます。", "Choose one data set above to change its color and shape.")),
          field(L("大きさ / 縁の太さ (pt):", "Size / Border thickness (pt):"), h("div", { class: "pair" }, b.num("markerSize", xy ? "5.5" : grp ? "3.8" : "5"), b.num("markerEdge", "0.8"))),
          field(L("塗り:", "Fill:"), b.sel("pointStyle", [["", L("自動", "Auto")], ["group", L("データセットの色で塗る", "Filled with the data set color")], ["open", L("白抜き(縁はデータセットの色)", "Open (border in the data set color)")], ["white", L("白抜き(縁は黒)", "Open (black border)")], ["black", L("黒", "Black")]]))),
        !xy && group(L("棒と箱", "Bars and boxes"),
          field(L("幅 (0〜1) / 縁の太さ (pt):", "Width (0-1) / Border (pt):"), h("div", { class: "pair" }, b.num("barWidth", col || s.style === "stacked" ? "0.62" : "0.9"), b.num("barEdge", "0.8"))),
          field(L("塗りの不透明度 (0〜1):", "Fill opacity (0-1):"), b.num("barAlpha", "0.85"))),
        group(L("誤差範囲", "Error bars"),
          field(L("向き:", "Dir.:"), grp && s.style === "stacked" ? b.sel("errDir", [["", L("上のみ", "Above")], ["both", L("上下", "Both")]])
            : b.sel("errDir", [["", L("上下", "Both")], ["up", L("上のみ", "Above")]])),
          field(L("太さ / 横棒の長さ (pt):", "Thickness / Cap length (pt):"), h("div", { class: "pair" }, b.num("errWidth", "0.9"), b.num("capSize", col ? "4" : "3")))),
        group(L("線", "Lines"),
          col && field(L("平均(中央値)線の太さ (pt) / 長さ (0〜1):", "Mean (median) line thickness (pt) / Length (0-1):"), h("div", { class: "pair" }, b.num("meanWidth", "1.2"), b.num("meanLen", "0.5"))),
          !col && field(L("曲線・折れ線の太さ (pt):", "Thickness of curves and connecting lines (pt):"), b.num("lineWidth", "1.4")),
          !col && one !== null && field(L("線の種類:", "Pattern:"), selectEl(st.line || "", LINES, (v) => setG(one, "line", v)))),
        hasArrows && group(L("矢印", "Arrows"),
          field(L("矢印と名前の色:", "Color of the arrows and their names:"), h("span", {},
            h("input", { type: "color", value: s.arrowColor || "#c0392b", oninput: (e) => b.set("arrowColor", e.target.value) }),
            h("button", { class: "small", title: L("既定の色に戻す", "Back to the default color"), onclick: () => { b.set("arrowColor", ""); draw(); } }, "↺"))),
          field(L("矢印の太さ (pt):", "Thickness of the arrows (pt):"), b.num("arrowWidth", L("軸の太さ × 1.2", "Axis thickness x 1.2"))),
          field(L("矢じりの大きさ:", "Size of the arrowheads:"), b.num("arrowHeadSize", L("自動", "Auto"))),
          h("div", { class: "hint" }, L("矢じりの大きさは 10 が標準です(20 で 2 倍)。空欄のときは 10 で、矢印を標準より太くしたときだけ太さに比例して大きくなります。",
            "For the arrowheads 10 is the usual size (20 is twice as large). Blank: 10, and larger in proportion only when the arrows are thicker than usual."))),
        !col && group(L("そのほかのオプション", "Additional options"), b.chk("legend", L("凡例を表示", "Show legend"), true)));
    };
    draw();
    return boxEl;
  };
  const dataSets = () => [
    h("div", { class: "fhead" }, col ? L("プロットするデータセット(左から右)", "Data sets plotted (left to right):") : L("プロットするデータセット", "Data sets plotted:")),
    h("div", { class: "sets" }, ...used.map((i) => check(`${t.name}:${letter(i)}:${names[i]}`, !(s.groupStyle[names[i]] || {}).hidden, (v) => setG(names[i], "hidden", !v)))),
    h("p", { class: "hint" }, L("チェックを外したデータセットは、このグラフに表示しません(データは残ります)。", "Unchecked data sets are not shown on this graph (the data stay in the table).")),
    !xy && h("p", { class: "hint" }, L("並び順は、データ表の列の順です。", "The order is the order of the columns in the data table.")),
  ];
  const settings = () => (pie || surv) ? [group(L("書式の再利用", "Reuse this format"), h("p", { class: "hint" }, L("この種類のグラフには、ほかの設定はありません。", "There are no other settings for this kind of graph.")))] : [
    xy && group(L("点と点を結ぶ線", "Point-to-point lines"), b.chk("connect", L("平均を線で結ぶ(回帰曲線がないデータセット)", "Connect the means with a line (data sets without a fitted curve)"), false)),
    col && group(L("寸法", "Dimensions"),
      field(L("個々の値の横の散らし幅 (0〜0.45):", "Horizontal spread of individual values (0-0.45):"), b.num("jitter", "0.12")),
      b.chk("pairLines", L("同じ行(同一個体)の値を線で結ぶ", "Connect the values of each row (subject) with a line"), false),
      field(L("個体を結ぶ線の太さ (pt):", "Thickness of the connecting lines (pt):"), b.num("pairWidth", "0.7"))),
    grp && group(L("間隔", "Spacing"), field(L("1 行分のまとまりの幅 (0〜1):", "Width of each group of bars (0-1):"), b.num("clusterWidth", "0.8"))),
    group(L("記号の不透明度", "Symbol opacity"), field(L("不透明度 (0〜1):", "Opacity (0-1):"), b.num("pointAlpha", xy ? "1" : "0.9"))),
    group(L("書式の再利用", "Reuse this format"),
      h("button", { class: "small", onclick: (e) => {
        const style = Object.fromEntries(Object.entries(s).filter(([k]) => !NOT_STYLE.has(k)));
        const btn = e.currentTarget;
        try { localStorage.setItem(STYLE_KEY, JSON.stringify(style)); btn.textContent = L("保存しました", "Saved"); } catch (err) { btn.textContent = L("保存できません", "Could not save"); }
      } }, L("この書式を新しいグラフの既定にする", "Use this format as the default for new graphs")),
      h("button", { class: "small", onclick: () => { try { localStorage.removeItem(STYLE_KEY); } catch (err) { /* ignore */ } status(L("新しいグラフの既定を初期値に戻しました", "Defaults for new graphs were reset")); } }, L("既定を初期値に戻す", "Reset the defaults"))),
  ];
  formatShell(g, L("グラフの書式", "Format Graph"), [["appearance", L("外観", "Appearance"), appearance], ["datasets", L("グラフのデータセット", "Data Sets on Graph"), dataSets], ["settings", L("グラフの設定", "Graph Settings"), settings]], active,
    [{ label: L("グラフの種類を変更...", "Change Graph Type..."), onclick: () => { setTimeout(() => changeGraphTypeDialog(g), 0); } }]);
}

export function formatAxesDialog(g, which) {
  const t = tableFor(g);
  const b = binder(g);
  const xy = t.type === "xy" || t.type === "survival"; // numeric X axis
  const axisTab = (p, isX) => () => {
    if (isX && !xy) {
      return [group(L("範囲", "Range"), h("p", { class: "hint" }, L("この軸の範囲は変更できません(項目の軸です)。", "It is not possible to change the range of this axis."))),
        group(L("目盛りのラベル", "Numbering/labeling"), field(L("ラベルの角度(度):", "Numbering/labeling angle (degrees):"), b.num("xRotate", L("自動", "Auto"))),
          h("p", { class: "hint" }, L("空欄(自動)では、名前が隣と重なるときだけ斜めにします。0 にすると常に横書きです。", "Blank (automatic): the names are slanted only when they would overlap. 0 keeps them horizontal.")))];
    }
    const letterAxis = isX ? "X" : "Y";
    return [
      h("div", { class: "pair" }, field(L("スケール:", "Scale:"), selectEl(b.s[`${p}Log`] ? "log" : "linear", [["linear", L("線形", "Linear")], ["log", "Log 10"]], (v) => {
        b.s[`${p}Log`] = v === "log";
        // switching Y to a log scale makes geometric means with geometric SD the default error bars
        if (p === "y" && v === "log" && ["sd", "sem", "ci95"].includes(b.s.error)) b.s.error = b.s.error === "ci95" ? "geo_ci" : "geo_sd";
        b.changed(); }))),
      group(L("範囲", "Range"), field(L("最小 / 最大(空欄で自動):", "Minimum / Maximum (blank = automatic):"), h("div", { class: "pair" }, b.num(`${p}Min`), b.num(`${p}Max`)))),
      group(L("すべての目盛り", "All ticks"),
        field(L("目盛りの向き:", "Ticks direction:"), b.sel("tickDir", [["", L("外向き", "Outside")], ["in", L("内向き", "Inside")], ["inout", L("両側", "Both")]])),
        field(L("目盛りの長さ (pt):", "Ticks length (pt):"), b.num("tickLength", "4")),
        isX && field(L("ラベルの角度(度):", "Numbering/labeling angle (degrees):"), b.num("xRotate", "0"))),
      group(L("等間隔の目盛り", "Regularly spaced ticks"),
        field(L("主目盛りの間隔:", "Major ticks interval:"), b.num(`${p}Step`)),
        field(L("補助目盛り(主目盛りの間の分割数):", "Minor ticks (intervals between major ticks):"), b.num(`${p}Minor`, L("なし", "None"))),
        field(L("小数の桁数:", "Decimals:"), b.num(`${p}Decimals`))),
      !isX && group(L("追加の目盛りとグリッド線", "Additional ticks and grid lines"),
        field(L(`${letterAxis} = (カンマ区切りで複数)`, `At ${letterAxis}= (several values separated by commas)`), b.text("hLines", L("例: 0, 100", "e.g. 0, 100")))),
    ];
  };
  const frame = () => [
    group(L("形と大きさ", "Shape, Size and Position"),
      field(L("図全体の幅 / 高さ (mm):", "Width / Height of the whole graph (mm):"), h("div", { class: "pair" }, b.num("widthMm", xy ? "107" : t.type === "column" ? "91" : "122"), b.num("heightMm", "81"))),
      h("p", { class: "hint" }, L("軸の長さではなく、ラベルや凡例を含む図全体の大きさです。", "This is the size of the whole figure including labels and legend, not the length of the axes."))),
    group(L("軸と色", "Axes and Colors"), field(L("軸の太さ (pt):", "Thickness of axes (pt):"), b.num("axisWidth", "0.8")),
      field(L("目盛りの太さ (pt):", "Thickness of ticks (pt):"), b.num("tickWidth", L("軸と同じ", "Same as axes"))),
      b.chk("transparent", L("背景を透明にする", "Transparent background"), false)),
    group(L("枠とグリッド線", "Frame and Grid Line"),
      field(L("枠のスタイル:", "Frame style:"), b.sel("frame", [["", L("枠なし", "No frame")], ["box", L("枠で囲む", "Plain frame")]])),
      field(L("主グリッド線:", "Major grid:"), selectEl(b.s.gridY ? "y" : "", [["", L("なし", "None")], ["y", L("Y 軸", "Y axis")]], (v) => { b.s.gridY = v === "y"; b.changed(); }))),
    group(L("書き出し", "Export"), field(L("PNG の解像度 (dpi):", "Resolution of PNG files (dpi):"), b.num("dpi", "300"))),
  ];
  const titles = () => [
    group(L("タイトル", "Titles"), field(L("グラフのタイトル:", "Graph title:"), b.text("title")), field(L("X 軸のタイトル:", "X axis title:"), b.text("xLabel")), field(L("Y 軸のタイトル:", "Y axis title:"), b.text("yLabel")),
      b.chk("titleBold", L("グラフのタイトルを太字に", "Bold graph title"), false), b.chk("labelBold", L("軸のタイトルを太字に", "Bold axis titles"), false)),
    group(L("フォント", "Fonts"), field(L("フォント:", "Font:"), b.sel("fontFamily", [["", L("自動", "Automatic")], ...S.meta.fonts.map((f) => [f, f])])),
      field(L("基本の大きさ (pt):", "Base size (pt):"), b.num("fontSize", "10")),
      field(L("グラフのタイトル / 軸のタイトル (pt):", "Graph title / Axis titles (pt):"), h("div", { class: "pair" }, b.num("titleSize", L("基本 +1", "Base + 1")), b.num("labelSize", L("基本", "Base")))),
      field(L("目盛りの数字 / 凡例 (pt):", "Numbering / Legend (pt):"), h("div", { class: "pair" }, b.num("tickSize", L("基本", "Base")), b.num("legendSize", L("基本 −1", "Base - 1")))),
      field(L("点のラベル / 矢印の名前 (pt):", "Labels of points / Names of arrows (pt):"), h("div", { class: "pair" }, b.num("pointLabelSize", L("基本 −2", "Base - 2")), b.num("arrowLabelSize", L("基本 −2", "Base - 2")))),
      h("div", { class: "hint" }, L("点のラベルと矢印の名前は、PCA のスコアプロット・負荷量プロット・バイプロットにあります。それぞれ空欄のときは、軸のタイトルの大きさを指定していればその大きさ、なければ基本 −2 です。",
        "Labels of points and names of arrows appear in the PCA score plot, loading plot and biplot. Each one, when blank: the size entered for the axis titles if there is one, otherwise base - 2."))),
    t.type !== "column" && group(L("凡例", "Legend"), b.chk("legend", L("凡例を表示", "Show legend"), true),
      field(L("位置:", "Position:"), b.sel("legendPos", [["", L("右の外側", "Outside, right")], ["top", L("上の外側", "Outside, top")], ["upper right", L("右上", "Upper right")], ["upper left", L("左上", "Upper left")], ["lower right", L("右下", "Lower right")], ["lower left", L("左下", "Lower left")], ["best", L("自動", "Automatic")]])),
      b.chk("legendFrame", L("枠で囲む", "Frame around the legend"), false)),
  ];
  if (t.type === "parts") return formatShell(g, L("タイトルとフォント", "Titles & Fonts"), [["titles", L("タイトルとフォント", "Titles & Fonts"), titles]], "titles");
  formatShell(g, L("軸の書式", "Format Axes"), [["frame", L("枠と原点", "Frame and Origin"), frame], ["x", L("X 軸", "X axis"), axisTab("x", true)],
    ["y", L("左 Y 軸", "Left Y axis"), axisTab("y", false)], ["titles", L("タイトルとフォント", "Titles & Fonts"), titles]], which || "frame");
}

export function pairwiseDialog(g) {
  const t = tableFor(g);
  const b = binder(g);
  const analyses = S.project.analyses.filter((a) => a.tableId === t.id);
  if (!["column", "grouped"].includes(t.type)) return status(L("対比較の線は、列とグループのグラフで使えます", "Pairwise comparison lines are for Column and Grouped graphs"));
  if (!analyses.length) return status(L("先に解析(t 検定や多重比較)を行ってください", "Run an analysis (a t test or multiple comparisons) first"));
  if (!g.analysisId) { g.analysisId = analyses[analyses.length - 1].id; b.changed(); }
  formatShell(g, L("対比較の書式", "Format Pairwise Comparisons"), [["appearance", L("外観", "Appearance"), () => [
    field(L("どの解析の比較を表示するか:", "Show the comparisons of this analysis:"), selectEl(g.analysisId || "", [["", L("なし(線を消す)", "None (remove the lines)")], ...analyses.map((a) => [a.id, a.name])], (v) => { g.analysisId = v || null; b.changed(); })),
    group(L("表示オプション", "Display options"), radios(b.s.bracketLabel || "stars", [["p", L("P 値(数値)", "P value (numbers)")], ["stars", L("P 値の区分を表すアスタリスク", "Asterisks representing P value classification")], ["letters", L("Compact letter display(文字。一元配置ですべての組を比べたとき、R が必要)", "Compact letter display (letters; one-way ANOVA comparing every pair; needs R)")]], (v) => b.set("bracketLabel", v))),
    group(L("P 値のしきい値", "P value threshold"), radios(b.s.hideNs ? "sig" : "all", [["all", L("すべての P 値(\"ns\" も含む)", "All P values (including \"ns\")")], ["sig", L("0.05 未満の P 値のみ", "P values less than 0.05")]], (v) => { b.s.hideNs = v === "sig"; b.changed(); })),
    group(L("線と文字のオプション", "Line/bracket and text options"),
      field(L("線の太さ (pt):", "Thickness (pt):"), b.num("bracketWidth", "0.8")), field(L("アスタリスクまたは数値の大きさ (pt):", "Asterisks or value size (pt):"), b.num("bracketSize", L("基本", "Base"))),
      field(L("上下の間隔(倍率):", "Vertical spacing (factor):"), b.num("bracketGap", "1"))),
    h("p", { class: "hint" }, L("線は解析結果に連動します。データや解析の設定を変えると自動で更新されます。二元配置では「各行の中で列を比べる」比較が対象です。",
      "The lines stay linked to the analysis and update when the data or its parameters change. For two-way ANOVA, the comparisons of columns within each row are drawn.")),
  ]]]);
}

const SCHEMES = [["okabe", L("色覚多様性に配慮 (Okabe-Ito、既定)", "Colorblind Safe (Okabe-Ito, default)")], ["black", L("白黒", "Black and White")], ["gray", L("グレースケール", "Grayscale")],
  ["tab10", L("カラー (tab10)", "Colors (tab10)")], ["tab20", "tab20"], ["Set1", "Set1"], ["Set2", "Set2"], ["Dark2", "Dark2"], ["Paired", "Paired"], ["Accent", "Accent"], ["pastel", L("パステル", "Pastel")],
  ["viridis6", L("viridis(順序のある群)", "viridis (ordered groups)")], ["plasma6", L("plasma(順序のある群)", "plasma (ordered groups)")], ["Blues6", L("青の濃淡", "Blues")], ["Greys6", L("灰の濃淡", "Greys")]];
function swatches(key) {
  return h("span", { class: "swatches" }, ...(S.meta.palettes[key] || []).slice(0, 8).map((c) => h("i", { style: `background:${c}` })));
}
function setScheme(g, key) {
  g.spec.palette = key;
  Object.values(g.spec.groupStyle || {}).forEach((st) => { delete st.color; }); // a scheme replaces individual colors
  touch();
  if (redrawCurrent) redrawCurrent();
}
export function colorSchemeItems(g) {
  return SCHEMES.filter(([key]) => S.meta.palettes[key]).map(([key, label]) => [
    h("span", { class: "scheme-item" }, h("span", { class: "tick" }, (g.spec.palette || "okabe") === key ? "✓" : ""), swatches(key), label), () => setScheme(g, key)]);
}
