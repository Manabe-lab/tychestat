// Data tables: the grid, the "New Data Table" (Welcome) dialog, Format Data Table, import.
import { L, P } from "./i18n.js";
import {
  $, h, put, S, uid, touch, status, select, normalize, lastUsedRow, payload, edited, isNum, isExcluded, letter, ensureSpare,
  api, download, safeName, dialog, field, selectEl, radios, check, group, tabs,
} from "./core.js";
import { autoGraph } from "./graph.js";

export const TYPE_NAME = { xy: "XY", column: P("Column", "列"), grouped: P("Grouped", "グループ"), contingency: P("Contingency", "分割表"), survival: P("Survival", "生存"),
  parts: P("Parts of whole", "全体に対する割合"), multiple: P("Multiple variables", "多変量"), nested: P("Nested", "入れ子") };

// kinds of table with one value per cell (no subcolumns), with row titles, and with X in the first column
export const SINGLE = new Set(["column", "contingency", "survival", "parts", "multiple"]); // nested tables have subcolumns
export const ROW_TITLED = new Set(["grouped", "contingency", "parts"]);
export const X_LEAD = new Set(["xy", "survival"]);

// ---------------------------------------------------------------- data entry formats
export const Y_FORMATS = {
  mean_sd_n: [L("平均, SD, N", "Mean, SD, N"), ["Mean", "SD", "N"]], mean_sem_n: [L("平均, SEM, N", "Mean, SEM, N"), ["Mean", "SEM", "N"]],
  mean_cv_n: [L("平均, %CV, N", "Mean, %CV, N"), ["Mean", "%CV", "N"]], mean_sd: [L("平均と SD", "Mean & SD"), ["Mean", "SD"]],
  mean_sem: [L("平均と SEM", "Mean & SEM"), ["Mean", "SEM"]], mean_cv: [L("平均と %CV", "Mean & %CV"), ["Mean", "%CV"]],
  mean_pm: [L("平均(または中央値)と ± 誤差", "Mean (or median), +/- error"), ["Mean", "+/- Error"]],
  mean_ul: [L("平均(または中央値)と上限・下限", "Mean (or median), Upper/Lower limits"), ["Mean", "Upper", "Lower"]],
};
export const isSummary = (t) => (t.type === "xy" || t.type === "grouped") && !!Y_FORMATS[t.yFormat];
const SUB_JA = { Mean: "平均", Upper: "上限", Lower: "下限", "+/- Error": "± 誤差" };
const X_UNITS = { dates: [["days", L("日", "Days")], ["weeks", L("週", "Weeks")], ["hours", L("時間", "Hours")], ["years", L("年 (365.25 日)", "Years (365.25 days)")]],
  elapsed: [["minutes", L("分", "Minutes")], ["hours", L("時間", "Hours")], ["seconds", L("秒", "Seconds")], ["days", L("日", "Days")]] };
const xIsValid = (t, v) => {
  const s = String(v ?? "").trim();
  if (!s) return true;
  if (t.xFormat === "dates") return !Number.isNaN(Date.parse(s.replace(/\//g, "-")));
  if (t.xFormat === "elapsed") return /^-?\d+(\.\d+)?(:\d+(\.\d+)?){0,2}$/.test(s);
  return isNum(s);
};

// ---------------------------------------------------------------- tables computed from another table
// (Transform, Normalize ...: a new data table that follows its source)
export const DERIVE_KIND = { d_transform: "transform", d_transformx: "transform_x", d_normalize: "normalize", d_prune: "prune", d_baseline: "baseline", d_transpose: "transpose", d_fraction: "fraction" };
export const DERIVE_NAME = { d_transform: L("変換", "Transform"), d_transformx: L("X の変換", "Transform X"), d_normalize: L("正規化", "Normalize"), d_prune: L("行の間引き", "Prune"),
  d_baseline: L("ベースライン除去", "Remove baseline"), d_transpose: L("入れ替え", "Transpose"), d_fraction: L("合計に対する割合", "Fraction of total") };
const refreshing = new Map();
/** Bring a computed table up to date with its source (and the source's own source). Returns true if it changed. */
export async function refreshDerived(t, force) {
  if (!t || !t.derived) return false;
  if (refreshing.has(t.id)) return refreshing.get(t.id);
  const job = (async () => {
    const src = S.project.tables.find((x) => x.id === t.derived.from);
    if (!src) { t.derived.orphan = true; return false; }
    await refreshDerived(src);
    if (!force && t.derived.srcRev === src.rev && !t.derived.error) return false;
    try {
      const res = await api("/api/derive", { table: payload(src), kind: DERIVE_KIND[t.derived.entry], options: t.derived.options });
      const out = await res.json();
      Object.assign(t, { type: out.type, groups: out.groups, nrep: out.nrep, rowLabels: out.rowLabels.map(String), xTitle: out.xTitle || "",
        values: out.values.map((row) => row.map((cell) => cell.map(String))), showRowTitles: out.showRowTitles ?? (ROW_TITLED.has(out.type) || t.showRowTitles) });
      t.derived.error = null;
    } catch (err) { t.derived.error = err.message; }
    t.derived.srcRev = src.rev;
    normalize(t); edited(t);
    return true;
  })();
  refreshing.set(t.id, job);
  try { return await job; } finally { refreshing.delete(t.id); }
}
/** Make a new computed table from `src` (from the parameters dialog). */
export async function makeDerived(src, entry, options) {
  await refreshDerived(src);
  try {
    const res = await api("/api/derive", { table: payload(src), kind: DERIVE_KIND[entry], options });
    const out = await res.json();
    const t = createTable(out.type, { name: `${DERIVE_NAME[entry]}: ${src.name}`, groups: out.groups, nrep: out.nrep, rowLabels: out.rowLabels, values: out.values,
      xTitle: out.xTitle, showRowTitles: out.showRowTitles });
    t.derived = { from: src.id, entry, options, srcRev: src.rev };
    touch(); select("table", t.id);
  } catch (err) { status(err.message); }
}

// ---------------------------------------------------------------- creating tables
export function createTable(type, opt) {
  const o = opt || {};
  const n = S.project.tables.length + 1;
  const t = {
    id: uid("t"), name: o.name || L(`データ ${n}`, `Data ${n}`), type,
    groups: o.groups || [], nrep: SINGLE.has(type) ? 1 : (o.nrep || 3), rowLabels: (o.rowLabels || []).map(String),
    values: (o.values || []).map((row) => row.map((cell) => cell.map((v) => (v === null || v === undefined ? "" : String(v))))),
    xTitle: o.xTitle || "", showRowTitles: ROW_TITLED.has(type) || !!o.showRowTitles, rev: 0,
  };
  if (o.yFormat && Y_FORMATS[o.yFormat]) { t.yFormat = o.yFormat; t.nrep = Y_FORMATS[o.yFormat][1].length; }
  if (o.xFormat && o.xFormat !== "numbers" && type === "xy") { t.xFormat = o.xFormat; if (o.xFormat === "dates") t.xUnit = "days"; if (o.xFormat === "elapsed") t.xUnit = "minutes"; }
  normalize(t);
  ensureSpare(t);
  S.project.tables.push(t);
  if (o.graph !== false && type !== "multiple") autoGraph(t); // multiple-variable tables get no graph
  touch();
  return t;
}

// Example data sets (made for this app) for the "Start with sample data" choice.
export const SAMPLES = {
  column: [
    [L("t 検定 - 対応なし", "t test - Unpaired"), { name: L("対応のない t 検定のデータ", "Unpaired t test data"), groups: ["Control", "Treated"],
      values: [[54, 43], [23, 34], [45, 65], [54, 77], [45, 46], [47, 65], [38, 59], [41, 71]].map((r) => r.map((v) => [v])) }],
    [L("t 検定 - 対応あり", "t test - Paired"), { name: L("対応のある t 検定のデータ", "Paired t test data"), groups: ["Before", "After"],
      values: [[142, 138], [156, 141], [128, 127], [161, 149], [149, 140], [137, 131], [152, 139]].map((r) => r.map((v) => [v])) }],
    [L("通常の一元配置分散分析", "Ordinary one-way ANOVA"), { name: L("一元配置分散分析のデータ", "One-way ANOVA data"), groups: ["Control", "Treatment 1", "Treatment 2"],
      values: [[4.17, 4.81, 6.31], [5.58, 4.17, 5.12], [5.18, 4.41, 5.54], [6.11, 3.59, 5.5], [4.5, 5.87, 5.37], [4.61, 3.83, 5.29], [5.17, 6.03, 4.92], [4.53, 4.89, 6.15], [5.33, 4.32, 5.8], [5.14, 4.69, 5.26]].map((r) => r.map((v) => [v])) }],
    [L("反復測定の一元配置分散分析", "Repeated measures one-way ANOVA"), { name: L("反復測定のデータ", "Repeated measures data"), groups: ["Baseline", "Week 1", "Week 2", "Week 4"],
      values: [[30, 28, 16, 34], [14, 18, 10, 22], [24, 20, 18, 30], [38, 34, 20, 44], [26, 28, 14, 30], [22, 25, 17, 29], [31, 26, 21, 40]].map((r) => r.map((v) => [v])) }],
  ],
  xy: [
    [L("用量反応 - X は log(濃度)", "Dose-response - X is log(concentration)"), { name: L("用量反応のデータ", "Dose-response data"), groups: ["Drug A", "Drug B"], nrep: 3, xTitle: "log[M]",
      rowLabels: [-9, -8.5, -8, -7.5, -7, -6.5, -6, -5.5, -5], values: [
        [[6.4, 8.3, 6.3], [11.2, 5.4, 8.3]], [[11.1, 7.3, 9.1], [9.4, 10.3, 10.7]], [[14.6, 13.1, 15.4], [13.1, 12.0, 10.4]],
        [[32.3, 35.3, 34.1], [16.9, 20.0, 19.2]], [[62.5, 53.5, 58.3], [28.9, 26.3, 27.6]], [[80.3, 94.1, 86.9], [50.2, 49.6, 54.8]],
        [[91.2, 96.7, 91.5], [66.9, 68.2, 64.0]], [[97.1, 95.4, 99.0], [81.3, 82.2, 85.4]], [[103.2, 101.3, 101.6], [93.4, 87.3, 89.5]]] }],
    [L("線形回帰", "Linear regression"), { name: L("線形回帰のデータ", "Linear regression data"), groups: ["Control", "Treated"], nrep: 2, xTitle: L("時間 (分)", "Minutes"),
      rowLabels: [0, 5, 10, 15, 20, 25, 30], values: [[[1.2, 1.5], [1.1, 1.4]], [[3.4, 2.9], [5.2, 4.6]], [[5.1, 5.6], [8.9, 9.6]], [[7.8, 7.1], [13.4, 12.5]],
        [[9.2, 10.1], [16.8, 18.1]], [[12.4, 11.6], [21.5, 20.2]], [[13.9, 14.8], [25.1, 26.3]]] }],
  ],
  grouped: [
    [L("通常の二元配置分散分析", "Ordinary two-way ANOVA"), { name: L("二元配置分散分析のデータ", "Two-way ANOVA data"), groups: ["Wild type", "Knockout"], nrep: 4,
      rowLabels: [L("対照", "Vehicle"), L("低用量", "Low dose"), L("高用量", "High dose")], values: [
        [[15.2, 21.5, 17.6, 19.7], [14.2, 11.5, 17.3, 15.8]], [[19.7, 23.3, 23.6, 26.4], [16.5, 16.5, 15.2, 17.3]], [[35.5, 36.4, 32.4, 34.5], [23.6, 18.5, 23.9, 25.5]]] }],
    [L("反復測定の二元配置分散分析(経時変化)", "Two-way RM ANOVA (time course)"), { name: L("経時変化のデータ", "Time course data"), groups: ["Control", "Treated"], nrep: 4,
      rowLabels: [L("0 時間", "0 h"), L("2 時間", "2 h"), L("4 時間", "4 h"), L("8 時間", "8 h")], values: [
        [[11.5, 7.6, 10.1, 9.7], [13.0, 7.9, 8.5, 11.3]], [[15.5, 10.3, 11.2, 10.0], [13.3, 11.6, 14.9, 12.6]],
        [[15.5, 10.7, 11.8, 12.2], [15.8, 13.8, 15.4, 14.5]], [[16.6, 15.9, 12.4, 12.0], [19.6, 15.8, 17.2, 18.1]]] }],
  ],
  contingency: [
    [L("前向き研究: 処置と転帰 (2×2)", "Prospective study: treatment and outcome (2x2)"), { name: L("分割表のデータ", "Contingency data"), groups: [L("進行あり", "Progress"), L("進行なし", "No progress")],
      rowLabels: [L("処置", "Treated"), L("プラセボ", "Placebo")], values: [[[76], [399]], [[129], [332]]] }],
    [L("傾向の検定: 用量と反応", "Test for trend: dose and response"), { name: L("用量と反応の数", "Responders by dose"), groups: [L("反応あり", "Response"), L("反応なし", "No response")],
      rowLabels: [L("用量 0", "Dose 0"), L("用量 1", "Dose 1"), L("用量 2", "Dose 2"), L("用量 3", "Dose 3")], values: [[[15], [35]], [[25], [25]], [[32], [18]], [[40], [10]]] }],
  ],
  survival: [
    [L("2 群の生存曲線", "Two survival curves"), { name: L("生存のデータ", "Survival data"), groups: ["Control", "Treated"], xTitle: L("日数", "Days"),
      rowLabels: [5, 8, 8, 12, 15, 20, 22, 30, 31, 40, 9, 14, 18, 25, 33, 36, 41, 45, 50, 60],
      values: [1, 1, 0, 1, 0, 1, 1, 0, 1, 1].map((v) => [[v], [""]]).concat([1, 0, 1, 1, 0, 1, 0, 1, 1, 0].map((v) => [[""], [v]])) }],
    // competing risks: 0 = censored, 1 = relapse, 2 = death without relapse (for the cumulative incidence analysis)
    [L("競合リスク(累積発生率)", "Competing risks (cumulative incidence)"), { name: L("再発と死亡(競合リスク)", "Relapse and death (competing risks)"), groups: [L("対照", "Control"), L("処置", "Treated")], xTitle: L("月数", "Months"),
      rowLabels: [2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 18, 20, 4, 6, 7, 10, 12, 13, 16, 17, 19, 22, 24, 24],
      values: [1, 2, 1, 1, 0, 2, 1, 1, 2, 0, 1, 0].map((v) => [[v], [""]]).concat([2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 0, 0].map((v) => [[""], [v]])) }],
  ],
  multiple: [
    [L("重回帰(体重を身長と年齢から)", "Multiple regression (weight from height and age)"), { name: L("多変量のデータ", "Multiple variable data"), groups: [L("体重", "Weight"), L("身長", "Height"), L("年齢", "Age"), L("喫煙", "Smoker")],
      values: [[62, 165, 34, 0], [70, 172, 45, 1], [58, 160, 29, 0], [81, 180, 52, 1], [66, 170, 38, 0], [74, 175, 41, 1], [55, 158, 25, 0], [77, 178, 48, 1],
        [69, 168, 50, 1], [60, 163, 31, 0], [85, 183, 56, 1], [64, 166, 36, 0]].map((r) => r.map((v) => [v])) }],
  ],
  nested: [
    [L("入れ子の t 検定(教室ごとの生徒の点数)", "Nested t test (students' scores in classrooms)"), { name: L("入れ子のデータ", "Nested data"), groups: [L("指導法 A", "Teaching method A"), L("指導法 B", "Teaching method B")], nrep: 3,
      values: [[[21, 18, 35], [26, 38, 31]], [[26, 25, 28], [34, 44, 41]], [[33, 26, 32], [27, 34, 34]], [[22, 24, 36], ["", 45, 35]], [["", 21, 38], ["", 38, 38]], [["", 25, ""], ["", "", 46]]] }],
  ],
  parts: [
    [L("細胞集団の割合", "Cell populations"), { name: L("細胞集団の数", "Cell counts"), groups: [L("マウス 1", "Mouse 1"), L("マウス 2", "Mouse 2")],
      rowLabels: [L("T 細胞", "T cells"), L("B 細胞", "B cells"), L("NK 細胞", "NK cells"), L("単球", "Monocytes")], values: [[[412], [380]], [[255], [301]], [[96], [71]], [[237], [248]]] }],
  ],
};
const DESCRIPTION = {
  xy: L("XY 表: 各点は X と Y の座標で決まります。", "XY tables: Each point is defined by an X and Y coordinate"),
  column: L("列の表: グループ分けの変数が 1 つで、各群が 1 つの列になります。", "Column tables have one grouping variable, with each group defined by a column"),
  grouped: L("グループの表: グループ分けの変数が 2 つで、一方が行、もう一方が列になります。", "Grouped tables have two grouping variables, one defined by columns and the other defined by rows"),
  contingency: L("分割表: 行と列がそれぞれ群または転帰を表し、各セルには人数(個数)を入れます。", "Contingency tables tabulate the actual number of subjects (or observations) that fall into categories defined by the rows and columns"),
  survival: L("生存の表: 各行が 1 人(1 匹)で、X に時間、その群の列に 1(死亡/イベント)か 0(打ち切り)を入れます。", "Survival tables: each row is a subject; enter the elapsed time as X and 1 (death/event) or 0 (censored) in the column of its group"),
  parts: L("全体に対する割合の表: 各値は全体の一部分です(円グラフ向き)。", "Parts of whole tables: each value is a fraction of the whole (as in a pie chart)"),
  multiple: L("多変量の表: 各行が 1 つの観測(個体)、各列が 1 つの変数です。", "Multiple variables tables: each row is a different observation and each column a different variable"),
  nested: L("入れ子の表: 2 段階の入れ子(例: 処置の中の個体の中の反復)。列が処置、副列が個体、反復は副列に縦に並べます。", "Nested tables have two levels of nesting: columns are treatments, subcolumns subjects within a treatment, replicates stacked down each subcolumn"),
};

/** The "Welcome" / New Data Table and Graph dialog. */
export function newTableDialog() {
  const st = { type: "column", source: "empty", sample: 0, y: "replicates", nrep: 3, x: "numbers", yFormat: "mean_sd_n" };
  const kinds = [["xy"], ["column"], ["grouped"], ["contingency"], ["survival"], ["parts"], ["multiple"], ["nested"]].map(([k, off]) => [k, TYPE_NAME[k], off]);
  const side = h("div", { class: "welcome-side" });
  const pane = h("div", { class: "welcome-pane" });
  const draw = () => {
    put(side, h("div", { class: "fhead" }, L("新しい表とグラフ", "New table & graph")),
      ...kinds.map(([k, label, off]) => h("button", { class: st.type === k ? "on" : null, disabled: !!off,
        title: off ? L("この種類の表にはまだ対応していません", "This kind of table is not available yet") : null,
        onclick: () => { st.type = k; st.sample = 0; draw(); } }, label)),
      h("div", { class: "fhead", style: "margin-top:14px" }, L("既存のファイル", "Existing file")),
      h("button", { onclick: () => { d.close(); $("fileOpen").click(); } }, L("ファイルを開く", "Open a file")),
      h("button", { onclick: () => { d.close(); $("fileImport").click(); } }, L("Excel / CSV / Prism を読み込む", "Import Excel / CSV / Prism")));
    const samples = SAMPLES[st.type] || [];
    const multi = st.type === "xy" || st.type === "grouped";
    put(pane,
      h("p", { class: "welcome-desc" }, DESCRIPTION[st.type]),
      group(L("データ表:", "Data table:"), radios(st.source, [
        ["empty", L("新しい表にデータを入力または読み込む", "Enter or import data into a new table")],
        ["sample", L("サンプルデータで使い方を試す", "Start with sample data to follow a tutorial")]], (v) => { st.source = v; draw(); })),
      st.source === "sample" && group(L("サンプルデータを選ぶ:", "Select a tutorial data set:"),
        radios(st.sample, samples.map(([label], i) => [i, label]), (v) => { st.sample = Number(v); })),
      st.source === "empty" && multi && group(L("オプション:", "Options:"),
        st.type === "xy" && h("div", { class: "optrow" }, h("b", {}, "X:"), radios(st.x, [["numbers", L("数値", "Numbers")],
          ["err", L("誤差つきの数値(横の誤差範囲用)", "Numbers with error values to plot horizontal error bars")],
          ["dates", L("日付(最初の行からの経過日数に変換)", "Dates (converted to days elapsed since the first row)")], ["elapsed", L("経過時間 (hh:mm:ss、分に変換)", "Elapsed times (hh:mm:ss, converted to minutes)")]], (v) => { st.x = v; })),
        h("div", { class: "optrow" }, h("b", {}, "Y:"), radios(st.y, [
          ["single", L("各点に 1 つの Y 値を入力してプロットする", "Enter and plot a single Y value for each point")],
          ["replicates", h("span", {}, L("反復値を ", "Enter "), h("input", { type: "number", min: 2, max: 52, value: st.nrep, style: "width:52px",
            onchange: (e) => { st.nrep = Math.min(52, Math.max(2, parseInt(e.target.value, 10) || 2)); } }),
          L(" 個、横に並んだ副列に入力する", " replicate values in side-by-side subcolumns"))],
          ["error", h("span", {}, L("他で計算済みの誤差の値を入力してプロットする: ", "Enter and plot error values already calculated elsewhere: "),
            selectEl(st.yFormat, Object.entries(Y_FORMATS).map(([k, [label]]) => [k, label]), (v) => { st.yFormat = v; st.y = "error"; draw(); }))]], (v) => { st.y = v; }))),
      st.source === "empty" && st.type === "nested" && group(L("オプション:", "Options:"), h("div", { class: "optrow" }, h("span", {}, L("各列の副列(個体)の数: ", "Number of subcolumns (subjects) per column: "),
        h("input", { type: "number", min: 2, max: 52, value: st.nrep, style: "width:52px", onchange: (e) => { st.nrep = Math.min(52, Math.max(2, parseInt(e.target.value, 10) || 2)); } })))),
      st.source === "empty" && st.type === "column" && h("p", { class: "hint" }, L("反復値は各列に縦に並べて入力します。", "Replicate values are stacked into each column.")));
  };
  const d = dialog({
    title: L("TycheStat へようこそ", "Welcome to TycheStat"), width: 760,
    body: h("div", { class: "welcome" }, side, pane),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: L("作成", "Create"), primary: true, onclick: () => {
      let t;
      if (st.source === "sample") t = createTable(st.type, SAMPLES[st.type][st.sample][1]);
      else t = createTable(st.type, { nrep: SINGLE.has(st.type) || st.y === "single" ? 1 : st.nrep, yFormat: st.y === "error" && (st.type === "xy" || st.type === "grouped") ? st.yFormat : null, xFormat: st.type === "xy" ? st.x : null });
      select("table", t.id);
    } }],
  });
  draw();
}

// ---------------------------------------------------------------- undo / redo of table edits
// Kept in memory per table (not saved with the project). A step is one cell edit, one paste,
// one title edit, an exclusion or a format change.
const history = new Map(); // table id -> {undo: [], redo: [], armed}
const KEEP = ["type", "groups", "nrep", "rowLabels", "values", "xTitle", "showRowTitles", "xErr", "xFormat", "yFormat", "xUnit", "xOrigin"];
const hist = (t) => { if (!history.has(t.id)) history.set(t.id, { undo: [], redo: [] }); return history.get(t.id); };
const snap = (t) => JSON.stringify(Object.fromEntries(KEEP.map((k) => [k, t[k]])));
/** Remember the table as it is now, before a change. */
export function remember(t) {
  const hs = hist(t);
  const now = snap(t);
  if (hs.undo[hs.undo.length - 1] === now) return;
  hs.undo.push(now);
  if (hs.undo.length > 200) hs.undo.shift();
  hs.redo.length = 0;
}
export const canUndo = (t) => hist(t).undo.length > 0;
export const canRedo = (t) => hist(t).redo.length > 0;
export function undo(t, redo) {
  const hs = hist(t);
  const from = redo ? hs.redo : hs.undo, to = redo ? hs.undo : hs.redo;
  if (!from.length) return status(redo ? L("やり直す操作がありません", "Nothing to redo") : L("元に戻す操作がありません", "Nothing to undo"));
  to.push(snap(t));
  Object.assign(t, JSON.parse(from.pop()));
  normalize(t); edited(t);
  const f = focusCell;
  S.render();
  if (f) focusAt(f.r, f.c);
}

// ---------------------------------------------------------------- the grid
let focusCell = null; // {r, c} of the cell that last had the focus, for "Exclude"
let fresh = false; // the focused cell has not been edited since it got the focus
let transposeNext = false; // Ctrl+Shift+V was pressed: paste with rows and columns swapped
/** Put a block of tab-separated text into the table, starting at a cell. */
function pasteBlock(t, r0, c0, text, transpose) {
  if (t.derived) return status(L("計算した表には貼り付けられません", "A computed table cannot be pasted into"));
  let lines = text.replace(/\r?\n$/, "").split(/\r?\n/).map((l) => l.split("\t"));
  if (transpose) {
    const w = Math.max(...lines.map((l) => l.length));
    lines = Array.from({ length: w }, (_, j) => lines.map((l) => l[j] ?? ""));
  }
  let cols = gridCols(t);
  remember(t);
  // a line of names pasted at the top of a column table becomes the column titles
  if (t.type === "column" && r0 === 0 && cols[c0].kind === "y" && lines.length > 1 && lines[0].every((s) => s.trim() !== "" && !isNum(s.trim()))) {
    lines[0].forEach((s, i) => { const g = cols[c0].g + i; while (t.groups.length <= g) t.groups.push(""); t.groups[g] = s.trim(); });
    lines = lines.slice(1);
  }
  const width = Math.max(...lines.map((l) => l.length));
  while (gridCols(t).length < c0 + width) t.groups.push("");
  normalize(t);
  cols = gridCols(t);
  lines.forEach((line, i) => line.forEach((s, j) => setCell(t, r0 + i, cols[c0 + j], s.trim())));
  normalize(t); edited(t);
}
/** Paste from the clipboard at the cell that has (or last had) the focus; used by the toolbar. */
export async function pasteFromClipboard(t, transpose) {
  const f = focusCell || { r: 0, c: 0 };
  let text;
  try { text = await navigator.clipboard.readText(); } catch (e) {
    return status(L("クリップボードを読めませんでした。セルを選んで Ctrl+V(入れ替えは Ctrl+Shift+V)を使ってください。", "The clipboard could not be read. Select a cell and press Ctrl+V (Ctrl+Shift+V to transpose)."));
  }
  if (!text) return status(L("クリップボードが空です", "The clipboard is empty"));
  pasteBlock(t, f.r, Math.min(f.c, gridCols(t).length - 1), text, transpose);
  S.render();
  focusAt(f.r, f.c);
}
function gridCols(t) {
  const cols = [];
  if (X_LEAD.has(t.type)) cols.push({ kind: "x" });
  if (t.type === "xy" && t.xFormat === "err") cols.push({ kind: "xerr" });
  else if (ROW_TITLED.has(t.type) || t.showRowTitles) cols.push({ kind: "title" });
  t.groups.forEach((_, g) => { for (let k = 0; k < t.nrep; k++) cols.push({ kind: "y", g, k }); });
  return cols;
}
const getCell = (t, r, col) => (col.kind === "y" ? (t.values[r][col.g][col.k] ?? "") : col.kind === "xerr" ? ((t.xErr || [])[r] ?? "") : (t.rowLabels[r] ?? ""));
function setCell(t, r, col, v) {
  while (t.values.length <= r) { t.values.push([]); t.rowLabels.push(""); }
  normalize(t);
  if (col.kind === "y") t.values[r][col.g][col.k] = v;
  else if (col.kind === "xerr") { t.xErr = t.xErr || []; while (t.xErr.length <= r) t.xErr.push(""); t.xErr[r] = v; } else t.rowLabels[r] = v;
}
function focusAt(r, c) {
  const el = document.querySelector(`table.grid input[data-r="${r}"][data-c="${c}"]`);
  if (el) { el.focus(); el.select(); }
  return !!el;
}
export function renderTable(main, t) {
  if (t.derived && !t.derived.orphan) {
    const src = S.project.tables.find((x) => x.id === t.derived.from);
    if (src && (t.derived.srcRev !== src.rev)) { refreshDerived(t).then((changed) => { if (changed && S.sel && S.sel.id === t.id) S.render(); }); }
  }
  normalize(t);
  if (!t.derived) ensureSpare(t);
  const cols = gridCols(t);
  const redraw = (r, c) => { renderTable(main, t); if (r != null) focusAt(r, c); };
  const lead = cols[0] && cols[0].kind !== "y" ? cols[0].kind : null;

  // header: letters, editable titles, subcolumn labels
  const corner = h("th", { class: "corner", rowspan: 3, title: L("表の形式を変更", "Change the table format"), onclick: () => formatTableDialog(t) },
    h("div", { class: "cap" }, L("表の形式:", "Table format:")), h("div", { class: "kind" }, TYPE_NAME[t.type]));
  const r1 = h("tr", {}, corner), r2 = h("tr", { class: "titles" }), r3 = h("tr", { class: "sub" });
  if (lead === "x") {
    r1.append(h("th", { colspan: t.xFormat === "err" ? 2 : 1 }, "X"));
    r2.append(h("th", { colspan: t.xFormat === "err" ? 2 : 1 }, h("input", { type: "text", value: t.xTitle || "", placeholder: t.type === "survival" ? L("時間の単位(日数など)", "Time (e.g. Days)") : t.xFormat === "dates" ? L("日付", "Date") : t.xFormat === "elapsed" ? L("経過時間", "Elapsed time") : L("X のタイトル", "X Title"), onfocus: () => remember(t), oninput: (e) => { t.xTitle = e.target.value; touch(); } })));
    r3.append(h("th", {}, t.xFormat === "dates" ? L("日付", "Date") : t.xFormat === "elapsed" ? "hh:mm:ss" : "X"));
    if (t.xFormat === "err") r3.append(h("th", {}, L("X の誤差", "X Error")));
  } else if (lead === "title") {
    r1.append(h("th", { rowspan: 3, class: "rowtitle-head" }, t.type === "column" && h("button", { class: "small", title: L("行のタイトルを隠す", "Hide row titles"),
      onclick: () => { t.showRowTitles = false; touch(); redraw(); } }, "×")));
  }
  t.groups.forEach((name, g) => {
    r1.append(h("th", { colspan: t.nrep, class: "set" }, t.type === "contingency" ? L(`転帰 ${letter(g)}`, `Outcome ${letter(g)}`) : t.type === "parts" ? L(`データセット ${letter(g)}`, `Data Set-${letter(g)}`) : t.type === "multiple" ? L(`変数 ${letter(g)}`, `Variable ${letter(g)}`) : L(`群 ${letter(g)}`, `Group ${letter(g)}`)));
    r2.append(h("th", { colspan: t.nrep, class: "set" }, h("input", { type: "text", value: name, placeholder: L("タイトル", "Title"),
      onfocus: () => { fresh = true; },
      "data-title": g,
      oninput: (e) => {
        if (fresh) { remember(t); fresh = false; }
        t.groups[g] = e.target.value;
        edited(t);
        const n = t.groups.length;
        ensureSpare(t);
        if (t.groups.length !== n) { // a spare column appeared or went: redraw, and keep typing where we were
          const pos = e.target.selectionStart;
          redraw();
          const again = document.querySelector(`table.grid thead input[data-title="${g}"]`);
          if (again) { again.focus(); again.setSelectionRange(pos, pos); fresh = false; }
        }
      },
      onpaste: (e) => {
        const txt = e.clipboardData.getData("text");
        if (!txt.includes("\t")) return;
        e.preventDefault();
        remember(t);
        txt.split(/\r?\n/)[0].split("\t").forEach((s, i) => { while (t.groups.length <= g + i) t.groups.push(""); t.groups[g + i] = s.trim(); });
        normalize(t); edited(t); redraw();
      } })));
    const subs = isSummary(t) ? Y_FORMATS[t.yFormat][1] : null;
    for (let k = 0; k < t.nrep; k++) r3.append(h("th", { class: k === 0 ? "set" : null }, subs ? L(SUB_JA[subs[k]] || subs[k], subs[k]) : t.nrep > 1 ? `${letter(g)}:Y${k + 1}` : "Y"));
  });

  const tbody = h("tbody");
  t.values.forEach((_, r) => {
    const tr = h("tr", {}, h("td", { class: "rowno" }, r + 1));
    cols.forEach((col, c) => {
      const v = getCell(t, r, col);
      const numeric = col.kind !== "title" && t.type !== "multiple"; // text is a categorical value in a Multiple-variables table
      const valid = col.kind === "x" ? xIsValid(t, v) : isNum(v);
      const cls = [numeric && !valid ? "bad" : null, col.kind === "y" && isExcluded(v) ? "excluded" : null].filter(Boolean).join(" ");
      tr.append(h("td", { class: [col.kind === "y" ? null : "label", col.kind === "y" && col.k === 0 ? "set" : null].filter(Boolean).join(" ") || null },
        h("input", { type: "text", size: 6, value: v, "data-r": r, "data-c": c, class: cls || null, inputmode: numeric ? "decimal" : null,
          placeholder: col.kind === "title" && r < 3 ? L("タイトル", "Title") : null })));
    });
    tbody.append(tr);
  });
  tbody.addEventListener("focusin", (e) => { if (e.target.dataset.r !== undefined) { focusCell = { r: +e.target.dataset.r, c: +e.target.dataset.c }; fresh = true; } });
  tbody.addEventListener("input", (e) => {
    const el = e.target, r = +el.dataset.r, c = +el.dataset.c, col = cols[c];
    if (fresh) { remember(t); fresh = false; } // one undo step per edited cell
    setCell(t, r, col, el.value);
    el.classList.toggle("bad", col.kind !== "title" && t.type !== "multiple" && !(col.kind === "x" ? xIsValid(t, el.value) : isNum(el.value)));
    el.classList.toggle("excluded", col.kind === "y" && isExcluded(el.value));
    edited(t);
    const spare = t.groups.length;
    ensureSpare(t);
    if (r >= t.values.length - 2 || t.groups.length !== spare) {
      const pos = el.selectionStart;
      redraw(r, c);
      const again = document.activeElement;
      if (again && again.setSelectionRange) again.setSelectionRange(pos, pos);
    }
  });
  tbody.addEventListener("keydown", (e) => {
    const el = e.target;
    if (el.dataset.r === undefined) return;
    const r = +el.dataset.r, c = +el.dataset.c, col = cols[c];
    let to = null;
    const mod = e.ctrlKey || e.metaKey;
    if (mod && (e.key === "z" || e.key === "Z" || e.key === "y" || e.key === "Y")) {
      e.preventDefault();
      return undo(t, e.key === "y" || e.key === "Y" || e.shiftKey);
    }
    if (mod && e.shiftKey && (e.key === "v" || e.key === "V")) transposeNext = true; // the paste event follows
    if (e.key === "Enter") {
      // right to the next subcolumn, or down to the first subcolumn of the next row
      if (col.kind === "y" && t.nrep > 1 && t.type !== "nested") to = e.shiftKey ? (col.k > 0 ? [r, c - 1] : [r - 1, c + t.nrep - 1]) : (col.k < t.nrep - 1 ? [r, c + 1] : [r + 1, c - col.k]);
      else to = [r + (e.shiftKey ? -1 : 1), c];
    } else if (e.key === "ArrowDown") to = [r + 1, c];
    else if (e.key === "ArrowUp") to = [r - 1, c];
    else if (e.key === "ArrowLeft" && el.selectionStart === 0 && el.selectionEnd === 0) to = [r, c - 1];
    else if (e.key === "ArrowRight" && el.selectionStart === el.value.length) to = [r, c + 1];
    if (to && focusAt(to[0], to[1])) e.preventDefault();
  });
  tbody.addEventListener("paste", (e) => {
    const el = e.target;
    if (el.dataset.r === undefined) return;
    const txt = e.clipboardData.getData("text");
    const transpose = transposeNext;
    transposeNext = false;
    if (!/[\t\n]/.test(txt.replace(/\r?\n$/, ""))) return; // a single value: default paste
    e.preventDefault();
    const r0 = +el.dataset.r, c0 = +el.dataset.c;
    pasteBlock(t, r0, c0, txt, transpose);
    redraw(r0, c0);
  });

  if (t.derived) {
    for (const el of tbody.querySelectorAll("input")) el.readOnly = true;
    for (const el of [r2].flatMap((r) => [...r.querySelectorAll("input")])) el.readOnly = true;
  }
  const src = t.derived && S.project.tables.find((x) => x.id === t.derived.from);
  const banner = t.derived && h("div", { class: "derived-banner" },
    h("span", {}, src ? L(`この表は「${src.name}」から計算した結果です(${DERIVE_NAME[t.derived.entry]})。元の表を変えると更新されます。値は直接は変えられません。`,
      `This table is computed from "${src.name}" (${DERIVE_NAME[t.derived.entry]}) and updates when that table changes. Its values cannot be edited.`)
      : L("元の表が削除されたため、この表は更新されません。", "The source table was deleted; this table no longer updates.")),
    t.derived.error && h("div", { class: "error" }, t.derived.error),
    src && h("button", { class: "small", onclick: () => import("./analyze.js").then((m) => m.derivedParameters(t)) }, L("設定を変更...", "Change parameters...")),
    src && h("button", { class: "small", onclick: () => select("table", src.id) }, L("元の表へ", "Go to the source table")));
  put(main, h("div", { class: "sheet-table" }, banner,
    h("div", { class: "grid-wrap" }, h("table", { class: `grid t-${t.type}` }, h("thead", {}, r1, r2, r3), tbody)),
    h("div", { class: "hint" }, {
      column: L("1 列が 1 群です。反復値は縦に並べます。Excel の範囲をそのまま貼り付けできます(先頭行が文字なら列のタイトルになります)。Ctrl+Shift+V で行と列を入れ替えて貼り付け、Ctrl+Z で元に戻せます。", "One column is one group; stack the replicates down each column. A range copied from Excel can be pasted (a first line of text becomes the column titles). Ctrl+Shift+V pastes transposed; Ctrl+Z undoes."),
      xy: L("左端の列に X(数値)、右に各データセットの反復値を副列に入れます。用量反応では X に log(濃度) を入れてください。", "Enter X (numbers) in the first column and the replicates of each data set in its subcolumns. For dose-response data, enter log(concentration) as X."),
      grouped: L("行のタイトルが 1 つ目の要因、列のタイトルが 2 つ目の要因です。各セルに反復値を副列に並べます。", "Row titles define one grouping variable and column titles the other. Replicates go in side-by-side subcolumns."),
      contingency: L("各セルに人数(個数)を入れます。前向き研究・実験では行が処置(上が処置群)、列が転帰(左が「あり」)。症例対照研究では列が症例・対照、行が曝露あり・なしです。", "Enter the number of subjects in each cell. Prospective or experimental studies: rows are treatments (treated on top), columns are outcomes (disease on the left). Case-control studies: columns are cases and controls, rows are exposed and not exposed."),
      survival: L("1 行が 1 人(1 匹)です。X に時間、その群の列に 1(死亡/イベント)か 0(打ち切り)を入れ、ほかの群の列は空けます。群ごとに行を下へ続けて入力します。X が 0 以下の行は使いません。", "One row per subject: the elapsed time as X, and 1 (death/event) or 0 (censored) in the column of its group, leaving the other columns blank. Enter the subjects of each group below the previous group's. Rows with X of zero or less are ignored."),
      parts: L("各行が 1 つの部分(分類)、各列が 1 つの全体です。円グラフは 1 列目を描きます。", "Each row is a part (category) and each column a whole. The pie chart shows the first column."),
      multiple: L("各行が 1 つの観測(個体)、各列が 1 つの変数です。分類は文字(例: WT / KO)でも数でも入れられます。文字の列はカテゴリ変数になります。", "Each row is an observation (subject) and each column a variable. Categories can be text (e.g. WT / KO) or numbers; a text column is a categorical variable."),
      nested: L("列が処置、副列が個体(ラット・教室など)です。各個体の反復値は、その副列に縦に並べます(Enter で下へ進みます)。行の位置に意味はありません。", "Columns are treatments, subcolumns are subjects (rats, classrooms ...). Stack the replicates of each subject down its subcolumn (Enter moves down). The rows do not match anything."),
    }[t.type])));
}

/** Toggle "excluded" on the cell that has (or last had) the focus. */
export function toggleExclude(t) {
  if (t.derived) return status(L("計算した表の値は除外できません。元の表で除外してください。", "Values of a computed table cannot be excluded; exclude them in the source table."));
  const cols = gridCols(t);
  const f = focusCell;
  if (!f || !cols[f.c] || cols[f.c].kind !== "y") return status(L("除外する値のセルを先にクリックしてください", "Click the cell of the value to exclude first"));
  const v = String(getCell(t, f.r, cols[f.c]) ?? "");
  if (v.trim() === "") return status(L("このセルには値がありません", "This cell is empty"));
  remember(t);
  setCell(t, f.r, cols[f.c], isExcluded(v) ? v.replace(/\*\s*$/, "") : `${v.trim()}*`);
  edited(t);
  S.render();
  focusAt(f.r, f.c);
}

export async function exportLongCsv(t) {
  try {
    const res = await api("/api/long_csv", { table: payload(t) });
    download(await res.blob(), `${safeName(t.name)}_long.csv`);
  } catch (err) { status(err.message); }
}

// ---------------------------------------------------------------- Format Data Table
export function formatTableDialog(t) {
  if (t.derived) return status(L("計算した表の形式は変えられません", "The format of a computed table cannot be changed"));
  const st = { type: t.type, nrep: t.nrep, single: t.nrep === 1, showRowTitles: !!t.showRowTitles, titles: t.groups.slice(), drop: new Set(),
    xFormat: t.xFormat || "numbers", xUnit: t.xUnit || "", xOrigin: t.xOrigin || "", yFormat: isSummary(t) ? t.yFormat : "" };
  const build = (key) => {
    if (key === "format") {
      const box = h("div");
      const draw = () => put(box,
        group(L("データ表", "Data table"),
          field(L("表の種類:", "Kind of table:"), selectEl(st.type, ["xy", "column", "grouped"].includes(t.type) ? [["xy", TYPE_NAME.xy], ["column", TYPE_NAME.column, t.nrep > 1], ["grouped", TYPE_NAME.grouped]] : [[t.type, TYPE_NAME[t.type]]], (v) => { st.type = v; draw(); })),
          st.type === "column" && check(L("行のタイトルを表示", "Show row titles"), st.showRowTitles, (v) => { st.showRowTitles = v; }),
          t.nrep > 1 && h("p", { class: "hint" }, L("副列のある表は、列の表には変えられません。", "A table with subcolumns cannot become a Column table."))),
        st.type === "xy" && group("X", radios(st.xFormat, [["numbers", L("数値", "Numbers")], ["err", L("誤差つきの数値", "Numbers with error values")], ["dates", L("日付", "Dates")], ["elapsed", L("経過時間", "Elapsed times")]], (v) => { st.xFormat = v; st.xUnit = X_UNITS[v] ? X_UNITS[v][0][0] : ""; draw(); }),
          X_UNITS[st.xFormat] && field(L("経過時間の単位:", "Units of elapsed time:"), selectEl(st.xUnit || X_UNITS[st.xFormat][0][0], X_UNITS[st.xFormat], (v) => { st.xUnit = v; })),
          st.xFormat === "dates" && field(L("時間 0 の日付(空欄 = 最初の行):", "Date of time zero (blank = first row):"), h("input", { type: "text", value: st.xOrigin || "", placeholder: "2026-01-01", oninput: (e) => { st.xOrigin = e.target.value; } }))),
        ["xy", "grouped"].includes(st.type) && group(L("Y の入力形式", "Y values"), radios(st.yFormat ? "summary" : "raw", [["raw", L("生のデータ(反復値)", "Raw values (replicates)")],
          ["summary", h("span", {}, L("他で計算済みの誤差: ", "Error values calculated elsewhere: "), selectEl(st.yFormat || "mean_sd_n", Object.entries(Y_FORMATS).map(([k, [label]]) => [k, label]), (v) => { st.yFormat = v; draw(); }))]],
          (v) => { st.yFormat = v === "summary" ? (st.yFormat || "mean_sd_n") : ""; draw(); })),
        !SINGLE.has(st.type) && !st.yFormat && group("Y", radios(st.single ? "single" : "rep", [
          ["single", L("各点に 1 つの Y 値を入力してプロットする", "Enter and plot a single Y value for each point")],
          ["rep", h("span", {}, L("反復値を ", "Enter "), h("input", { type: "number", min: 2, max: 52, value: Math.max(2, st.nrep), style: "width:52px",
            onchange: (e) => { st.nrep = Math.min(52, Math.max(2, parseInt(e.target.value, 10) || 2)); st.single = false; } }),
          L(" 個、横に並んだ副列に入力する", " replicate values in side-by-side subcolumns"))]], (v) => { st.single = v === "single"; }),
        h("p", { class: "hint" }, L("副列の数を減らすと、はみ出た副列の値は削除されます。", "Reducing the number of subcolumns deletes the values in the removed subcolumns."))));
      draw();
      return box;
    }
    const list = h("div", { class: "titles-list" });
    const draw = () => put(list, ...st.titles.map((name, i) => h("div", { class: `trow${st.drop.has(i) ? " off" : ""}` }, h("b", {}, letter(i)),
      h("input", { type: "text", value: name, placeholder: L("タイトル", "Title"), disabled: st.drop.has(i), oninput: (e) => { st.titles[i] = e.target.value; } }),
      h("button", { class: "small", title: L("このデータセットを削除(値も消えます)", "Delete this data set (its values too)"),
        onclick: () => { if (st.drop.has(i)) st.drop.delete(i); else st.drop.add(i); draw(); } }, st.drop.has(i) ? L("戻す", "Undo") : "×"))));
    draw();
    return h("div", {}, list, h("p", { class: "hint" }, L("× を押したデータセットは、OK で値ごと削除されます。", "Data sets marked with × are deleted, with their values, when you click OK.")));
  };
  dialog({
    title: L("データ表の形式", "Format Data Table"), width: 520,
    body: tabs([["format", L("表の形式", "Table Format")], ["titles", L("列のタイトル", "Column Titles")]], "format", build),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: "OK", primary: true, onclick: () => {
      const keep = st.titles.map((_, i) => i).filter((i) => !st.drop.has(i));
      remember(t);
      t.groups = keep.map((i) => st.titles[i]);
      t.values = t.values.map((row) => keep.map((i) => row[i] || []));
      t.type = st.type;
      t.nrep = SINGLE.has(st.type) ? 1 : st.yFormat && ["xy", "grouped"].includes(st.type) ? Y_FORMATS[st.yFormat][1].length : (st.single ? 1 : Math.max(2, st.nrep));
      t.yFormat = st.yFormat && ["xy", "grouped"].includes(st.type) ? st.yFormat : undefined;
      if (st.type === "xy" && st.xFormat !== "numbers") { t.xFormat = st.xFormat; t.xUnit = st.xUnit; t.xOrigin = st.xOrigin || undefined; } else { delete t.xFormat; delete t.xUnit; delete t.xOrigin; }
      t.showRowTitles = ROW_TITLED.has(st.type) ? true : st.type === "column" ? st.showRowTitles : false;
      normalize(t); ensureSpare(t); edited(t); S.render();
    } }],
  });
}

// ---------------------------------------------------------------- import
const cellText = (v) => (v === null || v === undefined ? "" : String(v));
const cellIsText = (v) => cellText(v).trim() !== "" && !isNum(cellText(v));
function guessImport(rows) {
  const header = rows.length > 1 && rows[0].some(cellIsText);
  const body = rows.slice(header ? 1 : 0);
  const firstColText = body.length > 0 && rows[0].length > 1 && body.every((r) => cellIsText(r[0]));
  // blank or repeated header cells mean "several replicate columns per group": an XY or grouped layout
  const names = header ? rows[0].slice(1).map((v) => cellText(v).trim()) : [];
  const replicated = names.some((n, i) => i > 0 && (n === "" || n === names[i - 1]));
  return { header, type: firstColText ? "grouped" : replicated ? "xy" : "column", nrep: "" };
}
function gridToTable(rows, opt) {
  const head = opt.header ? rows[0].map((v) => cellText(v).trim()) : null;
  const body = rows.slice(opt.header ? 1 : 0);
  const first = opt.type === "column" ? 0 : 1;
  const width = Math.max(...rows.map((r) => r.length));
  const runs = [];
  const fixed = opt.type === "column" ? 1 : parseInt(opt.nrep, 10) || 0;
  for (let c = first; c < width; c++) {
    const name = head ? head[c] || "" : "";
    const last = runs[runs.length - 1];
    const join = fixed ? last && last.cols.length < fixed : last && head && (name === "" || name === last.name);
    if (join) last.cols.push(c);
    else runs.push({ name, cols: [c] });
  }
  if (!runs.length) throw new Error(L("データの列がありません。", "There are no data columns."));
  const nrep = Math.max(...runs.map((r) => r.cols.length));
  return {
    groups: runs.map((r) => r.name), nrep,
    rowLabels: body.map((r) => (first ? cellText(r[0]) : "")),
    values: body.map((r) => runs.map((run) => Array.from({ length: nrep }, (_, k) => (k < run.cols.length ? cellText(r[run.cols[k]]) : "")))),
    xTitle: head && first ? head[0] : "",
  };
}
async function fileBase64(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

/** A GraphPad Prism file: choose which of its data tables (and info sheets) to bring in. */
async function prismDialog(file) {
  status(L(`${file.name} を読み込み中…`, `Reading ${file.name}...`));
  let out;
  try {
    out = await (await api("/api/import_prism", { name: file.name, data: await fileBase64(file) })).json();
  } catch (err) { return status(L(`読み込めませんでした: ${err.message}`, `Could not import: ${err.message}`)); }
  status("");
  const take = out.tables.map(() => true);
  let infos = out.infos.some((i) => i.constants.some(([, v]) => v) || i.notes);
  const body = h("div", {},
    h("p", { class: "hint" }, L(`Prism ${out.version || ""} のファイルです。データ表だけを読み込みます(Prism の解析とグラフは読み込めないので、TycheStat で作り直してください)。`,
      `A file from Prism ${out.version || ""}. Only the data tables are read (Prism's analyses and graphs cannot be read; redo them in TycheStat).`)),
    out.tables.length ? group(L("読み込むデータ表", "Data tables to import"), h("div", { class: "sets" },
      ...out.tables.map((t, i) => check(`${t.name}  (${TYPE_NAME[t.type]}${t.nrep > 1 ? L(`、副列 ${t.nrep}`, `, ${t.nrep} subcolumns`) : ""}、${L(`${t.groups.length} 列 × ${t.values.length} 行`, `${t.groups.length} columns x ${t.values.length} rows`)})`,
        true, (v) => { take[i] = v; })))) : null,
    out.skipped.length ? group(L("読み込めない表", "Tables that cannot be imported"), h("ul", { class: "notes" },
      ...out.skipped.map((x) => h("li", {}, `${x.name}: ${x.reason}`)))) : null,
    out.infos.length ? check(L("情報シート(定数とメモ)も読み込む", "Also import the Info sheets (constants and notes)"), infos, (v) => { infos = v; }) : null);
  dialog({
    title: L(`${file.name} を読み込む`, `Import ${file.name}`), width: 640, body,
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: L("インポート", "Import"), primary: true, disabled: !out.tables.length, onclick: () => {
      let first = null;
      out.tables.forEach((t, i) => {
        if (!take[i]) return;
        const made = createTable(t.type, { name: t.name, groups: t.groups, nrep: t.nrep, rowLabels: t.rowLabels, values: t.values, xTitle: t.xTitle });
        if (t.showRowTitles) made.showRowTitles = true;
        first = first || made;
      });
      if (infos) {
        out.infos.forEach((info) => S.project.infos.push({ id: uid("i"), name: info.name, tableId: null, constants: info.constants.length ? info.constants : [["", ""]], notes: info.notes }));
      }
      touch();
      if (first) select("table", first.id); else S.render();
      status(L(`${file.name} を読み込みました`, `Imported ${file.name}`));
    } }],
  });
}

export async function importDialog(file) {
  if (/\.(pzfx|pzf|prism)$/i.test(file.name)) return prismDialog(file);
  status(L(`${file.name} を読み込み中…`, `Reading ${file.name}...`));
  let sheets;
  try {
    sheets = (await (await api("/api/import", { name: file.name, data: await fileBase64(file) })).json()).sheets;
  } catch (err) { return status(L(`読み込めませんでした: ${err.message}`, `Could not import: ${err.message}`)); }
  status("");
  let sheet = sheets[0];
  let opt = guessImport(sheet.rows);
  let parsed = null;
  const body = h("div");
  const build = () => {
    let error = null;
    try { parsed = gridToTable(sheet.rows, opt); } catch (err) { parsed = null; error = err.message; }
    const shown = sheet.rows.slice(0, 9);
    const names = parsed ? parsed.groups.map((g, i) => g || L(`群 ${letter(i)}`, `Group ${letter(i)}`)) : [];
    put(body,
      sheets.length > 1 && field(L("シート", "Sheet"), selectEl(sheet.name, sheets.map((x) => [x.name, x.name]), (v) => { sheet = sheets.find((x) => x.name === v); opt = guessImport(sheet.rows); build(); })),
      field(L("表の種類", "Kind of table"), selectEl(opt.type, [["column", L("列(1 列 = 1 群)", "Column (one column per group)")], ["xy", L("XY(左端の列が X)", "XY (first column is X)")],
        ["grouped", L("グループ(左端の列が行のタイトル)", "Grouped (first column holds the row titles)")]], (v) => { opt.type = v; build(); })),
      check(L("1 行目を列のタイトルとして使う", "Use the first row as column titles"), opt.header, (v) => { opt.header = v; build(); }),
      opt.type !== "column" && field(L("1 データセットあたりの副列(反復)の数", "Subcolumns (replicates) per data set"), h("input", { type: "text", inputmode: "numeric", value: opt.nrep,
        placeholder: L("自動(同じ名前・空の見出しが続く列を 1 つのデータセットに)", "Automatic (columns with the same or a blank heading form one data set)"), onchange: (e) => { opt.nrep = e.target.value.trim(); build(); } })),
      h("div", { class: parsed ? "hint" : "error" }, parsed ? L(`読み込み結果: ${names.length} データセット(${names.slice(0, 6).join("、")}${names.length > 6 ? " …" : ""})、副列 ${parsed.nrep}、${parsed.values.length} 行`,
        `Result: ${names.length} data sets (${names.slice(0, 6).join(", ")}${names.length > 6 ? " ..." : ""}), ${parsed.nrep} subcolumn(s), ${parsed.values.length} rows`) : error),
      h("div", { class: "import-preview" }, h("table", {}, h("tbody", {}, ...shown.map((r, i) => h("tr", { class: opt.header && i === 0 ? "head" : null },
        ...r.slice(0, 12).map((v, c) => h("td", { class: opt.type !== "column" && c === 0 ? "lab" : null }, cellText(v)))))))),
      sheet.rows.length > shown.length && h("div", { class: "hint" }, L(`…ほか ${sheet.rows.length - shown.length} 行`, `... and ${sheet.rows.length - shown.length} more rows`)));
  };
  build();
  dialog({
    title: L(`${file.name} を読み込む`, `Import ${file.name}`), width: 680, body,
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: L("インポート", "Import"), primary: true, onclick: () => {
      if (!parsed) return false;
      const base = file.name.replace(/\.[^.]+$/, "");
      const t = createTable(opt.type, { ...parsed, name: sheets.length > 1 ? `${base} - ${sheet.name}` : base });
      select("table", t.id);
      status(L(`${file.name} を読み込みました`, `Imported ${file.name}`));
    } }],
  });
}
