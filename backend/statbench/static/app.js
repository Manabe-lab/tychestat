// TycheStat UI shell: toolbar, navigator, bottom bar, info sheets, project files.
// Five folders in the navigator, sheets linked in families,
// "Analyze" then a parameters dialog, double-click a graph to format it.
import { L, lang, setLang } from "./i18n.js";
import {
  $, h, put, S, SECTIONS, group, newProject, uid, tableOf, analysisOf, graphOf, infoOf, sheetOf, allSheets, familyOf, touch, loadSaved,
  status, select, normalize, api, download, safeName, dialog, menu, menuUnder, payload, usedDatasets,
} from "./core.js";
import { renderTable, newTableDialog, formatTableDialog, toggleExclude, importDialog, exportLongCsv, undo, pasteFromClipboard } from "./table.js";
import { guideDialog } from "./guide.js";
import { renderResults, analyzeDialog, parametersDialog, dataSetsDialog, resolve, refreshNames } from "./analyze.js";
import { startFree } from "./analyze.js";
import { renderLayout, newLayoutDialog, exportLayout } from "./layout.js";
import { renderGraph, newGraphDialog, changeGraphTypeDialog, formatGraphDialog, formatAxesDialog, pairwiseDialog, colorSchemeItems, exportGraph } from "./graph.js";

// ---------------------------------------------------------------- toolbar
function tbtn(label, onclick, title, attrs) {
  return h("button", { title: title || null, onclick, ...(attrs || {}) }, label);
}
function tsec(caption, ...buttons) {
  return h("div", { class: "tsec" }, h("div", { class: "tbtns" }, ...buttons), h("div", { class: "tcap" }, caption));
}
function currentTable() {
  const s = sheetOf(S.sel);
  if (!s) return null;
  return S.sel.kind === "table" ? s : tableOf(s.tableId);
}
function renderToolbar() {
  const kind = S.sel && S.sel.kind;
  const sheet = sheetOf(S.sel);
  const t = currentTable();
  const secs = [
    tsec(L("ファイル", "File"),
      tbtn(L("新規", "New"), () => newProjectFlow(), L("新しいプロジェクト", "New project")),
      tbtn(L("開く", "Open"), () => $("fileOpen").click()),
      tbtn(L("保存", "Save"), saveProject, L("プロジェクトを .sbj ファイルとして保存", "Save the project as a .sbj file"))),
    tsec(L("シート", "Sheet"),
      tbtn(L("新規 ▾", "New ▾"), (e) => menuUnder(e.currentTarget, newSheetItems())),
      tbtn(L("名前の変更", "Rename"), () => renameSheet(S.sel), "F2", { disabled: !sheet }),
      tbtn(L("削除", "Delete"), () => deleteSheetFlow(S.sel), L("シートを削除", "Delete Sheet(s)"), { disabled: !sheet, class: "danger" })),
    tsec(L("解析", "Analysis"),
      tbtn(L("解析 (Analyze)", "Analyze"), () => analyzeDialog(t), L("データを解析する", "Analyze data"), { disabled: !t, class: "primary" }),
      tbtn(L("解析ガイド", "Advisor"), () => guideDialog(), L("実験の形から解析を選ぶ(Analysis Advisor)", "Choose an analysis from the shape of the experiment"))),
  ];
  secs.push(tsec(L("計画", "Planning"),
    tbtn(L("検出力", "Power"), () => startFree("power"), L("サンプルサイズと検出力を計算する(データ表は使いません)", "Sample size and power (no data table is needed)"))));
  if (kind === "table") {
    secs.push(tsec(L("元に戻す", "Undo"),
      tbtn("↶", () => undo(sheet, false), L("元に戻す (Ctrl+Z)", "Undo (Ctrl+Z)")),
      tbtn("↷", () => undo(sheet, true), L("やり直す (Ctrl+Y)", "Redo (Ctrl+Y)"))));
    secs.push(tsec(L("クリップボード", "Clipboard"),
      tbtn(L("貼り付け ▾", "Paste ▾"), (e) => menuUnder(e.currentTarget, [
        [L("データを貼り付け  Ctrl+V", "Paste Data  Ctrl+V"), () => pasteFromClipboard(sheet, false)],
        [L("行と列を入れ替えて貼り付け  Ctrl+Shift+V", "Paste Data Transposed  Ctrl+Shift+V"), () => pasteFromClipboard(sheet, true)]]))));
    secs.push(tsec(L("変更", "Change"),
      tbtn(L("表の形式", "Table Format"), () => formatTableDialog(sheet)),
      tbtn(L("除外", "Exclude"), () => toggleExclude(sheet), L("選んだ値を解析とグラフから除外する(もう一度押すと戻す)", "Exclude the selected value from analyses and graphs (toggle)"))));
    secs.push(tsec(L("インポート", "Import"), tbtn(L("ファイルを読み込む", "Import file"), () => $("fileImport").click())));
  } else if (kind === "analysis") {
    secs.push(tsec(L("変更", "Change"),
      tbtn(L("解析パラメータ", "Analysis parameters"), () => parametersDialog(sheet), L("解析パラメータを変更する", "Change analysis parameters")),
      tbtn(L("解析するデータ", "Data analyzed"), () => dataSetsDialog(sheet), L("解析するデータセットを変更する", "Change which data sets are analyzed"), { disabled: !tableOf(sheet.tableId) })));
  } else if (kind === "graph") {
    secs.push(tsec(L("変更", "Change"),
      tbtn(L("グラフの種類", "Graph Type"), () => changeGraphTypeDialog(sheet), L("グラフの種類を変更", "Change Graph Type")),
      tbtn(L("軸の書式", "Format Axes"), () => formatAxesDialog(sheet)),
      tbtn(L("グラフの書式", "Format Graph"), () => formatGraphDialog(sheet)),
      tbtn(L("配色 ▾", "Color Scheme ▾"), (e) => menuUnder(e.currentTarget, colorSchemeItems(sheet)))));
    secs.push(tsec(L("描画", "Draw"),
      tbtn(L("対比較の線 ✱", "Pairwise Comparisons ✱"), () => pairwiseDialog(sheet), L("解析結果の有意差を線と記号でグラフに描く", "Draw lines and asterisks for the comparisons of an analysis"))));
  }
  if (!kind) secs.push(tsec(L("インポート", "Import"), tbtn(L("ファイルを読み込む", "Import file"), () => $("fileImport").click())));
  if (S.meta.downloads) {
    secs.push(tsec(L("配布", "Get the app"), tbtn(L("ダウンロード", "Download"), () => downloadsDialog(),
      L("Windows / macOS 用のインストール版をダウンロードする", "Download the installable version for Windows / macOS"))));
  }
  secs.push(tsec(L("エクスポート", "Export"),
    tbtn(L("エクスポート ▾", "Export ▾"), (e) => menuUnder(e.currentTarget, exportItems()), null, { disabled: !sheet }),
    tbtn(L("ノートブック", "Notebook"), exportNotebook, L("全解析とグラフを再実行できる Jupyter ノートブックを書き出す", "Write a Jupyter notebook that re-runs every analysis and graph"))));
  secs.push(tsec(L("ヘルプ", "Help"), tbtn(L("マニュアル", "Manual"), () => window.open(L("manual/index.html", "manual/en/index.html"), "_blank", "noopener"),
    L("使い方のマニュアルを新しいタブで開く", "Open the manual in a new tab"))));
  put($("toolbar"),
    h("div", { class: "brand" }, h("img", { src: "logo-mark.png", alt: "" }), "TycheStat"),
    ...secs,
    h("span", { class: "spacer" }),
    h("span", { id: "status", class: "status" }),
    h("button", { class: "lang", title: lang === "ja" ? "Show the interface in English (the page reloads; your project is kept)" : "画面を日本語で表示します(ページを読み込み直します。プロジェクトはそのままです)",
      onclick: () => setLang(lang === "ja" ? "en" : "ja") }, lang === "ja" ? "English" : "日本語"));
}
function newSheetItems() {
  const t = currentTable();
  return [
    [L("新しいデータ表とグラフ...", "New Data Table With Graph..."), () => newTableDialog()],
    [L("新しい情報シート...", "New Info..."), () => newInfo()],
    [L("新しい解析...", "New Analysis..."), () => analyzeDialog(t), !t],
    [L("解析ガイド...", "Analysis Advisor..."), () => guideDialog()],
    [L("サンプルサイズと検出力...", "Sample size and power..."), () => startFree("power")],
    [L("既存データの新しいグラフ...", "New Graph of Existing Data..."), () => newGraphDialog(t), !t],
    [L("新しいレイアウト...", "New Layout..."), () => newLayoutDialog()],
  ];
}
function exportItems() {
  const s = sheetOf(S.sel);
  if (!s) return [];
  if (S.sel.kind === "graph") return ["svg", "pdf", "png"].map((f) => [`${L("グラフを書き出す", "Export graph")} (${f.toUpperCase()})`, () => exportGraph(s, f)]);
  if (S.sel.kind === "layout") return ["pdf", "svg", "png"].map((f) => [`${L("レイアウトを書き出す", "Export layout")} (${f.toUpperCase()})`, () => exportLayout(s, f)]);
  if (S.sel.kind === "table") return [[L("縦持ち CSV(1 行 1 測定値)", "Long-format CSV (one value per line)"), () => exportLongCsv(s)]];
  if (S.sel.kind === "analysis") return [[L("結果をタブ区切りテキストでコピー", "Copy results as tab-separated text"), () => document.querySelector("#copyResults")?.click()]];
  return [[L("この種類のシートは書き出せません", "This kind of sheet cannot be exported"), () => {}, true]];
}

// ---------------------------------------------------------------- downloads (server installs only)
async function downloadsDialog() {
  let files = [];
  try { files = (await (await fetch("/api/downloads")).json()).files; } catch (e) { /* shown as empty */ }
  const mb = (n) => `${(n / 1048576).toFixed(0)} MB`;
  const label = { installer: L("インストーラ(おすすめ)", "Installer (recommended)"), portable: L("ポータブル版(インストール不要)", "Portable (no installation)"), app: L("アプリ", "App") };
  const section = (platform, title, help) => {
    const list = files.filter((f) => f.platform === platform);
    if (!list.length) return null;
    return group(title, ...list.map((f) => h("div", { class: "dl-row" },
      h("a", { class: "dl-link", href: `downloads/${encodeURIComponent(f.name)}`, download: f.name }, f.name),
      h("span", { class: "hint" }, ` ${label[f.kind] || ""} — ${mb(f.size)}`),
      h("div", { class: "dl-sha" }, `SHA-256: ${f.sha256}`))), h("ul", { class: "notes" }, ...help.map((t) => h("li", {}, t))));
  };
  dialog({
    title: L("TycheStat のダウンロード", "Download TycheStat"), width: 640,
    body: files.length ? h("div", {},
      h("p", { class: "hint" }, L("自分の PC にインストールして使える版です。Python は同梱しているので、ほかに何も入れずに動きます。",
        "Versions to install on your own computer. Python is included, so nothing else needs to be installed.")),
      section("windows", "Windows", [
        L("インストーラは管理者権限なしで入ります。署名していないため、初回は SmartScreen の警告が出ます(「詳細情報」→「実行」)。", "The installer needs no administrator rights. It is not signed, so SmartScreen warns the first time (More info -> Run anyway)."),
        L("ポータブル版は zip を展開して TycheStat.bat を実行します(展開前に zip のプロパティで「許可する」にチェック)。", "Portable: unzip and run TycheStat.bat (tick Unblock in the zip's Properties first).")]),
      section("macos", L("macOS(Apple シリコン、macOS 12 以降)", "macOS (Apple silicon, macOS 12 or later)"), [
        L("zip を展開して TycheStat.app を「アプリケーション」へ移します。", "Unzip and move TycheStat.app to Applications."),
        L("署名していないため、初回だけターミナルで xattr -dr com.apple.quarantine /Applications/TycheStat.app を実行してください。", "It is not signed: once, run xattr -dr com.apple.quarantine /Applications/TycheStat.app in Terminal.")]),
      section("other", L("そのほか", "Other"), []),
      h("p", { class: "hint" }, L("R を使う機能(Tukey / Dunnett の一部、混合効果モデル、F 検定)は、R を入れて同梱の tools/install_r_packages.R を実行すると使えます。",
        "R-based features (some Tukey / Dunnett tests, mixed-effects models, the F test) need R and the packages from the included tools/install_r_packages.R.")))
      : h("p", {}, L("ダウンロードできるファイルがありません。", "There are no files to download.")),
  });
}

// ---------------------------------------------------------------- navigator
const collapsed = new Set();
const ICON = { table: "▦", info: "ⓘ", analysis: "▤", graph: "◔", layout: "▢" };
function listOf(kind) {
  return { table: S.project.tables, info: S.project.infos, analysis: S.project.analyses, graph: S.project.graphs, layout: S.project.layouts || [] }[kind];
}
function renameSheet(sel) {
  const s = sheetOf(sel);
  if (!s) return;
  const row = document.querySelector(`#nav .item[data-id="${s.id}"] .name`);
  if (!row) return;
  const inp = h("input", { type: "text", value: s.name });
  const done = (ok) => {
    if (ok && inp.value.trim()) { s.name = inp.value.trim(); s.customName = true; refreshNames(); touch(); }
    S.render();
  };
  inp.addEventListener("keydown", (e) => { if (e.key === "Enter") done(true); if (e.key === "Escape") done(false); e.stopPropagation(); });
  inp.addEventListener("blur", () => done(true));
  inp.addEventListener("click", (e) => e.stopPropagation());
  put(row, inp);
  inp.focus(); inp.select();
}
function deleteSheet(sel) {
  const p = S.project;
  if (sel.kind === "table") {
    p.tables = p.tables.filter((t) => t.id !== sel.id);
    p.tables.forEach((t) => { if (t.derived && t.derived.from === sel.id) t.derived.orphan = true; }); // computed tables keep their last values
    p.analyses = p.analyses.filter((a) => a.tableId !== sel.id);
    const gone = new Set(p.graphs.filter((g) => g.tableId === sel.id).map((g) => g.id));
    p.graphs = p.graphs.filter((g) => g.tableId !== sel.id);
    (p.layouts || []).forEach((l) => { l.slots = l.slots.map((x) => (gone.has(x) ? null : x)); });
    p.infos.forEach((i) => { if (i.tableId === sel.id) i.tableId = null; });
  } else if (sel.kind === "analysis") {
    p.analyses = p.analyses.filter((a) => a.id !== sel.id);
    p.graphs = p.graphs.filter((g) => !(g.fromResult && g.analysisId === sel.id)); // a graph of the result goes with it
    p.graphs.forEach((g) => { if (g.analysisId === sel.id) g.analysisId = null; });
  } else if (sel.kind === "graph") {
    p.graphs = p.graphs.filter((g) => g.id !== sel.id);
    (p.layouts || []).forEach((l) => { l.slots = l.slots.map((x) => (x === sel.id ? null : x)); });
  } else if (sel.kind === "layout") p.layouts = (p.layouts || []).filter((l) => l.id !== sel.id);
  else if (sel.kind === "info") p.infos = p.infos.filter((g) => g.id !== sel.id);
  touch();
  if (S.sel && S.sel.id === sel.id) S.sel = allSheets()[0] || null;
  S.history = S.history.filter((x) => sheetOf(x));
  S.render();
}
function deleteSheetFlow(sel) {
  const s = sheetOf(sel);
  if (!s) return;
  const linked = sel.kind === "table" ? S.project.analyses.filter((a) => a.tableId === s.id).length + S.project.graphs.filter((g) => g.tableId === s.id).length : 0;
  dialog({
    title: L("シートの削除", "Delete Sheet(s)"), width: 440,
    body: h("p", {}, L(`「${s.name}」を削除します。`, `Delete "${s.name}".`),
      linked ? L(` このデータ表の解析とグラフ ${linked} 件も削除されます。`, ` Its ${linked} linked analyses and graphs are deleted too.`) : "",
      L(" 元に戻せません。", " This cannot be undone.")),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: L("削除", "Delete"), primary: true, onclick: () => deleteSheet(sel) }],
  });
}
function navItem(kind, obj, family) {
  const cls = ["item"];
  if (S.sel && S.sel.kind === kind && S.sel.id === obj.id) cls.push("sel");
  else if (family.has(obj.id)) cls.push("fam");
  const el = h("div", { class: cls.join(" "), "data-id": obj.id, title: obj.name, onclick: () => select(kind, obj.id),
    ondblclick: () => renameSheet({ kind, id: obj.id }),
    oncontextmenu: (e) => {
      e.preventDefault();
      menu(e.clientX, e.clientY, [
        [L("シート名の変更  F2", "Rename Sheet  F2"), () => { select(kind, obj.id); renameSheet({ kind, id: obj.id }); }],
        null,
        [L("シートの削除...", "Delete Sheet(s)..."), () => deleteSheetFlow({ kind, id: obj.id })],
      ]);
    } }, h("span", { class: "ico" }, ICON[kind]), h("span", { class: "name" }, obj.name));
  if (kind === "graph") {
    el.draggable = true;
    el.addEventListener("dragstart", (e) => { e.dataTransfer.setData("text/x-tychestat-graph", obj.id); e.dataTransfer.effectAllowed = "copy"; });
  }
  return el;
}
function renderNav() {
  const family = familyOf(S.sel);
  const t = currentTable();
  const adders = {
    table: [L("新しいデータ表...", "New Data Table..."), () => newTableDialog()],
    info: [L("新しい情報シート...", "New Info..."), () => newInfo()],
    analysis: [L("新しい解析...", "New Analysis..."), () => (t ? analyzeDialog(t) : status(L("先にデータ表を作ってください", "Create a data table first")))],
    graph: [L("新しいグラフ...", "New Graph..."), () => (t ? newGraphDialog(t) : status(L("先にデータ表を作ってください", "Create a data table first")))],
    layout: [L("新しいレイアウト...", "New Layout..."), () => newLayoutDialog()],
  };
  const folders = SECTIONS.map(([kind, , label]) => {
    const open = !collapsed.has(kind);
    return h("div", { class: "folder" },
      h("div", { class: "fhead", onclick: () => { if (open) collapsed.add(kind); else collapsed.delete(kind); renderNav(); } },
        h("span", { class: "chev" }, open ? "▾" : "▸"), label),
      open && listOf(kind).map((o) => navItem(kind, o, family)),
      open && h("div", { class: "adder", onclick: adders[kind][1] }, "⊕ ", adders[kind][0]));
  });
  // the family of the current sheet: its data table, then what was made from it
  const fam = [];
  if (t) {
    fam.push(navItem("table", t, new Set()));
    S.project.analyses.filter((a) => a.tableId === t.id).forEach((a) => fam.push(h("div", { class: "indent" }, navItem("analysis", a, new Set()))));
    S.project.graphs.filter((g) => g.tableId === t.id).forEach((g) => fam.push(navItem("graph", g, new Set())));
    S.project.infos.filter((i) => i.tableId === t.id).forEach((i) => fam.push(navItem("info", i, new Set())));
  }
  put($("nav"), h("div", { class: "folders" }, folders),
    h("div", { class: "family" }, h("div", { class: "fhead" }, L("ファミリー", "Family")), fam.length ? fam : h("div", { class: "hint" }, L("(なし)", "(none)"))));
}

// ---------------------------------------------------------------- bottom bar
function renderBottom() {
  const sheets = allSheets();
  const idx = S.sel ? sheets.findIndex((s) => s.kind === S.sel.kind && s.id === S.sel.id) : -1;
  const go = (d) => { const n = sheets[(idx + d + sheets.length) % sheets.length]; if (n) select(n.kind, n.id); };
  const picker = h("select", { onchange: (e) => { const [k, id] = e.target.value.split("|"); select(k, id); } },
    ...SECTIONS.filter(([k]) => k !== "layout").map(([kind, , label]) => listOf(kind).length && h("optgroup", { label },
      ...listOf(kind).map((o) => h("option", { value: `${kind}|${o.id}` }, o.name)))));
  if (S.sel) picker.value = `${S.sel.kind}|${S.sel.id}`;
  put($("bottom"),
    h("button", { title: L("ナビゲータを表示 / 隠す", "Show / hide the Navigator"), onclick: () => { document.body.classList.toggle("nonav"); } }, "☰"),
    h("button", { title: L("前のシート", "Previous sheet"), disabled: sheets.length < 2, onclick: () => go(-1) }, "◀"),
    h("button", { title: L("次のシート", "Next sheet"), disabled: sheets.length < 2, onclick: () => go(1) }, "▶"),
    h("button", { title: L("直前に見ていたシートへ戻る", "Go back to the previously viewed sheet"), disabled: !S.history.length,
      onclick: () => { const prev = S.history.pop(); const cur = S.sel; S.sel = prev; if (cur) S.history.push(cur); S.history = S.history.slice(-1); S.render(); } }, "⇄"),
    picker,
    h("span", { class: "spacer" }),
    h("span", { class: "hint" }, `TycheStat ${S.meta.version || ""}`),
    h("button", { title: L("縮小", "Zoom out"), onclick: () => zoom(-1) }, "−"),
    h("button", { title: L("拡大", "Zoom in"), onclick: () => zoom(1) }, "+"));
}
function zoom(d) {
  S.zoom = Math.min(3, Math.max(0.5, (S.zoom || 1) * (d > 0 ? 1.15 : 1 / 1.15)));
  S.render();
}

// ---------------------------------------------------------------- info sheets
function newInfo() {
  const t = currentTable();
  const i = { id: uid("i"), name: L(`プロジェクト情報 ${S.project.infos.length + 1}`, `Project info ${S.project.infos.length + 1}`), tableId: t ? t.id : null,
    constants: [[L("実験日", "Experiment Date"), ""], [L("実験 ID", "Experiment ID"), ""], [L("ノート ID", "Notebook ID"), ""], [L("プロジェクト", "Project"), ""], [L("実験者", "Experimenter"), ""], [L("プロトコル", "Protocol"), ""]],
    notes: "" };
  S.project.infos.push(i);
  touch();
  select("info", i.id);
}
function renderInfo(main, info) {
  const rows = h("tbody");
  const draw = () => put(rows, ...info.constants.map((c, r) => h("tr", {},
    h("td", {}, h("input", { type: "text", value: c[0], oninput: (e) => { c[0] = e.target.value; touch(); } })),
    h("td", {}, h("input", { type: "text", value: c[1], oninput: (e) => { c[1] = e.target.value; touch(); } })),
    h("td", {}, h("button", { class: "small", title: L("この行を削除", "Delete this row"), onclick: () => { info.constants.splice(r, 1); touch(); draw(); } }, "×")))));
  draw();
  put(main, h("div", { class: "info" },
    h("div", { class: "info-left" },
      h("table", { class: "consts" }, h("thead", {}, h("tr", {}, h("th", {}, L("定数", "Constant")), h("th", {}, L("値", "Value")), h("th", {}))), rows),
      h("button", { class: "small", onclick: () => { info.constants.push(["", ""]); touch(); draw(); } }, L("+ 行を追加", "+ Add row"))),
    h("div", { class: "info-right" }, h("div", { class: "fhead" }, L("ノート", "Notes")),
      h("textarea", { value: info.notes || "", placeholder: L("実験の記録やメモを書きます。", "Write notes about the experiment here."), oninput: (e) => { info.notes = e.target.value; touch(); } }))));
}

// ---------------------------------------------------------------- sheet area
function renderMain() {
  const main = $("main");
  main.style.setProperty("--zoom", S.zoom || 1);
  const s = sheetOf(S.sel);
  if (!s) {
    return put(main, h("div", { class: "empty" },
      h("img", { class: "logo", src: "logo.png", alt: "TycheStat" }),
      h("p", {}, L("データ表を作って始めます。", "Start by creating a data table.")),
      h("button", { class: "primary", onclick: () => newTableDialog() }, L("新しいデータ表とグラフ...", "New Data Table With Graph...")),
      h("button", { onclick: () => guideDialog() }, L("どの解析を使うか迷ったら: 解析ガイド...", "Not sure which analysis? Analysis Advisor...")),
      h("p", { class: "hint" }, L("Excel / CSV / Prism (.pzfx) のファイルは、この画面にドロップしても読み込めます。", "Excel, CSV and Prism (.pzfx) files can also be dropped onto this window."))));
  }
  if (S.sel.kind === "table") return renderTable(main, s);
  if (S.sel.kind === "analysis") return renderResults(main, s);
  if (S.sel.kind === "graph") return renderGraph(main, s);
  if (S.sel.kind === "info") return renderInfo(main, s);
  if (S.sel.kind === "layout") return renderLayout(main, s);
}
S.render = () => {
  refreshNames();
  renderToolbar();
  renderNav();
  renderBottom();
  renderMain();
};

// ---------------------------------------------------------------- project files
function migrate(obj) {
  const p = { ...newProject(), ...obj };
  p.infos = p.infos || [];
  p.layouts = p.layouts || [];
  p.tables.forEach((t) => { t.rev = t.rev || 0; t.rowLabels = t.rowLabels || []; normalize(t); });
  // projects saved before the current interface kept the backend "kind" on each analysis
  const old = { two_group: "ttests", one_way: "oneway", rm_one_way: "oneway", two_way_anova: "twoway", rm_two_way: "twoway", nonlinear: "nonlin", linear_regression: "linreg" };
  p.analyses.forEach((a) => {
    if (!a.entry) { a.entry = old[a.kind] || a.kind; a.options = {}; a.result = null; a.key = null; a.datasets = null; }
  });
  p.graphs.forEach((g) => { if (g.typeChosen === undefined) g.typeChosen = true; g.spec = g.spec || {}; });
  p.format = 2;
  return p;
}
function openProject(obj) {
  if (!obj || !Array.isArray(obj.tables)) throw new Error(L("TycheStat のプロジェクトファイルではありません。", "This is not a TycheStat project file."));
  S.project = migrate(obj);
  S.sel = allSheets()[0] || null;
  S.history = [];
  touch();
  S.render();
}
function newProjectFlow() {
  const start = () => { S.project = newProject(); S.sel = null; S.history = []; touch(); S.render(); newTableDialog(); };
  if (!S.project.tables.length) return start();
  dialog({ title: L("新しいプロジェクト", "New project"), width: 440,
    body: h("p", {}, L("今のプロジェクトを閉じて、新しいプロジェクトを始めます。保存していない変更は失われます。", "The current project is closed and a new one is started. Unsaved changes are lost.")),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: L("新しいプロジェクトを始める", "Start a new project"), primary: true, onclick: start }] });
}
function saveProject() {
  download(new Blob([JSON.stringify(S.project, null, 1)], { type: "application/json" }), `${safeName(S.project.name)}.sbj`);
  status(L("プロジェクトを保存しました(ダウンロード先を確認してください)", "Project saved (see your downloads folder)"));
}
async function exportNotebook() {
  try {
    const p = S.project;
    const slim = {
      name: p.name,
      tables: p.tables.map((t) => ({ id: t.id, name: t.name, ...payload(t) })),
      analyses: p.analyses.map((a) => {
        const t = tableOf(a.tableId);
        if (!t) { // an analysis without a data table (sample size and power)
          try { const r = resolve(a, t); return { id: a.id, name: a.name, tableId: null, kind: r.kind, options: r.options, datasets_in_table: null }; } catch (e) { return null; }
        }
        try {
          const r = resolve(a, t);
          const used = usedDatasets(t);
          const sub = r.datasets.length === used.length ? null : r.datasets.map((i) => used.indexOf(i));
          return { id: a.id, name: a.name, tableId: a.tableId, kind: r.kind, options: r.options, datasets_in_table: sub };
        } catch (e) { return null; }
      }).filter(Boolean),
      graphs: p.graphs.filter((g) => !g.fromResult).map((g) => ({ id: g.id, name: g.name, tableId: g.tableId, analysisId: g.analysisId, spec: g.spec })),
    };
    const res = await api("/api/notebook", { project: slim });
    download(await res.blob(), `${safeName(p.name)}.ipynb`);
    status(L("ノートブックを書き出しました", "Notebook written"));
  } catch (err) { status(err.message); }
}

$("fileOpen").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  try { openProject(JSON.parse(await file.text())); status(L(`${file.name} を開きました`, `Opened ${file.name}`)); } catch (err) { status(L(`開けませんでした: ${err.message}`, `Could not open: ${err.message}`)); }
});
$("fileImport").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) importDialog(f); });
window.addEventListener("dragover", (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes("Files")) e.preventDefault(); });
window.addEventListener("drop", (e) => {
  const f = e.dataTransfer && e.dataTransfer.files[0];
  if (!f) return;
  e.preventDefault();
  if (/\.(sbj|json)$/i.test(f.name)) f.text().then((txt) => openProject(JSON.parse(txt))).catch((err) => status(err.message));
  else importDialog(f);
});
window.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  if ((e.ctrlKey || e.metaKey) && /^[zZyY]$/.test(e.key) && S.sel && S.sel.kind === "table" && !document.querySelector("dialog[open]") && !/^(INPUT|TEXTAREA|SELECT)$/.test(tag)) {
    e.preventDefault();
    return undo(sheetOf(S.sel), /[yY]/.test(e.key) || e.shiftKey);
  }
  if (e.key === "F2" && S.sel && !document.querySelector("dialog[open]")) { e.preventDefault(); renameSheet(S.sel); }
});

async function start() {
  try { S.meta = await (await fetch("/api/meta")).json(); } catch (e) { /* shown below */ }
  S.project = newProject();
  const saved = loadSaved();
  if (saved && Array.isArray(saved.tables)) {
    try { openProject(saved); return; } catch (e) { /* start fresh */ }
  }
  S.render();
  // No dialog at the start: the empty screen offers both a new table and the Analysis Advisor.
  if (!S.meta.version) status(L("サーバに接続できません", "Cannot reach the server"));
}
start();
