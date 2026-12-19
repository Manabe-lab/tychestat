// The Analysis Advisor ("解析ガイド"): a few questions about the experiment narrow down cards, each
// naming one analysis with its table, steps, assumptions and what to report. "Open an example" builds
// a sample table and opens the analysis' parameters; "Go to this analysis" uses the current table when
// it is of the right kind, or makes an empty one. Each card cites its source; additions are marked.
import { L } from "./i18n.js";
import { h, put, S, status, select, sheetOf, usedDatasets, dialog } from "./core.js";
import { createTable, SAMPLES } from "./table.js";
import { startAnalysis } from "./analyze.js";
import { startFree } from "./analyze.js";
import { CARDS_REGMETA, FIG_REGMETA } from "./guide_regmeta.js";

// ---------------------------------------------------------------- thumbnails (points + mean, as a scatter dot plot)
const W = 150, H = 96, X0 = 18, Y0 = 84;
const axes = `<line class="ax" x1="${X0}" y1="8" x2="${X0}" y2="${Y0}"/><line class="ax" x1="${X0}" y1="${Y0}" x2="${W - 6}" y2="${Y0}"/>`;
const svg = (body, noAxes) => `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true">${noAxes ? "" : axes}${body}</svg>`;
const col = (x, ys, cls = "b1") => {
  const m = ys.reduce((a, b) => a + b, 0) / ys.length;
  const sd = Math.sqrt(ys.reduce((a, b) => a + (b - m) ** 2, 0) / (ys.length - 1));
  return ys.map((y, i) => `<circle class="${cls}" cx="${x + ((i % 3) - 1) * 5.5}" cy="${Y0 - y}" r="3"/>`).join("") +
    `<line class="er" x1="${x - 10}" y1="${Y0 - m}" x2="${x + 10}" y2="${Y0 - m}"/><line class="er" x1="${x}" y1="${Y0 - m - sd}" x2="${x}" y2="${Y0 - m + sd}"/>`;
};
const pairs = (n, xa, xb) => Array.from({ length: n }, (_, i) => { const a = 22 + i * 9, b = a + 10 + (i % 2) * 6; return `<line class="gl" x1="${xa}" y1="${Y0 - a}" x2="${xb}" y2="${Y0 - b}"/><circle class="pt" cx="${xa}" cy="${Y0 - a}" r="2.2"/><circle class="pt" cx="${xb}" cy="${Y0 - b}" r="2.2"/>`; }).join("");
const dots = (pts, cls = "b1") => pts.map(([x, y]) => `<circle class="${cls}" cx="${x}" cy="${Y0 - y}" r="2.6"/>`).join("");
const FIG = {
  one: () => svg(col(62, [38, 44, 50, 41, 47, 52]) + `<line class="ax" stroke-dasharray="3 3" x1="${X0}" y1="${Y0 - 30}" x2="${W - 6}" y2="${Y0 - 30}"/>`),
  two: () => svg(col(55, [26, 32, 36, 40, 30, 38]) + col(105, [46, 54, 60, 50, 64, 58], "b2")),
  paired: () => svg(pairs(5, 45, 115)),
  many: () => svg(col(36, [22, 28, 32, 26, 34]) + col(72, [44, 50, 56, 48, 52], "b2") + col(108, [32, 38, 42, 36, 30], "b3") + col(136, [56, 62, 66, 60, 58], "b4")),
  rm: () => svg([0, 1, 2, 3].map((k) => { const ys = [20 + k * 6, 34 + k * 7, 44 + k * 8]; return `<polyline fill="none" class="gl" points="${ys.map((y, i) => `${32 + i * 46},${Y0 - y}`).join(" ")}"/>` + ys.map((y, i) => `<circle class="pt" cx="${32 + i * 46}" cy="${Y0 - y}" r="2.2"/>`).join(""); }).join("")),
  twoway: () => svg(col(34, [24, 30, 28, 34]) + col(54, [36, 42, 46, 40], "b2") + col(96, [28, 32, 36, 30]) + col(116, [56, 62, 66, 60], "b2")),
  twowayrm: () => svg(`<polyline fill="none" class="l1" stroke-width="1.8" points="32,${Y0 - 22} 78,${Y0 - 34} 124,${Y0 - 40}"/><polyline fill="none" class="l2" stroke-width="1.8" points="32,${Y0 - 24} 78,${Y0 - 50} 124,${Y0 - 68}"/>`),
  nested: () => svg([0, 1, 2].map((k) => [0, 1, 2, 3].map((i) => `<circle class="b${k + 1}" cx="${32 + k * 12}" cy="${Y0 - (18 + k * 6 + i * 5)}" r="2"/><circle class="b${k + 1}" cx="${94 + k * 12}" cy="${Y0 - (38 + k * 5 + i * 5)}" r="2"/>`).join("")).join("")),
  multi: () => svg([0, 1, 2, 3].map((k) => col(30 + k * 30, [16 + ((k * 17) % 30), 22 + ((k * 17) % 30), 19 + ((k * 17) % 30)]) + col(42 + k * 30, [26 + ((k * 23) % 30), 32 + ((k * 23) % 30), 29 + ((k * 23) % 30)], "b2")).join("")),
  contingency: () => svg(`<rect class="b4" x="40" y="${Y0 - 70}" width="28" height="22"/><rect class="b1" x="40" y="${Y0 - 48}" width="28" height="48"/><rect class="b4" x="92" y="${Y0 - 70}" width="28" height="46"/><rect class="b1" x="92" y="${Y0 - 24}" width="28" height="24"/>`),
  mcnemar: () => svg([[0, 0, "a", 0], [1, 0, "b", 1], [0, 1, "c", 1], [1, 1, "d", 0]].map(([i, j, t, on]) => `<rect x="${44 + i * 32}" y="${18 + j * 32}" width="30" height="30" rx="3" ${on ? 'class="b2"' : 'fill="none" class="gl"'}/><text class="tx" x="${56 + i * 32}" y="${37 + j * 32}">${t}</text>`).join(""), true),
  gof: () => svg(`<circle cx="75" cy="48" r="38" class="b1"/><path class="b2" d="M75 48 L75 10 A38 38 0 0 1 113 48 Z"/><path class="b3" d="M75 48 L113 48 A38 38 0 0 1 75 86 Z"/><path class="b4" d="M75 48 L75 86 A38 38 0 0 1 49 76 Z"/>`, true),
  facs: () => svg(`<rect class="b1" x="40" y="${Y0 - 30}" width="30" height="30"/><rect class="b2" x="40" y="${Y0 - 44}" width="30" height="14"/><rect class="b3" x="40" y="${Y0 - 74}" width="30" height="30"/><rect class="b1" x="92" y="${Y0 - 20}" width="30" height="20"/><rect class="b2" x="92" y="${Y0 - 38}" width="30" height="18"/><rect class="b3" x="92" y="${Y0 - 74}" width="30" height="36"/>`),
  surv: () => svg(`<polyline fill="none" class="l1" stroke-width="1.8" points="${X0},12 40,12 40,22 62,22 62,30 90,30 90,44 130,44"/><polyline fill="none" class="l2" stroke-width="1.8" points="${X0},12 30,12 30,30 50,30 50,48 76,48 76,62 110,62 110,72 140,72"/>`),
  corr: () => svg(dots([[30, 20], [42, 26], [55, 30], [64, 42], [78, 40], [90, 52], [104, 58], [118, 66], [130, 64]])),
  reg: () => svg(`<line class="l2" stroke-width="1.6" x1="26" y1="${Y0 - 16}" x2="138" y2="${Y0 - 70}"/>` + dots([[30, 22], [46, 22], [58, 34], [74, 36], [88, 46], [104, 52], [118, 60], [132, 66]])),
  dose: () => svg(`<path fill="none" class="l2" stroke-width="1.8" d="M24 ${Y0 - 10} C70 ${Y0 - 10}, 70 ${Y0 - 70}, 140 ${Y0 - 72}"/>` + dots([[28, 10], [44, 12], [60, 22], [72, 40], [84, 58], [100, 68], [124, 72]])),
  roc: () => svg(`<line class="ax" stroke-dasharray="3 3" x1="${X0}" y1="${Y0}" x2="${W - 6}" y2="10"/><polyline fill="none" class="l1" stroke-width="2" points="${X0},${Y0} ${X0},62 30,62 30,40 48,40 48,26 70,26 70,16 98,16 98,10 ${W - 6},10"/>`),
  logistic: () => svg(`<path fill="none" class="l2" stroke-width="1.8" d="M22 ${Y0 - 4} C60 ${Y0 - 4}, 64 ${Y0 - 36}, 80 ${Y0 - 40} S104 12, 140 12"/>` + [26, 38, 50, 62, 70].map((x) => `<circle class="b1" cx="${x}" cy="${Y0 - 3}" r="2.6"/>`).join("") + [74, 92, 108, 122, 136].map((x) => `<circle class="b1" cx="${x}" cy="12" r="2.6"/>`).join("")),
  hist: () => svg([8, 19, 35, 56, 65, 48, 26, 11, 4].map((v, i) => `<rect class="b1" x="${22 + i * 13}" y="${Y0 - v}" width="11" height="${v}"/>`).join("")),
  ba: () => svg(`<line class="ax" stroke-dasharray="3 3" x1="${X0}" y1="22" x2="${W - 6}" y2="22"/><line class="l2" stroke-width="1.4" x1="${X0}" y1="48" x2="${W - 6}" y2="48"/><line class="ax" stroke-dasharray="3 3" x1="${X0}" y1="74" x2="${W - 6}" y2="74"/>` + [[30, 44], [46, 54], [60, 40], [76, 50], [90, 58], [104, 38], [120, 46], [134, 52]].map(([x, y]) => `<circle class="b1" cx="${x}" cy="${y}" r="2.4"/>`).join("")),
  clusters: () => svg(dots([[30, 20], [38, 28], [44, 18], [34, 30]]) + dots([[90, 60], [98, 66], [104, 58], [94, 70]], "b2") + dots([[110, 22], [120, 28], [126, 18]], "b3")),
};

Object.assign(FIG, FIG_REGMETA(svg, Y0));

// ---------------------------------------------------------------- example data made for the guide
const colTable = (name, groups, rows) => ({ name, groups, values: rows.map((r) => r.map((v) => (v == null ? [] : [v]))) });
const EX = {
  onesample: () => colTable(L("理論値との比較のデータ", "Data for a comparison with a theoretical value"), [L("対照に対する %", "% of control")], [[98], [105], [112], [121], [96], [118], [109], [115]]),
  multi: () => ({ name: L("遺伝子ごとの発現", "Expression per gene"), groups: ["WT", "KO"], nrep: 3, rowLabels: ["Gene A", "Gene B", "Gene C", "Gene D", "Gene E"],
    values: [[[5.1, 4.8, 5.4], [5.0, 5.3, 4.9]], [[8.2, 7.9, 8.5], [10.4, 11.1, 10.8]], [[3.3, 3.1, 3.6], [3.4, 3.0, 3.5]], [[6.0, 6.4, 5.8], [4.1, 3.8, 4.4]], [[2.2, 2.5, 2.0], [2.4, 2.1, 2.6]]] }),
  facs: () => ({ name: L("細胞集団の数(個体ごと)", "Cell counts per animal"), groups: ["WT", "KO"], nrep: 3,
    rowLabels: [L("T 細胞", "T cells"), L("B 細胞", "B cells"), L("骨髄系細胞", "Myeloid cells")],
    values: [[[412, 380, 455], [310, 290, 335]], [[255, 301, 270], [260, 248, 281]], [[180, 160, 175], [330, 362, 341]]] }),
  mcnemar: () => ({ name: L("前後で結果が変わった組", "Pairs whose outcome changed"), groups: [L("組の数", "Pairs")],
    rowLabels: [L("b: 前 + 後 −", "b: before + after -"), L("c: 前 − 後 +", "c: before - after +")], values: [[[3]], [[12]]] }),
  gof: () => ({ name: L("観測した表現型の数", "Observed phenotypes"), groups: [L("個数", "Count")],
    rowLabels: [L("丸・黄", "Round yellow"), L("丸・緑", "Round green"), L("しわ・黄", "Wrinkled yellow"), L("しわ・緑", "Wrinkled green")], values: [[[315]], [[108]], [[101]], [[32]]] }),
  corr: () => ({ name: L("2 つの量の関係", "Two measurements"), groups: ["Y"], nrep: 1, xTitle: "X",
    rowLabels: [1.2, 2.1, 2.9, 3.8, 4.4, 5.6, 6.1, 7.3, 8.0, 8.8], values: [[[2.3]], [[3.1]], [[3.0]], [[4.6]], [[4.2]], [[5.9]], [[6.4]], [[6.9]], [[8.1]], [[8.0]]] }),
  ba: () => colTable(L("2 つの測定法", "Two methods"), [L("方法 A", "Method A"), L("方法 B", "Method B")],
    [[102, 98], [87, 90], [121, 117], [95, 99], [110, 104], [76, 80], [133, 126], [99, 101], [115, 112], [84, 83]]),
  roc: () => colTable(L("検査値", "Test values"), [L("対照", "Controls"), L("患者", "Patients")],
    [[3.1, 5.2], [2.4, 6.8], [4.0, 4.1], [3.6, 7.5], [2.9, 5.9], [4.8, 3.9], [3.3, 6.2], [2.2, 5.5], [3.9, 8.1], [4.4, 4.6]]),
  cox: () => ({ name: L("生存と共変量", "Survival with covariates"), groups: [L("時間", "Time"), L("イベント", "Event"), L("年齢", "Age"), L("処置", "Treated")],
    values: [[5, 1, 61, 0], [8, 1, 70, 0], [8, 0, 55, 1], [12, 1, 66, 0], [15, 0, 49, 1], [20, 1, 72, 0], [22, 1, 58, 1], [30, 0, 51, 1], [31, 1, 69, 0], [40, 1, 63, 1],
      [9, 1, 74, 0], [14, 0, 57, 1], [18, 1, 68, 0], [25, 1, 60, 1], [33, 0, 53, 1], [36, 1, 65, 1], [41, 0, 50, 1], [45, 1, 71, 0], [50, 1, 59, 1], [60, 0, 54, 1]].map((r) => r.map((v) => [v])) }),
};
EX.logistic = () => ({ name: L("再発と検査値", "Relapse and test values"), groups: [L("再発", "Relapse"), L("年齢", "Age"), L("マーカー", "Marker")],
  values: [[1, 65, 4.1], [0, 40, 1.8], [1, 44, 3.0], [0, 46, 3.2], [0, 44, 1.8], [0, 65, 0.8], [1, 67, 4.1], [0, 57, 1.8], [0, 39, 1.9], [0, 41, 3.8], [1, 49, 2.8], [0, 52, 2.4], [1, 59, 3.4], [0, 54, 0.9], [1, 47, 3.2],
    [0, 43, 2.1], [0, 61, 1.1], [0, 62, 3.0], [0, 39, 4.0], [0, 41, 1.5], [1, 53, 2.9], [0, 51, 1.8], [1, 68, 3.3], [0, 55, 3.3], [0, 52, 1.5], [0, 52, 3.6], [0, 60, 3.0], [0, 57, 3.1], [0, 43, 3.6], [1, 63, 2.3]].map((r) => r.map((v) => [v])) });
const sample = (type, i) => () => SAMPLES[type][i][1];

// ---------------------------------------------------------------- questions
const isDiff = (s) => s.aim === "diff";
const QUESTIONS = () => [
  { id: "aim", title: L("何を知りたいですか?", "What do you want to learn?"), opts: [["diff", L("群のあいだの差", "Differences between groups")], ["rel", L("量どうしの関係・予測", "Relationships, prediction")],
    ["surv", L("生存・イベントまでの時間", "Survival, time to an event")], ["agree", L("診断の性能・測定法の一致", "Diagnostic accuracy, method agreement")], ["describe", L("分布・特徴を知る、まとめる", "Describe, summarize, group")]] },
  { id: "dtype", title: L("測ったデータの種類は?", "What kind of data?"), showIf: isDiff,
    opts: [["cont", L("測った値(濃度・体重・発現量など)", "Measurements (concentration, weight, expression...)")], ["ord", L("点数・段階(組織スコアなど)", "Scores, ranks (e.g. histology scores)")],
      ["pct", L("個体ごとの割合(FACS の % など)", "A percentage per subject (e.g. FACS %)")], ["count", L("分類した人数・個数(あり/なし)", "Counts in categories (yes/no)")]],
    term: L("% でも、個体ごとに 1 つの値があるなら「個体ごとの割合」。全員をまとめて数えた人数なら「分類した人数」。", "A percentage measured on each subject is 'a percentage per subject'; subjects counted together are 'counts'.") },
  { id: "unit", title: L("グラフの 1 点は何ですか?", "What is one point on the graph?"), showIf: isDiff,
    opts: [["ind", L("別々の個体(1 点 = 1 匹・1 人)", "Different subjects (one point = one animal or person)")], ["paired", L("同じ個体・組を前後や経時で", "The same subjects or pairs, before/after or over time")],
      ["nested", L("1 個体から複数の値(細胞・視野・ウェル)", "Several values per subject (cells, fields, wells)")], ["unknown", L("わからない", "Not sure")]],
    term: L("n は「処置を独立に割り付けた単位」の数です。", "n is the number of units that were independently assigned to a treatment.") },
  { id: "factors", title: L("群を分ける要因はいくつ?", "How many factors define the groups?"), showIf: (s) => isDiff(s) && s.dtype !== "count" && s.unit !== "nested",
    opts: [["1", L("1 つ(例: 遺伝子型)", "One (e.g. genotype)")], ["2", L("2 つ(例: 遺伝子型 × 薬剤、群 × 時点)", "Two (e.g. genotype x drug, group x time)")]],
    term: L("2 つの要因それぞれの効果と、その掛け合わせ(交互作用)を見たいときは 2 つ。", "Choose two to see each factor's effect and their interaction.") },
  { id: "groups", title: L("群(水準)はいくつ?", "How many groups?"), showIf: (s) => isDiff(s) && s.factors !== "2",
    opts: [["1", L("1 群(理論値と比べる)", "One (compare with a theoretical value)")], ["2", L("2 群", "Two")], ["3", L("3 群以上", "Three or more")]] },
];

// ---------------------------------------------------------------- cards
// tags: missing = any, list = any of them. rank: name and preset used when the data are scores.
// t: table type; entry: analysis; preset: options set in its dialog; ex: example data.
const ADD = "add";
// example data for the agreement cards (ICC: the ratings of Shrout & Fleiss 1979, Table 2)
const EX_AGREE = {
  icc: () => colTable(L("4 人の評価者による評点", "Ratings by four judges"), [L("評価者 1", "Judge 1"), L("評価者 2", "Judge 2"), L("評価者 3", "Judge 3"), L("評価者 4", "Judge 4")],
    [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]),
  kappa: () => ({ name: L("2 人の評価者の判定", "Ratings of two raters"), groups: [L("評価者 2: 軽度", "Rater 2: mild"), L("評価者 2: 中等度", "Rater 2: moderate"), L("評価者 2: 重度", "Rater 2: severe")],
    rowLabels: [L("評価者 1: 軽度", "Rater 1: mild"), L("評価者 1: 中等度", "Rater 1: moderate"), L("評価者 1: 重度", "Rater 1: severe")], values: [[[20], [5], [1]], [[3], [15], [4]], [[2], [2], [10]]] }),
  fleiss: () => colTable(L("3 人の評価者の分類(コード)", "Categories given by three raters (codes)"), [L("評価者 1", "Rater 1"), L("評価者 2", "Rater 2"), L("評価者 3", "Rater 3")],
    [[1, 1, 1], [2, 2, 3], [3, 3, 3], [1, 2, 1], [2, 2, 2], [3, 1, 3], [1, 1, 2], [2, 2, 2], [3, 3, 3], [1, 1, 1]]),
};
const CARDS = () => [
  { id: "onesample", fig: "one", tags: { aim: "diff", dtype: ["cont", "ord"], unit: "ind", factors: "1", groups: "1" }, t: "column", entry: "onesample", preset: { mu: 100 }, ex: EX.onesample,
    rank: { name: L("Wilcoxon の符号順位検定", "Wilcoxon signed rank test"), preset: { mu: 100, test: "wilcoxon" } },
    sit: L("1 群を理論値と比べる", "One group vs a theoretical value"), name: L("1 標本 t 検定", "One sample t test"),
    desc: L("平均が理論値(例: 100%)と違うかを見ます。", "Is the mean different from a theoretical value (e.g. 100%)?"),
    table: L("列の表(Column)", "Column table"), path: L("列の解析 → 1 標本の t 検定と Wilcoxon 検定", "Column analyses → One sample t and Wilcoxon test"),
    assume: [L("値は互いに独立", "Values are independent"), L("値の分布がおおむね正規分布(右に裾を引くなら lognormal の 1 標本 t 検定)", "Values roughly Gaussian (if skewed to the right: lognormal one sample t test)")],
    report: L("平均と理論値の差、その 95% 信頼区間、P 値", "The difference from the theoretical value, its 95% CI, the P value"),
    steps: [L("1 列に値を縦に入れる", "Enter the values in one column"), L("比べる理論値を入れる", "Enter the hypothetical value")],
    alt: [L("点数・段階なら Wilcoxon の符号順位検定", "Scores: Wilcoxon signed rank test")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "tost", fig: "two", tags: { aim: "diff", dtype: "cont", unit: ["ind", "paired"], factors: "1", groups: ["1", "2"] }, t: "column", entry: "tost", preset: { design: "unpaired", low: -5, upp: 5 },
    ex: () => colTable(L("2 つの測定法の比較", "Two methods compared"), [L("従来法", "Reference"), L("新法", "New method")], [[98.2, 99.1], [101.5, 100.2], [99.8, 101.9], [102.3, 98.7], [97.6, 100.8], [100.9, 102.4], [99.1, 99.5], [101.2, 101.1]]),
    sit: L("2 群に「差がない(同等)」ことを示したい", "Showing that two groups do not differ (equivalence)"), name: L("同等性の検定 (TOST)", "Equivalence test (TOST)"),
    desc: L("差が、あらかじめ決めた範囲(同等とみなす範囲)の中にあるかを検定します。", "Tests whether the difference lies inside bounds chosen beforehand (the range that counts as equivalent)."),
    table: L("列の表(Column)", "Column table"), path: L("列の解析 → 同等性の検定 (TOST)", "Column analyses → Equivalence test (TOST)"),
    assume: [L("同等とみなす範囲はデータを見る前に決める(データと同じ単位)", "The equivalence bounds are chosen before seeing the data (in the units of the data)"), L("値の分布がおおむね正規分布", "Values roughly Gaussian"),
      L("t 検定で P が大きいことは「差がない」ことの証明にならない", "A large P value of a t test does not show that there is no difference")],
    report: L("差、同等性の範囲、2 つの片側検定の P 値、90% 信頼区間(alpha = 0.05 のとき)", "The difference, the equivalence bounds, the P values of the two one-sided tests, the 90% CI (for alpha = 0.05)"),
    steps: [L("2 列に各群の値を入れる(対応ありなら同じ行が対)", "Enter each group in its own column (paired data: one pair per row)"), L("同等性の下限と上限を入れる", "Enter the lower and upper equivalence bounds"), L("対応なし / 対応あり / 1 標本を選ぶ", "Choose unpaired, paired or one sample")],
    alt: [L("帰無仮説をどれだけ支持するかを数値で見るなら、t 検定のオプションの Bayes 因子", "To quantify the support for the null hypothesis: the Bayes factor option of the t tests"),
      L("Bayes 因子は文章と証拠の強さの呼び名つきで表示され、事前分布の幅を変えた頑健性のグラフも作れる", "The Bayes factor is shown with a sentence and a label for the strength of evidence; a robustness plot over prior widths is available")], src: ADD,
    ev: L("🟢 Schuirmann (1987) の 2 つの片側検定。statsmodels の ttost_ind / ttost_paired で計算し、R の TOSTER と照合", "🟢 The two one-sided tests of Schuirmann (1987); computed by statsmodels' ttost_ind / ttost_paired and checked against TOSTER in R") },
  { id: "estimation", fig: "many", tags: { aim: "diff", dtype: "cont", unit: "ind", factors: "1", groups: ["2", "3"] }, t: "column", entry: "estimation", preset: {}, ex: sample("column", 2),
    sit: L("差の大きさとその確からしさを図で示したい", "Showing how big the differences are, and how certain"), name: L("推定プロット", "Estimation plot"),
    desc: L("各群の値と、対照の群との平均の差(ブートストラップ信頼区間つき)を 1 枚の図にします。", "One graph with the values of every group and the difference of each mean from the control group, with a bootstrap confidence interval."),
    table: L("列の表(Column)", "Column table"), path: L("列の解析 → 推定プロット", "Column analyses → Estimation plot"),
    assume: [L("1 点 = 1 個体(群は対応なし)", "One point = one subject (unpaired groups)"), L("信頼区間は比較ごと(多重比較の補正なし)", "Each interval is for its own comparison (no correction for multiple comparisons)"),
      L("各群の値が少ない(5 未満など)とブートストラップの区間は信頼しにくい", "With few values per group (say under 5) bootstrap intervals are unreliable")],
    report: L("平均の差とその 95% 信頼区間(BCa ブートストラップ、リサンプリングの回数)", "The differences between means and their 95% CI (BCa bootstrap, number of resamples)"),
    steps: [L("各群の値を 1 列ずつ入れる", "Enter each group in its own column"), L("対照の群を選ぶ", "Choose the control group")],
    alt: [L("P 値が必要なら t 検定や一元配置分散分析(2 群の t 検定にも推定プロットのオプションがある)", "For P values: t tests or one-way ANOVA (the two-group t tests also offer an estimation plot)")], src: ADD,
    ev: L("🟢 Ho ら (2019) の推定グラフ。区間は scipy.stats.bootstrap の BCa 法 (Efron 1987)", "🟢 Estimation graphics of Ho et al. (2019); intervals by the BCa method (Efron 1987) of scipy.stats.bootstrap") },
  { id: "two", fig: "two", tags: { aim: "diff", dtype: ["cont", "ord"], unit: "ind", factors: "1", groups: "2" }, t: "column", entry: "ttests", preset: { design: "unpaired", gaussian: true, test: "equal" }, ex: sample("column", 0),
    rank: { name: L("Mann-Whitney 検定", "Mann-Whitney test"), preset: { design: "unpaired", gaussian: false, test: "mw" } },
    sit: L("別々の個体の 2 群", "Two groups of different subjects"), name: L("対応のない t 検定", "Unpaired t test"),
    desc: L("2 群の平均の差を見ます。", "The difference between two means."),
    table: L("列の表(Column)", "Column table"), path: L("列の解析 → t 検定 → 対応なし", "Column analyses → t tests → Unpaired"),
    assume: [L("1 点 = 1 個体で、互いに独立", "One point = one subject, independent"), L("各群の値の分布がおおむね正規分布", "Values in each group roughly Gaussian"), L("SD が群でほぼ同じ(Student の t 検定。既定)", "Similar SDs (Student's t test, the default)")],
    report: L("平均の差、その 95% 信頼区間、P 値", "The difference between means, its 95% CI, the P value"),
    steps: [L("群ごとに 1 列ずつ値を入れる", "One column per group"), L("t 検定 → 対応なし を選ぶ", "Choose t tests → Unpaired")],
    alt: [L("「差がない」ことをどれだけ支持するかを見るなら、オプションの Bayes 因子(TycheStat の追加)", "To see how much the data support \"no difference\": the Bayes factor option (a TycheStat addition)"),
      L("SD が群で違いうるなら、F 検定の結果で切り替えず、最初から Welch の t 検定", "If the SDs may differ: Welch's t test, chosen in advance (not from an F test)"),
      L("右に裾を引く値(濃度など)は lognormal の t 検定", "Right-skewed values (concentrations): lognormal t test"),
      L("Mann-Whitney は平均の差の検定ではありません(順位の分布のずれを見ます)", "Mann-Whitney does not test a difference between means (it compares rank distributions)")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "paired", fig: "paired", tags: { aim: "diff", dtype: ["cont", "ord"], unit: "paired", factors: "1", groups: "2" }, t: "column", entry: "ttests", preset: { design: "paired", gaussian: true, test: "paired" }, ex: sample("column", 1),
    rank: { name: L("Wilcoxon の対応のある検定", "Wilcoxon matched-pairs signed rank test"), preset: { design: "paired", gaussian: false, test: "wilcoxon" } },
    sit: L("同じ個体の前後", "The same subjects before and after"), name: L("対応のある t 検定", "Paired t test"),
    desc: L("個体ごとの差(後 − 前)の平均が 0 と違うかを見ます。", "Is the mean of the within-subject differences different from 0?"),
    table: L("列の表(1 行 = 1 個体)", "Column table (one row per subject)"), path: L("列の解析 → t 検定 → 対応あり", "Column analyses → t tests → Paired"),
    assume: [L("組どうしは互いに独立", "Pairs are independent"), L("差の分布がおおむね正規分布", "Differences roughly Gaussian")],
    report: L("差の平均、その 95% 信頼区間、P 値", "The mean difference, its 95% CI, the P value"),
    steps: [L("「前」「後」の 2 列。同じ個体は同じ行に", "Two columns, before and after; one subject per row"), L("グラフは「前後を線で結ぶ」がおすすめ", "Graph: before-after lines")],
    alt: [L("変化が比で一定なら ratio paired t 検定", "Changes proportional: ratio paired t test"), L("点数・段階なら Wilcoxon の対応のある検定", "Scores: Wilcoxon matched-pairs test"), L("「差がない」ことをどれだけ支持するかを見るなら、オプションの Bayes 因子(TycheStat の追加)", "To see how much the data support \"no difference\": the Bayes factor option (a TycheStat addition)")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "oneway", fig: "many", tags: { aim: "diff", dtype: ["cont", "ord"], unit: "ind", factors: "1", groups: "3" }, t: "column", entry: "oneway", preset: { matched: false, gaussian: true }, ex: sample("column", 2),
    rank: { name: L("Kruskal-Wallis 検定 + Dunn", "Kruskal-Wallis test + Dunn"), preset: { matched: false, gaussian: false } },
    sit: L("別々の個体の 3 群以上", "Three or more groups of different subjects"), name: L("一元配置分散分析", "One-way ANOVA"),
    desc: L("3 群以上の平均の違いを見て、多重比較で群の組を比べます。", "Differences among three or more means, then multiple comparisons."),
    table: L("列の表(Column)", "Column table"), path: L("列の解析 → 一元配置分散分析 → 対応なし", "Column analyses → One-way ANOVA → No matching"),
    assume: [L("1 点 = 1 個体で、互いに独立", "One point = one subject, independent"), L("各群の分布がおおむね正規分布", "Each group roughly Gaussian")],
    report: L("各比較の平均の差と 95% 信頼区間(多重比較で調整)、P 値", "Each difference with its (multiplicity-adjusted) 95% CI and P value"),
    steps: [L("群ごとに 1 列", "One column per group"), L("多重比較(対照と: Dunnett、すべての組: Tukey、選んだ組: Šidák)を、データを見る前に決める", "Decide the comparisons before looking at the data (vs control: Dunnett; all pairs: Tukey; selected pairs: Šidák)")],
    alt: [L("SD が群で違いうるなら Welch または Brown-Forsythe の分散分析", "SDs may differ: Welch or Brown-Forsythe ANOVA"), L("右に裾を引く値は lognormal の一元配置分散分析", "Right-skewed values: lognormal one-way ANOVA"), L("点数・段階なら Kruskal-Wallis + Dunn", "Scores: Kruskal-Wallis + Dunn")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "rmone", fig: "rm", tags: { aim: "diff", dtype: ["cont", "ord"], unit: "paired", factors: "1", groups: "3" }, t: "column", entry: "oneway", preset: { matched: true, gaussian: true }, ex: sample("column", 3),
    rank: { name: L("Friedman 検定 + Dunn", "Friedman test + Dunn"), preset: { matched: true, gaussian: false } },
    sit: L("同じ個体を 3 回以上測った", "The same subjects measured three or more times"), name: L("反復測定の一元配置分散分析", "Repeated-measures one-way ANOVA"),
    desc: L("同じ個体の時点間の違いを、個体差を除いて見ます。", "Differences between time points, with subject differences removed."),
    table: L("列の表(1 行 = 1 個体)", "Column table (one row per subject)"), path: L("列の解析 → 一元配置分散分析 → 対応あり", "Column analyses → One-way ANOVA → Matched"),
    assume: [L("個体どうしは独立", "Subjects are independent"), L("Geisser-Greenhouse 補正で球面性の仮定を緩める(既定)", "Geisser-Greenhouse correction for sphericity (default)")],
    report: L("各比較の平均の差と 95% 信頼区間、P 値", "Each difference with its 95% CI and P value"),
    steps: [L("時点ごとに 1 列。同じ個体は同じ行", "One column per time point; one subject per row"), L("値が欠けた個体があれば混合効果モデルを選ぶ", "Missing values: choose the mixed-effects model")],
    alt: [L("欠けた値があるとき: 混合効果モデル(Kenward-Roger の自由度)。欠け方が値と無関係(完全に無作為)であることが前提", "Missing values: mixed-effects model (Kenward-Roger df), valid only if values are missing completely at random"), L("点数・段階なら Friedman + Dunn", "Scores: Friedman + Dunn")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "twoway", fig: "twoway", tags: { aim: "diff", dtype: "cont", unit: "ind", factors: "2" }, t: "grouped", entry: "twoway", preset: { matching: "none" }, ex: sample("grouped", 0),
    sit: L("2 つの要因で分けた群(別々の個体)", "Groups defined by two factors (different subjects)"), name: L("二元配置分散分析", "Two-way ANOVA"),
    desc: L("要因ごとの効果と交互作用を見ます。2×2 の設計もこれです。", "Each factor's effect and their interaction (also for 2x2 designs)."),
    table: L("グループの表(副列 = 個体)", "Grouped table (subcolumns = subjects)"), path: L("グループの解析 → 二元配置分散分析", "Grouped analyses → Two-way ANOVA"),
    assume: [L("1 点 = 1 個体で、互いに独立", "One point = one subject, independent"), L("各セルの分布がおおむね正規分布、SD が同程度", "Each cell roughly Gaussian with similar SDs")],
    report: L("交互作用と各要因の P 値、見たい比較の差と 95% 信頼区間", "P values of the interaction and factors; the differences of interest with 95% CIs"),
    steps: [L("行 = 要因 1(例: 薬剤)、列 = 要因 2(例: 遺伝子型)、副列 = 個体", "Rows = factor 1 (e.g. drug), columns = factor 2 (e.g. genotype), subcolumns = subjects"), L("多重比較は見たい比較だけを選ぶ", "Choose only the comparisons you need")],
    alt: [L("要因が 3 つなら三元配置分散分析", "Three factors: three-way ANOVA"), L("各セルに値が 1 つだけなら交互作用を検定できない", "One value per cell: the interaction cannot be tested")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "twowayrm", fig: "twowayrm", tags: { aim: "diff", dtype: "cont", unit: "paired", factors: "2" }, t: "grouped", entry: "twoway", preset: { matching: "rows_within" }, ex: sample("grouped", 1),
    sit: L("群 × 時点(同じ個体を経時で)", "Group x time (the same subjects over time)"), name: L("反復測定の二元配置分散分析", "Two-way repeated-measures ANOVA"),
    desc: L("群の違い、時間の変化、その交互作用を、個体差を除いて見ます。", "Group differences, changes over time and their interaction, with subject differences removed."),
    table: L("グループの表(副列 = 個体)", "Grouped table (subcolumns = subjects)"), path: L("グループの解析 → 二元配置分散分析 → 反復測定", "Grouped analyses → Two-way ANOVA → Repeated measures"),
    assume: [L("個体どうしは独立", "Subjects are independent"), L("どちらの要因で同じ個体を測ったかを正しく指定する", "Specify correctly which factor is repeated")],
    report: L("交互作用と各要因の P 値、各時点の群の差と 95% 信頼区間", "P values; the group difference at each time with 95% CIs"),
    steps: [L("行 = 時点、列 = 群、副列 = 個体(同じ副列は同じ個体)", "Rows = time points, columns = groups, subcolumns = subjects"), L("反復測定の形: 時点だけ同じ個体(よくある形)/ 両方とも同じ個体", "RM design: time repeated (common) or both factors repeated")],
    alt: [L("値が欠けた個体があれば混合効果モデル(欠け方が無作為であることが前提)", "Missing values: mixed-effects model (if missing at random)")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "nested", fig: "nested", tags: { aim: "diff", dtype: "cont", unit: "nested", groups: ["2", "3"] }, t: "nested", entry: (s) => (s.groups === "3" ? "nested1" : "nestedt"), preset: {}, ex: sample("nested", 0),
    sit: L("1 匹から複数の細胞・視野を測った", "Several cells or fields per animal"), name: L("入れ子 t 検定 / 入れ子一元配置", "Nested t test / nested one-way ANOVA"),
    desc: L("細胞ではなく個体を n として群を比べます。", "Compares groups with the subject, not the cell, as n."),
    table: L("入れ子の表(副列 = 個体)", "Nested table (subcolumns = subjects)"), path: L("入れ子の解析 → 入れ子の t 検定 / 入れ子の一元配置分散分析", "Nested analyses → Nested t test / Nested one-way ANOVA"),
    assume: [L("個体どうしは独立", "Subjects are independent"), L("個体内の値は測定の繰り返し", "Values within a subject are replicates")],
    report: L("群の平均の差と 95% 信頼区間、P 値、個体間のばらつきの割合", "The difference with its 95% CI, the P value, the share of variation between subjects"),
    steps: [L("列 = 群、副列 = 個体、各セル = その個体の測定値", "Columns = groups, subcolumns = subjects, cells = that subject's values")],
    alt: [L("欠けた値がなく各個体の測定数が同じなら、個体ごとに平均してから t 検定でも同じ結果", "Balanced data: averaging per subject then a t test gives the same result"),
      L("グラフの種類を SuperPlot にすると、反復ごとに色分けして個々の値と反復の平均を重ねて描ける", "Graph type SuperPlot: every value and the mean of each replicate, coloured by replicate")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "bayesnested", fig: "nested", tags: { aim: "diff", dtype: "cont", unit: "nested", groups: ["2", "3"] }, t: "nested", entry: "bayesnested", preset: {}, ex: sample("nested", 0),
    sit: L("1 匹から複数の細胞・視野を測り、差の大きさを確率で述べたい", "Several cells or fields per animal, and the size of the difference stated as a probability"), name: L("Bayes の混合効果モデル", "Bayesian mixed-effects model"),
    desc: L("個体を変量効果として、群の平均の差の事後分布(中央値、区間、差が正である確率)を推定します。", "With subjects as random effects, estimates the posterior of the difference between group means (median, interval, probability that it is positive)."),
    table: L("入れ子の表(副列 = 個体)", "Nested table (subcolumns = subjects)"), path: L("入れ子の解析 → Bayes の混合効果モデル", "Nested analyses → Bayesian mixed-effects model"),
    assume: [L("個体どうしは独立", "Subjects are independent"), L("個体内の値は測定の繰り返し", "Values within a subject are replicates"), L("残差と個体の効果は正規分布", "Residuals and subject effects are normally distributed")],
    report: L("事後分布の中央値と 95% 区間(種類を明記)、差が正である事後確率、事前分布、感度分析、収束の診断(発散の数、R-hat、ESS)", "Posterior median and 95% interval (state its kind), posterior probability that the difference is positive, the priors, the sensitivity analysis, and the convergence diagnostics (divergences, R-hat, ESS)"),
    steps: [L("列 = 群、副列 = 個体、各セル = その個体の測定値", "Columns = groups, subcolumns = subjects, cells = that subject's values"), L("計算に 10〜30 秒かかる", "The calculation takes 10 to 30 seconds")],
    alt: [L("P 値で検定するなら入れ子の t 検定 / 入れ子の一元配置分散分析", "For a test with a P value: nested t test / nested one-way ANOVA"),
      L("個体の数が少ないと、区間の幅は個体間の SD の事前分布に左右される(感度分析の表で確かめる)", "With few subjects the width of the interval depends on the prior of the SD among subjects (see the sensitivity table)"),
      L("同じ個体を複数の条件で測った列の表には、列の表の解析の「Bayes の混合効果モデル(反復測定)」", "For a Column table with the same subjects in several conditions: Bayesian mixed-effects model (repeated measures) among the Column analyses")],
    ev: L("🟢 Bambi (Capretto ら 2022)、報告の指針は Kruschke 2021", "🟢 Bambi (Capretto et al. 2022); reporting guideline: Kruschke 2021") },
  { id: "multi", fig: "multi", tags: { aim: "diff", dtype: ["cont", "pct"], unit: "ind", factors: "1", groups: "2" }, t: "grouped", entry: "multt", preset: {}, ex: EX.multi,
    sit: L("多数の項目(遺伝子・細胞集団)それぞれで 2 群", "Two groups compared on many items (genes, populations)"), name: L("行ごとの t 検定", "Multiple t tests (one per row)"),
    desc: L("項目ごとに 2 群を比べ、多重性を FDR で調整します。", "Two groups per item; multiplicity handled by FDR."),
    table: L("グループの表(行 = 項目、副列 = 個体)", "Grouped table (rows = items, subcolumns = subjects)"), path: L("グループの解析 → 行ごとの t 検定", "Grouped analyses → Multiple t tests"),
    assume: [L("1 点 = 1 個体", "One point = one subject"), L("判定は FDR(既定)または Holm-Šidák", "Decide by FDR (default) or Holm-Šidák")],
    report: L("項目ごとの差、P 値、q 値(FDR)", "The difference, P value and q value (FDR) per item"),
    steps: [L("行 = 項目、列 = 2 群、副列 = 個体", "Rows = items, columns = two groups, subcolumns = subjects"), L("割合なら logit 変換も選べる(TycheStat の追加)", "Percentages: logit transform available (TycheStat addition)")],
    alt: [L("対応のある t 検定、Mann-Whitney なども行ごとに選べる", "Paired t, Mann-Whitney etc. per row"),
      L("結果はボルケーノプロット(差と −log10 P)にもできる", "The results can also be drawn as a volcano plot (difference against -log10 P)")], ev: L("🟢 Prism Statistics Guide。logit 変換は TycheStat で追加", "🟢 Prism Statistics Guide; the logit transform is a TycheStat addition") },
  { id: "facs", fig: "facs", tags: { aim: "diff", dtype: "pct", unit: "ind", groups: ["2", "3"] }, t: "grouped", entry: "fraction", preset: {}, ex: EX.facs,
    sit: L("個体ごとの % を群で比べる(FACS など)", "Percentages per subject compared between groups (FACS)"), name: L("合計に対する割合 → Beta 回帰", "Fraction of total, then beta regression"),
    desc: L("個体ごとの構成比を作り、集団ごとに群を比べます。", "Makes each subject's composition, then compares groups per population."),
    table: L("グループの表(行 = 細胞集団、副列 = 個体)", "Grouped table (rows = populations, subcolumns = subjects)"), path: L("合計に対する割合 → できた表で 行ごとの t 検定(logit)/ Beta 回帰", "Fraction of total → on the new table: Multiple t tests (logit) / Beta regression"),
    assume: [L("1 点 = 1 個体(細胞を n にしない)", "One point = one subject (not one cell)"), L("ちょうど 0% や 100% の値があると logit も Beta 回帰も使えない", "Exactly 0% or 100% rules out logit and beta regression"), L("構成比は合計が 100% なので、集団ごとの結果は互いに独立ではない", "Compositions add up to 100%, so the populations are not independent")],
    report: L("集団ごとの群の差(logit の差またはオッズ比)と 95% 信頼区間、P 値", "Per population: the difference (logit or odds ratio), 95% CI, P value"),
    steps: [L("細胞数か % を入れる", "Enter cell counts or percentages"), L("合計に対する割合 → 個体ごとの構成比の表ができる", "Fraction of total makes a table of compositions"), L("その表で 行ごとの t 検定(logit)か Beta 回帰", "On it: multiple t tests (logit) or beta regression")],
    alt: [L("細胞数を全個体で合計して分割表で Fisher 検定にしない(P が小さく出すぎる)", "Do not pool cells over subjects into a contingency table (P far too small)")], src: ADD, ev: L("🟡 logit 変換・Beta 回帰を使う手順は TycheStat 独自です", "🟡 The logit transform and beta regression procedure is TycheStat's own") },
  { id: "fisher", fig: "contingency", tags: { aim: "diff", dtype: "count", unit: "ind", groups: "2" }, t: "contingency", entry: "chisq", preset: { test: "fisher" }, ex: sample("contingency", 0),
    sit: L("2 群で「あり/なし」の人数", "Yes/no counts in two groups"), name: L("Fisher の正確検定", "Fisher's exact test"),
    desc: L("2×2 の表で、「あり」の割合が 2 群で違うかを見ます。", "Do the proportions differ between two groups (2x2 table)?"),
    table: L("分割表(Contingency)", "Contingency table"), path: L("分割表の解析 → χ² 検定(と Fisher の正確検定)", "Contingency analyses → Chi-square (and Fisher's exact) test"),
    assume: [L("1 人・1 匹は 1 回だけ数える(同じ個体を前後で数えるなら McNemar)", "Each subject counted once (before/after on the same subjects: McNemar)"), L("% ではなく人数・個数を入れる", "Enter counts, not percentages")],
    report: L("相対リスクまたはオッズ比と 95% 信頼区間、P 値", "Relative risk or odds ratio with 95% CI, P value"),
    steps: [L("行 = 群、列 = 結果(あり/なし)", "Rows = groups, columns = outcomes")], alt: [L("例数が多ければ χ² 検定でもほぼ同じ", "Large samples: chi-square gives nearly the same")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "chisq", fig: "contingency", tags: { aim: "diff", dtype: "count", unit: "ind", groups: "3" }, t: "contingency", entry: "chisq", preset: { test: "chi2" }, ex: sample("contingency", 1),
    sit: L("3 群以上で人数の分布を比べる", "Distribution of counts in three or more groups"), name: L("χ² 検定", "Chi-square test"),
    desc: L("群によって結果の分布が違うかを見ます。", "Does the distribution of outcomes differ between groups?"),
    table: L("分割表(Contingency)", "Contingency table"), path: L("分割表の解析 → χ² 検定", "Contingency analyses → Chi-square test"),
    assume: [L("1 人・1 匹は 1 回だけ数える", "Each subject counted once"), L("期待度数が 5 未満のセルが多いと近似が不正確(警告が出る)", "Many expected counts below 5 make the approximation poor (warned)")],
    report: L("χ² 値、自由度、P 値", "Chi-square, df, P value"),
    steps: [L("人数を入れる", "Enter counts"), L("群に順序(用量など)があり結果が 2 分類なら 傾向の χ² 検定", "Ordered groups with two outcomes: chi-square test for trend")],
    alt: [L("例数が少ないときは、R があれば M×N の表の Fisher の正確検定", "Small samples: Fisher's exact test for M x N tables when R is installed")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "mcnemar", fig: "mcnemar", tags: { aim: "diff", dtype: "count", unit: "paired", groups: "2" }, t: "parts", entry: "gof", preset: { expected_as: "percent", expected: ["50", "50"], test: "binomial" }, ex: EX.mcnemar,
    sit: L("同じ個体・組で「あり/なし」を 2 回", "Yes/no measured twice on the same subjects or pairs"), name: L("McNemar 検定(二項検定で)", "McNemar's test via the binomial test"),
    desc: L("前後で結果が変わった組(b と c)だけを比べます。", "Compares only the pairs whose outcome changed (b and c)."),
    table: L("全体に対する割合の表(Parts of whole)", "Parts of whole table"), path: L("観測分布と期待分布の比較 → 期待は 50% と 50% → 二項検定", "Compare observed distribution with expected → 50% and 50% → binomial test"),
    assume: [L("組(前後、マッチした症例と対照)ごとに数える", "Count pairs (before/after, matched case-control)"), L("通常の Fisher や χ² は使わない", "Not the ordinary Fisher or chi-square test")],
    report: L("変わった組の数(b, c)、P 値", "The numbers of changed pairs (b, c), the P value"),
    steps: [L("「前 + 後 −」の数(b)と「前 − 後 +」の数(c)だけを数える", "Count only b (before +, after -) and c (before -, after +)"), L("1 列目に b と c を入れる", "Enter b and c in the first column")],
    alt: [], ev: L("🟢 Prism Statistics Guide(McNemar の代わりに二項検定を使う手順)", "🟢 Prism Statistics Guide (the binomial test in place of McNemar's)") },
  { id: "gof", fig: "gof", tags: { aim: "diff", dtype: "count", groups: "1" }, t: "parts", entry: "gof", preset: { expected_as: "percent", expected: ["56.25", "18.75", "18.75", "6.25"], test: "binomial" }, ex: EX.gof,
    sit: L("観察した比を期待の比と比べる", "Observed ratios vs expected ratios"), name: L("観測と期待の比較", "Observed vs. expected"),
    desc: L("メンデル比など、理論の比と合うかを見ます。", "Do the counts match a theoretical ratio (e.g. Mendelian)?"),
    table: L("全体に対する割合の表(Parts of whole)", "Parts of whole table"), path: L("観測分布と期待分布の比較", "Compare observed distribution with expected"),
    assume: [L("個数を入れる(% ではない)", "Enter counts, not percentages")], report: L("観測と期待の個数、P 値", "Observed and expected counts, P value"),
    steps: [L("分類ごとの数を入れる", "Enter the count per category"), L("期待の比(例: 9:3:3:1 → 56.25, 18.75, 18.75, 6.25 %)を入れる", "Enter the expected ratio (9:3:3:1 → 56.25, 18.75, 18.75, 6.25 %)")],
    alt: [L("2 分類なら二項検定(正確検定)", "Two categories: binomial test (exact)"),
      L("2 分類の二項検定には Bayes 因子のオプションがある(TycheStat の追加)", "The binomial test with two categories has a Bayes factor option (a TycheStat addition)")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "surv", fig: "surv", tags: { aim: "surv" }, t: "survival", entry: "survival", preset: {}, ex: sample("survival", 0),
    sit: L("イベントまでの時間を群で比べる", "Time to an event compared between groups"), name: L("Kaplan-Meier と log-rank 検定", "Kaplan-Meier, log-rank test"),
    desc: L("打ち切りを含めて生存曲線を描き、群を比べます。", "Survival curves with censoring, compared between groups."),
    table: L("生存の表(Survival)", "Survival table"), path: L("生存時間の解析 → 生存曲線", "Survival analyses → Survival curve"),
    assume: [L("打ち切りはイベントと無関係に起きる", "Censoring unrelated to the event"), L("ハザード比の解釈には比例ハザードを仮定", "The hazard ratio assumes proportional hazards")],
    report: L("生存期間の中央値と 95% 信頼区間、ハザード比と 95% 信頼区間、P 値", "Median survival with 95% CI, hazard ratio with 95% CI, P value"),
    steps: [L("X = 時間、Y = 1(イベント)/ 0(打ち切り)、列 = 群", "X = time, Y = 1 (event) / 0 (censored), columns = groups"), L("3 群以上なら組ごとの log-rank 検定", "Three or more groups: pairwise log-rank tests")],
    alt: [L("早い時期の差を重く見るなら Gehan-Breslow-Wilcoxon", "Weight early differences: Gehan-Breslow-Wilcoxon")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "cuminc", fig: "surv", tags: { aim: "surv" }, t: "survival", entry: "cuminc", preset: {}, ex: sample("survival", 1),
    sit: L("イベントが数種類ある(再発と、再発前の死亡など)", "Several kinds of event (relapse, death before relapse...)"), name: L("累積発生率(競合リスク)", "Cumulative incidence (competing risks)"),
    desc: L("ほかの種類のイベントを競合リスクとして、種類ごとの発生率の曲線を描きます。", "The incidence curve of each kind of event, with the other kinds as competing risks."),
    table: L("生存の表(Y = 0 / 1 / 2 …)", "Survival table (Y = 0 / 1 / 2 ...)"), path: L("生存時間の解析 → 累積発生率(競合リスク)", "Survival analyses → Cumulative incidence (competing risks)"),
    assume: [L("打ち切りはイベントと無関係に起きる", "Censoring unrelated to the events"), L("1 人につき最初に起きたイベントだけを数える", "Only the first event of each subject counts")],
    report: L("時点ごとの各イベントの累積発生率と 95% 信頼区間", "The cumulative incidence of each event at chosen times, with 95% CIs"),
    steps: [L("X = 時間、Y = 0(打ち切り)/ 1, 2, …(イベントの種類)、列 = 群", "X = time, Y = 0 (censored) / 1, 2, ... (kind of event), columns = groups"), L("群の間の検定(Gray の検定)はありません", "No test between groups (Gray's test) is available")],
    alt: [L("ほかの種類を打ち切りとして Kaplan-Meier を使うと、発生率を大きく見積もります", "Kaplan-Meier with the other kinds censored overestimates the incidence")], ev: L("🟢 Kalbfleisch & Prentice 2002、scikit-survival の文書", "🟢 Kalbfleisch & Prentice 2002; scikit-survival documentation") },
  { id: "cox", fig: "surv", tags: { aim: "surv" }, t: "multiple", entry: "cox", preset: { time: 0, event: 1, x: [2, 3] }, ex: EX.cox,
    sit: L("年齢などをそろえて生存を比べる", "Survival adjusted for covariates (age...)"), name: L("Cox 比例ハザード回帰", "Cox proportional hazards regression"),
    desc: L("複数の変数の効果をハザード比で推定します。", "Hazard ratios for several variables at once."),
    table: L("多変量の表(1 行 = 1 個体)", "Multiple variables table (one row per subject)"), path: L("多変量の表の解析 → Cox 比例ハザード回帰", "Multiple variable analyses → Cox proportional hazards regression"),
    assume: [L("比例ハザード", "Proportional hazards"), L("イベント数に比べて変数を入れすぎない", "Not too many variables for the number of events")],
    report: L("各変数のハザード比と 95% 信頼区間、P 値", "Hazard ratio per variable with 95% CI, P value"),
    steps: [L("列 = 時間、イベント(1/0)、説明する変数", "Columns: time, event (1/0), predictors"), L("同時刻の扱いは Efron(既定)", "Ties: Efron (default)")], alt: [], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide ") },
  { id: "corr", fig: "corr", tags: { aim: "rel" }, t: "xy", entry: "corr", preset: {}, ex: EX.corr,
    sit: L("2 つの量が一緒に動くか", "Do two measurements vary together?"), name: L("Pearson の相関", "Pearson correlation"),
    desc: L("直線的な関係の強さを r で示します。", "The strength of a linear relationship (r)."),
    table: L("XY の表", "XY table"), path: L("XY の解析 → 相関", "XY analyses → Correlation"),
    assume: [L("1 点 = 1 個体", "One point = one subject"), L("X と Y が直線的な関係", "A linear relationship")], report: L("r と 95% 信頼区間、P 値", "r with 95% CI, P value"),
    steps: [L("X に一方、Y に他方", "One measurement as X, the other as Y")], alt: [L("単調だが直線でない、または点数なら Spearman", "Monotonic but not linear, or scores: Spearman"), L("一方から他方を予測するなら回帰", "To predict one from the other: regression"),
      L("相関がないことをどれだけ支持するかを見るなら、Pearson 相関のオプションの Bayes 因子(TycheStat の追加)", "To see how much the data support \"no correlation\": the Bayes factor option of the Pearson correlation (a TycheStat addition)")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "reg", fig: "reg", tags: { aim: "rel" }, t: "xy", entry: "linreg", preset: {}, ex: sample("xy", 1),
    sit: L("一方から他方を予測する", "Predict one from the other"), name: L("線形回帰", "Linear regression"),
    desc: L("X から Y を予測する直線と、その傾きを推定します。", "The line predicting Y from X and its slope."),
    table: L("XY の表", "XY table"), path: L("XY の解析 → 線形回帰", "XY analyses → Linear regression"),
    assume: [L("X は誤差なく決まっている", "X known without error"), L("残差がおおむね正規分布で、ばらつきが一定", "Residuals roughly Gaussian with constant spread")], report: L("傾きと 95% 信頼区間、R²", "Slope with 95% CI, R²"),
    steps: [L("XY の表に入力", "Enter X and Y"), L("残差のグラフで当てはまりを確認", "Check the residuals")], alt: [L("X にも測定誤差があるなら Deming 回帰", "X measured with error: Deming regression")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "dose", fig: "dose", tags: { aim: "rel" }, t: "xy", entry: "nonlin", preset: { model: "logdose4" }, ex: sample("xy", 0),
    sit: L("用量反応曲線・EC50", "Dose-response curve, EC50"), name: L("非線形回帰(用量反応)", "Nonlinear regression (dose-response)"),
    desc: L("シグモイド曲線を当てはめ、EC50 などを推定します。", "Fits a sigmoid curve and estimates the EC50."),
    table: L("XY の表(副列 = 反復)", "XY table (subcolumns = replicates)"), path: L("XY の解析 → 非線形回帰 → log(agonist) vs. response", "XY analyses → Nonlinear regression → log(agonist) vs. response"),
    assume: [L("X は log(濃度)", "X is log(concentration)"), L("モデルの形がデータに合っている", "The model fits the data")], report: L("EC50 と 95% 信頼区間、Hill slope", "EC50 with 95% CI, Hill slope"),
    steps: [L("X = log(濃度)、Y = 反応", "X = log(concentration), Y = response"), L("あてはめがおかしいときは「初期値」タブで値を入れる", "If the fit looks wrong, enter initial values")],
    alt: [L("残差のグラフで当てはまりを確認", "Check the residual graphs")], ev: L("🟢 Prism Curve Fitting Guide", "🟢 Prism Curve Fitting Guide") },
  { id: "modelcmp", fig: "dose", tags: { aim: "rel" }, t: "xy", entry: "nonlin", preset: { model: "logdose4", compare: true, model2: "logdose4", fixed2: { HillSlope: 1 } }, ex: sample("xy", 0),
    sit: L("2 つのモデルのどちらがデータに合うか", "Which of two models fits the data better?"), name: L("非線形回帰: 2 つのモデルの比較", "Nonlinear regression: comparing two models"),
    desc: L("2 つの曲線をあてはめ、AIC・BIC と(入れ子なら)F 検定で比べます。", "Fits two curves and compares them by AIC, BIC and (when nested) the F test."),
    table: L("XY の表(副列 = 反復)", "XY table (subcolumns = replicates)"), path: L("XY の解析 → 非線形回帰 → 「比較」タブ", "XY analyses → Nonlinear regression → Compare tab"),
    assume: [L("両方のモデルを同じデータにあてはめる", "Both models are fitted to the same data"), L("F 検定は入れ子のモデル(一方がもう一方のパラメータを固定したもの)でだけ有効", "The F test is valid only for nested models (one is the other with parameters held constant)")],
    report: L("各モデルの AIC / BIC とその差、入れ子なら F と P 値、選んだモデル", "AIC / BIC of each model and their difference; F and P when nested; the model chosen"),
    steps: [L("「モデル」「制約」でモデル 1、「比較」でモデル 2 を決める", "Model 1 in the Model and Constrain tabs, model 2 in the Compare tab"), L("例: 4 パラメータと、HillSlope = 1 に固定した 3 パラメータ", "Example: four parameters against three (HillSlope held at 1)")],
    alt: [L("AICc(小標本の補正)は lmfit にないため示しません", "AICc (small-sample correction) is not shown: lmfit does not provide it")], ev: L("🟢 lmfit の文書、Bates & Watts 1988", "🟢 lmfit documentation; Bates & Watts 1988") },
  { id: "mlr", fig: "reg", tags: { aim: "rel" }, t: "multiple", entry: "mlr", preset: { y: 0, x: [1, 2] }, ex: sample("multiple", 0),
    sit: L("複数の変数で 1 つの値を予測する", "Predict one value from several variables"), name: L("重回帰", "Multiple linear regression"),
    desc: L("ほかの変数をそろえたうえで、各変数の効果を推定します。", "The effect of each variable, adjusted for the others."),
    table: L("多変量の表(1 行 = 1 個体)", "Multiple variables table (one row per subject)"), path: L("多変量の表の解析 → 重回帰", "Multiple variable analyses → Multiple linear regression"),
    assume: [L("1 行 = 1 個体で、互いに独立", "One row = one independent subject"), L("残差がおおむね正規分布で、ばらつきが一定", "Residuals roughly Gaussian, constant spread"), L("例数に比べて変数を入れすぎない", "Not too many variables for the sample size")],
    report: L("各係数と 95% 信頼区間、R²", "Each coefficient with 95% CI, R²"), steps: [L("列 = 変数、行 = 個体", "Columns = variables, rows = subjects")],
    alt: [L("Y が「あり/なし」ならロジスティック回帰、数なら Poisson 回帰", "Yes/no Y: logistic regression; counts: Poisson regression")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "logistic", fig: "logistic", tags: { aim: "rel" }, t: "multiple", entry: "logistic", preset: { y: 0, x: [1, 2] }, ex: EX.logistic,
    sit: L("「あり/なし」を変数から予測する", "Predict yes/no from variables"), name: L("ロジスティック回帰", "Multiple logistic regression"),
    desc: L("各変数がオッズをどれだけ変えるかを推定します。", "How much each variable changes the odds."),
    table: L("多変量の表(Y = 0/1)", "Multiple variables table (Y = 0/1)"), path: L("多変量の表の解析 → 多重ロジスティック回帰", "Multiple variable analyses → Multiple logistic regression"),
    assume: [L("1 行 = 1 個体で、互いに独立", "One row = one independent subject"), L("イベント数に比べて変数を入れすぎない", "Not too many variables for the number of events")],
    report: L("各変数のオッズ比と 95% 信頼区間、ROC の AUC", "Odds ratio per variable with 95% CI, ROC AUC"), steps: [L("Y 列に 0/1、ほかの列に説明する変数", "Y column 0/1, predictors in the other columns")], alt: [], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "ba", fig: "ba", tags: { aim: "agree" }, t: "column", entry: "ba", preset: {}, ex: EX.ba,
    sit: L("2 つの測定法が一致するか", "Do two methods agree?"), name: L("Bland-Altman", "Bland-Altman"),
    desc: L("差の平均(偏り)と一致の限界を示します。", "The bias and the limits of agreement."),
    table: L("列の表(1 行 = 1 検体)", "Column table (one row per sample)"), path: L("列の解析 → Bland-Altman 法による測定法の比較", "Column analyses → Bland-Altman method comparison"),
    assume: [L("同じ検体を 2 つの方法で測る", "The same samples measured by both methods")], report: L("偏りと 95% 一致限界", "Bias and 95% limits of agreement"),
    steps: [L("2 つの方法の値を 2 列に", "The two methods in two columns")], alt: [L("相関係数は一致の指標になりません", "A correlation coefficient does not measure agreement"), L("一方から他方を換算するなら Deming 回帰", "To convert one method into the other: Deming regression")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "roc", fig: "roc", tags: { aim: "agree" }, t: "column", entry: "roc", preset: {}, ex: EX.roc,
    sit: L("検査値で患者と対照を見分けられるか", "Does a test value separate patients from controls?"), name: L("ROC 曲線", "ROC curve"),
    desc: L("閾値ごとの感度と特異度を描き、AUC で見分ける力を示します。", "Sensitivity and specificity at each cutoff; the AUC."),
    table: L("列の表(対照と患者を 2 列)", "Column table (controls and patients)"), path: L("列の解析 → ROC 曲線", "Column analyses → ROC Curve"),
    assume: [L("患者か対照かは別の確かな基準で決まっている", "Disease status from a reference standard"), L("1 点 = 1 人・1 検体", "One point = one subject or sample")],
    report: L("AUC と 95% 信頼区間、閾値ごとの感度・特異度", "AUC with 95% CI, sensitivity and specificity per cutoff"), steps: [L("対照の値と患者の値を 1 列ずつ", "Controls in one column, patients in another")],
    alt: [L("複数の変数で予測するならロジスティック回帰", "Several predictors: logistic regression")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "desc", fig: "hist", tags: { aim: "describe" }, t: "column", entry: "descriptive", preset: {}, ex: sample("column", 2),
    sit: L("値の分布を見る・まとめる", "Look at and summarize a distribution"), name: L("記述統計と度数分布", "Descriptive statistics, frequency distribution"),
    desc: L("平均・SD・中央値などと、ヒストグラムで分布の形を見ます。", "Mean, SD, median... and a histogram."),
    table: L("列の表(Column)", "Column table"), path: L("列の解析 → 記述統計 / 度数分布", "Column analyses → Descriptive statistics / Frequency distribution"),
    assume: [L("検定ではないので P 値は出ません", "Not a test: no P value")], report: L("n、平均、SD、SEM、中央値、四分位、95% 信頼区間", "n, mean, SD, SEM, median, quartiles, 95% CI"),
    steps: [L("値を入れる", "Enter the values")], alt: [L("外れ値は「外れ値の検出」で探す(除くかどうかは理由で決める)", "Outliers: Identify outliers (exclude only for a reason)")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "pca", fig: "clusters", tags: { aim: "describe" }, t: "multiple", entry: "pca", preset: {}, ex: sample("multiple", 0),
    sit: L("多数の変数をまとめて見る", "Summarize many variables"), name: L("主成分分析(PCA)", "Principal component analysis"),
    desc: L("相関した変数を少数の主成分にまとめ、個体の配置を見ます。", "Condenses correlated variables into a few components."),
    table: L("多変量の表(1 行 = 1 個体)", "Multiple variables table (one row per subject)"), path: L("多変量の表の解析 → 主成分分析", "Multiple variable analyses → PCA"),
    assume: [L("変数の単位が違うなら標準化(既定)", "Different units: standardize (default)"), L("主成分の数は平行分析で選ぶ(既定)", "Number of components by parallel analysis (default)")],
    report: L("各主成分の寄与率、負荷量、スコアのプロット", "Variance explained, loadings, score plot"), steps: [L("列 = 変数、行 = 個体", "Columns = variables, rows = subjects")],
    alt: [L("似た個体・変数のグループ分けには階層クラスタリング / k-means", "Grouping similar subjects or variables: hierarchical clustering / k-means")], ev: L("🟢 Prism Statistics Guide", "🟢 Prism Statistics Guide") },
  { id: "icc", fig: "rm", tags: { aim: "agree" }, t: "column", entry: "icc", preset: {}, ex: EX_AGREE.icc,
    sit: L("評価者どうし・繰り返し測定で値が一致するか(連続量・点数)", "Do raters or repeated measurements agree (measurements, scores)?"), name: L("級内相関係数 (ICC)", "Intraclass correlation (ICC)"),
    desc: L("全体のばらつきのうち、個体の違いによる割合。6 つの型をすべて示します。", "The share of the total variation that is due to differences between subjects; all six forms."),
    table: L("列の表(1 行 = 1 個体、1 列 = 1 評価者)", "Column table (one row per subject, one column per rater)"), path: L("列の解析 → 級内相関係数 (ICC)", "Column analyses → Intraclass correlation (ICC)"),
    assume: [L("どの型を報告するかは、評価者の選び方(無作為か固定か)と、絶対一致か一貫性かで決める", "Which form to report depends on how raters were chosen (random or fixed) and on absolute agreement vs. consistency"),
      L("全員が同じ評価者に評価されていないなら ICC(1,1)", "ICC(1,1) when subjects are not all rated by the same raters"), L("欠損のある個体は除かれる(リストワイズ)", "Subjects with a missing value are left out (listwise)")],
    report: L("使った型(例: ICC(2,1))、ICC と 95% 信頼区間、個体と評価者の数", "The form used (e.g. ICC(2,1)), the ICC with its 95% CI, numbers of subjects and raters"),
    steps: [L("1 行に 1 個体、1 列に 1 人の評価者(または 1 回の測定)の値", "One subject per row, one rater (or measurement) per column")],
    alt: [L("2 つの測定法の系統的なずれを見るなら Bland-Altman", "A systematic difference between two methods: Bland-Altman"), L("カテゴリの判定なら Cohen / Fleiss の κ", "Categories: Cohen's or Fleiss' kappa")],
    ev: L("🟢 Shrout & Fleiss (1979) の数値例を再現。型の名前は McGraw & Wong (1996)", "🟢 Reproduces the worked example of Shrout & Fleiss (1979); form names after McGraw & Wong (1996)") },
  { id: "kappa", fig: "mcnemar", tags: { aim: "agree" }, t: "contingency", entry: "kappa", preset: {}, ex: EX_AGREE.kappa,
    sit: L("2 人の評価者のカテゴリの判定が一致するか", "Do two raters agree on categories?"), name: L("Cohen の κ", "Cohen's kappa"),
    desc: L("偶然に一致する分を除いた一致の度合い。順序のあるカテゴリには重みつきの κ。", "Agreement beyond what chance gives; weighted kappa for ordered categories."),
    table: L("分割表(行 = 評価者 1、列 = 評価者 2)", "Contingency table (rows = rater 1, columns = rater 2)"), path: L("分割表の解析 → Cohen の κ", "Contingency analyses → Cohen's kappa"),
    assume: [L("同じ対象を 2 人が独立に判定", "The same subjects rated independently by both raters"), L("行と列のカテゴリは同じ順", "Same categories, in the same order, in rows and columns"),
      L("κ はカテゴリの頻度の偏りに左右される", "Kappa depends on how unevenly the categories are used")],
    report: L("κ(重みの種類)、95% 信頼区間、対象の数", "Kappa (with the kind of weights), its 95% CI, number of subjects"),
    steps: [L("各セルに、その判定の組み合わせになった対象の数", "Each cell: the number of subjects with that pair of ratings")],
    alt: [L("評価者が 3 人以上なら Fleiss の κ", "Three or more raters: Fleiss' kappa"), L("対応のある 2 値の割合の差を検定するなら McNemar 検定", "Testing a difference between paired proportions: McNemar's test")],
    ev: L("🟢 Cohen (1960, 1968)、Fleiss, Cohen & Everitt (1969)。R の irr / vcd と一致", "🟢 Cohen (1960, 1968); Fleiss, Cohen & Everitt (1969). Agrees with R (irr, vcd)") },
  { id: "fleiss", fig: "contingency", tags: { aim: "agree" }, t: "column", entry: "fleiss", preset: {}, ex: EX_AGREE.fleiss,
    sit: L("3 人以上の評価者のカテゴリの判定が一致するか", "Do three or more raters agree on categories?"), name: L("Fleiss の κ", "Fleiss' kappa"),
    desc: L("複数の評価者の、偶然を除いた一致の度合い。", "Agreement of several raters beyond chance."),
    table: L("列の表(1 行 = 1 対象、1 列 = 1 評価者、値 = カテゴリのコード)", "Column table (one row per subject, one column per rater, values = category codes)"), path: L("列の解析 → Fleiss の κ", "Column analyses → Fleiss' kappa"),
    assume: [L("カテゴリは名義尺度として扱う(順序は使わない)", "Categories are nominal (their order is not used)"), L("どの対象も同じ数の判定を受けている", "Every subject has the same number of ratings")],
    report: L("κ、対象・評価者・カテゴリの数", "Kappa, numbers of subjects, raters and categories"), steps: [L("カテゴリを数値のコードで入力(文字なら多変量の表)", "Enter the categories as numeric codes (text: use a Multiple variables table)")],
    alt: [L("評価者が 2 人なら Cohen の κ", "Two raters: Cohen's kappa"), L("連続量・点数なら ICC", "Measurements or scores: ICC")],
    ev: L("🟢 Fleiss (1971)。R の irr::kappam.fleiss と一致(statsmodels は κ の値のみ)", "🟢 Fleiss (1971). Agrees with irr::kappam.fleiss in R (statsmodels gives kappa only)") },
  { id: "power", fig: "dose", tags: { aim: "plan" }, t: null, free: true, entry: "power", preset: {}, ex: null,
    sit: L("実験の前に、必要な例数や検出力を見積もる", "Before the experiment: how many subjects, how much power?"), name: L("サンプルサイズと検出力", "Sample size and power"),
    desc: L("効果量・例数・有意水準・検出力のうち 3 つを決めると、残りの 1 つを求めます。", "Fix three of effect size, sample size, alpha and power; the fourth is solved for."),
    table: L("データ表は不要", "No data table"), path: L("ツールバーの「検出力」", "\"Power\" on the toolbar"),
    assume: [L("効果量は、過去のデータや、意味のある最小の差から決める(得られた結果から逆算しない)", "Take the effect size from earlier data or the smallest difference that matters, not from the result at hand"),
      L("t 検定は等分散を仮定した検定の検出力", "For t tests: the power of the test that assumes equal variances")],
    report: L("検定、効果量とその根拠、α、検出力、求めた例数、使ったソフト", "Test, effect size and where it came from, alpha, power, the resulting sample size, the software"),
    steps: [L("検定を選ぶ", "Choose the test"), L("求める値を選び、残りを入力する", "Choose what to solve for and enter the rest")],
    alt: [], ev: L("🟢 Cohen (1988)。R の pwr と一致", "🟢 Cohen (1988). Agrees with pwr in R") },
  ...CARDS_REGMETA(),
];

// ---------------------------------------------------------------- the dialog
const currentTable = () => (S.sel && S.sel.kind === "table" ? sheetOf(S.sel) : null);
const entryOf = (c, st) => (typeof c.entry === "function" ? c.entry(st) : c.entry);

export function guideDialog() {
  const Q = QUESTIONS();
  Q[0].opts.push(["plan", L("実験の計画(必要な例数・検出力)", "Planning: sample size and power")]);
  const C = CARDS();
  const st = { aim: null, dtype: null, unit: null, factors: null, groups: null, sel: null };
  const fits = (c) => Q.every((q) => {
    const v = st[q.id], t = c.tags[q.id];
    if (!v || !t || (q.id === "unit" && v === "unknown")) return true;
    return Array.isArray(t) ? t.includes(v) : t === v;
  });
  const useRank = (c) => st.dtype === "ord" && c.rank;
  const nameOf = (c) => (useRank(c) ? c.rank.name : c.name);
  const presetOf = (c) => (useRank(c) ? c.rank.preset : c.preset);
  const qEl = h("div", { class: "guide-q" });
  const rEl = h("div", { class: "guide-r" });

  const openExample = (c) => {
    d.close();
    if (c.free) return startFree(entryOf(c, st), presetOf(c)); // no data table
    const t = createTable(c.t, c.ex());
    select("table", t.id);
    startAnalysis(t, entryOf(c, st), presetOf(c));
  };
  const goTo = (c) => {
    d.close();
    if (c.free) return startFree(entryOf(c, st), presetOf(c)); // no data table
    const cur = currentTable();
    if (cur && cur.type === c.t && usedDatasets(cur).length) { startAnalysis(cur, entryOf(c, st), presetOf(c)); return; }
    const t = createTable(c.t, {});
    select("table", t.id);
    status(L(`新しい表を作りました。値を入れてから「解析」で ${c.path} を選んでください。`, `A new table was made. Enter the data, then choose ${c.path} under Analyze.`));
  };

  const draw = () => {
    let no = 0;
    put(qEl, ...Q.map((q) => {
      if (q.showIf && !q.showIf(st)) { st[q.id] = null; return null; }
      no++;
      return h("div", { class: "guide-qbox" },
        h("div", { class: "guide-qt" }, h("span", { class: "guide-no" }, String(no)), q.title),
        h("div", { class: "guide-chips" }, ...q.opts.map(([v, label]) => h("button", {
          class: `guide-chip${st[q.id] === v ? " on" : ""}`, "aria-pressed": String(st[q.id] === v),
          onclick: () => { st[q.id] = st[q.id] === v ? null : v; st.sel = null; draw(); } }, label))),
        q.term && h("div", { class: "hint" }, q.term),
        q.id === "unit" && st.unit === "unknown" && h("div", { class: "guide-warn" }, L(
          "処置を独立に割り付けた単位が 1 点です。マウス 3 匹から細胞を 100 個ずつ測っても、n は 3 です。細胞を n にすると P が小さく出すぎます(擬似反復)。1 匹から複数の値があるなら「1 個体から複数の値」を選んでください。",
          "One point is one unit that was independently assigned to a treatment. 100 cells from each of 3 mice is n = 3; counting cells as n makes P far too small (pseudoreplication). Several values per animal: choose 'Several values per subject'.")));
    }), h("details", { class: "guide-adv" }, h("summary", {}, L("パラメトリックか、順位の検定か", "Parametric or rank-based?")), h("ul", {},
      h("li", {}, L("正規性の検定の結果で自動的に決めない。データの性質と過去の経験で決める。", "Don't decide from a normality test; decide from the nature of the data and experience.")),
      h("li", {}, L("右に裾を引く値(濃度・発現量など)は、まず対数(lognormal の検定)を考える(🟢 同)。", "Right-skewed values: think of logs first (lognormal tests) (🟢 same).")),
      h("li", {}, L("点数のように段階が少ない値や、測定限界の外の値があるときは順位の検定(🟢 同)。", "Few distinct scores, or values beyond detection limits: rank tests (🟢 same).")),
      h("li", {}, L("順位の検定は平均を比べません。結論を「平均の差」として書かない(🟢 同)。", "Rank tests do not compare means; do not report them as differences between means (🟢 same).")),
      h("li", {}, L("SD が群で違いうるなら、F 検定で決めず、最初から Welch を選ぶ(🟢 同)。", "If SDs may differ, choose Welch in advance rather than from an F test (🟢 same).")))));

    const shown = C.filter(fits);
    const cur = C.find((c) => c.id === st.sel && fits(c));
    const li = (xs) => h("ul", {}, ...xs.map((s) => h("li", {}, s)));
    const detail = cur && h("div", { class: "guide-detail" },
      h("div", { class: "guide-dh" }, nameOf(cur)),
      h("dl", {},
        h("dt", {}, L("場面", "Situation")), h("dd", {}, cur.sit),
        h("dt", {}, L("表と解析", "Table and analysis")), h("dd", {}, h("code", {}, cur.table), " → ", h("code", {}, cur.path)),
        h("dt", {}, L("手順", "Steps")), h("dd", {}, h("ol", {}, ...cur.steps.map((s) => h("li", {}, s)))),
        h("dt", {}, L("前提・注意", "Assumptions")), h("dd", {}, li(useRank(cur) ? [cur.assume[0], L("正規分布は仮定しない。値の順位だけを使う", "No Gaussian assumption; only the ranks of the values are used"),
          L("平均の差の検定ではない。結論を「平均の差」として書かない", "Not a test of means; do not report it as a difference between means")] : cur.assume)),
        h("dt", {}, L("報告するもの", "Report")), h("dd", {}, useRank(cur) ? L("各群の中央値(と四分位)、P 値", "The medians (and quartiles) of the groups, the P value") : cur.report),
        ...(() => { const alt = useRank(cur) ? [L(`測った値(連続量)なら ${cur.name}`, `Measurements (continuous values): ${cur.name}`)] : cur.alt;
          return alt.length ? [h("dt", {}, L("ほかの選択肢", "Alternatives")), h("dd", {}, li(alt))] : []; })(),
        ...(cur.ev ? [h("dt", {}, L("根拠", "Evidence")), h("dd", { class: "hint" }, cur.ev)] : [])),
      h("div", { class: "guide-actions" },
        h("button", { onclick: () => openExample(cur), title: L("見本データの表とグラフを作り、この解析の設定画面を開きます", "Makes a sample table and graph and opens this analysis' parameters") }, L("例を開く", "Open an example")),
        h("button", { class: "primary", onclick: () => goTo(cur), title: L("今の表が合う種類ならその表で、違えば空の表を作ります", "Uses the current table if it is of the right kind, otherwise makes an empty one") }, L("この解析へ進む", "Go to this analysis"))));
    put(rEl,
      h("div", { class: "guide-rh" }, h("b", {}, L("実験の形から選ぶ", "Pick by the shape of the experiment")), h("span", { class: "hint" }, L(`${shown.length} 件`, `${shown.length} found`))),
      detail,
      shown.length ? h("div", { class: "guide-grid" }, ...shown.map((c) => {
        const card = h("div", { class: `guide-card${st.sel === c.id ? " on" : ""}`, tabindex: 0, role: "button",
          onclick: () => { st.sel = st.sel === c.id ? null : c.id; draw(); },
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); st.sel = st.sel === c.id ? null : c.id; draw(); } } },
          h("div", { class: "guide-fig" }), h("div", { class: "hint" }, c.sit), h("div", { class: "guide-name" }, nameOf(c)),
          h("div", { class: "guide-desc" }, useRank(c) ? L("順位にもとづいて群を比べます。", "Compares groups by ranks.") : c.desc),
          h("div", { class: "guide-foot" }, h("span", { class: "hint" }, c.table), c.src === ADD && h("span", { class: "guide-badge add" }, L("TycheStat 独自の手順", "TycheStat's own procedure"))));
        card.querySelector(".guide-fig").innerHTML = FIG[c.fig]();
        return card;
      })) : h("div", { class: "hint guide-empty" }, st.dtype === "ord" && st.factors === "2"
        ? L("点数・段階のデータで 2 要因を扱う順位の方法は TycheStat にはありません。要因を 1 つずつ分けて解析するか、統計の専門家に相談してください。", "TycheStat has no rank method for two factors. Analyze one factor at a time, or ask a statistician.")
        : L("この組み合わせに当てはまる解析はありません。質問の答えを 1 つ外してみてください。", "No analysis matches these answers. Try removing one.")));
  };
  const d = dialog({
    title: L("解析ガイド — Analysis Advisor", "Analysis Advisor"), width: 1120,
    body: h("div", { class: "guide" }, qEl, rEl),
    buttons: [{ label: L("はじめから", "Start over"), keep: true, onclick: () => { Object.keys(st).forEach((k) => { st[k] = null; }); draw(); } }, { label: L("閉じる", "Close") }],
  });
  draw();
}
