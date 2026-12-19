// Agreement between raters (intraclass correlation, Cohen's kappa, Fleiss' kappa), sample size and
// power (an analysis without a data table), and the "Statistical analysis" paragraph of a result.
// analyze.js registers these: catalog entries, default options, the request and the parameter dialogs.
import { L } from "./i18n.js";
import { h, put, S, tableOf, api, status, dialog, field, selectEl, radios, group } from "./core.js";

const hint = (...kids) => h("p", { class: "hint" }, ...kids);
const numIn = (v, on, w) => h("input", { type: "text", inputmode: "decimal", value: v ?? "", style: `width:${w || 90}px`, oninput: (e) => on(e.target.value) });

// ---------------------------------------------------------------- catalog
/** [table types, [entry, label]] added to the lists of the Analyze dialog. */
export const CATALOG_ITEMS = [
  [["column", "multiple"], ["icc", L("級内相関係数 (ICC) — 評価者・繰り返し測定の一致", "Intraclass correlation (ICC) - agreement of raters or repeated measurements")]],
  [["column", "multiple"], ["fleiss", L("Fleiss の κ — 3 人以上の評価者の一致(カテゴリ)", "Fleiss' kappa - agreement of several raters (categories)")]],
  [["contingency"], ["kappa", L("Cohen の κ — 2 人の評価者の一致", "Cohen's kappa - agreement of two raters")]],
];
export const LABELS = { power: L("サンプルサイズと検出力", "Sample size and power") };
/** Analyses that use no data table. */
export const FREE = new Set(["power"]);

export function defaultsOf(entry) {
  if (entry === "icc") return { missing: "raise" };
  if (entry === "fleiss") return { method: "fleiss", missing: "raise" };
  if (entry === "kappa") return { weights: "none" };
  if (entry === "power") {
    return { test: "ttest_ind", solve: "n", effect_mode: "standardized", effect: "", mean1: "", mean2: "", sd: "", mean_diff: "", sd_diff: "", means: "", p1: "", p2: "",
      n: "", ratio: 1, k_groups: 3, alpha: 0.05, power: 0.8, alternative: "two-sided", curve_max: "" };
  }
  return null;
}

const POWER_TESTS = () => [["ttest_ind", L("対応のない t 検定(2 群)", "Unpaired t test (two groups)")], ["ttest_paired", L("対応のある t 検定 / 1 標本の t 検定", "Paired t test / one-sample t test")],
  ["anova", L("一元配置分散分析", "One-way ANOVA")], ["proportions", L("2 つの割合の比較", "Comparison of two proportions")], ["correlation", L("相関係数の検定", "Test of a correlation coefficient")]];

export function shortNameOf(a) {
  const o = a.options || {};
  if (a.entry === "icc") return L("級内相関係数", "ICC");
  if (a.entry === "kappa") return L("Cohen の κ", "Cohen's kappa");
  if (a.entry === "fleiss") return L("Fleiss の κ", "Fleiss' kappa");
  if (a.entry === "power") return `${L("検出力", "Power")}: ${(POWER_TESTS().find(([k]) => k === o.test) || ["", ""])[1]}`;
  return null;
}

const num = (v) => { const s = String(v ?? "").trim().replace(/,/g, ""); return s === "" || !isFinite(Number(s)) ? null : Number(s); };
/** The request of an analysis of this module ({kind, options, datasets}); null for other entries. */
export function resolveOf(a, sets) {
  const o = a.options || {};
  if (a.entry === "icc") return { kind: "icc", datasets: sets, options: { missing: o.missing === "omit" ? "omit" : "raise" } };
  if (a.entry === "fleiss") return { kind: "fleiss_kappa", datasets: sets, options: { method: o.method === "randolph" ? "randolph" : "fleiss", missing: o.missing === "omit" ? "omit" : "raise" } };
  if (a.entry === "kappa") return { kind: "cohen_kappa", datasets: sets, options: { weights: ["linear", "quadratic"].includes(o.weights) ? o.weights : "none" } };
  if (a.entry === "power") {
    const means = String(o.means ?? "").split(/[,、\s]+/).map(num).filter((v) => v !== null);
    return { kind: "power", datasets: [], options: {
      test: o.test, solve: o.solve, effect_mode: o.test === "correlation" ? "standardized" : o.effect_mode, effect: num(o.effect),
      mean1: num(o.mean1), mean2: num(o.mean2), sd: num(o.sd), mean_diff: num(o.mean_diff), sd_diff: num(o.sd_diff), means, p1: num(o.p1), p2: num(o.p2),
      n: num(o.n), ratio: num(o.ratio) ?? 1, k_groups: num(o.k_groups) ?? 3, alpha: num(o.alpha), power: num(o.power),
      alternative: o.test === "anova" ? "two-sided" : o.alternative, curve_max: num(o.curve_max) } };
  }
  return null;
}

// ---------------------------------------------------------------- parameter dialogs
const missingGroup = (o, who) => group(L("欠損値があるとき", "When values are missing"), radios(o.missing || "raise", [
  ["raise", L("計算しない(ライブラリの既定)", "Do not compute (the library's default)")],
  ["omit", L(`欠損のある${who}(行)を除いて計算する`, "Exclude subjects (rows) with a missing value")]], (v) => { o.missing = v; }));

function paramsIcc(o) {
  return [["main", L("級内相関係数", "Intraclass correlation"), () => [
    hint(L("1 行 = 1 個体(対象)、1 列 = 1 人の評価者(または 1 回の測定)として計算します。6 つの型(ICC1・ICC2・ICC3 と、それぞれの k 回平均)をすべて表示します。",
      "One row per subject and one column per rater (or repeated measurement). All six forms are reported (ICC1, ICC2, ICC3 and their versions for the mean of k measurements).")),
    missingGroup(o, L("個体", "subjects")),
    hint(L("pingouin.intraclass_corr は、欠損値が 1 つでもある個体を丸ごと除きます(リストワイズ除去)。信頼区間は 95% で固定です。",
      "pingouin.intraclass_corr leaves out every subject with any missing value (listwise deletion). The confidence level is fixed at 95%.")),
  ]]];
}
function paramsKappa(o) {
  return [["main", L("Cohen の κ", "Cohen's kappa"), () => [
    hint(L("正方形の分割表を使います。行 = 評価者 1 の判定、列 = 評価者 2 の判定で、カテゴリを同じ順に並べ、セルにはその組み合わせになった対象の数を入れます。",
      "Uses a square contingency table: rows = ratings of rater 1, columns = ratings of rater 2, the same categories in the same order, each cell holding the number of subjects with that pair of ratings.")),
    group(L("重み", "Weights"), radios(o.weights || "none", [
      ["none", L("重みなし(既定。カテゴリに順序がないとき)", "Unweighted (default; categories without an order)")],
      ["linear", L("線形の重み(順序のあるカテゴリ。1 段階のずれを等しく扱う)", "Linear weights (ordered categories; each step of disagreement counts the same)")],
      ["quadratic", L("2 次の重み(順序のあるカテゴリ。大きなずれを重く扱う)", "Quadratic weights (ordered categories; large disagreements count more)")]], (v) => { o.weights = v; })),
    hint(L("重みつきの κ は、カテゴリが表の順に等間隔で並んでいるものとして計算します。信頼区間は 95% で固定です(statsmodels)。",
      "The weighted kappa treats the categories as equally spaced in the order of the table. The confidence level is fixed at 95% (statsmodels).")),
  ]]];
}
function paramsFleiss(o) {
  return [["main", L("Fleiss の κ", "Fleiss' kappa"), () => [
    hint(L("1 行 = 1 つの対象、1 列 = 1 人の評価者で、セルにはカテゴリ(数値のコード。多変量の表では文字も可)を入れます。",
      "One row per subject and one column per rater; each cell holds the category (a numeric code; text is allowed in a Multiple variables table).")),
    group(L("偶然の一致の求め方", "Chance agreement"), radios(o.method || "fleiss", [
      ["fleiss", L("Fleiss(既定。全評価者を合わせたカテゴリの割合から)", "Fleiss (default; from the category proportions pooled over the raters)")],
      ["randolph", L("Randolph(1 / カテゴリ数。周辺度数を固定しない)", "Randolph (1 / number of categories; free marginals)")]], (v) => { o.method = v; })),
    missingGroup(o, L("対象", "subjects")),
    hint(L("statsmodels が返すのは κ の値だけです(標準誤差・信頼区間・検定はありません)。", "statsmodels returns only the value of kappa (no standard error, confidence interval or test).")),
  ]]];
}

function paramsPower(o, redraw) {
  const T = o.test, ind = T === "ttest_ind" || T === "proportions";
  const raw = o.effect_mode === "raw" && T !== "correlation";
  const esName = { ttest_ind: "Cohen's d", ttest_paired: "d", anova: "Cohen's f", proportions: "Cohen's h", correlation: "r" }[T];
  const nLabel = { ttest_ind: L("群 1 の例数 n1:", "Sample size of group 1 (n1):"), proportions: L("群 1 の例数 n1:", "Sample size of group 1 (n1):"),
    ttest_paired: L("対の数(1 標本では例数):", "Number of pairs (subjects for one sample):"), anova: L("1 群あたりの例数:", "Sample size per group:"), correlation: L("例数(XY の対の数):", "Sample size (number of XY pairs):") }[T];
  const rawLabel = { ttest_ind: L("平均と SD から計算する", "From the means and the SD"), ttest_paired: L("差の平均と差の SD から計算する", "From the mean and SD of the differences"),
    anova: L("各群の平均と SD から計算する", "From the group means and the SD"), proportions: L("2 つの割合から計算する", "From the two proportions") }[T];
  const set = (k) => (v) => { o[k] = v; };
  return [["main", L("サンプルサイズと検出力", "Sample size and power"), () => [
    field(L("検定:", "Test:"), selectEl(T, POWER_TESTS(), (v) => { o.test = v; redraw(); })),
    group(L("求める値(ほかの 3 つを入力します)", "Solve for (enter the other three)"), radios(o.solve, [
      ["n", L("例数", "Sample size")], ["power", L("検出力", "Power")], ["effect", L("検出できる効果量", "Detectable effect size")], ["alpha", L("有意水準 α", "Significance level alpha")]], (v) => { o.solve = v; redraw(); })),
    o.solve !== "effect" && group(L("効果量", "Effect size"),
      T !== "correlation" && radios(raw ? "raw" : "standardized", [["standardized", L(`標準化した効果量 (${esName}) を入力する`, `Enter the standardized effect size (${esName})`)], ["raw", rawLabel]], (v) => { o.effect_mode = v; redraw(); }),
      !raw && field(T === "correlation" ? L("相関係数 r:", "Correlation coefficient r:") : `${esName}:`, numIn(o.effect, set("effect"))),
      raw && T === "ttest_ind" && [field(L("群 1 の平均:", "Mean of group 1:"), numIn(o.mean1, set("mean1"))), field(L("群 2 の平均:", "Mean of group 2:"), numIn(o.mean2, set("mean2"))),
        field(L("群内の SD(2 群に共通):", "SD within groups (common to both):"), numIn(o.sd, set("sd"))), hint(L("d = (群 1 の平均 − 群 2 の平均) / SD", "d = (mean of group 1 - mean of group 2) / SD"))],
      raw && T === "ttest_paired" && [field(L("差の平均:", "Mean of the differences:"), numIn(o.mean_diff, set("mean_diff"))), field(L("差の SD:", "SD of the differences:"), numIn(o.sd_diff, set("sd_diff"))),
        hint(L("d = 差の平均 / 差の SD。対になった値の差の SD で、各条件の SD ではありません。1 標本の検定では (平均 − 仮説の値) と SD を入れます。",
          "d = mean of the differences / SD of the differences: the SD of the paired differences, not of each condition. For a one-sample test enter (mean - hypothesized value) and the SD."))],
      raw && T === "anova" && [field(L("各群の平均(カンマ区切り):", "Group means (separated by commas):"), numIn(o.means, set("means"), 220)), field(L("群内の SD(各群に共通):", "SD within groups (common to all):"), numIn(o.sd, set("sd"))),
        hint(L("f は statsmodels の effectsize_oneway で計算します(群の平均の SD / 群内の SD)。群の数は入力した平均の数になります。", "f is computed by statsmodels' effectsize_oneway (SD of the group means / SD within groups). The number of groups is the number of means entered."))],
      raw && T === "proportions" && [field(L("群 1 の割合 (0〜1):", "Proportion of group 1 (0-1):"), numIn(o.p1, set("p1"))), field(L("群 2 の割合 (0〜1):", "Proportion of group 2 (0-1):"), numIn(o.p2, set("p2"))),
        hint(L("h = 2·asin√p1 − 2·asin√p2(statsmodels の proportion_effectsize)", "h = 2·asin√p1 - 2·asin√p2 (statsmodels' proportion_effectsize)"))]),
    o.solve !== "n" && field(nLabel, numIn(o.n, set("n"))),
    ind && field(L("例数の比 n2 / n1:", "Ratio of sample sizes n2 / n1:"), numIn(o.ratio, set("ratio"))),
    T === "anova" && !(raw && o.solve !== "effect") && field(L("群の数:", "Number of groups:"), numIn(o.k_groups, set("k_groups"))),
    o.solve !== "alpha" && field(L("有意水準 α:", "Significance level alpha:"), numIn(o.alpha, set("alpha"))),
    o.solve !== "power" && field(L("検出力:", "Power:"), numIn(o.power, set("power"))),
    T !== "anova" && field(L("対立仮説:", "Alternative hypothesis:"), selectEl(o.alternative || "two-sided", [["two-sided", L("両側(既定)", "Two-sided (default)")],
      ["larger", L("片側(効果量 > 0 の向き)", "One-sided (effect size > 0)")], ["smaller", L("片側(効果量 < 0 の向き)", "One-sided (effect size < 0)")]], (v) => { o.alternative = v; })),
    group(L("検出力曲線(検出力 対 例数)", "Power curve (power against sample size)"),
      field(L("例数の上限(空欄 = 自動):", "Largest sample size (blank = automatic):"), numIn(o.curve_max, set("curve_max")))),
    hint(L("データ表は使いません。計算は statsmodels.stats.power(相関は pingouin.power_corr)が行います。t 検定の検出力は等分散を仮定した検定のものです。",
      "No data table is used. statsmodels.stats.power does the calculation (pingouin.power_corr for a correlation). The power of a t test is that of the test assuming equal variances.")),
  ]]];
}
/** The tabs of the parameter dialog for an entry of this module, as [[key, label, build]] (null for other entries). */
export function paramsOf(entry, o, redraw) {
  if (entry === "icc") return paramsIcc(o);
  if (entry === "kappa") return paramsKappa(o);
  if (entry === "fleiss") return paramsFleiss(o);
  if (entry === "power") return paramsPower(o, redraw);
  return null;
}

// ---------------------------------------------------------------- "Statistical analysis" paragraph
const itemOf = (a) => ({ name: a.name, table: (tableOf(a.tableId) || {}).name || null, kind: a.entry, result: a.result });
/** A dialog with the methods paragraph of this result sheet, or of every analysis of the project.
 *  `run` is runAnalysis of analyze.js (results not yet computed are computed first). */
export function methodsDialog(a, run) {
  const area = h("textarea", { class: "methods-text", rows: 14, style: "width:100%", readonly: true });
  const st = { scope: "one" };
  const skipped = h("p", { class: "hint" });
  const load = async () => {
    area.value = L("作成中…", "Writing...");
    put(skipped);
    try {
      const list = st.scope === "all" ? S.project.analyses : [a];
      for (const x of list) await run(x);
      const ok = list.filter((x) => x.result && !x.error);
      const res = await (await api("/api/methods", { items: ok.map(itemOf) })).json();
      area.value = res.text || "";
      if (ok.length < list.length) put(skipped, L(`結果のない解析 ${list.length - ok.length} 件は含めていません。`, `${list.length - ok.length} analysis sheet(s) without a result are not included.`));
    } catch (err) { area.value = ""; status(err.message); put(skipped, err.message); }
  };
  dialog({
    title: L("論文用の「統計解析」の文章", "\"Statistical analysis\" paragraph for a paper"), width: 760,
    body: h("div", {},
      S.project.analyses.length > 1 && radios(st.scope, [["one", L("この解析だけ", "This analysis only")], ["all", L(`プロジェクトのすべての解析(${S.project.analyses.length} 件)を 1 つの文章に`, `All ${S.project.analyses.length} analyses of the project in one paragraph`)]], (v) => { st.scope = v; load(); }),
      area, skipped,
      hint(L("結果のシートに表示されている内容(解析の名前、設定の行、多重比較の表の名前、関数とバージョン、文献)とアプリのバージョンだけから作った下書きです。新しい計算はしていません。正規性などの前提、標本の大きさの決め方、データの除外、平均 ± SD などの表し方は含まれないので、必要に応じて書き足してください。",
        "A draft made only from what the result sheets show (name of the analysis, rows stating a setting, titles of the multiple comparison tables, functions with versions, references) and the version of the app. Nothing is computed. It says nothing about assumptions such as normality, how the sample size was chosen, exclusions, or how values are summarized (mean ± SD ...): add these as needed."))),
    buttons: [{ label: L("コピー", "Copy"), primary: true, keep: true, onclick: async () => { try { await navigator.clipboard.writeText(area.value); status(L("文章をコピーしました", "Paragraph copied")); } catch (e) { area.select(); } return false; } },
      { label: L("閉じる", "Close") }],
  });
  load();
}
