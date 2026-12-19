// Analyses: the "Analyze Data" dialog, the parameters dialogs and the results sheets.
// Choose an analysis and the data sets, set the parameters in a tabbed dialog,
// read the results on a sheet that stays linked to the data.
import { L, P } from "./i18n.js";
import { DERIVE_KIND, isSummary, makeDerived, refreshDerived } from "./table.js";
import {
  h, put, S, uid, tableOf, touch, status, select, payload, groupNames, usedDatasets, letter, api,
  dialog, field, selectEl, radios, check, group, tabs,
} from "./core.js";
import * as AG from "./agreement.js";
import { REGMETA } from "./analyze_regmeta.js";

// ---------------------------------------------------------------- catalog
// [key or null when not available, label]; the lists are grouped by the kind of data table they analyse
const CATALOG = [
  { title: L("変換、正規化など", "Transform, Normalize..."), types: [], generic: true, items: [["d_transform", P("Transform", "変換"), ["xy", "column", "grouped"]],
    ["d_transformx", P("Transform Concentrations (X)", "濃度 (X) の変換"), ["xy"]], ["d_normalize", P("Normalize", "正規化"), ["xy", "column", "grouped"]],
    ["d_prune", P("Prune rows", "行の間引き"), ["xy", "column", "grouped"]], ["d_baseline", P("Remove baseline and column math", "ベースラインの除去と列の演算"), ["xy", "column", "grouped"]],
    ["d_transpose", P("Transpose X and Y", "X と Y の入れ替え"), ["xy", "column", "grouped"]],
    ["fraction", P("Fraction of total", "合計に対する割合"), ["contingency", "parts", "column", "grouped", "xy"]]] },
  { title: L("XY の解析", "XY analyses"), types: ["xy"], items: [["nonlin", L("非線形回帰(カーブフィット)", "Nonlinear regression (curve fit)")], ["linreg", L("線形回帰", "Linear regression")],
    ["spline", P("Fit spline/LOWESS", "スプライン / LOWESS")], ["smooth", P("Smooth, differentiate or integrate curve", "曲線の平滑化・微分・積分")], ["auc", P("Area under curve", "曲線下面積")],
    ["deming", P("Deming (Model II) linear regression", "Deming 回帰 (Model II)")], ["rowmeans", P("Row means with SD or SEM", "行の平均と SD / SEM")], ["corr", P("Correlation", "相関")],
    ["interp", P("Interpolate a standard curve", "標準曲線からの内挿")]] },
  { title: L("列の解析", "Column analyses"), types: ["column"], items: [["ttests", L("t 検定(とノンパラメトリック検定)", "t tests (and nonparametric tests)")],
    ["oneway", L("一元配置分散分析(とノンパラメトリック)", "One-way ANOVA (and nonparametric)")], ["onesample", P("One sample t and Wilcoxon test", "1 標本の t 検定と Wilcoxon 検定")],
    ["descriptive", L("記述統計", "Descriptive Statistics")], ["normality", L("正規性の検定", "Normality and Lognormality Tests")],
    ["freq", P("Frequency distribution", "度数分布")], ["roc", P("ROC Curve", "ROC 曲線")], ["ba", P("Bland-Altman method comparison", "Bland-Altman 法による測定法の比較")], ["outliers", P("Identify outliers", "外れ値の検出")],
    ["pstack", P("Analyze a stack of P values", "複数の P 値の解析")], ["corr", P("Correlation", "相関")],
    ["beta", L("Beta 回帰(割合の比較)— TycheStat の追加", "Beta regression (comparing proportions) - added by TycheStat")]] },
  { title: L("グループの解析", "Grouped analyses"), types: ["grouped"], items: [["twoway", L("二元配置分散分析", "Two-way ANOVA (and mixed model)")],
    ["threeway", P("Three-way ANOVA", "三元配置分散分析")], ["rowmeans", P("Row means with SD or SEM", "行の平均と SD / SEM")], ["multt", L("行ごとの t 検定(とノンパラメトリック検定)", "Multiple t tests (and nonparametric tests) - one per row")],
    ["beta", L("Beta 回帰(割合の比較)— TycheStat の追加", "Beta regression (comparing proportions) - added by TycheStat")]] },
  { title: L("分割表の解析", "Contingency table analyses"), types: ["contingency"], items: [["chisq", P("Chi-square (and Fisher's exact) test", "χ² 検定(と Fisher の正確検定)")],
    ["fraction", P("Fraction of total", "合計に対する割合")]] },
  { title: L("生存時間の解析", "Survival analyses"), types: ["survival"], items: [["survival", P("Survival curve", "生存曲線")],
    ["cuminc", L("累積発生率(競合リスク)", "Cumulative incidence (competing risks)")]] },
  { title: L("全体に対する割合の解析", "Parts of whole analyses"), types: ["parts"], items: [["fraction", P("Fraction of total", "合計に対する割合")],
    ["gof", P("Compare observed distribution with expected", "観測分布と期待分布の比較")]] },
  { title: L("多変量の表の解析", "Multiple variable analyses"), types: ["multiple"], items: [["corr", P("Correlation matrix", "相関行列")], ["ttests_mv", L("t 検定(とノンパラメトリック検定)— 変数を選んで", "t tests (and nonparametric tests) from variables")],
    ["survival_mv", L("生存曲線 — 変数を選んで", "Survival curves from variables")], ["nonlin_mv", L("非線形回帰 — 変数を選んで", "Nonlinear regression from variables")], ["multifactor", P("Multifactor ANOVA", "多因子分散分析")], ["mlr", P("Multiple linear regression", "重回帰")],
    ["logistic", P("Multiple logistic regression", "多重ロジスティック回帰")], ["poisson", P("Poisson regression", "Poisson 回帰")], ["cox", P("Cox proportional hazards regression", "Cox 比例ハザード回帰")], ["pca", P("Principal Component Analysis (PCA)", "主成分分析 (PCA)")], ["hclust", P("Hierarchical clustering", "階層クラスタリング")], ["kmeans", P("K-means clustering", "k-means クラスタリング")], ["descriptive", L("記述統計", "Descriptive Statistics")], ["outliers", P("Identify outliers", "外れ値の検出")]] },
  { title: L("入れ子の表の解析", "Nested analyses"), types: ["nested"], items: [["nestedt", P("Nested t test", "入れ子の t 検定")], ["nested1", P("Nested one-way ANOVA", "入れ子の一元配置分散分析")]] },
];
// equivalence test and estimation plot (Column tables)
CATALOG.find((c) => !c.generic && c.types.includes("column")).items.push(["tost", L("同等性の検定 (TOST)", "Equivalence test (TOST)")], ["estimation", L("推定プロット(平均の差とブートストラップ信頼区間)", "Estimation plot (differences between means with bootstrap CI)")]);
// Bayesian mixed-effects model (Nested tables, and Column tables with rows = subjects)
CATALOG.find((c) => !c.generic && c.types.includes("nested")).items.push(["bayesnested", L("Bayes の混合効果モデル(事後分布の推定)", "Bayesian mixed-effects model (posterior estimation)")]);
CATALOG.find((c) => !c.generic && c.types.includes("column")).items.push(["bayesrm", L("Bayes の混合効果モデル(反復測定、行 = 個体)", "Bayesian mixed-effects model (repeated measures, rows = subjects)")]);
// agreement between raters (agreement.js)
for (const [types, item] of AG.CATALOG_ITEMS) for (const c of CATALOG) if (!c.generic && c.types.some((x) => types.includes(x))) c.items.push(item);
for (const c of CATALOG) if (!c.generic) c.items.push(...c.types.flatMap((ty) => REGMETA.catalog(ty))); // robust / negative binomial / ordinal regression, partial correlation, meta-analysis
const ENTRY_LABEL = { ...Object.fromEntries(CATALOG.flatMap((c) => c.items.filter(([k]) => k))), d_fraction: P("Fraction of total", "合計に対する割合") };
Object.assign(ENTRY_LABEL, AG.LABELS);

function defaults(entry, t) {
  if (AG.defaultsOf(entry)) return AG.defaultsOf(entry);
  { const d = REGMETA.defaults(entry, t); if (d) return d; }
  if (entry === "ttests") return { design: "unpaired", gaussian: true, test: "equal", tails: "two", direction: "a_b", conf: 95, pratt: false, p_method: "auto", f_test: true };
  if (entry === "oneway") return { matched: false, gaussian: true, equalSD: true, sphericity: "gg", compare: "none", control: 0, mode: "test", test: "", fdr: "fdr_tsbky", swap: false, conf: 95, drop_incomplete: false, missing: "refuse", pairs: [], p_method: "auto" };
  if (entry === "twoway") return { versus: "all", control_col: 0, control_row: 0, error: hasR("mixed") ? "model" : "separate", matching: "none", sphericity: "gg", ss_type: 3, row_factor: "", col_factor: "", compare: "none", family_scope: "per", mode: "test", test: "sidak", fdr: "fdr_tsbky", conf: 95, between_test: "student", drop_incomplete: false, missing: "refuse" };
  if (entry === "descriptive") return { items: ["minmax", "mean"], conf: 95, quantile: "weibull" };
  if (entry === "normality") return { tests: ["ad", "dagostino", "shapiro", "ks"], alpha: 0.05 };
  if (entry === "nonlin") return { model: "logdose4", fixed: {}, resid: [] };
  if (entry === "multt") return { design: "unpaired", gaussian: true, test: "unpaired", variance: "row", approach: "fdr", decision: "fdr_tsbky", sig: "holm-sidak", alpha: 0.05, q: 1, transform: "none", scale: "percent", volcano: true, volcano_y: "p", volcano_labels: false };
  const u = usedDatasets(t);
  if (entry === "d_transform") return { y_func: "none", k: 1, x_func: "none", kx: 1 };
  if (entry === "d_transformx") return { replace_zero: true, zero_value: 1e-10, units: "none", factor: 1000, log: "log10" };
  if (entry === "d_normalize") return { subcolumns: "average", zero_is: "smallest", zero: 0, hundred_is: "largest", hundred: 100, display: "percent" };
  if (entry === "d_prune") return { how: t.type === "xy" ? "range" : "average", from: "", to: "", every: 2 };
  if (entry === "d_baseline") return { where: "column", base_column: groupNames(t)[u[0] ?? 0], average_base: false, base_rows: "first", n_rows: 1, calc: "diff" };
  if (entry === "d_fraction") return { divide: "column", display: "fraction" };
  if (entry === "d_transpose") return { kind: "grouped", set_titles: "titles", x_values: "numbers" };
  if (entry === "onesample") return { test: "t", mu: 0, tails: "two", conf: 95, pratt: false, p_method: "auto" };
  if (entry === "tost") return { design: "unpaired", usevar: "pooled", low: "", upp: "", mu: 0, alpha: 0.05, direction: "a_b" };
  if (entry === "estimation") return { control: u[0] ?? 0, conf: 95, n_boot: 9999, seed: 20261214 };
  if (entry === "freq") return { create: "freq", tabulate: "count", bin_width: "", first_center: "" };
  if (entry === "roc") return { control: u[0] ?? 0, patient: u[1] ?? 1, conf: 95, report: "percent", prop_ci: "wilson" };
  if (entry === "ba") return { a: u[0] ?? 0, b: u[1] ?? 1, calc: "diff_ab" };
  if (entry === "outliers") return { method: "grubbs", alpha: 0.05 };
  if (entry === "pstack") return { column: u[0] ?? 0, approach: "fdr", fdr: "fdr_tsbky", q: 1, sig: "holm-sidak", alpha: 0.05 };
  if (entry === "corr") return { method: "pearson", tails: "two", pairs: t.type === "xy" ? "control" : "matrix", conf: 95, control: u[0] ?? 0, a: u[0] ?? 0, b: u[1] ?? 1 };
  if (entry === "mlr") return { y: u[0] ?? 0, x: [], intercept: true, conf: 95 };
  if (entry === "logistic") return { y: u[0] ?? 0, x: [], conf: 95 };
  if (entry === "poisson") return { y: u[0] ?? 0, x: [], conf: 95 };
  if (entry === "ttests_mv") return { ...defaults("ttests", t), y: u[0] ?? 0, group: u[1] ?? 1, subject: null };
  if (entry === "survival_mv") return { ...defaults("survival", t), time: u[0] ?? 0, event: u[1] ?? 1, group: null };
  if (entry === "nonlin_mv") return { ...defaults("nonlin", t), x_var: u[0] ?? 0, y: u[1] ?? 1, group: null };
  if (entry === "multifactor") return { y: u[0] ?? 0, factors_idx: [], interactions: 2, effect_sizes: false };
  if (entry === "hclust") return { vars: [], cluster: "rows", col_scale: "standardize", row_scale: "none", distance: "euclidean", linkage: "complete", k_rows: "", k_columns: "" };
  if (entry === "kmeans") return { vars: [], col_scale: "standardize", k_min: 2, k_max: 6, k_show: 3, seed: 1 + Math.floor(Math.random() * 2147483000) };
  if (entry === "pca") return { vars: [], scaling: "standardize", select: "parallel", n_sim: 1000, percentile: 95, seed: 1 + Math.floor(Math.random() * 2147483000), cutoff: 1, k: 2, target: 80, graph_x: "", graph_y: "", color_by: null, ellipse: "", ellipse_level: 95, point_labels: "none", label_var: null, label_biplot: false, label_repel: true };
  if (entry === "cox") return { time: u[0] ?? 0, event: u[1] ?? 1, event_code: 1, censor_code: 0, other: "missing", x: [], ties: "efron", conf: 95 };
  if (entry === "bayesnested" || entry === "bayesrm") return { swap: false, conf: 95, interval: "eti", compare: "control", control: u[0] ?? 0, draws: 2500, seed: 1, target_accept: 0.99, sensitivity: true };
  if (entry === "nestedt" || entry === "nested1") return { swap: false, conf: 95, compare: "none", method: "", control: u[0] ?? 0 };
  if (entry === "threeway") return { f1: "", f2: "", f3: "", ss_type: 3, compare: "none" };
  if (entry === "auc") return { baseline: 0, below: false, min_height: 10 };
  if (entry === "smooth") return { calc: "none", neighbors: 0, order: 2, start: 0 };
  if (entry === "spline") return { method: "lowess", frac: 0.667 };
  if (entry === "deming") return { ratio: 1, conf: 95 };
  if (entry === "interp") return { model: "line" };
  if (entry === "rowmeans") return { calc: "sem", scope: "each", conf: 95 };
  if (entry === "chisq") return { test: "fisher", sided: "two", conf: 95, effects: [], rr_ci: "koopman", or_ci: "woolf", prop_ci: "wilson" };
  if (entry === "fraction") return { divide: "column", display: "fraction", ci: true, conf: 95, prop_ci: "wilson" };
  if (entry === "survival") return { event_code: 1, censor_code: 0, tests: ["logrank", "gehan"], tabulate: "percent", conf: 95 };
  if (entry === "cuminc") return { censor_code: 0, ci: "log-log", var_type: "Aalen", total: true, tabulate: "percent", conf: 95, event_names: "" };
  if (entry === "gof") return { column: usedDatasets(t)[0] ?? 0, expected_as: "number", expected: [], test: "binomial" };
  if (entry === "beta") return { scale: "percent", control: 0, approach: "sig", decision: "fdr_tsbky", sig: "holm-sidak", alpha: 0.05, q: 5 };
  return {};
}

// ---------------------------------------------------------------- which test the choices mean
function ttestKey(o) {
  const logn = o.gaussian && o.lognormal;
  const ok = o.design === "paired" ? (logn ? ["ratio"] : o.gaussian ? ["paired", "ratio"] : ["wilcoxon"])
    : (logn ? ["lognormal", "lognormal_welch"] : o.gaussian ? ["equal", "welch"] : ["mw", "ks"]);
  return ok.includes(o.test) ? o.test : ok[0];
}
function onewayDesign(o) {
  if (o.matched) return o.gaussian ? "rm" : "friedman";
  return o.gaussian ? (o.equalSD ? "ordinary" : "welch") : "kruskal";
}
/** Multiple comparison tests offered for a design; the first one is the default. */
const hasR = (what) => !!(S.meta.r && S.meta.r[what]);
const viaR = () => L("(R の emmeans で計算)", " (computed by emmeans in R)");
function onewayTests(design, compare, o) {
  const rec = L("(推奨)", " (recommended)");
  if (design === "ordinary") {
    if (compare === "pairs") return [["sidak", `Šídák${rec}`], ["bonferroni", "Bonferroni"], ["holm-sidak", "Holm-Šídák"]];
    return [compare === "control" ? ["dunnett", `Dunnett${rec}`] : ["tukey", `Tukey${rec}`], ["bonferroni", "Bonferroni"], ["sidak", "Šídák"], ["holm-sidak", "Holm-Šídák"]];
  }
  if (design === "welch") return compare !== "all" ? [] : [["dunnett_t3", `Dunnett T3${L("(各群 n < 50 のとき推奨)", " (recommended for n < 50 per group)")}`], ["games_howell", `Games-Howell${L("(標本が大きいとき推奨)", " (recommended for large samples)")}`], ["tamhane_t2", "Tamhane T2"]];
  if (design === "rm") {
    const base = [["sidak", "Šídák"], ["bonferroni", "Bonferroni"], ["holm-sidak", "Holm-Šídák"]];
    // with the ANOVA residual as error term (sphericity assumed, or the mixed model): Tukey / Dunnett through R
    if (hasR("emmeans") && o && compare !== "pairs" && (o.sphericity === "assumed" || o.missing === "mixed")) {
      return [...base, compare === "control" ? ["dunnett", `Dunnett${viaR()}`] : ["tukey", `Tukey${viaR()}`]];
    }
    return base;
  }
  return [["dunn", "Dunn"]];
}
function onewayMethod(o) {
  const design = onewayDesign(o);
  const nonpar = design === "kruskal" || design === "friedman";
  if (o.mode === "none") return nonpar ? "dunn_uncorrected" : "lsd";
  if (o.mode === "fdr" && !nonpar && design !== "welch") return o.fdr || "fdr_tsbky";
  const tests = onewayTests(design, o.compare, o);
  if (!tests.length) return null;
  return tests.some(([k]) => k === o.test) ? o.test : tests[0][0];
}
const TEST_NAME = {
  equal: L("対応のない t 検定", "Unpaired t test"), welch: L("Welch の t 検定", "Welch's t test"), paired: L("対応のある t 検定", "Paired t test"),
  ratio: L("比の対応のある t 検定", "Ratio paired t test"), lognormal: L("lognormal の t 検定", "Lognormal t test"), lognormal_welch: L("lognormal の Welch の t 検定", "Lognormal Welch's t test"), mw: L("Mann-Whitney 検定", "Mann-Whitney test"), ks: L("Kolmogorov-Smirnov 検定", "Kolmogorov-Smirnov test"),
  wilcoxon: L("Wilcoxon 検定", "Wilcoxon test"),
  ordinary: L("通常の一元配置分散分析", "Ordinary one-way ANOVA"), welchA: L("Brown-Forsythe と Welch の分散分析", "Brown-Forsythe and Welch ANOVA"),
  rm: L("反復測定の一元配置分散分析", "RM one-way ANOVA"), kruskal: L("Kruskal-Wallis 検定", "Kruskal-Wallis test"), friedman: L("Friedman 検定", "Friedman test"),
};
function shortName(a) {
  const o = a.options;
  if (AG.shortNameOf(a)) return AG.shortNameOf(a);
  if (REGMETA.shortName(a)) return REGMETA.shortName(a);
  if (a.entry === "ttests" || a.entry === "ttests_mv") return TEST_NAME[ttestKey(o)];
  if (a.entry === "oneway") { const d = onewayDesign(o); return (o.gaussian && o.lognormal ? L("lognormal の", "Lognormal ") : "") + TEST_NAME[d === "welch" ? "welchA" : d]; }
  if (a.entry === "twoway") return o.matching === "none" ? L("二元配置分散分析", "2way ANOVA") : L("反復測定の二元配置分散分析", "2way RM ANOVA");
  if (a.entry === "descriptive") return L("記述統計", "Descriptive statistics");
  if (a.entry === "normality") return L("正規性の検定", "Normality and Lognormality Tests");
  if (a.entry === "nonlin" && o.compare) return L("非線形回帰: モデルの比較", "Nonlin fit: model comparison");
  if (a.entry === "cuminc") return L("累積発生率", "Cumulative incidence");
  if (a.entry === "nonlin") return L("非線形回帰", "Nonlin fit");
  if (a.entry === "linreg") return L("線形回帰", "Linear reg.");
  if (a.entry === "multt") {
    const k = multTestKey(o);
    return { unpaired: L("行ごとの t 検定", "Multiple t tests"), paired: L("行ごとの対応のある t 検定", "Multiple paired t tests"), ratio: L("行ごとの比の対応のある t 検定", "Multiple ratio paired t tests"),
      mw: L("行ごとの Mann-Whitney 検定", "Multiple Mann-Whitney tests"), ks: L("行ごとの K-S 検定", "Multiple K-S tests"), wilcoxon: L("行ごとの Wilcoxon 検定", "Multiple Wilcoxon tests") }[k];
  }
  if (a.entry === "beta") return L("Beta 回帰", "Beta regression");
  if (a.entry === "tost") return L("同等性の検定", "Equivalence test");
  if (a.entry === "bayesnested" || a.entry === "bayesrm") return L("Bayes の混合効果モデル", "Bayesian mixed model");
  if (a.entry === "estimation") return L("推定プロット", "Estimation plot");
  if (a.entry === "chisq") return { fisher: L("Fisher の正確検定", "Fisher's exact test"), yates: L("χ² 検定", "Chi-square"), chi2: L("χ² 検定", "Chi-square"), trend: L("傾向の χ² 検定", "Chi-square for trend") }[o.test] || L("分割表", "Contingency");
  if (a.entry === "fraction") return L("合計に対する割合", "Fraction of total");
  if (a.entry === "survival") return L("生存曲線", "Survival");
  if (a.entry === "gof") return L("観測と期待の比較", "Observed vs. expected");
  const SHORT = { onesample: o.test === "wilcoxon" ? L("Wilcoxon の符号付き順位検定", "Wilcoxon signed rank") : o.test === "lognormal" ? L("lognormal の 1 標本 t 検定", "Lognormal one sample t") : L("1 標本の t 検定", "One sample t test"),
    freq: L("度数分布", "Frequency distribution"), roc: L("ROC 曲線", "ROC"), ba: "Bland-Altman", outliers: L("外れ値", "Outliers"), pstack: L("P 値の解析", "P value stack"),
    corr: L("相関", "Correlation"), mlr: L("重回帰", "Multiple regression"), logistic: L("ロジスティック回帰", "Logistic regression"), poisson: L("Poisson 回帰", "Poisson regression"), cox: L("Cox 回帰", "Cox regression"), pca: "PCA", hclust: L("階層クラスタリング", "Hierarchical clustering"), multifactor: L("多因子分散分析", "Multifactor ANOVA"), survival_mv: L("生存曲線", "Survival"), nonlin_mv: L("非線形回帰", "Nonlin fit"), kmeans: "K-means", nestedt: L("入れ子の t 検定", "Nested t test"),
    nested1: L("入れ子の一元配置分散分析", "Nested 1way ANOVA"), threeway: L("三元配置分散分析", "3way ANOVA"), auc: L("曲線下面積", "AUC"), spline: L("スプライン", "Spline"),
    smooth: { none: L("平滑化", "Smoothed"), d1: L("微分", "Derivative"), d2: L("2 次の微分", "2nd derivative"), integral: L("積分", "Integral") }[o.calc] || L("平滑化", "Smoothed"),
    deming: L("Deming 回帰", "Deming"), interp: L("内挿", "Interpolated"), rowmeans: L("行の平均", "Row means") };
  if (SHORT[a.entry]) return SHORT[a.entry];
  return a.entry;
}
/** Sheets are named after what they hold unless the user renamed them. */
export function refreshNames() {
  for (const a of S.project.analyses) {
    const t = tableOf(a.tableId);
    if (!a.customName && t) a.name = L(`${shortName(a)}: ${t.name}`, `${shortName(a)} of ${t.name}`);
    if (!a.customName && !t && AG.FREE.has(a.entry)) a.name = shortName(a); // an analysis without a data table
  }
  for (const g of S.project.graphs) {
    const t = tableOf(g.tableId);
    const ra = g.fromResult && S.project.analyses.find((x) => x.id === g.analysisId);
    if (!g.customName && ra) g.name = g.resultKey && g.suffix ? `${ra.name}: ${g.suffix}` : ra.name;
    else if (!g.customName && t) g.name = g.suffix ? `${t.name} ${g.suffix}` : t.name;
  }
}

function twowayTests(o) {
  const base = [["sidak", "Šídák"], ["bonferroni", "Bonferroni"], ["holm-sidak", "Holm-Šídák"]];
  const special = o.versus === "control" ? ["dunnett", "Dunnett"] : ["tukey", "Tukey"];
  if (o.family_scope === "all") return base; // Tukey / Dunnett work within each row (or column) family
  // ordinary two-way ANOVA: emmeans on the linear model
  if (o.matching === "none" && hasR("emmeans")) return [...base, [special[0], `${special[1]}${viaR()}`]];
  // repeated measures: estimated marginal means of the ANOVA model (lmer or aov + emmeans)
  if (o.matching !== "none" && hasR("mixed") && o.error === "model") return [...base, [special[0], `${special[1]}${L("(R のモデル + emmeans で計算)", " (computed from the model by emmeans in R)")}`]];
  return base;
}
function missingGroup(o, what) {
  const cur = o.missing || (o.drop_incomplete ? "drop" : "refuse");
  return [group(L("欠損値があるとき", "When values are missing"), radios(cur, [
    ["refuse", L("常に反復測定の分散分析を使う(欠損があれば結果を出さない)", "Use repeated measures ANOVA always (no results if a value is missing)")],
    ["mixed", L("欠損があるときは混合効果モデルをあてはめる(R の lmerTest で計算)", "Fit a mixed effects model when values are missing (computed by lmerTest in R)"), !hasR("mixed"),
      hasR("mixed") ? null : L("R と lme4 / lmerTest / emmeans が必要です", "Needs R with lme4, lmerTest and emmeans")],
    ["drop", L(`欠損のある${what}を除いて計算する`, `Exclude the ${what === "個体" ? "subjects" : "subjects (rows)"} with missing values`)]], (v) => { o.missing = v; o.drop_incomplete = v === "drop"; })),
  hasR("mixed") && field(L("混合効果モデルの分母の自由度:", "Denominator degrees of freedom:"), selectEl(o.ddf || "satterthwaite", [
    ["kr", L("Kenward-Roger 法(小標本の補正つき。新しい解析の既定)", "Kenward-Roger (with a small-sample adjustment; the default for new analyses)"), !hasR("kr")],
    ["satterthwaite", L("Satterthwaite 法(以前の既定。方法の記録がない保存済みの解析もこれで計算)", "Satterthwaite (the former default; also used for saved analyses that record no method)")]], (v) => { o.ddf = v; })),
  hasR("mixed") && !hasR("kr") && hint(L("Kenward-Roger 法には R の pbkrtest パッケージが必要です。", "Kenward-Roger needs the R package pbkrtest.")),
  hint(hasR("mixed")
    ? L("混合効果モデル: 処置は固定効果、個体は変量効果、REML、タイプ III の検定。欠損がなければ反復測定の分散分析と同じ結果になります。",
      "Mixed-effects model: fixed treatment effects, random subjects, REML, Type III tests. Without missing values it gives the same results as repeated measures ANOVA.")
    : L("混合効果モデルには R が必要です。この PC では R(または必要なパッケージ)が見つかりませんでした。", "The mixed-effects model needs R, which (or whose packages) was not found on this computer."))];
}

/** What the server is asked to compute: {kind, options, datasets}. Throws a message the user can act on. */
export function resolve(a, t) {
  if (AG.FREE.has(a.entry)) return AG.resolveOf(a, []); // no data table
  const o = a.options;
  const used = usedDatasets(t);
  const sets = (a.datasets && a.datasets.length ? a.datasets.filter((i) => used.includes(i)) : used);
  if (AG.resolveOf(a, sets)) return AG.resolveOf(a, sets);
  const names = groupNames(t);
  const conf = Number(o.conf) || 95;
  { const r = REGMETA.resolve(a, t, sets, names, used, conf); if (r) return r; }
  if (a.entry === "ttests") {
    if (sets.length !== 2) {
      throw new Error(L(`t 検定(とノンパラメトリック検定)は、ちょうど 2 つのデータセットを比べます。いまは ${sets.length} つ選ばれています。「解析するデータ」で 2 つを選んでください。`,
        `t tests (and nonparametric tests) compare exactly two data sets; ${sets.length} are selected. Choose two with "Data analyzed".`));
    }
    const test = { equal: "unpaired_t", welch: "welch_t", paired: "paired_t", ratio: "ratio_paired_t", lognormal: "lognormal_t", lognormal_welch: "lognormal_welch_t", mw: "mann_whitney", ks: "ks", wilcoxon: "wilcoxon" }[ttestKey(o)];
    return { kind: "two_group", datasets: sets, options: { test, a: names[sets[0]], b: names[sets[1]], tails: o.tails, direction: o.direction, conf, pratt: !!o.pratt, p_method: o.p_method || "auto", f_test: o.f_test !== false, effect_sizes: !!o.effect_sizes, bayes: !!o.bayes, bf_r: o.bf_r ?? "", bf_robust: !!o.bf_robust } };
  }
  if (a.entry === "oneway") {
    const design = onewayDesign(o);
    const control = names[sets.includes(Number(o.control)) ? Number(o.control) : sets[0]];
    const noTest = o.compare === "none" || o.compare === "trend";
    const pairs = (o.pairs || []).filter(([i, j]) => sets.includes(i) && sets.includes(j)).map(([i, j]) => [names[i], names[j]]);
    const base = { compare: o.compare, control, method: noTest ? null : onewayMethod(o), swap: !!o.swap, conf, pairs, p_method: o.p_method === "asymptotic" ? "asymptotic" : "auto", lognormal: !!(o.gaussian && o.lognormal), effect_sizes: !!o.effect_sizes };
    if (base.lognormal && o.compare === "trend") throw new Error(L("lognormal の分散分析では線形トレンドの検定は使えません。", "The test for linear trend is not available with lognormal ANOVA."));
    if (!noTest && !base.method) {
      throw new Error(L("等分散を仮定しない場合は、「すべての組を比較」だけに対応しています。",
        "Without the equal-SD assumption only the comparison of every pair is available."));
    }
    if (o.compare === "trend" && design !== "ordinary") throw new Error(L("線形トレンドの検定は、通常の一元配置分散分析で使えます。", "The test for linear trend is available with ordinary one-way ANOVA."));
    if (design === "rm" || design === "friedman") {
      return { kind: "rm_one_way", datasets: sets, options: { ...base, test: design === "rm" ? "rm_anova" : "friedman", sphericity: o.sphericity, drop_incomplete: o.missing === "drop" || !!o.drop_incomplete, missing: o.missing === "mixed" ? "mixed" : "refuse", ddf: o.ddf || "satterthwaite" } };
    }
    return { kind: "one_way", datasets: sets, options: { ...base, test: { ordinary: "anova", welch: "welch", kruskal: "kruskal" }[design] } };
  }
  if (a.entry === "twoway") {
    const method = o.mode === "none" ? "lsd" : o.mode === "fdr" ? (o.fdr || "fdr_tsbky") : (twowayTests(o).some(([k]) => k === o.test) ? o.test : "sidak");
    const rowNames = t.rowLabels.slice(0, 200).map((x, i2) => (String(x ?? "").trim() || L(`行 ${i2 + 1}`, `Row ${i2 + 1}`)));
    const control = o.compare === "within_rows" ? names[sets.includes(Number(o.control_col)) ? Number(o.control_col) : sets[0]] : (rowNames[Number(o.control_row) || 0] ?? rowNames[0]);
    const base = { row_factor: o.row_factor, col_factor: o.col_factor, compare: o.compare, method, family_scope: o.family_scope, conf, versus: o.versus === "control" ? "control" : "all", control };
    if (o.matching === "none") return { kind: "two_way_anova", datasets: sets, options: { ...base, ss_type: Number(o.ss_type) || 3, model: o.model || "full", effect_sizes: !!o.effect_sizes } };
    return { kind: "rm_two_way", datasets: sets, options: { ...base, design: o.matching, sphericity: o.sphericity, between_test: o.between_test, error: o.error === "model" && hasR("mixed") ? "model" : "separate", drop_incomplete: o.missing === "drop" || !!o.drop_incomplete, missing: o.missing === "mixed" ? "mixed" : "refuse", ddf: o.ddf || "satterthwaite" } };
  }
  if (a.entry === "descriptive") return { kind: "descriptive", datasets: sets, options: { items: o.items, conf, quantile: o.quantile } };
  if (a.entry === "normality") return { kind: "normality", datasets: sets, options: { tests: o.tests, alpha: Number(o.alpha) || 0.05 } };
  if (a.entry === "nonlin" && o.compare) { // two models fitted to the same data and compared (AIC, BIC; F test when nested)
    return { kind: "nonlinear_compare", datasets: sets, options: { model: o.model, fixed: o.fixed || {}, initial: o.initial || {}, convergence: o.convergence || "medium",
      model2: o.model2 || o.model, fixed2: o.fixed2 || {}, alpha: Number(o.compare_alpha) || 0.05 } };
  }
  if (a.entry === "cuminc") {
    const event_names = {}; // "relapse, death" -> {1: "relapse", 2: "death"}
    String(o.event_names || "").split(/[,、]/).forEach((x, i2) => { if (x.trim()) event_names[String(i2 + 1)] = x.trim(); });
    return { kind: "cumulative_incidence", datasets: sets, options: { censor_code: o.censor_code ?? 0, ci: o.ci || "log-log", var_type: o.var_type || "Aalen", total: o.total !== false, tabulate: o.tabulate || "percent", conf, event_names } };
  }
  if (a.entry === "nonlin") return { kind: "nonlinear", datasets: sets, options: { model: o.model, fixed: o.fixed || {}, initial: o.initial || {}, convergence: o.convergence || "medium" } };
  if (a.entry === "linreg") return { kind: "linear_regression", datasets: sets, options: {} };
  if (a.entry === "multt" || a.entry === "beta") {
    const fdr = o.approach === "fdr";
    const decide = { decision: fdr ? (o.decision || "fdr_tsbky") : (o.sig || "holm-sidak"), level: fdr ? Number(o.q) || 1 : Number(o.alpha) || 0.05 };
    if (a.entry === "multt") {
      if (sets.length !== 2) {
        throw new Error(L(`行ごとの t 検定は、ちょうど 2 つの列(データセット)を比べます。いまは ${sets.length} つ選ばれています。「解析するデータ」で 2 つを選んでください。`,
          `Multiple t tests compare exactly two data set columns; ${sets.length} are selected. Choose two with "Data analyzed".`));
      }
      return { kind: "multiple_t", datasets: sets, options: { ...decide, test: multTestKey(o), variance: o.variance, transform: o.transform, scale: o.scale, volcano: !!o.volcano, volcano_y: o.volcano_y || "p", volcano_labels: !!o.volcano_labels } };
    }
    return { kind: "beta_regression", datasets: sets, options: { ...decide, scale: o.scale, control: names[sets.includes(Number(o.control)) ? Number(o.control) : sets[0]] } };
  }
  const nm = (i, k) => names[used.includes(Number(i)) ? Number(i) : used[k] ?? used[0]];
  const need2 = (what) => { if (sets.length < 2) throw new Error(L(`${what}には 2 つ以上のデータセットが必要です。`, `${what} needs at least two data sets.`)); };
  if (a.entry === "onesample") return { kind: "one_sample", datasets: sets, options: { ...o, conf } };
  if (a.entry === "tost") {
    if (o.design !== "one_sample" && sets.length !== 2) {
      throw new Error(L(`2 群の同等性の検定は、ちょうど 2 つのデータセットを比べます。いまは ${sets.length} つ選ばれています。「解析するデータ」で 2 つを選んでください。`,
        `The equivalence test of two groups compares exactly two data sets; ${sets.length} are selected. Choose two with "Data analyzed".`));
    }
    if (String(o.low ?? "").trim() === "" || String(o.upp ?? "").trim() === "") throw new Error(L("同等性の下限と上限を入れてください(パラメータの変更から)。", "Enter the lower and upper equivalence bounds (Change parameters)."));
    return { kind: "equivalence_test", datasets: sets, options: { design: o.design, usevar: o.usevar, low: o.low, upp: o.upp, mu: o.mu, alpha: Number(o.alpha) || 0.05, direction: o.direction, a: names[sets[0]], b: names[sets[1]] } };
  }
  if (a.entry === "estimation") { need2(L("推定プロット", "The estimation plot")); return { kind: "estimation_plot", datasets: sets, options: { control: names[sets.includes(Number(o.control)) ? Number(o.control) : sets[0]], conf, n_boot: o.n_boot, seed: o.seed } }; }
  if (a.entry === "freq") return { kind: "frequency", datasets: sets, options: o };
  if (a.entry === "roc") { need2("ROC 曲線"); const ds = [Number(o.control), Number(o.patient)].filter((i) => used.includes(i)); return { kind: "roc", datasets: ds.length === 2 ? ds : sets.slice(0, 2), options: { ...o, conf, control: nm(o.control, 0), patient: nm(o.patient, 1) } }; }
  if (a.entry === "ba") { need2("Bland-Altman"); return { kind: "bland_altman", datasets: used, options: { calc: o.calc, a: nm(o.a, 0), b: nm(o.b, 1) } }; }
  if (a.entry === "outliers") return { kind: "outliers", datasets: sets, options: o };
  if (a.entry === "pstack") { const c = used.includes(Number(o.column)) ? Number(o.column) : sets[0]; return { kind: "p_values", datasets: [c], options: { ...o, column: names[c] } }; }
  if (a.entry === "corr") return { kind: "correlation", datasets: sets, options: { ...o, conf, control: nm(o.control, 0), a: nm(o.a, 0), b: nm(o.b, 1) } };
  if (a.entry === "mlr" || a.entry === "logistic" || a.entry === "poisson") {
    const y = nm(o.y, 0);
    const xs = (o.x || []).filter((i) => sets.includes(Number(i)) && names[i] !== y).map((i) => names[i]);
    const cat = (o.categorical_idx || []).filter((i) => sets.includes(Number(i))).map((i) => names[i]);
    const transforms = Object.fromEntries(Object.entries(o.transforms_idx || {}).filter(([i]) => sets.includes(Number(i))).map(([i, v]) => [names[i], v]));
    return { kind: { mlr: "multiple_regression", logistic: "logistic_regression", poisson: "poisson_regression" }[a.entry], datasets: sets, options: { ...o, conf, y, x: xs.length ? xs : null, categorical: cat, transforms } };
  }
  if (a.entry === "ttests_mv" || a.entry === "survival_mv" || a.entry === "nonlin_mv") {
    const opt = (i) => (i == null || i === "" ? null : names[Number(i)]);
    if (a.entry === "ttests_mv") {
      if (o.design === "paired" && o.subject == null) throw new Error(L("対応のある検定には、個体を表す変数を選んでください。", "Choose the subject variable for a paired test."));
      const test = { equal: "unpaired_t", welch: "welch_t", paired: "paired_t", ratio: "ratio_paired_t", lognormal: "lognormal_t", lognormal_welch: "lognormal_welch_t", mw: "mann_whitney", ks: "ks", wilcoxon: "wilcoxon" }[ttestKey(o)];
      return { kind: "two_group_mv", datasets: sets, options: { test, y: opt(o.y), group: opt(o.group), subject: o.design === "paired" ? opt(o.subject) : null, tails: o.tails, direction: o.direction, conf, pratt: !!o.pratt, p_method: o.p_method || "auto", f_test: o.f_test !== false, effect_sizes: !!o.effect_sizes, bayes: !!o.bayes, bf_r: o.bf_r ?? "", bf_robust: !!o.bf_robust } };
    }
    if (a.entry === "survival_mv") return { kind: "survival_mv", datasets: sets, options: { ...o, conf, time: opt(o.time), event: opt(o.event), group: opt(o.group), control: null } };
    return { kind: "nonlinear_mv", datasets: sets, options: { model: o.model, fixed: o.fixed || {}, initial: o.initial || {}, convergence: o.convergence || "medium", x_var: opt(o.x_var), y: opt(o.y), group: opt(o.group) } };
  }
  if (a.entry === "multifactor") {
    const y = nm(o.y, 0);
    const fs = (o.factors_idx || []).filter((i) => sets.includes(Number(i)) && names[i] !== y).map((i) => names[i]);
    return { kind: "multifactor_anova", datasets: sets, options: { y, factors: fs, interactions: Number(o.interactions) || 2, effect_sizes: !!o.effect_sizes } };
  }
  if (a.entry === "hclust" || a.entry === "kmeans") {
    const vs = (o.vars || []).filter((i) => sets.includes(Number(i))).map((i) => names[i]);
    return { kind: a.entry === "hclust" ? "hierarchical_clustering" : "kmeans_clustering", datasets: sets, options: { ...o, vars: vs.length ? vs : null } };
  }
  if (a.entry === "pca") {
    const vs = (o.vars || []).filter((i) => sets.includes(Number(i))).map((i) => names[i]);
    const py = o.pcr_y == null ? null : names[o.pcr_y];
    const cb = o.color_by == null ? null : names[o.color_by];
    const lv = o.point_labels === "var" && o.label_var != null ? names[o.label_var] : null;
    const vs2 = py || cb || lv ? (vs.length ? vs : sets.map((i) => names[i])).filter((n) => n !== py && n !== cb && n !== lv) : vs;
    return { kind: "pca", datasets: sets, options: { color_by: cb ?? null, point_labels: o.point_labels || "none", label_var: lv ?? null, label_biplot: !!o.label_biplot, label_repel: o.label_repel !== false, ellipse: o.ellipse || "", ellipse_level: o.ellipse_level ?? 95, scaling: o.scaling, select: o.select, n_sim: o.n_sim, percentile: o.percentile, seed: o.seed, cutoff: o.cutoff, k: o.k, target: o.target, graph_x: o.graph_x ?? "", graph_y: o.graph_y ?? "", vars: vs2.length ? vs2 : null, pcr_y: py } };
  }
  if (a.entry === "cox") {
    const tc = nm(o.time, 0), ec = nm(o.event, 1);
    if (tc === ec) throw new Error(L("経過時間とイベントには別の列を選んでください。", "Choose different columns for the elapsed time and the event."));
    const xs = (o.x || []).filter((i) => sets.includes(Number(i)) && names[i] !== tc && names[i] !== ec).map((i) => names[i]);
    const cat = (o.categorical_idx || []).filter((i) => sets.includes(Number(i))).map((i) => names[i]);
    return { kind: "cox_regression", datasets: sets, options: { time: tc, event: ec, event_code: o.event_code, censor_code: o.censor_code, other: o.other, ties: o.ties, conf, x: xs.length ? xs : null, categorical: cat, ref_rule: o.ref_rule || "first", curve_var: o.curve_var == null ? null : names[o.curve_var] } };
  }
  if (a.entry === "nestedt" || a.entry === "nested1") {
    if (a.entry === "nestedt" && sets.length !== 2) throw new Error(L(`入れ子の t 検定は 2 つの列を比べます。いまは ${sets.length} つ選ばれています。`, `The nested t test compares two columns; ${sets.length} are selected.`));
    return { kind: "nested", datasets: sets, options: { ...o, conf, control: nm(o.control, 0) } };
  }
  if (a.entry === "bayesnested" || a.entry === "bayesrm") {
    if (sets.length < 2) throw new Error(L("2 つ以上の列を選んでください。", "Select at least two columns."));
    return { kind: a.entry === "bayesnested" ? "bayes_nested" : "bayes_rm", datasets: sets, options: { ...o, conf, control: nm(o.control, 0) } };
  }
  if (a.entry === "threeway") return { kind: "three_way", datasets: sets, options: o };
  if (["auc", "smooth", "spline", "deming", "interp", "rowmeans"].includes(a.entry)) {
    return { kind: { auc: "auc", smooth: "smooth", spline: "spline", deming: "deming", interp: "interpolate", rowmeans: "row_means" }[a.entry], datasets: sets, options: { ...o, conf } };
  }
  if (a.entry === "chisq") return { kind: "contingency", datasets: sets, options: { ...o, conf } };
  if (a.entry === "fraction") return { kind: "fraction_of_total", datasets: sets, options: { ...o, conf } };
  if (a.entry === "survival") return { kind: "survival", datasets: sets, options: { ...o, conf, control: o.control != null ? nm(o.control, 0) : null } };
  if (a.entry === "gof") {
    const col = used.includes(Number(o.column)) ? Number(o.column) : sets[0];
    return { kind: "goodness_of_fit", datasets: [col], options: { column: 0, expected_as: o.expected_as, expected: o.expected, test: o.test, bayes: !!o.bayes, bf_a: o.bf_a ?? "", bf_b: o.bf_b ?? "" } };
  }
  throw new Error(L(`未対応の解析です: ${a.entry}`, `Unknown analysis: ${a.entry}`));
}

export async function runAnalysis(a) {
  const t = tableOf(a.tableId);
  if (t && t.derived) await refreshDerived(t);
  let req;
  try { req = resolve(a, t); } catch (err) { a.result = null; a.error = err.message; a.key = null; return a; }
  const key = `${t ? t.rev : ""}|${JSON.stringify(t ? t.groups : [])}|${JSON.stringify(req)}|${document.documentElement.lang}`;
  if (a.key === key && (a.result || a.error)) return a;
  try {
    const res = await api("/api/analyze", { table: t ? payload(t, req.datasets) : {}, kind: req.kind, options: req.options });
    a.result = await res.json();
    a.error = null;
  } catch (err) {
    a.result = null;
    a.error = err.message;
  }
  a.key = key;
  touch();
  return a;
}

// ---------------------------------------------------------------- Analyze Data dialog
export function analyzeDialog(t) {
  if (!t) return;
  const used = usedDatasets(t);
  if (!used.length) return status(L("この表にはまだデータがありません", "This table has no data yet"));
  const names = groupNames(t);
  const mine = CATALOG.find((c) => !c.generic && c.types.includes(t.type));
  const st = { entry: mine && mine.items.find(([k]) => k)[0], sets: new Set(used) };
  const open = new Set([mine && mine.title]);
  const tree = h("div", { class: "tree" });
  const sets = h("div", { class: "sets" });
  const draw = () => {
    put(tree, ...CATALOG.map((c) => {
      const usable = c.types.includes(t.type);
      const isOpen = open.has(c.title);
      return h("div", { class: "cat" },
        h("div", { class: "cat-head", onclick: () => { if (isOpen) open.delete(c.title); else open.add(c.title); draw(); } }, h("span", { class: "chev" }, isOpen ? "▾" : "▸"), c.title),
        isOpen && c.items.map(([k, label, only]) => {
          // a Grouped table entered as mean / SD / N can also be analysed with unpaired t tests and one-way ANOVA
          const ok = (only ? only.includes(t.type) : usable) || (["ttests", "oneway"].includes(k) && isSummary(t));
          return h("div", {
            class: `leaf${st.entry === k && ok && k ? " on" : ""}${!k || !ok ? " off" : ""}`,
            title: !k ? L("この解析にはまだ対応していません", "This analysis is not available yet") : !ok ? L("この表の種類では使えません", "Not available for this kind of table") : null,
            onclick: () => { if (k && ok) { st.entry = k; draw(); } },
            ondblclick: () => { if (k && ok) { st.entry = k; go(); } },
          }, label);
        }),
        isOpen && !c.items.length && h("div", { class: "leaf off" }, L("(この種類の表にはまだ対応していません)", "(this kind of table is not available yet)")));
    }));
    put(sets, ...used.map((i) => check(`${letter(i)}:${names[i]}`, st.sets.has(i), (v) => { if (v) st.sets.add(i); else st.sets.delete(i); })));
  };
  const go = () => {
    if (!st.entry) return false;
    if (!st.sets.size) { status(L("解析するデータセットを 1 つ以上選んでください", "Select at least one data set")); return false; }
    d.close();
    const all = st.sets.size === used.length;
    // Fraction of total on Column / Grouped / XY data makes a computed table (graphable, analyzable)
    const entry = st.entry === "fraction" && ["column", "grouped", "xy"].includes(t.type) ? "d_fraction" : st.entry;
    const a = { id: null, entry, tableId: t.id, options: defaults(entry, t), datasets: all ? null : [...st.sets].sort((x, y) => x - y), result: null, error: null, key: null, name: "" };
    parametersDialog(a, true);
    return true;
  };
  const d = dialog({
    title: L("データの解析", "Analyze Data"), width: 720,
    body: h("div", { class: "analyze" },
      h("div", { class: "analyze-left" }, h("div", { class: "fhead" }, L("どの解析?", "Which analysis?")), tree),
      h("div", { class: "analyze-right" }, h("div", { class: "fhead" }, L("どのデータセットを解析?", "Analyze which data sets?")), sets,
        h("div", { class: "toolbar" }, h("button", { class: "small", onclick: () => { used.forEach((i) => st.sets.add(i)); draw(); } }, L("すべて選択", "Select All")),
          h("button", { class: "small", onclick: () => { st.sets.clear(); draw(); } }, L("すべて解除", "Deselect All"))))),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: "OK", primary: true, keep: true, onclick: go }],
  });
  draw();
}
/** Open the parameters dialog of a new analysis that uses no data table (sample size and power). */
export function startFree(entry, preset) {
  parametersDialog({ id: null, entry, tableId: null, options: { ...defaults(entry, null), ...(preset || {}) }, datasets: null, result: null, error: null, key: null, name: "" }, true);
}
/** Open the parameters dialog of a new analysis of table t with some options preset (used by the Analysis Advisor). */
export function startAnalysis(t, entry, preset) {
  const e = entry === "fraction" && ["column", "grouped", "xy"].includes(t.type) ? "d_fraction" : entry;
  const a = { id: null, entry: e, tableId: t.id, options: { ...defaults(e, t), ...(preset || {}) }, datasets: null, result: null, error: null, key: null, name: "" };
  parametersDialog(a, true);
}
export function dataSetsDialog(a) {
  const t = tableOf(a.tableId);
  if (!t) return status(L("この解析はデータ表を使いません", "This analysis uses no data table"));
  const used = usedDatasets(t), names = groupNames(t);
  const sel = new Set(a.datasets && a.datasets.length ? a.datasets : used);
  dialog({
    title: L("解析するデータ", "Data analyzed"), width: 420,
    body: h("div", {}, h("div", { class: "fhead" }, L("どのデータセットを解析?", "Analyze which data sets?")),
      h("div", { class: "sets" }, ...used.map((i) => check(`${letter(i)}:${names[i]}`, sel.has(i), (v) => { if (v) sel.add(i); else sel.delete(i); })))),
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: "OK", primary: true, onclick: () => {
      a.datasets = sel.size === used.length ? null : [...sel].sort((x, y) => x - y);
      a.key = null; touch(); S.render();
    } }],
  });
}

// ---------------------------------------------------------------- parameters dialogs
const CONF = [[95, "0.05 (95% " + L("信頼区間", "confidence interval") + ")"], [99, "0.01 (99% " + L("信頼区間", "confidence interval") + ")"], [90, "0.10 (90% " + L("信頼区間", "confidence interval") + ")"]];
const FDR = [["fdr_tsbky", L("Benjamini, Krieger, Yekutieli の二段階ステップアップ法(推奨)", "Two-stage step-up method of Benjamini, Krieger and Yekutieli (recommended)")],
  ["fdr_bh", L("Benjamini と Hochberg の方法", "Original FDR method of Benjamini and Hochberg")], ["fdr_by", L("Benjamini と Yekutieli の方法", "Corrected method of Benjamini and Yekutieli")]];
const hint = (...kids) => h("p", { class: "hint" }, ...kids);

function paramsTtests(o, redraw, names) {
  return [
    ["design", L("実験デザイン", "Experimental Design"), () => {
      o.test = ttestKey(o);
      const choices = o.gaussian && o.lognormal
        ? (o.design === "paired" ? [["ratio", L("比の対応のある t 検定(対数の差の平均 = 比の幾何平均)", "Ratio paired t test (mean of log differences = geometric mean of ratios)")]]
          : [["lognormal", L("lognormal の t 検定。対数の SD が両群で同じと仮定する", "Lognormal t test. Assume equal geometric SDs")],
            ["lognormal_welch", L("lognormal の Welch の t 検定。幾何 SD が同じと仮定しない", "Lognormal Welch's t test. Do not assume equal geometric SDs")]])
        : o.design === "paired"
        ? (o.gaussian ? [["paired", L("対応のある t 検定", "Paired t test")], ["ratio", L("比の対応のある t 検定", "Ratio paired t test")]]
          : [["wilcoxon", L("Wilcoxon の対応のある符号付き順位検定", "Wilcoxon matched-pairs signed rank test")]])
        : (o.gaussian ? [["equal", L("対応のない t 検定。両方の母集団の SD が同じと仮定する", "Unpaired t test. Assume both populations have the same SD")],
          ["welch", L("Welch の補正つき対応のない t 検定。SD が同じと仮定しない", "Unpaired t test with Welch's correction. Do not assume equal SDs")]]
          : [["mw", L("Mann-Whitney 検定。順位を比べる", "Mann-Whitney test. Compare ranks")], ["ks", L("Kolmogorov-Smirnov 検定。累積分布を比べる", "Kolmogorov-Smirnov test. Compare cumulative distributions")]]);
      return [
        group(L("実験デザイン", "Experimental design"), radios(o.design, [["unpaired", L("対応なし", "Unpaired")], ["paired", L("対応あり(同じ行の値が対)", "Paired (values on the same row are matched)")]], (v) => { o.design = v; redraw(); })),
        group(L("データの分布は?", "Distribution of the data?"), radios(!o.gaussian ? "nonpar" : o.lognormal ? "lognormal" : "normal", [
          ["normal", L("正規分布(ガウス分布)。パラメトリック検定を使う。", "Normal (Gaussian) distribution. Use parametric test.")],
          ["lognormal", L("lognormal 分布。対数で検定し、幾何平均の比で報告する。", "Lognormal distribution. Test the logarithms and report ratios of geometric means.")],
          ["nonpar", L("分布を仮定しない。ノンパラメトリック検定を使う。", "No distribution assumed. Use nonparametric test.")]], (v) => { o.gaussian = v !== "nonpar"; o.lognormal = v === "lognormal"; redraw(); })),
        group(L("検定を選ぶ", "Choose test"), radios(o.test, choices, (v) => { o.test = v; redraw(); })),
      ];
    }],
    ["options", L("オプション", "Options"), () => {
      const key = ttestKey(o);
      return [
        group(L("計算", "Calculations"),
          key !== "ks" && field(L("P 値:", "P value:"), radios(o.tails, [["one", L("片側", "One-sided")], ["two", L("両側(two-tailed と同じ。推奨)", "Two-sided (same as two-tailed; recommended)")]], (v) => { o.tails = v; })),
          key !== "ks" && field(L("差(比)の向き:", "Report differences (ratios) as:"), selectEl(o.direction, (() => { const op = ["lognormal", "lognormal_welch", "ratio"].includes(key) ? " / " : " - ";
            return [["a_b", `${names[0]}${op}${names[1]}`], ["b_a", `${names[1]}${op}${names[0]}`]]; })(), (v) => { o.direction = v; })),
          !["mw", "ks", "wilcoxon"].includes(key) && field(L("信頼水準:", "Confidence level:"), selectEl(String(o.conf), [["90", "90%"], ["95", "95%"], ["99", "99%"]], (v) => { o.conf = Number(v); }))),
        ["equal", "welch"].includes(key) && group(L("効果量", "Effect sizes"),
          check(L("効果量を報告する(Cohen の d、Hedges の g)", "Report effect sizes (Cohen's d, Hedges' g)"), !!o.effect_sizes, (v) => { o.effect_sizes = v; })),
        ["equal", "paired", "ratio", "lognormal"].includes(key) && bayesGroup(o, "bf_r", L("事前分布の尺度 r (Cauchy):", "Prior scale r (Cauchy):"), "0.707"),
        ["equal", "welch", "paired"].includes(key) && group(L("グラフ", "Graphing"),
          check(L("差の信頼区間のグラフ(推定プロット)を作る", "Graph confidence interval of difference between means (estimation plot)"), !!o.estimation, (v) => { o.estimation = v; })),
        key === "equal" && group(L("追加の結果", "Additional results"),
          check(L("分散を比べる F 検定も報告する(R の var.test で計算)", "Also report the F test to compare variances (computed by var.test in R)"), o.f_test !== false && hasR("base"), (v) => { o.f_test = v; }, { disabled: !hasR("base") }),
          !hasR("base") && hint(L("F 検定には R が必要です。この PC では見つかりませんでした。", "The F test needs R, which was not found on this computer."))),
        key === "wilcoxon" && group(L("追加の設定", "Additional results"),
          check(L("Wilcoxon: 同じ行の 2 つの値が等しいとき、Pratt の方法を使う", "Wilcoxon: When both values on a row are identical, use method of Pratt"), !!o.pratt, (v) => { o.pratt = v; }),
          hint(L("チェックしない場合、その行は無視します(Wilcoxon の原法)。", "If unchecked, those rows are ignored (Wilcoxon's original method)."))),
        ["mw", "wilcoxon"].includes(key) && group(L("P 値の計算方法", "How the P value is computed"),
          selectEl(o.p_method || "auto", [["auto", L("できる限り正確な P 値", "Exact P value whenever possible")],
            ["scipy", L("ライブラリ (scipy) の既定", "The library default (scipy)")],
            ...(key === "mw" ? [["exact", L("常に正確法", "Always exact")], ["asymptotic", L("常に正規近似", "Always the normal approximation")]] : [])], (v) => { o.p_method = v; }),
          hint(key === "mw" ? L("既定の規則: 小さい方の群が 100 以下なら、同順位があっても正確な P 値。scipy の既定: 同順位がなく 8 以下のときだけ正確法。", "Default rule: exact (also with ties) when the smaller group has at most 100 values. scipy's default: exact only without ties and with at most 8 values.")
            : L("既定の規則: 対が 200 未満なら、同順位があっても正確な P 値。scipy の既定: 同順位や差 0 がなく 50 対以下のときだけ正確法。", "Default rule: exact (also with ties) for fewer than 200 pairs. scipy's default: exact only without ties or zeros and with at most 50 pairs."))),
      ];
    }],
  ];
}

function mcOptionsTab(o, tests, nonpar, allowFdr, extra) {
  const none = nonpar ? L("多重比較の補正をしない。補正なしの Dunn 検定。", "Don't correct for multiple comparisons. Uncorrected Dunn's test.")
    : L("多重比較の補正をしない。各比較を独立に扱う(Fisher の LSD 検定)。", "Don't correct for multiple comparisons. Each comparison stands alone (Fisher's LSD test).");
  if (o.mode === "fdr" && !allowFdr) o.mode = "test";
  return [
    group(L("多重比較の検定", "Multiple comparisons test"), radios(o.mode, [
      ["test", h("span", {}, L("統計的仮説検定で多重比較を補正する。推奨。", "Correct for multiple comparisons using statistical hypothesis testing. Recommended."),
        h("div", { class: "sub" }, L("検定: ", "Test: "), tests.length ? selectEl(tests.some(([k]) => k === o.test) ? o.test : tests[0][0], tests, (v) => { o.test = v; o.mode = "test"; }) : L("(この条件では使える検定がありません)", "(no test is available for these choices)")))],
      ["fdr", h("span", {}, L("偽発見率 (FDR) を制御して多重比較を補正する。", "Correct for multiple comparisons by controlling the False Discovery Rate."),
        h("div", { class: "sub" }, selectEl(o.fdr || "fdr_tsbky", FDR, (v) => { o.fdr = v; o.mode = "fdr"; }, { disabled: !allowFdr })))], ["none", none],
    ].map((r) => (r[0] === "fdr" && !allowFdr ? [...r, true] : r)), (v) => { o.mode = v; })),
    group(L("多重比較のオプション", "Multiple comparisons options"),
      "swap" in o && check(L("比較の向きを入れ替える (A-B) と (B-A)", "Swap direction of comparisons (A-B) vs. (B-A)"), !!o.swap, (v) => { o.swap = v; }),
      field(L("ファミリー全体の有意水準と信頼水準:", "Family-wise significance and confidence level:"), selectEl(String(o.conf), CONF.map(([v, l]) => [String(v), l]), (v) => { o.conf = Number(v); }))),
    extra,
  ];
}

function paramsOneway(o, redraw, names, used) {
  const design = () => onewayDesign(o);
  const nonpar = () => ["kruskal", "friedman"].includes(design());
  const tabsList = [
    ["design", L("実験デザイン", "Experimental Design"), () => [
      group(L("実験デザイン", "Experimental design"), radios(o.matched ? 1 : 0, [[0, L("対応づけなし", "No matching or pairing")],
        [1, L("各行が対応のある(反復測定の)データ", "Each row represents matched, or repeated measures, data")]], (v) => { o.matched = !!Number(v); redraw(); })),
      group(L("データの分布は?", "Distribution of the data?"), radios(!o.gaussian ? "nonpar" : o.lognormal ? "lognormal" : "normal", [
        ["normal", L("正規分布(ガウス分布)。分散分析を使う。", "Normal (Gaussian) distribution. Use ANOVA.")],
        ["lognormal", L("lognormal 分布。対数で分散分析し、幾何平均の比で報告する。", "Lognormal distribution. ANOVA on the logarithms, comparisons reported as ratios of geometric means.")],
        ["nonpar", L("分布を仮定しない。ノンパラメトリック検定を使う。", "No distribution assumed. Use nonparametric test.")]], (v) => { o.gaussian = v !== "nonpar"; o.lognormal = v === "lognormal"; redraw(); })),
      !o.matched && o.gaussian && group(L("SD が等しいと仮定する?", "Assume equal SDs?"), radios(o.equalSD ? 1 : 0, [[1, L("はい。通常の分散分析を使う。", "Yes. Use ordinary ANOVA test.")],
        [0, L("いいえ。Brown-Forsythe と Welch の分散分析を使う。", "No. Use Brown-Forsythe and Welch ANOVA tests.")]], (v) => { o.equalSD = !!Number(v); redraw(); })),
      o.matched && o.gaussian && group(L("球面性(差のばらつきが等しいこと)を仮定する?", "Assume sphericity (equal variability of differences)?"), radios(o.sphericity, [
        ["gg", L("いいえ。Geisser-Greenhouse の補正を使う。推奨。", "No. Use the Geisser-Greenhouse correction. Recommended.")], ["assumed", L("はい。補正しない。", "Yes. No correction.")]], (v) => { o.sphericity = v; })),
      design() === "ordinary" && group(L("効果量", "Effect sizes"), check(L("η² と Cohen の f を報告する", "Report eta squared and Cohen's f"), !!o.effect_sizes, (v) => { o.effect_sizes = v; })),
      hint(L("選ばれる検定: ", "Test: "), h("b", {}, TEST_NAME[design() === "welch" ? "welchA" : design()])),
    ]],
  ];
  if (o.matched) {
    tabsList.push(["rm", L("反復測定", "Repeated Measures"), () => missingGroup(o, L("個体(行)", "subjects (rows)"))]);
  }
  tabsList.push(["mc", L("多重比較", "Multiple Comparisons"), () => {
    const what = nonpar() ? L("平均順位", "mean rank") : L("平均", "mean");
    if (!used.includes(Number(o.control))) o.control = used[0];
    return [group(L("追加の検定", "Followup tests"), radios(o.compare, [
      ["none", L("なし。", "None.")],
      ["all", L(`各列の${what}を、ほかのすべての列の${what}と比べる。`, `Compare the ${what} of each column with the ${what} of every other column.`)],
      ["control", h("span", {}, L(`各列の${what}を、対照の列の${what}と比べる。`, `Compare the ${what} of each column with the ${what} of a control column.`),
        h("div", { class: "sub" }, L("対照の列: ", "Control column: "), selectEl(String(o.control), used.map((i) => [String(i), `${L("列", "Column")} ${letter(i)} : ${names[i]}`]), (v) => { o.control = Number(v); o.compare = "control"; redraw(); })))],
      ["pairs", L(`あらかじめ選んだ組の列の${what}を比べる。`, `Compare the ${what}s of preselected pairs of columns.`), design() === "welch", design() === "welch" ? L("等分散を仮定しないときは使えません", "Not available without the equal-SD assumption") : null],
      ["trend", L("列の平均と左から右への列の順序との線形トレンドを検定する。", "Test for linear trend between column mean and left-to-right column order."), design() !== "ordinary",
        design() !== "ordinary" ? L("通常の一元配置分散分析で使えます", "Available with ordinary one-way ANOVA") : null],
    ], (v) => { o.compare = v; redraw(); })),
    o.compare === "pairs" && group(L("比べる組を選ぶ", "Select the pairs to compare"), h("div", { class: "sets" },
      ...used.flatMap((a, x) => used.slice(x + 1).map((b) => check(`${names[a]} vs. ${names[b]}`, (o.pairs || []).some(([i, j]) => i === a && j === b),
        (v) => { o.pairs = (o.pairs || []).filter(([i, j]) => !(i === a && j === b)); if (v) o.pairs.push([a, b]); })))))];
  }]);
  tabsList.push(["options", L("オプション", "Options"), () => {
    const d = design();
    const exactChoice = nonpar() && group(L("検定全体の P 値の計算方法", "How the overall P value is computed"),
      selectEl(o.p_method || "auto", [["auto", L("標本が小さければ正確な P 値", "Exact P value for small samples")],
        ["asymptotic", L("ライブラリ (scipy) の既定: カイ二乗近似", "The library default (scipy): chi-square approximation")]], (v) => { o.p_method = v; }));
    if (o.compare === "trend") return [hint(L("線形トレンドの検定には、設定する項目はありません。", "There is nothing to set for the test for linear trend."))];
    return mcOptionsTab(o, onewayTests(d, o.compare, o), nonpar(), d === "ordinary" || d === "rm", [exactChoice,
      d === "rm" && hint(hasR("emmeans")
        ? L("反復測定のあとの Tukey / Dunnett は、「球面性を仮定する」を選んだとき(または混合効果モデルのとき)に、R の emmeans で計算します。",
          "After repeated measures, Tukey and Dunnett are available when sphericity is assumed (or with the mixed model) and are computed by emmeans in R.")
        : L("反復測定のあとの Tukey と Dunnett には R(emmeans)が必要です。この PC では見つかりませんでした。", "Tukey and Dunnett after repeated measures need R (emmeans), which was not found on this computer."))]);
  }]);
  return tabsList;
}

function paramsTwoway(o, redraw, names, used, t) {
  const matched = () => o.matching !== "none";
  const rowOpts = () => { const n = Math.max(1, t.values.filter((row, r) => (t.rowLabels[r] ?? "") !== "" || row.some((c) => c.some((v) => v !== "" && v != null))).length);
    return Array.from({ length: n }, (_, r) => [String(r), String(t.rowLabels[r] ?? "").trim() || L(`行 ${r + 1}`, `Row ${r + 1}`)]); };
  return [
    ["design", L("反復測定のデザイン", "RM Design"), () => [
      group(L("どの要因で対応づけ?", "Matching by which factor(s)?"), radios(o.matching, [
        ["none", L("対応づけなし。通常の二元配置分散分析を使う(反復測定ではない)。", "No matching. Use regular two-way ANOVA (not repeated measures).")],
        ["groups_within", L("各列が別の反復を表し、対応する値は 1 つの行に横に並ぶ。", "Each column represents a different repeat, so matched values are spread across a row.")],
        ["rows_within", L("各行が別の時点を表し、対応する値は 1 つの副列に縦に並ぶ。", "Each row represents a different time point, so matched values are stacked into a subcolumn.")],
        ["both_within", L("両方の要因が反復測定。", "Repeated measures by both factors.")]], (v) => { o.matching = v; redraw(); })),
      matched() && group(L("球面性を仮定する?", "Assume sphericity?"), radios(o.sphericity, [
        ["gg", L("いいえ。Geisser-Greenhouse の補正を使う。推奨。", "No. Use the Geisser-Greenhouse correction. Recommended.")], ["assumed", L("はい。補正しない。", "Yes. No correction.")]], (v) => { o.sphericity = v; })),
      matched() && missingGroup(o, L("個体", "subjects")),
      !matched() && group(L("モデル", "Model"), radios(o.model || "full", [
        ["full", L("完全なモデル(主効果と交互作用)。推奨。", "Full model: fit main effects and interaction. Recommended.")],
        ["main", L("主効果だけのモデル(交互作用がないと仮定できるとき)", "Main effects only model (when no interaction can be assumed)")]], (v) => { o.model = v; })),
      !matched() && group(L("効果量", "Effect sizes"), check(L("η²、偏 η²、Cohen の f を報告する", "Report eta squared, partial eta squared and Cohen's f"), !!o.effect_sizes, (v) => { o.effect_sizes = v; })),
      !matched() && group(L("平方和", "Sums of squares"), selectEl(String(o.ss_type), [["3", L("タイプ III", "Type III")], ["2", L("タイプ II", "Type II")]], (v) => { o.ss_type = Number(v); }),
        hint(L("各セルの値の数がそろっていれば、どちらも同じ結果です。", "Both give the same results when every cell has the same number of values."))),
    ]],
    ["names", L("要因の名前", "Factor Names"), () => [
      field(L("列の要因の名前:", "Name of the factor that defines the columns:"), h("input", { type: "text", value: o.col_factor, placeholder: L("列の要因", "Column Factor"), oninput: (e) => { o.col_factor = e.target.value; } })),
      field(L("行の要因の名前:", "Name of the factor that defines the rows:"), h("input", { type: "text", value: o.row_factor, placeholder: L("行の要因", "Row Factor"), oninput: (e) => { o.row_factor = e.target.value; } })),
    ]],
    ["mc", L("多重比較", "Multiple Comparisons"), () => [
      group(L("どんな比較?", "What kind of comparison?"), selectEl(o.compare, [
        ["none", L("なし", "None")],
        ["within_rows", L("単純主効果。各行の中で、列を比べる。", "Simple effects. Within each row, compare columns.")],
        ["within_cols", L("単純主効果。各列の中で、行を比べる。", "Simple effects. Within each column, compare rows.")],
        ["main_cols", L("列の主効果", "Main column effects"), true], ["main_rows", L("行の主効果", "Main row effects"), true],
        ["cells", L("行と列に関係なくセルの平均を比べる", "Compare cell means regardless of rows and columns"), true]], (v) => { o.compare = v; redraw(); })),
      o.compare !== "none" && group(L("比較の数は?", "How many comparisons?"), radios(o.versus || "all", [
        ["all", o.compare === "within_rows" ? L("各セルの平均を、その行のほかのすべてのセルの平均と比べる。", "Compare each cell mean with every other cell mean on that row.")
          : L("各セルの平均を、その列のほかのすべてのセルの平均と比べる。", "Compare each cell mean with every other cell mean on that column.")],
        ["control", h("span", {}, o.compare === "within_rows" ? L("各セルの平均を、その行の対照のセルの平均と比べる。", "Compare each cell mean with the control cell mean on that row.")
          : L("各セルの平均を、その列の対照のセルの平均と比べる。", "Compare each cell mean with the control cell mean on that column."),
          h("div", { class: "sub" }, o.compare === "within_rows" ? L("対照の列: ", "Control column: ") : L("対照の行: ", "Control row: "),
            o.compare === "within_rows" ? selectEl(String(o.control_col ?? used[0]), used.map((i) => [String(i), names[i]]), (v) => { o.control_col = Number(v); o.versus = "control"; })
              : selectEl(String(o.control_row ?? 0), rowOpts(), (v) => { o.control_row = Number(v); o.versus = "control"; })))]], (v) => { o.versus = v; redraw(); })),
      o.compare !== "none" && group(L("ファミリーの数は?", "How many families?"), radios(o.family_scope, [
        ["all", L("すべての比較を 1 つのファミリーにする", "One family for all comparisons")],
        ["per", o.compare === "within_rows" ? L("行ごとに 1 つのファミリー(推奨)", "One family per row (recommended)") : L("列ごとに 1 つのファミリー(推奨)", "One family per column (recommended)")]], (v) => { o.family_scope = v; })),
    ]],
    ["options", L("オプション", "Options"), () => mcOptionsTab(o, twowayTests(o), false, true,
      [hint(hasR("emmeans")
        ? L("Tukey(すべての組)と Dunnett(対照との比較)は、「行(列)ごとに 1 ファミリー」のときに選べ、R の emmeans で計算します。",
          "Tukey (every pair) and Dunnett (versus a control) are available with one family per row (or column) and are computed by emmeans in R.")
        : L("二元配置のあとの Tukey には R(emmeans)が必要です。この PC では見つかりませんでした。", "Tukey after two-way ANOVA needs R (emmeans), which was not found on this computer.")),
        matched() && group(L("多重比較に使う誤差", "Error term used for the comparisons"), radios(o.error === "model" && hasR("mixed") ? "model" : "separate", [
          ["model", L("分散分析のモデルの誤差を使う(R で計算)", "Use the error of the ANOVA model (computed in R)"), !hasR("mixed"),
            hasR("mixed") ? null : L("R と lme4 / lmerTest / emmeans が必要です", "Needs R with lme4, lmerTest and emmeans")],
          ["separate", L("比較ごとに t 検定を行う(誤差をプールしない。Python のみ)", "Run a separate t test for each comparison (no pooled error; Python only)")]], (v) => { o.error = v; redraw(); }),
          (o.error !== "model" || !hasR("mixed")) && field(L("別の個体どうしを比べるときの t 検定", "t test used to compare different subjects"), selectEl(o.between_test, [["student", L("等分散を仮定", "Assume equal SDs")], ["welch", L("Welch(等分散を仮定しない)", "Welch (do not assume equal SDs)")]], (v) => { o.between_test = v; })),
          hint(L("Tukey と Dunnett は、モデルの誤差を使う方式でだけ選べます。同一個体内の比較には分散分析の残差が、別の個体どうしの比較には個体間と残差を合わせた分散が使われます。",
            "Tukey and Dunnett are available only with the model's error. Comparisons within subjects use the ANOVA residual; comparisons between different subjects use the between-subject and residual variance together.")))])],
  ];
}

function paramsDescriptive(o) {
  const item = (key, label) => check(label, o.items.includes(key), (v) => { o.items = v ? [...o.items, key] : o.items.filter((k) => k !== key); });
  return [["main", L("記述統計", "Descriptive Statistics"), () => [
    group(L("基本", "Basics"), item("minmax", L("最小値と最大値", "Minimum and maximum")), item("quartiles", L("四分位(中央値、25・75 パーセンタイル)", "Quartiles (Median, 25th and 75th percentile)")),
      item("mean", L("平均、SD、SEM", "Mean, SD, SEM")), item("sum", L("列の合計", "Column sum"))),
    group(L("詳細", "Advanced"), item("cv", L("変動係数", "Coefficient of variation")), item("skew", L("歪度と尖度", "Skewness and kurtosis")),
      item("geomean", L("幾何平均", "Geometric mean")), item("hmean", L("調和平均", "Harmonic mean"))),
    group(L("信頼区間", "Confidence intervals"), item("ci_mean", L("平均の信頼区間", "CI of the mean")), item("ci_median", L("中央値の信頼区間", "CI of median")),
      field(L("信頼水準:", "Confidence level:"), selectEl(String(o.conf), [["90", "90%"], ["95", "95%"], ["99", "99%"]], (v) => { o.conf = Number(v); }))),
    group(L("パーセンタイルの計算方法", "How percentiles are computed"), selectEl(o.quantile, [["weibull", L("(n+1)p 法", "(n+1)p")],
      ["linear", L("ライブラリ (numpy) の既定: 線形補間(R・Excel と同じ)", "The library default (numpy): linear interpolation (as R and Excel)")]], (v) => { o.quantile = v; })),
  ]]];
}
function paramsNormality(o) {
  const item = (key, label) => check(label, o.tests.includes(key), (v) => { o.tests = v ? [...o.tests, key] : o.tests.filter((k) => k !== key); });
  return [["main", L("正規性の検定", "Normality Tests"), () => [
    group(L("分布を検定する方法", "Methods to test distribution(s)"), item("ad", L("Anderson-Darling 検定", "Anderson-Darling test")),
      item("dagostino", L("D'Agostino-Pearson のオムニバス正規性検定(推奨)", "D'Agostino-Pearson omnibus normality test (recommended)")), item("shapiro", L("Shapiro-Wilk 正規性検定", "Shapiro-Wilk normality test")),
      item("ks", L("Kolmogorov-Smirnov 正規性検定(Dallal-Wilkinson-Lilliefors の P 値)", "Kolmogorov-Smirnov normality test with Dallal-Wilkinson-Lilliefor P value"))),
    group(L("計算", "Calculations"), field(L("有意水準 (alpha):", "Significance level (alpha):"), selectEl(String(o.alpha), [["0.05", "0.05"], ["0.01", "0.01"], ["0.1", "0.10"]], (v) => { o.alpha = Number(v); }))),
    hint(L("対数正規分布の検定と QQ プロットには、まだ対応していません。", "Lognormality tests and QQ plots are not available yet.")),
  ]]];
}
function paramsNonlin(o, redraw) {
  return [
    ["model", L("モデル", "Model"), () => {
      const m = S.meta.models.find((x) => x.key === o.model) || S.meta.models[0];
      return [field(L("式を選ぶ:", "Choose an equation:"), selectEl(o.model, S.meta.models.map((x) => [x.key, x.label]), (v) => { o.model = v; o.fixed = {}; o.initial = {}; redraw(); }, { size: Math.min(8, S.meta.models.length) })),
        m && h("div", { class: "equation" }, m.equation),
        hint(L("重みづけなしの最小二乗法であてはめます。反復値は 1 点ずつ個別の点として扱います。", "Fitted by unweighted least squares; each replicate is treated as an individual point."))];
    }],
    ["constrain", L("制約", "Constrain"), () => {
      const m = S.meta.models.find((x) => x.key === o.model);
      return [hint(L("値を入れたパラメータは、その値に固定します(空欄なら推定)。", "A parameter with a value is held constant at that value (leave blank to fit it).")),
        ...(m ? m.params : []).map((p) => field(p, h("input", { type: "text", inputmode: "decimal", value: o.fixed[p] ?? "", placeholder: L("推定する", "Fit"),
          onchange: (e) => { const v = e.target.value.trim(); if (v === "" || !isFinite(Number(v))) delete o.fixed[p]; else o.fixed[p] = Number(v); } })))];
    }],
    ["initial", L("初期値", "Initial values"), () => {
      const m = S.meta.models.find((x) => x.key === o.model);
      o.initial = o.initial || {};
      return [hint(L("反復計算を始める値です。空欄ならデータから自動で決めます。あてはめが別の解に止まったときや、標準誤差が非常に大きいときに入れてください。",
          "Values to start the iterations from. Leave blank to derive them from the data. Enter values when the fit stops at a wrong solution or a standard error is huge.")),
        ...(m ? m.params : []).filter((p) => !(p in (o.fixed || {}))).map((p) => field(p, h("input", { type: "text", inputmode: "decimal", value: o.initial[p] ?? "", placeholder: L("自動", "Auto"),
          onchange: (e) => { const v = e.target.value.trim(); if (v === "" || !isFinite(Number(v))) delete o.initial[p]; else o.initial[p] = Number(v); } }))),
        group(L("収束の判定", "Convergence criteria"), radios(o.convergence || "medium", [
          ["medium", L("Medium(既定。残差平方和の変化が 1.5×10⁻⁸ 未満で終了)", "Medium (default; stops when the sum-of-squares changes by less than 1.5e-8)")],
          ["strict", L("Strict(残差平方和の変化が 10⁻¹⁰ 未満で終了)", "Strict (stops when the sum-of-squares changes by less than 1e-10)")]], (v) => { o.convergence = v; }))];
    }],
    ["compare", L("比較", "Compare"), () => paramsNonlinCompare(o, redraw)],
    ["resid", L("残差", "Residuals"), () => {
      const sel = new Set(o.resid || []);
      return [group(L("作る残差のグラフ", "Residual graphs to create"),
        ...RESID_GRAPHS.map(([k, label]) => check(label, sel.has(k), (v) => { if (v) sel.add(k); else sel.delete(k); o.resid = [...sel]; })))];
    }],
  ];
}
/** Nonlinear regression, "Compare" tab: a second model fitted to the same data (another equation, or the same one with parameters held constant). */
function paramsNonlinCompare(o, redraw) {
  const m2 = S.meta.models.find((x) => x.key === (o.model2 || o.model)) || S.meta.models[0];
  o.fixed2 = o.fixed2 || {};
  const same = (o.model2 || o.model) === o.model;
  const f1 = o.fixed || {}, f2 = o.fixed2;
  const inside = (a, b) => Object.keys(a).length < Object.keys(b).length && Object.keys(a).every((k) => k in b && Number(b[k]) === Number(a[k]));
  const nested = same && (inside(f1, f2) || inside(f2, f1));
  const identical = same && Object.keys(f1).length === Object.keys(f2).length && Object.keys(f1).every((k) => k in f2 && Number(f2[k]) === Number(f1[k]));
  return [check(L("2 つ目のモデルもあてはめて、あてはまりを比べる", "Also fit a second model and compare the two fits"), !!o.compare, (v) => { o.compare = v; redraw(); }),
    o.compare && group(L("モデル 2", "Model 2"),
      field(L("式:", "Equation:"), selectEl(o.model2 || o.model, S.meta.models.map((x) => [x.key, x.label]), (v) => { o.model2 = v; o.fixed2 = {}; redraw(); })),
      h("div", { class: "equation" }, m2.equation),
      hint(L("値を入れたパラメータは、モデル 2 でその値に固定します(空欄なら推定)。モデル 1 は「モデル」と「制約」のタブの設定です。",
        "A parameter with a value is held constant at that value in model 2 (leave blank to fit it). Model 1 is what the Model and Constrain tabs say.")),
      ...m2.params.map((p) => field(p, h("input", { type: "text", inputmode: "decimal", value: o.fixed2[p] ?? "", placeholder: L("推定する", "Fit"),
        onchange: (e) => { const v = e.target.value.trim(); if (v === "" || !isFinite(Number(v))) delete o.fixed2[p]; else o.fixed2[p] = Number(v); redraw(); } })))),
    o.compare && group(L("比べ方", "How the fits are compared"),
      hint(L("AIC と BIC(lmfit の値。小さい方のモデルを選ぶ)は、どの 2 つのモデルにも使えます。AICc は lmfit にないため示しません。",
        "AIC and BIC (lmfit's values; the model with the lower value is preferred) can be used for any two models. AICc is not shown because lmfit does not provide it.")),
      hint(identical ? L("いまは 2 つのモデルが同じです。式を変えるか、固定するパラメータを変えてください。", "The two models are now the same. Choose another equation or hold different parameters constant.")
        : nested ? L("F 検定(追加平方和): 一方がもう一方のパラメータを固定したモデル(入れ子)なので、F 検定も行います。", "F test (extra sum of squares): one model is the other with parameters held constant (nested), so the F test is done as well.")
          : L("F 検定(追加平方和)は入れ子のモデルでだけ有効です。いまの 2 つは入れ子と確認できないため、F 検定は行いません(同じ式で、一方がもう一方の固定をすべて含み、さらに固定を増やしたときだけ行います)。",
            "The F test (extra sum of squares) is valid only for nested models. These two are not known to be nested, so no F test is done (it is done only when both use the same equation and one holds constant everything the other does, and more).")),
      field(L("F 検定の有意水準 (alpha):", "Alpha of the F test:"), selectEl(String(o.compare_alpha || 0.05), [["0.05", "0.05"], ["0.01", "0.01"], ["0.1", "0.10"]], (v) => { o.compare_alpha = Number(v); }))),
    !o.compare && hint(L("例: 4 パラメータの用量反応曲線(モデル 1)と、HillSlope を 1 に固定した 3 パラメータの曲線(モデル 2)を比べる。グラフには両方の曲線を描きます。",
      "Example: a four-parameter dose-response curve (model 1) against the three-parameter curve with HillSlope held at 1 (model 2). Both curves are drawn on the graph."))];
}
/** Cumulative incidence with competing risks (Survival table whose codes are 0 = censored, 1, 2, ... = type of event). */
function paramsCuminc(o) {
  return [["main", L("累積発生率", "Cumulative incidence"), () => [
    group(L("入力", "Input"),
      field(L("打ち切りのコード:", "Censored subject:"), h("input", { type: "number", step: 1, value: o.censor_code, style: "width:70px", onchange: (e) => { o.censor_code = parseInt(e.target.value, 10) || 0; } })),
      hint(L("それ以外の 1 以上の整数(1, 2, 3 …)は、イベントの種類として扱います。ほかの値は無視します。", "Every other whole number of 1 or more (1, 2, 3 ...) is a type of event. Other values are ignored.")),
      field(L("イベントの種類の名前(コード 1 から順に、コンマで区切る):", "Names of the event types (from code 1, separated by commas):"),
        h("input", { type: "text", value: o.event_names || "", placeholder: L("例: 再発, 死亡", "e.g. Relapse, Death"), oninput: (e) => { o.event_names = e.target.value; } }))),
    group(L("信頼区間", "Confidence intervals"),
      field(L("種類:", "Type:"), selectEl(o.ci || "log-log", [["log-log", L("log-log 変換(非対称)", "Log-log transform (asymmetrical)")], ["none", L("計算しない", "None")]], (v) => { o.ci = v; })),
      field(L("分散の推定:", "Variance estimator:"), selectEl(o.var_type || "Aalen", [["Aalen", L("Aalen(既定)", "Aalen (default)")], ["Dinse", "Dinse-Larson"], ["Dinse_Approx", L("Dinse-Larson の近似", "Dinse-Larson, approximate")]], (v) => { o.var_type = v; })),
      field(L("信頼水準:", "Confidence level:"), selectEl(String(o.conf), [["90", "90%"], ["95", "95%"], ["99", "99%"]], (v) => { o.conf = Number(v); }))),
    group(L("表の書き方", "Style"),
      field(L("累積発生率の表:", "Tabulate:"), selectEl(o.tabulate || "percent", [["percent", L("百分率 (%)", "Percent")], ["fraction", L("割合", "Fraction")]], (v) => { o.tabulate = v; })),
      check(L("「いずれかのイベント」の累積発生率も出す", "Also give the cumulative incidence of any event"), o.total !== false, (v) => { o.total = v; })),
    hint(L("ほかの種類のイベントを競合リスクとして扱う推定です(scikit-survival)。群の間の検定は行いません: Gray の検定と Fine-Gray 回帰は Python のライブラリにありません。",
      "The estimate treats the other types of event as competing risks (scikit-survival). No test between groups is done: Gray's test and Fine-Gray regression are not in any Python library.")),
  ]]];
}
const RESID_GRAPHS = [["resid_x", L("残差 対 X", "Residual plot (residuals vs X)")], ["resid_pred", L("残差 対 予測された Y", "Residuals vs predicted Y")],
  ["homosced", L("等分散のプロット(残差の絶対値 対 予測された Y)", "Homoscedasticity plot")], ["qq", L("QQ プロット", "QQ plot")], ["actual_pred", L("実測 対 予測された Y", "Actual vs predicted plot")]];

const SCALE = () => [["percent", L("パーセント (0〜100)", "Percent (0-100)")], ["fraction", L("割合 (0〜1)", "Fraction (0-1)")]];
function decisionGroup(o, fdrFirst) {
  const fdr = ["fdr", h("span", {}, L("偽発見率 (FDR) で判定する。", "False Discovery Rate (FDR) approach."),
    h("div", { class: "sub" }, selectEl(o.decision || "fdr_tsbky", FDR, (v) => { o.decision = v; o.approach = "fdr"; })),
    h("div", { class: "sub" }, L("望む FDR (Q): ", "Desired FDR (Q): "), h("input", { type: "text", inputmode: "decimal", value: o.q, style: "width:60px", onchange: (e) => { o.q = Number(e.target.value) || 1; } }), " %"))];
  const sig = ["sig", h("span", {}, L("統計的有意性で判定する。", "Statistical significance."),
    h("div", { class: "sub" }, selectEl(o.sig || "holm-sidak", [["holm-sidak", L("Holm-Šídák 法で多重比較を補正(推奨)", "Correct for multiple comparisons using the Holm-Šídák method (recommended)")],
      ["sidak", L("Šídák-Bonferroni 法で補正", "Correct for multiple comparisons using the Šídák-Bonferroni method")],
      ["none", L("多重比較を補正しない", "Do not correct for multiple comparisons")]], (v) => { o.sig = v; o.approach = "sig"; })),
    h("div", { class: "sub" }, "alpha: ", selectEl(String(o.alpha), [["0.05", "0.05"], ["0.01", "0.01"], ["0.1", "0.10"]], (v) => { o.alpha = Number(v); })))];
  return group(L("どの P 値を「発見 / 有意」とするか", "How to decide which P values are small enough"), radios(o.approach, fdrFirst ? [fdr, sig] : [sig, fdr], (v) => { o.approach = v; }));
}
function multTestKey(o) {
  const paired = o.design === "paired", gauss = o.gaussian !== false;
  const ok = paired ? (gauss ? ["paired", "ratio"] : ["wilcoxon"]) : (gauss ? ["unpaired"] : ["mw", "ks"]);
  return ok.includes(o.test) ? o.test : ok[0];
}
function paramsMultT(o, redraw) {
  const key = multTestKey(o);
  const set = (k, v) => { o[k] = v; o.test = multTestKey(o); redraw(); };
  return [["main", L("行ごとの t 検定", "Multiple t tests"), () => [
    group(L("実験計画", "Experimental design"), radios(o.design === "paired" ? "paired" : "unpaired", [
      ["unpaired", L("対応なし", "Unpaired")], ["paired", L("対応あり(同じ副列どうしが組)", "Paired (values in the same subcolumn are matched)")]], (v) => set("design", v))),
    group(L("正規分布を仮定しますか?", "Assume Gaussian distribution?"), radios(o.gaussian === false ? "no" : "yes", [
      ["yes", L("はい。パラメトリック検定を使う", "Yes. Use parametric test")], ["no", L("いいえ。ノンパラメトリック検定を使う", "No. Use nonparametric test")]], (v) => set("gaussian", v === "yes"))),
    key === "unpaired"
      ? group(L("検定(個々の P 値の計算方法)", "Choose test (how to compute the individual P values)"), radios(o.variance, [
        ["welch", L("Welch の t 検定。各行の SD が等しいと仮定しない", "Welch t test. Don't assume equal SDs")],
        ["row", L("対応のない t 検定。各行の 2 群の SD は等しいと仮定し、行ごとに SD を求める(既定)", "Unpaired t test. Assume the two groups of a row have the same SD, estimated row by row (default)")],
        ["pooled", L("対応のない t 検定。すべての行で SD が同じと仮定し、プールした SD を使う(検出力が高い)", "Unpaired t test. Assume all rows have the same SD and use one pooled SD (more power)")]], (v) => { o.variance = v; }))
      : group(L("検定", "Choose test"), radios(key, key === "wilcoxon" ? [["wilcoxon", L("Wilcoxon の対応のある符号付き順位検定", "Wilcoxon matched-pairs signed rank test")]]
        : o.design === "paired" ? [["paired", L("対応のある t 検定(組の差が一定)", "Paired t test (the differences between pairs are consistent)")], ["ratio", L("比の対応のある t 検定(組の比が一定)", "Ratio paired t test (the ratios of pairs are consistent)")]]
          : [["mw", L("Mann-Whitney 検定(順位を比べる)", "Mann-Whitney test (compare ranks)")], ["ks", L("Kolmogorov-Smirnov 検定(分布全体を比べる)", "Kolmogorov-Smirnov test (compare cumulative distributions)")]], (v) => { o.test = v; })),
    group(L("割合(合計 100% のデータ)の扱い", "Proportions (data that are parts of 100%)"), radios(o.transform, [
      ["none", L("値をそのまま検定する", "Test the values as they are")],
      ["log", L("lognormal: 対数で検定し、幾何平均の比で報告する(対応なしの t 検定)", "Lognormal: test the logarithms and report ratios of geometric means (unpaired t tests)")],
      ["logit", h("span", {}, L("logit 変換してから検定する(割合のデータに推奨)", "Logit-transform before testing (recommended for proportions)"),
        h("div", { class: "sub" }, L("値の単位: ", "Unit of the values: "), selectEl(o.scale, SCALE(), (v) => { o.scale = v; o.transform = "logit"; })))]], (v) => { o.transform = v; }),
      hint(L("FACS の細胞集団の割合など。0% や 100% ちょうどの値があると logit 変換は使えません。", "For example the percentage of a cell population in FACS. The logit transform cannot be used with values of exactly 0% or 100%."))),
    decisionGroup(o, true),
    group(L("グラフ", "Graphing"),
      check(L("ボルケーノプロットを作る(横軸 = 差または log2(比)、縦軸 = −log10(P))", "Create a volcano plot (X = difference or log2(ratio), Y = -log10(P))"), !!o.volcano, (v) => { o.volcano = v; }),
      field(L("縦軸:", "Y axis:"), selectEl(o.volcano_y || "p", [["p", L("補正前の P 値", "Uncorrected P value")], ["adjusted", L("補正後の P 値 / q 値", "Adjusted P value / q value")]], (v) => { o.volcano_y = v; })),
      check(L("発見(有意)とされた行に名前を付ける", "Label the rows that are discoveries (significant)"), !!o.volcano_labels, (v) => { o.volcano_labels = v; })),
    hint(L("行 = 測定項目(細胞集団など)、列 = 2 つの群、副列 = 個体として、行ごとに 1 つの検定を行います。対応ありでは、列 A の Y2 と列 B の Y2 のように同じ副列の値を組にします。", "Rows are the variables (such as cell populations), the two columns are the groups and the subcolumns the subjects; one test is run per row. For paired tests, values in the same subcolumn (e.g. Y2 of column A and Y2 of column B) are matched.")),
  ]]];
}
function paramsBeta(o, redraw, names, used) {
  if (!used.includes(Number(o.control))) o.control = used[0];
  return [["main", L("Beta 回帰", "Beta regression"), () => [
    group(L("データ", "Data"), field(L("値の単位:", "Unit of the values:"), selectEl(o.scale, SCALE(), (v) => { o.scale = v; })),
      field(L("対照とする列:", "Control column:"), selectEl(String(o.control), used.map((i) => [String(i), `${L("列", "Column")} ${letter(i)} : ${names[i]}`]), (v) => { o.control = Number(v); }))),
    decisionGroup(o, false),
    hint(L("割合を Beta 分布でモデル化し、各列を対照の列と比べます(R の betareg と同じモデル)。グループの表では行ごとに 1 つのモデルをあてはめます。0% や 100% ちょうどの値は扱えません。",
      "Proportions are modelled with a beta distribution and each column is compared with the control column (the model of R's betareg). For a Grouped table one model is fitted per row. Values of exactly 0% or 100% cannot be handled.")),
    hint(L("P 値は漸近的な Wald 検定のため、標本が小さいと小さく出やすい点に注意してください。", "The P values are asymptotic Wald tests and tend to be too small with small samples.")),
  ]]];
}

const PROP_CI = [["wilson", L("Wilson", "Wilson")], ["clopper", L("Clopper-Pearson(「正確」法)", "Clopper-Pearson \"exact\"")]];
function paramsChisq(o, redraw, t) {
  const m = payload(t);
  const nrow = m.values.length, ncol = m.groups.length;
  const is2 = nrow === 2 && ncol === 2, trendOk = !is2 && Math.min(nrow, ncol) === 2;
  const eff = new Set(o.effects || []);
  const tog = (k) => (v) => { if (v) eff.add(k); else eff.delete(k); o.effects = [...eff]; };
  return [
    ["main", L("主な計算", "Main calculations"), () => [
      group(L("報告する効果の大きさ(2×2 の表のみ)", "Effect sizes to report (2x2 tables only)"),
        check(L("相対危険度(前向き研究・実験向け)", "Relative Risk (used for prospective and experimental studies)"), eff.has("rr"), tog("rr"), { disabled: !is2 }),
        check(L("割合の差(寄与危険度)と NNT(前向き研究・実験向け)", "Difference between proportions (attributable risk) and NNT (prospective and experimental studies)"), eff.has("diff"), tog("diff"), { disabled: !is2 }),
        check(L("オッズ比(後ろ向きの症例対照研究向け)", "Odds ratio (used for retrospective case-control studies)"), eff.has("or"), tog("or"), { disabled: !is2 }),
        check(L("感度・特異度・予測値(診断検査向け)", "Sensitivity, specificity and predictive values (used for diagnostic tests)"), eff.has("diag"), tog("diag"), { disabled: !is2 })),
      group(L("P 値の計算方法", "Method to compute the P value"), radios(o.test, [
        ["fisher", is2 ? L("Fisher の正確検定(2×2 で推奨)", "Fisher's exact test (recommended for 2x2)") : L("Fisher の正確検定(2×2 より大きい表は R で計算)", "Fisher's exact test (tables larger than 2x2 are computed by R)"), !is2 && !hasR("base")],
        ["yates", L("Yates の連続補正つき χ² 検定", "Yates' continuity corrected chi-square test"), !is2],
        ["chi2", L("χ² 検定", "Chi-square test")],
        ["trend", L("傾向の χ² 検定", "Chi-square test for trend"), !trendOk]], (v) => { o.test = v; })),
      hint(L("2×2 より大きい表では、常に χ² 検定を行います。割合を比べる z 検定は、χ² 検定(Yates の補正あり・なし)と同じものです。",
        "For tables larger than 2x2 the chi-square test is always used. The z test to compare proportions is the same as the chi-square test (with or without Yates' correction).")),
    ]],
    ["options", L("オプション", "Options"), () => [
      group(L("P 値", "P values"), radios(o.sided, [["one", L("片側", "One-sided")], ["two", L("両側(推奨)", "Two-sided (recommended)")]], (v) => { o.sided = v; })),
      group(L("信頼区間", "Confidence Interval"),
        field(L("信頼水準:", "Confidence level:"), selectEl(String(o.conf), [["90", "90%"], ["95", "95%"], ["99", "99%"]], (v) => { o.conf = Number(v); })),
        field(L("相対危険度:", "Relative risk:"), selectEl(o.rr_ci, [["koopman", L("Koopman の漸近スコア法(推奨)", "Koopman asymptotic score (recommended)")], ["katz", "Katz"]], (v) => { o.rr_ci = v; })),
        field(L("割合の差:", "Difference between proportions:"), selectEl("newcombe", [["newcombe", L("Newcombe/Wilson スコア法(連続補正なし)", "Newcombe/Wilson score without CC")]], () => {})),
        field(L("オッズ比:", "Odds ratio:"), selectEl(o.or_ci, [["woolf", L("Woolf の logit 法", "Woolf logit")], ["exact", L("条件付き正確法 (Cornfield)", "Conditional exact (Cornfield)")]], (v) => { o.or_ci = v; })),
        field(L("感度・特異度など:", "Sensitivity, specificity, etc.:"), selectEl(o.prop_ci, PROP_CI_J, (v) => { o.prop_ci = v; }))),
      hint(L("差の「連続補正つき Newcombe/Wilson」、オッズ比の「Baptista-Pike」、割合の「Wilson/Brown」は Python のライブラリにないため、別の方法を使います(結果の注に明記)。",
        "Newcombe/Wilson with continuity correction (difference), Baptista-Pike (odds ratio) and Wilson/Brown (proportions) are not in any Python library; other methods are used instead (stated in the notes).")),
    ]],
  ];
}
function paramsFractionTable(o, t) {
  const sub = (t.nrep || 1) > 1;
  return one("main", P("Fraction of total", "合計に対する割合"), () => [
    group(L("各値を何で割るか", "Divide each value by its"), radios(o.divide, [["column", sub ? L("列の合計(副列ごと = 反復・個体ごと)", "Column total (each subcolumn = each replicate)") : L("列の合計", "Column total")],
      ...(sub ? [] : [["row", L("行の合計", "Row total")]]), ["grand", L("総計", "Grand total")]], (v) => { o.divide = v; })),
    group(L("結果の表し方", "Display results as"), radios(o.display, [["fraction", L("割合", "Fractions")], ["percent", L("百分率", "Percentages")]], (v) => { o.display = v; })),
    hint(L("結果は新しいデータ表になり、グラフ(積み上げ棒など)や解析に使えます。元の表を変えると更新されます。副列(反復)は 1 つずつ、その副列の合計で割ります(FACS の割合のように個体ごとの構成比を出すため)。空のセルは合計では 0 として扱い、結果も空欄です。",
      "The result is a new data table that can be graphed (e.g. as stacked bars) and analyzed, and that updates when this table changes. Each subcolumn (replicate) is divided by its own total (this gives each subject's composition, as for FACS percentages). Blank cells count as 0 in the totals and stay blank."))]);
}
// with the Jeffreys interval (not offered for the ROC table)
const PROP_CI_J = [...PROP_CI, ["jeffreys", L("Jeffreys(Beta(1/2, 1/2) 事前分布の事後分布の区間)", "Jeffreys (interval of the posterior under a Beta(1/2, 1/2) prior)")]];
function paramsFraction(o, redraw) {
  return [["main", L("合計に対する割合", "Fraction of total"), () => [
    group(L("各値を何で割るか", "Divide each value by its"), radios(o.divide, [["column", L("列の合計", "Column total")], ["row", L("行の合計", "Row total")], ["grand", L("総計", "Grand total")]], (v) => { o.divide = v; })),
    group(L("結果の表し方", "Display results as"), radios(o.display, [["fraction", L("割合", "Fractions")], ["percent", L("百分率", "Percentages")]], (v) => { o.display = v; })),
    group(L("信頼区間", "Confidence intervals"), check(L("信頼区間を計算する", "Calculate confidence intervals"), o.ci !== false, (v) => { o.ci = v; redraw(); }),
      o.ci !== false && field(L("信頼水準:", "Confidence level:"), selectEl(String(o.conf), [["90", "90%"], ["95", "95%"], ["99", "99%"]], (v) => { o.conf = Number(v); })),
      o.ci !== false && field(L("方法:", "Method:"), selectEl(o.prop_ci, PROP_CI_J, (v) => { o.prop_ci = v; })),
      hint(L("信頼区間は、値が人数・個数(整数)のときだけ意味があります。", "Confidence intervals are meaningful only when the values are counts (whole numbers)."))),
  ]]];
}
function paramsSurvival(o, names, used) {
  const tests = new Set(o.tests || []);
  const tog = (k) => (v) => { if (v) tests.add(k); else tests.delete(k); o.tests = [...tests]; };
  return [["main", L("生存曲線", "Survival Curve"), () => [
    group(L("入力", "Input"),
      field(L("死亡 / イベントのコード:", "Death/Event:"), h("input", { type: "number", step: 1, value: o.event_code, style: "width:70px", onchange: (e) => { o.event_code = parseInt(e.target.value, 10); } })),
      field(L("打ち切りのコード:", "Censored subject:"), h("input", { type: "number", step: 1, value: o.censor_code, style: "width:70px", onchange: (e) => { o.censor_code = parseInt(e.target.value, 10); } })),
      hint(L("これ以外の Y の値は無視します。", "All other Y values are ignored."))),
    group(L("群を比べる計算", "Calculations to compare groups"),
      check(L("Log-rank (Mantel-Cox) 検定", "Logrank (Mantel-Cox) test"), tests.has("logrank"), tog("logrank")),
      check(L("Gehan-Breslow-Wilcoxon 検定(早い時点を重く見る)", "Gehan-Breslow-Wilcoxon test (extra weight for early time points)"), tests.has("gehan"), tog("gehan")),
      hint(L("3 群以上の log-rank 検定は SPSS・SAS と同じ方式です。傾向の log-rank 検定は Python のライブラリにないため、ありません。",
        "With three or more groups the log-rank test is computed as in SPSS and SAS. The log-rank test for trend is not in any Python library and is not offered."))),
    group(L("表の書き方", "Style"),
      field(L("生存率の表:", "Tabulate:"), selectEl(o.tabulate, [["percent", L("生存率 (%)", "Percent survival")], ["fraction", L("生存率(割合)", "Fraction survival")]], (v) => { o.tabulate = v; })),
      field(L("信頼水準:", "Confidence level:"), selectEl(String(o.conf), [["90", "90%"], ["95", "95%"], ["99", "99%"]], (v) => { o.conf = Number(v); })),
      hint(L("信頼区間は非対称の区間(log-log 変換)です。", "Confidence intervals are asymmetrical (log-log transform)."))),
  ]], ["mc", L("多重比較", "Multiple Comparisons"), () => [
    group(L("比べる組(3 群以上のとき)", "Which comparisons (three or more groups)"), radios(o.compare || "none", [
      ["none", L("比べない", "No multiple comparisons")], ["all", L("すべての曲線の組", "Compare each survival curve with every other curve")],
      ["control", h("span", {}, L("各曲線を対照と比べる。対照: ", "Compare each curve with a control. Control: "), selectEl(String(o.control ?? 0), used.map((i) => [String(i), `${letter(i)}:${names[i]}`]), (v) => { o.control = Number(v); }))]], (v) => { o.compare = v; })),
    group(L("補正の方法", "Correction"), selectEl(o.method || "holm-sidak", [["holm-sidak", L("Holm-Šídák(既定)", "Holm-Šídák (default)")], ["bonferroni", "Bonferroni"], ["sidak", "Šídák"],
      ["fdr_tsbky", L("FDR: Benjamini-Krieger-Yekutieli の二段階法(推奨)", "FDR: two-stage step-up method of Benjamini, Krieger and Yekutieli (recommended)")], ["fdr_bh", "FDR: Benjamini-Hochberg"], ["fdr_by", "FDR: Benjamini-Yekutieli"],
      ["lsd", L("補正しない(個別の log-rank 検定)", "No correction (individual log-rank tests)")]], (v) => { o.method = v; }),
      field(L("有意水準(FDR なら Q):", "Alpha (Q for FDR):"), numIn(o.alpha ?? 0.05, (v) => { o.alpha = v; }, 60))),
    hint(L("組ごとに log-rank 検定を行います。", "A log-rank test for each pair of curves.")),
  ]]];
}
function paramsGof(o, redraw, t, names, used) {
  const m = payload(t);
  const col = used.includes(Number(o.column)) ? Number(o.column) : used[0];
  const ci = m.groups.indexOf(names[col]);
  const rows = m.values.map((r, i) => ({ name: String(m.rowLabels[i] ?? "").trim() || L(`行 ${i + 1}`, `Row ${i + 1}`), obs: r[ci] ? r[ci][0] : "" })).filter((r) => String(r.obs).trim() !== "");
  o.expected = (o.expected || []).slice(0, rows.length);
  while (o.expected.length < rows.length) o.expected.push("");
  return [["main", L("観測分布と期待分布の比較", "Compare observed distribution with expected"), () => [
    field(L("解析するデータセット:", "Data set to analyze:"), selectEl(String(col), used.map((i) => [String(i), `${letter(i)}:${names[i]}`]), (v) => { o.column = Number(v); o.expected = []; redraw(); })),
    group(L("期待値の入れ方", "Enter expected values as"), radios(o.expected_as, [["number", L("実際の数(人数・個数)", "Actual numbers of objects or events")], ["percent", L("百分率", "Percentages")]], (v) => { o.expected_as = v; })),
    group(L("2 行のとき行う検定", "With two rows, perform"), radios(o.test, [["binomial", L("二項検定(推奨)", "Binomial test (recommended)")], ["chi2", L("χ² 適合度検定", "Chi-square test for goodness of fit")]], (v) => { o.test = v; }),
      hint(L("3 行以上では常に χ² 適合度検定です。", "With three or more rows the chi-square goodness-of-fit test is always used."))),
    group(L("Bayes 因子(2 行の二項検定のとき)", "Bayes factor (binomial test with two rows)"),
      check(L("Bayes 因子 (BF10) も報告する", "Also report the Bayes factor (BF10)"), !!o.bayes, (v) => { o.bayes = v; }),
      field(L("対立仮説での割合の事前分布 Beta(a, b):", "Prior on the proportion under the alternative, Beta(a, b):"), h("span", {}, "a = ", h("input", { type: "text", inputmode: "decimal", value: o.bf_a ?? "", placeholder: "1", style: "width:60px", oninput: (e) => { o.bf_a = e.target.value; } }),
        "  b = ", h("input", { type: "text", inputmode: "decimal", value: o.bf_b ?? "", placeholder: "1", style: "width:60px", oninput: (e) => { o.bf_b = e.target.value; } }))),
      hint(L("空欄なら a = b = 1(0 から 1 の一様分布。ライブラリ pingouin の既定)。ほかの結果は変わりません。", "Blank = a = b = 1 (uniform from 0 to 1; the default of the library, pingouin). No other result changes."))),
    group(L("期待分布", "Expected distribution"), h("table", { class: "result" },
      h("thead", {}, h("tr", {}, h("th", {}, L("分類", "Outcome")), h("th", {}, L("観測値", "Observed #")), h("th", {}, L("期待値", "Expected")))),
      h("tbody", {}, ...rows.map((r, i) => h("tr", {}, h("td", {}, r.name), h("td", {}, String(r.obs)),
        h("td", {}, h("input", { type: "text", inputmode: "decimal", value: o.expected[i] ?? "", style: "width:90px", oninput: (e) => { o.expected[i] = e.target.value; } }))))))),
    hint(L("期待値の合計は、観測値の合計(百分率なら 100)と同じにします。小数も使えます。", "The expected values must add up to the observed total (or to 100 for percentages). Fractions are allowed.")),
  ]]];
}

const pick = (cur, names, used, on) => selectEl(String(used.includes(Number(cur)) ? Number(cur) : used[0]), used.map((i) => [String(i), `${letter(i)}:${names[i]}`]), (v) => on(Number(v)));
const numIn = (v, on, w) => h("input", { type: "text", inputmode: "decimal", value: v ?? "", style: `width:${w || 90}px`, oninput: (e) => on(e.target.value) });
const confSel = (o) => field(L("信頼水準:", "Confidence level:"), selectEl(String(o.conf), [["90", "90%"], ["95", "95%"], ["99", "99%"]], (v) => { o.conf = Number(v); }));
const one = (key, label, body) => [[key, label, body]];
function paramsOneSample(o, redraw) {
  return [["design", L("実験デザイン", "Experimental Design"), () => [
    group(L("検定", "Choose test"), radios(o.test, [["t", L("1 標本の t 検定。実際の平均を仮説の値と比べる", "One sample t test. Compare the mean with a hypothetical value")],
      ["lognormal", L("lognormal の 1 標本 t 検定。幾何平均を仮説の値と比べる", "Lognormal one sample t test. Compare the geometric mean with a hypothetical value")],
      ["wilcoxon", L("Wilcoxon の符号付き順位検定。中央値を仮説の値と比べる", "Wilcoxon signed rank test. Compare the median with a hypothetical value")]], (v) => { o.test = v; redraw(); })),
    field(o.test === "lognormal" ? L("仮説の幾何平均:", "Hypothetical geometric mean:") : L("仮説の値:", "Hypothetical value:"), numIn(o.mu, (v) => { o.mu = v; })),
    o.test === "wilcoxon" && check(L("仮説の値と等しい値は Pratt の方法で順位づけに含める", "Values equal to the hypothetical value: use the method of Pratt"), !!o.pratt, (v) => { o.pratt = v; }),
  ]], ["options", L("オプション", "Options"), () => [
    field(L("P 値:", "P value:"), radios(o.tails, [["one", L("片側", "One-tailed")], ["two", L("両側(推奨)", "Two-tailed (recommended)")]], (v) => { o.tails = v; })),
    o.test !== "wilcoxon" && confSel(o),
    o.test !== "wilcoxon" && bayesGroup(o, "bf_r", L("事前分布の尺度 r (Cauchy):", "Prior scale r (Cauchy):"), "0.707")]]];
}
/** The option to add a Bayes factor to a t test or a correlation; a blank scale means the library default. */
function bayesGroup(o, key, label, dflt, ...more) {
  return group(L("Bayes 因子", "Bayes factor"),
    check(L("Bayes 因子 (BF10) も報告する", "Also report the Bayes factor (BF10)"), !!o.bayes, (v) => { o.bayes = v; }),
    ...more,
    field(label, h("input", { type: "text", inputmode: "decimal", value: o[key] ?? "", placeholder: dflt, style: "width:90px", oninput: (e) => { o[key] = e.target.value; } })),
    check(L("頑健性のグラフも作る(事前分布の幅を変えたときの BF10)", "Also create a robustness plot (BF10 over a range of prior widths)"), !!o.bf_robust, (v) => { o.bf_robust = v; }),
    hint(L(`空欄ならライブラリ (pingouin) の既定 ${dflt} です。Bayes 因子は常に両側の対立仮説のもので、ほかの結果は変わりません。`, `Blank = the default of the library (pingouin), ${dflt}. The Bayes factor is always for the two-sided alternative; no other result changes.`)));
}
function paramsTost(o, redraw, names) {
  const two = o.design !== "one_sample";
  return one("main", L("同等性の検定 (TOST)", "Equivalence test (TOST)"), () => [
    group(L("実験デザイン", "Experimental design"), radios(o.design, [["unpaired", L("対応のない 2 群", "Two unpaired groups")], ["paired", L("対応のある 2 群(同じ行の値が対)", "Two paired groups (values on the same row are matched)")],
      ["one_sample", L("1 標本(各データセットの平均を仮説の値と比べる)", "One sample (the mean of each data set against a hypothetical value)")]], (v) => { o.design = v; redraw(); })),
    o.design === "unpaired" && group(L("2 群の SD", "SDs of the two groups"), radios(o.usevar, [["pooled", L("同じと仮定する(プールした分散。ライブラリの既定)", "Assume equal SDs (pooled variance; the library default)")],
      ["unequal", L("同じと仮定しない(Welch の補正)", "Do not assume equal SDs (Welch's correction)")]], (v) => { o.usevar = v; })),
    group(L("同等性の範囲(データと同じ単位)", "Equivalence bounds (in the units of the data)"),
      field(L("下限:", "Lower bound:"), numIn(o.low, (v) => { o.low = v; })), field(L("上限:", "Upper bound:"), numIn(o.upp, (v) => { o.upp = v; })),
      !two && field(L("仮説の値:", "Hypothetical value:"), numIn(o.mu, (v) => { o.mu = v; })),
      two && field(L("差の向き:", "Report differences as:"), selectEl(o.direction, [["a_b", `${names[0]} - ${names[1]}`], ["b_a", `${names[1]} - ${names[0]}`]], (v) => { o.direction = v; })),
      hint(two ? L("範囲は平均の差に対するものです。例: 差が −1 から 1 の間なら同等とみなすとき、下限 −1、上限 1。データを見る前に決めておきます。", "The bounds are for the difference between the means. Example: if a difference between -1 and 1 counts as equivalent, enter -1 and 1. Choose them before seeing the data.")
        : L("範囲は「平均 − 仮説の値」に対するものです。データを見る前に決めておきます。", "The bounds are for the mean minus the hypothetical value. Choose them before seeing the data."))),
    field("Alpha:", selectEl(String(o.alpha), [["0.05", L("0.05(90% 信頼区間)", "0.05 (90% confidence interval)")], ["0.01", L("0.01(98% 信頼区間)", "0.01 (98% confidence interval)")], ["0.1", L("0.10(80% 信頼区間)", "0.10 (80% confidence interval)")]], (v) => { o.alpha = Number(v); })),
    hint(L("2 つの片側 t 検定です。両方の P 値が alpha より小さいとき同等と判断します。対応する信頼区間は 1 − 2 × alpha です。", "Two one-sided t tests. Equivalence is concluded when both P values are below alpha. The matching confidence interval is 1 - 2 × alpha."))]);
}
function paramsEstimation(o, names, used) {
  return one("main", L("推定プロット", "Estimation plot"), () => [
    field(L("対照の群:", "Control group:"), pick(o.control, names, used, (v) => { o.control = v; })),
    confSel(o),
    group(L("ブートストラップ (BCa)", "Bootstrap (BCa)"),
      field(L("リサンプリングの回数:", "Number of resamples:"), numIn(o.n_boot, (v) => { o.n_boot = v; })),
      field(L("乱数の種:", "Random seed:"), numIn(o.seed, (v) => { o.seed = v; })),
      hint(L("回数の既定はライブラリ (scipy) の既定 9999 です。乱数の種を固定しているので、同じデータなら同じ結果になります。", "The default number of resamples is that of the library (scipy), 9999. The seed is fixed, so the same data always give the same result."))),
    hint(L("各群の値と、対照の群との平均の差(ブートストラップ信頼区間つき)のグラフを作ります。群は対応のないものとして扱います。", "Creates a graph of the values of each group and of the difference between its mean and that of the control group, with a bootstrap confidence interval. The groups are treated as unpaired."))]);
}
function paramsFreq(o) {
  return one("main", L("度数分布", "Frequency Distribution"), () => [
    group(L("作るもの", "Create"), radios(o.create, [["freq", L("度数分布", "Frequency distribution")], ["cumulative", L("累積度数分布", "Cumulative frequency distribution")]], (v) => { o.create = v; })),
    group(L("集計", "Tabulate"), radios(o.tabulate, [["count", L("値の数", "Number of data points")], ["fraction", L("相対度数(割合)", "Relative frequencies as fraction")], ["percent", L("相対度数(百分率)", "Relative frequencies as percent")]], (v) => { o.tabulate = v; })),
    group(L("ビン", "Bins"), field(L("ビンの幅(空欄で自動):", "Bin width (blank = automatic):"), numIn(o.bin_width, (v) => { o.bin_width = v; })),
      field(L("最初のビンの中心(空欄で自動):", "Center of the first bin (blank = automatic):"), numIn(o.first_center, (v) => { o.first_center = v; })),
      hint(L("境界上の値は上のビンに入ります。結果のグラフ(棒グラフ)が自動で作られます。", "A value on a border goes into the upper bin. A bar graph of the result is created.")))]);
}
function paramsRoc(o, names, used) {
  return one("main", L("ROC 曲線", "ROC Curve"), () => [
    field(L("対照の値:", "Control values:"), pick(o.control, names, used, (v) => { o.control = v; })),
    field(L("患者の値:", "Patient values:"), pick(o.patient, names, used, (v) => { o.patient = v; })),
    confSel(o), field(L("感度・特異度の信頼区間:", "CI of sensitivity, specificity:"), selectEl(o.prop_ci, PROP_CI, (v) => { o.prop_ci = v; })),
    group(L("ROC 曲線の表し方", "Report ROC curve as"), radios(o.report, [["fraction", L("割合", "Fraction")], ["percent", L("百分率", "Percentage")]], (v) => { o.report = v; })),
    hint(L("面積の信頼区間はブートストラップ(BCa)です(Hanley-McNeil 法は Python のライブラリにないため)。", "The CI of the area is a bootstrap (BCa) interval (the Hanley-McNeil method is not in any Python library)."))]);
}
function paramsBa(o, names, used) {
  return one("main", "Bland-Altman", () => [
    field(L("方法 A の列:", "Dataset with method A:"), pick(o.a, names, used, (v) => { o.a = v; })),
    field(L("方法 B の列:", "Dataset with method B:"), pick(o.b, names, used, (v) => { o.b = v; })),
    group(L("計算", "Calculate"), radios(o.calc, [["diff_ab", L("差 (A − B) と平均", "Difference (A - B) vs. average")], ["ratio_ab", L("比 (A / B) と平均", "Ratio (A / B) vs. average")],
      ["pct_ab", L("差の百分率 100×(A − B)/平均 と平均", "%Difference (100*(A - B)/average) vs. average")], ["diff_ba", L("差 (B − A) と平均", "Difference (B - A) vs. average")],
      ["ratio_ba", L("比 (B / A) と平均", "Ratio (B / A) vs. average")], ["pct_ba", L("差の百分率 100×(B − A)/平均 と平均", "%Difference (100*(B - A)/average) vs. average")]], (v) => { o.calc = v; }))]);
}
function paramsOutliers(o) {
  return one("main", L("外れ値の検出", "Identify Outliers"), () => [
    group(L("方法", "Method"), radios(o.method, [["rout", L("ROUT(Python のライブラリにないため使えません)", "ROUT (not in any Python library)"), true],
      ["grubbs", L("Grubbs の検定(外れ値を 1 つまで)", "Grubbs' (can only find one outlier)")], ["iterative", L("反復 Grubbs の検定(推奨されません)", "Iterative Grubbs' (can find several; not recommended)")]], (v) => { o.method = v; })),
    field("Alpha:", selectEl(String(o.alpha), [["0.05", "0.05"], ["0.01", "0.01"], ["0.001", "0.001"]], (v) => { o.alpha = Number(v); }))]);
}
function paramsPstack(o, redraw, names, used) {
  return one("main", L("複数の P 値の解析", "Analyze a stack of P values"), () => [
    field(L("P 値の列:", "Column of P values:"), pick(o.column, names, used, (v) => { o.column = v; })),
    group(L("方法", "Approach"), radios(o.approach, [["fdr", h("span", {}, L("偽発見率 (FDR)", "False Discovery Rate (FDR) approach"), h("div", { class: "sub" }, selectEl(o.fdr, FDR, (v) => { o.fdr = v; }), " Q = ", numIn(o.q, (v) => { o.q = v; }, 50), " %"))],
      ["sig", h("span", {}, L("統計的有意性", "Statistical significance"), h("div", { class: "sub" }, selectEl(o.sig, [["holm-sidak", L("Holm-Šídák(推奨)", "Holm-Šídák (recommended)")], ["bonferroni", "Bonferroni-Dunn"], ["sidak", "Bonferroni-Šídák"]], (v) => { o.sig = v; }), " alpha = ", numIn(o.alpha, (v) => { o.alpha = v; }, 60)))]], (v) => { o.approach = v; })),
    hint(L("P 値は 0〜1 の小数で入れます。行のタイトルが比較の名前になります。順位をつけた P 値のグラフが自動で作られます。", "Enter P values as fractions between 0 and 1; row titles name the comparisons. A graph of the ranked P values is created."))]);
}
function paramsCorr(o, redraw, names, used, t) {
  return one("main", L("相関", "Correlation"), () => [
    t.type !== "xy" && group(L("どの組の相関?", "Which pairs?"), radios(o.pairs, [["matrix", L("すべての列の組(相関行列)", "Compute r for every pair of data sets (correlation matrix)")],
      ["control", h("span", {}, L("各列と対照の列", "Compute r between each data set and a control data set"), h("div", { class: "sub" }, pick(o.control, names, used, (v) => { o.control = v; })))],
      ["two", h("span", {}, L("2 つの列", "Compute r between two data sets"), h("div", { class: "sub" }, pick(o.a, names, used, (v) => { o.a = v; }), " vs. ", pick(o.b, names, used, (v) => { o.b = v; })))]], (v) => { o.pairs = v; redraw(); })),
    t.type === "xy" && hint(L("X と各データセットの相関を計算します。", "r is computed between X and each data set.")),
    group(L("ガウス分布を仮定する?", "Assume data are sampled from a Gaussian distribution?"), radios(o.method, [["pearson", L("はい。Pearson の相関係数", "Yes. Compute Pearson correlation coefficients.")], ["spearman", L("いいえ。Spearman の順位相関", "No. Compute nonparametric Spearman correlation.")]], (v) => { o.method = v; })),
    o.pairs !== "matrix" && field(L("P 値:", "P value:"), radios(o.tails, [["one", L("片側", "One-tailed")], ["two", L("両側(推奨)", "Two-tailed (recommended)")]], (v) => { o.tails = v; })),
    o.method === "pearson" && confSel(o),
    o.method === "pearson" && bayesGroup(o, "bf_kappa", L("事前分布の幅 kappa:", "Prior width kappa:"), "1",
      field(L("方法:", "Method:"), selectEl(o.bf_method || "ly", [["ly", L("Ly らの方法(引き伸ばした beta 分布。ライブラリの既定)", "Ly et al. (stretched beta prior; the library default)")], ["wetzels", L("Wetzels と Wagenmakers (JZS。kappa は使わない)", "Wetzels and Wagenmakers (JZS; kappa is not used)")]], (v) => { o.bf_method = v; }))),
    t.type !== "xy" && check(L("欠損のある行を除き、すべての係数を同じ行から計算する", "Exclude rows with any missing value, so every coefficient uses the same rows"), !!o.complete_rows, (v) => { o.complete_rows = v; })]);
}
function catGroup(o, names, used, exclude) {
  const cs = new Set(o.categorical_idx || []);
  return group(L("数値をカテゴリとして扱う変数(文字の列は自動でカテゴリ。参照水準 = 表で最初の水準)", "Treat these numeric variables as categorical (text columns are categorical automatically; reference level = the first level in the table)"),
    h("div", { class: "sets" }, ...used.filter((i) => !exclude.includes(i)).map((i) => check(`${letter(i)}:${names[i]}`, cs.has(i), (v) => { if (v) cs.add(i); else cs.delete(i); o.categorical_idx = [...cs]; }))),
    field(L("参照水準:", "Reference level:"), selectEl(o.ref_rule || "first", [["first", L("表で最初の水準(既定)", "First level in the table (default)")], ["last", L("表で最後の水準", "Last level")],
      ["most", L("最も多い水準", "Most frequent level")], ["least", L("最も少ない水準", "Least frequent level")]], (v) => { o.ref_rule = v; })));
}
function paramsMlr(o, redraw, names, used, logistic) {
  const xs = new Set(o.x || []);
  const poisson = logistic === "poisson";
  if (poisson) logistic = false;
  return one("main", poisson ? L("Poisson 回帰", "Poisson regression") : logistic ? L("多重ロジスティック回帰", "Multiple logistic regression") : L("重回帰", "Multiple linear regression"), () => [
    field(L("従属変数 (Y):", "Dependent variable (Y):"), pick(o.y, names, used, (v) => { o.y = v; redraw(); })),
    group(L("独立変数 (X)(何も選ばなければ残りすべて)", "Independent variables (X) (none checked = all the others)"),
      h("div", { class: "sets" }, ...used.filter((i) => i !== Number(o.y)).map((i) => check(`${letter(i)}:${names[i]}`, xs.has(i), (v) => { if (v) xs.add(i); else xs.delete(i); o.x = [...xs]; })))),
    !logistic && !poisson && check(L("切片を含める", "Include the intercept"), o.intercept !== false, (v) => { o.intercept = v; }),
    poisson && hint(L("Y は数え上げた数(0 以上の整数)にします。", "Y must hold counts (whole numbers, 0 or more).")),
    logistic && hint(L("Y は 0 と 1 だけの列にします。", "Y must hold only 0 and 1.")), catGroup(o, names, used, [Number(o.y)]),
    group(L("変数の変換", "Transform variables"), ...used.filter((i) => !(logistic || poisson) || i !== Number(o.y)).map((i) => field(`${letter(i)}:${names[i]}`,
      selectEl((o.transforms_idx || {})[i] || "", [["", L("そのまま", "None")], ["log10", "log10"], ["ln", "ln"]], (v) => { o.transforms_idx = { ...(o.transforms_idx || {}) }; if (v) o.transforms_idx[i] = v; else delete o.transforms_idx[i]; })))),
    confSel(o)]);
}
function paramsPca(o, redraw, names, used) {
  const vs = new Set(o.vars || []);
  return [["main", L("データ", "Data"), () => [
    group(L("解析する変数(何も選ばなければすべて)", "Variables to analyze (none checked = all)"),
      h("div", { class: "sets" }, ...used.map((i) => check(`${letter(i)}:${names[i]}`, vs.has(i), (v) => { if (v) vs.add(i); else vs.delete(i); o.vars = [...vs]; })))),
    hint(L("1 行 = 1 個体(観測)、1 列 = 1 変数。欠損のある行は除きます。", "One row per observation, one column per variable. Rows with a missing value are left out.")),
    field(L("主成分回帰の応答(任意。PCA に使わない数値の変数):", "Outcome for principal component regression (optional; a numeric variable not in the PCA):"),
      selectEl(o.pcr_y == null ? "" : String(o.pcr_y), [["", L("(なし)", "(none)")], ...used.map((i) => [String(i), `${letter(i)}:${names[i]}`])], (v) => { o.pcr_y = v === "" ? null : Number(v); })),
    field(L("スコアの点を群ごとに色分けする変数(任意。PCA には使いません):", "Variable that colours the score points by group (optional; not used in the PCA):"),
      selectEl(o.color_by == null ? "" : String(o.color_by), [["", L("(なし)", "(none)")], ...used.map((i) => [String(i), `${letter(i)}:${names[i]}`])], (v) => { o.color_by = v === "" ? null : Number(v); })),
    hint(L("群の名前(文字でも数字でも可)が入った列を選びます。スコアプロットとバイプロットに使い、凡例が付きます。", "Choose a column that holds group names (text or numbers). It is used in the score plot and the biplot, which get a legend.")),
  ]], ["options", L("オプション", "Options"), () => [
    group(L("データの前処理", "Method"), radios(o.scaling, [
      ["standardize", L("標準化(相関行列の PCA。推奨)", "Standardize: center and scale to SD 1 (PCA on the correlation matrix; recommended)")],
      ["center", L("中心化のみ(共分散行列の PCA)", "Center only: subtract the mean (PCA on the covariance matrix)")]], (v) => { o.scaling = v; })),
    group(L("主成分の選び方", "Method for selecting principal components"), radios(o.select, [
      ["parallel", h("span", {}, L("平行分析(推奨)", "Parallel analysis (recommended)"), h("div", { class: "sub" },
        L("シミュレーション ", "Simulations "), numIn(o.n_sim, (v) => { o.n_sim = v; }, 70), L(" 回、", ", "), numIn(o.percentile, (v) => { o.percentile = v; }, 50), L(" パーセンタイル、乱数の種 ", "th percentile, random seed "),
        numIn(o.seed, (v) => { o.seed = v; }, 100)))],
      ["kaiser", h("span", {}, L("固有値が次より大きい主成分(Kaiser の基準 = 1): ", "Components with eigenvalues greater than (Kaiser rule = 1): "), numIn(o.cutoff, (v) => { o.cutoff = v; }, 50))],
      ["first", h("span", {}, L("固有値の大きい順に ", "The first "), numIn(o.k, (v) => { o.k = v; }, 40), L(" 個", " components"))],
      ["variance", h("span", {}, L("累積寄与率が次に達するまで (%): ", "Until this percent of the total variance is explained: "), numIn(o.target, (v) => { o.target = v; }, 50))],
      ["all", L("すべての主成分", "All components")]], (v) => { o.select = v; })),
    hint(L("負荷量・固有ベクトル・スコアは選んだ主成分について示します。", "Loadings, eigenvectors and scores are shown for the selected components.")),
    group(L("グラフにする主成分(スコア・負荷量・バイプロット)", "Components to graph (scores, loadings, biplot)"),
      h("div", {}, L("X 軸: PC ", "X axis: PC "), numIn(o.graph_x, (v) => { o.graph_x = v; }, 40), L(" Y 軸: PC ", "   Y axis: PC "), numIn(o.graph_y, (v) => { o.graph_y = v; }, 40)),
      hint(L("番号で指定します(例: 1 と 3)。空欄なら、選ばれた主成分の最初の 2 つ(1 つしか選ばれなければ PC1 と PC2)。", "Enter component numbers (e.g. 1 and 3). Blank: the first two selected components (PC1 and PC2 when only one is selected)."))),
    group(L("スコアプロットの点のラベル", "Labels of the points of the score plot"),
      h("div", {}, selectEl(o.point_labels === "var" ? `v${o.label_var}` : (o.point_labels || "none"), [["none", L("付けない", "None")], ["row", L("行の番号", "Row number")], ["title", L("行のタイトル", "Row title")],
        ...used.map((i) => [`v${i}`, L(`変数 ${letter(i)}:${names[i]}`, `Variable ${letter(i)}:${names[i]}`)])],
        (v) => { if (v[0] === "v") { o.point_labels = "var"; o.label_var = Number(v.slice(1)); } else { o.point_labels = v; o.label_var = null; } })),
      check(L("バイプロットの点にも付ける", "Also label the points of the biplot"), !!o.label_biplot, (v) => { o.label_biplot = v; }),
      check(L("ラベルが重ならないように自動でずらす(ずらしたラベルは細い線で点とつなぎます)", "Move labels apart so that they do not overlap (a thin line joins a moved label to its point)"), o.label_repel !== false, (v) => { o.label_repel = v; }),
      hint(L("変数を選ぶと、その変数は PCA には使いません(名前や ID の列を選びます)。行のタイトルがない行は行の番号になります。",
        "A variable chosen here is not used in the PCA (choose a column of names or IDs). A row without a title gets its row number."))),
    group(L("楕円(スコアプロット・バイプロット)", "Ellipses (score plot, biplot)"),
      h("div", {}, selectEl(o.ellipse || "", [["", L("描かない", "None")], ["data", L("データの楕円(個々の点のばらつきの範囲)", "Data ellipse (spread of the individual points)")],
        ["mean", L("平均の信頼楕円(平均の信頼領域)", "Confidence ellipse of the mean")]], (v) => { o.ellipse = v; }),
        L(" 水準 ", "  level "), numIn(o.ellipse_level ?? 95, (v) => { o.ellipse_level = v; }, 50), " %"),
      hint(L("「データ」タブで色分けの変数を選ぶと、群ごとに描きます。2 変量正規分布を仮定します。点が 3 つ未満の群には描きません。",
        "With a colouring variable (Data tab) one ellipse is drawn for each group. A bivariate normal distribution is assumed. Groups with fewer than 3 points get no ellipse."))),
  ]]];
}
function varsGroup(o, names, used) {
  const vs = new Set(o.vars || []);
  return group(L("解析する変数(何も選ばなければ数値の変数すべて)", "Variables to analyze (none checked = all numeric variables)"),
    h("div", { class: "sets" }, ...used.map((i) => check(`${letter(i)}:${names[i]}`, vs.has(i), (v) => { if (v) vs.add(i); else vs.delete(i); o.vars = [...vs]; }))));
}
const SCALE3 = () => [["none", L("なし(元の値)", "None")], ["center", L("中心化(平均を引く)", "Center (subtract the mean)")], ["standardize", L("標準化(平均 0、SD 1)", "Standardize (mean 0, SD 1)")]];
function paramsFromMv(o, redraw, names, used, which) {
  const v = (key, label, optional) => field(label, selectEl(o[key] == null ? "" : String(o[key]), [...(optional ? [["", L("(なし)", "(none)")]] : []), ...used.map((i) => [String(i), `${letter(i)}:${names[i]}`])],
    (x) => { o[key] = x === "" ? null : Number(x); redraw(); }));
  const tab = ["vars", L("変数", "Variables"), () => which === "ttests_mv" ? [
      v("y", L("応答(Y):", "Response (Y):")), v("group", L("群の変数(水準がちょうど 2 つ):", "Grouping variable (exactly two levels):")),
      v("subject", L("個体の変数(対応のある検定のとき):", "Subject variable (for paired tests):"), true),
      hint(L("多変量の表の 1 行 = 1 観測。群・個体は文字でも数でも入れられます。", "One row per observation. Groups and subjects may be text or numbers."))]
    : which === "survival_mv" ? [v("time", L("経過時間:", "Elapsed time:")), v("event", L("イベント / 打ち切りのコード:", "Event/censored code:")), v("group", L("群の変数:", "Grouping variable:"), true)]
      : [v("x_var", "X:"), v("y", "Y:"), v("group", L("群の変数(水準ごとに曲線を 1 本):", "Grouping variable (one curve per level):"), true)]];
  const rest = which === "ttests_mv" ? paramsTtests(o, redraw, [L("群 1", "Group 1"), L("群 2", "Group 2")]) : which === "survival_mv" ? paramsSurvival(o, names, used).filter(([k]) => k !== "mc") : paramsNonlin(o, redraw).filter(([k]) => k !== "compare");
  return [tab, ...rest];
}
function paramsMultifactor(o, redraw, names, used) {
  const fs = new Set(o.factors_idx || []);
  return one("main", L("多因子分散分析", "Multifactor ANOVA"), () => [
    field(L("応答(Y):", "Response variable (Y):"), pick(o.y, names, used, (v) => { o.y = v; redraw(); })),
    group(L("要因(カテゴリ変数。何も選ばなければ文字の列すべて)", "Factors (categorical; none checked = every text column)"),
      h("div", { class: "sets" }, ...used.filter((i) => i !== Number(o.y)).map((i) => check(`${letter(i)}:${names[i]}`, fs.has(i), (v) => { if (v) fs.add(i); else fs.delete(i); o.factors_idx = [...fs]; })))),
    field(L("交互作用:", "Interactions:"), selectEl(String(o.interactions), [["1", L("主効果だけ", "Main effects only")], ["2", L("2 要因の交互作用まで", "Up to two-way interactions")], ["3", L("3 要因の交互作用まで", "Up to three-way interactions")]], (v) => { o.interactions = Number(v); })),
    check(L("η²、偏 η²、Cohen の f を報告する", "Report eta squared, partial eta squared and Cohen's f"), !!o.effect_sizes, (v) => { o.effect_sizes = v; }),
    hint(L("1 行 = 1 観測。要因は文字(例: WT / KO)で入れます。反復測定は扱いません。", "One row per observation; enter the factors as text (e.g. WT / KO). Not for repeated measures."))]);
}
function paramsHclust(o, redraw, names, used) {
  return [["data", L("データ", "Data"), () => [varsGroup(o, names, used),
    group(L("クラスタリングするもの", "Cluster"), radios(o.cluster, [["rows", L("行(既定)", "Rows (default)")], ["columns", L("列", "Columns")], ["both", L("行と列(別々に)", "Rows and columns (separately)")]], (v) => { o.cluster = v; }))]],
  ["options", L("オプション", "Options"), () => [
    group(L("尺度合わせ(列を先に、行を後に)", "Scaling (columns first, then rows)"), field(L("列:", "Columns:"), selectEl(o.col_scale, SCALE3(), (v) => { o.col_scale = v; })), field(L("行:", "Rows:"), selectEl(o.row_scale, SCALE3(), (v) => { o.row_scale = v; }))),
    group(L("距離", "Distance"), selectEl(o.distance, [["euclidean", "Euclidean"], ["manhattan", "Manhattan"], ["pearson", L("Pearson 相関距離 (1 − r)", "Pearson correlation (1 - r)")], ["cosine", L("コサイン距離", "Cosine")]], (v) => { o.distance = v; })),
    group(L("連結法", "Linkage method"), selectEl(o.linkage, [["complete", "Complete"], ["single", "Single"], ["simple_average", "Simple average (WPGMA)"], ["group_average", "Group average (UPGMA)"], ["centroid", "Centroid"], ["median", "Median"], ["ward", "Ward"]], (v) => { o.linkage = v; })),
    group(L("クラスタの数(空欄 = 決めない)", "Number of clusters (blank = none)"), field(L("行:", "Rows:"), numIn(o.k_rows, (v) => { o.k_rows = v; }, 50)), field(L("列:", "Columns:"), numIn(o.k_columns, (v) => { o.k_columns = v; }, 50))),
    hint(L("TycheStat の既定は「列を標準化・Euclidean・Complete」です。", "TycheStat's defaults: standardized columns, Euclidean distance and complete linkage.")),
  ]]];
}
function paramsKmeans(o, redraw, names, used) {
  return [["data", L("データ", "Data"), () => [varsGroup(o, names, used)]],
  ["options", L("オプション", "Options"), () => [
    group(L("列の尺度合わせ", "Column scaling"), selectEl(o.col_scale, SCALE3(), (v) => { o.col_scale = v; })),
    group(L("クラスタの数", "Number of clusters"), field(L("最小:", "Minimum:"), numIn(o.k_min, (v) => { o.k_min = v; }, 40)), field(L("最大:", "Maximum:"), numIn(o.k_max, (v) => { o.k_max = v; }, 40)),
      field(L("所属を表示する k:", "k to show memberships for:"), numIn(o.k_show, (v) => { o.k_show = v; }, 40))),
    field(L("乱数の種:", "Random seed:"), numIn(o.seed, (v) => { o.seed = v; }, 100)),
    hint(L("初期値は k-means++、計算は Lloyd 法です(Hartigan-Wong 法は Python にありません)。", "k-means++ starting centres; Lloyd's iterations (the Hartigan-Wong algorithm is not available in Python).")),
  ]]];
}
function paramsCox(o, redraw, names, used) {
  const xs = new Set(o.x || []);
  return [["main", L("モデル", "Model"), () => [
    field(L("経過時間の変数:", "Elapsed time variable:"), pick(o.time, names, used, (v) => { o.time = v; redraw(); })),
    field(L("イベント / 打ち切りの変数:", "Event/censor variable:"), pick(o.event, names, used, (v) => { o.event = v; redraw(); })),
    field(L("イベント(死亡など)を表す値:", "Value that denotes an event (death):"), numIn(o.event_code, (v) => { o.event_code = v; }, 70)),
    field(L("打ち切りを表す値:", "Value that denotes censored:"), numIn(o.censor_code, (v) => { o.censor_code = v; }, 70)),
    field(L("ほかの値の扱い:", "Treat other values as:"), selectEl(o.other || "missing", [["missing", L("欠損(既定)", "Missing (default)")], ["censored", L("打ち切り", "Censored")], ["event", L("イベント", "Deaths/events")]], (v) => { o.other = v; })),
    group(L("予測変数(何も選ばなければ残りすべて)", "Predictor variables (none checked = all the others)"),
      h("div", { class: "sets" }, ...used.filter((i) => i !== Number(o.time) && i !== Number(o.event)).map((i) => check(`${letter(i)}:${names[i]}`, xs.has(i), (v) => { if (v) xs.add(i); else xs.delete(i); o.x = [...xs]; })))),
    group(L("同じ時刻に重なったイベントの扱い", "Method for tied event times"), radios(o.ties || "efron", [
      ["efron", L("Efron 法(推奨)", "Efron's method (recommended)")],
      ["breslow", L("Breslow 法(ほかのソフトとの照合用。statsmodels の既定)", "Breslow's method (to match other software; the statsmodels default)")]], (v) => { o.ties = v; }),
      hint(L("TycheStat には Exact 法がないため、重なりがあると、Exact 法を使うソフトと値が少し違うことがあります。",
        "TycheStat has no exact method, so with ties the values can differ slightly from software that uses it."))),
    catGroup(o, names, used, [Number(o.time), Number(o.event)]),
    field(L("推定生存曲線を描く変数(カテゴリ変数の水準ごとに 1 本):", "Plot estimated survival curves for each level of:"),
      selectEl(o.curve_var == null ? "" : String(o.curve_var), [["", L("なし(基準の曲線だけ)", "None (the baseline curve only)")], ...used.filter((i) => i !== Number(o.time) && i !== Number(o.event)).map((i) => [String(i), `${letter(i)}:${names[i]}`])], (v) => { o.curve_var = v === "" ? null : Number(v); })),
    confSel(o),
    hint(L("1 行 = 1 個体。経過時間は 0 以上の数値で入れます(日付ではなく)。", "One row per subject. Enter elapsed times (not dates)."))]]];
}
function paramsNested(o, redraw, names, used, anova) {
  const list = [["options", L("オプション", "Options"), () => [
    !anova && check(L("比較の向きを入れ替える (A−B) と (B−A)", "Swap direction of comparisons (A-B) vs. (B-A)"), !!o.swap, (v) => { o.swap = v; }), confSel(o),
    group(L("副列の分散が 0 と推定されたとき", "When the variance among subcolumns is estimated as zero"), radios(o.drop_zero ? "drop" : "keep", [
      ["keep", L("変量効果を残す(自由度 = 副列の数 − 列の数)", "Keep the random effect (df = subcolumns - columns)")],
      ["drop", L("変量効果を落とす(自由度 = 値の総数 − 列の数)", "Drop the random effect (df = values - columns)")]], (v) => { o.drop_zero = v === "drop"; })),
    hint(L("列は固定効果、副列は変量効果の混合効果モデル (REML) です。値は副列の中に縦に並べて入れます。", "A mixed-effects model (REML): columns are fixed, subcolumns random. Replicates are stacked down each subcolumn."))]]];
  if (anova) list.unshift(["mc", L("多重比較", "Multiple Comparisons"), () => [
    group(L("どの比較?", "Which comparisons?"), radios(o.compare, [["none", L("多重比較をしない", "No multiple comparisons")], ["all", L("すべての列の平均を互いに比べる", "Compare the mean of each column with the mean of every other column")],
      ["control", h("span", {}, L("各列の平均を対照の列と比べる", "Compare the mean of each column with the mean of a control column"), h("div", { class: "sub" }, pick(o.control, names, used, (v) => { o.control = v; })))]], (v) => { o.compare = v; redraw(); })),
    o.compare !== "none" && field(L("検定:", "Test:"), selectEl(o.method || (o.compare === "all" ? "tukey" : "sidak"), [...(o.compare === "all" ? [["tukey", L("Tukey(推奨)", "Tukey (recommended)")]] : []), ["sidak", "Šídák"], ["bonferroni", "Bonferroni"], ["holm-sidak", "Holm-Šídák"], ["lsd", L("Fisher の LSD(補正なし)", "Fisher's LSD (uncorrected)")]], (v) => { o.method = v; })),
    hint(L("Dunnett の検定は、この形のモデルでは Python のライブラリで計算できないため、ありません。", "Dunnett's test is not offered: no Python library computes it for this model."))]]);
  return list;
}
function paramsBayesMixed(o, redraw, names, used, nested) {
  const many = used.length > 2, who = nested ? L("副列", "subcolumns") : L("個体(行)", "subjects (rows)");
  const intIn = (key, w) => h("input", { type: "text", inputmode: "decimal", value: o[key] ?? "", style: `width:${w}px`, oninput: (e) => { o[key] = e.target.value; } });
  return [["main", L("モデル", "Model"), () => [
    hint(nested ? L("列は固定効果、副列(個体)は変量効果の混合効果モデルを Bayes 推定します。平均の差の事後分布(中央値、区間、差が正である確率)を報告します。値は副列の中に縦に並べて入れます。", "A Bayesian mixed-effects model: columns are fixed, subcolumns (subjects) random. It reports the posterior of the differences between means (median, interval, probability that the difference is positive). Replicates are stacked down each subcolumn.")
      : L("列(条件)は固定効果、行(個体)は変量効果の混合効果モデルを Bayes 推定します。同じ行の値は同じ個体の反復測定です。欠損値があっても使えます。", "A Bayesian mixed-effects model: columns (conditions) are fixed, rows (subjects) random. Values on one row are repeated measures of one subject. Missing values are allowed.")),
    many ? group(L("どの差を報告する?", "Which differences?"), radios(o.compare, [
      ["control", h("span", {}, L("各列の平均と対照の列の差", "Each column against a control column"), h("div", { class: "sub" }, pick(o.control, names, used, (v) => { o.control = v; })))],
      ["all", L("すべての列の組の差", "Every pair of columns")]], (v) => { o.compare = v; redraw(); }))
      : check(L("差の向きを入れ替える (A−B) と (B−A)", "Swap direction of the difference (A-B) vs. (B-A)"), !!o.swap, (v) => { o.swap = v; }),
    group(L("事後分布の区間", "Posterior interval"), radios(o.interval || "eti", [["eti", L("等裾区間 (ETI) と中央値(既定)", "Equal-tailed interval (ETI) and median (default)")],
      ["hdi", L("最高密度区間 (HDI) と中央値", "Highest-density interval (HDI) and median")]], (v) => { o.interval = v; }),
      field(L("区間に含める確率:", "Probability mass of the interval:"), selectEl(String(o.conf), [["90", "90%"], ["95", L("95%(既定)", "95% (default)")], ["99", "99%"]], (v) => { o.conf = Number(v); }))),
    group(L("事前分布", "Priors"),
      hint(L("ライブラリ (Bambi) の既定の弱情報事前分布です。幅はデータの尺度から自動で決まり、使われた事前分布は結果に表示されます。", "The default weakly informative priors of the library (Bambi). Their scales are set from the scale of the data, and the priors used are listed in the results.")),
      check(L(`感度分析も行う(${who}の間の SD の事前分布の幅を 0.5 倍と 2 倍にして計算し直す。時間は約 3 倍)`, `Also run a sensitivity analysis (refit with the scale of the prior of the SD among ${who} × 0.5 and × 2; about three times as long)`), o.sensitivity !== false, (v) => { o.sensitivity = v; }))]],
  ["sampler", L("サンプラー", "Sampler"), () => [
    field(L("連鎖ごとの抽出の回数(4 連鎖):", "Draws per chain (4 chains):"), intIn("draws", 80)),
    field("target_accept:", intIn("target_accept", 80)),
    field(L("乱数の種:", "Random seed:"), intIn("seed", 110)),
    hint(L("既定は 4 連鎖 × 2500 回、target_accept 0.99、種 1 です(同じ種なら同じ結果になります)。発散した遷移の数、R-hat、有効サンプルサイズは結果に表示され、基準(発散 0、R-hat < 1.01、ESS > 400)を外れると警告が出ます。計算には 10〜30 秒かかります。",
      "Defaults: 4 chains × 2500 draws, target_accept 0.99, seed 1 (the same seed gives the same results). Divergent transitions, R-hat and effective sample sizes are reported, with a warning when the criteria (no divergences, R-hat < 1.01, ESS > 400) are not met. The calculation takes 10 to 30 seconds."))]]];
}
function paramsThreeway(o) {
  return [["names", L("要因の名前", "Factor Names"), () => [
    field(L("行の要因(要因 1):", "Factor 1 (rows):"), h("input", { type: "text", value: o.f1, oninput: (e) => { o.f1 = e.target.value; } })),
    field(L("列 A,B と C,D の要因(要因 2):", "Factor 2 (A,B vs C,D):"), h("input", { type: "text", value: o.f2, oninput: (e) => { o.f2 = e.target.value; } })),
    field(L("列 A,C と B,D の要因(要因 3):", "Factor 3 (A,C vs B,D):"), h("input", { type: "text", value: o.f3, oninput: (e) => { o.f3 = e.target.value; } })),
    hint(L("グループの表の列 A〜D(ちょうど 4 つ)を使う 2×2×k のデザインです。反復測定のデザインには対応していません。", "The four columns A to D of a Grouped table form a 2 x 2 x k design. Repeated-measures designs are not supported."))]],
  ["mc", L("多重比較", "Multiple Comparisons"), () => [radios(o.compare, [["none", L("多重比較をしない", "No multiple comparison test")], ["all_cells", L("すべてのセルの平均を互いに比べる(Tukey)", "Compare each cell mean with every other cell mean (Tukey)")]], (v) => { o.compare = v; })]],
  ["options", L("オプション", "Options"), () => [field(L("平方和:", "Sums of squares:"), selectEl(String(o.ss_type), [["3", L("タイプ III(既定、二元配置と同じ)", "Type III (default, as two-way ANOVA)")], ["2", L("タイプ II", "Type II")]], (v) => { o.ss_type = Number(v); }))]]];
}
function paramsAuc(o) {
  return one("main", L("曲線下面積", "Area Under Curve"), () => [
    field(L("ベースライン Y =", "Baseline: Y ="), numIn(o.baseline, (v) => { o.baseline = v; })),
    check(L("ベースラインより下のピークも数える", "Also count peaks below the baseline"), !!o.below, (v) => { o.below = v; }),
    field(L("無視するピーク: Y の範囲の何 % より低いもの", "Ignore peaks that are less than this % of the range of Y"), numIn(o.min_height, (v) => { o.min_height = v; }, 60))]);
}
function paramsSmooth(o, redraw) {
  return one("main", L("平滑化・微分・積分", "Smooth, Differentiate or Integrate"), () => [
    group(L("計算", "Calculate"), radios(o.calc, [["none", L("平滑化だけ", "Smooth only")], ["d1", L("1 次の微分", "First derivative")], ["d2", L("2 次の微分", "Second derivative")], ["integral", L("積分", "Integral")]], (v) => { o.calc = v; redraw(); })),
    o.calc === "integral" && field(L("積分の始まりの値:", "Starting value of the integral:"), numIn(o.start, (v) => { o.start = v; })),
    group(L("平滑化 (Savitzky-Golay)", "Smoothing (Savitzky-Golay)"), field(L("両側の何点を使うか(0 = 平滑化しない):", "Number of neighbors on each side (0 = no smoothing):"), numIn(o.neighbors, (v) => { o.neighbors = v; }, 60)),
      field(L("多項式の次数:", "Order of the smoothing polynomial:"), selectEl(String(o.order), [["2", "2"], ["4", "4"], ["6", "6"]], (v) => { o.order = Number(v); }))),
    hint(L("結果のグラフが自動で作られます。", "A graph of the result is created."))]);
}
function paramsSpline(o, redraw) {
  return one("main", L("スプライン / LOWESS", "Fit Spline/LOWESS"), () => [
    radios(o.method, [["lowess", L("LOWESS", "LOWESS")], ["cubic", L("3 次スプライン(点を通る)", "Cubic spline (through the points)")], ["akima", L("Akima スプライン(点を通る)", "Akima spline (through the points)")],
      ["smoothing", L("平滑化スプライン(滑らかさは GCV で自動)", "Smoothing spline (smoothness by GCV)")]], (v) => { o.method = v; redraw(); }),
    o.method === "lowess" && field(L("近くの点の割合(0〜1、大きいほど滑らか):", "Fraction of the points used near each X (0-1; larger = smoother):"), numIn(o.frac, (v) => { o.frac = v; }, 60)),
    hint(L("曲線はこの表のグラフに描かれます。", "The curve is drawn on the graph of this table."))]);
}
function paramsDeming(o) {
  return one("main", L("Deming 回帰", "Deming Regression"), () => [
    field(L("X の誤差の SD / Y の誤差の SD:", "SD of X errors / SD of Y errors:"), numIn(o.ratio, (v) => { o.ratio = v; }, 60)),
    hint(L("1 = X と Y が同じ測り方(同じ誤差)。", "1 = X and Y are measured the same way (same error).")), confSel(o)]);
}
function paramsInterp(o) {
  const models = [["line", L("直線", "Straight line")], ...(S.meta.models || []).map((m) => [m.key, m.label])];
  return one("main", L("標準曲線からの内挿", "Interpolate a Standard Curve"), () => [
    field(L("標準曲線のモデル:", "Standard curve:"), selectEl(o.model, models, (v) => { o.model = v; })),
    hint(L("標準は X と Y の両方がある行、未知の値は X を空けて Y だけを入れた行です。標準の X の範囲内で内挿します。", "Standards are rows with X and Y; unknowns are rows with Y and a blank X. Values are interpolated within the range of the standards."))]);
}
function paramsRowMeans(o) {
  return one("main", L("行の平均", "Row Means/Totals"), () => [
    group(L("範囲", "Scope"), radios(o.scope, [["each", L("データセットごと", "Calculate a total/mean for each data set")], ["whole", L("表全体で 1 つ", "Calculate one total/mean for entire data table")]], (v) => { o.scope = v; })),
    group(L("計算", "Calculate"), radios(o.calc, [["total", L("行の合計", "Row totals")], ["sd", L("行の平均と SD", "Row means with SD")], ["sem", L("行の平均と SEM", "Row means with SEM")], ["cv", L("行の平均と %CV", "Row means with %CV")], ["ci", L("行の平均と信頼区間", "Row means with CI")],
      ["median", L("行の中央値と範囲", "Row medians with range")], ["median_q", L("行の中央値と四分位", "Row medians with quartiles")],
      ["geo_sd", L("行の幾何平均と幾何 SD 因子", "Row geometric means with geometric SD factor")], ["geo_ci", L("行の幾何平均と信頼区間", "Row geometric means with CI")]], (v) => { o.calc = v; })),
    confSel(o), hint(L("幾何平均は 0 以下の値がある行では計算しません。", "Geometric means are not computed for rows with zero or negative values."))]);
}

/** Change the settings of a computed table (from its banner). */
export function derivedParameters(dt) {
  parametersDialog({ entry: dt.derived.entry, tableId: dt.derived.from, options: JSON.parse(JSON.stringify(dt.derived.options)), derivedTableId: dt.id }, false);
}
const Y_FUNCS = [["none", L("なし", "None")], ["k_times", "Y = Y * K"], ["plus_k", "Y = Y + K"], ["minus_k", "Y = Y - K"], ["div_k", "Y = Y / K"], ["square", "Y = Y²"], ["pow_k", "Y = Y^K"],
  ["log10", "Y = log(Y)"], ["neglog10", "Y = -1*log(Y)"], ["ln", "Y = ln(Y)"], ["log2", "Y = log2(Y)"], ["pow10", "Y = 10^Y"], ["exp", "Y = e^Y"], ["pow2", "Y = 2^Y"], ["recip", "Y = 1/Y"], ["sqrt", "Y = sqrt(Y)"],
  ["logit", "Y = logit(Y) = ln(Y/(1-Y))"], ["probit", L("Y = probit(Y)(+5 する。probit(0.5) = 5)", "Y = probit(Y) (+5: probit(0.5) = 5)")], ["probit0", L("Y = probit(Y)(標準正規の分位点、+5 なし)", "Y = probit(Y) (standard normal quantile, no +5)")],
  ["rank", L("Y = 順位(データセット内、最小 = 1)", "Y = rank (within data set; smallest = 1)")], ["zscore", L("Y = z スコア(データセット内)", "Y = z score (within data set)")],
  ["sin", "Y = sin(Y)"], ["cos", "Y = cos(Y)"], ["tan", "Y = tan(Y)"], ["arcsin", "Y = arcsin(Y)"], ["abs", "Y = |Y|"],
  ["x_div_y", "Y = X/Y"], ["y_div_x", "Y = Y/X"], ["y_minus_x", "Y = Y - X"], ["y_plus_x", "Y = Y + X"], ["y_times_x", "Y = Y * X"], ["x_minus_y", "Y = X - Y"],
  ["k_minus_y", "Y = K - Y"], ["k_div_y", "Y = K / Y"], ["round", L("Y = K 桁に丸める", "Y rounded to K digits")]];
const X_FUNCS = [["none", L("なし", "None")], ["k_times", "X = X * K"], ["plus_k", "X = X + K"], ["minus_k", "X = X - K"], ["div_k", "X = X / K"], ["square", "X = X²"], ["pow_k", "X = X^K"],
  ["log10", "X = log(X)"], ["ln", "X = ln(X)"], ["log2", "X = log2(X)"], ["pow10", "X = 10^X"], ["exp", "X = e^X"], ["recip", "X = 1/X"], ["sqrt", "X = sqrt(X)"], ["abs", "X = |X|"]];
function paramsTransform(o, t) {
  return one("main", L("変換", "Transform"), () => [
    t.type === "xy" && group(L("X の変換", "Transform X values"), selectEl(o.x_func, X_FUNCS, (v) => { o.x_func = v; }), field("K =", numIn(o.kx, (v) => { o.kx = v; }, 70))),
    group(L("Y の変換", "Transform Y values"), selectEl(o.y_func, t.type === "xy" ? Y_FUNCS : Y_FUNCS.filter(([k]) => !["x_div_y", "y_div_x", "y_minus_x", "y_plus_x", "y_times_x", "x_minus_y"].includes(k)), (v) => { o.y_func = v; }),
      field("K =", numIn(o.k, (v) => { o.k = v; }, 70))),
    hint(L("反復値は 1 つずつ変換します。計算できない値(0 以下の対数など)は空欄になります。結果は新しいデータ表になり、元の表を変えると更新されます。",
      "Each replicate is transformed. Values that cannot be computed (e.g. the log of zero or a negative number) are left blank. The result is a new data table that updates when this table changes."))]);
}
function paramsTransformX(o) {
  return one("main", L("濃度 (X) の変換", "Transform Concentrations (X)"), () => [
    check(L("X = 0 を次の値に置き換える:", "If X=0, replace with a different value:"), o.replace_zero !== false, (v) => { o.replace_zero = v; }), numIn(o.zero_value, (v) => { o.zero_value = v; }),
    group(L("単位の変更", "Change units"), radios(o.units, [["none", L("変えない", "No change")], ["multiply", L("次の数を掛ける", "Multiply by")], ["divide", L("次の数で割る", "Divide by")]], (v) => { o.units = v; }), numIn(o.factor, (v) => { o.factor = v; })),
    group(L("対数に変換", "Transform to logarithms"), radios(o.log, [["none", L("しない", "No")], ["log10", L("常用対数 (log10)", "Log10")], ["ln", L("自然対数 (ln)", "Natural log (ln)")]], (v) => { o.log = v; }))]);
}
function paramsNormalize(o, t) {
  return one("main", L("正規化", "Normalize"), () => [
    t.nrep > 1 && group(L("副列", "Subcolumns"), radios(o.subcolumns, [["average", L("副列を平均してから正規化する", "Average the subcolumns, and normalize the means")], ["each", L("副列ごとに正規化する", "Normalize each subcolumn separately")]], (v) => { o.subcolumns = v; })),
    group(L("0% とするもの", "How is 0% defined?"), radios(o.zero_is, [["smallest", L("各データセットの最小の値(平均)", "Smallest mean in each data set")], ["first", L("最初の値(最後の値の方が小さければ最後)", "First mean (or last, whichever is smaller)")],
      ["value", h("span", {}, "Y = ", numIn(o.zero, (v) => { o.zero = v; }, 70))]], (v) => { o.zero_is = v; })),
    group(L("100% とするもの", "How is 100% defined?"), radios(o.hundred_is, [["largest", L("各データセットの最大の値(平均)", "Largest mean in each data set")], ["last", L("最後の値(最初の値の方が大きければ最初)", "Last mean (or first, whichever is larger)")],
      ["value", h("span", {}, "Y = ", numIn(o.hundred, (v) => { o.hundred = v; }, 70))], ["sum", L("データセットの値の合計", "The sum of all values in the data set")]], (v) => { o.hundred_is = v; })),
    group(L("結果の表し方", "Present results as"), radios(o.display, [["fraction", L("割合", "Fractions")], ["percent", L("百分率", "Percentages")]], (v) => { o.display = v; }))]);
}
function paramsPrune(o, t) {
  return one("main", L("行の間引き", "Prune Rows"), () => [radios(o.how, [
    ["range", h("span", {}, L("X が範囲外の行を除く", "Exclude all rows where X is too low or too high"), h("div", { class: "sub" }, L("X の範囲: ", "From X = "), numIn(o.from, (v) => { o.from = v; }, 70), L(" 〜 ", " to "), numIn(o.to, (v) => { o.to = v; }, 70))), t.type !== "xy"],
    ["average", h("span", {}, t.type === "xy" ? L("X の順に並べ、K 行ごとに平均する", "First sort rows by X value. Then average every K rows") : L("K 行ごとに平均する", "Average every K rows"), h("div", { class: "sub" }, "K = ", numIn(o.every, (v) => { o.every = v; }, 50)))]], (v) => { o.how = v; })]);
}
function paramsBaseline(o, names, used) {
  return one("main", L("ベースラインの除去と列の演算", "Remove Baseline and Column Math"), () => [
    group(L("ベースラインはどこ?", "Where are the baseline values?"), radios(o.where, [
      ["column", h("span", {}, L("列", "In a column"), h("div", { class: "sub" }, selectEl(o.base_column, used.map((i) => [names[i], `${letter(i)}:${names[i]}`]), (v) => { o.base_column = v; }),
        " ", check(L("ベースラインの副列を平均する", "Average the baseline replicates"), !!o.average_base, (v) => { o.average_base = v; })))],
      ["rows", h("span", {}, L("行(各データセットの)", "In rows (of each data set)"), h("div", { class: "sub" }, selectEl(o.base_rows, [["first", L("最初の", "First")], ["last", L("最後の", "Last")]], (v) => { o.base_rows = v; }), " ", numIn(o.n_rows, (v) => { o.n_rows = v; }, 40), L(" 行の平均", " row(s), averaged")))]], (v) => { o.where = v; })),
    group(L("計算", "Calculate"), radios(o.calc, [["diff", L("差: 値 − ベースライン", "Difference: Value - Baseline")], ["sum", L("和", "Sum")], ["product", L("積", "Product")], ["ratio", L("比: 値 / ベースライン", "Ratio: Value / Baseline")],
      ["percent", L("百分率: 100 × 値 / ベースライン", "Percent: 100*Value/Baseline")], ["fracdiff", L("差の割合: (値 − ベースライン) / ベースライン", "Fractional difference: (Value - Baseline)/Baseline")], ["pctdiff", L("差の百分率: 100 × (値 − ベースライン) / ベースライン", "Percentage difference: 100*(Value - Baseline)/Baseline")]], (v) => { o.calc = v; }))]);
}
function paramsTranspose(o, t) {
  return one("main", L("X と Y の入れ替え", "Transpose X and Y"), () => [
    group(L("作る表", "New table"), radios(o.kind, [["grouped", L("グループの表", "Grouped data table")], ["xy", L("XY 表", "XY data table")]], (v) => { o.kind = v; })),
    group(L("新しいデータセットのタイトル", "Data set titles of the new table"), radios(o.set_titles, [["titles", t.type === "xy" ? L("元の X の値", "The original X values") : L("元の行のタイトル", "The original row titles")], ["numbers", L("行の番号", "Row numbers")]], (v) => { o.set_titles = v; })),
    group(L("XY 表にするときの X", "X values (for an XY table)"), radios(o.x_values, [["numbers", "1, 2, 3 …"], ["titles", L("元の列のタイトル(数のとき)", "The original column titles (if numbers)")]], (v) => { o.x_values = v; })),
    hint(L("副列(反復値)は平均して 1 つの値にします。", "Replicates in subcolumns are averaged into one value."))]);
}

// Analyses whose result is shown as a graph of its own, and analyses that draw a curve on the data's graph.
const RESULT_GRAPH = new Set(["freq", "roc", "ba", "pstack", "smooth", "mlr", "cox"]);
RESULT_GRAPH.add("cuminc"); // the cumulative incidence curves
// analyses whose result holds several graphs (key, name): one graph sheet each
const RESULT_GRAPHS = { hclust: [["dendro", L("樹形図", "Dendrogram")], ["heatmap", L("ヒートマップ", "Heat map")]],
  kmeans: [["elbow", L("エルボー", "Elbow plot")], ["silhouette", L("シルエット", "Silhouette")], ["clustered", L("クラスタ別のデータ", "Clustered data")]], pca: [["scree", L("スクリープロット", "Scree plot")], ["prop", L("寄与率", "Proportion of variance")], ["scores", L("スコア", "PC scores")], ["loadings", L("負荷量", "Loadings")], ["biplot", L("バイプロット", "Biplot")]] };
RESULT_GRAPH.add("power"); // the power curve
const CURVE = new Set(["nonlin", "linreg", "spline", "deming", "interp"]);
RESULT_GRAPH.add("estimation");
function linkGraphs(a) {
  // the robustness plot of a Bayes factor: its own graph sheet, made when asked for and removed when no longer asked for
  const robust = (g) => g.fromResult && g.analysisId === a.id && g.resultKey === "bf_robust";
  const noBf = (a.entry === "ttests" || a.entry === "ttests_mv") ? !["equal", "paired", "ratio", "lognormal"].includes(ttestKey(a.options)) // tests without a Bayes factor
    : a.entry === "onesample" ? a.options.test === "wilcoxon"
      : a.options.method !== "pearson" || (a.options.bf_method || "ly") !== "ly" || ((tableOf(a.tableId) || {}).type !== "xy" && (a.options.pairs || "matrix") === "matrix");
  if (["ttests", "ttests_mv", "onesample", "corr"].includes(a.entry) && a.options.bayes && a.options.bf_robust && !noBf) {
    const name = L("Bayes 因子の頑健性", "Bayes factor robustness");
    if (!S.project.graphs.some(robust)) S.project.graphs.push({ id: uid("g"), name: `${shortName(a)}: ${name}`, suffix: name, tableId: a.tableId, analysisId: a.id, fromResult: true, resultKey: "bf_robust", spec: { palette: "okabe" }, typeChosen: true });
  } else if (S.project.graphs.some(robust)) S.project.graphs = S.project.graphs.filter((g) => !robust(g));
  const has = S.project.graphs.some((g) => g.fromResult && g.analysisId === a.id && g.resultKey !== "bf_robust");
  if (a.entry === "multt") { // the volcano plot, when asked for
    if (a.options.volcano && !has) S.project.graphs.push({ id: uid("g"), name: shortName(a), tableId: a.tableId, analysisId: a.id, fromResult: true, spec: {}, typeChosen: true });
    return;
  }
  if (REGMETA.linkGraphs(a, has)) return;
  if (a.entry === "ttests") { // the estimation plot, when asked for
    if (a.options.estimation && !has) S.project.graphs.push({ id: uid("g"), name: shortName(a), tableId: a.tableId, analysisId: a.id, fromResult: true, spec: { palette: "okabe" }, typeChosen: true });
    return;
  }
  if (a.entry === "nonlin" || a.entry === "nonlin_mv") { // residual graphs, as chosen
    for (const [key, name] of RESID_GRAPHS) {
      if ((a.options.resid || []).includes(key) && !S.project.graphs.some((g) => g.fromResult && g.analysisId === a.id && g.resultKey === key)) {
        S.project.graphs.push({ id: uid("g"), name: `${shortName(a)}: ${name}`, suffix: name, tableId: a.tableId, analysisId: a.id, fromResult: true, resultKey: key, spec: { palette: "okabe" }, typeChosen: true });
      }
    }
    if (a.entry === "nonlin") { const g = S.project.graphs.find((x) => x.tableId === a.tableId && !x.fromResult && !x.analysisId); if (g) g.analysisId = a.id; }
    return;
  }
  if (a.entry === "corr") { // heat map of a correlation matrix
    const t = tableOf(a.tableId);
    if (t && t.type !== "xy" && (a.options.pairs || "matrix") === "matrix" && !has) S.project.graphs.push({ id: uid("g"), name: shortName(a), tableId: a.tableId, analysisId: a.id, fromResult: true, spec: { palette: "okabe" }, typeChosen: true });
    return;
  }
  if (has) return;
  if (RESULT_GRAPHS[a.entry]) {
    for (const [key, name] of RESULT_GRAPHS[a.entry]) S.project.graphs.push({ id: uid("g"), name: `${shortName(a)}: ${name}`, suffix: name, tableId: a.tableId, analysisId: a.id, fromResult: true, resultKey: key, spec: { palette: "okabe" }, typeChosen: true });
  } else if (RESULT_GRAPH.has(a.entry)) {
    S.project.graphs.push({ id: uid("g"), name: shortName(a), tableId: a.tableId, analysisId: a.id, fromResult: true, spec: { palette: "okabe" }, typeChosen: true });
  } else if (CURVE.has(a.entry)) {
    const g = S.project.graphs.find((x) => x.tableId === a.tableId && !x.fromResult && !x.analysisId);
    if (g) g.analysisId = a.id;
  }
}

export function parametersDialog(a, isNew) {
  const t = tableOf(a.tableId);
  const o = JSON.parse(JSON.stringify(a.options));
  // new mixed-model analyses use Kenward-Roger; saved analyses without a recorded method keep Satterthwaite
  if (isNew && o.ddf === undefined) o.ddf = hasR("kr") ? "kr" : "satterthwaite";
  const used = a.datasets && a.datasets.length ? a.datasets : (t ? usedDatasets(t) : []);
  const names = t ? groupNames(t) : [];
  const two = [names[used[0]] ?? "A", names[used[1]] ?? "B"];
  const holder = h("div");
  let active = null;
  const redraw = () => {
    const ext = REGMETA.params(a.entry, o, redraw, names, used, t, { pick, confSel, catGroup, hint });
    if (ext) { if (!ext.some(([k]) => k === active)) active = ext[0][0]; put(holder, tabs(ext.map(([k, label]) => [k, label]), active, (k) => h("div", { class: "params" }, ext.find(([key]) => key === k)[2]()), (k) => { active = k; })); return; }
    const list = { ttests: () => paramsTtests(o, redraw, two), oneway: () => paramsOneway(o, redraw, names, used), twoway: () => paramsTwoway(o, redraw, names, used, t),
      descriptive: () => paramsDescriptive(o), normality: () => paramsNormality(o), nonlin: () => paramsNonlin(o, redraw),
      multt: () => paramsMultT(o, redraw), beta: () => paramsBeta(o, redraw, names, used),
      chisq: () => paramsChisq(o, redraw, t), fraction: () => paramsFraction(o, redraw), survival: () => paramsSurvival(o, names, used),
      gof: () => paramsGof(o, redraw, t, names, used),
      cuminc: () => paramsCuminc(o),
      onesample: () => paramsOneSample(o, redraw), freq: () => paramsFreq(o), roc: () => paramsRoc(o, names, used), ba: () => paramsBa(o, names, used),
      outliers: () => paramsOutliers(o), pstack: () => paramsPstack(o, redraw, names, used), corr: () => paramsCorr(o, redraw, names, used, t),
      mlr: () => paramsMlr(o, redraw, names, used, false), logistic: () => paramsMlr(o, redraw, names, used, true), poisson: () => paramsMlr(o, redraw, names, used, "poisson"), cox: () => paramsCox(o, redraw, names, used), pca: () => paramsPca(o, redraw, names, used), hclust: () => paramsHclust(o, redraw, names, used), multifactor: () => paramsMultifactor(o, redraw, names, used), ttests_mv: () => paramsFromMv(o, redraw, names, used, "ttests_mv"),
      survival_mv: () => paramsFromMv(o, redraw, names, used, "survival_mv"), nonlin_mv: () => paramsFromMv(o, redraw, names, used, "nonlin_mv"), kmeans: () => paramsKmeans(o, redraw, names, used),
      nestedt: () => paramsNested(o, redraw, names, used, false), nested1: () => paramsNested(o, redraw, names, used, true), threeway: () => paramsThreeway(o),
      auc: () => paramsAuc(o), smooth: () => paramsSmooth(o, redraw), spline: () => paramsSpline(o, redraw), deming: () => paramsDeming(o), interp: () => paramsInterp(o),
      rowmeans: () => paramsRowMeans(o),
      tost: () => paramsTost(o, redraw, two), estimation: () => paramsEstimation(o, names, used),
      bayesnested: () => paramsBayesMixed(o, redraw, names, used, true), bayesrm: () => paramsBayesMixed(o, redraw, names, used, false),
      d_transform: () => paramsTransform(o, t), d_transformx: () => paramsTransformX(o), d_normalize: () => paramsNormalize(o, t), d_prune: () => paramsPrune(o, t),
      d_baseline: () => paramsBaseline(o, names, used), d_transpose: () => paramsTranspose(o, t), d_fraction: () => paramsFractionTable(o, t),
      icc: () => AG.paramsOf("icc", o, redraw), kappa: () => AG.paramsOf("kappa", o, redraw), fleiss: () => AG.paramsOf("fleiss", o, redraw), power: () => AG.paramsOf("power", o, redraw),
      linreg: () => [["main", L("線形回帰", "Linear regression"), () => [hint(L("各データセットに直線をあてはめます。反復値は 1 点ずつ個別の点として扱います。設定する項目はありません。", "A straight line is fitted to each data set; each replicate is treated as an individual point. There is nothing to set."))]]] }[a.entry]();
    if (!list.some(([k]) => k === active)) active = list[0][0];
    put(holder, tabs(list.map(([k, label]) => [k, label]), active, (k) => h("div", { class: "params" }, list.find(([key]) => key === k)[2]()), (k) => { active = k; }));
  };
  redraw();
  dialog({
    title: L(`パラメータ: ${ENTRY_LABEL[a.entry]}`, `Parameters: ${ENTRY_LABEL[a.entry]}`), width: 640, body: holder,
    buttons: [{ label: L("キャンセル", "Cancel") }, { label: "OK", primary: true, onclick: () => {
      if (DERIVE_KIND[a.entry]) { // a computed data table, not an analysis
        if (a.derivedTableId) {
          const dt = tableOf(a.derivedTableId);
          dt.derived.options = o;
          refreshDerived(dt, true).then(() => { touch(); select("table", dt.id); S.render(); });
        } else makeDerived(t, a.entry, o);
        return;
      }
      a.options = o;
      a.key = null;
      if (isNew) { a.id = uid("a"); S.project.analyses.push(a); }
      linkGraphs(a);
      touch();
      select("analysis", a.id);
    } }],
  });
}

// ---------------------------------------------------------------- results sheets
function fmt(v, pLike) {
  if (v === null || v === undefined) return "";
  if (typeof v !== "number") return String(v);
  if (pLike) return v < 0.0001 ? "<0.0001" : v > 0.9999 ? ">0.9999" : v.toFixed(4);
  if (Number.isInteger(v) && Math.abs(v) < 1e9) return String(v);
  const abs = Math.abs(v);
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e6)) return v.toExponential(3);
  return String(Number(v.toPrecision(4)));
}
const P_RE = /P 値|P value|q 値|q value/i;
function resultTable(s) {
  const pCols = s.columns.map((c) => P_RE.test(c));
  return h("table", { class: "res" },
    h("thead", {}, h("tr", {}, ...s.columns.map((c) => h("th", {}, c)))),
    h("tbody", {}, ...s.rows.map((row) => h("tr", {}, ...row.map((v, i) =>
      h("td", { class: typeof v === "string" && i > 0 ? "txt" : null }, fmt(v, pCols[i] || (i > 0 && P_RE.test(String(row[0]))))))))));
}
function resultTsv(res) {
  const out = [res.title];
  for (const s of res.sections) {
    out.push("", s.title, s.columns.join("\t"));
    for (const row of s.rows) out.push(row.map((v) => (v === null || v === undefined ? "" : v)).join("\t"));
  }
  return out.join("\n");
}
const activeTab = {}; // analysis id -> tab shown
export function renderResults(main, a) {
  const t = tableOf(a.tableId);
  const body = h("div", { class: "res-body" }, h("div", { class: "hint" }, L("計算中…", "Computing...")));
  const corner = h("button", { class: "res-corner", title: L("解析パラメータを変更する", "Change analysis parameters"), onclick: () => parametersDialog(a) }, shortName(a));
  const head = h("div", { class: "res-head" }, corner);
  put(main, h("div", { class: "sheet-results" }, head, body));
  runAnalysis(a).then(() => {
    if (!S.sel || S.sel.id !== a.id) return;
    if (a.error) return put(body, h("div", { class: "error" }, a.error));
    const r = a.result;
    const first = a.entry === "multt" ? L("t 検定", "t tests") : a.entry === "oneway" || a.entry === "twoway" ? L("分散分析の結果", "ANOVA results") : a.entry === "nonlin" ? L("結果の表", "Table of results") : L("表形式の結果", "Tabular results");
    const names = [];
    r.sections.forEach((s) => { const n = s.tab || first; if (!names.includes(n)) names.push(n); });
    if (!names.includes(activeTab[a.id])) activeTab[a.id] = names[0];
    const draw = () => {
      put(head, corner,
        names.length > 1 && h("div", { class: "tabstrip res-tabs" }, ...names.map((n) => h("button", { class: n === activeTab[a.id] ? "on" : null, onclick: () => { activeTab[a.id] = n; draw(); } }, n))),
        h("span", { class: "spacer" }),
        t && h("span", { class: "hint" }, L(`データ: ${t.name}`, `Data: ${t.name}`)),
        h("button", { class: "small", title: L("この結果から、論文の「統計解析」の文章の下書きを作る", "Draft a \"Statistical analysis\" paragraph for a paper from this result"), onclick: () => AG.methodsDialog(a, runAnalysis) }, L("統計解析の文章", "Methods paragraph")),
        h("button", { id: "copyResults", class: "small", onclick: async (e) => { await navigator.clipboard.writeText(resultTsv(r)); const b = e.currentTarget; b.textContent = L("コピーしました", "Copied"); setTimeout(() => { b.textContent = L("結果をコピー", "Copy results"); }, 1500); } }, L("結果をコピー", "Copy results")));
      put(body,
        h("h3", { class: "res-title" }, r.title),
        ...r.sections.filter((s) => (s.tab || first) === activeTab[a.id]).flatMap((s) => [h("h4", {}, s.title), resultTable(s)]),
        (r.notes || []).length ? h("ul", { class: "notes" }, ...r.notes.map((n) => h("li", {}, n))) : null,
        h("details", { class: "how" }, h("summary", {}, L("計算に使った関数と手法の原著", "Functions used and original papers")),
          h("ul", { class: "methods" }, ...(r.methods || []).map((m) => h("li", {}, m))),
          (r.references || []).length ? h("ul", {}, ...r.references.map((m) => h("li", {}, m))) : null));
    };
    draw();
  });
}
