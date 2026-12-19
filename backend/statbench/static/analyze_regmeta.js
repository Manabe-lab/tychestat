// Robust, negative binomial and ordinal logistic regression, partial correlation and meta-analysis:
// their entries in the "Analyze Data" list, default options, requests to the server and parameter dialogs.
// analyze.js calls these hooks; `ui` holds the dialog helpers of analyze.js (pick, confSel, catGroup, hint).
import { L } from "./i18n.js";
import { h, S, uid, tableOf, usedDatasets, letter, isNum, isExcluded, field, selectEl, radios, check, group } from "./core.js";

const LABEL = {
  robust: () => L("ロバスト回帰(外れ値に強い回帰)", "Robust regression (resistant to outliers)"),
  negbin: () => L("負の二項回帰(ばらつきの大きい数)", "Negative binomial regression (overdispersed counts)"),
  ordinal: () => L("順序ロジスティック回帰(比例オッズ)", "Ordinal logistic regression (proportional odds)"),
  pcorr: () => L("偏相関", "Partial correlation"),
  meta: () => L("メタ解析(フォレストプロット)", "Meta-analysis (forest plot)"),
};
const SHORT = {
  robust: () => L("ロバスト回帰", "Robust regression"), negbin: () => L("負の二項回帰", "Negative binomial regression"),
  ordinal: () => L("順序ロジスティック回帰", "Ordinal regression"), pcorr: () => L("偏相関", "Partial correlation"), meta: () => L("メタ解析", "Meta-analysis"),
};
const ENTRIES = Object.keys(LABEL);
const META_ROLES = { se: ["effect", "se"], var: ["effect", "se"], smd: ["m1", "sd1", "n1", "m2", "sd2", "n2"], prop: ["e1", "t1", "e2", "t2"] };

const cellOf = (t, i, j) => { const c = (t.values[i] || [])[j] || []; const v = c[0]; return v == null || String(v).trim() === "" || isExcluded(v) ? null : String(v).trim(); };
const isTextColumn = (t, j) => t.values.some((_, i) => { const v = cellOf(t, i, j); return v !== null && !isNum(v); });
/** The levels of a response column as the server names them, in the default order (numbers ascending, text sorted). */
function levelsOf(t, j) {
  const text = isTextColumn(t, j);
  const seen = [];
  t.values.forEach((_, i) => { const v = cellOf(t, i, j); if (v !== null) { const s = text ? v : String(Number(v.replace(/,/g, ""))); if (!seen.includes(s)) seen.push(s); } });
  return text ? seen.sort() : seen.sort((a, b) => Number(a) - Number(b));
}
const orderedLevels = (t, o) => { const all = levelsOf(t, Number(o.y)); const given = (o.levels || []).filter((v) => all.includes(v)); return [...given, ...all.filter((v) => !given.includes(v))]; };

export const REGMETA = {
  /** Entries added to the list of analyses, by the kind of table. */
  catalog(type) {
    if (type === "xy") return [["robust", LABEL.robust()]];
    if (type === "multiple") return ENTRIES.map((k) => [k, LABEL[k]()]);
    return [];
  },
  defaults(entry, t) {
    if (!ENTRIES.includes(entry)) return null;
    const u = usedDatasets(t);
    if (entry === "robust") return { y: u[0] ?? 0, x: [], norm: "huber", conf: 95 };
    if (entry === "negbin") return { y: u[0] ?? 0, x: [], conf: 95 };
    if (entry === "ordinal") return { y: u[0] ?? 0, x: [], link: "logit", levels: null, conf: 95 };
    if (entry === "pcorr") return { mode: "pair", method: "pearson", a: u[0] ?? 0, b: u[1] ?? 1, covar: [], vars: [], conf: 95 };
    // meta-analysis: the first text column names the studies; the numeric columns fill the roles in their order
    const text = u.filter((j) => isTextColumn(t, j)), num = u.filter((j) => !isTextColumn(t, j));
    const cols = {};
    for (const roles of Object.values(META_ROLES)) roles.forEach((r, k) => { cols[r] = num[k] ?? num[0] ?? 0; });
    return { input: "se", label: text.length ? text[0] : null, cols, statistic: "rr", method_re: "dl", conf: 95 };
  },
  shortName(a) { return SHORT[a.entry] ? SHORT[a.entry]() : null; },
  /** The request for the server, or null when the entry is not one of these analyses. */
  resolve(a, t, sets, names, used, conf) {
    if (!ENTRIES.includes(a.entry)) return null;
    const o = a.options;
    const nm = (i, k) => names[used.includes(Number(i)) ? Number(i) : used[k] ?? used[0]];
    if (a.entry === "robust" && t.type === "xy") return { kind: "robust_regression", datasets: sets, options: { norm: o.norm || "huber", conf } };
    if (a.entry === "robust" || a.entry === "negbin" || a.entry === "ordinal") {
      const y = nm(o.y, 0);
      const xs = (o.x || []).filter((i) => sets.includes(Number(i)) && names[i] !== y).map((i) => names[i]);
      const cat = (o.categorical_idx || []).filter((i) => sets.includes(Number(i))).map((i) => names[i]);
      const transforms = Object.fromEntries(Object.entries(o.transforms_idx || {}).filter(([i]) => sets.includes(Number(i))).map(([i, v]) => [names[i], v]));
      const extra = a.entry === "ordinal" ? { levels: orderedLevels(t, o), link: o.link || "logit" } : a.entry === "robust" ? { norm: o.norm || "huber" } : {};
      return { kind: { robust: "robust_regression", negbin: "negbin_regression", ordinal: "ordinal_regression" }[a.entry], datasets: sets,
        options: { conf, y, x: xs.length ? xs : null, categorical: cat, transforms, ref_rule: o.ref_rule || "first", ...extra } };
    }
    if (a.entry === "pcorr") {
      const x = nm(o.a, 0), y = nm(o.b, 1);
      if (o.mode !== "matrix" && x === y) throw new Error(L("偏相関を求める 2 つの変数には、別の列を選んでください。", "Choose two different variables for the partial correlation."));
      const covar = (o.covar || []).filter((i) => sets.includes(Number(i)) && names[i] !== x && names[i] !== y).map((i) => names[i]);
      const vars = (o.vars || []).filter((i) => sets.includes(Number(i))).map((i) => names[i]);
      return { kind: "partial_correlation", datasets: sets, options: { mode: o.mode || "pair", method: o.method || "pearson", conf, x, y, covar: covar.length ? covar : null, vars: vars.length ? vars : null } };
    }
    const input = META_ROLES[o.input] ? o.input : "se";
    const roles = Object.fromEntries(META_ROLES[input].map((r, k) => [r, nm((o.cols || {})[r], k)]));
    const label = o.label == null || !sets.includes(Number(o.label)) ? null : names[Number(o.label)];
    return { kind: "meta_analysis", datasets: sets, options: { input, ...roles, label, statistic: o.statistic || "rr", method_re: o.method_re || "dl", conf } };
  },
  /** Graph sheets of a result. Returns true when the entry is one of these analyses. */
  linkGraphs(a, has) {
    if (!ENTRIES.includes(a.entry)) return false;
    const t = tableOf(a.tableId);
    if (a.entry === "robust" && t && t.type === "xy") { // the fitted line goes on the graph of the data
      const g = S.project.graphs.find((x) => x.tableId === a.tableId && !x.fromResult && !x.analysisId);
      if (g) g.analysisId = a.id;
      return true;
    }
    const wants = a.entry === "robust" || a.entry === "meta" || (a.entry === "pcorr" && a.options.mode === "matrix");
    if (wants && !has) S.project.graphs.push({ id: uid("g"), name: SHORT[a.entry](), tableId: a.tableId, analysisId: a.id, fromResult: true, spec: { palette: "okabe" }, typeChosen: true });
    return true;
  },
  /** The tabs of the parameters dialog: [[key, label, build]], or null. */
  params(entry, o, redraw, names, used, t, ui) {
    if (!ENTRIES.includes(entry)) return null;
    const { pick, confSel, catGroup, hint } = ui;
    const name = (i) => `${letter(i)}:${names[i]}`;
    const checks = (key, list) => { const cur = new Set(o[key] || []); return h("div", { class: "sets" }, ...list.map((i) => check(name(i), cur.has(i), (v) => { if (v) cur.add(i); else cur.delete(i); o[key] = [...cur]; }))); };
    const norm = () => group(L("重み関数(外れた点の影響の小さくし方)", "Weight function (how outlying points are down-weighted)"), radios(o.norm || "huber", [
      ["huber", L("Huber の T(既定。外れた点の重みを少しずつ小さくする)", "Huber's T (default; outlying points get gradually smaller weights)")],
      ["tukey", L("Tukey の biweight(大きく外れた点は重み 0 = 無視する)", "Tukey's biweight (points far from the fit get weight 0 = ignored)")]], (v) => { o.norm = v; }));
    const asymptotic = () => hint(L("標準誤差・信頼区間・P 値は漸近的な近似で、例数が少ないと楽観的になります。", "The standard errors, CIs and P values are asymptotic approximations and are optimistic with few points."));
    const transforms = (skip) => group(L("変数の変換", "Transform variables"), ...used.filter((i) => !skip.includes(i)).map((i) => field(name(i),
      selectEl((o.transforms_idx || {})[i] || "", [["", L("そのまま", "None")], ["log10", "log10"], ["ln", "ln"]], (v) => { o.transforms_idx = { ...(o.transforms_idx || {}) }; if (v) o.transforms_idx[i] = v; else delete o.transforms_idx[i]; }))));
    const xGroup = () => group(L("独立変数 (X)(何も選ばなければ残りすべて)", "Independent variables (X) (none checked = all the others)"), checks("x", used.filter((i) => i !== Number(o.y))));
    const yField = () => field(L("従属変数 (Y):", "Dependent variable (Y):"), pick(o.y, names, used, (v) => { o.y = v; o.levels = null; redraw(); }));
    if (entry === "robust" && t.type === "xy") {
      return [["main", SHORT.robust(), () => [hint(L("各データセットに、外れ値に強い方法で直線をあてはめます。反復値は 1 点ずつ個別の点として扱います。", "A straight line is fitted to each data set by a method that resists outliers; each replicate is treated as an individual point.")),
        norm(), confSel(o), asymptotic()]]];
    }
    if (entry === "robust") return [["main", SHORT.robust(), () => [yField(), xGroup(), norm(), catGroup(o, names, used, [Number(o.y)]), transforms([]), confSel(o), asymptotic()]]];
    if (entry === "negbin") {
      return [["main", SHORT.negbin(), () => [yField(), xGroup(),
        hint(L("Y は数え上げた数(0 以上の整数)にします。Poisson 回帰でばらつきが大きすぎる(過分散)ときに使います。", "Y must hold counts (whole numbers, 0 or more). Use it when the counts vary more than a Poisson regression allows (overdispersion).")),
        catGroup(o, names, used, [Number(o.y)]), transforms([Number(o.y)]), confSel(o)]]];
    }
    if (entry === "ordinal") {
      const lv = orderedLevels(t, o);
      const move = (k, d) => { const next = [...lv]; [next[k], next[k + d]] = [next[k + d], next[k]]; o.levels = next; redraw(); };
      return [["main", SHORT.ordinal(), () => [yField(),
        group(L("Y の水準の順(上が低い、下が高い)", "Order of the levels of Y (lowest at the top)"),
          lv.length > 12 ? hint(L(`Y に ${lv.length} 個の異なる値があります。順序ロジスティック回帰は、段階の数が少ない Y に使います。`, `Y has ${lv.length} different values. Ordinal regression is meant for a Y with few ordered levels.`))
            : h("table", { class: "levels" }, ...lv.map((v, k) => h("tr", {}, h("td", {}, `${k + 1}.`), h("td", {}, v),
              h("td", {}, h("button", { class: "small", disabled: k === 0, title: L("上へ", "Move up"), onclick: () => move(k, -1) }, "▲"),
                h("button", { class: "small", disabled: k === lv.length - 1, title: L("下へ", "Move down"), onclick: () => move(k, 1) }, "▼"))))),
          hint(L("既定の順は、数値なら小さい順、文字ならコード順(アルファベット順)です。▲▼ で並べ替えます。", "By default numbers are in increasing order and text is sorted alphabetically. Reorder with ▲▼."))),
        xGroup(),
        group(L("リンク関数", "Link function"), radios(o.link || "logit", [["logit", L("ロジット(既定。係数はオッズ比になる)", "Logit (default; the coefficients give odds ratios)")], ["probit", L("プロビット", "Probit")]], (v) => { o.link = v; })),
        catGroup(o, names, used, [Number(o.y)]), transforms([Number(o.y)]), confSel(o),
        hint(L("比例オッズの仮定(どの境目でも係数が同じ)は検定しません。", "The proportional-odds assumption (the same coefficients at every cut point) is not tested."))]]];
    }
    if (entry === "pcorr") {
      return [["main", SHORT.pcorr(), () => [
        group(L("何を計算する?", "What to compute?"), radios(o.mode || "pair", [
          ["pair", h("span", {}, L("2 つの変数の偏相関(選んだ共変量で調整)", "The partial correlation of two variables, controlling for chosen covariates"),
            h("div", { class: "sub" }, pick(o.a, names, used, (v) => { o.a = v; redraw(); }), " vs. ", pick(o.b, names, used, (v) => { o.b = v; redraw(); })))],
          ["matrix", L("偏相関行列(各組を、ほかのすべての変数で調整)", "A matrix of partial correlations (each pair controlled for all the other variables)")]], (v) => { o.mode = v; redraw(); })),
        (o.mode || "pair") === "pair"
          ? group(L("共変量 = 影響を取り除く変数(何も選ばなければ残りの数値の変数すべて)", "Covariates = variables to control for (none checked = all the other numeric variables)"), checks("covar", used.filter((i) => i !== Number(o.a) && i !== Number(o.b))))
          : group(L("行列に入れる変数(何も選ばなければ数値の変数すべて)", "Variables in the matrix (none checked = all numeric variables)"), checks("vars", used)),
        group(L("ガウス分布を仮定する?", "Assume data are sampled from a Gaussian distribution?"), radios(o.method || "pearson", [["pearson", L("はい。Pearson の偏相関", "Yes. Pearson partial correlation.")],
          ["spearman", L("いいえ。Spearman の偏相関(順位で計算)", "No. Spearman partial correlation (computed on ranks).")]], (v) => { o.method = v; })),
        (o.mode || "pair") === "pair" && confSel(o),
        hint(L("文字の列(カテゴリ変数)は使えません。", "Text (categorical) columns cannot be used."))]]];
    }
    // meta-analysis
    o.cols = o.cols || {};
    const col = (role, label) => field(label, pick(o.cols[role], names, used, (v) => { o.cols[role] = v; }));
    const input = META_ROLES[o.input] ? o.input : "se";
    return [["main", SHORT.meta(), () => [
      hint(L("1 行 = 1 つの研究(または独立した実験)にします。", "One row per study (or independent experiment).")),
      group(L("各研究のデータ", "The data of each study"), radios(input, [
        ["se", L("効果量とその標準誤差", "An effect and its standard error")], ["var", L("効果量とその分散", "An effect and its variance")],
        ["smd", L("2 群の平均・SD・n → 標準化した平均の差(Hedges の g)", "Mean, SD and n of two groups → standardized mean difference (Hedges' g)")],
        ["prop", L("2 群のイベント数と総数 → リスク比 / オッズ比 / リスク差", "Events and totals of two groups → risk ratio / odds ratio / risk difference")]], (v) => { o.input = v; redraw(); })),
      input === "se" && group(L("列", "Columns"), col("effect", L("効果量(比なら対数にした値):", "Effect (for ratios: their logarithm):")), col("se", L("標準誤差:", "Standard error:"))),
      input === "var" && group(L("列", "Columns"), col("effect", L("効果量(比なら対数にした値):", "Effect (for ratios: their logarithm):")), col("se", L("分散(標準誤差の 2 乗):", "Variance (the squared standard error):"))),
      input === "smd" && group(L("列(効果量 = 群 1 − 群 2)", "Columns (effect = group 1 − group 2)"), col("m1", L("群 1(処置)の平均:", "Group 1 (treatment): mean:")), col("sd1", L("群 1 の SD:", "Group 1: SD:")), col("n1", L("群 1 の n:", "Group 1: n:")),
        col("m2", L("群 2(対照)の平均:", "Group 2 (control): mean:")), col("sd2", L("群 2 の SD:", "Group 2: SD:")), col("n2", L("群 2 の n:", "Group 2: n:"))),
      input === "prop" && group(L("列(群 1 を群 2 と比べる)", "Columns (group 1 compared with group 2)"), col("e1", L("群 1(処置)のイベント数:", "Group 1 (treatment): events:")), col("t1", L("群 1 の総数:", "Group 1: total:")),
        col("e2", L("群 2(対照)のイベント数:", "Group 2 (control): events:")), col("t2", L("群 2 の総数:", "Group 2: total:")),
        field(L("効果量:", "Effect measure:"), selectEl(o.statistic || "rr", [["rr", L("リスク比(対数で統合)", "Risk ratio (pooled as logs)")], ["or", L("オッズ比(対数で統合)", "Odds ratio (pooled as logs)")], ["diff", L("リスク差", "Risk difference")]], (v) => { o.statistic = v; }))),
      field(L("研究の名前の列:", "Column with the study names:"), selectEl(o.label == null ? "" : String(o.label), [["", L("なし(研究 1、研究 2 …)", "None (Study 1, Study 2 ...)")], ...used.map((i) => [String(i), name(i)])], (v) => { o.label = v === "" ? null : Number(v); })),
      group(L("変量効果モデルの研究間分散 (τ²) の推定法", "Estimator of the between-study variance (tau²) of the random-effects model"), radios(o.method_re || "dl", [
        ["dl", L("DerSimonian-Laird(既定)", "DerSimonian-Laird (default)")], ["pm", L("Paule-Mandel(反復法)", "Paule-Mandel (iterative)")]], (v) => { o.method_re = v; })),
      confSel(o),
      hint(L("固定効果と変量効果の両方の結果と、フォレストプロットを出します。", "Both the fixed-effect and the random-effects results are reported, with a forest plot."))]]];
  },
};
