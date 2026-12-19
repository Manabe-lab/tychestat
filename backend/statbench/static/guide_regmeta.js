// Analysis guide cards for robust, negative binomial and ordinal regression, partial correlation and meta-analysis
// (guide.js adds them to its cards), with the small example tables they open.
import { L } from "./i18n.js";

const rows = (name, groups, data) => ({ name, groups, values: data.map((r) => r.map((v) => [v])) });
const EX = {
  robust: () => rows(L("外れ値のある直線関係", "A linear relationship with outliers"), [L("反応", "Response"), L("用量", "Dose")],
    [[2.1, 1], [3.9, 2], [6.2, 3], [7.8, 4], [10.1, 5], [12.2, 6], [13.8, 7], [30.5, 8], [18.1, 9], [19.9, 10], [22.3, 11], [9.0, 12], [26.1, 13], [27.8, 14]]),
  negbin: () => rows(L("コロニー数と処置", "Colony counts by treatment"), [L("コロニー数", "Colonies"), L("処置", "Treatment"), L("濃度", "Dose")],
    [[2, "ctrl", 0], [0, "ctrl", 0], [5, "ctrl", 1], [1, "ctrl", 1], [9, "ctrl", 2], [3, "ctrl", 2], [14, "ctrl", 3], [2, "ctrl", 3], [4, "ctrl", 4], [22, "ctrl", 4],
      [6, "drug", 0], [1, "drug", 0], [12, "drug", 1], [3, "drug", 1], [25, "drug", 2], [7, "drug", 2], [41, "drug", 3], [9, "drug", 3], [18, "drug", 4], [66, "drug", 4]]),
  ordinal: () => rows(L("組織スコアと処置", "Histology score by treatment"), [L("スコア", "Score"), L("処置", "Treatment"), L("週齢", "Age (weeks)")],
    [[0, "ctrl", 8], [1, "ctrl", 9], [0, "ctrl", 10], [1, "ctrl", 12], [2, "ctrl", 14], [1, "ctrl", 15], [0, "ctrl", 9], [2, "ctrl", 16], [1, "ctrl", 11], [3, "ctrl", 18], [1, "ctrl", 13], [2, "ctrl", 17],
      [1, "drug", 8], [2, "drug", 9], [1, "drug", 10], [3, "drug", 12], [2, "drug", 14], [3, "drug", 15], [0, "drug", 9], [3, "drug", 16], [2, "drug", 11], [3, "drug", 18], [2, "drug", 13], [1, "drug", 17]]),
  pcorr: () => rows(L("3 つの量の関係", "Three related measurements"), [L("マーカー A", "Marker A"), L("マーカー B", "Marker B"), L("年齢", "Age")],
    [[4.1, 10.2, 31], [5.0, 11.9, 38], [5.2, 11.1, 42], [6.3, 13.4, 47], [6.1, 14.0, 51], [7.4, 14.2, 55], [7.0, 15.9, 60], [8.2, 16.1, 63], [8.9, 17.8, 68], [9.1, 17.0, 72], [5.6, 12.8, 44], [7.9, 15.0, 58]]),
  // BCG vaccine trials (Colditz et al. 1994, JAMA 271:698-702): tuberculosis cases and totals, vaccinated and control
  meta: () => rows(L("BCG ワクチン試験(Colditz ら 1994)", "BCG vaccine trials (Colditz et al. 1994)"),
    [L("試験", "Trial"), L("接種群: 発症", "Vaccinated: cases"), L("接種群: 総数", "Vaccinated: total"), L("対照群: 発症", "Control: cases"), L("対照群: 総数", "Control: total")],
    [["Aronson 1948", 4, 123, 11, 139], ["Ferguson & Simes 1949", 6, 306, 29, 303], ["Rosenthal 1960", 3, 231, 11, 220], ["Hart & Sutherland 1977", 62, 13598, 248, 12867],
      ["Frimodt-Moller 1973", 33, 5069, 47, 5808], ["Stein & Aronson 1953", 180, 1541, 372, 1451], ["Vandiviere 1973", 8, 2545, 10, 629], ["TPT Madras 1980", 505, 88391, 499, 88391],
      ["Coetzee & Berjak 1968", 29, 7499, 45, 7277], ["Rosenthal 1961", 17, 1716, 65, 1665], ["Comstock 1974", 186, 50634, 141, 27338], ["Comstock & Webster 1969", 5, 2498, 3, 2341], ["Comstock 1976", 27, 16913, 29, 17854]]),
};

/** Extra thumbnail figures; `svg` and the axis origin come from guide.js. */
export const FIG_REGMETA = (svg, Y0) => ({
  forest: () => svg(`<line class="ax" stroke-dasharray="3 3" x1="92" y1="8" x2="92" y2="${Y0}"/>`
    + [[40, 86, 14, 5], [58, 110, 28, 7], [34, 70, 42, 4], [62, 100, 56, 6]].map(([a, b, y, r]) => `<line class="gl" x1="${a}" y1="${y}" x2="${b}" y2="${y}"/><rect class="b1" x="${(a + b) / 2 - r / 2}" y="${y - r / 2}" width="${r}" height="${r}"/>`).join("")
    + `<path class="b2" d="M58 72 L70 67 L82 72 L70 77 Z"/>`),
});

export const CARDS_REGMETA = () => [
  { id: "robust", fig: "reg", tags: { aim: "rel" }, t: "multiple", entry: "robust", preset: { y: 0, x: [1] }, ex: EX.robust,
    sit: L("外れ値があっても傾きを推定したい", "Estimate a slope despite outliers"), name: L("ロバスト回帰", "Robust regression"),
    desc: L("直線から大きく外れた点の重みを自動的に小さくして回帰します。", "A regression that automatically gives less weight to points far from the fit."),
    table: L("多変量の表(XY の表でも可)", "Multiple variables table (or an XY table)"), path: L("多変量の表の解析 → ロバスト回帰", "Multiple variable analyses → Robust regression"),
    assume: [L("大部分の点は直線(平面)の関係に従う", "Most points follow the linear relationship"), L("P 値と信頼区間は漸近的な近似(例数が少ないと楽観的)", "P values and CIs are asymptotic (optimistic with few points)"),
      L("X の方向に外れた点(てこ比の大きい点)には強くない", "Not resistant to points that are extreme in X (high leverage)")],
    report: L("各係数と 95% 信頼区間、重み関数(Huber / biweight)、重みが小さくなった点", "Each coefficient with 95% CI, the weight function (Huber / biweight), the down-weighted points"),
    steps: [L("列 = 変数、行 = 個体", "Columns = variables, rows = subjects"), L("「重み」のタブで、影響を小さくされた点を確認", "See the Weights tab for the down-weighted points")],
    alt: [L("外れ値がなければ重回帰(線形回帰)", "No outliers: multiple (linear) regression"), L("外れ値を除く理由があるなら「外れ値の検出」", "A reason to exclude outliers: Identify outliers")],
    ev: L("🟢 statsmodels RLM のドキュメント。R の MASS::rlm と照合", "🟢 statsmodels RLM documentation; checked against R MASS::rlm") },
  { id: "negbin", fig: "hist", tags: { aim: "rel" }, t: "multiple", entry: "negbin", preset: { y: 0, x: [1, 2] }, ex: EX.negbin,
    sit: L("ばらつきの大きい数(カウント)を変数から説明する", "Explain counts that vary more than Poisson allows"), name: L("負の二項回帰", "Negative binomial regression"),
    desc: L("過分散のある数を扱い、各変数の効果を率の比で推定します。", "For overdispersed counts: the effect of each variable as a rate ratio."),
    table: L("多変量の表(Y = 数え上げた数)", "Multiple variables table (Y = counts)"), path: L("多変量の表の解析 → 負の二項回帰", "Multiple variable analyses → Negative binomial regression"),
    assume: [L("1 行 = 1 個体で、互いに独立", "One row = one independent subject"), L("分散 = 平均 + alpha × 平均²(NB2)", "Variance = mean + alpha × mean² (NB2)")],
    report: L("各変数の率の比と 95% 信頼区間、alpha", "Rate ratio per variable with 95% CI, alpha"),
    steps: [L("Y 列に数、ほかの列に説明する変数", "Counts in the Y column, predictors in the others"), L("Poisson モデルとの AIC の比較を確認", "Compare the AIC with the Poisson model")],
    alt: [L("過分散がなければ Poisson 回帰", "No overdispersion: Poisson regression")], ev: L("🟢 statsmodels NegativeBinomial のドキュメント。R の MASS::glm.nb と照合", "🟢 statsmodels NegativeBinomial documentation; checked against R MASS::glm.nb") },
  { id: "ordinal", fig: "logistic", tags: { aim: "rel" }, t: "multiple", entry: "ordinal", preset: { y: 0, x: [1, 2] }, ex: EX.ordinal,
    sit: L("段階のある点数(スコア)を変数から説明する", "Explain an ordered score from variables"), name: L("順序ロジスティック回帰", "Ordinal logistic regression"),
    desc: L("比例オッズモデルで、より高い段階になるオッズの比を推定します。", "Proportional-odds model: odds ratios for being in a higher level."),
    table: L("多変量の表(Y = 段階)", "Multiple variables table (Y = ordered levels)"), path: L("多変量の表の解析 → 順序ロジスティック回帰", "Multiple variable analyses → Ordinal logistic regression"),
    assume: [L("1 行 = 1 個体で、互いに独立", "One row = one independent subject"), L("比例オッズ: どの段階の境目でも効果が同じ(検定はしていません)", "Proportional odds: the same effect at every cut point (not tested)"),
      L("どの段階にもある程度の例数がある", "Every level has a reasonable number of subjects")],
    report: L("各変数のオッズ比と 95% 信頼区間、P 値", "Odds ratio per variable with 95% CI, P value"),
    steps: [L("Y 列に段階(数でも文字でも)", "Levels in the Y column (numbers or text)"), L("設定画面で段階の順(低 → 高)を確認", "Check the order of the levels (low → high) in the dialog")],
    alt: [L("2 群の点数を比べるだけなら Mann-Whitney 検定", "Just two groups of scores: Mann-Whitney test"), L("Y が 2 段階ならロジスティック回帰", "Two levels: logistic regression")],
    ev: L("🟢 statsmodels OrderedModel のドキュメント。R の MASS::polr / ordinal::clm と照合", "🟢 statsmodels OrderedModel documentation; checked against R MASS::polr / ordinal::clm") },
  { id: "pcorr", fig: "corr", tags: { aim: "rel" }, t: "multiple", entry: "pcorr", preset: { a: 0, b: 1, covar: [2] }, ex: EX.pcorr,
    sit: L("第 3 の変数の影響を除いて 2 つの量の関係を見る", "The relationship of two measurements with a third variable held constant"), name: L("偏相関", "Partial correlation"),
    desc: L("共変量の影響を取り除いたあとの相関係数です。", "The correlation that remains after the covariates are accounted for."),
    table: L("多変量の表(1 行 = 1 個体)", "Multiple variables table (one row per subject)"), path: L("多変量の表の解析 → 偏相関", "Multiple variable analyses → Partial correlation"),
    assume: [L("1 行 = 1 個体", "One row = one subject"), L("変数どうしが直線的な関係(Spearman なら単調な関係)", "Linear relationships (monotonic for Spearman)")],
    report: L("偏相関係数と 95% 信頼区間、P 値、調整した変数", "Partial r with 95% CI, P value, the variables controlled for"),
    steps: [L("2 つの変数と、影響を除く変数(共変量)を選ぶ", "Choose the two variables and the covariates")], alt: [L("一方から他方を予測するなら重回帰", "To predict one from the others: multiple regression")],
    ev: L("🟢 pingouin partial_corr のドキュメント。R の ppcor と照合", "🟢 pingouin partial_corr documentation; checked against R ppcor") },
  { id: "meta", fig: "forest", tags: { aim: ["diff", "describe"] }, t: "multiple", entry: "meta",
    preset: { input: "prop", label: 0, statistic: "rr", cols: { effect: 1, se: 2, m1: 1, sd1: 2, n1: 3, m2: 4, sd2: 1, n2: 2, e1: 1, t1: 2, e2: 3, t2: 4 } }, ex: EX.meta,
    sit: L("複数の研究(独立した実験)の結果をまとめる", "Combine the results of several studies (independent experiments)"), name: L("メタ解析", "Meta-analysis"),
    desc: L("各研究の効果量を重み付けして統合し、フォレストプロットを描きます。", "Pools the effects of the studies with weights and draws a forest plot."),
    table: L("多変量の表(1 行 = 1 研究)", "Multiple variables table (one row per study)"), path: L("多変量の表の解析 → メタ解析", "Multiple variable analyses → Meta-analysis"),
    assume: [L("研究どうしが独立", "The studies are independent"), L("各研究が同じ量を推定している", "Every study estimates the same kind of quantity"),
      L("研究数が少ないと、研究間のばらつき (τ²) の推定は不確か", "With few studies the between-study variance (tau²) is uncertain")],
    report: L("統合した推定値と 95% 信頼区間(固定効果 / 変量効果)、Q、I²、τ²", "Pooled estimate with 95% CI (fixed / random effects), Q, I², tau²"),
    steps: [L("各研究の効果量と標準誤差(または 2 群の平均・SD・n、イベント数と総数)を 1 行に", "One row per study: effect and standard error (or mean/SD/n, or events and totals, of two groups)"),
      L("比(リスク比・オッズ比)は対数の尺度で統合", "Ratios (risk ratio, odds ratio) are pooled on the log scale")],
    alt: [L("生データがすべて手元にあるなら、実験を要因に入れた解析(二元配置など)", "With all raw data at hand: an analysis with the experiment as a factor (e.g. two-way ANOVA)")],
    ev: L("🟢 statsmodels combine_effects のドキュメント。R の metafor / meta と照合", "🟢 statsmodels combine_effects documentation; checked against R metafor / meta") },
];
