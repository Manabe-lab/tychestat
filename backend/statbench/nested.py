"""Nested tables: nested t test and nested one-way ANOVA, and three-way ANOVA.

Nested table layout: columns = treatments, subcolumns = subjects (rats, classrooms ...)
within each treatment, replicates stacked down each subcolumn; values[row][column][subcolumn].

The model: treatment fixed, subcolumn random and nested in treatment, fitted by REML
(statsmodels MixedLM). Fixed effects are estimated by generalized least squares with the fitted
variance components (statsmodels GLS; the same as lme4/lmerTest), and tested with
(number of subcolumns - number of columns) degrees of freedom, which is the
"containment" method of SAS PROC MIXED.
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from . import mc
from .column import conf_of, pct, yes_no
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError, _num

REFS = {
    "reml": "Patterson HD, Thompson R (1971) Recovery of inter-block information when block sizes are unequal. Biometrika 58:545-554.",
    "nested": "Maxwell SE, Delaney HD, Kelley K (2018) Designing Experiments and Analyzing Data, 3rd ed. Routledge, New York (chapter 18, nested designs).",
    "three": "Maxwell SE, Delaney HD, Kelley K (2018) Designing Experiments and Analyzing Data, 3rd ed. Routledge, New York (chapter 8, higher-order designs).",
}


def nested_long(table: dict) -> pd.DataFrame:
    groups = [str(g) for g in table.get("groups", [])]
    nrep = int(table.get("nrep", 1) or 1)
    recs = []
    for row in table.get("values", []):
        for j, g in enumerate(groups):
            cell = row[j] if j < len(row) else []
            for k in range(nrep):
                raw = cell[k] if k < len(cell) else None
                if isinstance(raw, str) and raw.strip().endswith("*"):
                    continue
                v = _num(raw)
                if v is not None:
                    recs.append({"y": v, "trt": g, "sub": f"{g}:{k + 1}", "k": k})
    return pd.DataFrame(recs, columns=["y", "trt", "sub", "k"])


def _fit(d: pd.DataFrame, names: list[str]):
    """REML variance components, then GLS estimates of the column means with their covariance."""
    md = smf.mixedlm("yc ~ 0 + C(trt, levels=names)", d, groups=d["sub"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = md.fit(reml=True, method="lbfgs")
            if not np.isfinite(float(m.llf)):
                # L-BFGS often stops at a between-subject variance of exactly 0 with an infinite likelihood (a failed
                # fit that looks converged); Powell then agrees with lme4 (checked 2026-12-16)
                m = md.fit(reml=True, method="powell")
    except np.linalg.LinAlgError as e:
        raise TableError(tr("混合効果モデルを当てはめられませんでした(値の並びが特殊で、行列が特異になりました)。", "The mixed-effects model could not be fitted (the values make the matrix singular).")) from e
    if not np.isfinite(float(m.llf)):
        raise TableError(tr("混合効果モデルの当てはめが収束しませんでした(尤度が有限の値になりません)。", "The mixed-effects model did not converge (the likelihood is not finite)."))
    s2_sub, s2_e = float(m.cov_re.iloc[0, 0]), float(m.scale)
    subs = d["sub"].to_numpy()
    same = (subs[:, None] == subs[None, :]).astype(float)
    V = s2_e * np.eye(len(d)) + s2_sub * same
    X = md.exog
    g = sm.GLS(d["yc"].to_numpy(float), X, sigma=V).fit(cov_type="fixed scale", use_t=True)
    return m, g, s2_sub, s2_e


def nested(table: dict, opt: dict) -> dict:
    d = nested_long(table)
    names = [str(g) for g in table.get("groups", []) if (d["trt"] == str(g)).any()]
    if len(names) < 2:
        raise TableError(tr("2 つ以上の列(処置)が必要です。", "At least two columns (treatments) are needed."))
    n_sub = d["sub"].nunique()
    df_den = n_sub - len(names)
    if df_den < 1:
        raise TableError(tr("各列に 2 つ以上の副列(個体)が必要です。", "Each column needs at least two subcolumns (subjects)."))
    conf = conf_of(opt)
    # every model is fitted to the values minus their mean (differences, variances and tests are unchanged; the column
    # means get the mean back): with a large common level the mixed model otherwise loses accuracy or fails
    centre = float(d["y"].mean())
    d = d.assign(yc=d["y"] - centre)
    m, g, s2_sub, s2_e = _fit(d, names)
    # "zero" relative to the total variance, so that the units of the data do not decide it
    dropped = bool(opt.get("drop_zero")) and s2_sub <= 1e-8 * (s2_sub + s2_e)
    if dropped:  # drop a random effect whose variance is 0 -> the ordinary model, df = values - columns
        df_den = len(d) - len(names)
        g = smf.ols("yc ~ 0 + C(trt, levels=names)", d).fit()
    g._results.df_resid_inference = df_den  # the containment degrees of freedom, read by t_test / f_test
    means, cov = np.asarray(g.params, float) + centre, np.asarray(g.cov_params(), float)
    item, val = tr("項目", "Item"), tr("値", "Value")
    P = tr("P 値", "P value")
    sections, notes = [], []
    k = len(names)
    if k == 2:
        a, b = (1, 0) if opt.get("swap") else (0, 1)
        c = np.zeros(2)
        c[b], c[a] = 1, -1
        tt = g.t_test(c)
        t, p = float(np.asarray(tt.tvalue).ravel()[0]), float(np.asarray(tt.pvalue).ravel()[0])
        diff, se = float(np.asarray(tt.effect).ravel()[0]), float(np.asarray(tt.sd).ravel()[0])
        lo, hi = np.asarray(tt.conf_int(alpha=1 - conf)).ravel()
        sections.append(section(tr("入れ子の t 検定", "Nested t test"), [item, val], [
            [P, p], [tr("P 値の要約", "P value summary"), stars(p)], [tr("有意差あり (P < 0.05)?", "Significantly different (P < 0.05)?"), yes_no(p < 0.05)],
            [tr("片側 / 両側 P 値?", "One- or two-tailed P value?"), tr("両側", "Two-tailed")], ["t, df", f"t={abs(t):.4g}, df={df_den}"],
            ["F, DFn, Dfd", f"{t * t:.4g}, 1, {df_den}"]]))
        sections.append(section(tr("差の大きさ", "How big is the difference?"), [item, val], [
            [tr(f"{names[0]} の平均", f"Mean of {names[0]}"), float(means[0])], [tr(f"{names[1]} の平均", f"Mean of {names[1]}"), float(means[1])],
            [tr(f"平均の差 ({names[b]} − {names[a]}) ± SEM", f"Difference between means ({names[b]} - {names[a]}) ± SEM"), f"{diff:.4g} ± {se:.4g}"],
            [tr(f"{pct(conf)} 信頼区間", f"{pct(conf)} confidence interval"), f"{lo:.4g} {tr('〜', 'to')} {hi:.4g}"]]))
        title = tr("入れ子の t 検定", "Nested t test")
    else:
        R = np.zeros((k - 1, k))
        for i in range(1, k):
            R[i - 1, 0], R[i - 1, i] = -1, 1
        ft = g.f_test(R)
        F, p = float(np.asarray(ft.fvalue).ravel()[0]), float(np.asarray(ft.pvalue).ravel()[0])
        sections.append(section(tr("入れ子の一元配置分散分析", "Nested one-way ANOVA"), [item, val], [
            [P, p], [tr("P 値の要約", "P value summary"), stars(p)], [tr("有意差あり (P < 0.05)?", "Significantly different (P < 0.05)?"), yes_no(p < 0.05)],
            ["F, DFn, Dfd", f"{F:.4g}, {k - 1}, {df_den}"]]))
        sections.append(section(tr("各列の平均", "Column means"), ["", tr("平均", "Mean"), "SEM"], [[n, float(means[i]), float(np.sqrt(cov[i, i]))] for i, n in enumerate(names)]))
        title = tr("入れ子の一元配置分散分析", "Nested one-way ANOVA")
        sections += _comparisons(g, names, opt, conf, df_den, notes)
    # random effects and the test of the subcolumns
    ml = smf.mixedlm("yc ~ 0 + C(trt, levels=names)", d, groups=d["sub"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mlf = ml.fit(reml=False)
        ols = smf.ols("yc ~ 0 + C(trt, levels=names)", d).fit()
    lr = 2 * (float(mlf.llf) - float(ols.llf))
    if not np.isfinite(lr):
        raise TableError(tr("副列の検定の当てはめが収束しませんでした。", "The fit for the test of the subcolumns did not converge."))
    lr = max(0.0, lr)
    p_sub = float(stats.chi2.sf(lr, 1))
    sections.append(section(tr("変量効果", "Random effects"), ["", "SD", tr("分散", "Variance")], [
        [tr("副列の間のばらつき", "Variation among subcolumns"), float(np.sqrt(s2_sub)), s2_sub],
        [tr("副列の中のばらつき(残差)", "Variation within subcolumns (residual)"), float(np.sqrt(s2_e)), s2_e]]))
    sections.append(section(tr("副列どうしに差があるか", "Do the subcolumns differ?"), [item, val], [
        [tr("χ², df(尤度比、最尤法)", "Chi-square, df (likelihood ratio, ML)"), f"{lr:.4g}, 1"], [P, p_sub], [tr("P 値の要約", "P value summary"), stars(p_sub)],
        [tr("副列どうしに有意差あり (P < 0.05)?", "Is there significant difference between subcolumns (P < 0.05)?"), yes_no(p_sub < 0.05)]]))
    sections.append(section(tr("解析したデータ", "Data analyzed"), [item, val], [
        [tr("処置(列)の数", "Number of treatments (columns)"), k], [tr("個体(副列)の数", "Number of subjects (subcolumns)"), n_sub], [tr("値の総数", "Total number of values"), len(d)]]))
    notes += [tr(f"混合効果モデル: 列(処置)は固定効果、副列は列の中に入れ子の変量効果、REML。固定効果は推定した分散を使う一般化最小二乗法(R の lme4 と同じ値)、検定の自由度は「副列の数 − 列の数」= {df_den}(SAS の containment 法)。",
                 f"Mixed-effects model: columns (treatments) fixed, subcolumns random and nested in columns, REML. Fixed effects by generalized least squares with the fitted variances (the same values as R lme4); tests use (subcolumns - columns) = {df_den} degrees of freedom (SAS's containment method)."),
              tr("副列の検定は、最尤法(ML)で当てはめた変量効果ありとなしのモデルの尤度比検定です。REML の尤度比を使うソフトとは χ² の値が違います(REML の尤度比はライブラリで直接計算できません)。",
                 "The test of the subcolumns is a likelihood ratio test of the models with and without the random effect, both fitted by maximum likelihood (ML). Software that uses REML likelihoods gives a different chi-square (the REML ratio is not available from the library).")]
    if dropped:
        notes.append(tr(f"副列の分散が 0 と推定されたため、副列の変量効果を落として計算しています。自由度は「値の総数 − 列の数」= {df_den} で、すべての値を使う通常の t 検定・一元配置分散分析と同じです。",
                        f"The variance among subcolumns was estimated as zero, so the random effect was dropped. The df is (values - columns) = {df_den}, as in an ordinary t test / one-way ANOVA of all values."))
    elif s2_sub <= 1e-8 * max(1.0, s2_e):
        notes.append(tr("副列の分散が 0 と推定されました(副列どうしの差がない)。この変量効果を落とす選択肢もあります。", "The variance among subcolumns was estimated as zero (no differences among subcolumns). The random effect can be dropped with an option."))
    return {"title": title, "sections": sections, "notes": notes,
            "methods": [f"statsmodels MixedLM(reml=True) → GLS(cov_type='fixed scale'); ML likelihood ratio: MixedLM(reml=False) vs OLS — {lib('statsmodels')}"],
            "references": [REFS["reml"], REFS["nested"]]}


def _comparisons(g, names, opt, conf, df_den, notes):
    compare = opt.get("compare", "none")
    if compare == "none":
        return []
    method = opt.get("method") or ("tukey" if compare == "all" else "sidak")
    if compare == "control":
        ctrl = opt.get("control") if opt.get("control") in names else names[0]
        pairs = [(n, ctrl) for n in names if n != ctrl]
    else:
        pairs = list(combinations(names, 2))
    k = len(names)
    rows_raw = []
    for a, b in pairs:
        c = np.zeros(k)
        c[names.index(a)], c[names.index(b)] = 1, -1
        tt = g.t_test(c)
        rows_raw.append((a, b, float(np.asarray(tt.effect).ravel()[0]), float(np.asarray(tt.sd).ravel()[0]), float(np.asarray(tt.tvalue).ravel()[0]), float(np.asarray(tt.pvalue).ravel()[0])))
    alpha = 1 - conf
    if method == "tukey":
        q = stats.studentized_range.ppf(conf, k, df_den) / np.sqrt(2)
        adj = [float(stats.studentized_range.sf(abs(t) * np.sqrt(2), k, df_den)) for *_, t, _ in rows_raw]
        lims = [(d_ - q * se, d_ + q * se) for _, _, d_, se, _, _ in rows_raw]
        label = tr("Tukey の多重比較検定", "Tukey's multiple comparisons test")
    else:
        adj, ci_alpha = mc.adjust([r[5] for r in rows_raw], method, alpha)
        tq = stats.t.ppf(1 - (ci_alpha if ci_alpha is not None else alpha) / 2, df_den)
        lims = [(d_ - tq * se, d_ + tq * se) for _, _, d_, se, _, _ in rows_raw] if ci_alpha is not None or method == "lsd" else [(None, None)] * len(rows_raw)
        label = tr(f"多重比較検定: {mc.name(method)}", f"Multiple comparisons test: {mc.name(method)}")
    rows = [[f"{a} vs. {b}", d_, f"{lo:.4g} {tr('〜', 'to')} {hi:.4g}" if lo is not None else "", yes_no(pa < 0.05), stars(pa), pa]
            for (a, b, d_, se, t, p), pa, (lo, hi) in zip(rows_raw, adj, lims)]
    s = section(label, [tr("比較", "Comparison"), tr("平均の差", "Mean Diff."), tr(f"差の {pct(conf)} CI", f"{pct(conf)} CI of diff."), tr("有意?", "Significant?"), tr("要約", "Summary"), mc.p_header(method) if method != "tukey" else tr("補正後 P 値", "Adjusted P Value")], rows)
    det = section(tr("検定の詳細", "Test details"), [tr("比較", "Comparison"), tr("平均の差", "Mean Diff."), tr("差の SE", "SE of diff."), "t", "DF"],
                  [[f"{a} vs. {b}", d_, se, t, df_den] for a, b, d_, se, t, _ in rows_raw])
    s["tab"] = det["tab"] = tr("多重比較", "Multiple comparisons")
    notes.append(tr(f"多重比較は、モデル(GLS)の推定値と誤差を使い、自由度 {df_den} で計算しています(一元配置分散分析と同じ方法)。Dunnett の検定は、この形のモデルではライブラリで計算できないため選べません。",
                    f"Multiple comparisons use the model (GLS) estimates and errors with {df_den} degrees of freedom (the same method as one-way ANOVA). Dunnett's test is not available for this model in any Python library."))
    return [s, det]


# ------------------------------------------------------------------------------ three-way ANOVA
def three_way(table: dict, opt: dict) -> dict:
    """Layout: a Grouped table with columns A-D; rows = factor 1, A&B vs C&D = factor 2, A&C vs B&D = factor 3."""
    from .tables import to_long
    df = to_long(table)
    groups = [str(g) for g in table.get("groups", [])]
    used = [g for g in groups if (df["group"] == g).any()]
    if len(used) != 4 or groups[:4] != used:
        raise TableError(tr("三元配置分散分析には、ちょうど 4 つのデータセット(列 A〜D)が必要です(2×2×k のデザイン)。",
                            "Three-way ANOVA needs exactly four data sets (columns A to D): a 2 x 2 x k design."))
    f1 = opt.get("f1") or tr("要因 1(行)", "Factor 1 (rows)")
    f2 = opt.get("f2") or tr("要因 2(A,B / C,D)", "Factor 2 (A,B vs C,D)")
    f3 = opt.get("f3") or tr("要因 3(A,C / B,D)", "Factor 3 (A,C vs B,D)")
    idx = {g: i for i, g in enumerate(used)}
    d = pd.DataFrame({"y": df["value"].to_numpy(float), "a": df["row_label"].where(df["row_label"] != "", "row " + (df["row"] + 1).astype(str)).to_numpy(),
                      "b": ["1" if idx[g] < 2 else "2" for g in df["group"]], "c": ["1" if idx[g] in (0, 2) else "2" for g in df["group"]]})
    cells = d.groupby(["a", "b", "c"]).size()
    if len(cells) < d["a"].nunique() * 4 or cells.min() < 1:
        raise TableError(tr("空のセル(行 × 列の組で値がないもの)があります。", "Some cells (row x column) have no values."))
    if len(d) <= len(cells):
        raise TableError(tr("残差の自由度がありません。各セルに反復値が必要です。", "There are no residual degrees of freedom; enter replicates in the cells."))
    ss_type = int(opt.get("ss_type", 3) or 3)
    from statsmodels.stats.anova import anova_lm
    d["yc"] = d["y"] - d["y"].mean()  # centred: same ANOVA, accurate for values with a large common level
    fit = smf.ols("yc ~ C(a, Sum) * C(b, Sum) * C(c, Sum)", d).fit()
    tab = anova_lm(fit, typ=ss_type)
    label = {"C(a, Sum)": f1, "C(b, Sum)": f2, "C(c, Sum)": f3}
    def nice(term):
        return " × ".join(label.get(t, t) for t in term.split(":"))
    total = float(((d["y"] - d["y"].mean()) ** 2).sum())
    rows_v, rows_t = [], []
    for term, r in tab.iterrows():
        if term == "Intercept":
            continue
        if term == "Residual":
            rows_t.append([tr("残差", "Residual"), float(r["sum_sq"]), int(r["df"]), float(r["sum_sq"] / r["df"]), "", None])
            continue
        p = float(r["PR(>F)"])
        rows_v.append([nice(term), 100 * float(r["sum_sq"]) / total, p, stars(p), yes_no(p < 0.05)])
        rows_t.append([nice(term), float(r["sum_sq"]), int(r["df"]), float(r["sum_sq"] / r["df"]), f"F ({int(r['df'])}, {int(fit.df_resid)}) = {r['F']:.4g}", p])
    s1 = section(tr("三元配置分散分析", "Three-way ANOVA"), [tr("変動の要因", "Source of Variation"), tr("全変動に占める割合 (%)", "% of total variation"), tr("P 値", "P value"), tr("P 値の要約", "P value summary"), tr("有意?", "Significant?")], rows_v)
    s2 = section(tr("分散分析表", "ANOVA table"), ["", "SS", "DF", "MS", "F (DFn, DFd)", tr("P 値", "P value")], rows_t)
    sections = [s1, s2]
    notes = [tr(f"タイプ {'III' if ss_type == 3 else 'II'} の平方和(和が 0 の対比)、固定効果。列 A, B と C, D が要因 2 の 2 水準、A, C と B, D が要因 3 の 2 水準です。",
                f"Type {'III' if ss_type == 3 else 'II'} sums of squares (sum-to-zero contrasts), fixed effects. Columns A,B vs C,D are the levels of factor 2 and A,C vs B,D those of factor 3.")]
    if opt.get("compare") == "all_cells":
        from statsmodels.stats.multicomp import pairwise_tukeyhsd
        cell = d["a"].astype(str) + " / " + [used[(0 if b == "1" else 2) + (0 if c == "1" else 1)] for b, c in zip(d["b"], d["c"])]
        tk = pairwise_tukeyhsd(d["y"], cell, alpha=0.05)
        res = tk.summary().data[1:]
        s3 = section(tr("Tukey の多重比較検定(すべてのセル)", "Tukey's multiple comparisons test (all cells)"),
                     [tr("比較", "Comparison"), tr("平均の差", "Mean Diff."), tr("95% CI 下限", "95% CI, lower"), tr("95% CI 上限", "95% CI, upper"), tr("補正後 P 値", "Adjusted P Value"), tr("有意?", "Significant?")],
                     [[f"{r[1]} − {r[0]}", float(r[2]), float(r[4]), float(r[5]), float(r[3]), yes_no(bool(r[6]))] for r in res])
        s3["tab"] = tr("多重比較", "Multiple comparisons")
        sections.append(s3)
        notes.append(tr("Tukey の検定は、すべてのセル平均の組を比べます(三元配置のモデルの残差と同じ誤差)。", "Tukey's test compares every pair of cell means (the error is that of the three-way model)."))
    item, val = tr("項目", "Item"), tr("値", "Value")
    sections.append(section(tr("解析したデータ", "Data analyzed"), [item, val], [[tr("値の総数", "Number of values"), len(d)], [tr("行(要因 1 の水準)の数", "Levels of factor 1 (rows)"), d["a"].nunique()]]))
    return {"title": tr("三元配置分散分析", "Three-way ANOVA"), "sections": sections, "notes": notes,
            "methods": [f"statsmodels.formula.api.ols + statsmodels.stats.anova.anova_lm(typ={ss_type}) — {lib('statsmodels')}"] + ([f"statsmodels.stats.multicomp.pairwise_tukeyhsd — {lib('statsmodels')}"] if opt.get("compare") == "all_cells" else []),
            "references": refs("anova", "type3", *(["tukey", "kramer"] if opt.get("compare") == "all_cells" else []))}
