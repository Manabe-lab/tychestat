"""Repeated-measures analyses (matched designs).

ANOVA tables come from statsmodels (OLS with the subject as a factor) and pingouin (mixed
designs, Geisser-Greenhouse epsilon and corrected P values); follow-up comparisons from
statsmodels / scipy with a correction from statsmodels. Nothing is computed by hand.

Only complete subjects can be analysed. A mixed-effects model for missing values is not offered:
no general Python package reproduces that model's tests.
"""
from __future__ import annotations

import math

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pingouin as pg
import scikit_posthocs as sp
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

from . import mc, rbridge, rjobs
from .column import comparison_pairs, conf_of, flip, friedman_exact, friedman_exact_possible, mc_section, mc_title, pairwise_estimates, pct, yes_no
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError, to_long


def _missing(n: int, who: str) -> str:
    return tr(
        f"欠損のある個体が {n} あります({who})。反復測定の分散分析は、すべての条件がそろった個体だけで計算できます。"
        "「欠損のある個体を除いて計算する」か「混合効果モデルをあてはめる」(R が必要)を選ぶか、データを補ってください。",
        f"{n} subject(s) have missing values ({who}). Repeated measures ANOVA needs complete subjects. "
        "Choose to exclude the subjects with missing values or to fit a mixed-effects model (needs R), or fill in the data.")


class MissingValues(TableError):
    """Some subject lacks a measurement (so repeated measures ANOVA cannot be computed)."""


def _col(frame: pd.DataFrame, row, *names):
    """pingouin renamed some columns between versions (p-unc -> p_unc ...)."""
    for n in names:
        if n in frame.columns:
            v = frame.loc[row, n]
            return None if pd.isna(v) else v
    return None


def _complete(df: pd.DataFrame, subject: str, cells: list[str], n_cells: int, drop: bool, label):
    """Keep subjects measured in every cell; refuse (or drop) the others."""
    seen = df.drop_duplicates([subject, *cells]).groupby(subject).size()
    bad = [s for s in seen.index if seen[s] < n_cells]
    if bad and not drop:
        who = tr("、", ", ").join(label(s) for s in bad[:5]) + (tr(" ほか", " and others") if len(bad) > 5 else "")
        raise MissingValues(_missing(len(bad), who))
    return df[~df[subject].isin(bad)], len(bad)


def _adjust_families(rows: list[dict], method: str, alpha: float, scope_key: str | None):
    """Correct the raw P values in one family, or in one family per scope value.
    Returns the number of families; each row gets p_adj and ci_alpha."""
    groups = {}
    for r in rows:
        groups.setdefault(r[scope_key] if scope_key else None, []).append(r)
    for fam in groups.values():
        adj, ci_alpha = mc.adjust([r["p"] for r in fam], method, alpha)
        for r, p in zip(fam, adj):
            r["p_adj"], r["ci_alpha"] = float(p), ci_alpha
    return len(groups)


# --------------------------------------------------------------------------- one factor
def _log10_table(table: dict) -> dict:
    """The table with every value replaced by its base-10 logarithm (lognormal analyses)."""
    from .tables import _num
    vals = []
    for row in table.get("values", []):
        new_row = []
        for cell in row:
            out = []
            for v in cell or []:
                f = _num(v)
                if f is not None and f <= 0:
                    raise TableError(tr("lognormal の解析は、0 以下の値があると計算できません(lognormal 分布は正の値だけです)。",
                                        "Lognormal analyses cannot be computed with zero or negative values (lognormal distributions hold only positive values)."))
                out.append("" if f is None else repr(math.log10(f)))
            new_row.append(out)
        vals.append(new_row)
    return {**table, "values": vals}


_DIFF_HEADERS = {"平均の差": "幾何平均の比", "Mean Diff.": "Ratio of geo. means"}


def _ratios(result: dict) -> dict:
    """Back-transform the multiple comparisons of an analysis of log10 values: differences -> ratios."""
    for sec in result.get("sections", []):
        cols = sec.get("columns") or []
        idx = [i for i, c in enumerate(cols) if c in _DIFF_HEADERS or (isinstance(c, str) and (" CI 下限" in c or " CI 上限" in c or "CI of diff." in c))]
        if not any(cols[i] in _DIFF_HEADERS for i in idx):
            continue
        for i in idx:
            c = cols[i]
            cols[i] = _DIFF_HEADERS.get(c, c.replace("差の", "比の").replace("CI of diff.", "CI of ratio"))
        for row in sec.get("rows", []):
            for i in idx:
                if i < len(row) and isinstance(row[i], (int, float)) and row[i] is not None:
                    row[i] = 10 ** float(row[i])
    return result


def rm_one_way(table: dict, opt: dict) -> dict:
    if opt.get("lognormal") and opt.get("test", "rm_anova") == "rm_anova":
        res = _ratios(rm_one_way(_log10_table(table), {**opt, "lognormal": False}))
        res["title"] = tr("lognormal の", "Lognormal ") + res["title"]
        res.setdefault("notes", []).insert(0, tr("lognormal の反復測定分散分析: すべての値を常用対数に変換して解析しています(F と P は対数の尺度)。多重比較は幾何平均の比とその信頼区間に戻しています。",
                                                 "Lognormal RM ANOVA: all values were log10-transformed and analysed on the log scale (F and P). Multiple comparisons are back-transformed to ratios of geometric means with CIs."))
        return res
    df = to_long(table)
    names = [g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()]
    if len(names) < 3:
        raise TableError(tr("3 つ以上の条件(列)が必要です。2 条件は対応のある t 検定を使ってください。",
                            "Three or more columns are needed. Use a paired t test for two."))
    df = df[df["group"].isin(names)]
    missing_cells = len(names) * df["row"].nunique() - len(df)
    if missing_cells and opt.get("missing") == "mixed" and opt.get("test", "rm_anova") == "rm_anova":
        return _mixed_one_way(table, opt, names, int(missing_cells))
    df, dropped = _complete(df, "row", ["group"], len(names), bool(opt.get("drop_incomplete")),
                            lambda r: tr(f"行 {r + 1}", f"row {r + 1}"))
    n = df["row"].nunique()
    if n < 2:
        raise TableError(tr("すべての条件がそろった個体(行)が 2 つ以上必要です。", "At least two complete subjects (rows) are needed."))
    wide = df.pivot(index="row", columns="group", values="value")[names]
    code = {g: f"c{i}" for i, g in enumerate(names)}
    back = {v: k for k, v in code.items()}
    long = df.assign(cond=pd.Categorical(df["group"].map(code), categories=list(code.values())),
                     subj=[f"s{r}" for r in df["row"]])
    test = opt.get("test", "rm_anova")
    compare = opt.get("compare", "none")
    control = opt.get("control") or names[0]
    alpha = 1 - conf_of(opt)
    swap = bool(opt.get("swap"))
    item, val = tr("項目", "Item"), tr("値", "Value")
    P, summ = tr("P 値", "P value"), tr("P 値の要約", "P value summary")
    sections, notes, methods, comps, ref = [], [], [], [], []
    notes.append(tr("同じ行の値を同一個体の反復測定として扱っています。", "Values on the same row are treated as repeated measures of one subject."))
    if dropped:
        notes.append(tr(f"欠損のある {dropped} 個体(行)を除外しました。", f"{dropped} subject(s) (rows) with missing values were excluded."))
    summary = section(tr("データの要約", "Data summary"), [item, val], [
        [tr("処置(列)の数", "Number of treatments (columns)"), len(names)], [tr("個体(行)の数", "Number of subjects (rows)"), n],
        [tr("欠損値の数", "Number of missing values"), int(missing_cells)]])

    if test == "rm_anova":
        assume = opt.get("sphericity", "gg") == "assumed"
        model = smf.ols("value ~ C(cond) + C(subj)", long).fit()
        aov = anova_lm(model, typ=1)
        tr_, ind, res = aov.loc["C(cond)"], aov.loc["C(subj)"], aov.loc["Residual"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pga = pg.rm_anova(long, dv="value", within="cond", subject="subj", correction=True, detailed=True)
        eps = _col(pga, pga.index[0], "eps") or 1.0
        p_gg = _col(pga, pga.index[0], "p_GG_corr", "p-GG-corr")
        p_main = tr_["PR(>F)"] if assume or p_gg is None else p_gg
        e = 1.0 if assume else min(float(eps), 1.0)
        total_ss = tr_["sum_sq"] + ind["sum_sq"] + res["sum_sq"]
        title = tr("反復測定の一元配置分散分析", "RM one-way ANOVA")
        sections.append(section(tr("反復測定の分散分析の要約", "Repeated measures ANOVA summary"), [item, val], [
            [tr("球面性を仮定?", "Assume sphericity?"), yes_no(assume)], ["F", tr_["F"]], [P, p_main], [summ, stars(p_main)],
            [tr("統計的に有意 (P < 0.05)?", "Statistically significant (P < 0.05)?"), yes_no(p_main < 0.05)],
            [tr("Geisser-Greenhouse のイプシロン", "Geisser-Greenhouse's epsilon"), None if assume else float(eps)],
            [tr("R²", "R square"), tr_["sum_sq"] / (tr_["sum_sq"] + res["sum_sq"])]]))
        sections.append(section(tr("対応づけは有効だったか", "Was the matching effective?"), [item, val], [
            ["F", ind["F"]], [P, ind["PR(>F)"]], [summ, stars(ind["PR(>F)"])],
            [tr("対応づけは有意に有効 (P < 0.05)?", "Is there significant matching (P < 0.05)?"), yes_no(ind["PR(>F)"] < 0.05)],
            [tr("R²", "R square"), ind["sum_sq"] / total_ss]]))
        sections.append(section(tr("分散分析表", "ANOVA table"), ["", "SS", "DF", "MS", "F (DFn, DFd)", P], [
            [tr("処置(列間)", "Treatment (between columns)"), tr_["sum_sq"], tr_["df"], tr_["mean_sq"],
             f"F ({tr_['df'] * e:.4g}, {res['df'] * e:.4g}) = {tr_['F']:.4g}", p_main],
            [tr("個体(行間)", "Individual (between rows)"), ind["sum_sq"], ind["df"], ind["mean_sq"],
             f"F ({int(ind['df'])}, {int(res['df'])}) = {ind['F']:.4g}", ind["PR(>F)"]],
            [tr("残差(ランダム)", "Residual (random)"), res["sum_sq"], res["df"], res["mean_sq"], None, None],
            [tr("合計", "Total"), total_ss, tr_["df"] + ind["df"] + res["df"], None, None, None]]))
        notes.append(tr(
            "球面性を仮定しない場合、Geisser-Greenhouse の補正をかけた P 値を報告しています。「球面性を仮定する」を選ぶと補正なしの P 値になります。",
            "Without the sphericity assumption the P value is corrected by the Geisser-Greenhouse method. Choosing \"assume sphericity\" reports the uncorrected P value."))
        methods += [f"statsmodels OLS(value ~ treatment + subject) + anova_lm — {lib('statsmodels')}",
                    f"pingouin.rm_anova(correction=True): epsilon, corrected P — {lib('pingouin')}"]
        ref += ["anova", "greenhouse", "pingouin"]
    elif test == "friedman":
        columns = [wide[g].to_numpy(float) for g in names]
        r = stats.friedmanchisquare(*columns)
        exact = opt.get("p_method", "auto") != "asymptotic" and friedman_exact_possible(len(names), n)
        p_fr = friedman_exact(columns) if exact else float(r.pvalue)
        title = tr("Friedman 検定", "Friedman test")
        sections.append(section(title, [item, val], [
            [P, p_fr], [tr("正確な P 値か近似か?", "Exact or approximate P value?"), tr("正確", "Exact") if exact else tr("近似", "Approximate")], [summ, stars(p_fr)],
            [tr("中央値に有意差あり (P < 0.05)?", "Are means signif. different? (P < 0.05)"), yes_no(p_fr < 0.05)],
            [tr("群の数", "Number of groups"), len(names)], [tr("Friedman 統計量", "Friedman statistic"), r.statistic]]))
        notes.append(tr("標本が小さいとき(行内の並べ替えが 10 万通り以下)は、すべての並べ替えを数えた正確な P 値です。それより大きいとき、または「近似」を選んだときは、カイ二乗近似です。",
                        "For small samples (at most 100,000 within-row permutations) the P value is exact, from enumerating every permutation. Otherwise, or when the approximation is chosen, it is the chi-square approximation."))
        methods.append("scipy.stats.friedmanchisquare" + (" + scipy.stats.permutation_test(permutation_type='samples', n_resamples=inf)" if exact else "") + f" — {lib('scipy')}")
        ref += ["friedman"]
    else:
        raise TableError(tr(f"未対応の検定です: {test}", f"Unknown test: {test}"))
    sections.append(summary)

    if compare != "none":
        pairs = comparison_pairs(names, compare, control, opt.get("pairs"))
        conf_txt = pct(1 - alpha)
        sig_h, sum_h = tr("有意?", "Significant?"), tr("要約", "Summary")
        rows = []

        def label(a, b):
            return f"{b} vs. {a}" if swap else f"{a} vs. {b}"

        if test == "rm_anova" and opt.get("method") in ("tukey", "dunnett"):
            method = opt["method"]
            if not assume:
                raise TableError(tr(
                    "反復測定のあとの Tukey / Dunnett は、「球面性を仮定する」を選んだときだけ使えます(全比較で分散分析の残差を使う方法のため)。"
                    "球面性を仮定しない場合は Bonferroni / Šidák / Holm-Šidák を選んでください。",
                    "After repeated measures ANOVA, Tukey and Dunnett are available only when sphericity is assumed (they use the ANOVA residual for every comparison). "
                    "Without that assumption choose Bonferroni, Šídák or Holm-Šídák."))
            if (method == "tukey") != (compare == "all"):
                raise TableError(tr("Tukey はすべての組の比較、Dunnett は対照との比較に使います。", "Tukey's test compares every pair; Dunnett's test compares with a control."))
            complete = {**table, "values": [row for i, row in enumerate(table.get("values", [])) if i in set(wide.index)]}
            job = rjobs.job_rm_one_way_pairs(complete, {**opt, "method": method, "control": control})
            for f in rjobs.pairs(rjobs.run(job), job["labels"]):
                d, lo, hi = f["diff"], f["lo"], f["hi"]
                a_, b_ = f["a"], f["b"]
                if swap:
                    d, lo, hi = -d, -hi, -lo
                rows.append([label(a_, b_), d, lo, hi, yes_no(f["p"] < alpha), stars(f["p"]), float(f["p"])])
                comps.append({"a": a_, "b": b_, "p": float(f["p"])})
            cols = [mc_title(method), tr("平均の差", "Mean Diff."), tr(f"差の {conf_txt} CI 下限", f"{conf_txt} CI of diff., lower"),
                    tr(f"差の {conf_txt} CI 上限", f"{conf_txt} CI of diff., upper"), sig_h, sum_h, tr("補正後 P 値", "Adjusted P Value")]
            notes.append(tr("球面性を仮定し、すべての比較で分散分析の残差の平均平方を使っています。この多重比較は R の emmeans で計算しています。",
                            "Sphericity is assumed and every comparison uses the residual mean square of the ANOVA. These comparisons are computed by emmeans in R."))
            methods.append(f"R: emmeans::emmeans(lm(value ~ treatment + subject)) + contrast(adjust = '{'tukey' if method == 'tukey' else 'mvt'}') — {rbridge.lib('emmeans', 'mvtnorm')}")
            ref += ["tukey"] if method == "tukey" else ["dunnett"]
            ref += ["emmeans"]
        elif test == "rm_anova":
            method = opt.get("method") or "sidak"
            if method not in mc.CORRECTIONS:
                raise TableError(tr(
                    "反復測定のあとの多重比較は、Bonferroni / Šidák / Holm-Šidák / Fisher の LSD / FDR に対応しています。"
                    "Tukey と Dunnett は、反復測定の誤差項で計算できる Python パッケージがないため対応していません。",
                    "After repeated measures ANOVA this app offers Bonferroni, Šídák, Holm-Šídák, Fisher's LSD and FDR. "
                    "Tukey and Dunnett are not available because no Python package computes them with a repeated-measures error term."))
            if assume:  # every comparison uses the residual mean square of the ANOVA
                def pooled(ci_alpha):
                    return pairwise_estimates(model, "C(cond)", back, ci_alpha)
                raw0 = pooled(None)
                praw = [(raw0.get(pr) or flip(raw0[pr[::-1]]))["p"] for pr in pairs]
                adj, ci_alpha = mc.adjust(praw, method, alpha)
                pw = pooled(ci_alpha)
                est = [pw.get(pr) or flip(pw[pr[::-1]]) for pr in pairs]
                notes.append(tr("球面性を仮定しているため、すべての比較で分散分析の残差の平均平方を使っています。",
                                "Because sphericity is assumed, every comparison uses the residual mean square of the ANOVA."))
                methods.append(f"statsmodels OLS.t_test_pairwise + multipletests — {lib('statsmodels')}")
            else:  # each comparison uses only its own two columns: a paired t test
                tests = [stats.ttest_rel(wide[a].to_numpy(float), wide[b].to_numpy(float)) for a, b in pairs]
                adj, ci_alpha = mc.adjust([float(t.pvalue) for t in tests], method, alpha)
                est = []
                for (a, b), t in zip(pairs, tests):
                    ci = t.confidence_interval(1 - ci_alpha) if ci_alpha else None
                    est.append({"diff": float(np.mean(wide[a] - wide[b])), "lo": ci.low if ci else None, "hi": ci.high if ci else None})
                notes.append(tr("球面性を仮定していないため、各比較はその 2 列のデータだけを使います(対応のある t 検定と同じ計算)。",
                                "Because sphericity is not assumed, each comparison uses only the data of its two columns (the computation of a paired t test)."))
                methods.append(f"scipy.stats.ttest_rel + statsmodels multipletests — {lib('scipy')}, {lib('statsmodels')}")
            for (a, b), e_, p in zip(pairs, est, adj):
                lo, hi = (e_["lo"], e_["hi"]) if ci_alpha else (None, None)
                d = e_["diff"]
                if swap:
                    d, lo, hi = -d, (None if hi is None else -hi), (None if lo is None else -lo)
                rows.append([label(a, b), d, lo, hi, yes_no(p < alpha), stars(p), float(p)])
                comps.append({"a": a, "b": b, "p": float(p)})
            if ci_alpha is None:
                notes.append(tr("この方法では、多重比較に対応する信頼区間は計算できません。", "This method has no matching simultaneous confidence intervals."))
            cols = [mc_title(method), tr("平均の差", "Mean Diff."), tr(f"差の {conf_txt} CI 下限", f"{conf_txt} CI of diff., lower"),
                    tr(f"差の {conf_txt} CI 上限", f"{conf_txt} CI of diff., upper"), sig_h, sum_h, mc.p_header(method)]
            ref += mc.references(method)
        else:
            method = opt.get("method") or "dunn"
            if method not in ("dunn", "dunn_uncorrected"):
                raise TableError(tr("Friedman 検定のあとの多重比較は Dunn の検定です。", "Dunn's test is the multiple comparisons test after the Friedman test."))
            mat = sp.posthoc_siegel_friedman(long, y_col="value", group_col="cond", block_col="subj", block_id_col="subj",
                                             melted=True, p_adjust=None)
            praw = [float(mat.loc[code[a], code[b]]) for a, b in pairs]
            adj = mc.adjust(praw, "bonferroni", alpha)[0] if method == "dunn" else praw
            rank_sum = pd.DataFrame(stats.rankdata(wide.to_numpy(float), axis=1), columns=names).sum()
            for (a, b), p in zip(pairs, adj):
                d = float(rank_sum[a] - rank_sum[b])
                rows.append([label(a, b), -d if swap else d, yes_no(p < alpha), stars(p), float(p)])
                comps.append({"a": a, "b": b, "p": float(p)})
            cols = [mc_title(method), tr("順位和の差", "Rank sum diff."), sig_h, sum_h,
                    tr("補正後 P 値", "Adjusted P Value") if method == "dunn" else tr("個別の P 値", "Individual P Value")]
            notes.append(tr("Friedman 検定のあとの Dunn の検定は、行ごとにつけた順位の和の差を使います。補正後の P 値は、個別の P 値に比較の数を掛けたものです(1 を超えたら 1)。",
                            "Dunn's test after the Friedman test uses the differences between rank sums (ranks assigned within each row). The adjusted P value is the individual P value multiplied by the number of comparisons (capped at 1)."))
            methods.append(f"scikit_posthocs.posthoc_siegel_friedman(p_adjust=None) — {lib('scikit-posthocs')}")
            ref += ["dunn", "siegel"]
        sections += mc_section(method, cols, rows, alpha)

    return {"title": title, "sections": sections, "notes": notes, "methods": methods,
            "references": refs(*ref), "comparisons": comps}


# --------------------------------------------------------------------------- two factors
DESIGNS = {
    "rows_within": ("各行が別の時点(反復)で、対応する値は 1 つの副列に縦に並ぶ",
                    "Each row represents a different time point, so matched values are stacked into a subcolumn."),
    "groups_within": ("各列が別の反復で、対応する値は 1 つの行に横に並ぶ",
                      "Each column represents a different repeat, so matched values are spread across a row."),
    "both_within": ("両方の要因が反復測定", "Repeated measures by both factors."),
}


def rm_two_way(table: dict, opt: dict) -> dict:
    if opt.get("missing") == "mixed":
        try:
            return rm_two_way(table, {**opt, "missing": "refuse", "drop_incomplete": False})
        except MissingValues:
            return _mixed_two_way(table, opt)
    df = to_long(table)
    if df.empty:
        raise TableError(tr("データがありません。", "There are no data."))
    design = opt.get("design", "rows_within")
    if design not in DESIGNS:
        raise TableError(tr(f"未対応のデザインです: {design}", f"Unknown design: {design}"))
    row_ids = sorted(df["row"].unique())
    grp_ids = sorted(df["group_idx"].unique())
    if len(row_ids) < 2 or len(grp_ids) < 2:
        raise TableError(tr("二元配置には 2 行以上・2 列以上が必要です。", "Two-way ANOVA needs at least two rows and two columns."))
    row_name = {i: df.loc[df["row"] == i, "row_label"].iloc[0] or tr(f"行 {i + 1}", f"Row {i + 1}") for i in row_ids}
    grp_name = {j: df.loc[df["group_idx"] == j, "group"].iloc[0] for j in grp_ids}
    row_factor = opt.get("row_factor") or tr("行の要因", "Row Factor")
    col_factor = opt.get("col_factor") or tr("列の要因", "Column Factor")
    df = df.assign(A=[f"r{i}" for i in df["row"]], B=[f"g{j}" for j in df["group_idx"]])
    drop = bool(opt.get("drop_incomplete"))
    rep_txt = lambda k: tr(f"副列 {k + 1}", f"subcolumn {k + 1}")  # noqa: E731
    if design == "rows_within":
        df = df.assign(subject=[f"g{j}_s{k}" for j, k in zip(df["group_idx"], df["rep"])])
        df, dropped = _complete(df, "subject", ["A"], len(row_ids), drop,
                                lambda s: f"{grp_name[int(s[1:].split('_s')[0])]}: {rep_txt(int(s.split('_s')[1]))}")
        within, between = "A", "B"
    elif design == "groups_within":
        df = df.assign(subject=[f"r{i}_s{k}" for i, k in zip(df["row"], df["rep"])])
        df, dropped = _complete(df, "subject", ["B"], len(grp_ids), drop,
                                lambda s: f"{row_name[int(s[1:].split('_s')[0])]}: {rep_txt(int(s.split('_s')[1]))}")
        within, between = "B", "A"
    else:
        df = df.assign(subject=[f"s{k}" for k in df["rep"]])
        df, dropped = _complete(df, "subject", ["A", "B"], len(row_ids) * len(grp_ids), drop, lambda s: rep_txt(int(s[1:])))
        within, between = None, None
    assume = opt.get("sphericity", "gg") == "assumed"
    alpha = 1 - conf_of(opt)
    item, val = tr("項目", "Item"), tr("値", "Value")
    P = tr("P 値", "P value")
    notes = [tr(f"対応づけ: {DESIGNS[design][0]}。", f"Matching: {DESIGNS[design][1]}")]
    if dropped:
        notes.append(tr(f"欠損のある {dropped} 個体を除外しました。", f"{dropped} subject(s) with missing values were excluded."))
    label = {"A": row_factor, "B": col_factor}
    methods, ref = [], ["anova", "greenhouse", "pingouin"]
    cols = [tr("変動要因", "Source of Variation"), "SS", "DF", "MS", "F (DFn, DFd)", P, tr("P 値の要約", "P value summary"),
            tr("Geisser-Greenhouse のイプシロン", "Geisser-Greenhouse's epsilon")]
    rows = []

    def line(name, aov, i, df1, df2, repeated):
        p = _col(aov, i, "p_unc", "p-unc")
        eps = _col(aov, i, "eps") if repeated else None
        pgg = _col(aov, i, "p_GG_corr", "p-GG-corr") if repeated else None
        use_gg = repeated and not assume and pgg is not None and eps is not None and eps < 1
        e = float(eps) if use_gg else 1.0
        p_main = pgg if use_gg else p
        return [name, aov.loc[i, "SS"], aov.loc[i, df1], aov.loc[i, "MS"],
                f"F ({aov.loc[i, df1] * e:.4g}, {aov.loc[i, df2] * e:.4g}) = {aov.loc[i, 'F']:.4g}", p_main, stars(p_main),
                (float(eps) if eps is not None else 1.0) if repeated and not assume else None]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if design == "both_within":
            if df["subject"].nunique() < 2:
                raise TableError(tr("すべてのセルがそろった個体が 2 つ以上必要です。", "At least two subjects with every cell filled are needed."))
            aov = pg.rm_anova(df, dv="value", within=["A", "B"], subject="subject", correction=True, detailed=True).set_index("Source")
            rows = [line(tr("行の要因 x 列の要因", "Row Factor x Column Factor") if not (opt.get("row_factor") or opt.get("col_factor")) else f"{row_factor} x {col_factor}",
                         aov, "A * B", "ddof1", "ddof2", True),
                    line(row_factor, aov, "A", "ddof1", "ddof2", True), line(col_factor, aov, "B", "ddof1", "ddof2", True)]
            methods.append(f"pingouin.rm_anova(within=[rows, columns], correction=True) — {lib('pingouin')}")
            n_text = [[tr("個体の数", "Number of subjects"), df["subject"].nunique()]]
        else:
            per = df.groupby(between)["subject"].nunique()
            if (per < 2).any():
                raise TableError(tr("個体間の要因の各水準に、すべての測定がそろった個体が 2 つ以上必要です。",
                                    "Each level of the between-subjects factor needs at least two complete subjects."))
            aov = pg.mixed_anova(df, dv="value", within=within, subject="subject", between=between, correction=True).set_index("Source")
            rows = [line(f"{row_factor} x {col_factor}", aov, "Interaction", "DF1", "DF2", True),
                    line(label[within], aov, within, "DF1", "DF2", True), line(label[between], aov, between, "DF1", "DF2", False)]
            methods.append(f"pingouin.mixed_anova(correction=True) — {lib('pingouin')}")
            lv = grp_name if between == "B" else row_name
            n_text = [[tr(f"個体の数({lv[int(k[1:])]})", f"Number of subjects ({lv[int(k[1:])]})"), int(v)] for k, v in per.items()]
            notes.append(tr(f"反復測定の要因は「{label[within]}」、個体間の要因は「{label[between]}」です。",
                            f"The repeated-measures factor is \"{label[within]}\"; the between-subjects factor is \"{label[between]}\"."))
            if per.nunique() > 1:
                notes.append(tr("群によって個体の数が違うため、平方和はタイプ II です(pingouin の仕様。個体数がそろっていればタイプ III と同じ値)。",
                                "Group sizes differ, so the sums of squares are Type II (as computed by pingouin; identical to Type III when group sizes are equal)."))
    notes.append(tr("球面性を仮定しない場合、反復測定の要因と交互作用の P 値は Geisser-Greenhouse の補正後の値です。" if not assume else
                    "球面性を仮定しているため、P 値は補正していません。",
                    "Without the sphericity assumption, the P values of the repeated-measures factor and the interaction are Geisser-Greenhouse corrected." if not assume else
                    "Sphericity is assumed, so the P values are not corrected."))
    sections = [section(tr("分散分析表", "ANOVA table"), cols, rows),
                section(tr("データの要約", "Data summary"), [item, val], [
                    [tr("列(列の要因)の数", "Number of columns (Column Factor)"), len(grp_ids)],
                    [tr("行(行の要因)の数", "Number of rows (Row Factor)"), len(row_ids)], *n_text,
                    [tr("球面性を仮定?", "Assume sphericity?"), yes_no(assume)]])]

    comps = []
    compare = opt.get("compare", "none")
    model_error = opt.get("method") in ("tukey", "dunnett") or opt.get("error") == "model"
    if compare != "none" and model_error:
        # comparisons that use the error of the ANOVA model: estimated marginal means, computed in R
        method = opt.get("method") or "sidak"
        if method not in mc.CORRECTIONS and method not in ("tukey", "dunnett"):
            raise TableError(tr("未対応の多重比較の方法です。", "Unknown multiple comparisons method."))
        if method in ("tukey", "dunnett") and opt.get("family_scope", "per") == "all":
            raise TableError(tr("Tukey / Dunnett は「行(列)ごとに 1 つのファミリー」のときに使えます。", "Tukey and Dunnett are available with one family per row (or column)."))
        if method == "tukey" and opt.get("versus") == "control":
            raise TableError(tr("対照との比較には Dunnett(または Šidák など)を選んでください。", "Choose Dunnett (or Šídák etc.) to compare with a control."))
        job = rjobs.job_mixed_two_way(table, {**opt, "method": method}, complete=True)
        answer = rjobs.run(job)
        found = rjobs.pairs((answer.get("comparisons") or []), job["labels"], job["by"])
        by_family = method in ("tukey", "dunnett") or opt.get("family_scope", "per") != "all"
        extra, _ = _mixed_comparisons(found, {**opt, "method": method}, alpha, by_family, tr("行", "Row") if compare == "within_rows" else tr("列", "Column"))
        sections += extra
        if compare == "within_rows":
            comps = [{"row": f["where"], "a": f["a"], "b": f["b"], "p": float(f["p"] if method in ("tukey", "dunnett") else f["p_adj"])} for f in found]
        if job["model"] == "aov":
            notes.append(tr(
                "多重比較は、この分散分析のモデル(誤差の層つき)の推定値どうしを、R の emmeans で比べています。標準誤差と自由度は、分散分析の誤差項を組み合わせて求めています。",
                "Multiple comparisons are between the estimated marginal means of this ANOVA model (with its error strata), computed by emmeans in R; standard errors and degrees of freedom combine the ANOVA error terms."))
            methods.append(f"R: aov(value ~ row * column + Error(subject / (row * column))) + emmeans — {rbridge.lib('emmeans', 'mvtnorm')}")
            ref += ["emmeans"]
        else:
            notes.append(tr(
                "多重比較は、この分散分析と同じ結果になる混合モデル(個体が変量効果)の推定値どうしを、R の emmeans で比べています。"
                "同一個体内の比較には分散分析の残差が、別の個体どうしの比較には個体間と残差を合わせた分散が使われます。",
                "Multiple comparisons are between the estimated marginal means of the mixed model that reproduces this ANOVA (random subjects), computed by emmeans in R. "
                "Comparisons within subjects use the ANOVA residual; comparisons between different subjects use the between-subject and residual variance together."))
            methods.append(f"R: lmerTest::lmer(value ~ row * column + (1 | subject)) + emmeans — {rbridge.lib('lme4', 'lmerTest', 'emmeans')}")
            ref += ["lme4", "emmeans"]
        if method not in ("tukey", "dunnett"):
            methods.append(f"statsmodels multipletests — {lib('statsmodels')}")
            ref += mc.references(method)
        else:
            ref += ["tukey"] if method == "tukey" else ["dunnett"]
        if dropped:
            notes.append(tr("多重比較も、欠損のある個体を除いたデータで行っています。", "The comparisons also use the data without the subjects that have missing values."))
    elif compare != "none":
        method = opt.get("method") or "sidak"
        if method not in mc.CORRECTIONS:
            raise TableError(tr("多重比較は Bonferroni / Šidák / Holm-Šidák / Fisher の LSD / FDR に対応しています。",
                                "Multiple comparisons: Bonferroni, Šídák, Holm-Šídák, Fisher's LSD and FDR are available."))
        welch = opt.get("between_test", "student") == "welch"
        # comparing columns inside a row is paired when the column factor is the repeated one, and so on
        compared = "B" if compare == "within_rows" else "A"
        paired = design == "both_within" or within == compared
        fixed = "A" if compared == "B" else "B"
        fixed_ids = row_ids if fixed == "A" else grp_ids
        cmp_ids = grp_ids if compared == "B" else row_ids
        fname = row_name if fixed == "A" else grp_name
        cname = grp_name if compared == "B" else row_name
        pref_f, pref_c = ("r", "g") if fixed == "A" else ("g", "r")
        out = []
        ctrl_id = next((c for c in cmp_ids if cname[c] == opt.get("control")), cmp_ids[0])
        level_pairs = [(c, ctrl_id) for c in cmp_ids if c != ctrl_id] if opt.get("versus") == "control" else list(combinations(cmp_ids, 2))
        for f in fixed_ids:
            sub = df[df[fixed] == f"{pref_f}{f}"]
            for c1, c2 in level_pairs:
                x = sub[sub[compared] == f"{pref_c}{c1}"].set_index("subject")["value"]
                y = sub[sub[compared] == f"{pref_c}{c2}"].set_index("subject")["value"]
                if paired:
                    both = x.index.intersection(y.index)
                    xv, yv = x[both].to_numpy(float), y[both].to_numpy(float)
                    if len(both) < 2 or np.ptp(xv - yv) == 0:
                        raise TableError(tr(f"「{fname[f]}」の {cname[c1]} と {cname[c2]} は比較できません(対が足りないか、差がすべて同じです)。",
                                            f"{cname[c1]} and {cname[c2]} in \"{fname[f]}\" cannot be compared (too few pairs, or identical differences)."))
                    r = stats.ttest_rel(xv, yv)
                    diff = float(np.mean(xv - yv))
                else:
                    xv, yv = x.to_numpy(float), y.to_numpy(float)
                    if len(xv) < 2 or len(yv) < 2:
                        raise TableError(tr("対応のない比較には各群 2 つ以上の値が必要です。", "An unpaired comparison needs at least two values per group."))
                    r = stats.ttest_ind(xv, yv, equal_var=not welch)
                    diff = float(np.mean(xv) - np.mean(yv))
                out.append({"where": fname[f], "a": cname[c1], "b": cname[c2], "diff": diff, "test": r, "p": float(r.pvalue)})
        scope = opt.get("family_scope", "per")
        families = _adjust_families(out, method, alpha, None if scope == "all" else "where")
        conf_txt = pct(1 - alpha)
        mc_rows = []
        for r in out:
            ci = r["test"].confidence_interval(1 - r["ci_alpha"]) if r["ci_alpha"] else None
            mc_rows.append([r["where"], f"{r['a']} vs. {r['b']}", r["diff"], ci.low if ci else None, ci.high if ci else None,
                            yes_no(r["p_adj"] < alpha), stars(r["p_adj"]), r["p_adj"]])
        where = tr("行", "Row") if fixed == "A" else tr("列", "Column")
        sections += mc_section(method, [where, mc_title(method), tr("平均の差", "Mean Diff."),
                                        tr(f"差の {conf_txt} CI 下限", f"{conf_txt} CI of diff., lower"),
                                        tr(f"差の {conf_txt} CI 上限", f"{conf_txt} CI of diff., upper"),
                                        tr("有意?", "Significant?"), tr("要約", "Summary"), mc.p_header(method)], mc_rows, alpha, families)
        kind = tr("対応のある t 検定", "paired t tests") if paired else (tr("Welch の t 検定", "Welch t tests") if welch else tr("対応のない t 検定", "unpaired t tests"))
        notes.append(tr(
            f"多重比較は組ごとの{kind}に補正をかけたものです。反復測定の分散分析のプールした誤差項で比べる方法もありますが、"
            "それを計算できる Python パッケージがないため、このアプリは誤差項をプールしません。そのため P 値は、プールした誤差項を使うソフトと一致しません。",
            f"Multiple comparisons are separate {kind} with a correction. The comparisons can also be made with the pooled error term of the repeated-measures ANOVA; "
            "no Python package computes that, so this app does not pool the error term and its P values differ from those of software that does."))
        fn = "ttest_rel" if paired else f"ttest_ind(equal_var={not welch})"
        methods.append(f"scipy.stats.{fn} + statsmodels multipletests — {lib('scipy')}, {lib('statsmodels')}")
        ref += ["student"] + (["welch_t"] if (welch and not paired) else []) + mc.references(method)
        if compare == "within_rows":
            comps = [{"row": r["where"], "a": r["a"], "b": r["b"], "p": r["p_adj"]} for r in out]

    return {"title": tr("反復測定の二元配置分散分析", "Two-way RM ANOVA"), "sections": sections, "notes": notes, "methods": methods,
            "references": refs(*ref), "comparisons": comps}


# --------------------------------------------------------------------------- mixed-effects model (R)
def _mixed_comparisons(found: list[dict], opt: dict, alpha: float, by_family: bool, where_h: str | None):
    """The comparison table of a mixed model; P values were adjusted in R (Tukey, Dunnett) or are adjusted here."""
    method = opt.get("method") or "sidak"
    conf_txt = pct(1 - alpha)
    in_r = method in ("tukey", "dunnett")
    if not in_r:
        rjobs.adjust_pairs(found, method, alpha, by_family)
    rows = []
    for f in found:
        p = f["p"] if in_r else f["p_adj"]
        ci = in_r or method == "lsd"  # Fisher's LSD: the uncorrected CI computed by emmeans
        row = [f"{f['a']} vs. {f['b']}", f["diff"], f.get("lo") if ci else None, f.get("hi") if ci else None, yes_no(p < alpha), stars(p), float(p)]
        rows.append(([f["where"]] if where_h else []) + row)
    cols = ([where_h] if where_h else []) + [mc_title(method), tr("平均の差", "Mean Diff."), tr(f"差の {conf_txt} CI 下限", f"{conf_txt} CI of diff., lower"),
                                             tr(f"差の {conf_txt} CI 上限", f"{conf_txt} CI of diff., upper"), tr("有意?", "Significant?"), tr("要約", "Summary"),
                                             tr("補正後 P 値", "Adjusted P Value") if in_r else mc.p_header(method)]
    families = len({f["where"] for f in found}) if by_family else 1
    return mc_section(method, cols, rows, alpha, families), method


def _mixed_one_way(table: dict, opt: dict, names: list[str], n_missing: int) -> dict:
    compare = opt.get("compare", "none")
    method = opt.get("method") or "sidak"
    if compare != "none" and method in ("tukey", "dunnett") and (method == "tukey") != (compare == "all"):
        raise TableError(tr("Tukey はすべての組の比較、Dunnett は対照との比較に使います。", "Tukey's test compares every pair; Dunnett's test compares with a control."))
    job = rjobs.job_mixed_one_way(table, {**opt, "method": method})
    out = rjobs.run(job)
    alpha = 1 - conf_of(opt)
    sections = rjobs.mixed_sections(out, {"cond": tr("処置(列間)", "Treatment (between columns)")}, n_missing)
    notes = [tr(*rjobs.mixed_note(rjobs.MIXED_NOTE, opt))]
    comps = []
    if compare != "none":
        found = rjobs.pairs(out.get("comparisons") or [], job["labels"])
        extra, method = _mixed_comparisons(found, {**opt, "method": method}, alpha, False, None)
        sections += extra
        comps = [{"a": f["a"], "b": f["b"], "p": float(f["p"] if method in ("tukey", "dunnett") else f["p_adj"])} for f in found]
        notes.append(tr("多重比較は、混合効果モデルの推定値(emmeans)どうしの比較です。", "Multiple comparisons are between the estimated marginal means of the mixed model (emmeans)."))
    if out.get("singular"):
        notes.append(tr("個体の分散が 0 と推定されました(特異なあてはめ)。結果の解釈に注意してください。", "The subject variance was estimated as zero (singular fit); interpret the results with care."))
    return {"title": tr("混合効果モデル(反復測定・欠損あり)", "Mixed-effects analysis"), "sections": sections, "notes": notes,
            "methods": [f"R: lmerTest::lmer(value ~ treatment + (1 | subject), REML) + anova(type = 3, ddf = '{rjobs.ddf_of(opt)}') + ranova + emmeans — {rbridge.lib('lme4', 'lmerTest', 'emmeans')}"],
            "references": refs("lme4", "lmertest", "emmeans"), "comparisons": comps}


def _mixed_two_way(table: dict, opt: dict) -> dict:
    df = to_long(table)
    method = opt.get("method") or "sidak"
    job = rjobs.job_mixed_two_way(table, {**opt, "method": method})
    out = rjobs.run(job)
    alpha = 1 - conf_of(opt)
    row_factor = opt.get("row_factor") or tr("行の要因", "Row Factor")
    col_factor = opt.get("col_factor") or tr("列の要因", "Column Factor")
    n_cells = df["row"].nunique() * df["group_idx"].nunique() * int(table.get("nrep", 1))
    sections = rjobs.mixed_sections(out, {"rowf": row_factor, "colf": col_factor, "rowf:colf": f"{row_factor} x {col_factor}"}, int(n_cells - len(df)))
    notes = [tr(*rjobs.mixed_note(rjobs.MIXED_NOTE_BOTH if opt.get("design") == "both_within" else rjobs.MIXED_NOTE, opt))]
    comps = []
    compare = opt.get("compare", "none")
    if compare != "none":
        found = rjobs.pairs(out.get("comparisons") or [], job["labels"], job["by"])
        by_family = method in ("tukey", "dunnett") or opt.get("family_scope", "per") != "all"
        extra, method = _mixed_comparisons(found, {**opt, "method": method}, alpha, by_family, tr("行", "Row") if compare == "within_rows" else tr("列", "Column"))
        sections += extra
        if compare == "within_rows":
            comps = [{"row": f["where"], "a": f["a"], "b": f["b"], "p": float(f["p"] if method in ("tukey", "dunnett") else f["p_adj"])} for f in found]
        notes.append(tr("多重比較は、混合効果モデルの推定値(emmeans)どうしの比較です。", "Multiple comparisons are between the estimated marginal means of the mixed model (emmeans)."))
    if out.get("singular"):
        notes.append(tr("変量効果の分散の一部が 0 と推定されました(特異なあてはめ)。この場合、結果は反復測定の分散分析と一致しません。解釈に注意してください。",
                        "Some random-effect variance was estimated as zero (singular fit). The results then differ from repeated measures ANOVA; interpret them with care."))
    notes.append(tr("欠損値の数は、表の副列の数をもとに数えています(副列の数が群によって違う場合は多めに出ます)。",
                    "Missing values are counted from the number of subcolumns in the table (the count is too high when groups have different numbers of subjects)."))
    return {"title": tr("混合効果モデル(反復測定の二元配置・欠損あり)", "Mixed-effects analysis (two-way)"), "sections": sections, "notes": notes,
            "methods": [("R: lmerTest::lmer(value ~ row * column + (1 | subject) + (1 | subject:row) + (1 | subject:column), REML)" if opt.get("design") == "both_within"
                         else "R: lmerTest::lmer(value ~ row * column + (1 | subject), REML)")
                        + f" + anova(type = 3, ddf = '{rjobs.ddf_of(opt)}') + ranova + emmeans — {rbridge.lib('lme4', 'lmerTest', 'emmeans')}"],
            "references": refs("lme4", "lmertest", "emmeans"), "comparisons": comps}
