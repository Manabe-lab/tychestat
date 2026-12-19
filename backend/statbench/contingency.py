"""Contingency tables and Parts-of-whole tables.

Every test and confidence interval comes from scipy / statsmodels.
Where a method is in no Python library, the nearest library method is used and the
result says so (such a method is never re-coded here).

Table layout: rows = groups (exposure / treatment / disease state), columns =
outcomes, each cell a count. values[row][col][0].
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import stats
from scipy.stats.contingency import odds_ratio
from statsmodels.stats.contingency_tables import Table, Table2x2
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

from .column import conf_of, pct, yes_no
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError, _num

FISHER_RXC_SECONDS = 30  # R x C Fisher exact test: give up (and say so) when R needs longer

REFS = {
    "fisher": "Fisher RA (1922) On the interpretation of chi square from contingency tables, and the calculation of P. J R Stat Soc 85:87-94.",
    "pearson": "Pearson K (1900) On the criterion that a given system of deviations from the probable ... Philos Mag 50:157-175.",
    "yates": "Yates F (1934) Contingency tables involving small numbers and the chi-square test. Suppl J R Stat Soc 1:217-235.",
    "trend": "Agresti A (2013) Categorical Data Analysis, 3rd ed. Wiley, Hoboken (section 3.4.1, linear-by-linear association).",
    "koopman": "Koopman PAR (1984) Confidence intervals for the ratio of two binomial proportions. Biometrics 40:513-517.",
    "katz": "Katz D, Baptista J, Azen SP, Pike MC (1978) Obtaining confidence intervals for the risk ratio in cohort studies. Biometrics 34:469-474.",
    "newcombe": "Newcombe RG (1998) Interval estimation for the difference between independent proportions: comparison of eleven methods. Stat Med 17:873-890.",
    "woolf": "Woolf B (1955) On estimating the relation between blood group and disease. Ann Hum Genet 19:251-253.",
    "cornfield": "Cornfield J (1956) A statistical problem arising from retrospective studies. Proc Third Berkeley Symp Math Stat Prob 4:135-148.",
    "wilson": "Wilson EB (1927) Probable inference, the law of succession, and statistical inference. J Am Stat Assoc 22:209-212.",
    "jeffreys": "Brown LD, Cai TT, DasGupta A (2001) Interval estimation for a binomial proportion. Stat Sci 16:101-133.",
    "clopper": "Clopper CJ, Pearson ES (1934) The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika 26:404-413.",
    "binomial": "Conover WJ (1999) Practical Nonparametric Statistics, 3rd ed. Wiley, New York (binomial test).",
}

PROP_CI = {"wilson": ("wilson", "Wilson"), "clopper": ("beta", "Clopper-Pearson")}
PROP_CI["jeffreys"] = ("jeffreys", "Jeffreys")  # the equal-tailed interval of the Beta(k + 1/2, n - k + 1/2) posterior
PROP_REF = {"wilson": "wilson", "beta": "clopper", "jeffreys": "jeffreys"}  # statsmodels method -> reference
RR_CI = {"koopman": ("score", "Koopman asymptotic score"), "katz": ("log", "Katz (log)")}
OR_CI = {"woolf": "Woolf (logit)", "exact": "conditional exact (Cornfield)"}


def _refs(*keys):
    return [REFS[k] for k in keys if k in REFS]


def counts(table: dict) -> tuple[np.ndarray, list[str], list[str]]:
    """The counts as a rows x columns array, with the row and column titles. Empty rows / columns are dropped."""
    groups = [str(g) for g in table.get("groups", [])]
    labels = table.get("rowLabels") or []
    rows, names = [], []
    for i, row in enumerate(table.get("values", [])):
        cells = []
        for j in range(len(groups)):
            cell = row[j] if j < len(row) else []
            raw = cell[0] if cell else None
            if isinstance(raw, str) and raw.strip().endswith("*"):
                raw = None  # excluded value
            cells.append(_num(raw))
        if all(c is None for c in cells):
            continue
        rows.append(cells)
        names.append(str(labels[i]) if i < len(labels) and str(labels[i]).strip() else tr(f"行 {i + 1}", f"Row {i + 1}"))
    if not rows:
        raise TableError(tr("データがありません。", "There are no data."))
    m = np.array([[np.nan if c is None else c for c in r] for r in rows], dtype=float)
    keep = ~np.all(np.isnan(m), axis=0)
    m, cols = m[:, keep], [g or tr(f"列 {j + 1}", f"Column {j + 1}") for g, k in zip(groups, keep) if k]
    if np.isnan(m).any():
        raise TableError(tr("空いているセルがあります。すべてのセルに数(0 も可)を入れてください。", "Some cells are empty. Enter a count (0 is allowed) in every cell."))
    if (m < 0).any() or (m != np.round(m)).any():
        raise TableError(tr("分割表には、0 以上の整数(人数・個数)を入れてください。割合や平均は使えません。",
                            "A contingency table holds counts: whole numbers of 0 or more. Do not enter percentages or means."))
    return m.astype(int), names, cols


def contingency(table: dict, opt: dict) -> dict:
    m, rnames, cnames = counts(table)
    r, c = m.shape
    if r < 2 or c < 2:
        raise TableError(tr("分割表の解析には 2 行以上・2 列以上が必要です。", "The analysis needs at least two rows and two columns."))
    if (m.sum(axis=1) == 0).any() or (m.sum(axis=0) == 0).any():
        raise TableError(tr("合計が 0 の行または列があります。", "A row or column adds up to zero."))
    conf = conf_of(opt)
    one_sided = opt.get("sided") == "one"
    is2 = (r, c) == (2, 2)
    test = opt.get("test", "fisher")
    item, val = tr("項目", "Item"), tr("値", "Value")
    P = tr("P 値", "P value")
    notes, methods, keys = [], [], []
    sections = []

    if test == "trend" and (min(r, c) != 2 or is2):
        test = "chi2"
        notes.append(tr("傾向の χ² 検定は、2 列で 3 行以上(または 2 行で 3 列以上)の表に使えます。通常の χ² 検定を行いました。",
                        "The chi-square test for trend needs two columns and three or more rows (or the transpose). The ordinary chi-square test was done."))
    fisher_rxc = None
    if test == "fisher" and not is2 and m.sum() <= 1_000_000:
        # Fisher's exact test on any R x C table. No established Python library computes it
        # exactly, so R's fisher.test is used when R is installed.
        from . import rbridge
        if rbridge.capabilities()["base"]:
            import pandas as pd
            rr, cc = np.indices(m.shape)
            data = pd.DataFrame({"r": rr.T.ravel() + 1, "c": cc.T.ravel() + 1, "n": m.T.ravel().astype(int)})
            try:
                fisher_rxc = float(rbridge.run(rbridge.FISHER_RXC, data, timeout=FISHER_RXC_SECONDS)["p"])
            except TableError:  # too many tables to enumerate: R runs out of workspace or time
                notes.append(tr(f"この表は大きすぎて、Fisher の正確検定を計算できませんでした(R の fisher.test が {FISHER_RXC_SECONDS} 秒以内に終わらないか、作業領域が足りません)。χ² 検定を行いました。",
                                f"This table is too large for Fisher's exact test (R's fisher.test did not finish in {FISHER_RXC_SECONDS} seconds or ran out of workspace); the chi-square test was done."))
                test = "chi2"
        else:
            notes.append(tr("2×2 より大きい表の Fisher の正確検定には R が必要です(この PC では見つかりませんでした)。χ² 検定を行いました。",
                            "Fisher's exact test for tables larger than 2x2 needs R, which was not found on this computer; the chi-square test was done."))
            test = "chi2"
    if test == "yates" and not is2:
        notes.append(tr("Yates の補正は 2×2 の表だけです。χ² 検定を行いました。", "Yates' correction is for 2x2 tables only; the chi-square test was done."))
        test = "chi2"
    if test == "fisher" and m.sum() > 1_000_000:
        notes.append(tr("合計が 1,000,000 を超えるため、Fisher の検定の代わりに χ² 検定を行いました。",
                        "The total exceeds 1,000,000, so the chi-square test was done instead of Fisher's test."))
        test = "chi2"

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if test == "fisher" and fisher_rxc is not None:
            p = fisher_rxc
            rows += [[tr("検定", "Test"), tr(f"Fisher の正確検定({r}×{c} の表)", f"Fisher's exact test ({r}x{c} table)")]]
            methods.append(f"R: stats::fisher.test — {rbridge.capabilities()['version']}")
            keys.append("fisher")
            notes.append(tr("2×2 より大きい表の Fisher の正確検定は R の fisher.test(ネットワーク法)で計算しています。片側の P 値はありません。",
                            "Fisher's exact test for a table larger than 2x2 is computed by R's fisher.test (network algorithm). There is no one-tailed P value."))
        elif test == "fisher":
            res2 = stats.fisher_exact(m, alternative="two-sided")
            if one_sided:  # in the direction the data went
                alt = "greater" if m[0, 0] * m[1, 1] >= m[0, 1] * m[1, 0] else "less"
                p = float(stats.fisher_exact(m, alternative=alt).pvalue)
            else:
                p = float(res2.pvalue)
            rows += [[tr("検定", "Test"), tr("Fisher の正確検定", "Fisher's exact test")]]
            methods.append(f"scipy.stats.fisher_exact — {lib('scipy')}")
            keys.append("fisher")
        elif test == "trend":
            mm = m if c == 2 else m.T
            res = Table(mm, shift_zeros=False).test_ordinal_association(row_scores=np.arange(1, mm.shape[0] + 1, dtype=float), col_scores=np.array([0.0, 1.0]))
            chi2 = float(res.zscore) ** 2
            p2 = float(res.pvalue)
            p = p2 / 2 if one_sided else p2
            rows += [[tr("検定", "Test"), tr("傾向の χ² 検定(linear-by-linear)", "Chi-square test for trend (linear-by-linear)")],
                     [tr("χ², df", "Chi-square, df"), f"{chi2:.4g}, 1"]]
            methods.append(f"statsmodels.stats.contingency_tables.Table.test_ordinal_association — {lib('statsmodels')}")
            keys.append("trend")
            notes.append(tr(f"傾向の検定は、{'行' if c == 2 else '列'}の順番(1, 2, 3 …)を得点として、"
                            f"{'左の列' if c == 2 else '上の行'}の割合の直線的な傾向を調べます。statsmodels の linear-by-linear 統計量で、"
                            "R prop.trend.test の Cochran-Armitage 統計量の (N−1)/N 倍です(N は総数。P はごくわずかに大きくなります)。",
                            f"The test for trend scores the {'rows' if c == 2 else 'columns'} 1, 2, 3 ... in order and tests a linear trend in the fraction in the "
                            f"{'left column' if c == 2 else 'top row'}. It is statsmodels' linear-by-linear statistic, (N-1)/N times the Cochran-Armitage "
                            "statistic of R prop.trend.test (N = total; the P value is very slightly larger)."))
            # the ordinary chi-square as well
            ch = stats.chi2_contingency(m, correction=False)
            extra = [[tr("χ² 検定(独立性)", "Chi-square test (independence)"), ""], [tr("χ², df", "Chi-square, df"), f"{ch.statistic:.4g}, {ch.dof}"], [P, float(ch.pvalue)]]
        else:
            yates = test == "yates"
            ch = stats.chi2_contingency(m, correction=yates)
            p2 = float(ch.pvalue)
            p = p2 / 2 if one_sided else p2
            rows += [[tr("検定", "Test"), tr("Yates の連続補正つき χ² 検定", "Chi-square with Yates' continuity correction") if yates else tr("χ² 検定", "Chi-square")],
                     [tr("χ², df", "Chi-square, df"), f"{ch.statistic:.4g}, {ch.dof}"]]
            if is2 and not yates:
                rows.append([tr("z", "z"), f"{math.sqrt(ch.statistic):.4g}"])
            methods.append(f"scipy.stats.chi2_contingency(correction={yates}) — {lib('scipy')}")
            keys += ["pearson"] + (["yates"] if yates else [])
            if (ch.expected_freq < 5).any():
                notes.append(tr("期待度数が 5 未満のセルがあり、χ² 検定の近似は不正確かもしれません。2×2 の表なら Fisher の正確検定を使ってください。",
                                "Some expected counts are below 5, so the chi-square approximation may be inaccurate. For a 2x2 table use Fisher's exact test."))
    rows += [[P, p], [tr("P 値の要約", "P value summary"), stars(p)],
             [tr("片側 / 両側?", "One- or two-sided"), tr("片側", "One-sided") if one_sided else tr("両側", "Two-sided")],
             [tr("統計的に有意 (P < 0.05)?", "Statistically significant (P < 0.05)?"), yes_no(p < 0.05)]]
    if one_sided and test != "fisher":
        notes.append(tr("χ² 検定の片側 P 値は両側 P 値の半分です。", "The one-sided P value of a chi-square test is half the two-sided value."))
    main = section(tr("P 値と統計的有意性", "P value and statistical significance"), [item, val], rows)
    sections = [main] + ([section(tr("χ² 検定(独立性)", "Chi-square test (independence)"), [item, val], extra[1:])] if test == "trend" else [])

    # ------------------------------------------------------------ effect sizes (2x2 only)
    effects = set(opt.get("effects") or [])
    if effects and not is2:
        notes.append(tr("相対危険度・オッズ比などは 2×2 の表だけで計算します。", "Relative risk, odds ratio and the like are computed only for 2x2 tables."))
    if is2 and effects:
        a, b, cc, d = (int(x) for x in m.ravel())
        lo_h, hi_h = tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")
        cols = [tr("効果の大きさ", "Effect size"), val, lo_h, hi_h]
        er = []
        alpha = 1 - conf
        r1, r2 = rnames
        o1 = cnames[0]
        p1, p2_ = a / (a + b), cc / (cc + d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if "diff" in effects:
                lo, hi = confint_proportions_2indep(a, a + b, cc, cc + d, method="newcomb", compare="diff", alpha=alpha)
                diff = p1 - p2_
                er.append([tr(f"割合の差(寄与危険度)「{o1}」: {r1} − {r2}", f"Difference between proportions (attributable risk), '{o1}': {r1} - {r2}"), diff, lo, hi])
                nnt = 1 / diff if diff else math.inf
                nlo, nhi = sorted([1 / lo if lo else math.inf, 1 / hi if hi else math.inf])
                er.append([tr("NNT(差の逆数)", "Number needed to treat (NNT)"), nnt, nlo if not (lo < 0 < hi) else None, nhi if not (lo < 0 < hi) else None])
                if lo < 0 < hi:
                    notes.append(tr("差の信頼区間が 0 をまたぐため、NNT の信頼区間は一続きの区間になりません(表示しません)。",
                                    "The CI of the difference includes zero, so the CI of the NNT is not a single interval (not shown)."))
                methods.append(f"statsmodels.stats.proportion.confint_proportions_2indep(method='newcomb', compare='diff') — {lib('statsmodels')}")
                notes.append(tr("割合の差の信頼区間は Newcombe/Wilson のスコア法(連続補正なし)です。連続補正つきのものは Python のライブラリにないため、補正なしの方法を使っています。",
                                "The CI of the difference uses the Newcombe/Wilson score method without continuity correction. No Python library has the variant with the correction, so the uncorrected method is used."))
                keys.append("newcombe")
            if "rr" in effects:
                meth = opt.get("rr_ci", "koopman")
                sm, label = RR_CI.get(meth, RR_CI["koopman"])
                aa, bb, c2, dd = (a, b, cc, d)
                if sm == "log" and 0 in (a, b, cc, d):
                    aa, bb, c2, dd = a + .5, b + .5, cc + .5, d + .5
                    notes.append(tr("0 のセルがあるため、Katz の方法ではすべてのセルに 0.5 を足しました。", "A cell is zero, so 0.5 was added to every cell for Katz's method."))
                rr = (aa / (aa + bb)) / (c2 / (c2 + dd)) if c2 else math.inf
                lo, hi = confint_proportions_2indep(aa, aa + bb, c2, c2 + dd, method=sm, compare="ratio", alpha=alpha, correction=False)
                er.append([tr(f"相対危険度「{o1}」: {r1} / {r2}", f"Relative risk, '{o1}': {r1} / {r2}"), rr, lo, hi])
                er.append([tr("相対危険度の逆数", "Reciprocal of relative risk"), 1 / rr if rr else math.inf, 1 / hi if hi else math.inf, 1 / lo if lo else math.inf])
                methods.append(f"statsmodels.stats.proportion.confint_proportions_2indep(method='{sm}', compare='ratio', correction=False) — {lib('statsmodels')}")
                keys.append("koopman" if sm == "score" else "katz")
            if "or" in effects:
                meth = opt.get("or_ci", "woolf")
                if meth == "exact":
                    res = odds_ratio(m, kind="conditional")
                    ci = res.confidence_interval(confidence_level=conf)
                    orv, lo, hi = float(res.statistic), float(ci.low), float(ci.high)
                    label = tr("オッズ比(条件付き最尤推定)", "Odds ratio (conditional MLE)")
                    methods.append(f"scipy.stats.contingency.odds_ratio(kind='conditional') — {lib('scipy')}")
                    keys.append("cornfield")
                else:
                    mm = m + 0.5 if 0 in (a, b, cc, d) else m
                    if mm is not m:
                        notes.append(tr("0 のセルがあるため、Woolf の方法ではすべてのセルに 0.5 を足しました。", "A cell is zero, so 0.5 was added to every cell for Woolf's method."))
                    t22 = Table2x2(mm)
                    orv = float(t22.oddsratio)
                    lo, hi = (float(x) for x in t22.oddsratio_confint(alpha=alpha))
                    label = tr("オッズ比", "Odds ratio")
                    methods.append(f"statsmodels.stats.contingency_tables.Table2x2.oddsratio / oddsratio_confint — {lib('statsmodels')}")
                    keys.append("woolf")
                er.append([label, orv, lo, hi])
                er.append([tr("オッズ比の逆数", "Reciprocal of odds ratio"), 1 / orv if orv else math.inf, 1 / hi if hi else math.inf, 1 / lo if lo else math.inf])
                if meth != "exact":
                    notes.append(tr("オッズ比の信頼区間は Woolf の logit 法です。Baptista-Pike 法は Python のライブラリにありません。",
                                    "The CI of the odds ratio uses Woolf's logit method. The Baptista-Pike method is not in any Python library."))
            if "diag" in effects:
                pm, plabel = PROP_CI.get(opt.get("prop_ci", "wilson"), PROP_CI["wilson"])

                def prop(k, n):
                    lo, hi = proportion_confint(k, n, alpha=alpha, method=pm) if n else (math.nan, math.nan)
                    return [k / n if n else math.nan, float(lo), float(hi)]
                sens, spec = prop(a, a + b), prop(d, cc + d)
                er += [[tr("感度", "Sensitivity"), *sens], [tr("特異度", "Specificity"), *spec],
                       [tr("陽性的中率", "Positive predictive value"), *prop(a, a + cc)], [tr("陰性的中率", "Negative predictive value"), *prop(d, b + d)],
                       [tr("尤度比", "Likelihood ratio"), sens[0] / (1 - spec[0]) if spec[0] != 1 else math.inf, None, None]]
                notes.append(tr(f"感度・特異度は、1 行目 ({r1}) を疾患あり、1 列目 ({o1}) を検査陽性として計算しています。信頼区間は {plabel} 法です"
                                f"{'(Wilson/Brown 法は、n が非常に小さいときだけ Wilson 法と違います)' if pm == 'wilson' else ''}。",
                                f"Sensitivity and specificity treat row 1 ({r1}) as diseased and column 1 ({o1}) as a positive test. CIs: {plabel} method"
                                f"{' (the Wilson/Brown method differs from Wilson only for very small n)' if pm == 'wilson' else ''}."))
                methods.append(f"statsmodels.stats.proportion.proportion_confint(method='{pm}') — {lib('statsmodels')}")
                keys.append(PROP_REF[pm])
        sections.append(section(tr("効果の大きさ", "Effect size"), cols, er))
        if {"rr", "diff"} & effects:
            notes.append(tr(f"危険度(リスク)は各行で「{o1}」の割合です。", f"The risk in each row is the fraction in column '{o1}'."))

    # ------------------------------------------------------------ data
    total = int(m.sum())
    pct_rows = [[rn, *[f"{100 * v / s:.1f}%" if s else "" for v in row], int(s)] for rn, row, s in zip(rnames, m, m.sum(axis=1))]
    sections.append(section(tr("行ごとの割合", "Percentage of row total"), ["", *cnames, tr("合計", "Total")], pct_rows))
    sections.append(section(tr("解析したデータ", "Data analyzed"), [item, val], [
        [tr("行の数", "Number of rows"), r], [tr("列の数", "Number of columns"), c], [tr("総数", "Total"), total]]))
    return {"title": tr("分割表の解析", "Contingency"), "sections": sections, "notes": notes, "methods": methods, "references": _refs(*keys)}


# ------------------------------------------------------------------------------ parts of whole
def fraction_of_total(table: dict, opt: dict) -> dict:
    """The "Fraction of total": each value divided by its column, row or grand total, with a CI."""
    m, rnames, cnames = _counts_any(table)
    by = opt.get("divide", "column")
    percent = opt.get("display", "fraction") == "percent"
    want_ci = bool(opt.get("ci", True))
    conf = conf_of(opt)
    pm, plabel = PROP_CI.get(opt.get("prop_ci", "wilson"), PROP_CI["wilson"])
    scale = 100 if percent else 1
    integral = bool(np.all(m == np.round(m)) and np.all(m >= 0))
    if want_ci and not integral:
        want_ci = False
    notes, methods = [], []
    sections = []
    tot = {"column": m.sum(axis=0, keepdims=True), "row": m.sum(axis=1, keepdims=True), "grand": np.full((1, 1), m.sum())}[by] if by in ("column", "row", "grand") else None
    if tot is None:
        raise TableError(tr("割る合計の指定が正しくありません。", "Unknown choice of total."))
    tot = np.broadcast_to(tot, m.shape)
    frac = np.divide(m, tot, out=np.full(m.shape, np.nan), where=tot != 0)
    unit = "%" if percent else ""
    head = tr("割合", "Fraction") if not percent else tr("百分率 (%)", "Percentage (%)")
    for j, cname in enumerate(cnames):
        rows = []
        for i, rn in enumerate(rnames):
            row = [rn, float(m[i, j]), frac[i, j] * scale]
            if want_ci:
                lo, hi = proportion_confint(int(m[i, j]), int(tot[i, j]), alpha=1 - conf, method=pm) if tot[i, j] else (math.nan, math.nan)
                row += [float(lo) * scale, float(hi) * scale]
            rows.append(row)
        cols = ["", tr("値", "Value"), head] + ([tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")] if want_ci else [])
        sections.append(section(cname, cols, rows))
    label = {"column": tr("列の合計", "column total"), "row": tr("行の合計", "row total"), "grand": tr("総計", "grand total")}[by]
    notes.append(tr(f"各値を{label}で割りました。", f"Each value was divided by its {label}."))
    if want_ci:
        notes.append(tr(f"信頼区間は {plabel} 法です(二項分布、値と合計が人数・個数であることが前提)。"
                        f"{'Wilson/Brown 法は、n が非常に小さいときだけ Wilson 法と違います。' if pm == 'wilson' else ''}",
                        f"CIs use the {plabel} method (binomial: values and totals must be counts)."
                        f"{' The Wilson/Brown method differs from Wilson only for very small n.' if pm == 'wilson' else ''}"))
        methods.append(f"statsmodels.stats.proportion.proportion_confint(method='{pm}') — {lib('statsmodels')}")
    elif opt.get("ci", True):
        notes.append(tr("整数でない値があるため、信頼区間は計算していません。", "Some values are not whole numbers, so no CIs were computed."))
    return {"title": tr("合計に対する割合", "Fraction of total"), "sections": sections, "notes": notes, "methods": methods,
            "references": _refs(PROP_REF[pm]) if want_ci else [], "unit": unit}


def count_frame(table: dict) -> tuple[np.ndarray, list[str], list[str]]:
    """Values as rows x data sets (blank = 0), without the rows and data sets that are entirely blank. Used by the notebook."""
    groups = [str(g) for g in table.get("groups", [])]
    labels = table.get("rowLabels") or []
    rows, names = [], []
    for i, row in enumerate(table.get("values", [])):
        cells = []
        for j in range(len(groups)):
            raw = row[j][0] if j < len(row) and row[j] else None
            cells.append(None if isinstance(raw, str) and raw.strip().endswith("*") else _num(raw))
        if all(c is None for c in cells):
            continue
        rows.append(cells)
        names.append(str(labels[i]) if i < len(labels) and str(labels[i]).strip() else tr(f"行 {i + 1}", f"Row {i + 1}"))
    if not rows:
        raise TableError(tr("データがありません。", "There are no data."))
    keep = [j for j in range(len(groups)) if any(r[j] is not None for r in rows)]
    m = np.array([[0.0 if r[j] is None else r[j] for j in keep] for r in rows])
    if np.all(m == np.round(m)):
        m = m.astype(int)
    return m, names, [groups[j] or tr(f"列 {j + 1}", f"Column {j + 1}") for j in keep]


def _counts_any(table: dict):
    """Like counts(), but values need not be whole numbers (Fraction of total works on any table without subcolumns)."""
    if int(table.get("nrep", 1) or 1) > 1:
        raise TableError(tr("副列のある表には使えません。", "This cannot be used on tables with subcolumns."))
    groups = [str(g) for g in table.get("groups", [])]
    labels = table.get("rowLabels") or []
    rows, names = [], []
    for i, row in enumerate(table.get("values", [])):
        cells = [_num(row[j][0] if j < len(row) and row[j] else None) for j in range(len(groups))]
        if all(c is None for c in cells):
            continue
        rows.append([0.0 if c is None else c for c in cells])
        names.append(str(labels[i]) if i < len(labels) and str(labels[i]).strip() else tr(f"行 {i + 1}", f"Row {i + 1}"))
    if not rows:
        raise TableError(tr("データがありません。", "There are no data."))
    m = np.array(rows, dtype=float)
    keep = np.any(m != 0, axis=0)
    return m[:, keep], names, [g for g, k in zip(groups, keep) if k]


def goodness_of_fit(table: dict, opt: dict) -> dict:
    """The "Compare observed distribution with expected": chi-square goodness of fit, or the binomial test for two rows."""
    m, rnames, cnames = counts(table)
    col = int(opt.get("column", 0) or 0)
    if not 0 <= col < m.shape[1]:
        col = 0
    obs = m[:, col].astype(int)
    k, n = len(obs), int(obs.sum())
    if k < 2 or n == 0:
        raise TableError(tr("2 つ以上の分類(行)と 1 以上の総数が必要です。", "At least two categories (rows) and a nonzero total are needed."))
    exp_in = opt.get("expected") or []
    try:
        exp = np.array([float(x) for x in exp_in[:k]], dtype=float)
    except (TypeError, ValueError):
        exp = np.array([])
    if len(exp) != k or not np.all(np.isfinite(exp)) or (exp < 0).any():
        raise TableError(tr("各行の期待値を入れてください。", "Enter the expected value for every row."))
    as_pct = opt.get("expected_as") == "percent"
    if as_pct:
        if abs(exp.sum() - 100) > 1e-6:
            raise TableError(tr(f"期待値(%)の合計が 100 になりません(現在 {exp.sum():g})。", f"The expected percentages must add up to 100 (now {exp.sum():g})."))
        exp_n = exp / 100 * n
    else:
        if abs(exp.sum() - n) > 1e-6 * max(1, n):
            raise TableError(tr(f"期待値の合計 ({exp.sum():g}) が観測値の合計 ({n}) と一致しません。", f"The expected values add up to {exp.sum():g}, not to the observed total ({n})."))
        exp_n = exp
    item, val = tr("項目", "Item"), tr("値", "Value")
    P = tr("P 値", "P value")
    test = opt.get("test", "binomial")
    notes, methods, keys = [], [], []
    rows = []
    if k == 2 and test == "binomial":
        p0 = exp_n[0] / n
        r2 = stats.binomtest(int(obs[0]), n, p0, alternative="two-sided")
        alt = "less" if obs[0] < exp_n[0] else "greater"
        r1 = stats.binomtest(int(obs[0]), n, p0, alternative=alt)
        rows += [[tr("検定", "Test"), tr("二項検定(正確検定)", "Binomial test (exact)")],
                 [tr("P 値(片側)", "P value (one-tailed)"), float(r1.pvalue)], [tr("P 値(両側)", "P value (two-tailed)"), float(r2.pvalue)],
                 [tr("P 値の要約", "P value summary"), stars(r2.pvalue)], [tr("統計的に有意 (P < 0.05)?", "Statistically significant (P < 0.05)?"), yes_no(r2.pvalue < 0.05)]]
        methods.append(f"scipy.stats.binomtest — {lib('scipy')}")
        notes.append(tr("両側 P 値は、観測値以下の確率をもつ結果をすべて足す方法です。要約と有意かどうかは両側 P 値で判定しています。",
                        "The two-tailed P value sums the probabilities of all outcomes no more likely than the observed one. The summary uses the two-tailed P value."))
        keys.append("binomial")
    else:
        if k == 2:
            notes.append(tr("2 行の表には二項検定(正確検定)が推奨されます。", "For two rows the binomial test (exact) is recommended."))
        if (exp_n == 0).any():
            raise TableError(tr("期待値が 0 の行があると χ² 検定はできません。", "The chi-square test is not possible when an expected value is zero."))
        r = stats.chisquare(obs, exp_n)
        rows += [[tr("検定", "Test"), tr("χ² 適合度検定", "Chi-square goodness of fit")], [tr("χ², df", "Chi-square, df"), f"{r.statistic:.4g}, {k - 1}"],
                 [P, float(r.pvalue)], [tr("P 値の要約", "P value summary"), stars(r.pvalue)],
                 [tr("統計的に有意 (P < 0.05)?", "Statistically significant (P < 0.05)?"), yes_no(r.pvalue < 0.05)]]
        methods.append(f"scipy.stats.chisquare — {lib('scipy')}")
        keys.append("pearson")
        notes.append(tr("連続補正は行いません。", "No continuity correction is applied."))
        if (exp_n < 5).any():
            notes.append(tr("期待値が 5 未満の行があり、χ² の近似は不正確かもしれません。", "Some expected values are below 5, so the chi-square approximation may be inaccurate."))
    data_rows = [[rn, int(o), float(e), float(o - e)] for rn, o, e in zip(rnames, obs, exp_n)]
    sections = [section(tr("観測値と期待値の比較", "Compare observed distribution with expected"), [item, val], rows),
                section(tr("データ", "Data"), ["", tr("観測値", "Observed #"), tr("期待値", "Expected #"), tr("観測 − 期待", "Observed - expected")], data_rows)]
    out = {"title": tr(f"観測分布と期待分布の比較: {cnames[col]}", f"Observed vs. expected: {cnames[col]}"), "sections": sections, "notes": notes,
           "methods": methods, "references": _refs(*keys)}
    if opt.get("bayes") and k == 2 and test == "binomial":  # Bayes factor of the binomial test: an added section, no other number changes
        from . import estimation
        estimation.binomial_bayes(out, int(obs[0]), n, float(exp_n[0] / n), rnames[0], opt)
    return out
