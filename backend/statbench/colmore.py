"""More column analyses: one sample t and Wilcoxon test, frequency distribution,
ROC curve, Bland-Altman method comparison, identify outliers, analyze a stack of P values.

Every test and interval comes from scipy / statsmodels / scikit-learn / scikit-posthocs. Results that
are drawn as a new graph (frequency distribution, ROC curve, Bland-Altman, ranked P values) carry
it as result["graph"] = {"table": <a data table>, "spec": <graph settings>}.
"""
from __future__ import annotations

import math
import warnings
from collections import Counter

import numpy as np
import scikit_posthocs as sp
from matplotlib import ticker
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.proportion import proportion_confint

from . import mc
from .column import conf_of, pct, signed_rank, signed_rank_one_sided, yes_no
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError, group_arrays, to_long

REFS = {
    "student": "Student (1908) The probable error of a mean. Biometrika 6:1-25.",
    "wilcoxon": "Wilcoxon F (1945) Individual comparisons by ranking methods. Biometrics Bulletin 1:80-83.",
    "pratt": "Pratt JW (1959) Remarks on zeros and ties in the Wilcoxon signed rank procedures. J Am Stat Assoc 54:655-667.",
    "roc": "Hanley JA, McNeil BJ (1982) The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143:29-36.",
    "bca": "Efron B (1987) Better bootstrap confidence intervals. J Am Stat Assoc 82:171-185.",
    "bland": "Bland JM, Altman DG (1986) Statistical methods for assessing agreement between two methods of clinical measurement. Lancet 327:307-310.",
    "grubbs": "Grubbs FE (1969) Procedures for detecting outlying observations in samples. Technometrics 11:1-21.",
    "wilson": "Wilson EB (1927) Probable inference, the law of succession, and statistical inference. J Am Stat Assoc 22:209-212.",
    "clopper": "Clopper CJ, Pearson ES (1934) The use of confidence or fiducial limits illustrated in the case of the binomial. Biometrika 26:404-413.",
    "sturges": "Sturges HA (1926) The choice of a class interval. J Am Stat Assoc 21:65-66.",
}

ITEM, VAL = ("項目", "Item"), ("値", "Value")


def _r(*keys):
    out = []
    for k in keys:
        if k in REFS:
            out.append(REFS[k])
        else:
            out += refs(k)
    return list(dict.fromkeys(out))


def _xy_table(x, ys: dict[str, list], x_title: str = "") -> dict:
    """An XY data table (one Y value per X) to graph a result."""
    names = list(ys)
    return {"type": "xy", "groups": names, "nrep": 1, "xTitle": x_title, "rowLabels": [repr(float(v)) for v in x],
            "values": [[[("" if ys[g][i] is None or not np.isfinite(ys[g][i]) else repr(float(ys[g][i])))] for g in names] for i in range(len(x))]}


# ------------------------------------------------------------------------------ one sample
def one_sample(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    if not data:
        raise TableError(tr("データがありません。", "There are no data."))
    try:
        mu = float(opt.get("mu", 0) or 0)
    except (TypeError, ValueError):
        raise TableError(tr("仮説の値は数で入れてください。", "The hypothetical value must be a number.")) from None
    test = opt.get("test", "t")
    conf = conf_of(opt)
    one_sided = opt.get("tails") == "one"
    item, val = tr(*ITEM), tr(*VAL)
    names = list(data)
    P = tr("P 値", "P value")
    notes, methods, keys = [], [], []
    cols = ["", *names]
    if test == "t":
        res = {g: stats.ttest_1samp(v, mu) for g, v in data.items() if len(v) >= 2}
        if not res:
            raise TableError(tr("各データセットに 2 つ以上の値が必要です。", "Each data set needs at least two values."))
        out = []
        for g in names:
            v = data[g]
            if g not in res:
                out.append([None] * 11)
                continue
            r = res[g]
            ci = r.confidence_interval(conf)
            p = float(r.pvalue) / 2 if one_sided else float(r.pvalue)
            out.append([mu, float(np.mean(v)), len(v), f"t={r.statistic:.4g}, df={r.df:g}", p, stars(p), yes_no(p < 0.05),
                        float(np.mean(v) - mu), float(np.std(v, ddof=1)), float(stats.sem(v)), f"{ci.low - mu:.4g} {tr('〜', 'to')} {ci.high - mu:.4g}"])
        labels = [tr("仮説の平均", "Theoretical mean"), tr("実際の平均", "Actual mean"), tr("値の数", "Number of values"), "t, df", P,
                  tr("P 値の要約", "P value summary"), tr("有意差あり (P < 0.05)?", "Significant (alpha=0.05)?"),
                  tr("差 (実際 − 仮説)", "Discrepancy"), "SD", "SEM", tr(f"差の {pct(conf)} 信頼区間", f"{pct(conf)} confidence interval of discrepancy")]
        body = [[lab, *[o[i] for o in out]] for i, lab in enumerate(labels)]
        title = tr("1 標本の t 検定", "One sample t test")
        methods.append(f"scipy.stats.ttest_1samp — {lib('scipy')}")
        keys.append("student")
        if one_sided:
            notes.append(tr("片側 P 値は両側 P 値の半分です(効果が予測した向きに出た場合)。", "The one-tailed P value is half the two-tailed value (assuming the effect went in the predicted direction)."))
    elif test == "lognormal":
        # lognormal one-sample t test: t test of log10(values) against log10(hypothetical geometric mean);
        # a zero or negative hypothetical value becomes 1.0
        if mu <= 0:
            notes.append(tr("仮説の値が 0 以下なので 1.0 として検定しています。", "The hypothetical value is zero or negative, so 1.0 was used."))
            mu = 1.0
        if any(np.any(v <= 0) for v in data.values()):
            raise TableError(tr("lognormal の検定は、0 以下の値があると計算できません。", "The lognormal test cannot be computed with zero or negative values."))
        res = {g: stats.ttest_1samp(np.log10(v), np.log10(mu)) for g, v in data.items() if len(v) >= 2}
        if not res:
            raise TableError(tr("各データセットに 2 つ以上の値が必要です。", "Each data set needs at least two values."))
        out = []
        for g in names:
            v = data[g]
            if g not in res:
                out.append([None] * 10)
                continue
            r = res[g]
            ci = r.confidence_interval(conf)
            p = float(r.pvalue) / 2 if one_sided else float(r.pvalue)
            lv = np.log10(v)
            gm = 10 ** float(np.mean(lv))
            out.append([mu, gm, len(v), f"t={r.statistic:.4g}, df={r.df:g}", p, stars(p), yes_no(p < 0.05),
                        gm / mu, 10 ** float(np.std(lv, ddof=1)), f"{10 ** ci.low / mu:.4g} {tr('〜', 'to')} {10 ** ci.high / mu:.4g}"])
        labels = [tr("仮説の幾何平均", "Theoretical geometric mean"), tr("実際の幾何平均", "Actual geometric mean"), tr("値の数", "Number of values"), tr("t, df(対数)", "t, df (logs)"), P,
                  tr("P 値の要約", "P value summary"), tr("有意差あり (P < 0.05)?", "Significant (alpha=0.05)?"),
                  tr("比 (実際 / 仮説)", "Ratio (actual / theoretical)"), tr("幾何 SD 因子", "Geometric SD factor"), tr(f"比の {pct(conf)} 信頼区間", f"{pct(conf)} confidence interval of ratio")]
        body = [[lab, *[o[i] for o in out]] for i, lab in enumerate(labels)]
        title = tr("lognormal の 1 標本 t 検定", "Lognormal one sample t test")
        methods.append(f"numpy.log10 + scipy.stats.ttest_1samp — {lib('scipy')}")
        keys.append("student")
        notes.append(tr("値を対数に変換して検定し、結果を幾何平均の比に戻しています。", "The values were log-transformed for the test and the results back-transformed to a ratio of geometric means."))
    elif test == "wilcoxon":
        pratt = bool(opt.get("pratt"))
        out = []
        for g in names:
            v = data[g]
            if len(v) < 1 or np.all(v == mu):
                out.append([None] * 10)
                continue
            r, how, d, limited = signed_rank(v, np.full(len(v), mu), pratt, opt.get("p_method", "auto"))
            p = signed_rank_one_sided(v, np.full(len(v), mu), pratt, opt.get("p_method", "auto")) if one_sided else float(r.pvalue)
            ranks = stats.rankdata(np.abs(v - mu)) if pratt else stats.rankdata(np.abs(d))
            sgn = np.sign(v - mu) if pratt else np.sign(d)
            pos, neg = float(ranks[sgn > 0].sum()), float(-ranks[sgn < 0].sum())
            med = float(np.median(v))
            qt = stats.quantile_test(v, q=med, p=0.5).confidence_interval(conf) if len(v) >= 2 else None
            out.append([mu, med, len(v), pos + neg, pos, neg, p, stars(p), yes_no(p < 0.05),
                        tr("正確", "Exact") if how == "exact" else tr("近似", "Approximate")])
            if limited:
                notes.append(tr(f"{g}: 同順位があり計算量が大きいため、正規近似の P 値です。", f"{g}: with ties and this many values, the P value is the normal approximation."))
            if qt is not None and np.isfinite(qt.low) and np.isfinite(qt.high):
                out[-1].append(f"{qt.low:.4g} {tr('〜', 'to')} {qt.high:.4g}")
            else:
                out[-1].append(None)
        labels = [tr("仮説の中央値", "Theoretical median"), tr("実際の中央値", "Actual median"), tr("値の数", "Number of values"),
                  tr("符号付き順位の和 (W)", "Sum of signed ranks (W)"), tr("正の順位の和", "Sum of positive ranks"), tr("負の順位の和", "Sum of negative ranks"),
                  P, tr("P 値の要約", "P value summary"), tr("有意差あり (P < 0.05)?", "Significant (alpha=0.05)?"), tr("正確な P 値か近似か?", "Exact or estimate?"),
                  tr(f"中央値の {pct(conf)} 信頼区間", f"{pct(conf)} CI of median")]
        body = [[lab, *[o[i] if len(o) > i else None for o in out]] for i, lab in enumerate(labels)]
        title = tr("Wilcoxon の符号付き順位検定", "Wilcoxon Signed Rank Test")
        methods += [f"scipy.stats.wilcoxon(zero_method={'pratt' if pratt else 'wilcox'!r}) — {lib('scipy')}",
                    f"CI of the median: scipy.stats.quantile_test(...).confidence_interval — {lib('scipy')}"]
        keys += ["wilcoxon"] + (["pratt"] if pratt else [])
        notes.append(tr("仮説の値と等しい値は、" + ("Pratt の方法で順位づけに含めます。" if pratt else "除いて計算します(Wilcoxon の原法)。")
                        + " P 値は、値が 200 未満なら同順位があっても正確法です。",
                        "Values equal to the hypothetical value are " + ("ranked by Pratt's method." if pratt else "ignored (Wilcoxon's original method).")
                        + " The P value is exact (also with ties) for fewer than 200 values."))
        if one_sided:
            notes.append(tr("片側 P 値は、データが動いた向きの片側検定の P 値です(scipy が同じ方法で計算する 2 つの片側 P 値の小さい方)。W の分布は離散的なので、両側 P 値の半分とは一致しないことがあります。",
                            "The one-tailed P value is that of the one-sided test in the direction the data went (the smaller of the two one-sided P values scipy computes by the same method). "
                            "The distribution of W is discrete, so it need not equal half the two-tailed P value."))
    else:
        raise TableError(tr(f"未対応の検定です: {test}", f"Unknown test: {test}"))
    out = {"title": title, "sections": [section(title, cols, body)], "notes": notes, "methods": methods, "references": _r(*keys)}
    if opt.get("bayes") and test in ("t", "lognormal"):  # Bayes factor of the t test: an added section, no other number changes
        from . import estimation
        estimation.one_sample_bayes(out, res, {g: len(v) for g, v in data.items()}, names, opt)
    return out


# ------------------------------------------------------------------------------ frequency distribution
def _auto_edges(lo: float, hi: float, n: int) -> np.ndarray:
    """Round-number bin edges with about Sturges' number of bins."""
    k = max(1, int(math.ceil(math.log2(max(n, 1)))) + 1)
    if hi == lo:
        hi = lo + 1
    edges = ticker.MaxNLocator(nbins=k, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return np.asarray(edges, float)


def frequency(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    if not data:
        raise TableError(tr("データがありません。", "There are no data."))
    allv = np.concatenate(list(data.values()))
    cumulative = opt.get("create", "freq") == "cumulative"
    tab = opt.get("tabulate", "count")
    width = opt.get("bin_width")
    first = opt.get("first_center")
    try:
        width = float(width) if width not in (None, "") else None
        first = float(first) if first not in (None, "") else None
    except (TypeError, ValueError):
        raise TableError(tr("ビンの幅と中心は数で入れてください。", "Bin width and center must be numbers.")) from None
    if width is not None and width <= 0:
        raise TableError(tr("ビンの幅は正の数にしてください。", "The bin width must be positive."))
    if width is None:
        edges = _auto_edges(float(allv.min()), float(allv.max()), len(allv))
        width = float(edges[1] - edges[0])
        if first is not None:
            edges = None
    else:
        edges = None
    if edges is None:
        c0 = first if first is not None else math.floor(allv.min() / width) * width + width / 2
        if c0 - width / 2 > allv.min():
            pass  # values below the first bin are left out
        nb = max(1, int(math.floor((allv.max() - (c0 - width / 2)) / width)) + 1)
        edges = c0 - width / 2 + width * np.arange(nb + 1)
    if allv.max() >= edges[-1]:  # a value on the last border belongs to the next bin (border values go in the upper bin)
        edges = np.r_[edges, edges[-1] + width]
    centers = (edges[:-1] + edges[1:]) / 2
    cols = [tr("ビンの中心", "Bin center"), *data.keys()]
    vals = {}
    for g, v in data.items():
        cnt, _ = np.histogram(v, bins=edges)
        y = np.cumsum(cnt).astype(float) if cumulative else cnt.astype(float)
        if tab == "fraction":
            y = y / len(v)
        elif tab == "percent":
            y = 100 * y / len(v)
        vals[g] = y
    rows = [[float(c), *[float(vals[g][i]) if tab != "count" else int(vals[g][i]) for g in data]] for i, c in enumerate(centers)]
    title = tr("累積度数分布", "Cumulative frequency distribution") if cumulative else tr("度数分布", "Frequency distribution")
    omitted = int((allv < edges[0]).sum())
    notes = [tr(f"ビンの幅 {width:g}、最初のビンの中心 {centers[0]:g}。境界上の値は上のビンに入れます。",
                f"Bin width {width:g}, center of the first bin {centers[0]:g}. A value on a border goes into the upper bin.")]
    if omitted:
        notes.append(tr(f"最初のビンより小さい値 {omitted} 個は数えていません。", f"{omitted} value(s) below the first bin were not counted."))
    if opt.get("bin_width") in (None, ""):
        notes.append(tr("ビンの幅は自動です: ビンの数がおよそ log2(n)+1(Sturges)になる、切りのよい幅。",
                        "Automatic bin width: a round number giving about log2(n)+1 bins (Sturges)."))
    ylab = {"count": tr("度数", "Number of values"), "fraction": tr("相対度数(割合)", "Relative frequency (fraction)"), "percent": tr("相対度数 (%)", "Relative frequency (%)")}[tab]
    graph = {"type": "grouped", "groups": list(data), "nrep": 1, "rowLabels": [f"{c:g}" for c in centers],
             "values": [[[repr(float(vals[g][i]))] for g in data] for i in range(len(centers))]}
    return {"title": title, "sections": [section(title, cols, rows)], "notes": notes,
            "methods": [f"numpy.histogram — {lib('numpy')}", f"bin edges: matplotlib.ticker.MaxNLocator — {lib('matplotlib')}"],
            "references": _r("sturges") if opt.get("bin_width") in (None, "") else [],
            "graph": {"table": graph, "spec": {"style": "", "error": "none", "showPoints": False, "clusterWidth": 0.95, "barWidth": 1.0,
                                               "xLabel": tr("ビンの中心", "Bin center"), "yLabel": ylab, "legend": len(data) > 1}}}


# ------------------------------------------------------------------------------ ROC curve
def roc(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    names = list(data)
    ctrl = opt.get("control") or (names[0] if names else None)
    pat = opt.get("patient") or (names[1] if len(names) > 1 else None)
    if ctrl not in data or pat not in data or ctrl == pat:
        raise TableError(tr("対照の列と患者の列を 1 つずつ選んでください。", "Choose one column of controls and one column of patients."))
    x0, x1 = data[ctrl], data[pat]
    conf = conf_of(opt)
    percent = opt.get("report", "percent") == "percent"
    scale = 100 if percent else 1
    y = np.r_[np.zeros(len(x0)), np.ones(len(x1))]
    s = np.r_[x0, x1]
    auc = float(roc_auc_score(y, s))
    flipped = auc < 0.5
    if flipped:  # low values mean "abnormal"
        s = -s
        auc = 1 - auc
    fpr, tpr, thr = roc_curve(y, s, drop_intermediate=False)
    notes, methods = [], [f"sklearn.metrics.roc_curve / roc_auc_score — {lib('scikit-learn')}"]
    keys = ["roc"]
    # P value: the area is the Mann-Whitney U / (n1 n2); its test of AUC = 0.5 is the Mann-Whitney test
    mw = stats.mannwhitneyu(x1, x0, alternative="two-sided", method="asymptotic", use_continuity=False)
    methods.append(f"P: scipy.stats.mannwhitneyu(method='asymptotic', use_continuity=False) — {lib('scipy')}")

    def area(a, b):
        return roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b] * (-1 if flipped else 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bs = stats.bootstrap((x0, x1), area, n_resamples=int(opt.get("n_boot", 10000)), confidence_level=conf, method="BCa",
                             random_state=np.random.default_rng(20261206), vectorized=False)
    lo, hi = float(bs.confidence_interval.low), float(bs.confidence_interval.high)
    methods.append(f"CI: scipy.stats.bootstrap(method='BCa', n_resamples={int(opt.get('n_boot', 10000))}, seed 20261206) — {lib('scipy')}")
    keys.append("bca")
    notes.append(tr("面積の信頼区間はブートストラップ(BCa 法、10,000 回、乱数の種を固定)です(Hanley-McNeil の標準誤差による区間は Python のライブラリにありません)。P 値は面積 = 0.5 の検定で、Mann-Whitney 検定(正規近似)と同じものです。",
                    "The CI of the area is a bootstrap interval (BCa, 10,000 resamples, fixed random seed); no Python library computes the interval from the Hanley-McNeil standard error. The P value tests area = 0.5; it is the Mann-Whitney test (normal approximation)."))
    if flipped:
        notes.append(tr(f"患者の値が対照より小さい傾向のため、「値が小さいほど異常」として計算しました。", "Patients tend to have lower values than controls, so lower values are taken as abnormal."))
    item, val = tr(*ITEM), tr(*VAL)
    main = section(tr("ROC 曲線の下の面積", "Area under the ROC curve"), [item, val], [
        [tr("面積", "Area"), auc], [tr(f"{pct(conf)} 信頼区間", f"{pct(conf)} confidence interval"), f"{lo:.4g} {tr('〜', 'to')} {hi:.4g}"],
        [tr("P 値", "P value"), float(mw.pvalue)], [tr("P 値の要約", "P value summary"), stars(mw.pvalue)],
        [tr(f"対照 ({ctrl}) の数", f"Controls ({ctrl})"), len(x0)], [tr(f"患者 ({pat}) の数", f"Patients ({pat})"), len(x1)]])
    pm, plabel = {"wilson": ("wilson", "Wilson"), "clopper": ("beta", "Clopper-Pearson")}.get(opt.get("prop_ci", "wilson"))
    rows = []
    for f_, t_, th in zip(fpr, tpr, thr):
        if not np.isfinite(th):
            continue
        k1, k0 = int(round(t_ * len(x1))), int(round((1 - f_) * len(x0)))
        sl, sh = proportion_confint(k1, len(x1), alpha=1 - conf, method=pm)
        pl, ph = proportion_confint(k0, len(x0), alpha=1 - conf, method=pm)
        thv = -th if flipped else th
        lr = t_ / f_ if f_ > 0 else None
        rows.append([f"{'≤' if flipped else '≥'} {thv:.4g}", t_ * scale, sl * scale, sh * scale, (1 - f_) * scale, pl * scale, ph * scale, lr])
    u = "%" if percent else ""
    tab = section(tr("感度と特異度", "Sensitivity and specificity"),
                  [tr("閾値", "Cutoff"), tr(f"感度{u}", f"Sensitivity{u}"), tr("下限", "lower"), tr("上限", "upper"),
                   tr(f"特異度{u}", f"Specificity{u}"), tr("下限", "lower"), tr("上限", "upper"), tr("尤度比", "Likelihood ratio")], rows)
    tab["tab"] = tr("感度と特異度", "Sensitivity and specificity")
    notes.append(tr(f"感度・特異度の信頼区間は {plabel} 法で、多重性の補正はしていません。", f"CIs of sensitivity and specificity: {plabel} method, not corrected for multiplicity."))
    gx, gy = np.r_[0.0, fpr, 1.0] * scale, np.r_[0.0, tpr, 1.0] * scale
    gname = tr("ROC 曲線", "ROC curve")
    graph = _xy_table(gx, {gname: list(gy)})
    return {"title": tr("ROC 曲線", "ROC curve"), "sections": [main, tab], "notes": notes, "methods": methods,
            "references": _r(*keys, "wilson" if pm == "wilson" else "clopper"),
            "graph": {"table": graph, "spec": {"showPoints": True, "error": "none", "markerSize": 3, "legend": False, "curves": [{"group": gname, "x": list(gx), "y": list(gy)}], "xMin": 0, "xMax": scale, "yMin": 0, "yMax": scale,
                                               "xLabel": tr(f"100% − 特異度{u}", f"100% - Specificity{u}") if percent else tr("1 − 特異度", "1 - Specificity"),
                                               "yLabel": tr(f"感度{u}", f"Sensitivity{u}")}}}


# ------------------------------------------------------------------------------ Bland-Altman
BA_CALC = {
    "diff_ab": ("差 (A − B)", "Difference (A - B)"), "ratio_ab": ("比 (A / B)", "Ratio (A / B)"), "pct_ab": ("差の百分率 100×(A − B)/平均", "%Difference (100*(A - B)/average)"),
    "diff_ba": ("差 (B − A)", "Difference (B - A)"), "ratio_ba": ("比 (B / A)", "Ratio (B / A)"), "pct_ba": ("差の百分率 100×(B − A)/平均", "%Difference (100*(B - A)/average)"),
}


def bland_altman(table: dict, opt: dict) -> dict:
    df = to_long(table)
    names = [str(g) for g in table.get("groups", []) if (df["group"] == str(g)).any()]
    a = opt.get("a") or (names[0] if names else None)
    b = opt.get("b") or (names[1] if len(names) > 1 else None)
    if a not in names or b not in names or a == b:
        raise TableError(tr("方法 A と方法 B の列を選んでください。", "Choose the columns of method A and method B."))
    wide = df[df["group"].isin([a, b])].pivot_table(index="row", columns="group", values="value", aggfunc="first").dropna()
    if len(wide) < 2:
        raise TableError(tr("両方の列に値のある行が 2 つ以上必要です。", "At least two rows with values in both columns are needed."))
    A, B = wide[a].to_numpy(float), wide[b].to_numpy(float)
    calc = opt.get("calc", "diff_ab")
    if calc not in BA_CALC:
        calc = "diff_ab"
    x, y = (A, B) if calc.endswith("_ab") else (B, A)
    avg = (A + B) / 2
    if calc.startswith("diff"):
        d = x - y
    elif calc.startswith("ratio"):
        if (y == 0).any():
            raise TableError(tr("0 で割ることになる値があります。", "A value would be divided by zero."))
        d = x / y
    else:
        if (avg == 0).any():
            raise TableError(tr("平均が 0 の行があります。", "A row has an average of zero."))
        d = 100 * (x - y) / avg
    bias, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    item, val = tr(*ITEM), tr(*VAL)
    what = tr(*BA_CALC[calc])
    main = section(tr("偏りと一致の限界", "Bias & agreement"), [item, val], [
        [tr("偏り (Bias)", "Bias"), bias], [tr("偏りの SD", "SD of bias"), sd],
        [tr("95% 一致の限界: 下限", "95% Limits of agreement: From"), lo], [tr("95% 一致の限界: 上限", "95% Limits of agreement: To"), hi],
        [tr("対の数", "Number of pairs"), len(d)]])
    rows = [[int(r) + 1, float(da), float(av)] for r, da, av in zip(wide.index, d, avg)]
    per = section(tr("差と平均", "Difference vs. average"), [tr("行", "Row"), what, tr("平均", "Average")], rows)
    per["tab"] = tr("差と平均", "Difference vs. average")
    notes = [tr(f"A = {a}、B = {b}。偏り = 差の平均、一致の限界 = 偏り ± 1.96 × SD(偏りと限界の信頼区間は出しません)。",
                f"A = {a}, B = {b}. Bias = mean of the differences; limits of agreement = bias ± 1.96 SD (no CIs of these are reported).")]
    graph = {"type": "xy", "groups": [what], "nrep": 1, "xTitle": tr("平均", "Average"), "rowLabels": [repr(float(v)) for v in avg],
             "values": [[[repr(float(v))]] for v in d]}
    return {"title": tr("Bland-Altman 法", "Bland-Altman"), "sections": [main, per], "notes": notes,
            "methods": [f"numpy mean / std(ddof=1) — {lib('numpy')}"], "references": _r("bland"),
            "graph": {"table": graph, "spec": {"error": "none", "showPoints": True, "connect": False, "legend": False, "hLines": f"{bias:.6g}, {lo:.6g}, {hi:.6g}",
                                               "xLabel": tr("平均", "Average"), "yLabel": what}}}


# ------------------------------------------------------------------------------ outliers
def outliers(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    if not data:
        raise TableError(tr("データがありません。", "There are no data."))
    method = opt.get("method", "grubbs")
    if method == "rout":
        raise TableError(tr("ROUT 法(Motulsky & Brown 2006)は Python のライブラリにないため使えません。Grubbs の検定を選んでください。",
                            "The ROUT method (Motulsky & Brown 2006) is not in any Python library. Choose Grubbs' test."))
    try:
        alpha = float(opt.get("alpha", 0.05))
    except (TypeError, ValueError):
        alpha = 0.05
    names = list(data)
    clean, found = {}, {}
    for g, v in data.items():
        if len(v) < 3:
            raise TableError(tr(f"{g}: 外れ値の検定には 3 つ以上の値が必要です。", f"{g}: at least three values are needed."))
        cur = np.array(v, float)
        out = []
        while len(cur) >= 3:
            kept = sp.outliers_grubbs(cur, alpha=alpha)
            if len(kept) == len(cur):
                break
            out.extend((Counter(cur.tolist()) - Counter(kept.tolist())).elements())
            cur = kept
            if method != "iterative":
                break
        clean[g], found[g] = cur, out
    n = max(len(v) for v in clean.values())
    s_clean = section(tr("外れ値を除いたデータ", "Cleaned data"), names, [[float(clean[g][i]) if i < len(clean[g]) else None for g in names] for i in range(n)])
    m = max([len(v) for v in found.values()] + [0])
    s_out = section(tr("外れ値", "Outliers"), names, [[float(found[g][i]) if i < len(found[g]) else None for g in names] for i in range(m)] or [[None] * len(names)])
    s_sum = section(tr("要約", "Summary"), ["", tr("値の数", "Number of values"), tr("外れ値の数", "Outliers"), tr("残った値", "Values kept")],
                    [[g, len(data[g]), len(found[g]), len(clean[g])] for g in names])
    s_clean["tab"] = tr("外れ値を除いたデータ", "Cleaned data")
    s_out["tab"] = tr("外れ値", "Outliers")
    label = tr("Grubbs の検定(反復)", "Iterative Grubbs' test") if method == "iterative" else tr("Grubbs の検定", "Grubbs' test")
    notes = [tr(f"{label}、両側、alpha = {alpha:g}。" + ("見つからなくなるまで、1 つずつ除いて検定を繰り返します(推奨されない方法です)。" if method == "iterative" else "見つけられる外れ値は 1 つまでです。"),
                f"{label}, two-sided, alpha = {alpha:g}. " + ("Removes one outlier at a time and tests again until none is found (not a recommended method)." if method == "iterative" else "It finds at most one outlier.")),
             tr("ROUT 法(Motulsky & Brown 2006)は Python のライブラリにないため、使えません。", "The ROUT method (Motulsky & Brown 2006) is not in any Python library and is not available.")]
    return {"title": tr("外れ値の検出", "Identify outliers"), "sections": [s_sum, s_clean, s_out], "notes": notes,
            "methods": [f"scikit_posthocs.outliers_grubbs — {lib('scikit-posthocs')}"], "references": _r("grubbs")}


# ------------------------------------------------------------------------------ stack of P values
def p_values(table: dict, opt: dict) -> dict:
    df = to_long(table)
    names = [str(g) for g in table.get("groups", []) if (df["group"] == str(g)).any()]
    if not names:
        raise TableError(tr("データがありません。", "There are no data."))
    col = opt.get("column") if opt.get("column") in names else names[0]
    d = df[df["group"] == col].sort_values("row")
    p = d["value"].to_numpy(float)
    if ((p < 0) | (p > 1)).any():
        raise TableError(tr("P 値は 0 から 1 の間の小数で入れてください。", "Enter P values as fractions between 0 and 1."))
    labels = [lab or tr(f"行 {int(r) + 1}", f"Row {int(r) + 1}") for lab, r in zip(d["row_label"], d["row"])]
    approach = opt.get("approach", "fdr")
    if approach == "fdr":
        key = opt.get("fdr", "fdr_tsbky")
        level = float(opt.get("q", 1)) / 100
    else:
        key = opt.get("sig", "holm-sidak")
        level = float(opt.get("alpha", 0.05))
    adj, _ = mc.adjust(list(p), key, level)
    adj = np.asarray(adj)
    hit = adj < level
    head = tr("発見?", "Discovery?") if approach == "fdr" else tr("有意?", "Significant?")
    rows = [[lab, yes_no(h), float(pv), float(a)] for lab, h, pv, a in zip(labels, hit, p, adj)]
    cols = ["", head, tr("P 値", "P value"), mc.p_header(key)]
    order = np.argsort(p, kind="stable")
    only = section(tr("発見(有意)とされたもの", "Discoveries" if approach == "fdr" else "Significant results"), cols, [rows[i] for i in order if hit[i]] or [[tr("(なし)", "(none)"), "", None, None]])
    only["tab"] = tr("発見のみ", "Discoveries only") if approach == "fdr" else tr("有意のみ", "Significant only")
    ranked = section(tr("順位をつけた P 値", "Ranked P values"), [tr("順位", "Rank"), tr("P 値", "P value")], [[k + 1, float(p[i])] for k, i in enumerate(order)])
    ranked["tab"] = tr("順位をつけた P 値", "Ranked P values")
    what = tr(f"Q = {level * 100:g}%", f"Q = {level * 100:g}%") if approach == "fdr" else f"alpha = {level:g}"
    notes = [tr(f"{mc.name(key)}、{what}。{len(p)} 個の P 値のうち {int(hit.sum())} 個が{head[:-1]}。", f"{mc.name(key)}, {what}. {int(hit.sum())} of {len(p)} P values are {'discoveries' if approach == 'fdr' else 'significant'}.")]
    graph = _xy_table(np.arange(1, len(p) + 1), {tr("P 値", "P value"): list(p[order])})
    return {"title": tr("複数の P 値の解析", "Analyze a stack of P values"), "sections": [section(tr("すべての P 値", "All P values"), cols, rows), only, ranked],
            "notes": notes, "methods": [f"statsmodels.stats.multitest.multipletests(method={mc.CORRECTIONS[key][0]!r}) — {lib('statsmodels')}"],
            "references": refs(*mc.references(key)),
            "graph": {"table": graph, "spec": {"error": "none", "showPoints": True, "connect": False, "legend": False, "xLabel": tr("順位", "Rank"), "yLabel": tr("P 値", "P value"), "markerSize": 4}}}
