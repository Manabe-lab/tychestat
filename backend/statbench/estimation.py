"""Equivalence tests (TOST), Bayes factors, the estimation plot and the volcano plot.

Every number comes from a library function:
  equivalence tests    statsmodels.stats.weightstats.ttost_ind / ttost_paired / DescrStatsW.ttost_mean,
                       the matching (1 - 2 alpha) interval from CompareMeans.tconfint_diff / DescrStatsW.tconfint_mean
  Bayes factors        pingouin.bayesfactor_ttest (JZS, Rouder et al. 2009) and pingouin.bayesfactor_pearson
  estimation plot      scipy.stats.bootstrap (BCa) for the interval of each difference between means
  volcano plot         no statistics of its own: the differences and P (or q) values of the row-wise tests

The Bayes factors and the volcano plot are additions to existing analyses (t tests, one sample t test,
correlation, multiple t tests); they add a section or a graph and leave every existing number as it was.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import stats
from statsmodels.stats.weightstats import CompareMeans, DescrStatsW, ttost_ind, ttost_paired

from .column import _paired, conf_of, pct, yes_no
from .lang import tr
from .result import lib, section
from .tables import TableError, group_arrays

REFS = {
    "schuirmann": "Schuirmann DJ (1987) A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. J Pharmacokinet Biopharm 15:657-680.",
    "welch_t": "Welch BL (1947) The generalization of 'Student's' problem when several different population variances are involved. Biometrika 34:28-35.",
    "rouder": "Rouder JN, Speckman PL, Sun D, Morey RD, Iverson G (2009) Bayesian t tests for accepting and rejecting the null hypothesis. Psychon Bull Rev 16:225-237.",
    "ly": "Ly A, Verhagen J, Wagenmakers EJ (2016) Harold Jeffreys's default Bayes factor hypothesis tests: explanation, extension, and application in psychology. J Math Psychol 72:19-32.",
    "wetzels": "Wetzels R, Wagenmakers EJ (2012) A default Bayesian hypothesis test for correlations and partial correlations. Psychon Bull Rev 19:1057-1064.",
    "pingouin": "Vallat R (2018) Pingouin: statistics in Python. J Open Source Softw 3(31):1026.",
    "lee": "Lee MD, Wagenmakers EJ (2013) Bayesian Cognitive Modeling: A Practical Course. Cambridge University Press, Cambridge.",
    "jeffreys_bf": "Jeffreys H (1961) Theory of Probability, 3rd ed. Oxford University Press, Oxford.",
    "morey": "Morey RD, Rouder JN. BayesFactor: Computation of Bayes Factors for Common Designs. R package.",
    "bca": "Efron B (1987) Better bootstrap confidence intervals. J Am Stat Assoc 82:171-185.",
    "estimation": "Ho J, Tumkaya T, Aryal S, Choi H, Claridge-Chang A (2019) Moving beyond P values: data analysis with estimation graphics. Nat Methods 16:565-566.",
}


def _number(v, what_ja: str, what_en: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        f = math.nan
    if not math.isfinite(f):
        raise TableError(tr(f"{what_ja}を数で入れてください。", f"Enter a number for {what_en}."))
    return f


# ------------------------------------------------------------------------------ equivalence test (TOST)
def _alpha(opt: dict) -> float:
    try:
        a = float(opt.get("alpha", 0.05))
    except (TypeError, ValueError):
        a = 0.05
    if not 0 < a < 0.5:
        raise TableError(tr("有意水準 alpha は 0 より大きく 0.5 より小さい値にしてください。", "The significance level alpha must be above 0 and below 0.5."))
    return a


def equivalence_test(table: dict, opt: dict) -> dict:
    """Two one-sided tests: is the difference (or the mean) inside the equivalence bounds?"""
    data = group_arrays(table)
    if not data:
        raise TableError(tr("データがありません。", "There are no data."))
    design = opt.get("design", "unpaired")
    if design not in ("unpaired", "paired", "one_sample"):
        raise TableError(tr(f"未対応のデザインです: {design}", f"Unknown design: {design}"))
    low = _number(opt.get("low"), "同等性の下限", "the lower equivalence bound")
    upp = _number(opt.get("upp"), "同等性の上限", "the upper equivalence bound")
    if not low < upp:
        raise TableError(tr("同等性の下限は上限より小さくしてください。", "The lower equivalence bound must be below the upper bound."))
    alpha = _alpha(opt)
    ci_level = 1 - 2 * alpha  # the interval that matches two one-sided tests at alpha
    names = list(data)
    P = tr("P 値", "P value")
    to = tr("〜", "to")
    notes, methods, ref = [], [], [REFS["schuirmann"]]
    labels = [tr("同等性の下限", "Lower equivalence bound"), tr("同等性の上限", "Upper equivalence bound"), None,
              tr("下限の検定: t", "Test against the lower bound: t"), tr(f"下限の検定: {P}(片側)", f"Test against the lower bound: {P} (one-sided)"),
              tr("上限の検定: t", "Test against the upper bound: t"), tr(f"上限の検定: {P}(片側)", f"Test against the upper bound: {P} (one-sided)"),
              "df", tr(f"同等性の検定の {P}(2 つの大きい方)", f"{P} of the equivalence test (the larger of the two)"),
              tr(f"同等といえるか (alpha = {alpha:g})?", f"Equivalent (alpha = {alpha:g})?"),
              tr(f"{pct(ci_level)} 信頼区間", f"{pct(ci_level)} confidence interval"), None]

    def column(est, res, ci, n_text):
        p, (t1, p1, df1), (t2, p2, _df2) = res
        return [low, upp, float(est), float(t1), float(p1), float(t2), float(p2), float(df1), float(p), yes_no(p < alpha),
                f"{ci[0]:.4g} {to} {ci[1]:.4g}", n_text]

    if design == "one_sample":
        mu = _number(opt.get("mu", 0) or 0, "仮説の値", "the hypothetical value")
        ok = {g: v for g, v in data.items() if len(v) >= 2 and np.ptp(v) > 0}
        if not ok:
            raise TableError(tr("各データセットに、同じでない値が 2 つ以上必要です。", "Each data set needs at least two values that are not all identical."))
        cols = []
        for g in names:
            if g not in ok:
                cols.append([None] * 12)
                continue
            d = DescrStatsW(ok[g] - mu)  # the bounds are for the difference from the hypothetical value
            cols.append(column(d.mean, d.ttost_mean(low, upp), d.tconfint_mean(alpha=2 * alpha), len(ok[g])))
        labels[2] = tr(f"差 (平均 − {mu:g})", f"Difference (mean - {mu:g})")
        labels[11] = tr("値の数", "Number of values")
        head = ["", *names]
        title = tr("同等性の検定 (TOST): 1 標本", "Equivalence test (TOST): one sample")
        methods += [f"statsmodels.stats.weightstats.DescrStatsW(values - {mu:g}).ttost_mean(low, upp) — {lib('statsmodels')}",
                    f"CI: DescrStatsW.tconfint_mean(alpha={2 * alpha:g}) — {lib('statsmodels')}"]
        notes.append(tr(f"同等性の範囲は「平均 − 仮説の値 ({mu:g})」に対するものです。", f"The equivalence bounds are for the mean minus the hypothetical value ({mu:g})."))
    else:
        a = opt.get("a") or names[0]
        b = opt.get("b") or (names[1] if len(names) > 1 else None)
        if a not in data or b not in data or a == b:
            raise TableError(tr("この解析にはちょうど 2 つのデータセット(列)が必要です。", "This analysis needs exactly two data sets (columns)."))
        if opt.get("direction") == "b_a":
            a, b = b, a
        if design == "paired":
            px, py = _paired(table, a, b)
            if len(px) < 2:
                raise TableError(tr("対になった行が 2 つ以上必要です。", "At least two complete pairs (rows) are needed."))
            if np.ptp(px - py) == 0:
                raise TableError(tr("すべての対で差が同じため検定できません。", "The differences are all identical, so the test cannot be computed."))
            d = DescrStatsW(px - py)
            col = column(d.mean, ttost_paired(px, py, low, upp), d.tconfint_mean(alpha=2 * alpha), len(px))
            labels[2] = tr(f"差の平均 ({a} − {b})", f"Mean of differences ({a} - {b})")
            labels[11] = tr("対の数", "Number of pairs")
            title = tr("同等性の検定 (TOST): 対応あり", "Equivalence test (TOST): paired")
            methods += [f"statsmodels.stats.weightstats.ttost_paired — {lib('statsmodels')}",
                        f"CI: DescrStatsW(differences).tconfint_mean(alpha={2 * alpha:g}) — {lib('statsmodels')}"]
            notes.append(tr("同じ行の値を対として扱います。片方が空の行は除外しています。", "Values on the same row form a pair. Rows with a missing value are ignored."))
        else:
            x, y = data[a], data[b]
            if len(x) < 2 or len(y) < 2:
                raise TableError(tr("各群に 2 つ以上の値が必要です。", "Each group needs at least two values."))
            if np.ptp(x) == 0 and np.ptp(y) == 0:
                raise TableError(tr("どちらの群も値がすべて同じため検定できません。", "The values of both groups are all identical, so the test cannot be computed."))
            usevar = opt.get("usevar", "pooled")
            if usevar not in ("pooled", "unequal"):
                raise TableError(tr(f"未対応の分散の扱いです: {usevar}", f"Unknown variance option: {usevar}"))
            cm = CompareMeans(DescrStatsW(x), DescrStatsW(y))
            col = column(np.mean(x) - np.mean(y), ttost_ind(x, y, low, upp, usevar=usevar), cm.tconfint_diff(alpha=2 * alpha, usevar=usevar), f"{len(x)}, {len(y)}")
            labels[2] = tr(f"平均の差 ({a} − {b})", f"Difference between means ({a} - {b})")
            labels[11] = tr(f"値の数 ({a}, {b})", f"Number of values ({a}, {b})")
            title = (tr("同等性の検定 (TOST): 対応なし", "Equivalence test (TOST): unpaired") if usevar == "pooled" else
                     tr("同等性の検定 (TOST): 対応なし、Welch の補正", "Equivalence test (TOST): unpaired, Welch's correction"))
            methods += [f"statsmodels.stats.weightstats.ttost_ind(usevar={usevar!r}) — {lib('statsmodels')}",
                        f"CI: CompareMeans.tconfint_diff(alpha={2 * alpha:g}, usevar={usevar!r}) — {lib('statsmodels')}"]
            notes.append(tr("2 群の SD が等しいと仮定しています(プールした分散。statsmodels の既定)。", "The two groups are assumed to have the same SD (pooled variance, the statsmodels default).") if usevar == "pooled" else
                         tr("2 群の SD が等しいと仮定していません(Welch の補正)。", "Equal SDs are not assumed (Welch's correction)."))
            if usevar == "unequal":
                ref.append(REFS["welch_t"])
        cols = [col]
        head = [tr("項目", "Item"), tr("値", "Value")]
    body = [[lab, *[c[i] for c in cols]] for i, lab in enumerate(labels)]
    notes.insert(0, tr(
        f"2 つの片側 t 検定 (TOST) です。帰無仮説は「差が下限 ({low:g}) 以下」と「差が上限 ({upp:g}) 以上」で、両方が棄却されたとき(大きい方の P 値が alpha より小さいとき)に同等と判断します。"
        f"これは {pct(ci_level)} 信頼区間 (1 − 2 × alpha) が下限と上限の間にすっぽり入ることと同じです。",
        f"Two one-sided t tests (TOST). The null hypotheses are that the difference is at or below the lower bound ({low:g}) and at or above the upper bound ({upp:g}); "
        f"equivalence is concluded when both are rejected, that is when the larger P value is below alpha. "
        f"This is the same as the {pct(ci_level)} confidence interval (1 - 2 × alpha) lying entirely between the bounds."))
    notes.append(tr("同等性の範囲はデータと同じ単位で、データを見る前に決めておきます。P 値が大きいことは「差がある」ことを意味しません(同等とはいえない、というだけです)。",
                    "The equivalence bounds are in the units of the data and should be chosen before seeing the data. A large P value does not show a difference; it only fails to show equivalence."))
    return {"title": title, "sections": [section(title, head, body)], "notes": notes, "methods": methods, "references": ref}


# ------------------------------------------------------------------------------ Bayes factors
BF_R_DEFAULT = 0.707      # pingouin's default scale of the Cauchy prior on the effect size
BF_KAPPA_DEFAULT = 1.0    # pingouin's default width of the stretched beta prior on the correlation
BF_TESTS = ("unpaired_t", "paired_t", "lognormal_t", "ratio_paired_t")  # Student t statistics (not Welch)


def bf_scale(opt: dict) -> float:
    r = opt.get("bf_r")
    r = BF_R_DEFAULT if r in (None, "") else _number(r, "事前分布の尺度 r", "the prior scale r")
    if r <= 0:
        raise TableError(tr("事前分布の尺度 r は正の数にしてください。", "The prior scale r must be positive."))
    return r


def bf_kappa(opt: dict) -> float:
    k = opt.get("bf_kappa")
    k = BF_KAPPA_DEFAULT if k in (None, "") else _number(k, "事前分布の幅 kappa", "the prior width kappa")
    if k <= 0:
        raise TableError(tr("事前分布の幅 kappa は正の数にしてください。", "The prior width kappa must be positive."))
    return k


def _bf_rows(bf10) -> list[float | None]:
    if bf10 is None or not np.isfinite(bf10):
        return [None, None]
    return [float(bf10), float(1 / bf10) if bf10 > 0 else None]


def _bf_note(one_sided: bool) -> str:
    txt = tr("BF10 は、帰無仮説(差なし)に比べて対立仮説のもとでデータがどれだけ起こりやすいかの比です。1 より大きいと対立仮説、1 より小さいと帰無仮説を支持します(BF01 = 1 / BF10)。",
             "BF10 is how much more likely the data are under the alternative hypothesis than under the null hypothesis of no effect. Values above 1 favour the alternative, values below 1 the null (BF01 = 1 / BF10).")
    if one_sided:
        txt += tr(" Bayes 因子は常に両側の対立仮説のものです(片側の指定は P 値だけに適用)。", " The Bayes factor is always for the two-sided alternative (the one-tailed choice applies to the P value only).")
    return txt


# Labels for the strength of evidence: Lee & Wagenmakers (2013), adapted from Jeffreys (1961). The larger of BF10 and
# BF01 is compared with the limits; a value exactly on a limit takes the stronger label. Conventions, not rules.
EVIDENCE = [(3, "逸話的な(弱い)", "Anecdotal"), (10, "中程度の", "Moderate"), (30, "強い", "Strong"), (100, "非常に強い", "Very strong"), (math.inf, "極めて強い", "Extreme")]
# what the two hypotheses say, for the sentence that reads a Bayes factor: (H1 ja, H1 en, H0 ja, H0 en)
HYP_DIFF = ("差がある", "a difference", "差がない", "no difference")
HYP_MEAN = ("平均が仮説の値と違う", "a mean that differs from the hypothetical value", "平均が仮説の値と等しい", "a mean equal to the hypothetical value")
HYP_CORR = ("相関がある", "a correlation", "相関がない", "no correlation")


def bf_label(bf10, hyp: tuple) -> str | None:
    """"Moderate evidence for a difference": the conventional label of a Bayes factor."""
    if bf10 is None or not np.isfinite(bf10) or bf10 <= 0:
        return None
    if bf10 == 1:
        return tr("どちらの仮説も支持しない", "No evidence either way")
    big = bf10 if bf10 > 1 else 1 / bf10
    ja, en = next((j, e) for lim, j, e in EVIDENCE if big < lim)
    side_ja, side_en = (hyp[0], hyp[1]) if bf10 > 1 else (hyp[2], hyp[3])
    return tr(f"「{side_ja}」を支持する{ja}証拠", f"{en} evidence for {side_en}")


def bf_sentence(bf10, hyp: tuple, who: str = "") -> str | None:
    """"The data are 8.3 times more likely under the hypothesis of a difference than under ...": a Bayes factor in words."""
    if bf10 is None or not np.isfinite(bf10) or bf10 <= 0:
        return None
    pre = f"{who}: " if who else ""
    if bf10 == 1:
        return pre + tr("データは 2 つの仮説のもとで同じだけ起こりやすい(BF10 = 1)。", "The data are equally likely under the two hypotheses (BF10 = 1).")
    big = bf10 if bf10 > 1 else 1 / bf10
    fav, other = ((hyp[0], hyp[1]), (hyp[2], hyp[3])) if bf10 > 1 else ((hyp[2], hyp[3]), (hyp[0], hyp[1]))
    name = "BF10" if bf10 > 1 else "BF01"
    return pre + tr(f"データは、「{other[0]}」という仮説のもとでよりも「{fav[0]}」という仮説のもとで {big:.3g} 倍起こりやすい({name} = {big:.3g})。",
                    f"The data are {big:.3g} times more likely under the hypothesis of {fav[1]} than under the hypothesis of {other[1]} ({name} = {big:.3g}).")


def _bf_reading(out: dict, sentences: list) -> None:
    """The sentences that read the Bayes factors, and the note on the labels."""
    out["notes"] += [x for x in sentences if x]
    out["notes"].append(tr(
        "証拠の強さの呼び名は Lee と Wagenmakers (2013) の分類(Jeffreys 1961 を改めたもの)です: BF が 1〜3 = 逸話的(弱い)、3〜10 = 中程度、10〜30 = 強い、30〜100 = 非常に強い、100 超 = 極めて強い"
        "(BF10 と BF01 の大きい方で判定)。読みやすくするための慣例であって、判定の規則ではありません。Bayes 因子そのものの値を報告してください。",
        "The labels for the strength of evidence are those of Lee and Wagenmakers (2013), adapted from Jeffreys (1961): a Bayes factor of 1-3 is anecdotal, 3-10 moderate, 10-30 strong, 30-100 very strong, above 100 extreme "
        "(using the larger of BF10 and BF01). They are conventions to help reading, not rules for a decision; report the Bayes factor itself."))
    out["references"] = list(dict.fromkeys([*out.get("references", []), REFS["lee"], REFS["jeffreys_bf"]]))


EVIDENCE_ROW = ("証拠の強さ(Lee と Wagenmakers の分類)", "Strength of evidence (Lee and Wagenmakers)")

# Prior widths with a name in R's BayesFactor (its documentation of ttestBF and correlationBF), and the grid of the robustness plot
NAMED_R = [("medium", "√2/2", math.sqrt(2) / 2), ("wide", "1", 1.0), ("ultrawide", "√2", math.sqrt(2))]
NAMED_KAPPA = [("medium.narrow", "1/√27", 1 / math.sqrt(27)), ("medium", "1/3", 1 / 3), ("wide", "1/√3", 1 / math.sqrt(3)), ("ultrawide", "1", 1.0)]
ROBUST_GRID = [round(0.05 * i, 2) for i in range(1, 41)]  # 0.05, 0.10 ... 2.00


def _robustness(out: dict, series: dict, chosen: float, named: list, symbol: str, x_label: str) -> None:
    """Adds the robustness check of a Bayes factor: BF10 against the width of the prior (a graph, key "bf_robust"), and
    a table of BF10 at the widths that have a name. `series`: name -> function(width) -> BF10 (the library call)."""
    def val(f, w):
        b = f(w)
        return float(b) if b is not None and np.isfinite(b) and b > 0 else None
    names = list(series)
    curves, lo, hi = [], [1 / 3], [3.0]
    for g in names:
        ys = [val(series[g], w) for w in ROBUST_GRID]
        keep = [(w, y) for w, y in zip(ROBUST_GRID, ys) if y is not None]
        if keep:
            curves.append({"group": g, "x": [w for w, _ in keep], "y": [y for _, y in keep]})
            lo.append(min(y for _, y in keep)); hi.append(max(y for _, y in keep))
    marks = [(tr(f"選んだ値 ({chosen:g})", f"chosen ({chosen:g})"), chosen)] + [(f"{nm} ({txt})", w) for nm, txt, w in named]
    table_rows = [[lab, *[val(series[g], w) for g in names]] for lab, w in marks]
    out["sections"].append(section(tr("事前分布の幅を変えたときの Bayes 因子 (BF10)", "Bayes factor (BF10) at other prior widths"),
                                   [tr(f"事前分布の幅 {symbol}", f"Prior width {symbol}"), *names], table_rows))
    out["notes"].append(tr(
        f"頑健性のグラフ: 事前分布の幅 {symbol} を {ROBUST_GRID[0]:g} から {ROBUST_GRID[-1]:g} まで変えて、同じライブラリ関数で BF10 を計算し直したものです。点は選んだ幅と、名前のついた幅"
        f"(R の BayesFactor パッケージの呼び名: {'、'.join(f'{nm} = {txt}' for nm, txt, _ in named)})。破線は BF10 = 1、3、1/3 です。幅を変えても結論が変わらなければ、結果は事前分布の選び方に左右されにくいといえます。",
        f"Robustness plot: BF10 recomputed by the same library function for prior widths {symbol} from {ROBUST_GRID[0]:g} to {ROBUST_GRID[-1]:g}. The points mark the chosen width and the widths that have a name "
        f"(as named in the R package BayesFactor: {', '.join(f'{nm} = {txt}' for nm, txt, _ in named)}). The dashed lines are at BF10 = 1, 3 and 1/3. If the conclusion is the same over the range, the result does not depend much on the choice of prior."))
    out["references"] = list(dict.fromkeys([*out.get("references", []), REFS["morey"]]))
    if not curves:
        return
    pts = [(w, [r[1 + j] for j in range(len(names))]) for (_, w), r in zip(marks, table_rows)]
    tab = {"type": "xy", "groups": names, "nrep": 1, "xTitle": "", "rowLabels": [repr(float(w)) for w, _ in pts],
           "values": [[["" if y is None else repr(y)] for y in ys] for _, ys in pts]}
    spec = {"error": "none", "showPoints": True, "connect": False, "legend": len(names) > 1, "curves": curves, "yLog": True, "logPlain": True, "hLines": "1, 3, 0.333333",
            "xLabel": x_label, "yLabel": "BF10", "xMin": 0, "yMin": min(lo) / 1.5, "yMax": max(hi) * 1.5}
    if len(names) == 1:  # one curve: the points carry their names (a named width next to the chosen one shares its label)
        same = [nm for nm, _txt, w in named if abs(w - chosen) <= 0.01 * chosen]
        spec["labels"] = [{"x": float(w), "y": r[1], "text": lab + (f" ≈ {same[0]}" if i == 0 and same else "")}
                          for i, ((lab, w), r) in enumerate(zip(marks, table_rows)) if r[1] is not None and not (i > 0 and abs(w - chosen) <= 0.01 * chosen)]
        spec["labelRepel"] = spec["labelAvoidLines"] = True
    out["graphs"].append({"key": "bf_robust", "name": tr("Bayes 因子の頑健性", "Bayes factor robustness"), "table": tab, "spec": spec})


def ttest_bayes(out: dict, test: str, t_stat, nx: int, ny: int, opt: dict) -> None:
    """Adds the JZS Bayes factor of a two-group t test to its result (two_group)."""
    if opt.get("bf_robust"):
        out.setdefault("graphs", [])  # asked for: a graph sheet without a graph says so instead of showing another graph
    if test in ("welch_t", "lognormal_welch_t"):
        out["notes"].append(tr("Bayes 因子 (JZS) は 2 群の SD が等しいと仮定する t 統計量に対して定義されているため、Welch の検定では報告しません。",
                               "The (JZS) Bayes factor is defined for the t statistic that assumes equal SDs, so it is not reported with Welch's test."))
        return
    if test not in BF_TESTS:
        return
    import pingouin as pg
    r = bf_scale(opt)
    paired = test in ("paired_t", "ratio_paired_t")
    bf10 = pg.bayesfactor_ttest(float(t_stat), int(nx), int(ny), paired=paired, r=r)
    out["sections"].append(section(tr("Bayes 因子", "Bayes factor"), [tr("項目", "Item"), tr("値", "Value")], [
        ["BF10", _bf_rows(bf10)[0]], ["BF01", _bf_rows(bf10)[1]], [tr(*EVIDENCE_ROW), bf_label(bf10, HYP_DIFF)], [tr("事前分布の尺度 r (Cauchy)", "Prior scale r (Cauchy)"), r]]))
    out["notes"].append(_bf_note(opt.get("tails") == "one") + tr(
        " 効果量の事前分布は尺度 r の Cauchy 分布です (JZS)。" + ("対数に変換した値の t 統計量から計算しています。" if test in ("lognormal_t", "ratio_paired_t") else ""),
        " The prior on the effect size is a Cauchy distribution with scale r (JZS)." + (" It is computed from the t statistic of the log-transformed values." if test in ("lognormal_t", "ratio_paired_t") else "")))
    out["methods"].append(f"pingouin.bayesfactor_ttest(t, nx, ny, paired={paired}, r={r:g}) — {lib('pingouin')}")
    out["references"] = list(dict.fromkeys([*out.get("references", []), REFS["rouder"], REFS["pingouin"]]))
    _bf_reading(out, [bf_sentence(bf10, HYP_DIFF)])
    if opt.get("bf_robust"):
        _robustness(out, {"BF10": lambda w: pg.bayesfactor_ttest(float(t_stat), int(nx), int(ny), paired=paired, r=w)}, r, NAMED_R, "r",
                    tr("事前分布の尺度 r (Cauchy)", "Prior scale r (Cauchy)"))


def one_sample_bayes(out: dict, results: dict, sizes: dict, names: list, opt: dict) -> None:
    """Adds the JZS Bayes factor of each one sample t test (one_sample; results: data set -> scipy result)."""
    import pingouin as pg
    if opt.get("bf_robust"):
        out.setdefault("graphs", [])
    r = bf_scale(opt)
    bfs = [_bf_rows(pg.bayesfactor_ttest(float(results[g].statistic), int(sizes[g]), r=r) if g in results else None) for g in names]
    out["sections"].append(section(tr("Bayes 因子", "Bayes factor"), ["", *names], [
        ["BF10", *[b[0] for b in bfs]], ["BF01", *[b[1] for b in bfs]], [tr(*EVIDENCE_ROW), *[bf_label(b[0], HYP_MEAN) for b in bfs]],
        [tr("事前分布の尺度 r (Cauchy)", "Prior scale r (Cauchy)"), *[r for _ in names]]]))
    out["notes"].append(_bf_note(opt.get("tails") == "one") + tr(" 効果量の事前分布は尺度 r の Cauchy 分布です (JZS)。", " The prior on the effect size is a Cauchy distribution with scale r (JZS)."))
    out["methods"].append(f"pingouin.bayesfactor_ttest(t, n, r={r:g}) — {lib('pingouin')}")
    out["references"] = list(dict.fromkeys([*out.get("references", []), REFS["rouder"], REFS["pingouin"]]))
    _bf_reading(out, [bf_sentence(b[0], HYP_MEAN, g if len(names) > 1 else "") for g, b in zip(names, bfs)])
    if opt.get("bf_robust"):
        series = {g: (lambda w, g=g: pg.bayesfactor_ttest(float(results[g].statistic), int(sizes[g]), r=w)) for g in names if g in results}
        _robustness(out, series, r, NAMED_R, "r", tr("事前分布の尺度 r (Cauchy)", "Prior scale r (Cauchy)"))


def correlation_bayes(out: dict, res: dict, pairs: list, cols: list, matrix: bool, method: str, opt: dict) -> None:
    """Adds the Bayes factor of each Pearson correlation (correlation; res: pair -> {"r", "n"})."""
    if opt.get("bf_robust"):
        out.setdefault("graphs", [])
    if method != "pearson":
        out["notes"].append(tr("Bayes 因子は Pearson の相関係数に対するものなので、Spearman の相関では報告しません。",
                               "The Bayes factor is for Pearson correlation coefficients; it is not reported for Spearman correlation."))
        return
    import pingouin as pg
    how = opt.get("bf_method", "ly")
    if how not in ("ly", "wetzels"):
        raise TableError(tr(f"未対応の Bayes 因子の方法です: {how}", f"Unknown Bayes factor method: {how}"))
    kappa = bf_kappa(opt)

    def bf(v):
        if not v or v.get("degenerate"):
            return None
        b = pg.bayesfactor_pearson(v["r"], v["n"], alternative="two-sided", method=how, kappa=kappa)
        return float(b) if np.isfinite(b) else None

    if matrix:
        rows = [[a, *[None if a == b else bf(res.get((a, b)) or res.get((b, a))) for b in cols]] for a in cols]
        s = section(tr("Bayes 因子 (BF10)", "Bayes factors (BF10)"), ["", *cols], rows)
        s["tab"] = tr("Bayes 因子", "Bayes factors")
        s2 = section(tr(*EVIDENCE_ROW), ["", *cols], [[r_[0], *[bf_label(v, HYP_CORR) for v in r_[1:]]] for r_ in rows])
        s2["tab"] = tr("Bayes 因子", "Bayes factors")
        sentences = []
    else:
        vals = [_bf_rows(bf(res[k])) for k in pairs]
        s = section(tr("Bayes 因子", "Bayes factor"), [""] + [f"{a} vs. {b}" for a, b in pairs], [
            ["BF10", *[v[0] for v in vals]], ["BF01", *[v[1] for v in vals]], [tr(*EVIDENCE_ROW), *[bf_label(v[0], HYP_CORR) for v in vals]]])
        s2 = None
        sentences = [bf_sentence(v[0], HYP_CORR, f"{a} vs. {b}" if len(pairs) > 1 else "") for (a, b), v in zip(pairs, vals)]
    out["sections"] += [s] + ([s2] if s2 else [])
    prior = (tr(f"相関係数の事前分布は幅 kappa = {kappa:g} の引き伸ばした beta 分布です(kappa = 1 は −1 から 1 の一様分布。Ly らの方法)。", f"The prior on the correlation is a stretched beta distribution of width kappa = {kappa:g} (kappa = 1 is uniform from -1 to 1; the method of Ly et al.).")
             if how == "ly" else tr("Wetzels と Wagenmakers の JZS Bayes 因子です(kappa は使いません)。", "The JZS Bayes factor of Wetzels and Wagenmakers (kappa is not used)."))
    out["notes"].append(tr("BF10 は、相関なしの帰無仮説に比べて対立仮説のもとでデータがどれだけ起こりやすいかの比です(BF01 = 1 / BF10)。常に両側の対立仮説のものです。",
                           "BF10 is how much more likely the data are under the alternative hypothesis than under the null hypothesis of no correlation (BF01 = 1 / BF10). It is always for the two-sided alternative.") + " " + prior)
    out["methods"].append(f"pingouin.bayesfactor_pearson(r, n, method={how!r}" + (f", kappa={kappa:g}" if how == "ly" else "") + f") — {lib('pingouin')}")
    out["references"] = list(dict.fromkeys([*out.get("references", []), REFS["ly" if how == "ly" else "wetzels"], REFS["pingouin"]]))
    _bf_reading(out, sentences)
    if opt.get("bf_robust"):
        if matrix:
            out["notes"].append(tr("頑健性のグラフは、相関行列では作りません(「各列と対照の列」か「2 つの列」を選んでください)。",
                                   "The robustness plot is not made for a correlation matrix (choose the correlation with a control column, or between two columns)."))
        elif how != "ly":
            out["notes"].append(tr("頑健性のグラフは、事前分布の幅 kappa を使う Ly らの方法のときだけ作ります。", "The robustness plot is made only with the method of Ly et al., which has the prior width kappa."))
        else:
            ok = [k for k in pairs if res[k] and not res[k].get("degenerate")]
            series = {f"{a} vs. {b}": (lambda w, k=(a, b): pg.bayesfactor_pearson(res[k]["r"], res[k]["n"], alternative="two-sided", method="ly", kappa=w)) for a, b in ok}
            if series:
                _robustness(out, series, kappa, NAMED_KAPPA, "kappa", tr("事前分布の幅 kappa", "Prior width kappa"))


def binomial_bayes(out: dict, k: int, n: int, p0: float, first: str, opt: dict) -> None:
    """Adds the Bayes factor of the binomial test (goodness_of_fit with two rows): the proportion of the first row is p0,
    against a Beta(a, b) prior on the proportion."""
    import pingouin as pg

    def shape(key, name):
        v = opt.get(key)
        v = 1.0 if v in (None, "") else _number(v, f"事前分布の {name}", f"the prior parameter {name}")
        if v <= 0:
            raise TableError(tr(f"事前分布の {name} は正の数にしてください。", f"The prior parameter {name} must be positive."))
        return v
    a, b = shape("bf_a", "a"), shape("bf_b", "b")
    if not 0 < p0 < 1:
        out["notes"].append(tr("期待される割合が 0 または 1 のときは、Bayes 因子を計算できません。", "The Bayes factor cannot be computed when the expected proportion is 0 or 1."))
        return
    bf10 = pg.bayesfactor_binom(int(k), int(n), float(p0), a=a, b=b)
    hyp = (f"{first} の割合が {p0:.4g} と違う", f"a proportion of '{first}' that differs from {p0:.4g}", f"{first} の割合が {p0:.4g} である", f"a proportion of '{first}' equal to {p0:.4g}")
    out["sections"].append(section(tr("Bayes 因子", "Bayes factor"), [tr("項目", "Item"), tr("値", "Value")], [
        ["BF10", _bf_rows(bf10)[0]], ["BF01", _bf_rows(bf10)[1]], [tr(*EVIDENCE_ROW), bf_label(bf10, hyp)],
        [tr("事前分布 Beta(a, b) の a", "Prior Beta(a, b): a"), a], [tr("事前分布 Beta(a, b) の b", "Prior Beta(a, b): b"), b]]))
    out["notes"].append(tr(
        f"BF10 は、「{first}」の割合が期待値 ({p0:.4g}) に等しいという帰無仮説に比べて、対立仮説のもとでデータがどれだけ起こりやすいかの比です(BF01 = 1 / BF10)。"
        f"対立仮説では、割合の事前分布を Beta({a:g}, {b:g}) とします(a = b = 1 は 0 から 1 の一様分布)。",
        f"BF10 is how much more likely the data are under the alternative hypothesis than under the null hypothesis that the proportion of '{first}' equals the expected value ({p0:.4g}) (BF01 = 1 / BF10). "
        f"Under the alternative the prior on the proportion is Beta({a:g}, {b:g}) (a = b = 1 is uniform from 0 to 1)."))
    out["methods"].append(f"pingouin.bayesfactor_binom(k, n, p, a={a:g}, b={b:g}) — {lib('pingouin')}")
    out["references"] = list(dict.fromkeys([*out.get("references", []), REFS["jeffreys_bf"], REFS["pingouin"]]))
    _bf_reading(out, [bf_sentence(bf10, hyp)])


# ------------------------------------------------------------------------------ estimation plot
N_BOOT_DEFAULT = 9999      # scipy.stats.bootstrap's default number of resamples
SEED_DEFAULT = 20261214    # fixed, so the same data always give the same interval


def _mean_diff(x, c, axis=-1):
    return np.mean(x, axis=axis) - np.mean(c, axis=axis)


def boot_options(opt: dict) -> tuple[int, int]:
    try:
        n_boot = int(float(opt.get("n_boot") or N_BOOT_DEFAULT))
        seed = int(float(SEED_DEFAULT if opt.get("seed") in (None, "") else opt.get("seed")))
    except (TypeError, ValueError):
        raise TableError(tr("リサンプリングの回数と乱数の種は整数で入れてください。", "The number of resamples and the random seed must be whole numbers.")) from None
    if not 100 <= n_boot <= 1_000_000:
        raise TableError(tr("リサンプリングの回数は 100 以上 1,000,000 以下にしてください。", "The number of resamples must be between 100 and 1,000,000."))
    if seed < 0:
        raise TableError(tr("乱数の種は 0 以上の整数にしてください。", "The random seed must be a whole number, zero or above."))
    return n_boot, seed


def estimation_plot(table: dict, opt: dict) -> dict:
    """The data of every group and the difference between the mean of each group and that of the
    control group, with a bootstrap (BCa) confidence interval."""
    data = group_arrays(table)
    names = list(data)
    if len(names) < 2:
        raise TableError(tr("推定プロットには 2 つ以上のデータセット(列)が必要です。", "The estimation plot needs at least two data sets (columns)."))
    control = opt.get("control") if opt.get("control") in data else names[0]
    conf = conf_of(opt)
    n_boot, seed = boot_options(opt)
    small = [g for g in names if len(data[g]) < 2]
    if small:
        raise TableError(tr(f"各群に 2 つ以上の値が必要です: {'、'.join(small)}", f"Each group needs at least two values: {', '.join(small)}"))
    c = data[control]
    rows, items, failed = [], [], []
    for g in names:
        if g == control:
            continue
        x = data[g]
        diff = float(_mean_diff(x, c))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # a new generator with the same seed for each comparison: an interval does not depend on the other groups
            bs = stats.bootstrap((x, c), _mean_diff, n_resamples=n_boot, confidence_level=conf, method="BCa", vectorized=True,
                                 rng=np.random.default_rng(seed))
        lo, hi = float(bs.confidence_interval.low), float(bs.confidence_interval.high)
        if not (np.isfinite(lo) and np.isfinite(hi)):
            failed.append(g)
            rows.append([tr(f"{g} − {control}", f"{g} - {control}"), diff, None, None, len(x), len(c)])
            continue
        rows.append([tr(f"{g} − {control}", f"{g} - {control}"), diff, lo, hi, len(x), len(c)])
        items.append({"diff": diff, "lo": lo, "hi": hi, "tick": tr(f"{g}\n− {control}", f"{g}\n- {control}")})
    head = [tr("比較", "Comparison"), tr("平均の差", "Difference between means"), tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"),
            tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper"), tr("値の数", "Number of values"), tr(f"値の数 ({control})", f"Number of values ({control})")]
    s1 = section(tr(f"対照 ({control}) との平均の差", f"Differences between means, versus the control ({control})"), head, rows)
    s2 = section(tr("各群", "Groups"), [tr("群", "Group"), tr("値の数", "Number of values"), tr("平均", "Mean"), "SD"],
                 [[g, len(data[g]), float(np.mean(data[g])), float(np.std(data[g], ddof=1))] for g in names])
    notes = [tr(f"信頼区間はブートストラップ法 (BCa、バイアス補正と加速つき) です。各群から復元抽出を {n_boot:,} 回行い、乱数の種は {seed} に固定しているので、同じデータなら同じ結果になります。",
                f"The confidence intervals are bootstrap intervals (BCa, bias-corrected and accelerated): {n_boot:,} resamples drawn with replacement within each group, with the random seed fixed at {seed}, so the same data always give the same result."),
             tr("各群は対応のない(独立した)群として扱っています。信頼区間は比較ごとのもので、多重比較の補正はしていません。P 値は計算しません。",
                "The groups are treated as independent (unpaired). Each interval is for its own comparison, without correction for multiple comparisons. No P values are computed.")]
    if failed:
        notes.append(tr(f"信頼区間を計算できなかった比較: {'、'.join(failed)}(値がすべて同じ、など)。", f"No interval could be computed for: {', '.join(failed)} (for example because all values are identical)."))
    n = max(len(data[g]) for g in names)
    order = [control] + [g for g in names if g != control]  # the control first, the axis of differences starts at its mean
    tab = {"type": "column", "groups": order, "nrep": 1,
           "values": [[[repr(float(data[g][i]))] if i < len(data[g]) else [] for g in order] for i in range(n)]}
    out = {"title": tr("推定プロット(平均の差)", "Estimation plot (differences between means)"), "sections": [s1, s2], "notes": notes,
           "methods": [f"scipy.stats.bootstrap(method='BCa', n_resamples={n_boot}, confidence_level={conf:g}, rng=numpy.random.default_rng({seed})) — {lib('scipy')}"],
           "references": [REFS["bca"], REFS["estimation"]]}
    if items:
        out["graph"] = {"table": tab, "spec": {"style": "scatter", "error": "none", "showPoints": True, "meanLine": True, "legend": False,
                                               "width": max(3.6, 1.4 + 0.75 * (len(order) + len(items))),  # inches: room for the groups and the differences
                                               "estimation": {"items": items, "ref": float(np.mean(c)), "conf": pct(conf),
                                                              "label": tr(f"平均の差 (対 {control})", f"Difference between means (vs. {control})")}}}
    return out


# ------------------------------------------------------------------------------ volcano plot
def volcano_graph(rows: list, flags: list, opt: dict, a: str, b: str, ratio: bool, logit: bool, fdr: bool, corrected: bool, level: float) -> tuple[dict | None, list[str]]:
    """The graph of the row-wise tests: -log10(P) against the difference of each row (log2 of the ratio
    when the tests report ratios). `rows` are the rows of the result table: [label, mark, P, .., .., effect, ..., adjusted P].
    Nothing is computed beyond the logarithms of the plotted values. Returns (graph, notes)."""
    use_adj = opt.get("volcano_y") == "adjusted" and corrected
    pts = []
    for r, f in zip(rows, flags):
        p, eff, adj = r[2], r[5], r[-1]
        yv = adj if use_adj else p
        if f is None or p is None or eff is None or yv is None or not np.isfinite(eff) or not yv > 0 or (ratio and not eff > 0):
            continue
        pts.append({"text": str(r[0]), "x": float(np.log2(eff)) if ratio else float(eff), "y": float(-np.log10(yv)), "p": float(p), "found": bool(f)})
    if not pts:
        return None, []
    yes = tr("発見", "Discovery") if fdr else tr("有意", "Significant")
    no = tr("発見でない", "Not a discovery") if fdr else tr("有意でない", "Not significant")
    names = [no, yes]
    tab = {"type": "xy", "groups": names, "nrep": 1, "xTitle": "", "rowLabels": [repr(p["x"]) for p in pts],
           "values": [[[repr(p["y"])] if p["found"] == (g == yes) else [""] for g in names] for p in pts]}
    x_label = (tr(f"log2(比 {a} / {b})", f"log2(ratio {a} / {b})") if ratio else tr(f"差 (logit) ({a} − {b})", f"Difference (logit) ({a} - {b})") if logit
               else tr(f"差 ({a} − {b})", f"Difference ({a} - {b})"))
    y_name = (tr("q 値", "q value") if fdr else tr("補正後 P 値", "adjusted P value")) if use_adj else tr("P 値", "P value")
    notes = []
    line = None
    if use_adj or not corrected:  # the decision is "plotted value < level": the threshold is the level itself
        line = float(-np.log10(level))
        notes.append(tr(f"ボルケーノプロットの破線は判定の閾値({y_name} = {level:g})です。", f"The dashed line of the volcano plot is the threshold of the decision ({y_name} = {level:g})."))
    else:  # decided on adjusted values, plotted as raw P: the line sits at the largest P value that was still a discovery
        found = [p["p"] for p in pts if p["found"]]
        if found:
            line = float(-np.log10(max(found)))
            notes.append(tr(f"ボルケーノプロットの縦軸は補正前の P 値です。判定は補正後の値で行っているので、破線は{yes}と判定された行のうち最も大きい P 値 ({max(found):.4g}) の位置に引いています。",
                            f"The Y axis of the volcano plot is the uncorrected P value. The decision uses the corrected values, so the dashed line is drawn at the largest P value among the rows {'that are discoveries' if fdr else 'that are significant'} ({max(found):.4g})."))
        else:
            notes.append(tr(f"ボルケーノプロット: {yes}と判定された行がないので、閾値の線は引いていません。", f"Volcano plot: no row is {'a discovery' if fdr else 'significant'}, so no threshold line is drawn."))
    spec = {"error": "none", "showPoints": True, "connect": False, "legend": True, "xLabel": x_label, "yLabel": f"−log10({y_name})", "vLines": "0",
            "groupStyle": {no: {"color": "#9a9a9a", "marker": "o"}, yes: {"color": "#d62728", "marker": "o"}}}
    if line is not None:
        spec["hLines"] = f"{line:.6g}"
    if opt.get("volcano_labels"):
        spec["labels"] = [{"x": p["x"], "y": p["y"], "text": p["text"]} for p in pts if p["found"]]
        spec["labelRepel"] = spec["labelAvoidLines"] = True
    return {"table": tab, "spec": spec}, notes
