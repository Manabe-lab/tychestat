"""Analyses of column tables (one column per group).

No test statistic or P value is computed by hand: every number comes from scipy / statsmodels /
scikit-posthocs, and each result names the function used.
"""
from __future__ import annotations

import math
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import lilliefors, normal_ad
from statsmodels.stats.oneway import anova_oneway

from . import mc
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError, group_arrays, to_long

YES, NO = ("はい", "Yes"), ("いいえ", "No")


def yes_no(flag: bool) -> str:
    return tr(*YES) if flag else tr(*NO)


def conf_of(opt: dict) -> float:
    """Confidence level as a fraction (the option is given in percent; default 95)."""
    try:
        c = float(opt.get("conf", 95))
    except (TypeError, ValueError):
        c = 95.0
    if not 50 <= c < 100:
        raise TableError(tr("信頼水準は 50 以上 100 未満の値(%)にしてください。", "The confidence level must be at least 50 and below 100 (%)."))
    return c / 100


def pct(conf: float) -> str:
    return f"{conf * 100:g}%"


# --------------------------------------------------------------------------- descriptive statistics
DESCRIPTIVE_DEFAULT = ["minmax", "mean"]


def descriptive(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    if not data:
        raise TableError(tr("データがありません。", "There are no data."))
    items = set(opt.get("items") or DESCRIPTIVE_DEFAULT)
    conf = conf_of(opt)
    qmethod = opt.get("quantile", "weibull")
    if qmethod not in ("weibull", "linear"):
        raise TableError(tr("パーセンタイルの方法は weibull か linear です。", "The percentile method must be weibull or linear."))
    rows: dict[str, list] = {}

    def put(label, value):
        rows.setdefault(label, [label]).append(value)

    notes, methods, ref = [], [], []
    for v in data.values():
        n = len(v)
        put(tr("値の数", "Number of values"), n)
        if "minmax" in items:
            put(tr("最小値", "Minimum"), float(np.min(v)))
        if "quartiles" in items:
            q1, med, q3 = np.percentile(v, [25, 50, 75], method=qmethod)
            put(tr("25 パーセンタイル", "25% Percentile"), q1)
            put(tr("中央値", "Median"), med)
            put(tr("75 パーセンタイル", "75% Percentile"), q3)
        if "minmax" in items:
            put(tr("最大値", "Maximum"), float(np.max(v)))
        if "mean" in items or "ci_mean" in items:
            mean = float(np.mean(v))
            sem = float(stats.sem(v)) if n > 1 else np.nan
        if "mean" in items:
            put(tr("平均", "Mean"), mean)
            put(tr("標準偏差 (SD)", "Std. Deviation"), float(np.std(v, ddof=1)) if n > 1 else np.nan)
            put(tr("標準誤差 (SEM)", "Std. Error of Mean"), sem)
        if "ci_mean" in items:
            lo, hi = stats.t.interval(conf, n - 1, loc=mean, scale=sem) if n > 1 and sem > 0 else (np.nan, np.nan)
            put(tr(f"平均の {pct(conf)} CI 下限", f"Lower {pct(conf)} CI of mean"), lo)
            put(tr(f"平均の {pct(conf)} CI 上限", f"Upper {pct(conf)} CI of mean"), hi)
        if "ci_median" in items:
            ci = stats.quantile_test(v, q=float(np.median(v)), p=0.5).confidence_interval(conf) if n > 1 else None
            put(tr(f"中央値の {pct(conf)} CI 下限", f"Lower {pct(conf)} CI of median"), ci.low if ci else np.nan)
            put(tr(f"中央値の {pct(conf)} CI 上限", f"Upper {pct(conf)} CI of median"), ci.high if ci else np.nan)
        if "cv" in items:
            put(tr("変動係数 (CV)", "Coefficient of variation"), float(stats.variation(v, ddof=1)) if n > 1 else np.nan)
        if "geomean" in items:
            ok = np.all(v > 0)
            put(tr("幾何平均", "Geometric mean"), float(stats.gmean(v)) if ok else np.nan)
            put(tr("幾何 SD 係数", "Geometric SD factor"), float(stats.gstd(v)) if ok and n > 1 else np.nan)
        if "hmean" in items:
            put(tr("調和平均", "Harmonic mean"), float(stats.hmean(v)) if np.all(v > 0) else np.nan)
        if "skew" in items:
            put(tr("歪度", "Skewness"), float(stats.skew(v, bias=False)) if n > 2 else np.nan)
            put(tr("尖度", "Kurtosis"), float(stats.kurtosis(v, bias=False)) if n > 3 else np.nan)
        if "sum" in items:
            put(tr("合計", "Sum"), float(np.sum(v)))
    if "quartiles" in items:
        notes.append(tr(
            "パーセンタイルは (n+1)p 法(Hyndman & Fan の type 6)です。" if qmethod == "weibull" else
            "パーセンタイルは線形補間(Hyndman & Fan の type 7、R と Excel PERCENTILE.INC の既定)です。",
            "Percentiles use the (n+1)p method (Hyndman & Fan type 6)." if qmethod == "weibull" else
            "Percentiles use linear interpolation (Hyndman & Fan type 7, the default of R and Excel PERCENTILE.INC)."))
        methods.append(f"numpy.percentile(method='{qmethod}') — {lib('numpy')}")
        ref.append("quantile")
    if "ci_median" in items:
        notes.append(tr("中央値の信頼区間は二項分布にもとづく方法で、区間の両端は実際のデータの値です(補間しません)。実際の信頼水準は指定した値以上になります。n が小さいと計算できないことがあります。",
                        "The CI of the median uses the binomial method: its limits are actual data values (no interpolation), and the true confidence level is at least the level asked for. It may not be computable for small n."))
        methods.append(f"scipy.stats.quantile_test(p=0.5).confidence_interval — {lib('scipy')}")
    if "skew" in items:
        notes.append(tr("歪度と尖度は標本の偏りを補正した値(Excel の SKEW / KURT と同じ)で、尖度は正規分布で 0 になります。",
                        "Skewness and kurtosis are the bias-corrected sample values (as Excel SKEW / KURT); kurtosis is 0 for a Gaussian distribution."))
    if "geomean" in items or "hmean" in items:
        notes.append(tr("幾何平均と調和平均は、0 以下の値があると計算できません。",
                        "The geometric and harmonic means cannot be computed when any value is zero or negative."))
    methods.insert(0, f"numpy / scipy.stats (sem, t.interval, variation, gmean, gstd, hmean, skew, kurtosis) — {lib('numpy')}, {lib('scipy')}")
    title = tr("記述統計", "Descriptive statistics")
    return {"title": title, "sections": [section(title, ["", *data.keys()], list(rows.values()))],
            "notes": notes, "references": refs(*ref), "methods": methods}


# --------------------------------------------------------------------------- normality tests
NORMALITY = {
    "ad": ("Anderson-Darling 検定", "Anderson-Darling test", "A2*", 8),
    "dagostino": ("D'Agostino-Pearson のオムニバス検定", "D'Agostino & Pearson test", "K2", 8),
    "shapiro": ("Shapiro-Wilk 検定", "Shapiro-Wilk test", "W", 3),
    "ks": ("Kolmogorov-Smirnov 検定(Lilliefors の P 値)", "Kolmogorov-Smirnov test", "KS distance", 5),
}


def normality(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    if not data:
        raise TableError(tr("データがありません。", "There are no data."))
    tests = [t for t in (opt.get("tests") or list(NORMALITY)) if t in NORMALITY]
    try:
        alpha = float(opt.get("alpha", 0.05))
    except (TypeError, ValueError):
        alpha = 0.05
    sections = []
    for key in tests:
        ja, en, stat_name, nmin = NORMALITY[key]
        r_stat, r_p = [stat_name], [tr("P 値", "P value")]
        r_pass = [tr(f"正規性の検定を通過 (alpha={alpha:g})?", f"Passed normality test (alpha={alpha:g})?")]
        r_sum = [tr("P 値の要約", "P value summary")]
        for v in data.values():
            if len(v) < nmin or np.ptp(v) == 0:
                short = tr(f"n が {nmin} 未満", f"N too small (< {nmin})") if len(v) < nmin else tr("計算不可", "Not computed")
                r_stat.append(None), r_p.append(None), r_pass.append(short), r_sum.append("")
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if key == "ad":
                    s, p = normal_ad(v)
                elif key == "dagostino":
                    s, p = stats.normaltest(v)
                elif key == "shapiro":
                    s, p = stats.shapiro(v)
                else:
                    s, p = lilliefors(v, dist="norm", pvalmethod="approx")
            r_stat.append(float(s)), r_p.append(float(p)), r_pass.append(yes_no(p > alpha)), r_sum.append(stars(p))
        sections.append(section(tr(ja, en), ["", *data.keys()], [r_stat, r_p, r_pass, r_sum]))
    notes = [tr("「通過」は P > alpha を意味します。n が小さいと検出力が低い点に注意してください。推奨は D'Agostino-Pearson の検定です。",
                "A data set passes when P > alpha. With small samples these tests have little power. The D'Agostino-Pearson test is the recommended one.")]
    if "ks" in tests:
        notes.append(tr("Kolmogorov-Smirnov 検定の P 値は Dallal-Wilkinson-Lilliefors の近似で、0.10 を超える値は正確ではありません。互換性のために残してある検定で、推奨されません。",
                        "The Kolmogorov-Smirnov P value uses the Dallal-Wilkinson-Lilliefors approximation and is not accurate above 0.10. The test is kept for compatibility and is not recommended."))
    return {
        "title": tr("正規性の検定", "Normality tests"), "sections": sections, "notes": notes,
        "references": refs(*[{"ad": "ad", "dagostino": "dagostino", "shapiro": "shapiro", "ks": "lilliefors"}[k] for k in tests]),
        "methods": [f"statsmodels.stats.diagnostic.normal_ad / lilliefors(pvalmethod='approx') — {lib('statsmodels')}",
                    f"scipy.stats.normaltest / shapiro — {lib('scipy')}"],
    }


# --------------------------------------------------------------------------- two groups
def _paired(table: dict, a: str, b: str):
    df = to_long(table)
    wide = df[df["group"].isin([a, b])].pivot_table(index="row", columns="group", values="value", aggfunc="first")
    if a not in wide or b not in wide:
        raise TableError(tr("対応のある検定には両方の群にデータが必要です。", "A paired test needs data in both columns."))
    wide = wide.dropna()
    return wide[a].to_numpy(float), wide[b].to_numpy(float)


# Exact rank-test P values with ties are found by enumerating every arrangement (scipy
# PermutationMethod); beyond these sizes that is not practical and the approximation is used.
_MW_ENUM_LIMIT = 3_000_000
_SR_ENUM_PAIRS = 21


def mw_plan(x: np.ndarray, y: np.ndarray, how: str = "auto") -> tuple[str, bool]:
    """Which scipy method computes the Mann-Whitney P value: "auto" (scipy's own default rule),
    "exact", "perm" (exact by enumerating every arrangement, needed with ties) or "asymptotic".
    The second value is True when an exact value was wanted but could not be computed.

    Rule for "auto": exact P (also with ties) when the smaller group has at most 100 values."""
    if how == "scipy":
        return "auto", False
    ties = len(np.unique(np.concatenate([x, y]))) < len(x) + len(y)
    want_exact = how == "exact" or (how == "auto" and min(len(x), len(y)) <= 100)
    if how == "asymptotic" or not want_exact:
        return "asymptotic", False
    if not ties:
        return "exact", False
    if math.comb(len(x) + len(y), len(x)) <= _MW_ENUM_LIMIT:
        return "perm", False
    return "asymptotic", True


def rank_sum_test(x: np.ndarray, y: np.ndarray, how: str = "auto"):
    """Mann-Whitney test. Returns (result, 'exact'|'approximate', limited?)."""
    plan, limited = mw_plan(x, y, how)
    method = stats.PermutationMethod(n_resamples=np.inf) if plan == "perm" else plan
    r = stats.mannwhitneyu(x, y, alternative="two-sided", method=method)
    if plan == "auto":  # scipy: exact only for n <= 8 without ties
        small = min(len(x), len(y)) <= 8 and len(np.unique(np.concatenate([x, y]))) == len(x) + len(y)
        return r, "exact" if small else "approximate", False
    return r, "exact" if plan in ("exact", "perm") else "approximate", limited


def rank_sum_one_sided(x: np.ndarray, y: np.ndarray, how: str = "auto") -> float:
    """One-tailed Mann-Whitney P value in the direction the data went: the smaller of the two one-sided P values
    scipy computes (same method as the two-tailed test). Half the two-tailed P is not the same thing for an exact
    test: the two-tailed P is capped at 1, and the distribution of U is discrete."""
    plan, _ = mw_plan(x, y, how)
    method = stats.PermutationMethod(n_resamples=np.inf) if plan == "perm" else plan
    return float(min(stats.mannwhitneyu(x, y, alternative=alt, method=method).pvalue for alt in ("less", "greater")))


def sr_plan(px: np.ndarray, py: np.ndarray, pratt: bool = False, how: str = "auto") -> tuple[str, bool]:
    """Which scipy method computes the Wilcoxon signed-rank P value (as mw_plan).

    Rule for "auto": exact P (also with ties) for fewer than 200 pairs."""
    if how == "scipy":
        return "auto", False
    d = (px - py)[px != py]
    n_ranked = len(px) if pratt else len(d)
    plain = len(np.unique(np.abs(d))) == len(d) and (not pratt or len(d) == len(px))
    if n_ranked < 200 and plain:
        return "exact", False
    if n_ranked < 200 and len(d) <= _SR_ENUM_PAIRS:
        return "perm", False
    return "asymptotic", n_ranked < 200


def signed_rank(px: np.ndarray, py: np.ndarray, pratt: bool = False, how: str = "auto"):
    """Wilcoxon matched-pairs signed rank test. Zero differences are dropped (Wilcoxon's method)
    or kept in the ranking (Pratt's method). Returns (result, 'exact'|'approximate', non-zero
    differences, limited?)."""
    d = (px - py)[px != py]
    zero = "pratt" if pratt else "wilcox"
    plan, limited = sr_plan(px, py, pratt, how)
    if plan == "auto":  # scipy >= 1.15: exact for <= 50 pairs without ties or zeros; with ties or zeros, a complete
        # (deterministic) permutation test for <= 13 pairs counting the zeros; otherwise the normal approximation
        r = stats.wilcoxon(px, py, zero_method=zero, alternative="two-sided", method="auto")
        simple = len(d) == len(px) and len(np.unique(np.abs(d))) == len(d)
        exact = len(px) <= 50 if simple else len(px) <= 13
        return r, "exact" if exact else "approximate", d, False
    if plan == "asymptotic":
        r = stats.wilcoxon(px, py, zero_method=zero, alternative="two-sided", method="asymptotic", correction=True)
        return r, "approximate", d, limited
    method = stats.PermutationMethod(n_resamples=np.inf) if plan == "perm" else "exact"
    return stats.wilcoxon(px, py, zero_method=zero, alternative="two-sided", method=method), "exact", d, False


def signed_rank_one_sided(px: np.ndarray, py: np.ndarray, pratt: bool = False, how: str = "auto") -> float:
    """One-tailed Wilcoxon signed-rank P value in the direction the data went: the smaller of the two one-sided
    P values scipy computes, by the method of the two-tailed test (as rank_sum_one_sided)."""
    zero = "pratt" if pratt else "wilcox"
    plan, _ = sr_plan(px, py, pratt, how)
    if plan == "asymptotic":
        kw = {"method": "asymptotic", "correction": True}
    else:
        kw = {"method": stats.PermutationMethod(n_resamples=np.inf) if plan == "perm" else plan}
    return float(min(stats.wilcoxon(px, py, zero_method=zero, alternative=alt, **kw).pvalue for alt in ("less", "greater")))


_KW_ENUM_LIMIT = 500_000   # arrangements enumerated for an exact Kruskal-Wallis P value
_FR_ENUM_LIMIT = 100_000   # ... and for an exact Friedman P value


def kw_exact_possible(samples: list[np.ndarray]) -> bool:
    count = math.factorial(sum(len(v) for v in samples))
    for v in samples:
        count //= math.factorial(len(v))
    return count <= _KW_ENUM_LIMIT


def kruskal_exact(samples: list[np.ndarray]) -> float:
    """Exact Kruskal-Wallis P value: the statistic of every possible assignment of the values to the groups."""
    r = stats.permutation_test(tuple(samples), lambda *s, axis=-1: stats.kruskal(*s, axis=axis).statistic,
                               permutation_type="independent", n_resamples=np.inf, alternative="greater", vectorized=True)
    return float(r.pvalue)


def friedman_exact_possible(k: int, n: int) -> bool:
    return math.factorial(k) ** n <= _FR_ENUM_LIMIT


def friedman_exact(columns: list[np.ndarray]) -> float:
    """Exact Friedman P value: every permutation of the values within each row (subject)."""
    r = stats.permutation_test(tuple(columns), lambda *s, axis=-1: stats.friedmanchisquare(*s, axis=axis).statistic,
                               permutation_type="samples", n_resamples=np.inf, alternative="greater", vectorized=True)
    return float(r.pvalue)


TESTS2 = {
    "unpaired_t": ("対応のない t 検定", "Unpaired t test"),
    "welch_t": ("Welch の補正つき対応のない t 検定", "Unpaired t test with Welch's correction"),
    "paired_t": ("対応のある t 検定", "Paired t test"),
    "ratio_paired_t": ("比の対応のある t 検定", "Ratio paired t test"),
    "lognormal_t": ("lognormal の t 検定", "Lognormal t test"),
    "lognormal_welch_t": ("lognormal の Welch の t 検定", "Lognormal Welch's t test"),
    "mann_whitney": ("Mann-Whitney 検定", "Mann-Whitney test"),
    "ks": ("Kolmogorov-Smirnov 検定", "Kolmogorov-Smirnov test"),
    "wilcoxon": ("Wilcoxon の対応のある符号付き順位検定", "Wilcoxon matched-pairs signed rank test"),
}


def two_group(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    names = list(data)
    a = opt.get("a") or (names[0] if names else None)
    b = opt.get("b") or (names[1] if len(names) > 1 else None)
    if a not in data or b not in data or a == b:
        raise TableError(tr("この解析にはちょうど 2 つのデータセット(列)が必要です。", "This analysis needs exactly two data sets (columns)."))
    test = opt.get("test", "unpaired_t")
    if test not in TESTS2:
        raise TableError(tr(f"未対応の検定です: {test}", f"Unknown test: {test}"))
    conf = conf_of(opt)
    one_sided = opt.get("tails") == "one"
    if opt.get("direction") == "b_a":  # report differences as second - first
        a, b = b, a
    x, y = data[a], data[b]
    title = tr(*TESTS2[test])
    item, val = tr("項目", "Item"), tr("値", "Value")
    P = tr("P 値", "P value")
    tails = [tr("片側 / 両側 P 値?", "One- or two-tailed P value?"), tr("片側", "One-tailed") if one_sided else tr("両側", "Two-tailed")]
    sig = tr("有意差あり (P < 0.05)?", "Significantly different (P < 0.05)?")
    summ = tr("P 値の要約", "P value summary")
    exact_q = tr("正確な P 値か近似か?", "Exact or approximate P value?")
    notes, methods, ref = [], [], []

    def pval(p2):
        return float(p2) / 2 if one_sided else float(p2)

    if one_sided and test in ("mann_whitney", "wilcoxon"):
        stat = "U" if test == "mann_whitney" else "W"
        notes.append(tr(f"片側 P 値は、データが動いた向きの片側検定の P 値です(scipy が同じ方法で計算する 2 つの片側 P 値の小さい方)。{stat} の分布は離散的なので、両側 P 値の半分とは一致しないことがあります。",
                        "The one-tailed P value is that of the one-sided test in the direction the data went (the smaller of the two one-sided P values scipy computes by the same method). "
                        f"The distribution of {stat} is discrete, so it need not equal half the two-tailed P value."))
    elif one_sided and test != "ks":
        notes.append(tr("片側 P 値は、効果が予測した向きに出たものとして、両側 P 値の半分を報告しています。",
                        "The one-tailed P value is half the two-tailed value, assuming the effect went in the predicted direction."))
    sections = [section(tr("解析したデータ", "Table Analyzed"), [item, val],
                        [[tr("列", "Column") + " A", a], ["vs.", "vs."], [tr("列", "Column") + " B", b]])]

    if test in ("unpaired_t", "welch_t"):
        if len(x) < 2 or len(y) < 2:
            raise TableError(tr("各群に 2 つ以上の値が必要です。", "Each group needs at least two values."))
        eq = test == "unpaired_t"
        r = stats.ttest_ind(x, y, equal_var=eq)
        ci = r.confidence_interval(conf)
        p = pval(r.pvalue)
        diff = float(np.mean(x) - np.mean(y))
        long = pd.DataFrame({"v": np.concatenate([x, y]), "g": ["a"] * len(x) + ["b"] * len(y)})
        r2 = smf.ols("v ~ C(g)", long).fit().rsquared
        sections.append(section(title, [item, val], [
            [P, p], [summ, stars(p)], [sig, yes_no(p < 0.05)], tails,
            [tr("Welch の補正つき t, df", "Welch-corrected t, df") if not eq else "t, df", f"t={r.statistic:.4g}, df={r.df:.4g}"],
        ]))
        sections.append(section(tr("差の大きさ", "How big is the difference?"), [item, val], [
            [tr(f"{a} の平均", f"Mean of {a}"), float(np.mean(x))], [tr(f"{b} の平均", f"Mean of {b}"), float(np.mean(y))],
            [tr(f"平均の差 ({a} − {b})", f"Difference between means ({a} - {b})"), diff],
            [tr("差の標準誤差", "SEM of difference"), diff / r.statistic if r.statistic else np.nan],
            [tr(f"差の {pct(conf)} CI 下限", f"{pct(conf)} confidence interval, lower"), ci.low],
            [tr(f"差の {pct(conf)} CI 上限", f"{pct(conf)} confidence interval, upper"), ci.high],
            [tr("R²(イータ二乗)", "R squared (eta squared)"), r2],
        ]))
        if eq and opt.get("f_test", True):
            from . import rbridge, rjobs  # optional: only when R is installed
            if rbridge.capabilities()["base"]:
                try:
                    ft = rjobs.run(rjobs.job_var_test(x, y))
                    big = ft["F"] >= 1  # reported as larger variance / smaller variance
                    sections.append(section(tr("分散を比べる F 検定", "F test to compare variances"), [item, val], [
                        ["F, DFn, Dfd", f"{ft['F'] if big else 1 / ft['F']:.4g}, {int(ft['dfn'] if big else ft['dfd'])}, {int(ft['dfd'] if big else ft['dfn'])}"],
                        [P, ft["p"]], [summ, stars(ft["p"])], [sig, yes_no(ft["p"] < 0.05)]]))
                    methods.append(f"R: stats::var.test — {rbridge.capabilities()['version']}")
                except TableError:
                    notes.append(tr("分散の F 検定は計算できませんでした(R のエラー)。", "The F test to compare variances could not be computed (R error)."))
        sections.append(section(tr("解析したデータの数", "Data analyzed"), [item, val], [
            [tr(f"標本の大きさ ({a})", f"Sample size, {a}"), len(x)], [tr(f"標本の大きさ ({b})", f"Sample size, {b}"), len(y)]]))
        if opt.get("effect_sizes"):  # Cohen's d (difference / pooled SD) and Hedges' g
            import pingouin as pg
            d_ = float(pg.compute_effsize(x, y, paired=False, eftype="cohen"))
            g_ = float(pg.compute_effsize(x, y, paired=False, eftype="hedges"))
            sections.append(section(tr("効果量", "Effect size"), [item, val], [
                [tr("Cohen の d(平均の差 ÷ プールした SD)", "Cohen's d (difference / pooled SD)"), d_],
                [tr("Hedges の g(小標本の偏りを補正した d)", "Hedges' g (d corrected for small-sample bias)"), g_]]))
            notes.append(tr("Hedges の g は d × (1 − 3 / (4(n1 + n2) − 9))(Hedges 1981 の近似、pingouin の式)。",
                            "Hedges' g = d × (1 − 3 / (4(n1 + n2) − 9)) (Hedges' 1981 approximation, as pingouin computes it)."))
            methods.append(f"pingouin.compute_effsize(eftype='cohen' / 'hedges') — {lib('pingouin')}")
            ref += ["hedges_g"]
        methods += [f"scipy.stats.ttest_ind(equal_var={eq}) — {lib('scipy')}", f"R²: statsmodels OLS — {lib('statsmodels')}"]
        ref += ["student"] if eq else ["welch_t"]
        raw_p = r.pvalue
    elif test in ("lognormal_t", "lognormal_welch_t"):
        # t test on the logarithms, results back-transformed to a ratio of geometric means
        if len(x) < 2 or len(y) < 2:
            raise TableError(tr("各群に 2 つ以上の値が必要です。", "Each group needs at least two values."))
        if np.any(x <= 0) or np.any(y <= 0):
            raise TableError(tr("lognormal の t 検定は、0 以下の値があると計算できません(lognormal 分布は正の値だけです)。",
                                "The lognormal t test cannot be computed with zero or negative values (lognormal distributions hold only positive values)."))
        eq = test == "lognormal_t"
        lx, ly = np.log10(x), np.log10(y)
        r = stats.ttest_ind(lx, ly, equal_var=eq)
        ci = r.confidence_interval(conf)
        p = pval(r.pvalue)
        gx, gy = 10 ** float(np.mean(lx)), 10 ** float(np.mean(ly))
        sections.append(section(title, [item, val], [
            [P, p], [summ, stars(p)], [sig, yes_no(p < 0.05)], tails,
            [tr("Welch の補正つき t, df(対数)", "Welch-corrected t, df (logs)") if not eq else tr("t, df(対数)", "t, df (logs)"), f"t={r.statistic:.4g}, df={r.df:.4g}"],
        ]))
        sections.append(section(tr("差の大きさ(幾何平均の比)", "How big is the difference? (ratio of geometric means)"), [item, val], [
            [tr(f"{a} の幾何平均", f"Geometric mean of {a}"), gx], [tr(f"{b} の幾何平均", f"Geometric mean of {b}"), gy],
            [tr(f"{a} の幾何 SD 因子", f"Geometric SD factor of {a}"), 10 ** float(np.std(lx, ddof=1))], [tr(f"{b} の幾何 SD 因子", f"Geometric SD factor of {b}"), 10 ** float(np.std(ly, ddof=1))],
            [tr(f"幾何平均の比 ({a} / {b})", f"Ratio of geometric means ({a}/{b})"), gx / gy],
            [tr(f"比の {pct(conf)} CI 下限", f"{pct(conf)} confidence interval of ratio, lower"), 10 ** float(ci.low)],
            [tr(f"比の {pct(conf)} CI 上限", f"{pct(conf)} confidence interval of ratio, upper"), 10 ** float(ci.high)],
        ]))
        sections.append(section(tr("解析したデータの数", "Data analyzed"), [item, val], [
            [tr(f"標本の大きさ ({a})", f"Sample size, {a}"), len(x)], [tr(f"標本の大きさ ({b})", f"Sample size, {b}"), len(y)]]))
        notes.append(tr("値を対数に変換して t 検定を行い、結果を元の尺度(幾何平均の比)に戻しています(lognormal t 検定)。対数の底は比・CI・P 値に影響しません。",
                        "The values were log-transformed, a t test was run on the logs and the results were back-transformed to a ratio of geometric means (lognormal t test). The base of the logarithm does not change the ratio, CI or P value."))
        methods += [f"numpy.log10 + scipy.stats.ttest_ind(equal_var={eq}) — {lib('scipy')}"]
        ref += ["student"] if eq else ["welch_t"]
        raw_p = r.pvalue
    elif test in ("paired_t", "ratio_paired_t"):
        px, py = _paired(table, a, b)
        if len(px) < 2:
            raise TableError(tr("対になった行が 2 つ以上必要です。", "At least two complete pairs (rows) are needed."))
        ratio = test == "ratio_paired_t"
        if ratio:
            if np.any(px <= 0) or np.any(py <= 0):
                raise TableError(tr("比の対応のある t 検定は、0 以下の値があると計算できません。", "The ratio paired t test cannot be computed when any value is zero or negative."))
            lx, ly = np.log10(px), np.log10(py)
        else:
            lx, ly = px, py
        if np.ptp(lx - ly) == 0:
            raise TableError(tr("すべての対で差が同じため検定できません。", "The differences are all identical, so the test cannot be computed."))
        r = stats.ttest_rel(lx, ly)
        ci = r.confidence_interval(conf)
        p = pval(r.pvalue)
        sections.append(section(title, [item, val], [
            [P, p], [summ, stars(p)], [sig, yes_no(p < 0.05)], tails,
            ["t, df", f"t={r.statistic:.4g}, df={r.df:.4g}"], [tr("対の数", "Number of pairs"), len(px)],
        ]))
        if ratio:
            sections.append(section(tr("差の大きさ", "How big is the difference?"), [item, val], [
                [tr(f"比の幾何平均 ({a} / {b})", f"Geometric mean of ratios ({a} / {b})"), float(10 ** np.mean(lx - ly))],
                [tr(f"{pct(conf)} CI 下限", f"{pct(conf)} confidence interval, lower"), float(10 ** ci.low)],
                [tr(f"{pct(conf)} CI 上限", f"{pct(conf)} confidence interval, upper"), float(10 ** ci.high)],
            ]))
            notes.append(tr("すべての値の常用対数をとって対応のある t 検定を行い、平均の差と信頼区間を真数に戻しています。",
                            "A paired t test is run on the log10 of all values; the mean difference and its confidence interval are transformed back."))
        else:
            sections.append(section(tr("差の大きさ", "How big is the difference?"), [item, val], [
                [tr(f"差の平均 ({a} − {b})", f"Mean of differences ({a} - {b})"), float(np.mean(px - py))],
                [tr("差の SD", "SD of differences"), float(np.std(px - py, ddof=1))],
                [tr("差の標準誤差", "SEM of differences"), float(stats.sem(px - py))],
                [tr(f"{pct(conf)} CI 下限", f"{pct(conf)} confidence interval, lower"), ci.low],
                [tr(f"{pct(conf)} CI 上限", f"{pct(conf)} confidence interval, upper"), ci.high],
            ]))
        if len(px) > 2 and np.ptp(lx) > 0 and np.ptp(ly) > 0:
            pr = stats.pearsonr(lx, ly, alternative="greater")
            sections.append(section(tr("対応づけは有効だったか", "How effective was the pairing?"), [item, val], [
                [tr("相関係数 (r)", "Correlation coefficient (r)"), pr.statistic], [tr("P 値(片側)", "P value (one tailed)"), pr.pvalue],
                [summ, stars(pr.pvalue)], [tr("対応づけは有意に有効だったか?", "Was the pairing significantly effective?"), yes_no(pr.pvalue < 0.05)]]))
        notes.append(tr("同じ行の値を対として扱います。片方が空の行は除外しています。", "Values on the same row form a pair. Rows with a missing value are ignored."))
        methods.append(f"scipy.stats.ttest_rel / pearsonr(alternative='greater') — {lib('scipy')}")
        ref += ["student"]
        raw_p = r.pvalue
    elif test == "mann_whitney":
        r, how, limited = rank_sum_test(x, y, opt.get("p_method", "auto"))
        p = shown_p = rank_sum_one_sided(x, y, opt.get("p_method", "auto")) if one_sided else float(r.pvalue)
        ranks = stats.rankdata(np.concatenate([x, y]))
        u1 = float(r.statistic)
        sections.append(section(title, [item, val], [
            [P, p], [exact_q, tr("正確", "Exact") if how == "exact" else tr("近似", "Approximate")],
            [summ, stars(p)], [sig, yes_no(p < 0.05)], tails,
            [tr(f"順位和 ({a}, {b})", f"Sum of ranks in {a}, {b}"), f"{ranks[:len(x)].sum():g}, {ranks[len(x):].sum():g}"],
            [tr(f"平均順位 ({a})", f"Mean rank of {a}"), float(ranks[:len(x)].mean())],
            [tr(f"平均順位 ({b})", f"Mean rank of {b}"), float(ranks[len(x):].mean())],
            ["Mann-Whitney U", min(u1, len(x) * len(y) - u1)],
        ]))
        sections.append(section(tr("中央値の差", "Difference between medians"), [item, val], [
            [tr(f"{a} の中央値", f"Median of {a}"), f"{np.median(x):.4g}, n={len(x)}"],
            [tr(f"{b} の中央値", f"Median of {b}"), f"{np.median(y):.4g}, n={len(y)}"],
            [tr(f"中央値の差 ({a} − {b})", f"Difference: Actual ({a} - {b})"), float(np.median(x) - np.median(y))]]))
        if opt.get("p_method", "auto") == "scipy":
            notes.append(tr("P 値の計算は scipy の既定の規則です(同順位がなく、小さい方の群が 8 以下のときだけ正確法)。",
                            "The P value follows scipy's default rule (exact only without ties and with at most 8 values in the smaller group)."))
        else:
            notes.append(tr("小さい方の群が 100 以下なら正確な P 値(同順位があっても)、それより大きければ正規近似です。",
                            "The P value is exact (also with ties) when the smaller group has at most 100 values, and approximate otherwise."))
        if limited:
            notes.append(tr("同順位があり、並べ替えの数が多すぎるため、正確な P 値は計算できませんでした。正規近似(同順位・連続性補正あり)を報告しています。",
                            "With ties and this many values the exact P value could not be computed; the normal approximation (corrected for ties and continuity) is reported."))
        methods.append(f"scipy.stats.mannwhitneyu(method={'exact / PermutationMethod' if how == 'exact' else 'asymptotic'}) — {lib('scipy')}")
        ref += ["mann_whitney"]
        raw_p = r.pvalue
    elif test == "ks":
        r = stats.ks_2samp(x, y, method="auto")
        p = float(r.pvalue)
        sections.append(section(title, [item, val], [
            [P, p], [summ, stars(p)], [sig, yes_no(p < 0.05)], ["Kolmogorov-Smirnov D", r.statistic]]))
        notes.append(tr("累積分布を比べる検定で、中央値の差だけでなく分布の形の違いも検出します。P 値は常に両側です。",
                        "This test compares the cumulative distributions, so it detects differences in shape as well as in median. The P value is always two-tailed."))
        methods.append(f"scipy.stats.ks_2samp(method='auto') — {lib('scipy')}")
        ref += ["ks2"]
        raw_p = r.pvalue
    else:  # wilcoxon
        px, py = _paired(table, a, b)
        if len(px) < 2:
            raise TableError(tr("対になった行が 2 つ以上必要です。", "At least two complete pairs (rows) are needed."))
        if np.all(px == py):
            raise TableError(tr("すべての対で差が 0 のため検定できません。", "All differences are zero, so the test cannot be computed."))
        pratt = bool(opt.get("pratt"))
        r, how, d, limited = signed_rank(px, py, pratt, opt.get("p_method", "auto"))
        p = signed_rank_one_sided(px, py, pratt, opt.get("p_method", "auto")) if one_sided else float(r.pvalue)
        dall = px - py
        used = dall if pratt else d
        rk = stats.rankdata(np.abs(used))
        pos, neg = float(rk[used > 0].sum()), float(rk[used < 0].sum())
        sections.append(section(title, [item, val], [
            [P, p], [exact_q, tr("正確", "Exact") if how == "exact" else tr("近似", "Approximate")],
            [summ, stars(p)], [sig, yes_no(p < 0.05)], tails,
            [tr("正・負の順位の和", "Sum of positive, negative ranks"), f"{pos:g}, {-neg:g}"],
            [tr("符号付き順位の和 (W)", "Sum of signed ranks (W)"), pos - neg],
            [tr("対の数", "Number of pairs"), len(px)],
            [tr("差が 0 の対の数(Pratt の方法で順位に含める)", "Number of ties (ranked, method of Pratt)") if pratt else
             tr("差が 0 の対の数(除外)", "Number of ties (ignored)"), int(len(px) - len(d))],
        ]))
        sections.append(section(tr("差の中央値", "Median of differences"), [item, val], [
            [tr(f"差の中央値 ({a} − {b})", f"Median ({a} - {b})"), float(np.median(dall))]]))
        if len(px) > 2 and np.ptp(px) > 0 and np.ptp(py) > 0:
            sr = stats.spearmanr(px, py, alternative="greater")
            sections.append(section(tr("対応づけは有効だったか", "How effective was the pairing?"), [item, val], [
                [tr("Spearman の順位相関係数 (rs)", "rs (Spearman)"), sr.statistic], [tr("P 値(片側)", "P value (one tailed)"), sr.pvalue],
                [summ, stars(sr.pvalue)], [tr("対応づけは有意に有効だったか?", "Was the pairing significantly effective?"), yes_no(sr.pvalue < 0.05)]]))
        notes.append(tr("差が 0 の対は、既定では除外します(Wilcoxon の原法)。「Pratt の方法」を選ぶと順位づけに含めます。対が 200 未満なら正確な P 値です。",
                        "Pairs with a difference of zero are ignored by default (Wilcoxon's original method); with the method of Pratt they are kept in the ranking. The P value is exact for fewer than 200 pairs."))
        if limited:
            notes.append(tr("同順位があり、対の数が多すぎるため、正確な P 値は計算できませんでした。正規近似(連続性補正あり)を報告しています。",
                            "With ties and this many pairs the exact P value could not be computed; the normal approximation (with continuity correction) is reported."))
        methods.append(f"scipy.stats.wilcoxon(zero_method='{'pratt' if pratt else 'wilcox'}', method={'exact / PermutationMethod' if how == 'exact' else 'asymptotic'}) / spearmanr — {lib('scipy')}")
        ref += ["wilcoxon"] + (["pratt"] if pratt else [])
        raw_p = r.pvalue

    out = {"title": title, "sections": sections, "notes": notes, "references": refs(*ref), "methods": methods,
           "comparisons": [{"a": a, "b": b, "p": float(raw_p) if test == "ks" else shown_p if test == "mann_whitney" else pval(raw_p)}]}
    if test in ("unpaired_t", "welch_t", "paired_t"):
        out["graph"] = _estimation_graph(table, data, names, test, conf)
    if opt.get("bayes") and test.endswith("_t"):  # Bayes factor of the t test: an added section, no other number changes
        from . import estimation
        n_pairs = len(px) if test in ("paired_t", "ratio_paired_t") else None
        estimation.ttest_bayes(out, test, r.statistic, n_pairs or len(x), n_pairs or len(y), opt)
    return out


def _estimation_graph(table: dict, data: dict, names: list, test: str, conf: float) -> dict:
    """Estimation plot: the data of the two groups and, on a right axis whose 0 is at the
    mean of the first group, the difference (second - first) with its confidence interval."""
    first, second = (names[0], names[1]) if names.index(names[0]) < names.index(names[1]) else (names[1], names[0])
    order = [g for g in map(str, table.get("groups", [])) if g in (first, second)]
    first, second = order[0], order[1]
    if test == "paired_t":
        px, py = _paired(table, first, second)
        r = stats.ttest_rel(py, px)
        diff, ref_y = float(np.mean(py - px)), float(np.mean(px))
        lab = tr(f"差の平均 ({second} − {first})", f"Mean of differences ({second} - {first})")
    else:
        r = stats.ttest_ind(data[second], data[first], equal_var=test == "unpaired_t")
        diff, ref_y = float(np.mean(data[second]) - np.mean(data[first])), float(np.mean(data[first]))
        lab = tr(f"平均の差 ({second} − {first})", f"Difference between means ({second} - {first})")
    ci = r.confidence_interval(conf)
    vals = [data[first], data[second]]
    n = max(len(v) for v in vals)
    tab = {"type": "column", "groups": [first, second], "nrep": 1,
           "values": [[[repr(float(v[i]))] if i < len(v) else [] for v in vals] for i in range(n)]}
    return {"table": tab, "spec": {"style": "scatter", "error": "none", "showPoints": True, "meanLine": True, "legend": False,
                                   "estimation": {"diff": diff, "lo": float(ci.low), "hi": float(ci.high), "ref": ref_y, "label": lab, "conf": pct(conf)}}}


# --------------------------------------------------------------------------- three or more groups
def pairwise_estimates(model, term: str, back: dict | None, ci_alpha: float | None) -> dict:
    """All pairwise differences of a factor's levels from a fitted statsmodels model, keyed by
    (earlier level, later level) and reported as earlier - later. The confidence interval of each
    difference is computed at 1 - ci_alpha (the level a correction asks for)."""
    pw = model.t_test_pairwise(term)
    ci = model.t_test(pw.contrasts).conf_int(alpha=ci_alpha or 0.05)
    out = {}
    for (idx, r), (lo_, hi_) in zip(pw.result_frame.iterrows(), ci):
        hi, lo = idx.split("-")  # statsmodels reports "later - earlier"
        key = (back[lo], back[hi]) if back else (lo, hi)
        out[key] = {"diff": -r["coef"], "t": -r["t"], "p": r["P>|t|"], "lo": -hi_, "hi": -lo_}
    return out


def _pooled_pairwise(data: dict[str, np.ndarray], ci_alpha: float | None):
    """Pairwise comparisons that share the pooled ANOVA error term (Fisher's LSD statistics)."""
    names = list(data)
    code = {g: f"g{i}" for i, g in enumerate(names)}
    df = pd.DataFrame({
        "value": np.concatenate([data[g] for g in names]),
        "g": pd.Categorical(np.concatenate([[code[g]] * len(data[g]) for g in names]), categories=list(code.values())),
    })
    model = smf.ols("value ~ C(g)", df).fit()
    return pairwise_estimates(model, "C(g)", {v: k for k, v in code.items()}, ci_alpha)


def flip(e: dict) -> dict:
    return {**e, "diff": -e["diff"], "t": -e["t"], "lo": -e["hi"], "hi": -e["lo"]}


MC_TITLES = {
    "tukey": ("Tukey の多重比較検定", "Tukey's multiple comparisons test"),
    "dunnett": ("Dunnett の多重比較検定", "Dunnett's multiple comparisons test"),
    "games_howell": ("Games-Howell の多重比較検定", "Games-Howell's multiple comparisons test"),
    "dunnett_t3": ("Dunnett の T3 多重比較検定", "Dunnett's T3 multiple comparisons test"),
    "tamhane_t2": ("Tamhane の T2 多重比較検定", "Tamhane's T2 multiple comparisons test"),
    "dunn": ("Dunn の多重比較検定", "Dunn's multiple comparisons test"),
    "dunn_uncorrected": ("補正なしの Dunn 検定", "Uncorrected Dunn's test"),
}
TAB_MC = ("多重比較", "Multiple comparisons")


def mc_title(method: str) -> str:
    if method in MC_TITLES:
        return tr(*MC_TITLES[method])
    return tr(f"多重比較検定: {mc.name(method)}", f"Multiple comparisons test: {mc.name(method)}")


def comparison_pairs(names: list[str], compare: str, control: str | None, chosen: list | None = None):
    if compare == "pairs":
        out = [(str(a), str(b)) for a, b in (chosen or []) if str(a) in names and str(b) in names and str(a) != str(b)]
        if not out:
            raise TableError(tr("比べる組を 1 つ以上選んでください。", "Select at least one pair to compare."))
        return out
    if compare == "control":
        if control not in names:
            raise TableError(tr("対照とする列を選んでください。", "Choose the control column."))
        return [(g, control) for g in names if g != control]
    return list(combinations(names, 2))


def mc_section(method: str, cols: list[str], rows: list[list], alpha: float, families: int = 1) -> list[dict]:
    """The comparison table and its settings, both on the "Multiple comparisons" tab."""
    s = section(mc_title(method), cols, rows)
    info = section(tr("比較の設定", "Comparison settings"), [tr("項目", "Item"), tr("値", "Value")], [
        [tr("ファミリーの数", "Number of families"), families],
        [tr("ファミリーあたりの比較の数", "Number of comparisons per family"), len(rows) // max(families, 1)], ["Alpha", alpha]])
    s["tab"] = info["tab"] = tr(*TAB_MC)
    return [s, info]


def one_way(table: dict, opt: dict) -> dict:
    data = group_arrays(table)
    names = list(data)
    if len(names) < 3:
        raise TableError(tr("3 群以上が必要です。2 群の比較は t 検定を使ってください。", "Three or more groups are needed. Use a t test to compare two groups."))
    if any(len(v) < 2 for v in data.values()):
        raise TableError(tr("各群に 2 つ以上の値が必要です。", "Each group needs at least two values."))
    test = opt.get("test", "anova")
    logn = bool(opt.get("lognormal")) and test in ("anova", "welch")  # lognormal one-way ANOVA
    if logn:
        if any(np.any(v <= 0) for v in data.values()):
            raise TableError(tr("lognormal の分散分析は、0 以下の値があると計算できません(lognormal 分布は正の値だけです)。",
                                "Lognormal ANOVA cannot be computed with zero or negative values (lognormal distributions hold only positive values)."))
        data = {g: np.log10(v) for g, v in data.items()}
    compare = opt.get("compare", "none")
    default_method = {"anova": "tukey" if compare == "all" else "sidak" if compare == "pairs" else "dunnett", "welch": "dunnett_t3", "kruskal": "dunn"}.get(test)
    method = opt.get("method") or default_method
    control = opt.get("control") or names[0]
    alpha = 1 - conf_of(opt)
    swap = bool(opt.get("swap"))
    samples = [data[g] for g in names]
    sections, notes, methods, comps = [], [], [], []
    item, val = tr("項目", "Item"), tr("値", "Value")
    P, summ = tr("P 値", "P value"), tr("P 値の要約", "P value summary")
    ref = {"anova": ["anova", "brown_forsythe", "bartlett"], "welch": ["welch_anova", "bf_anova"], "kruskal": ["kruskal"]}.get(test, [])

    if test == "anova":
        code = {g: f"g{i}" for i, g in enumerate(names)}
        allv = np.concatenate(samples)
        # centred on the grand mean: the ANOVA is unchanged, but large values (e.g. NIST SmLs07-09) keep their accuracy
        df = pd.DataFrame({"value": allv - allv.mean(), "g": np.concatenate([[code[g]] * len(data[g]) for g in names])})
        model = smf.ols("value ~ C(g)", df).fit()
        aov = anova_lm(model, typ=1)
        g, res = aov.loc["C(g)"], aov.loc["Residual"]
        title = tr("通常の一元配置分散分析", "Ordinary one-way ANOVA")
        sections.append(section(tr("分散分析の要約", "ANOVA summary"), [item, val], [
            ["F", g["F"]], [P, g["PR(>F)"]], [summ, stars(g["PR(>F)"])],
            [tr("平均値に有意差あり (P < 0.05)?", "Significant diff. among means (P < 0.05)?"), yes_no(g["PR(>F)"] < 0.05)],
            [tr("R²", "R square"), model.rsquared]]))
        if opt.get("effect_sizes"):  # in one-way ANOVA R² = eta² = partial eta²; Cohen's f = sqrt(eta² / (1 - eta²))
            eta2 = float(g["sum_sq"] / (g["sum_sq"] + res["sum_sq"]))
            sections.append(section(tr("効果量", "Effect size"), [item, val], [
                [tr("η²(= 偏 η² = R²)", "Eta squared (= partial eta squared = R²)"), eta2], [tr("Cohen の f", "Cohen's f"), float(np.sqrt(eta2 / (1 - eta2)))]]))
        bf = stats.levene(*samples, center="median")
        sd_q = tr("SD に有意差あり (P < 0.05)?", "Are SDs significantly different (P < 0.05)?")
        sections.append(section(tr("Brown-Forsythe 検定", "Brown-Forsythe test"), [item, val], [
            ["F (DFn, DFd)", f"{bf.statistic:.4g} ({len(names) - 1}, {int(res['df'])})"], [P, bf.pvalue], [summ, stars(bf.pvalue)],
            [sd_q, yes_no(bf.pvalue < 0.05)]]))
        if all(len(v) >= 5 for v in samples):
            bt = stats.bartlett(*samples)
            sections.append(section(tr("Bartlett 検定", "Bartlett's test"), [item, val], [
                [tr("Bartlett の統計量(補正済み)", "Bartlett's statistic (corrected)"), bt.statistic], [P, bt.pvalue], [summ, stars(bt.pvalue)],
                [sd_q, yes_no(bt.pvalue < 0.05)]]))
        else:
            notes.append(tr("Bartlett 検定は、すべての群に 5 つ以上の値があるときだけ計算します。", "Bartlett's test is computed only when every group has five or more values."))
        sections.append(section(tr("分散分析表", "ANOVA table"), ["", "SS", "DF", "MS", "F (DFn, DFd)", P], [
            [tr("処置(列間)", "Treatment (between columns)"), g["sum_sq"], g["df"], g["mean_sq"],
             f"F ({int(g['df'])}, {int(res['df'])}) = {g['F']:.4g}", g["PR(>F)"]],
            [tr("残差(列内)", "Residual (within columns)"), res["sum_sq"], res["df"], res["mean_sq"], None, None],
            [tr("合計", "Total"), g["sum_sq"] + res["sum_sq"], g["df"] + res["df"], None, None, None]]))
        methods += [f"statsmodels OLS + anova_lm(typ=1) — {lib('statsmodels')}",
                    f"scipy.stats.levene(center='median') / bartlett — {lib('scipy')}"]
    elif test == "welch":
        w = anova_oneway(samples, use_var="unequal", welch_correction=True)
        b = anova_oneway(samples, use_var="bf")
        title = tr("Brown-Forsythe と Welch の分散分析", "Brown-Forsythe and Welch ANOVA tests")
        mean_q = tr("平均値に有意差あり (P < 0.05)?", "Significant diff. among means (P < 0.05)?")
        sections.append(section(tr("Brown-Forsythe の分散分析", "Brown-Forsythe ANOVA test"), [item, val], [
            ["F* (DFn, DFd)", f"{b.statistic:.4g} ({b.df_num:.4g}, {b.df_denom:.4g})"], [P, b.pvalue], [summ, stars(b.pvalue)], [mean_q, yes_no(b.pvalue < 0.05)]]))
        sections.append(section(tr("Welch の分散分析", "Welch's ANOVA test"), [item, val], [
            ["W (DFn, DFd)", f"{w.statistic:.4g} ({w.df_num:.4g}, {w.df_denom:.4g})"], [P, w.pvalue], [summ, stars(w.pvalue)], [mean_q, yes_no(w.pvalue < 0.05)]]))
        notes.append(tr("等分散を仮定しない 2 つの検定を両方報告しています。", "Both tests that do not assume equal SDs are reported."))
        methods.append(f"statsmodels.stats.oneway.anova_oneway(use_var='unequal' / 'bf') — {lib('statsmodels')}")
    elif test == "kruskal":
        r = stats.kruskal(*samples)
        exact = opt.get("p_method", "auto") != "asymptotic" and kw_exact_possible(samples)
        p_kw = kruskal_exact(samples) if exact else float(r.pvalue)
        title = tr("Kruskal-Wallis 検定", "Kruskal-Wallis test")
        sections.append(section(title, [item, val], [
            [P, p_kw], [tr("正確な P 値か近似か?", "Exact or approximate P value?"), tr("正確", "Exact") if exact else tr("近似", "Approximate")], [summ, stars(p_kw)],
            [tr("中央値に有意差あり (P < 0.05)?", "Do the medians vary signif. (P < 0.05)?"), yes_no(p_kw < 0.05)],
            [tr("群の数", "Number of groups"), len(names)], [tr("Kruskal-Wallis 統計量", "Kruskal-Wallis statistic"), r.statistic]]))
        notes.append(tr("標本が小さいとき(値の割り当て方が 50 万通り以下)は、すべての割り当てを数えた正確な P 値です。それより大きいとき、または「近似」を選んだときは、カイ二乗近似です(同順位は補正されます)。",
                        "For small samples (at most 500,000 ways to assign the values to the groups) the P value is exact, from enumerating every assignment. Otherwise, or when the approximation is chosen, it is the chi-square approximation (corrected for ties)."))
        methods.append(f"scipy.stats.kruskal" + (" + scipy.stats.permutation_test(n_resamples=inf)" if exact else "") + f" — {lib('scipy')}")
    else:
        raise TableError(tr(f"未対応の検定です: {test}", f"Unknown test: {test}"))
    sections.append(section(tr("データの要約", "Data summary"), [item, val], [
        [tr("処置(列)の数", "Number of treatments (columns)"), len(names)],
        [tr("値の数(合計)", "Number of values (total)"), int(sum(len(v) for v in samples))]]))

    if compare == "trend":
        if test != "anova":
            raise TableError(tr("線形トレンドの検定は、通常の一元配置分散分析で使えます。", "The test for linear trend is available with ordinary one-way ANOVA."))
        # the column order (1, 2, 3 ...) as a predictor: slope and its test use the ANOVA's residual error
        code = {g: f"g{i}" for i, g in enumerate(names)}
        tdf = pd.DataFrame({"value": np.concatenate(samples), "x": np.concatenate([[i + 1.0] * len(data[g]) for i, g in enumerate(names)]),
                            "g": pd.Categorical(np.concatenate([[code[g]] * len(data[g]) for g in names]), categories=list(code.values()))})
        full = smf.ols("value ~ C(g)", tdf).fit()
        lin = smf.ols("value ~ x", tdf).fit()
        cells = smf.ols("value ~ C(g) - 1", tdf).fit()
        n_i = np.array([len(data[g]) for g in names], float)
        xs = np.arange(1, len(names) + 1, dtype=float)
        w = n_i * (xs - (n_i * xs).sum() / n_i.sum())
        tt = cells.t_test(w / (w * xs).sum())  # the slope of the group means on the column order
        p_lin = float(np.ravel(tt.pvalue)[0])
        rows_t = [[tr("傾き", "Slope"), float(np.ravel(tt.effect)[0])], [tr("R²", "R square"), float(lin.ess / lin.centered_tss)],
                  [P, p_lin], [summ, stars(p_lin)], [tr("線形トレンドは有意 (P < 0.05)?", "Is linear trend significant (P < 0.05)?"), yes_no(p_lin < 0.05)]]
        s_t = section(tr("線形トレンドの検定", "Test for linear trend"), [item, val], rows_t)
        s_t["tab"] = tr("トレンドの検定", "Test for trend")
        sections.append(s_t)
        if len(names) > 2:
            dev = anova_lm(lin, full).iloc[1]
            s_n = section(tr("非線形のトレンド", "Nonlinear trend"), [item, val], [
                ["F (DFn, DFd)", f"F ({int(dev['df_diff'])}, {int(full.df_resid)}) = {dev['F']:.4g}"], [P, float(dev["Pr(>F)"])], [summ, stars(dev["Pr(>F)"])]])
            s_n["tab"] = tr("トレンドの検定", "Test for trend")
            sections.append(s_n)
        notes.append(tr("列の順序(左から 1, 2, 3 …)を説明変数として、列の平均が直線的に増減するかを検定しています。誤差は分散分析の残差です。「非線形のトレンド」は、直線からのずれの検定です。",
                        "The column order (1, 2, 3 ... from the left) is used as the predictor to test whether the column means change linearly; the error term is the ANOVA residual. \"Nonlinear trend\" tests the departure from a straight line."))
        methods.append(f"statsmodels OLS.t_test(contrast) / anova_lm(linear, full) — {lib('statsmodels')}")
    elif compare != "none":
        pairs = comparison_pairs(names, compare, control, opt.get("pairs"))
        conf_txt = pct(1 - alpha)
        diff_h = tr("幾何平均の比", "Ratio of geo. means") if logn else tr("平均の差", "Mean Diff.")
        ci_lo = tr(f"比の {conf_txt} CI 下限", f"{conf_txt} CI of ratio, lower") if logn else tr(f"差の {conf_txt} CI 下限", f"{conf_txt} CI of diff., lower")
        ci_hi = tr(f"比の {conf_txt} CI 上限", f"{conf_txt} CI of ratio, upper") if logn else tr(f"差の {conf_txt} CI 上限", f"{conf_txt} CI of diff., upper")
        sig_h, sum_h = tr("有意?", "Significant?"), tr("要約", "Summary")
        rows, cols = [], None

        def label(a, b):
            return f"{b} vs. {a}" if swap else f"{a} vs. {b}"

        def add(a, b, diff, lo, hi, p):
            if swap:
                diff, lo, hi = -diff, (None if hi is None else -hi), (None if lo is None else -lo)
            if logn:  # differences of log10 values -> ratios of geometric means
                diff, lo, hi = 10 ** float(diff), (None if lo is None else 10 ** float(lo)), (None if hi is None else 10 ** float(hi))
            rows.append([label(a, b), diff, lo, hi, yes_no(p < alpha), stars(p), float(p)])
            comps.append({"a": a, "b": b, "p": float(p)})

        if test == "anova" and method == "tukey":
            if compare != "all":
                raise TableError(tr("Tukey はすべての組の比較用です。対照との比較には Dunnett、選んだ組の比較には Šidák などを選んでください。", "Tukey's test compares every pair. Choose Dunnett's test to compare with a control, or Šídák etc. for selected pairs."))
            r = stats.tukey_hsd(*samples)
            ci = r.confidence_interval(1 - alpha)
            for i, j in combinations(range(len(names)), 2):
                add(names[i], names[j], r.statistic[i, j], ci.low[i, j], ci.high[i, j], r.pvalue[i, j])
            methods.append(f"scipy.stats.tukey_hsd — {lib('scipy')}")
            ref += ["tukey", "kramer"]
        elif test == "anova" and method == "dunnett":
            if compare != "control":
                raise TableError(tr("Dunnett は対照との比較用です。すべての組の比較には Tukey を選んでください。", "Dunnett's test compares with a control. Choose Tukey's test to compare every pair."))
            others = [g for g in names if g != control]
            r = stats.dunnett(*[data[g] for g in others], control=data[control], rng=np.random.default_rng(20261205))
            ci = r.confidence_interval(1 - alpha)
            for k, g in enumerate(others):
                add(g, control, float(np.mean(data[g]) - np.mean(data[control])), ci.low[k], ci.high[k], r.pvalue[k])
            notes.append(tr("Dunnett の P 値は多変量 t 分布の数値積分で求めるため、小数第 4 位あたりにわずかな誤差があります(乱数の種は固定)。",
                            "Dunnett's P values come from numerical integration of a multivariate t distribution, so the fourth decimal can vary slightly (the random seed is fixed)."))
            methods.append(f"scipy.stats.dunnett — {lib('scipy')}")
            ref += ["dunnett"]
        elif test == "anova" and method in mc.CORRECTIONS:
            raw0 = _pooled_pairwise(data, None)
            praw = [(raw0.get((a, b)) or flip(raw0[(b, a)]))["p"] for a, b in pairs]
            adj, ci_alpha = mc.adjust(praw, method, alpha)
            pw = _pooled_pairwise(data, ci_alpha)
            for (a, b), p in zip(pairs, adj):
                e = pw.get((a, b)) or flip(pw[(b, a)])
                add(a, b, e["diff"], e["lo"] if ci_alpha else None, e["hi"] if ci_alpha else None, p)
            if ci_alpha is None:
                notes.append(tr("この方法では、多重比較に対応する信頼区間は計算できません。", "This method has no matching simultaneous confidence intervals."))
            methods.append(f"statsmodels OLS.t_test_pairwise + multipletests — {lib('statsmodels')}")
            ref += mc.references(method)
        elif test == "welch" and method == "games_howell":
            if compare != "all":
                raise TableError(tr("Games-Howell はすべての組の比較用です。", "The Games-Howell test compares every pair."))
            r = stats.tukey_hsd(*samples, equal_var=False)
            ci = r.confidence_interval(1 - alpha)
            for i, j in combinations(range(len(names)), 2):
                add(names[i], names[j], r.statistic[i, j], ci.low[i, j], ci.high[i, j], r.pvalue[i, j])
            methods.append(f"scipy.stats.tukey_hsd(equal_var=False) — {lib('scipy')}")
            ref += ["games_howell"]
        elif test == "welch" and method in ("dunnett_t3", "tamhane_t2"):
            if compare != "all":  # these tests adjust for the full set of pairs
                raise TableError(tr("このアプリでは、Dunnett T3 と Tamhane T2 はすべての組の比較にだけ対応しています。", "In this app Dunnett's T3 and Tamhane's T2 tests are available for comparing every pair only."))
            long = pd.DataFrame({"value": np.concatenate(samples), "g": np.concatenate([[g] * len(data[g]) for g in names])})
            mat = (sp.posthoc_dunnett_t3 if method == "dunnett_t3" else sp.posthoc_tamhane)(long, val_col="value", group_col="g")
            for a, b in pairs:
                add(a, b, float(np.mean(data[a]) - np.mean(data[b])), None, None, float(mat.loc[a, b]))
            notes.append(tr("この方法の信頼区間は計算していません。", "Confidence intervals are not computed for this method."))
            methods.append(f"scikit_posthocs.{'posthoc_dunnett_t3' if method == 'dunnett_t3' else 'posthoc_tamhane'} — {lib('scikit-posthocs')}")
            ref += ["dunnett_t3" if method == "dunnett_t3" else "tamhane"]
        elif test == "kruskal" and method in ("dunn", "dunn_uncorrected"):
            long = pd.DataFrame({"value": np.concatenate(samples), "g": np.concatenate([[g] * len(data[g]) for g in names])})
            mat = sp.posthoc_dunn(long, val_col="value", group_col="g", p_adjust=None)
            ranks = pd.Series(stats.rankdata(long["value"])).groupby(long["g"].to_numpy()).mean()
            praw = [float(mat.loc[a, b]) for a, b in pairs]
            adj = mc.adjust(praw, "bonferroni", alpha)[0] if method == "dunn" else praw
            cols = [mc_title(method), tr("平均順位の差", "Mean rank diff."), sig_h, sum_h,
                    tr("補正後 P 値", "Adjusted P Value") if method == "dunn" else tr("個別の P 値", "Individual P Value")]
            for (a, b), p in zip(pairs, adj):
                d = float(ranks[a] - ranks[b])
                rows.append([label(a, b), -d if swap else d, yes_no(p < alpha), stars(p), float(p)])
                comps.append({"a": a, "b": b, "p": float(p)})
            notes.append(tr("Dunn の検定は全群をまとめてつけた順位を使います。補正後の P 値は、個別の P 値に比較の数を掛けたものです(1 を超えたら 1)。",
                            "Dunn's test uses the ranks of all groups together. The adjusted P value is the individual P value multiplied by the number of comparisons (capped at 1)."))
            methods.append(f"scikit_posthocs.posthoc_dunn(p_adjust=None) — {lib('scikit-posthocs')}")
            ref += ["dunn"]
        else:
            raise TableError(tr("この検定と多重比較の組み合わせには対応していません。", "This combination of test and multiple comparisons is not available."))
        if cols is None:
            cols = [mc_title(method), diff_h, ci_lo, ci_hi, sig_h, sum_h,
                    mc.p_header(method) if method in mc.CORRECTIONS else tr("補正後 P 値", "Adjusted P Value")]
        sections += mc_section(method, cols, rows, alpha)

    if logn:
        title = tr("lognormal の", "Lognormal ") + title
        gm = [[g, 10 ** float(np.mean(v)), 10 ** float(np.std(v, ddof=1)), len(v)] for g, v in data.items()]
        sections.append(section(tr("幾何平均", "Geometric means"), [tr("群", "Group"), tr("幾何平均", "Geometric mean"), tr("幾何 SD 因子", "Geometric SD factor"), "n"], gm))
        notes.insert(0, tr("lognormal の分散分析: すべての値を常用対数に変換して分散分析を行っています(F、P、SD の検定は対数の尺度)。多重比較は幾何平均の比とその信頼区間に戻しています。",
                           "Lognormal ANOVA: all values were log10-transformed and the ANOVA was run on the logarithms (F, P and the tests of SDs are on the log scale). Multiple comparisons are back-transformed to ratios of geometric means with CIs."))
        methods.insert(0, f"numpy.log10 — {lib('numpy')}")
    return {"title": title, "sections": sections, "notes": notes, "methods": methods,
            "references": refs(*ref), "comparisons": comps}
