"""Sample size and power. Not tied to a data table: the user fixes all but one of effect size,
sample size, alpha and power, and the library solves for the missing one.

Every power value and every solution comes from statsmodels.stats.power (t tests, one-way ANOVA,
two proportions) or pingouin.power_corr (correlation). The power curve calls the same library
function once for each n. The only arithmetic done here is the definition of the standardized
effect of a t test from means and an SD, (difference of means) / SD, for which the libraries have
no function without sample sizes; Cohen's h comes from statsmodels' proportion_effectsize and
Cohen's f from statsmodels' effectsize_oneway.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pingouin as pg
from statsmodels.stats.oneway import effectsize_oneway
from statsmodels.stats.power import FTestAnovaPower, NormalIndPower, TTestIndPower, TTestPower
from statsmodels.stats.proportion import proportion_effectsize

from .lang import tr
from .result import lib, section
from .tables import TableError, _num

REFS = {
    "cohen": "Cohen J (1988) Statistical Power Analysis for the Behavioral Sciences, 2nd ed. Lawrence Erlbaum, Hillsdale NJ.",
    "statsmodels": "Seabold S, Perktold J (2010) Statsmodels: econometric and statistical modeling with Python. Proc 9th Python in Science Conf 92-96.",
    "pingouin": "Vallat R (2018) Pingouin: statistics in Python. J Open Source Softw 3(31):1026.",
}
TESTS = ("ttest_ind", "ttest_paired", "anova", "proportions", "correlation")
SOLVE = ("n", "power", "effect", "alpha")
ALT = ("two-sided", "larger", "smaller")
CURVE_POINTS = 200


def test_name(test: str) -> str:
    return {"ttest_ind": tr("対応のない t 検定(2 群)", "Unpaired t test (two groups)"),
            "ttest_paired": tr("対応のある t 検定 / 1 標本の t 検定", "Paired t test / one-sample t test"),
            "anova": tr("一元配置分散分析", "One-way ANOVA"),
            "proportions": tr("2 つの割合の比較(z 検定)", "Comparison of two proportions (z test)"),
            "correlation": tr("相関係数の検定", "Test of a correlation coefficient")}[test]


def _need(opt: dict, key: str, label: str, lo=None, hi=None, lo_open=True, hi_open=True) -> float:
    v = _num(opt.get(key))
    if v is None:
        raise TableError(tr(f"{label}を入力してください。", f"Enter {label}."))
    if (lo is not None and (v <= lo if lo_open else v < lo)) or (hi is not None and (v >= hi if hi_open else v > hi)):
        raise TableError(tr(f"{label}の値が範囲の外です: {v:g}", f"{label} is out of range: {v:g}"))
    return v


def effect_size(opt: dict) -> tuple[float, str, list[list]]:
    """The standardized effect of the chosen test, how it was defined (for the notes), and the
    entered values (rows for the result table)."""
    test = opt.get("test") or "ttest_ind"
    raw = (opt.get("effect_mode") or "standardized") == "raw"
    if test == "correlation":
        r = _need(opt, "effect", tr("相関係数 r", "the correlation coefficient r"), -1, 1)
        return r, tr("効果量は母相関係数 r そのものです(H0: r = 0)。", "The effect size is the population correlation coefficient r itself (H0: r = 0)."), []
    if not raw:
        name = {"ttest_ind": "d", "ttest_paired": "d", "anova": "f", "proportions": "h"}[test]
        es = _need(opt, "effect", tr(f"標準化した効果量 {name}", f"the standardized effect size {name}"))
        if test == "anova" and es <= 0:
            raise TableError(tr("Cohen の f は正の値にしてください。", "Cohen's f must be positive."))
        how = {
            "ttest_ind": tr("効果量は Cohen の d = (平均の差) / (2 群に共通の SD) として入力された値です。", "The effect size was entered as Cohen's d = (difference between the means) / (SD common to both groups)."),
            "ttest_paired": tr("効果量は d = (差の平均) / (差の SD) として入力された値です(1 標本の検定では (平均 − 仮説の値) / SD)。",
                               "The effect size was entered as d = (mean of the differences) / (SD of the differences); for a one-sample test, (mean - hypothesized value) / SD."),
            "anova": tr("効果量は Cohen の f = (群の平均の SD) / (群内の SD) として入力された値です。", "The effect size was entered as Cohen's f = (SD of the group means) / (SD within groups)."),
            "proportions": tr("効果量は Cohen の h = 2·asin√p1 − 2·asin√p2 として入力された値です。", "The effect size was entered as Cohen's h = 2·asin√p1 - 2·asin√p2."),
        }[test]
        return es, how, []
    if test == "ttest_ind":
        m1, m2 = _need(opt, "mean1", tr("群 1 の平均", "the mean of group 1")), _need(opt, "mean2", tr("群 2 の平均", "the mean of group 2"))
        sd = _need(opt, "sd", tr("SD", "the SD"), 0)
        es = (m1 - m2) / sd  # the definition of Cohen's d with a common SD (no library function takes means and an SD without sample sizes)
        return es, tr(f"効果量は Cohen の d = (群 1 の平均 − 群 2 の平均) / SD = ({m1:g} − {m2:g}) / {sd:g} = {es:.6g} と定義しました。SD は 2 群に共通の群内の SD です。",
                      f"The effect size was defined as Cohen's d = (mean of group 1 - mean of group 2) / SD = ({m1:g} - {m2:g}) / {sd:g} = {es:.6g}, where SD is the within-group SD common to both groups."), [
            [tr("群 1 の平均", "Mean of group 1"), m1], [tr("群 2 の平均", "Mean of group 2"), m2], [tr("群内の SD(2 群に共通)", "SD within groups (common to both)"), sd]]
    if test == "ttest_paired":
        md = _need(opt, "mean_diff", tr("差の平均", "the mean of the differences"))
        sd = _need(opt, "sd_diff", tr("差の SD", "the SD of the differences"), 0)
        es = md / sd  # the definition of the standardized mean difference of paired data (d_z)
        return es, tr(f"効果量は d = (差の平均) / (差の SD) = {md:g} / {sd:g} = {es:.6g} と定義しました。対になった値の差の SD で、各条件の SD ではありません(1 標本の検定では (平均 − 仮説の値) / SD)。",
                      f"The effect size was defined as d = (mean of the differences) / (SD of the differences) = {md:g} / {sd:g} = {es:.6g}. The SD is that of the paired differences, not of each condition (for a one-sample test: (mean - hypothesized value) / SD)."), [
            [tr("差の平均", "Mean of the differences"), md], [tr("差の SD", "SD of the differences"), sd]]
    if test == "anova":
        means = [_num(v) for v in (opt.get("means") or [])]
        means = [v for v in means if v is not None]
        if len(means) < 2:
            raise TableError(tr("群の平均を 2 つ以上入力してください(カンマ区切り)。", "Enter at least two group means (separated by commas)."))
        sd = _need(opt, "sd", tr("SD", "the SD"), 0)
        f2 = float(effectsize_oneway(means, sd ** 2, 1, use_var="equal"))
        if not f2 > 0:
            raise TableError(tr("群の平均がすべて同じです。効果量が 0 になります。", "The group means are all equal: the effect size is zero."))
        es = float(np.sqrt(f2))
        txt = ", ".join(f"{m:g}" for m in means)
        return es, tr(f"効果量は Cohen の f = √f² で、f² は statsmodels の effectsize_oneway(means=[{txt}], vars_={sd:g}², nobs=1, use_var='equal') が返す値(各群の例数が等しいとき、群の平均の分散 ÷ 群内の分散)です。f = {es:.6g}。",
                      f"The effect size is Cohen's f = √f², where f² is the value returned by statsmodels' effectsize_oneway(means=[{txt}], vars_={sd:g}², nobs=1, use_var='equal') "
                      f"(with equal group sizes: variance of the group means / variance within groups). f = {es:.6g}."), [
            [tr("群の平均", "Group means"), txt], [tr("群内の SD(各群に共通)", "SD within groups (common to all)"), sd]]
    p1 = _need(opt, "p1", tr("群 1 の割合", "the proportion of group 1"), 0, 1)
    p2 = _need(opt, "p2", tr("群 2 の割合", "the proportion of group 2"), 0, 1)
    es = float(proportion_effectsize(p1, p2))
    return es, tr(f"効果量は Cohen の h = 2·asin√p1 − 2·asin√p2 で、statsmodels の proportion_effectsize({p1:g}, {p2:g}) = {es:.6g} です。",
                  f"The effect size is Cohen's h = 2·asin√p1 - 2·asin√p2, computed by statsmodels' proportion_effectsize({p1:g}, {p2:g}) = {es:.6g}."), [
        [tr("群 1 の割合", "Proportion of group 1"), p1], [tr("群 2 の割合", "Proportion of group 2"), p2]]


def _engine(test: str, ratio: float, k: int, alt: str):
    """(solve, power_at) for the test. `n` is always the size of group 1 (pairs, subjects, or
    the size of each group for ANOVA); statsmodels' ANOVA functions take the total, n × k."""
    if test == "ttest_ind" or test == "proportions":
        obj = TTestIndPower() if test == "ttest_ind" else NormalIndPower()

        def solve(es, n, alpha, power):
            return obj.solve_power(effect_size=es, nobs1=n, alpha=alpha, power=power, ratio=ratio, alternative=alt)

        def power_at(es, n, alpha, r=ratio):
            return obj.power(es, n, alpha, ratio=r, alternative=alt)
    elif test == "ttest_paired":
        obj = TTestPower()

        def solve(es, n, alpha, power):
            return obj.solve_power(effect_size=es, nobs=n, alpha=alpha, power=power, alternative=alt)

        def power_at(es, n, alpha, r=None):
            return obj.power(es, n, alpha, alternative=alt)
    elif test == "anova":
        obj = FTestAnovaPower()

        def solve(es, n, alpha, power):
            out = obj.solve_power(effect_size=es, nobs=None if n is None else n * k, alpha=alpha, power=power, k_groups=k)
            return out / k if n is None else out  # the library returns the total sample size

        def power_at(es, n, alpha, r=None):
            return obj.power(es, n * k, alpha, k_groups=k)
    else:
        palt = {"two-sided": "two-sided", "larger": "greater", "smaller": "less"}[alt]

        def solve(es, n, alpha, power):
            return pg.power_corr(r=es, n=n, power=power, alpha=alpha, alternative=palt)

        def power_at(es, n, alpha, r=None):
            return pg.power_corr(r=es, n=n, power=None, alpha=alpha, alternative=palt)
    return solve, power_at


def _whole(v: float):
    return int(v) if float(v).is_integer() else v


def _call(test: str, solve: str, ratio: float, k: int, alt: str) -> str:
    what = {"n": "nobs1" if test in ("ttest_ind", "proportions") else "nobs", "power": "power", "effect": "effect_size", "alpha": "alpha"}[solve]
    if test == "correlation":
        return f"pingouin.power_corr({ {'n': 'n', 'power': 'power', 'effect': 'r', 'alpha': 'alpha'}[solve] }=None, alternative={ {'two-sided': 'two-sided', 'larger': 'greater', 'smaller': 'less'}[alt]!r}) — {lib('pingouin')}"
    cls = {"ttest_ind": "TTestIndPower", "ttest_paired": "TTestPower", "anova": "FTestAnovaPower", "proportions": "NormalIndPower"}[test]
    extra = f", k_groups={k}" if test == "anova" else (f", ratio={ratio:g}" if test in ("ttest_ind", "proportions") else "") + f", alternative={alt!r}"
    return f"statsmodels.stats.power.{cls}().solve_power({what}=None{extra}) — {lib('statsmodels')}"


def power(table: dict, opt: dict) -> dict:  # noqa: ARG001 - no data table is used
    test = opt.get("test") or "ttest_ind"
    if test not in TESTS:
        raise TableError(tr(f"未対応の検定です: {test}", f"Unknown test: {test}"))
    solve = opt.get("solve") or "n"
    if solve not in SOLVE:
        solve = "n"
    alt = opt.get("alternative") or "two-sided"
    if alt not in ALT or test == "anova":
        alt = "two-sided"
    ind = test in ("ttest_ind", "proportions")
    ratio = _need({"ratio": opt.get("ratio", 1) if opt.get("ratio") not in (None, "") else 1}, "ratio", tr("例数の比 n2/n1", "the ratio n2/n1"), 0) if ind else 1.0
    k = 2
    if test == "anova":
        k = int(_need({"k": opt.get("k_groups", 3)}, "k", tr("群の数", "the number of groups"), 2, None, lo_open=False))
        if (opt.get("effect_mode") or "standardized") == "raw" and solve != "effect":
            n_means = len([v for v in (opt.get("means") or []) if _num(v) is not None])
            if n_means >= 2:
                k = n_means  # one mean was entered for each group
    n_min = {"ttest_ind": 2, "proportions": 2, "ttest_paired": 2, "anova": 2, "correlation": 5}[test]
    n_label = {"ttest_ind": tr("群 1 の例数 n1", "Sample size of group 1 (n1)"), "proportions": tr("群 1 の例数 n1", "Sample size of group 1 (n1)"),
               "ttest_paired": tr("対の数(1 標本では例数)", "Number of pairs (subjects for a one-sample test)"), "anova": tr("1 群あたりの例数", "Sample size per group"),
               "correlation": tr("例数(XY の対の数)", "Sample size (number of XY pairs)")}[test]
    es = how = None
    entered: list[list] = []
    if solve != "effect":
        es, how, entered = effect_size(opt)
        if es == 0:
            raise TableError(tr("効果量が 0 です。検出力は有意水準と同じになり、例数は決まりません。", "The effect size is zero: the power equals alpha and no sample size can be found."))
    n = None if solve == "n" else _need(opt, "n", n_label, n_min, None, lo_open=False)
    alpha = None if solve == "alpha" else _need(opt, "alpha", tr("有意水準 α", "the significance level alpha"), 0, 1)
    target = None if solve == "power" else _need(opt, "power", tr("検出力", "the power"), 0, 1)
    if solve in ("n", "effect") and alpha is not None and target is not None and target <= alpha:
        raise TableError(tr("検出力は有意水準 α より大きくしてください。", "The power must be larger than alpha."))
    if solve == "n" and alt != "two-sided" and ((es > 0) != (alt == "larger")):
        raise TableError(tr("片側検定の向きと効果量の符号が合いません。この向きでは、例数を増やしても検出力が上がりません。",
                            "The direction of the one-sided test does not match the sign of the effect size: in this direction more subjects do not give more power."))
    solver, power_at = _engine(test, ratio, k, alt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            solved = solver(es, n, alpha, target)
            solved = float(np.ravel(solved)[0])
        except Exception as e:  # noqa: BLE001 - the root finder of the library gave up
            raise TableError(tr(f"解を求められませんでした({type(e).__name__}: {e})。入力した値の組み合わせを確かめてください。",
                                f"No solution was found ({type(e).__name__}: {e}). Check the combination of values entered.")) from e
    if not math.isfinite(solved):
        raise TableError(tr("解を求められませんでした。入力した値の組み合わせを確かめてください。", "No solution was found. Check the combination of values entered."))
    es_name = {"ttest_ind": "Cohen's d", "ttest_paired": "d", "anova": "Cohen's f", "proportions": "Cohen's h", "correlation": "r"}[test]
    alt_name = {"two-sided": tr("両側", "Two-sided"), "larger": tr("片側(効果量 > 0 の向き)", "One-sided (effect size > 0)"), "smaller": tr("片側(効果量 < 0 の向き)", "One-sided (effect size < 0)")}[alt]
    solved_name = {"n": tr("例数", "Sample size"), "power": tr("検出力", "Power"), "effect": tr("検出できる効果量", "Detectable effect size"), "alpha": tr("有意水準 α", "Significance level alpha")}[solve]
    mark = tr("(求めた値)", " (solved)")
    item, val = tr("項目", "Item"), tr("値", "Value")
    rows = [[tr("検定", "Test"), test_name(test)], [tr("求める値", "Solved for"), solved_name]]
    if test == "anova":
        rows.append([tr("群の数", "Number of groups"), k])
    rows += entered
    es_use = solved if solve == "effect" else es
    n_use = solved if solve == "n" else n
    alpha_use = solved if solve == "alpha" else alpha
    rows.append([tr(f"効果量 ({es_name})", f"Effect size ({es_name})") + (mark if solve == "effect" else ""), es_use])
    rows.append([tr("有意水準 α", "Significance level alpha") + (mark if solve == "alpha" else ""), alpha_use])
    if test != "anova":
        rows.append([tr("対立仮説", "Alternative hypothesis"), alt_name])
    notes = []
    if solve == "n":
        n_up = int(math.ceil(solved - 1e-9))
        n_up = max(n_up, n_min)
        rows.append([n_label + tr("(求めた値、端数つき)", " (solved, not rounded)"), solved])
        rows.append([n_label + tr("(切り上げ)", " (rounded up)"), n_up])
        if ind:
            n2 = int(math.ceil(n_up * ratio - 1e-9))
            rows.append([tr("群 2 の例数 n2(n1 × 比を切り上げ)", "Sample size of group 2 (n1 × ratio, rounded up)"), n2])
            rows.append([tr("全体の例数", "Total sample size"), n_up + n2])
            achieved = float(power_at(es, n_up, alpha, n2 / n_up))
        else:
            if test == "anova":
                rows.append([tr("全体の例数", "Total sample size"), n_up * k])
            achieved = float(power_at(es, n_up, alpha))
        rows.append([tr("目標の検出力", "Target power"), target])
        rows.append([tr("切り上げた例数での検出力", "Power with the rounded-up sample size"), achieved])
        notes.append(tr("例数はライブラリが返した端数つきの解を切り上げました。「切り上げた例数での検出力」は、その整数の例数で同じライブラリの関数を呼んだ値です。",
                        "The sample size is the library's solution rounded up to a whole number; \"Power with the rounded-up sample size\" is the same library function called with that whole number."))
    else:
        rows.append([n_label, _whole(n)])
        if ind:
            rows.append([tr("群 2 の例数 n2 (= n1 × 比)", "Sample size of group 2 (= n1 × ratio)"), _whole(n * ratio)])
        if test == "anova":
            rows.append([tr("全体の例数", "Total sample size"), _whole(n * k)])
        rows.append([tr("検出力", "Power") + (mark if solve == "power" else ""), solved if solve == "power" else target])
    main = section(tr("サンプルサイズと検出力", "Sample size and power"), [item, val], rows)
    if how:
        notes.append(how)
    else:
        notes.append({
            "ttest_ind": tr("求めた効果量は Cohen の d = (平均の差) / (2 群に共通の SD) です。", "The solved effect size is Cohen's d = (difference between the means) / (SD common to both groups)."),
            "ttest_paired": tr("求めた効果量は d = (差の平均) / (差の SD) です。", "The solved effect size is d = (mean of the differences) / (SD of the differences)."),
            "anova": tr("求めた効果量は Cohen の f = (群の平均の SD) / (群内の SD) です。", "The solved effect size is Cohen's f = (SD of the group means) / (SD within groups)."),
            "proportions": tr("求めた効果量は Cohen の h = 2·asin√p1 − 2·asin√p2 です。", "The solved effect size is Cohen's h = 2·asin√p1 - 2·asin√p2."),
            "correlation": tr("求めた効果量は母相関係数 r です。", "The solved effect size is the population correlation coefficient r."),
        }[test])
    notes.append({
        "ttest_ind": tr("検出力は、等分散を仮定した対応のない t 検定(自由度 n1 + n2 − 2)の非心 t 分布から計算されます(statsmodels TTestIndPower)。Welch の検定の検出力ではありません。",
                        "The power is that of the unpaired t test with equal variances (n1 + n2 - 2 degrees of freedom), from the noncentral t distribution (statsmodels TTestIndPower). It is not the power of Welch's test."),
        "ttest_paired": tr("検出力は、1 標本の t 検定(対応のある検定では差に対する 1 標本の検定、自由度 n − 1)の非心 t 分布から計算されます(statsmodels TTestPower)。",
                           "The power is that of the one-sample t test (for paired data, the one-sample test on the differences; n - 1 degrees of freedom), from the noncentral t distribution (statsmodels TTestPower)."),
        "anova": tr("検出力は、各群の例数が等しい一元配置分散分析の F 検定(非心 F 分布)から計算されます(statsmodels FTestAnovaPower。ライブラリには全体の例数 = 1 群あたりの例数 × 群の数を渡します)。",
                    "The power is that of the F test of a one-way ANOVA with equal group sizes (noncentral F distribution; statsmodels FTestAnovaPower, which is given the total sample size = size per group × number of groups)."),
        "proportions": tr("検出力は、逆正弦変換した割合の差の z 検定(正規近似)から計算されます(statsmodels NormalIndPower)。Fisher の正確検定や χ² 検定の正確な検出力ではありません。",
                          "The power is that of the z test of the difference between arcsine-transformed proportions (normal approximation; statsmodels NormalIndPower). It is not the exact power of Fisher's exact test or the chi-square test."),
        "correlation": tr("検出力は、Pearson の相関係数の検定(H0: r = 0)について、Fisher の z 変換による近似で計算されます(pingouin.power_corr。R の pwr.r.test と同じ方法)。",
                          "The power is that of the test of a Pearson correlation coefficient (H0: r = 0), by the approximation based on Fisher's z transformation (pingouin.power_corr; the method of pwr.r.test in R)."),
    }[test])
    # the power curve: the same library function, once for each n
    target_shown = float(solved) if solve == "power" else float(target)
    n_ref = float(n_use)
    n_max = _num(opt.get("curve_max"))
    n_max = int(n_max) if n_max is not None and n_max > n_min else int(max(math.ceil(n_ref * 2), n_min + 10))
    step = max(1, int(math.ceil((n_max - n_min + 1) / CURVE_POINTS)))
    ns = list(range(n_min, n_max + 1, step))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pw = [float(np.ravel(power_at(es_use, m, alpha_use))[0]) for m in ns]
    curve_name = tr("検出力", "Power")
    graph_table = {"type": "xy", "groups": [curve_name], "nrep": 1, "xTitle": n_label, "rowLabels": [repr(float(m)) for m in ns],
                   "values": [[[repr(v) if math.isfinite(v) else ""]] for v in pw]}
    curve = section(tr("検出力曲線", "Power curve"), [n_label, curve_name], [[m, v] for m, v in zip(ns, pw)])
    curve["tab"] = tr("検出力曲線", "Power curve")
    notes.append(tr(f"検出力曲線: 効果量 {es_use:.4g}、α = {alpha_use:.4g}" + (f"、n2/n1 = {ratio:g}" if ind else "") + " を固定し、例数ごとに同じライブラリの関数で検出力を計算しました。",
                    f"Power curve: with the effect size ({es_use:.4g})" + (f", alpha ({alpha_use:.4g}) and n2/n1 ({ratio:g})" if ind else f" and alpha ({alpha_use:.4g})")
                    + " held fixed, the power is computed by the same library function for each sample size."))
    methods = [_call(test, solve, ratio, k, alt)]
    if (opt.get("effect_mode") or "standardized") == "raw" and solve != "effect":
        if test == "anova":
            methods.append(f"statsmodels.stats.oneway.effectsize_oneway(use_var='equal') — {lib('statsmodels')}")
        elif test == "proportions":
            methods.append(f"statsmodels.stats.proportion.proportion_effectsize — {lib('statsmodels')}")
    return {"title": tr(f"サンプルサイズと検出力: {test_name(test)}", f"Sample size and power: {test_name(test)}"), "sections": [main, curve], "notes": notes, "methods": methods,
            "references": [REFS["cohen"], REFS["pingouin"] if test == "correlation" else REFS["statsmodels"]],
            "graph": {"table": graph_table, "spec": {"error": "none", "showPoints": True, "markerSize": 0.5, "markerEdge": 0, "lineWidth": 1.8, "connect": True, "legend": False, "yMin": 0, "yMax": 1,
                                                     "hLines": f"{target_shown:.6g}", "xLabel": n_label, "yLabel": curve_name}}}
