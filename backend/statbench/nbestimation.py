"""Notebook source for the analyses of estimation.py (equivalence tests, Bayes factors, estimation plot).

Like nbcode.py: plain calls to statsmodels, pingouin and scipy on the pandas table, nothing from TycheStat.
The volcano plot of the multiple t tests is a graph of numbers the notebook already computes, so it has no code of its own.
"""
from __future__ import annotations

from . import estimation
from .lang import tr
from .tables import group_arrays


def _cols_code(var: str, table: dict) -> str:
    if table.get("type") in ("column", "multiple"):
        return f"data = {{c: {var}[c].dropna().to_numpy(float) for c in {var}.columns}}"
    return f"data = {{c: g['value'].to_numpy(float) for c, g in {var}.groupby('column', sort=False)}}"


def equivalence_test(var: str, table: dict, opt: dict) -> str:
    design = opt.get("design", "unpaired")
    low, upp = float(opt.get("low")), float(opt.get("upp"))
    alpha = estimation._alpha(opt)
    names = list(group_arrays(table))
    head = "# " + tr("同等性の検定 (TOST): 2 つの片側 t 検定。信頼区間は 1 − 2 × alpha", "equivalence test (TOST): two one-sided t tests; the confidence interval is 1 - 2 × alpha")
    bounds = f"low, upp = {low!r}, {upp!r}  # " + tr("同等性の範囲", "the equivalence bounds")
    if design == "one_sample":
        mu = float(opt.get("mu", 0) or 0)
        return "\n".join([
            "from statsmodels.stats.weightstats import DescrStatsW", "", head, bounds, _cols_code(var, table), "rows = []", "for c, v in data.items():",
            "    if len(v) < 2 or np.ptp(v) == 0:", "        continue",
            f"    d = DescrStatsW(v - {mu!r})  # " + tr("仮説の値との差", "difference from the hypothetical value"),
            "    p_value, lower, upper = d.ttost_mean(low, upp)",
            f"    ci = d.tconfint_mean(alpha={2 * alpha!r})",
            "    rows.append([c, d.mean, lower[0], lower[1], upper[0], upper[1], lower[2], p_value, ci[0], ci[1]])",
            'result = pd.DataFrame(rows, columns=["data set", "difference", "t (lower bound)", "P (lower bound)", "t (upper bound)", "P (upper bound)", "df", "P (equivalence)", "CI, lower", "CI, upper"])',
            "result"])
    a = opt.get("a") or names[0]
    b = opt.get("b") or names[1]
    if opt.get("direction") == "b_a":
        a, b = b, a
    show = ['print("difference =", difference, " df =", lower[2])',
            'print("lower bound: t =", lower[0], " P =", lower[1])', 'print("upper bound: t =", upper[0], " P =", upper[1])',
            f'print("P of the equivalence test =", p_value, " equivalent:", p_value < {alpha!r})',
            f'print("{(1 - 2 * alpha) * 100:g}% CI:", ci[0], "to", ci[1])']
    if design == "paired":
        return "\n".join([
            "from statsmodels.stats.weightstats import DescrStatsW, ttost_paired", "", head, bounds,
            f"pairs = {var}[[{a!r}, {b!r}]].dropna()  # " + tr("両方の値がある行だけ", "rows with both values"),
            f"x, y = pairs[{a!r}].to_numpy(float), pairs[{b!r}].to_numpy(float)",
            "p_value, lower, upper = ttost_paired(x, y, low, upp)",
            "difference = (x - y).mean()", f"ci = DescrStatsW(x - y).tconfint_mean(alpha={2 * alpha!r})", *show])
    usevar = opt.get("usevar", "pooled")
    return "\n".join([
        "from statsmodels.stats.weightstats import CompareMeans, DescrStatsW, ttost_ind", "", head, bounds,
        f"a = {var}[{a!r}].dropna().to_numpy(float)", f"b = {var}[{b!r}].dropna().to_numpy(float)",
        f"p_value, lower, upper = ttost_ind(a, b, low, upp, usevar={usevar!r})",
        "difference = a.mean() - b.mean()",
        f"ci = CompareMeans(DescrStatsW(a), DescrStatsW(b)).tconfint_diff(alpha={2 * alpha!r}, usevar={usevar!r})", *show])


def estimation_plot(var: str, table: dict, opt: dict) -> str:
    names = list(group_arrays(table))
    control = opt.get("control") if opt.get("control") in names else names[0]
    n_boot, seed = estimation.boot_options(opt)
    conf = estimation.conf_of(opt)
    return "\n".join([
        _cols_code(var, table), "",
        "def mean_diff(x, c, axis=-1):", "    return np.mean(x, axis=axis) - np.mean(c, axis=axis)", "",
        f"control = {control!r}", "rows = []", "for g, x in data.items():", "    if g == control:", "        continue",
        "    # " + tr("ブートストラップ (BCa)。乱数の種を固定しているので毎回同じ結果", "bootstrap (BCa); the seed is fixed, so the result is the same every time"),
        f"    boot = stats.bootstrap((x, data[control]), mean_diff, n_resamples={n_boot}, confidence_level={conf!r}, method='BCa', vectorized=True, rng=np.random.default_rng({seed}))",
        "    rows.append([f'{g} - {control}', mean_diff(x, data[control]), boot.confidence_interval.low, boot.confidence_interval.high, len(x), len(data[control])])",
        'result = pd.DataFrame(rows, columns=["comparison", "difference between means", "CI, lower", "CI, upper", "n", "n (control)"])',
        'groups = pd.DataFrame({g: [len(v), v.mean(), v.std(ddof=1)] for g, v in data.items()}, index=["n", "mean", "SD"]).T',
        "print(groups)", "result"])


# ------------------------------------------------------------------------------ Bayes factors added to existing analyses
GRID = "grid = np.round(np.arange(0.05, 2.0001, 0.05), 2)  # "


def _named(named: list, var: str) -> str:
    """The widths of the robustness table: the chosen one and those with a name in R's BayesFactor."""
    code = {"√2/2": "np.sqrt(2) / 2", "1": "1.0", "√2": "np.sqrt(2)", "1/√27": "1 / np.sqrt(27)", "1/3": "1 / 3", "1/√3": "1 / np.sqrt(3)"}
    return "named = {" + ", ".join([f'"chosen": {var}'] + [f'"{nm}": {code[txt]}' for nm, txt, _ in named]) + "}"


def _robust_t(call: str, per_column: bool) -> str:
    """Robustness of a t-test Bayes factor: `call` is the library call with the width named w."""
    head = ("\n# " + tr("頑健性: 事前分布の尺度 r を変えて同じ関数で BF10 を計算し直す", "robustness: BF10 recomputed by the same function over a range of prior scales r") + "\n"
            + GRID + tr("グラフの横軸", "the X axis of the plot") + "\n" + _named(estimation.NAMED_R, "prior_scale") + "\n")
    if per_column:
        return (head + f"robustness = pd.DataFrame({{c: [{call} for w in grid] for c, v in data.items() if len(v) >= 2}}, index=grid)\n"
                f"bf10_named = pd.DataFrame({{c: [{call} for w in named.values()] for c, v in data.items() if len(v) >= 2}}, index=list(named))\n"
                "print(bf10_named)")
    return (head + f"robustness = pd.DataFrame({{'r': grid, 'BF10': [{call} for w in grid]}})\n"
            f"bf10_named = {{name: {call} for name, w in named.items()}}\n"
            "print(bf10_named)")


def _bf_two_group(opt: dict) -> str:
    test = opt.get("test", "unpaired_t")
    if test not in estimation.BF_TESTS:
        return ""
    r = estimation.bf_scale(opt)
    paired = test in ("paired_t", "ratio_paired_t")
    sizes = "len(x), len(y), paired=True" if paired else "len(a), len(b)"
    return ("\nimport pingouin as pg\n"
            f"prior_scale = {r!r}  # " + tr("効果量の Cauchy 事前分布の尺度", "scale of the Cauchy prior on the effect size") + "\n"
            f"bf10 = pg.bayesfactor_ttest(res.statistic, {sizes}, r=prior_scale)  # " + tr("JZS Bayes 因子(両側)", "JZS Bayes factor (two-sided)") + "\n"
            'print("BF10 =", bf10, " BF01 =", 1 / bf10)'
            + (_robust_t(f"pg.bayesfactor_ttest(res.statistic, {sizes}, r=w)", False) if opt.get("bf_robust") else ""))


def _bf_one_sample(opt: dict) -> str:
    test = opt.get("test", "t")
    if test not in ("t", "lognormal"):
        return ""
    r = estimation.bf_scale(opt)
    mu = float(opt.get("mu", 0) or 0)
    if test == "lognormal":
        mu = mu if mu > 0 else 1.0
    call = f"stats.ttest_1samp(np.log10(v), np.log10({mu!r}))" if test == "lognormal" else f"stats.ttest_1samp(v, {mu!r})"
    return ("\nimport pingouin as pg\n"
            f"prior_scale = {r!r}  # " + tr("効果量の Cauchy 事前分布の尺度", "scale of the Cauchy prior on the effect size") + "\n"
            f"bf10 = {{c: pg.bayesfactor_ttest({call}.statistic, len(v), r=prior_scale) for c, v in data.items() if len(v) >= 2}}  # " + tr("JZS Bayes 因子(両側)", "JZS Bayes factor (two-sided)") + "\n"
            "bf01 = {c: 1 / b for c, b in bf10.items()}\n"
            "print('BF10:', bf10)\nprint('BF01:', bf01)"
            + (_robust_t(f"pg.bayesfactor_ttest({call}.statistic, len(v), r=w)", True) if opt.get("bf_robust") else ""))


def _bf_correlation(table: dict, opt: dict) -> str:
    if opt.get("method", "pearson") != "pearson":
        return ""
    how = opt.get("bf_method", "ly")
    kappa = estimation.bf_kappa(opt)
    which = "control" if table.get("type") == "xy" else opt.get("pairs", "matrix")
    args = f"method={how!r}" + (f", kappa={kappa!r}" if how == "ly" else "")
    if which == "matrix":
        return ("\nimport pingouin as pg\n"
                "bf10 = pd.DataFrame(index=w.columns, columns=w.columns, dtype=float)  # " + tr("各組の Bayes 因子", "Bayes factor of every pair") + "\n"
                "for a in w.columns:\n    for b in w.columns:\n        if a == b:\n            continue\n        ok = w[[a, b]].dropna()\n"
                "        if len(ok) >= 3 and np.ptp(ok[a]) > 0 and np.ptp(ok[b]) > 0:\n"
                f"            bf10.loc[a, b] = pg.bayesfactor_pearson(stats.pearsonr(ok[a], ok[b]).statistic, len(ok), {args})\n"
                "print(bf10)\nr")
    return ("\nimport pingouin as pg\n"
            f"bf10 = {{k: pg.bayesfactor_pearson(v[0], len(w[list(k)].dropna()), {args}) for k, v in results.items()}}  # " + tr("各組の Bayes 因子(両側)", "Bayes factor of every pair (two-sided)") + "\n"
            "bf01 = {k: 1 / b for k, b in bf10.items()}\n"
            "print('BF10:', bf10)\nprint('BF01:', bf01)\n"
            + (("# " + tr("頑健性: 事前分布の幅 kappa を変えて同じ関数で BF10 を計算し直す", "robustness: BF10 recomputed by the same function over a range of prior widths kappa") + "\n"
                + GRID + tr("グラフの横軸", "the X axis of the plot") + "\n" + _named(estimation.NAMED_KAPPA, repr(kappa)) + "\n"
                "ns = {k: len(w[list(k)].dropna()) for k in results}\n"
                "robustness = pd.DataFrame({k: [pg.bayesfactor_pearson(v[0], ns[k], method='ly', kappa=x) for x in grid] for k, v in results.items()}, index=grid)\n"
                "bf10_named = pd.DataFrame({k: [pg.bayesfactor_pearson(v[0], ns[k], method='ly', kappa=x) for x in named.values()] for k, v in results.items()}, index=list(named))\n"
                "print(bf10_named)\n") if opt.get("bf_robust") and how == "ly" else "")
            + "results")


def _bf_binomial(table: dict, opt: dict) -> str:
    from .contingency import counts
    _m, rows, _cols = counts(table)
    if len(rows) != 2 or opt.get("test", "binomial") != "binomial":
        return ""
    a = 1.0 if opt.get("bf_a") in (None, "") else float(opt.get("bf_a"))
    b = 1.0 if opt.get("bf_b") in (None, "") else float(opt.get("bf_b"))
    return ("\nimport pingouin as pg\n"
            f"prior_a, prior_b = {a!r}, {b!r}  # " + tr("対立仮説での割合の事前分布 Beta(a, b)", "prior Beta(a, b) on the proportion under the alternative") + "\n"
            "if 0 < p0 < 1:\n"
            "    bf10 = pg.bayesfactor_binom(int(observed[0]), int(observed.sum()), float(p0), a=prior_a, b=prior_b)\n"
            '    print("BF10 =", bf10, " BF01 =", 1 / bf10)')


def with_bayes(gen, kind: str):
    """The generator of an existing analysis, followed by the Bayes factor when the analysis asks for it."""
    def wrapped(var: str, table: dict, opt: dict) -> str:
        src = gen(var, table, opt)
        if not opt.get("bayes"):
            return src
        return src + (_bf_two_group(opt) if kind == "two_group" else _bf_one_sample(opt) if kind == "one_sample"
                      else _bf_binomial(table, opt) if kind == "goodness_of_fit" else _bf_correlation(table, opt))
    return wrapped


GENERATORS = {"equivalence_test": equivalence_test, "estimation_plot": estimation_plot}
