"""Python source for the reproducibility notebook.

Each analysis is written as plain calls to the general libraries (scipy, statsmodels, pingouin,
scikit-posthocs, lmfit) on a pandas table, so the notebook runs without TycheStat and anyone can
read exactly what was computed. The code mirrors what the app's own modules call; tests execute
the generated code and compare its numbers with the app's results.

A data table becomes one DataFrame:
  column  -> wide, one column per data set, one row per subject
  xy      -> long: x, column, replicate, value
  grouped -> long: row, column, replicate, value
  contingency, parts of whole -> wide counts: one row per row title, one column per data set
  survival -> one line per subject: time, column, code (1 = death/event and 0 = censored by default)
"""
from __future__ import annotations

import pandas as pd

from itertools import combinations

import numpy as np

from . import mc, rjobs, xy
from .column import mw_plan, sr_plan
from .lang import tr
from .tables import _num, group_arrays, to_long


def q(v) -> str:
    return repr(v)


def data_cell(var: str, table: dict) -> str:
    """Source that rebuilds the table as a DataFrame named `var`."""
    df = to_long(table)
    names = [str(g) for g in table.get("groups", [])]
    kind = table.get("type", "column")
    if kind in ("contingency", "parts"):
        from .contingency import count_frame
        m, rows, cols = count_frame(table)
        return (f"{var} = pd.DataFrame({m.tolist()!r},\n    index={rows!r},\n    columns={cols!r})\n{var}")
    if kind == "survival":
        recs = []
        labels = table.get("rowLabels") or []
        for i, row in enumerate(table.get("values", [])):
            x = _num(labels[i]) if i < len(labels) else None
            for j, g in enumerate(names):
                cell = row[j] if j < len(row) else []
                raw = cell[0] if cell else None
                y = None if raw is None or str(raw).strip().endswith("*") else _num(raw)
                if x is not None and y is not None:
                    recs.append(f"    [{x!r}, {g!r}, {y!r}],")
        return f"{var} = pd.DataFrame([\n" + "\n".join(recs) + f"\n], columns=['time', 'column', 'code'])\n{var}.head()"
    if kind == "nested":
        from .nested import nested_long
        d = nested_long(table)
        recs = [f"    [{float(v)!r}, {t!r}, {int(k) + 1}]," for v, t, k in zip(d["y"], d["trt"], d["k"])]
        return f"{var} = pd.DataFrame([\n" + "\n".join(recs) + f"\n], columns=['value', 'column', 'subcolumn'])\n{var}.head()"
    if kind == "multiple":
        from .correlation import mv_frame
        w = mv_frame(table)
        lines = []
        for g in w.columns:
            col = w[g]
            vals = [None if pd.isna(v) else (str(v) if isinstance(col.dtype, pd.CategoricalDtype) else float(v)) for v in col]
            lines.append(f"    {q(g)}: {vals!r},")
        return f"{var} = pd.DataFrame({{\n" + "\n".join(lines) + "\n})\n" + var
    if kind == "column":
        n = int(df["row"].max()) + 1 if len(df) else 0
        lines = []
        for g in names:
            col = [None] * n
            for r, v in zip(df.loc[df["group"] == g, "row"], df.loc[df["group"] == g, "value"]):
                col[int(r)] = float(v)
            lines.append(f"    {q(g)}: {col!r},")
        return f"{var} = pd.DataFrame({{\n" + "\n".join(lines) + "\n})\n" + var
    first = "x" if kind == "xy" else "row"
    recs = []
    for _, r in df.iterrows():
        key = float(r["x"]) if kind == "xy" else str(r["row_label"] or f"row {int(r['row']) + 1}")
        recs.append(f"    [{key!r}, {q(r['group'])}, {int(r['rep']) + 1}, {float(r['value'])!r}],")
    return (f"{var} = pd.DataFrame([\n" + "\n".join(recs) + f"\n], columns=[{first!r}, 'column', 'replicate', 'value'])\n"
            f"{var}.head()")


def r_cell(job: dict, what: str) -> str:
    """Source of a cell that runs the R script of a job (see rbridge.py) with Rscript and reads
    its result. Needs R with the packages the script loads; it does not need TycheStat."""
    d = job["data"]
    labels = {rf"\\b{k}\\b": v for k, v in job["labels"].items()}
    take = "r_result" if what == "pairs" else 'r_result.get("comparisons", [])'
    lines = [
        "import json, pathlib, subprocess, tempfile",
        "",
        "# " + tr("R に渡すデータ(水準は記号で表す。記号と名前の対応は下の labels)", "the data passed to R (levels are coded; `labels` below maps the codes to the names)"),
        f"r_data = pd.DataFrame({d.values.tolist()!r}, columns={list(d.columns)!r})",
        f"labels = {labels!r}",
        "r_code = r\"\"\"\n" + job["code"] + "\"\"\"",
        "with tempfile.TemporaryDirectory() as tmp:",
        '    r_data.to_csv(pathlib.Path(tmp, "data.csv"), index=False)',
        '    pathlib.Path(tmp, "analysis.R").write_text(r_code, encoding="utf-8")',
        '    subprocess.run(["Rscript", "--vanilla", "analysis.R"], cwd=tmp, check=True)',
        '    r_result = json.loads(pathlib.Path(tmp, "out.json").read_text(encoding="utf-8"))',
    ]
    if what == "mixed" and "lmer(" in job["code"]:
        kr = 'ddf = "Kenward-Roger"' in job["code"]
        lines += ['print(pd.DataFrame(r_result["anova"]))  # ' + (tr("固定効果(タイプ III、Kenward-Roger の自由度)", "fixed effects (Type III, Kenward-Roger degrees of freedom)") if kr
                                                                  else tr("固定効果(タイプ III、Satterthwaite の自由度)", "fixed effects (Type III, Satterthwaite's degrees of freedom)")),
                  'print(pd.DataFrame(r_result["varcorr"]))  # ' + tr("変量効果", "random effects"),
                  'print(pd.DataFrame(r_result["ranova"]))  # ' + tr("個体の変量効果の尤度比検定", "likelihood ratio test of the random subject effect")]
    lines += [f"comparisons = pd.DataFrame({take})",
              "if len(comparisons):",
              '    comparisons = comparisons.replace({c: labels for c in comparisons.columns if comparisons[c].dtype == object}, regex=True)',
              "comparisons"]
    return "\n".join(lines)


def _mixed_adjust(opt: dict, by: str | None) -> str:
    """Correction applied in Python to comparisons that R returned uncorrected."""
    method = opt.get("method") or "sidak"
    if opt.get("compare", "none") == "none" or method in ("tukey", "dunnett"):
        return ""
    alpha = round(1 - _conf(opt), 10)
    lib_method = mc.CORRECTIONS[method][0]
    one = "lambda p: p" if lib_method is None else f"lambda p: multipletests(p, alpha={alpha!r}, method={lib_method!r})[1]"
    if by and opt.get("family_scope", "per") != "all":
        return f'\ncomparisons["adjusted P"] = comparisons.groupby({by!r}, sort=False)["p.value"].transform({one})\ncomparisons'
    return f'\ncomparisons["adjusted P"] = ({one})(comparisons["p.value"])\ncomparisons'


def _row_levels(table: dict) -> list[str]:
    df = to_long(table)
    out = []
    for i in sorted(df["row"].unique()):
        out.append(str(df.loc[df["row"] == i, "row_label"].iloc[0] or f"row {int(i) + 1}"))
    return out


def _col_levels(table: dict) -> list[str]:
    df = to_long(table)
    return [g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()]


def _conf(opt: dict) -> float:
    try:
        return float(opt.get("conf", 95)) / 100
    except (TypeError, ValueError):
        return 0.95


def _adjust_lines(method: str, alpha: float, pvar: str = "p_raw") -> tuple[str, str | None]:
    """Source computing `p_adj` from `p_raw`, and the expression for the CI alpha (or None)."""
    lib_method = mc.CORRECTIONS[method][0]
    if lib_method is None:
        return f"p_adj = np.asarray({pvar})  # Fisher's LSD: no correction", f"{alpha!r}"
    line = f"p_adj = multipletests({pvar}, alpha={alpha!r}, method={lib_method!r})[1]"
    if method == "bonferroni":
        return line, f"{alpha!r} / len({pvar})"
    if method == "sidak":
        return line, f"1 - (1 - {alpha!r}) ** (1 / len({pvar}))"
    return line, None


# --------------------------------------------------------------------------- column tables
def descriptive(var: str, table: dict, opt: dict) -> str:
    items = set(opt.get("items") or ["minmax", "mean"])
    conf = _conf(opt)
    qm = opt.get("quantile", "weibull")
    rows = ['"Number of values": len(v)']
    if "minmax" in items:
        rows.append('"Minimum": v.min()')
    if "quartiles" in items:
        rows += [f'"25% Percentile": np.percentile(v, 25, method={qm!r})', f'"Median": np.percentile(v, 50, method={qm!r})',
                 f'"75% Percentile": np.percentile(v, 75, method={qm!r})']
    if "minmax" in items:
        rows.append('"Maximum": v.max()')
    if "mean" in items:
        rows += ['"Mean": v.mean()', '"Std. Deviation": v.std(ddof=1)', '"Std. Error of Mean": stats.sem(v)']
    if "ci_mean" in items:
        rows += [f'"Lower {conf * 100:g}% CI of mean": stats.t.interval({conf!r}, len(v) - 1, loc=v.mean(), scale=stats.sem(v))[0]',
                 f'"Upper {conf * 100:g}% CI of mean": stats.t.interval({conf!r}, len(v) - 1, loc=v.mean(), scale=stats.sem(v))[1]']
    if "ci_median" in items:
        rows += [f'"Lower {conf * 100:g}% CI of median": stats.quantile_test(v, q=np.median(v), p=0.5).confidence_interval({conf!r}).low',
                 f'"Upper {conf * 100:g}% CI of median": stats.quantile_test(v, q=np.median(v), p=0.5).confidence_interval({conf!r}).high']
    if "cv" in items:
        rows.append('"Coefficient of variation": stats.variation(v, ddof=1)')
    if "geomean" in items:
        rows += ['"Geometric mean": stats.gmean(v)', '"Geometric SD factor": stats.gstd(v)']
    if "hmean" in items:
        rows.append('"Harmonic mean": stats.hmean(v)')
    if "skew" in items:
        rows += ['"Skewness": stats.skew(v, bias=False)', '"Kurtosis": stats.kurtosis(v, bias=False)']
    if "sum" in items:
        rows.append('"Sum": v.sum()')
    body = ",\n        ".join(rows)
    return (f"cols = {_col_levels(table)!r}\n"
            "summary = {}\n"
            "for c in cols:\n"
            f"    v = {var}[c].dropna().to_numpy(float)\n"
            f"    summary[c] = {{\n        {body},\n    }}\n"
            "summary = pd.DataFrame(summary)\nsummary")


def normality(var: str, table: dict, opt: dict) -> str:
    tests = [t for t in (opt.get("tests") or ["ad", "dagostino", "shapiro", "ks"])]
    calls = {
        "ad": ('"Anderson-Darling"', "normal_ad(v)", 8),
        "dagostino": ('"D\'Agostino-Pearson"', "tuple(stats.normaltest(v))", 8),
        "shapiro": ('"Shapiro-Wilk"', "tuple(stats.shapiro(v))", 3),
        "ks": ('"Kolmogorov-Smirnov (Lilliefors)"', 'lilliefors(v, dist="norm", pvalmethod="approx")', 5),
    }
    lines = ["from statsmodels.stats.diagnostic import lilliefors, normal_ad", "",
             f"cols = {_col_levels(table)!r}", "rows = []", "for c in cols:", f"    v = {var}[c].dropna().to_numpy(float)"]
    for t in tests:
        name, call, nmin = calls[t]
        lines += [f"    if len(v) >= {nmin}:", f"        stat, p = {call}", f"        rows.append([c, {name}, stat, p])"]
    lines += ['normality = pd.DataFrame(rows, columns=["column", "test", "statistic", "P value"])', "normality"]
    return "\n".join(lines)


def _has_r_base() -> bool:
    from . import rbridge
    return bool(rbridge.capabilities()["base"])


def _var_test_cell(a: str, b: str, var: str) -> str:
    from . import rbridge
    return ("\n\n# " + tr("分散を比べる F 検定(R の var.test)", "F test to compare variances (var.test in R)") + "\n"
            "import json, pathlib, subprocess, tempfile\n\n"
            'r_data = pd.DataFrame({"value": pd.concat([a, b]), "g": ["a"] * len(a) + ["b"] * len(b)})\n'
            "r_code = r\"\"\"\n" + rbridge.VAR_TEST + "\"\"\"\n"
            "with tempfile.TemporaryDirectory() as tmp:\n"
            '    r_data.to_csv(pathlib.Path(tmp, "data.csv"), index=False)\n'
            '    pathlib.Path(tmp, "analysis.R").write_text(r_code, encoding="utf-8")\n'
            '    subprocess.run(["Rscript", "--vanilla", "analysis.R"], cwd=tmp, check=True)\n'
            '    f_test = json.loads(pathlib.Path(tmp, "out.json").read_text(encoding="utf-8"))\n'
            'print("F test:", f_test)')


def two_group(var: str, table: dict, opt: dict) -> str:
    data = group_arrays(table)
    names = list(data)
    a = opt.get("a") or names[0]
    b = opt.get("b") or names[1]
    if opt.get("direction") == "b_a":
        a, b = b, a
    test = opt.get("test", "unpaired_t")
    conf = _conf(opt)
    one = opt.get("tails") == "one"
    tail = ("p_value = res.pvalue / 2  # " + tr("片側: 両側 P 値の半分(効果が予測した向きに出た場合)", "one-tailed: half the two-tailed P value (effect in the predicted direction)")
            if one else "p_value = res.pvalue  # " + tr("両側", "two-tailed"))
    if test in ("unpaired_t", "welch_t"):
        eq = test == "unpaired_t"
        return (f"a = {var}[{a!r}].dropna()\nb = {var}[{b!r}].dropna()\n"
                f"res = stats.ttest_ind(a, b, equal_var={eq})\n{tail}\n"
                f"ci = res.confidence_interval({conf!r})\n"
                'long = pd.DataFrame({"value": pd.concat([a, b]), "group": ["a"] * len(a) + ["b"] * len(b)})\n'
                'r_squared = smf.ols("value ~ C(group)", long).fit().rsquared\n'
                'print("t =", res.statistic, " df =", res.df, " P =", p_value)\n'
                f'print("difference between means ({a} - {b}) =", a.mean() - b.mean(), " {conf * 100:g}% CI:", ci.low, "to", ci.high)\n'
                'print("R squared (eta squared) =", r_squared)'
                + ("\nimport pingouin as pg\nprint(\"Cohen's d =\", pg.compute_effsize(a, b, eftype='cohen'), \" Hedges' g =\", pg.compute_effsize(a, b, eftype='hedges'))" if opt.get("effect_sizes") else "")
                + (_var_test_cell(a, b, var) if eq and opt.get("f_test", True) and _has_r_base() else ""))
    if test in ("lognormal_t", "lognormal_welch_t"):
        eq = test == "lognormal_t"
        return (f"a = np.log10({var}[{a!r}].dropna())  # " + tr("lognormal: 対数をとって t 検定", "lognormal: t test on the logarithms") + "\n"
                f"b = np.log10({var}[{b!r}].dropna())\n"
                f"res = stats.ttest_ind(a, b, equal_var={eq})\n{tail}\n"
                f"ci = res.confidence_interval({conf!r})\n"
                'print("t =", res.statistic, " df =", res.df, " P =", p_value)\n'
                f'print("geometric means:", 10 ** a.mean(), 10 ** b.mean())\n'
                f'print("ratio of geometric means ({a}/{b}) =", 10 ** (a.mean() - b.mean()), " {conf * 100:g}% CI:", 10 ** ci.low, "to", 10 ** ci.high)')
    if test in ("paired_t", "ratio_paired_t"):
        ratio = test == "ratio_paired_t"
        pre = (f"pairs = {var}[[{a!r}, {b!r}]].dropna()  # " + tr("両方の値がある行だけ", "rows with both values") + "\n"
               + (f"x, y = np.log10(pairs[{a!r}]), np.log10(pairs[{b!r}])  # " + tr("比の検定: 対数をとって対応のある t 検定", "ratio test: paired t test on the logarithms") + "\n"
                  if ratio else f"x, y = pairs[{a!r}], pairs[{b!r}]\n"))
        out = (f"res = stats.ttest_rel(x, y)\n{tail}\nci = res.confidence_interval({conf!r})\n"
               'pairing = stats.pearsonr(x, y, alternative="greater")\n'
               'print("t =", res.statistic, " df =", res.df, " P =", p_value)\n')
        if ratio:
            out += (f'print("geometric mean of ratios ({a} / {b}) =", 10 ** (x - y).mean(), " {conf * 100:g}% CI:", 10 ** ci.low, "to", 10 ** ci.high)\n')
        else:
            out += (f'print("mean of differences ({a} - {b}) =", (x - y).mean(), " {conf * 100:g}% CI:", ci.low, "to", ci.high)\n')
        return pre + out + 'print("pairing: r =", pairing.statistic, " one-tailed P =", pairing.pvalue)'
    if test == "mann_whitney":
        plan, _ = mw_plan(data[a], data[b], opt.get("p_method", "auto"))
        method = "stats.PermutationMethod(n_resamples=np.inf)" if plan == "perm" else repr(plan)
        why = {"perm": tr("同順位があるので、すべての並べ替えを数えて正確な P 値を求める", "ties are present, so the exact P value is found by enumerating every arrangement"),
               "exact": tr("正確な P 値", "exact P value"), "asymptotic": tr("正規近似", "normal approximation"), "auto": tr("scipy の既定の規則", "scipy's default rule")}[plan]
        return (f"a = {var}[{a!r}].dropna()\nb = {var}[{b!r}].dropna()\n"
                f"res = stats.mannwhitneyu(a, b, alternative=\"two-sided\", method={method})  # {why}\n"
                + (f"p_value = min(stats.mannwhitneyu(a, b, alternative=alt, method={method}).pvalue for alt in (\"less\", \"greater\"))  # "
                   + tr("片側: データが動いた向きの片側検定(両側の半分とは限らない)", "one-tailed: the one-sided test in the direction the data went (not always half the two-tailed P)") + "\n" if one else tail + "\n")
                +
                "u = min(res.statistic, len(a) * len(b) - res.statistic)\n"
                'ranks = stats.rankdata(pd.concat([a, b]))\n'
                'print("Mann-Whitney U =", u, " P =", p_value)\n'
                'print("mean ranks:", ranks[:len(a)].mean(), ranks[len(a):].mean())')
    if test == "ks":
        return (f"a = {var}[{a!r}].dropna()\nb = {var}[{b!r}].dropna()\n"
                'res = stats.ks_2samp(a, b, method="auto")\np_value = res.pvalue\n'
                'print("Kolmogorov-Smirnov D =", res.statistic, " P =", p_value)')
    pratt = bool(opt.get("pratt"))
    from .column import _paired
    px, py = _paired(table, a, b)
    plan, _ = sr_plan(px, py, pratt, opt.get("p_method", "auto"))
    method = "stats.PermutationMethod(n_resamples=np.inf)" if plan == "perm" else repr(plan)
    extra = ", correction=True" if plan == "asymptotic" else ""
    return (f"pairs = {var}[[{a!r}, {b!r}]].dropna()\nx, y = pairs[{a!r}], pairs[{b!r}]\n"
            f"res = stats.wilcoxon(x, y, zero_method={'pratt' if pratt else 'wilcox'!r}, alternative=\"two-sided\", method={method}{extra})\n"
            + (f"p_value = min(stats.wilcoxon(x, y, zero_method={'pratt' if pratt else 'wilcox'!r}, alternative=alt, method={method}{extra}).pvalue for alt in (\"less\", \"greater\"))  # "
               + tr("片側: データが動いた向きの片側検定(両側の半分とは限らない)", "one-tailed: the one-sided test in the direction the data went (not always half the two-tailed P)") + "\n" if one else tail + "\n") +
            'pairing = stats.spearmanr(x, y, alternative="greater")\n'
            'print("P =", p_value, " median of differences =", (x - y).median())\n'
            'print("pairing: rs =", pairing.statistic, " one-tailed P =", pairing.pvalue)')


def _pair_positions(levels: list[str], pairs: list[tuple[str, str]]) -> list[tuple[int, int]]:
    """Position of each wanted pair in statsmodels' t_test_pairwise output and its sign:
    statsmodels lists (later - earlier) for every pair, ordered by the earlier level."""
    order = {}
    for pos, (i, j) in enumerate(combinations(range(len(levels)), 2)):
        order[(levels[i], levels[j])] = pos
    out = []
    for a, b in pairs:
        if (a, b) in order:
            out.append((order[(a, b)], -1))  # wanted a - b, statsmodels gives b - a
        else:
            out.append((order[(b, a)], 1))
    return out


def _pooled_block(model: str, term: str, levels: list[str], pairs, method: str, alpha: float) -> str:
    pos = _pair_positions(levels, pairs)
    adj, ci = _adjust_lines(method, alpha)
    labels = [f"{a} vs. {b}" for a, b in pairs]
    lines = [f"pw = {model}.t_test_pairwise({term!r})  # " + tr("誤差項をプールした対比較(全組)", "all pairwise comparisons with the pooled error term"),
             f"rows = {[p for p, _ in pos]!r}   # " + tr("使う比較の位置", "positions of the comparisons used"),
             f"sign = np.array({[s for _, s in pos]!r})  # " + tr("statsmodels は(後の水準 − 前の水準)を返すので向きをそろえる", "statsmodels reports (later level - earlier level); align the direction"),
             "frame = pw.result_frame.iloc[rows]",
             'p_raw = frame["P>|t|"].to_numpy()', adj,
             f'comparisons = pd.DataFrame({{"comparison": {labels!r}, "mean diff": sign * frame["coef"].to_numpy(), "P": p_raw, "adjusted P": p_adj}})']
    if ci:
        lines += [f"ci = {model}.t_test(pw.contrasts).conf_int(alpha={ci})[rows]",
                  'comparisons["CI lower"] = np.where(sign > 0, ci[:, 0], -ci[:, 1])',
                  'comparisons["CI upper"] = np.where(sign > 0, ci[:, 1], -ci[:, 0])']
    return "\n".join(lines + ["comparisons"])


def _pairs(names, compare, control, chosen=None):
    if compare == "pairs":
        return [(str(a), str(b)) for a, b in (chosen or []) if str(a) in names and str(b) in names and str(a) != str(b)]
    if compare == "control":
        return [(g, control) for g in names if g != control]
    return list(combinations(names, 2))


def one_way(var: str, table: dict, opt: dict) -> str:
    names = _col_levels(table)
    test = opt.get("test", "anova")
    compare = opt.get("compare", "none")
    method = opt.get("method") or {"anova": "tukey" if compare == "all" else "sidak" if compare == "pairs" else "dunnett", "welch": "dunnett_t3", "kruskal": "dunn"}[test]
    control = opt.get("control") or names[0]
    alpha = round(1 - _conf(opt), 10)
    swap = bool(opt.get("swap"))
    pairs = _pairs(names, compare, control, opt.get("pairs"))
    if swap:
        pairs = [(b, a) for a, b in pairs]
    head = (f"cols = {names!r}\n"
            f"samples = [{var}[c].dropna() for c in cols]\n"
            f"long = {var}[cols].melt(var_name=\"group\", value_name=\"value\").dropna()\n"
            "long[\"group\"] = pd.Categorical(long[\"group\"], categories=cols)\n")
    if test == "anova":
        code = head + ('long["centered"] = long["value"] - long["value"].mean()  # ' + tr("全体の平均を引く(分散分析は変わらず、大きな値でも精度が保たれる)", "minus the grand mean (the ANOVA is unchanged; large values keep their accuracy)") + "\n"
                       'model = smf.ols("centered ~ C(group)", long).fit()\n'
                       "anova = anova_lm(model, typ=1)\n"
                       'brown_forsythe = stats.levene(*samples, center="median")\n'
                       + ("bartlett = stats.bartlett(*samples)\n" if all((to_long(table)["group"] == g).sum() >= 5 for g in names) else "")
                       + 'print(anova)\nprint("R squared =", model.rsquared)\nprint("Brown-Forsythe test:", brown_forsythe)'
                       + ('\neta_squared = anova.loc["C(group)", "sum_sq"] / anova["sum_sq"].sum()  # ' + tr("一元配置では η² = 偏 η² = R²", "in one-way ANOVA eta² = partial eta² = R²")
                          + '\nprint("eta squared =", eta_squared, " Cohen\'s f =", np.sqrt(eta_squared / (1 - eta_squared)))' if opt.get("effect_sizes") else ""))
    elif test == "welch":
        code = head + ("from statsmodels.stats.oneway import anova_oneway\n\n"
                       'welch = anova_oneway(samples, use_var="unequal", welch_correction=True)\n'
                       'brown_forsythe = anova_oneway(samples, use_var="bf")\n'
                       'print("Welch:", welch.statistic, welch.df_num, welch.df_denom, welch.pvalue)\n'
                       'print("Brown-Forsythe:", brown_forsythe.statistic, brown_forsythe.df_num, brown_forsythe.df_denom, brown_forsythe.pvalue)')
    else:
        from .column import kw_exact_possible
        data = group_arrays(table)
        code = head + 'kruskal = stats.kruskal(*samples)\nprint(kruskal)'
        if opt.get("p_method", "auto") != "asymptotic" and kw_exact_possible([data[g] for g in names]):
            code += ("\n# " + tr("標本が小さいので、すべての割り当てを数えた正確な P 値", "small samples: exact P value from enumerating every assignment") + "\n"
                     "exact = stats.permutation_test(tuple(samples), lambda *s, axis=-1: stats.kruskal(*s, axis=axis).statistic,\n"
                     '                               permutation_type="independent", n_resamples=np.inf, alternative="greater", vectorized=True)\n'
                     'p_exact = exact.pvalue\nprint("exact P =", p_exact)')
    if compare == "trend":
        return code + ("\n\n# " + tr("線形トレンドの検定(列の順序 1, 2, 3 … を説明変数に。誤差は分散分析の残差)", "test for linear trend (column order 1, 2, 3 ... as predictor; error = ANOVA residual)") + "\n"
                       'long["x"] = long["group"].cat.codes + 1.0\n'
                       'linear = smf.ols("centered ~ x", long).fit()\n'
                       'cells = smf.ols("value ~ C(group) - 1", long).fit()\n'
                       "n_i = np.array([len(v) for v in samples], float)\nxs = np.arange(1, len(cols) + 1, dtype=float)\n"
                       "w = n_i * (xs - (n_i * xs).sum() / n_i.sum())\n"
                       "trend = cells.t_test(w / (w * xs).sum())  # " + tr("群の平均の、列の順序に対する傾き", "slope of the group means on the column order") + "\n"
                       'print("slope =", trend.effect[0], " P (linear trend) =", float(trend.pvalue))\n'
                       'print("R squared =", linear.ess / linear.centered_tss)\n'
                       "nonlinear = anova_lm(linear, model)  # " + tr("直線からのずれ", "departure from a straight line") + "\nprint(nonlinear)")
    if compare == "none":
        return code
    labels = [f"{a} vs. {b}" for a, b in pairs]
    idx = {g: i for i, g in enumerate(names)}
    code += "\n\n# " + tr("多重比較", "multiple comparisons") + "\n"
    if test == "anova" and method == "tukey":
        ij = [(idx[a], idx[b]) for a, b in pairs]
        code += ("tukey = stats.tukey_hsd(*samples)\n"
                 f"ci = tukey.confidence_interval({1 - alpha!r})\n"
                 f"comparisons = pd.DataFrame([[f\"{{cols[i]}} vs. {{cols[j]}}\", tukey.statistic[i, j], ci.low[i, j], ci.high[i, j], tukey.pvalue[i, j]] for i, j in {ij!r}],\n"
                 '                           columns=["comparison", "mean diff", "CI lower", "CI upper", "adjusted P"])\ncomparisons')
    elif test == "anova" and method == "dunnett":
        others = [g for g in names if g != control]
        sgn = "-" if swap else ""
        code += (f"control = {var}[{control!r}].dropna()\nothers = {others!r}\n"
                 f"dunnett = stats.dunnett(*[{var}[c].dropna() for c in others], control=control, rng=np.random.default_rng(20261205))\n"
                 f"ci = dunnett.confidence_interval({1 - alpha!r})\n"
                 f"comparisons = pd.DataFrame({{\"comparison\": {labels!r}, \"mean diff\": [{sgn}({var}[c].mean() - control.mean()) for c in others],\n"
                 + ('                            "CI lower": -ci.high, "CI upper": -ci.low, "adjusted P": dunnett.pvalue})\ncomparisons' if swap else
                    '                            "CI lower": ci.low, "CI upper": ci.high, "adjusted P": dunnett.pvalue})\ncomparisons'))
    elif test == "anova":
        code += _pooled_block("model", "C(group)", names, pairs, method, alpha)
    elif test == "welch" and method == "games_howell":
        ij = [(idx[a], idx[b]) for a, b in pairs]
        code += ("games_howell = stats.tukey_hsd(*samples, equal_var=False)\n"
                 f"ci = games_howell.confidence_interval({1 - alpha!r})\n"
                 f"comparisons = pd.DataFrame([[f\"{{cols[i]}} vs. {{cols[j]}}\", games_howell.statistic[i, j], ci.low[i, j], ci.high[i, j], games_howell.pvalue[i, j]] for i, j in {ij!r}],\n"
                 '                           columns=["comparison", "mean diff", "CI lower", "CI upper", "adjusted P"])\ncomparisons')
    elif test == "welch":
        fn = "posthoc_dunnett_t3" if method == "dunnett_t3" else "posthoc_tamhane"
        code += ("import scikit_posthocs as sp\n\n"
                 f"matrix = sp.{fn}(long, val_col=\"value\", group_col=\"group\")\n"
                 f"comparisons = pd.DataFrame([[f\"{{a}} vs. {{b}}\", {var}[a].mean() - {var}[b].mean(), matrix.loc[a, b]] for a, b in {pairs!r}],\n"
                 '                           columns=["comparison", "mean diff", "adjusted P"])\ncomparisons')
    else:
        adj = (f"p_adj = multipletests(p_raw, alpha={alpha!r}, method=\"bonferroni\")[1]  # " + tr("個別の P 値 × 比較の数(上限 1)", "individual P value x number of comparisons (capped at 1)")
               if method == "dunn" else "p_adj = np.asarray(p_raw)  # " + tr("補正なし", "uncorrected"))
        code += ("import scikit_posthocs as sp\n\n"
                 'dunn = sp.posthoc_dunn(long, val_col="value", group_col="group", p_adjust=None)\n'
                 'mean_rank = pd.Series(stats.rankdata(long["value"])).groupby(long["group"].to_numpy()).mean()\n'
                 f"pairs = {pairs!r}\np_raw = [dunn.loc[a, b] for a, b in pairs]\n{adj}\n"
                 'comparisons = pd.DataFrame({"comparison": [f"{a} vs. {b}" for a, b in pairs], "mean rank diff": [mean_rank[a] - mean_rank[b] for a, b in pairs],\n'
                 '                            "P": p_raw, "adjusted P": p_adj})\ncomparisons')
    return code


def rm_one_way(var: str, table: dict, opt: dict) -> str:
    names = _col_levels(table)
    test = opt.get("test", "rm_anova")
    compare = opt.get("compare", "none")
    control = opt.get("control") or names[0]
    alpha = round(1 - _conf(opt), 10)
    assume = opt.get("sphericity", "gg") == "assumed"
    swap = bool(opt.get("swap"))
    pairs = _pairs(names, compare, control, opt.get("pairs"))
    if swap:
        pairs = [(b, a) for a, b in pairs]
    df_all = to_long(table)
    missing = len(names) * df_all["row"].nunique() - len(df_all[df_all["group"].isin(names)])
    if missing and opt.get("missing") == "mixed" and test == "rm_anova":
        return ("# " + tr("欠損値があるため混合効果モデル(R: lmerTest + emmeans)", "values are missing: mixed-effects model (R: lmerTest + emmeans)") + "\n"
                + r_cell(rjobs.job_mixed_one_way(table, opt), "mixed") + _mixed_adjust(opt, None))
    head = (f"cols = {names!r}\n"
            f"wide = {var}[cols].dropna()  # " + tr("すべての条件がそろった個体(行)だけ", "complete subjects (rows) only") + "\n"
            'long = wide.rename_axis("subject").reset_index().melt(id_vars="subject", var_name="cond", value_name="value")\n'
            'long["cond"] = pd.Categorical(long["cond"], categories=cols)\n'
            'long["subject"] = "s" + long["subject"].astype(str)\n')
    if test == "rm_anova":
        code = head + ("import pingouin as pg\n\n"
                       'model = smf.ols("value ~ C(cond) + C(subject)", long).fit()\n'
                       "anova = anova_lm(model, typ=1)  # " + tr("処置(列間)、個体(行間)、残差", "treatment (between columns), individual (between rows), residual") + "\n"
                       'gg = pg.rm_anova(long, dv="value", within="cond", subject="subject", correction=True, detailed=True)  # '
                       + tr("Geisser-Greenhouse のイプシロンと補正後の P 値", "Geisser-Greenhouse epsilon and corrected P value") + "\n"
                       "print(anova)\nprint(gg.T)")
    else:
        from .column import friedman_exact_possible
        fl = to_long(table)
        n_complete = int((fl[fl["group"].isin(names)].groupby("row")["group"].nunique() == len(names)).sum())
        code = head + "friedman = stats.friedmanchisquare(*[wide[c] for c in cols])\nprint(friedman)"
        if opt.get("p_method", "auto") != "asymptotic" and friedman_exact_possible(len(names), n_complete):
            code += ("\n# " + tr("標本が小さいので、行内のすべての並べ替えを数えた正確な P 値", "small sample: exact P value from enumerating every within-row permutation") + "\n"
                     "exact = stats.permutation_test(tuple(wide[c].to_numpy(float) for c in cols), lambda *s, axis=-1: stats.friedmanchisquare(*s, axis=axis).statistic,\n"
                     '                               permutation_type="samples", n_resamples=np.inf, alternative="greater", vectorized=True)\n'
                     'p_exact = exact.pvalue\nprint("exact P =", p_exact)')
    if compare == "none":
        return code
    code += "\n\n# " + tr("多重比較", "multiple comparisons") + "\n"
    if test == "rm_anova" and opt.get("method") in ("tukey", "dunnett"):
        df = to_long(table)
        n = df[df["group"].isin(names)].groupby("row")["group"].nunique()
        complete = {**table, "values": [row for i, row in enumerate(table.get("values", [])) if n.get(i, 0) == len(names)]}
        return code + "# " + tr("R の emmeans(分散分析の残差を使う Tukey / Dunnett)", "emmeans in R (Tukey / Dunnett with the ANOVA residual)") + "\n" + r_cell(
            rjobs.job_rm_one_way_pairs(complete, {**opt, "control": control}), "pairs")
    if test == "rm_anova":
        method = opt.get("method") or "sidak"
        if assume:
            return code + _pooled_block("model", "C(cond)", names, pairs, method, alpha)
        adj, ci = _adjust_lines(method, alpha)
        code += (f"pairs = {pairs!r}\n"
                 "tests = [stats.ttest_rel(wide[a], wide[b]) for a, b in pairs]  # " + tr("各比較はその 2 列だけを使う", "each comparison uses only its two columns") + "\n"
                 f"p_raw = [t.pvalue for t in tests]\n{adj}\n"
                 'comparisons = pd.DataFrame({"comparison": [f"{a} vs. {b}" for a, b in pairs], "mean diff": [(wide[a] - wide[b]).mean() for a, b in pairs],\n'
                 '                            "P": p_raw, "adjusted P": p_adj})\n')
        if ci:
            code += (f"cis = [t.confidence_interval(1 - ({ci})) for t in tests]\n"
                     'comparisons["CI lower"] = [c.low for c in cis]\ncomparisons["CI upper"] = [c.high for c in cis]\n')
        return code + "comparisons"
    method = opt.get("method") or "dunn"
    adj = (f"p_adj = multipletests(p_raw, alpha={alpha!r}, method=\"bonferroni\")[1]" if method == "dunn" else "p_adj = np.asarray(p_raw)")
    return code + ("import scikit_posthocs as sp\n\n"
                   'dunn = sp.posthoc_siegel_friedman(long, y_col="value", group_col="cond", block_col="subject", block_id_col="subject", melted=True, p_adjust=None)\n'
                   "rank_sum = pd.DataFrame(stats.rankdata(wide.to_numpy(float), axis=1), columns=cols).sum()\n"
                   f"pairs = {pairs!r}\np_raw = [dunn.loc[a, b] for a, b in pairs]\n{adj}\n"
                   'comparisons = pd.DataFrame({"comparison": [f"{a} vs. {b}" for a, b in pairs], "rank sum diff": [rank_sum[a] - rank_sum[b] for a, b in pairs],\n'
                   '                            "P": p_raw, "adjusted P": p_adj})\ncomparisons')


# --------------------------------------------------------------------------- grouped tables
def _family_adjust(method: str, alpha: float, scope_all: bool, key: str) -> str:
    lib_method = mc.CORRECTIONS[method][0]
    one = ("lambda p: p" if lib_method is None else f"lambda p: multipletests(p, alpha={alpha!r}, method={lib_method!r})[1]")
    if scope_all:
        return f'comparisons["adjusted P"] = ({one})(comparisons["P"])  # ' + tr("すべての比較を 1 つのファミリーとして補正", "one family for all comparisons")
    return (f'comparisons["adjusted P"] = comparisons.groupby({key!r}, sort=False)["P"].transform({one})  # '
            + tr("行(列)ごとに 1 つのファミリー", "one family per row (or column)"))


def two_way_anova(var: str, table: dict, opt: dict) -> str:
    rows, cols = _row_levels(table), _col_levels(table)
    typ = int(opt.get("ss_type", 3))
    df = to_long(table)
    interaction = len(df) > len(rows) * len(cols) and opt.get("model", "full") != "main"  # main effects only
    formula = "value ~ C(row, Sum) * C(column, Sum)" if interaction else "value ~ C(row, Sum) + C(column, Sum)"
    code = (f"d = {var}[{var}[\"column\"].isin({cols!r})].copy()\n"
            f'd["row"] = pd.Categorical(d["row"], categories={rows!r})\n'
            f'd["column"] = pd.Categorical(d["column"], categories={cols!r})\n'
            f"model = smf.ols({formula!r}, d).fit()\n"
            f"anova = anova_lm(model, typ={typ})  # " + tr(f"タイプ {'III' if typ == 3 else 'II'} の平方和", f"Type {'III' if typ == 3 else 'II'} sums of squares") + "\n"
            'anova["% of total variation"] = 100 * anova["sum_sq"] / model.centered_tss\nprint(anova)'
            + ('\neffects = anova.drop(index=[i for i in ("Intercept", "Residual") if i in anova.index])'
               '\neffects = pd.DataFrame({"eta squared": effects["sum_sq"] / model.centered_tss,'
               ' "partial eta squared": effects["sum_sq"] / (effects["sum_sq"] + anova.loc["Residual", "sum_sq"])})'
               '\neffects["Cohen\'s f"] = np.sqrt(effects["partial eta squared"] / (1 - effects["partial eta squared"]))\nprint(effects)' if opt.get("effect_sizes") else ""))
    compare = opt.get("compare", "none")
    if compare == "none":
        return code
    method = opt.get("method") or "sidak"
    if method in ("tukey", "dunnett"):
        return code + "\n\n# " + tr("多重比較: R の emmeans(単純主効果の Tukey / Dunnett)", "multiple comparisons: emmeans in R (Tukey / Dunnett for simple effects)") + "\n" + r_cell(
            rjobs.job_two_way_pairs(table, opt), "pairs")
    alpha = round(1 - _conf(opt), 10)
    cells = [f"{r} | {c}" for r in rows for c in cols]
    wanted = []
    def level_pairs(levels):
        if opt.get("versus") == "control":
            ctrl = opt.get("control") if opt.get("control") in levels else levels[0]
            return [(x, ctrl) for x in levels if x != ctrl]
        return list(combinations(levels, 2))

    if compare == "within_rows":
        for r in rows:
            for c1, c2 in level_pairs(cols):
                wanted.append((r, f"{c1} vs. {c2}", f"{r} | {c1}", f"{r} | {c2}"))
    else:
        for c in cols:
            for r1, r2 in level_pairs(rows):
                wanted.append((c, f"{r1} vs. {r2}", f"{r1} | {c}", f"{r2} | {c}"))
    pos = _pair_positions(cells, [(w[2], w[3]) for w in wanted])
    key = "row" if compare == "within_rows" else "column"
    return code + ("\n\n# " + tr("多重比較: 単純主効果(誤差は全セルでプール)", "multiple comparisons: simple effects (error pooled over all cells)") + "\n"
                   f'd["cell"] = pd.Categorical(d["row"].astype(str) + " | " + d["column"].astype(str), categories={cells!r})\n'
                   'cell_model = smf.ols("value ~ C(cell)", d).fit()\n'
                   'pw = cell_model.t_test_pairwise("C(cell)")\n'
                   f"rows_used = {[p for p, _ in pos]!r}\nsign = np.array({[s for _, s in pos]!r})\n"
                   "frame = pw.result_frame.iloc[rows_used]\n"
                   f'comparisons = pd.DataFrame({{{key!r}: {[w[0] for w in wanted]!r}, "comparison": {[w[1] for w in wanted]!r},\n'
                   '                            "mean diff": sign * frame["coef"].to_numpy(), "P": frame["P>|t|"].to_numpy()})\n'
                   + _family_adjust(method, alpha, opt.get("family_scope", "per") == "all", key) + "\ncomparisons")


def rm_two_way(var: str, table: dict, opt: dict) -> str:
    rows, cols = _row_levels(table), _col_levels(table)
    design = opt.get("design", "rows_within")
    if opt.get("missing") == "mixed":
        from . import repeated
        try:
            repeated.rm_two_way(table, {**opt, "missing": "refuse", "drop_incomplete": False, "compare": "none"})
        except repeated.MissingValues:
            job = rjobs.job_mixed_two_way(table, opt)
            return ("# " + tr("欠損値があるため混合効果モデル(R: lmerTest + emmeans)", "values are missing: mixed-effects model (R: lmerTest + emmeans)") + "\n"
                    + r_cell(job, "mixed") + _mixed_adjust(opt, job.get("by")))
    code = (f"import pingouin as pg\n\nd = {var}[{var}[\"column\"].isin({cols!r})].copy()\n"
            'd["row"] = d["row"].astype(str)\n')
    if design == "rows_within":
        code += ('d["subject"] = d["column"].astype(str) + "_" + d["replicate"].astype(str)  # ' + tr("各列の同じ副列が同一個体", "the same subcolumn of a column is one subject") + "\n"
                 f'd = d.groupby("subject").filter(lambda g: g["row"].nunique() == {len(rows)})  # ' + tr("すべての時点がそろった個体だけ", "complete subjects only") + "\n"
                 'anova = pg.mixed_anova(d, dv="value", within="row", subject="subject", between="column", correction=True)\n')
        within, between = "row", "column"
    elif design == "groups_within":
        code += ('d["subject"] = d["row"].astype(str) + "_" + d["replicate"].astype(str)  # ' + tr("各行の同じ副列が同一個体", "the same subcolumn of a row is one subject") + "\n"
                 f'd = d.groupby("subject").filter(lambda g: g["column"].nunique() == {len(cols)})\n'
                 'anova = pg.mixed_anova(d, dv="value", within="column", subject="subject", between="row", correction=True)\n')
        within, between = "column", "row"
    else:
        code += ('d["subject"] = "s" + d["replicate"].astype(str)  # ' + tr("同じ副列がすべて同一個体", "the same subcolumn is one subject everywhere") + "\n"
                 f'd = d.groupby("subject").filter(lambda g: len(g) == {len(rows) * len(cols)})\n'
                 'anova = pg.rm_anova(d, dv="value", within=["row", "column"], subject="subject", correction=True, detailed=True)\n')
        within, between = None, None
    code += "anova  # " + tr("p_unc: 球面性を仮定、p_GG_corr: Geisser-Greenhouse 補正後、eps: イプシロン", "p_unc: sphericity assumed, p_GG_corr: Geisser-Greenhouse corrected, eps: epsilon")
    compare = opt.get("compare", "none")
    if compare == "none":
        return code
    method = opt.get("method") or "sidak"
    if method in ("tukey", "dunnett") or opt.get("error") == "model":
        job = rjobs.job_mixed_two_way(table, {**opt, "method": method}, complete=True)
        return code + ("\n\n# " + tr("多重比較: 分散分析のモデルの推定値どうしを R の emmeans で比較", "multiple comparisons: estimated marginal means of the ANOVA model, by emmeans in R") + "\n"
                       + r_cell(job, "comparisons") + _mixed_adjust(opt, job.get("by")))
    alpha = round(1 - _conf(opt), 10)
    welch = opt.get("between_test", "student") == "welch"
    compared = "column" if compare == "within_rows" else "row"
    fixed = "row" if compared == "column" else "column"
    paired = design == "both_within" or within == compared
    fixed_levels = rows if fixed == "row" else cols
    cmp_levels = cols if compared == "column" else rows
    if opt.get("versus") == "control":
        ctrl = opt.get("control") if opt.get("control") in cmp_levels else cmp_levels[0]
        cmp_pairs = [(x, ctrl) for x in cmp_levels if x != ctrl]
    else:
        cmp_pairs = list(combinations(cmp_levels, 2))
    t_call = ("stats.ttest_rel(x[both], y[both])" if paired else f"stats.ttest_ind(x, y, equal_var={not welch})")
    diff = "(x[both] - y[both]).mean()" if paired else "x.mean() - y.mean()"
    return code + ("\n\n# " + tr("多重比較: 組ごとの t 検定に補正(分散分析の誤差項はプールしない)", "multiple comparisons: separate t tests with a correction (the ANOVA error term is not pooled)") + "\n"
                   "out = []\n"
                   f"for f in {fixed_levels!r}:\n"
                   f"    for a, b in {cmp_pairs!r}:\n"
                   f'        x = d[(d[{fixed!r}] == f) & (d[{compared!r}] == a)].set_index("subject")["value"]\n'
                   f'        y = d[(d[{fixed!r}] == f) & (d[{compared!r}] == b)].set_index("subject")["value"]\n'
                   + ("        both = x.index.intersection(y.index)\n" if paired else "")
                   + f"        t = {t_call}\n"
                   f'        out.append([f, f"{{a}} vs. {{b}}", {diff}, t.pvalue])\n'
                   f'comparisons = pd.DataFrame(out, columns=[{fixed!r}, "comparison", "mean diff", "P"])\n'
                   + _family_adjust(method, alpha, opt.get("family_scope", "per") == "all", fixed) + "\ncomparisons")


# --------------------------------------------------------------------------- xy tables
def linear_regression(var: str, table: dict, opt: dict) -> str:
    return ("import statsmodels.api as sm\n\n"
            f"fits = {{}}\nfor name in {_col_levels(table)!r}:\n"
            f"    d = {var}[{var}[\"column\"] == name]\n"
            '    x_mean = d["x"].mean()\n'
            '    # ' + tr("X から平均を引いてあてはめる(直線は同じ。X が 0 から遠くても正確)。反復値は 1 点ずつ個別の点として扱う", "fitted on X minus its mean (the same line; accurate when X is far from 0). Each replicate is an individual point") + "\n"
            '    fit = sm.OLS(d["value"], sm.add_constant(d["x"] - x_mean)).fit()\n'
            '    intercept = fit.t_test([1.0, -x_mean])  # ' + tr("Y 切片 = X が 0 のときの Y", "Y-intercept = Y at X = 0") + "\n"
            '    fits[name] = {"fit": fit, "slope": fit.params["x"], "slope_ci": fit.conf_int(0.05).loc["x"].tolist(),\n'
            '                  "intercept": float(np.ravel(intercept.effect)[0]), "intercept_ci": np.ravel(intercept.conf_int(0.05)).tolist(), "r_squared": fit.rsquared}\n'
            '    print(name, "| slope", fits[name]["slope"], fits[name]["slope_ci"], "| intercept", fits[name]["intercept"], fits[name]["intercept_ci"], "| R squared", fit.rsquared)')


_EQUATIONS = {
    "logdose4": "def model(x, Bottom, Top, LogEC50, HillSlope):\n    return Bottom + (Top - Bottom) / (1 + 10 ** ((LogEC50 - x) * HillSlope))",
    "dose4": "def model(x, Bottom, Top, EC50, HillSlope):\n    return Bottom + (Top - Bottom) / (1 + (EC50 / x) ** HillSlope)",
    "mm": "def model(x, Vmax, Km):\n    return Vmax * x / (Km + x)",
    "decay1": "def model(x, Y0, Plateau, K):\n    return (Y0 - Plateau) * np.exp(-K * x) + Plateau",
    "assoc1": "def model(x, Y0, Plateau, K):\n    return Y0 + (Plateau - Y0) * (1 - np.exp(-K * x))",
}


def nonlinear(var: str, table: dict, opt: dict) -> str:
    key = opt.get("model", "logdose4")
    spec = xy.MODELS[key]
    fixed = {k: float(v) for k, v in (opt.get("fixed") or {}).items() if k in spec["params"] and v not in (None, "")}
    df = to_long(table)
    starts = {}
    for g in _col_levels(table):
        d = df[df["group"] == g]
        guess = spec["guess"](d["x"].to_numpy(float), d["value"].to_numpy(float))
        guess.update({k: float(v) for k, v in (opt.get("initial") or {}).items() if k in spec["params"] and v not in (None, "")})
        guess.update(fixed)
        starts[g] = {k: float(v) for k, v in guess.items()}
    start_lines = "\n".join(f"    {g!r}: {v!r}," for g, v in starts.items())
    fix = "".join(f"    params[{p!r}].set(vary=False)  # " + tr("固定", "held constant") + "\n" for p in fixed)
    return ("from lmfit import Model\n\n" + _EQUATIONS[key] + "\n\n"
            "# " + tr("初期値(データから決めた値。入力した値があればそれ)", "initial values (derived from the data, or as entered)") + "\n"
            f"start = {{\n{start_lines}\n}}\nfits = {{}}\nfor name, guess in start.items():\n"
            f"    d = {var}[{var}[\"column\"] == name]\n"
            '    m = Model(model, independent_vars=["x"])\n'
            "    params = m.make_params(**guess)\n" + fix +
            f'    fits[name] = m.fit(d["value"].to_numpy(float), params, x=d["x"].to_numpy(float), fit_kws={xy.FIT_KWS[xy._convergence(opt)]!r})  # ' + tr("重みなしの最小二乗法", "unweighted least squares") + "\n"
            "    print(name)\n    print(fits[name].fit_report(show_correl=False))\n"
            "    try:\n"
            "        print(fits[name].ci_report(sigmas=[0.95]))  # " + tr("プロファイル尤度による 95% CI", "profile-likelihood 95% CI") + "\n"
            "    except Exception as error:  # " + tr("標準誤差が求まらない(不安定な)あてはめでは CI も求まらない", "no CI when the fit gives no standard errors (unstable fit)") + "\n"
            '        print("no confidence intervals:", error)')


# --------------------------------------------------------------------------- one test per row
def _rowwise_frame(var: str, table: dict) -> tuple[str, list[str], list[str]]:
    """Source giving `d` with columns row, column, value for column and grouped tables alike."""
    cols = _col_levels(table)
    if table.get("type", "column") == "column":
        return (f"d = {var}[{cols!r}].melt(var_name=\"column\", value_name=\"value\", ignore_index=False).dropna()  # "
                + tr("index = 元の行(個体)", "index = the original row (subject)") + "\nd[\"row\"] = \"(all)\"\n", ["(all)"], cols)
    return f"d = {var}[{var}[\"column\"].isin({cols!r})].copy()\n", _row_levels(table), cols


def _decision_line(decision: str, level: float) -> str:
    from .rowwise import DECISIONS
    method = DECISIONS[decision]
    if method is None:
        return 'res["adjusted P"] = res["P"]  # ' + tr("補正なし", "no correction")
    return f'res["adjusted P"] = multipletests(res["P"], alpha={level!r}, method={method!r})[1]'


def _level(opt: dict, decision: str) -> float:
    from .rowwise import _level as lv
    return lv(opt, decision)


def special_logit(values, opt: dict):
    from scipy.special import logit as _logit
    from .rowwise import to_fraction
    return _logit(to_fraction(values, opt.get("scale", "percent")))


def multiple_t(var: str, table: dict, opt: dict) -> str:
    frame, rows, cols = _rowwise_frame(var, table)
    a, b = cols
    how = opt.get("variance", "row")
    test = opt.get("test", "unpaired")
    decision = opt.get("decision", "fdr_tsbky")
    level = _level(opt, decision)
    logit = opt.get("transform", "none") == "logit"
    div = " / 100" if opt.get("scale", "percent") == "percent" else ""
    code = frame + (f'from scipy.special import logit\n\nd["y"] = logit(d["value"]{div})  # ' + tr("割合を logit 変換", "logit transform of the proportions") + "\n"
                    if logit else ('d["y"] = np.log10(d["value"])  # ' + tr("lognormal: 常用対数(差は 10 ** で幾何平均の比)", "lognormal: log10 (10 ** difference = ratio of geometric means)") + "\n")
                    if opt.get("transform") == "log" else 'd["y"] = d["value"]\n')
    if test != "unpaired":
        key = "replicate" if table.get("type", "column") != "column" else "index"
        pair = (f'    w = d[d["row"] == r].reset_index().pivot_table(index={key!r}, columns="column", values="y", aggfunc="first")[[{a!r}, {b!r}]].dropna()\n'
                f'    x, y = w[{a!r}], w[{b!r}]  # ' + tr("同じ副列(反復番号)どうしが組", "values in the same subcolumn (replicate) are pairs") + "\n")
        sep = (f'    x = d[(d["row"] == r) & (d["column"] == {a!r})]["y"]\n'
               f'    y = d[(d["row"] == r) & (d["column"] == {b!r})]["y"]\n')
        call = {"paired": "    t = stats.ttest_rel(x, y)\n    out.append([r, (x - y).mean(), t.statistic, t.df, t.pvalue])\n",
                "ratio": "    t = stats.ttest_rel(np.log10(x), np.log10(y))\n    out.append([r, 10 ** (np.log10(x) - np.log10(y)).mean(), t.statistic, t.df, t.pvalue])\n",
                "mw": "    t = stats.mannwhitneyu(x, y, alternative='two-sided', method=mw_method(x, y))\n    out.append([r, x.median() - y.median(), t.statistic, None, t.pvalue])\n",
                "ks": "    t = stats.ks_2samp(x, y, method='auto')\n    out.append([r, x.median() - y.median(), t.statistic, None, t.pvalue])\n",
                "wilcoxon": f"    t = stats.wilcoxon(x, y, zero_method={'pratt' if opt.get('pratt') else 'wilcox'!r}, alternative='two-sided', method=sr_method(x, y))\n"
                            "    out.append([r, (x - y).median(), t.statistic, None, t.pvalue])\n"}[test]
        helper = ""
        if test in ("mw", "wilcoxon"):
            # the app's rule for exact P values, worked out here per row and written into the code
            from .column import mw_plan, sr_plan
            from .rowwise import _row_pairs, _rows_and_columns
            dfl, _ = _rows_and_columns(table)
            dfl = dfl.assign(y=special_logit(dfl["value"].to_numpy(float), opt) if logit else dfl["value"].to_numpy(float))
            plans = {}
            for u in sorted(dfl["unit"].unique()):
                lab = "(all)" if table.get("type", "column") == "column" else str(dfl.loc[dfl["unit"] == u, "row_label"].iloc[0] or f"row {int(u) + 1}")
                if test == "mw":
                    x = dfl.loc[(dfl["unit"] == u) & (dfl["group"] == a), "y"].to_numpy(float)
                    y = dfl.loc[(dfl["unit"] == u) & (dfl["group"] == b), "y"].to_numpy(float)
                    plan = mw_plan(x, y, opt.get("p_method", "auto"))[0] if len(x) and len(y) else "asymptotic"
                else:
                    x, y = _row_pairs(dfl, u, a, b)
                    plan = sr_plan(x, y, bool(opt.get("pratt")), opt.get("p_method", "auto"))[0] if len(x) else "asymptotic"
                plans[lab] = plan
            fn = "mw_method" if test == "mw" else "sr_method"
            helper = (f"PLAN = {plans!r}  # " + tr("行ごとの P 値の計算法(正確な P、同順位があれば全並べ替え)", "how each row's P value is computed (exact P; with ties by enumerating every arrangement)") + "\n"
                      f"def {fn}(r):\n    return stats.PermutationMethod(n_resamples=np.inf) if PLAN[r] == 'perm' else PLAN[r]\n\n")
            call = call.replace("mw_method(x, y)", "mw_method(r)").replace("sr_method(x, y)", "sr_method(r)")
        eff = {"paired": "mean difference", "ratio": "geometric mean of ratios", "mw": "difference between medians", "ks": "difference between medians", "wilcoxon": "median of differences"}[test]
        stat = {"paired": "t", "ratio": "t", "mw": "U", "ks": "D", "wilcoxon": "W"}[test]
        code += (helper + "out = []\n" + f"for r in {rows!r}:\n" + (pair if test in ("paired", "ratio", "wilcoxon") else sep) + call
                 + f'res = pd.DataFrame(out, columns=["row", {eff!r}, {stat!r}, "df", "P"])\n')
        return code + _decision_line(decision, level) + "\nres"
    if how == "pooled":
        cells = [f"{r} | {c}" for r in rows for c in cols]
        pos = _pair_positions(cells, [(f"{r} | {a}", f"{r} | {b}") for r in rows])
        code += (f'd["cell"] = pd.Categorical(d["row"].astype(str) + " | " + d["column"].astype(str), categories={cells!r})\n'
                 'model = smf.ols("y ~ C(cell)", d).fit()  # ' + tr("すべての行でプールした SD", "one SD pooled over all rows") + "\n"
                 f'frame = model.t_test_pairwise("C(cell)").result_frame.iloc[{[p for p, _ in pos]!r}]\n'
                 f'res = pd.DataFrame({{"row": {rows!r}, "difference": -frame["coef"].to_numpy(), "t": -frame["t"].to_numpy(), "P": frame["P>|t|"].to_numpy()}})\n')
    else:
        code += ("out = []\n"
                 f"for r in {rows!r}:\n"
                 f'    x = d[(d["row"] == r) & (d["column"] == {a!r})]["y"]\n'
                 f'    y = d[(d["row"] == r) & (d["column"] == {b!r})]["y"]\n'
                 f"    t = stats.ttest_ind(x, y, equal_var={how != 'welch'})\n"
                 "    out.append([r, x.mean() - y.mean(), t.statistic, t.df, t.pvalue])\n"
                 'res = pd.DataFrame(out, columns=["row", "difference", "t", "df", "P"])\n')
    return code + _decision_line(decision, level) + "\nres"


def beta_regression(var: str, table: dict, opt: dict) -> str:
    frame, rows, cols = _rowwise_frame(var, table)
    control = opt.get("control") if opt.get("control") in cols else cols[0]
    order = [control] + [c for c in cols if c != control]
    decision = opt.get("decision", "holm-sidak")
    level = _level(opt, decision)
    div = " / 100" if opt.get("scale", "percent") == "percent" else ""
    return (frame + "from statsmodels.othermod.betareg import BetaModel\n\n"
            f'd["y"] = d["value"]{div}  # ' + tr("割合 (0〜1)", "proportions (0-1)") + "\n"
            f'd["group"] = pd.Categorical(d["column"], categories={order!r})  # ' + tr("先頭が対照", "the first level is the control") + "\n"
            "out, overall = [], {}\n"
            f"for r in {rows!r}:\n"
            '    fit = BetaModel.from_formula("y ~ C(group)", d[d["row"] == r]).fit(disp=0)\n'
            + ('    overall[r] = fit.wald_test_terms(scalar=True).table.loc["C(group)"]  # ' + tr("群の効果全体の検定(Wald)", "overall test of the group effect (Wald)") + "\n" if len(order) > 2 else "")
            +
            f"    for g in {order[1:]!r}:\n"
            '        name = f"C(group)[T.{g}]"\n'
            f'        out.append([r, f"{{g}} vs. {control}", fit.params[name], fit.bse[name], np.exp(fit.params[name]), fit.pvalues[name]])\n'
            'res = pd.DataFrame(out, columns=["row", "comparison", "coefficient (logit)", "SE", "odds ratio", "P"])\n'
            + _decision_line(decision, level) + "\nres")


# ------------------------------------------------------------------------------ contingency, parts of whole, survival
def _counts_code(var: str, table: dict) -> str:
    """Source that puts the counts of the table in `counts` (a DataFrame: rows x data sets)."""
    if table.get("type") in ("contingency", "parts"):
        return f"counts = {var}"
    from .contingency import count_frame
    m, rows, cols = count_frame(table)
    return f"counts = pd.DataFrame({m.tolist()!r}, index={rows!r}, columns={cols!r})"


def contingency(var: str, table: dict, opt: dict) -> str:
    from .contingency import contingency as app
    res = app(table, opt)  # the same choices (e.g. a test the table does not allow) as the app made
    test_row = res["sections"][0]["rows"][0][1]
    one = opt.get("sided") == "one"
    conf = _conf(opt)
    lines = ["from scipy.stats.contingency import odds_ratio",
             "from statsmodels.stats.contingency_tables import Table, Table2x2",
             "from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint", "",
             _counts_code(var, table), "m = counts.to_numpy(int)"]
    if "Fisher" in test_row and ("×" in test_row or " table)" in test_row):  # R x C table: R's fisher.test
        from . import rbridge
        lines += ["# " + tr("2×2 より大きい表の Fisher の正確検定(R の fisher.test)", "Fisher's exact test for a table larger than 2x2 (fisher.test in R)"),
                  "import json, pathlib, subprocess, tempfile", "",
                  "rr, cc = np.indices(m.shape)",
                  'r_data = pd.DataFrame({"r": rr.T.ravel() + 1, "c": cc.T.ravel() + 1, "n": m.T.ravel()})',
                  'r_code = r"""\n' + rbridge.FISHER_RXC + '"""',
                  "with tempfile.TemporaryDirectory() as tmp:",
                  '    r_data.to_csv(pathlib.Path(tmp, "data.csv"), index=False)',
                  '    pathlib.Path(tmp, "analysis.R").write_text(r_code, encoding="utf-8")',
                  '    subprocess.run(["Rscript", "--vanilla", "analysis.R"], cwd=tmp, check=True)',
                  '    p_value = json.loads(pathlib.Path(tmp, "out.json").read_text(encoding="utf-8"))["p"]']
    elif "Fisher" in test_row:
        if one:
            lines += ['alt = "greater" if m[0, 0] * m[1, 1] >= m[0, 1] * m[1, 0] else "less"  # ' + tr("データが動いた向きの片側", "one-sided, in the direction the data went"),
                      "p_value = stats.fisher_exact(m, alternative=alt).pvalue"]
        else:
            lines += ["p_value = stats.fisher_exact(m).pvalue  # " + tr("両側", "two-sided")]
    elif "linear-by-linear" in test_row:
        lines += ["mm = m if m.shape[1] == 2 else m.T",
                  "trend = Table(mm, shift_zeros=False).test_ordinal_association(row_scores=np.arange(1, mm.shape[0] + 1, dtype=float), col_scores=np.array([0.0, 1.0]))",
                  f"p_value = trend.pvalue{' / 2' if one else ''}",
                  'print("chi-square for trend =", trend.zscore ** 2)',
                  "independence = stats.chi2_contingency(m, correction=False)  # " + tr("通常の χ² 検定(独立性)も", "the ordinary chi-square test of independence as well"),
                  'print("chi-square (independence) =", independence.statistic, " df =", independence.dof, " P =", independence.pvalue)']
    else:
        yates = "Yates" in test_row
        lines += [f"chi2 = stats.chi2_contingency(m, correction={yates})",
                  f"p_value = chi2.pvalue{' / 2' if one else ''}",
                  'print("chi-square =", chi2.statistic, " df =", chi2.dof)']
    lines.append('print("P =", p_value)')
    eff = set(opt.get("effects") or [])
    if eff and res["sections"][1:] and any(s["title"] in (tr("効果の大きさ", "Effect size"),) for s in res["sections"]):
        alpha = round(1 - conf, 10)
        lines += ["", "a, b, c, d = m.ravel()  # " + tr("1 行目 = a b、2 行目 = c d", "row 1 = a b, row 2 = c d")]
        if "diff" in eff:
            lines += [f'lo, hi = confint_proportions_2indep(a, a + b, c, c + d, method="newcomb", compare="diff", alpha={alpha})',
                      'print("difference between proportions =", a / (a + b) - c / (c + d), (lo, hi))']
        if "rr" in eff:
            sm = "score" if opt.get("rr_ci", "koopman") == "koopman" else "log"
            if sm == "log" and 0 in table_zero(table):
                lines.append("a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5  # " + tr("0 のセルがあるため 0.5 を足す", "a cell is zero: add 0.5"))
            lines += [f'lo, hi = confint_proportions_2indep(a, a + b, c, c + d, method="{sm}", compare="ratio", alpha={alpha}, correction=False)',
                      'print("relative risk =", (a / (a + b)) / (c / (c + d)), (lo, hi))', "a, b, c, d = m.ravel()"]
        if "or" in eff:
            if opt.get("or_ci", "woolf") == "exact":
                lines += ['res = odds_ratio(m, kind="conditional")', f'print("odds ratio =", res.statistic, res.confidence_interval(confidence_level={conf}))']
            else:
                lines += ["t22 = Table2x2(m + 0.5 if (m == 0).any() else m)", f'print("odds ratio =", t22.oddsratio, t22.oddsratio_confint(alpha={alpha}))']
        if "diag" in eff:
            pm = {"wilson": "wilson", "jeffreys": "jeffreys"}.get(opt.get("prop_ci", "wilson"), "beta")
            lines += [f'for name, k, n in [("sensitivity", a, a + b), ("specificity", d, c + d), ("PPV", a, a + c), ("NPV", d, b + d)]:',
                      f'    print(name, k / n, proportion_confint(k, n, alpha={alpha}, method="{pm}"))']
    return "\n".join(lines)


def table_zero(table: dict):
    from .contingency import count_frame
    return set(np.asarray(count_frame(table)[0]).ravel().tolist())


def fraction_of_total(var: str, table: dict, opt: dict) -> str:
    by = opt.get("divide", "column")
    scale = 100 if opt.get("display", "fraction") == "percent" else 1
    pm = {"wilson": "wilson", "jeffreys": "jeffreys"}.get(opt.get("prop_ci", "wilson"), "beta")
    total = {"column": "counts.sum(axis=0)", "row": "counts.sum(axis=1)", "grand": "counts.to_numpy().sum()"}[by]
    axis = {"column": "axis=1", "row": "axis=0", "grand": ""}[by]
    lines = ["from statsmodels.stats.proportion import proportion_confint", "", _counts_code(var, table),
             "counts = counts.loc[:, (counts != 0).any()]",
             f"total = {total}",
             f"fraction = counts.div(total{', ' + axis if axis else ''}) * {scale}" if by != "grand" else f"fraction = counts / total * {scale}",
             "fraction"]
    if opt.get("ci", True):
        lines += ["", f"tot = np.broadcast_to(np.asarray({'total.to_numpy()[None, :]' if by == 'column' else 'total.to_numpy()[:, None]' if by == 'row' else 'total'}), counts.shape)",
                  f"lo, hi = proportion_confint(counts.to_numpy(int), tot.astype(int), alpha={round(1 - _conf(opt), 10)}, method={pm!r})",
                  f"ci_lower = pd.DataFrame(lo * {scale}, index=counts.index, columns=counts.columns)",
                  f"ci_upper = pd.DataFrame(hi * {scale}, index=counts.index, columns=counts.columns)"]
    return "\n".join(lines)


def goodness_of_fit(var: str, table: dict, opt: dict) -> str:
    from .contingency import counts as app_counts
    m, rows, cols = app_counts(table)
    col = int(opt.get("column", 0) or 0)
    exp = [float(x) for x in (opt.get("expected") or [])][: len(rows)]
    lines = [_counts_code(var, table), f"observed = counts[{cols[col]!r}].dropna().astype(int).to_numpy()",
             f"expected = np.array({exp!r})"]
    if opt.get("expected_as") == "percent":
        lines.append("expected = expected / 100 * observed.sum()  # " + tr("百分率から数へ", "percentages to numbers"))
    if len(rows) == 2 and opt.get("test", "binomial") == "binomial":
        lines += ["p0 = expected[0] / observed.sum()",
                  "p_value = stats.binomtest(observed[0], observed.sum(), p0).pvalue  # " + tr("両側", "two-tailed"),
                  'alt = "less" if observed[0] < expected[0] else "greater"',
                  'print("P (two-tailed) =", p_value, " P (one-tailed) =", stats.binomtest(observed[0], observed.sum(), p0, alternative=alt).pvalue)']
    else:
        lines += ["res = stats.chisquare(observed, expected)", "p_value = res.pvalue", 'print("chi-square =", res.statistic, " df =", len(observed) - 1, " P =", p_value)']
    return "\n".join(lines)


def survival(var: str, table: dict, opt: dict) -> str:
    ev, ce = opt.get("event_code", 1), opt.get("censor_code", 0)
    conf = _conf(opt)
    names = [g for g in map(str, table.get("groups", []))]
    lines = ["from sksurv.nonparametric import kaplan_meier_estimator",
             "from statsmodels.duration.survfunc import SurvfuncRight, survdiff",
             "from statsmodels.duration.hazard_regression import PHReg", "",
             "# " + tr(f"X > 0 で、コードが {ev}(死亡/イベント)か {ce}(打ち切り)の行だけを使う", f"only rows with X > 0 and code {ev} (death/event) or {ce} (censored)"),
             f"d = {var}[({var}['time'] > 0) & {var}['code'].isin([{ev!r}, {ce!r}])].copy()",
             f"d['event'] = d['code'] == {ev!r}",
             "groups = list(dict.fromkeys(d['column']))", "",
             "for g in groups:",
             "    s = d[d['column'] == g]",
             f"    time, surv, ci = kaplan_meier_estimator(s['event'].to_numpy(), s['time'].to_numpy(float), conf_type='log-log', conf_level={conf})",
             "    sf = SurvfuncRight(s['time'].to_numpy(float), s['event'].to_numpy(float))",
             "    median = sf.quantile(0.5)",
             "    flat = np.flatnonzero(np.isclose(sf.surv_prob, 0.5, rtol=0, atol=1e-12))  # " + tr("ちょうど 50% で水平なら、その区間の両端の平均(Machin)", "flat at exactly 50%: the average of the ends of that interval (Machin)"),
             "    if flat.size and flat[0] + 1 < len(sf.surv_times):",
             "        median = (sf.surv_times[flat[0]] + sf.surv_times[flat[0] + 1]) / 2",
             "    elif flat.size:  # " + tr("50% のまま追跡が終わる: 50% に達した時刻(R の survfit と同じ。本当の中央値はこれ以上)", "still at 50% at the end of follow-up: the time it reached 50% (as R survfit; the true median may be later)"),
             "        median = sf.surv_times[flat[0]]",
             "    print(g, 'median survival =', median)",
             "    print(pd.DataFrame({'time': time, 'survival': surv, 'lower': ci[0], 'upper': ci[1]}))"]
    tests = opt.get("tests") or ["logrank", "gehan"]
    lines += ["", "if len(groups) >= 2:",
              "    code = d['column'].map({g: i for i, g in enumerate(groups)}).to_numpy()"]
    if "logrank" in tests:
        lines += ["    chi2, p_logrank = survdiff(d['time'].to_numpy(float), d['event'].to_numpy(float), code)",
                  "    print('log-rank (Mantel-Cox): chi-square =', chi2, ' P =', p_logrank)"]
    if "gehan" in tests:
        lines += ["    chi2, p_gehan = survdiff(d['time'].to_numpy(float), d['event'].to_numpy(float), code, weight_type='gb')",
                  "    print('Gehan-Breslow-Wilcoxon: chi-square =', chi2, ' P =', p_gehan)"]
    if opt.get("compare", "none") != "none" and len(names) > 2:
        from . import mc
        method = opt.get("method") or "holm-sidak"
        sm = mc.CORRECTIONS[method][0]
        control = opt.get("control") if opt.get("control") in names else None
        pick = "pairs = list(itertools.combinations(groups, 2))" if opt.get("compare") == "all" else f"control = {control!r} if {control!r} in groups else groups[0]\npairs = [(g, control) for g in groups if g != control]"
        lines += ["", "# " + tr("組ごとの log-rank 検定と多重比較の補正", "pairwise log-rank tests with a correction for multiple comparisons"),
                  "import itertools", *pick.split("\n"), "rows = []", "for a, b in pairs:",
                  "    s = d[d['column'].isin([a, b])]",
                  "    chi2, p = survdiff(s['time'].to_numpy(float), s['event'].to_numpy(float), (s['column'] == b).to_numpy().astype(int))",
                  "    rows.append([f'{a} vs. {b}', chi2, p])",
                  "pairwise = pd.DataFrame(rows, columns=['comparison', 'chi2', 'P'])",
                  (f"pairwise['adjusted P'] = multipletests(pairwise['P'], alpha={float(opt.get('alpha') or 0.05)!r}, method={sm!r})[1]" if sm else "pairwise['adjusted P'] = pairwise['P']  # " + tr("補正なし", "no correction")),
                  "print(pairwise)"]
    lines += ["", "for g in groups:",
              "    s = d[d['column'] == g]",
              "    sf = SurvfuncRight(s['time'].to_numpy(float), s['event'].to_numpy(float))",
              f"    lower, upper = sf.quantile_ci(0.5, alpha={round(1 - conf, 10)}, method='cloglog')",
              "    if sf.surv_prob[-1] <= 0 and upper >= sf.surv_times[-1]:  # " + tr("生存率が 0 の時点では曲線の信頼帯を計算できないので、上限は未定義(R の survfit と同じ)", "where survival is 0 the band of the curve cannot be computed: no upper limit (as R survfit)"),
              "        upper = np.inf",
              f"    print(g, '{conf * 100:g}% CI of the median (Brookmeyer-Crowley, cloglog):', lower, upper)"]
    lines += ["if len(groups) == 2:",
              "    fit = PHReg(d['time'].to_numpy(float), (code == 1).astype(float)[:, None], status=d['event'].to_numpy(float), ties='breslow').fit()",
              f"    hr = np.exp(-fit.params[0]); ci = np.exp(-fit.conf_int(alpha={round(1 - conf, 10)})[0])[::-1]",
              "    print(f'hazard ratio {groups[0]} / {groups[1]} =', hr, ci)"]
    return "\n".join(lines)


# ------------------------------------------------------------------------------ more column analyses
def _cols_code(var: str, table: dict) -> str:
    """`data`: {data set: values} in table order, for column-like tables."""
    if table.get("type") in ("column", "multiple"):
        return f"data = {{c: {var}[c].dropna().to_numpy(float) for c in {var}.columns}}"
    return f"data = {{c: g['value'].to_numpy(float) for c, g in {var}.groupby('column', sort=False)}}"


def one_sample(var: str, table: dict, opt: dict) -> str:
    mu = float(opt.get("mu", 0) or 0)
    lines = [_cols_code(var, table), "rows = []", "for c, v in data.items():"]
    if opt.get("test", "t") == "lognormal":
        mu = mu if mu > 0 else 1.0
        lines += [f"    r = stats.ttest_1samp(np.log10(v), np.log10({mu!r}))  # " + tr("lognormal: 対数で検定", "lognormal: test on the logarithms"),
                  f"    ci = r.confidence_interval({_conf(opt)})",
                  f"    p = r.pvalue{' / 2' if opt.get('tails') == 'one' else ''}",
                  f"    rows.append([c, 10 ** np.log10(v).mean(), r.statistic, r.df, p, 10 ** np.log10(v).mean() / {mu!r}, 10 ** ci.low / {mu!r}, 10 ** ci.high / {mu!r}])",
                  'result = pd.DataFrame(rows, columns=["data set", "geometric mean", "t", "df", "P", "ratio", "CI of ratio, lower", "upper"])']
    elif opt.get("test", "t") == "t":
        lines += [f"    r = stats.ttest_1samp(v, {mu!r})", f"    ci = r.confidence_interval({_conf(opt)})",
                  f"    p = r.pvalue{' / 2' if opt.get('tails') == 'one' else ''}",
                  f"    rows.append([c, v.mean(), r.statistic, r.df, p, ci.low - {mu!r}, ci.high - {mu!r}])",
                  'result = pd.DataFrame(rows, columns=["data set", "mean", "t", "df", "P", "CI of discrepancy, lower", "upper"])']
    else:
        zero = "pratt" if opt.get("pratt") else "wilcox"
        pratt = bool(opt.get("pratt"))
        if opt.get("p_method", "auto") == "scipy":
            lines.append("    method = 'auto'  # " + tr("scipy の既定", "scipy's default"))
        else:
            lines += [f"    d = v - {mu!r}", "    nz = d[d != 0]",
                      "    # " + tr("200 未満なら正確法(同順位や 0 があれば、全並べ替え)", "exact below 200 values (with ties or zeros, by enumerating every arrangement)"),
                      f"    n_ranked = {'len(d)' if pratt else 'len(nz)'}",
                      f"    plain = len(np.unique(np.abs(nz))) == len(nz){' and len(nz) == len(d)' if pratt else ''}",
                      f"    method = 'exact' if n_ranked < 200 and plain else (stats.PermutationMethod(n_resamples=np.inf) if n_ranked < 200 and len(nz) <= {21} else 'asymptotic')"]
        call = f"stats.wilcoxon(v - {mu!r}, zero_method={zero!r}, method=method, correction=(method == 'asymptotic'), alternative=%s)"
        lines += ["    # " + tr("片側: データが動いた向きの片側検定(両側の半分とは限らない)", "one-tailed: the one-sided test in the direction the data went (not always half the two-tailed P)"),
                  f"    p = min({call % 'alt'}.pvalue for alt in ('less', 'greater'))"] if opt.get("tails") == "one" else [
                  f"    p = {call % repr('two-sided')}.pvalue",
                  ]
        lines += ["    rows.append([c, np.median(v), p])", 'result = pd.DataFrame(rows, columns=["data set", "median", "P"])']
    return "\n".join(lines + ["result"])


def frequency(var: str, table: dict, opt: dict) -> str:
    from .colmore import frequency as app
    res = app(table, opt)
    centers = [r[0] for r in res["sections"][0]["rows"]]
    w = centers[1] - centers[0] if len(centers) > 1 else None
    edges = [c - (w or 1) / 2 for c in centers] + [centers[-1] + (w or 1) / 2]
    cum = opt.get("create") == "cumulative"
    tab = opt.get("tabulate", "count")
    lines = [_cols_code(var, table), "# " + tr("ビンの境界(アプリが選んだもの)", "bin edges (as chosen by the app)"), f"edges = np.array({edges!r})", "table = {}", "for c, v in data.items():",
             "    counts, _ = np.histogram(v, bins=edges)", f"    y = {'np.cumsum(counts)' if cum else 'counts'}"]
    if tab != "count":
        lines.append(f"    y = y / len(v){' * 100' if tab == 'percent' else ''}")
    lines += ["    table[c] = y", "freq = pd.DataFrame(table, index=(edges[:-1] + edges[1:]) / 2)", "freq.index.name = 'bin center'", "freq"]
    return "\n".join(lines)


def roc(var: str, table: dict, opt: dict) -> str:
    from .tables import group_arrays
    names = list(group_arrays(table))
    c, p = opt.get("control") or names[0], opt.get("patient") or names[1]
    lines = ["from sklearn.metrics import roc_auc_score, roc_curve", _cols_code(var, table), f"x0, x1 = data[{c!r}], data[{p!r}]  # " + tr("対照、患者", "controls, patients"),
             "y, s = np.r_[np.zeros(len(x0)), np.ones(len(x1))], np.r_[x0, x1]", "sign = 1 if roc_auc_score(y, s) >= 0.5 else -1  # " + tr("小さいほど異常なら向きを逆に", "lower = abnormal: flip"),
             "area = roc_auc_score(y, sign * s)", "fpr, tpr, thresholds = roc_curve(y, sign * s, drop_intermediate=False)",
             "p_value = stats.mannwhitneyu(x1, x0, method='asymptotic', use_continuity=False).pvalue  # " + tr("面積 = 0.5 の検定", "test of area = 0.5"),
             "def auc_of(a, b):", "    return roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], sign * np.r_[a, b])",
             f"boot = stats.bootstrap((x0, x1), auc_of, n_resamples={int(opt.get('n_boot', 10000))}, confidence_level={_conf(opt)}, method='BCa', random_state=np.random.default_rng(20261206), vectorized=False)",
             "print('area =', area, ' CI =', boot.confidence_interval, ' P =', p_value)"]
    return "\n".join(lines)


def bland_altman(var: str, table: dict, opt: dict) -> str:
    from .tables import group_arrays
    names = list(group_arrays(table))
    a, b = opt.get("a") or names[0], opt.get("b") or names[1]
    calc = opt.get("calc", "diff_ab")
    x, y = ("A", "B") if calc.endswith("_ab") else ("B", "A")
    expr = {"diff": f"{x} - {y}", "ratio": f"{x} / {y}", "pct": f"100 * ({x} - {y}) / average"}[calc.split("_")[0]]
    lines = [f"pairs = {var}[[{a!r}, {b!r}]].dropna()" if table.get("type") in ("column", "multiple") else
             f"pairs = {var}.pivot_table(index='row', columns='column', values='value', aggfunc='first')[[{a!r}, {b!r}]].dropna()",
             f"A, B = pairs[{a!r}].to_numpy(float), pairs[{b!r}].to_numpy(float)", "average = (A + B) / 2", f"d = {expr}",
             "bias, sd = d.mean(), d.std(ddof=1)", "print('bias =', bias, ' SD of bias =', sd, ' 95% limits of agreement =', bias - 1.96 * sd, bias + 1.96 * sd)"]
    return "\n".join(lines)


def outliers(var: str, table: dict, opt: dict) -> str:
    alpha = float(opt.get("alpha", 0.05))
    it = opt.get("method") == "iterative"
    lines = ["import scikit_posthocs as sp", _cols_code(var, table), "cleaned, found = {}, {}", "for c, v in data.items():", "    out = []"]
    if it:
        lines += ["    while len(v) >= 3:", f"        kept = sp.outliers_grubbs(v, alpha={alpha!r})", "        if len(kept) == len(v):", "            break",
                  "        out += list(np.setdiff1d(v, kept)) or [v[np.argmax(np.abs(v - v.mean()))]]", "        v = kept"]
    else:
        lines += [f"    kept = sp.outliers_grubbs(v, alpha={alpha!r})", "    if len(kept) < len(v):", "        out = [v[np.argmax(np.abs(v - v.mean()))]]", "    v = kept"]
    lines += ["    cleaned[c], found[c] = v, out", "print('outliers:', found)"]
    return "\n".join(lines)


def p_values(var: str, table: dict, opt: dict) -> str:
    from .tables import to_long
    have = to_long(table)
    names = [str(g) for g in table.get("groups", []) if (have["group"] == str(g)).any()]
    col = opt.get("column") if opt.get("column") in names else names[0]  # as the app: the first column with data
    fdr = opt.get("approach", "fdr") == "fdr"
    key = opt.get("fdr", "fdr_tsbky") if fdr else opt.get("sig", "holm-sidak")
    level = float(opt.get("q", 1)) / 100 if fdr else float(opt.get("alpha", 0.05))
    src = f"{var}[{col!r}].dropna().to_numpy(float)" if table.get("type") in ("column", "multiple") else f"{var}.loc[{var}['column'] == {col!r}, 'value'].to_numpy(float)"
    return "\n".join([f"p = {src}", f"reject, adjusted, _, _ = multipletests(p, alpha={level!r}, method={mc.CORRECTIONS[key][0]!r})",
                      f"result = pd.DataFrame({{'P': p, {mc.p_header(key)!r}: adjusted, 'discovery / significant': adjusted < {level!r}}})", "result"])


def correlation(var: str, table: dict, opt: dict) -> str:
    from .correlation import _EXACT_SPEARMAN, wide
    w = wide(table)
    cols = list(w.columns)
    which = "control" if table.get("type") == "xy" else opt.get("pairs", "matrix")
    method = opt.get("method", "pearson")
    lines = []
    if table.get("type") == "xy":
        lines.append(f"w = {var}.groupby(['x', 'column'])['value'].mean().unstack().reset_index().rename(columns={{'x': 'X'}})" if int(table.get("nrep", 1) or 1) > 1 else
                     f"w = {var}.pivot_table(index='x', columns='column', values='value', aggfunc='first').reset_index().rename(columns={{'x': 'X'}})")
        control = "X"
    else:
        lines.append(f"w = {var}")
        control = opt.get("control") if opt.get("control") in cols else cols[0]
        if opt.get("complete_rows"):
            lines.append("w = w.dropna()  # " + tr("欠損のある行を除く(すべての係数が同じ行)", "drop rows with a missing value (every coefficient uses the same rows)"))
    if which == "matrix":
        lines += [f"r = w.corr(method={method!r})  # " + tr("各組で両方に値のある行(pairwise)", "pairwise complete rows"),
                  "p = pd.DataFrame(index=w.columns, columns=w.columns, dtype=float)", "for a in w.columns:", "    for b in w.columns:", "        if a != b:",
                  "            ok = w[[a, b]].dropna()",
                  f"            p.loc[a, b] = stats.{'pearsonr' if method == 'pearson' else 'spearmanr'}(ok[a], ok[b]).pvalue", "r"]
        return "\n".join(lines)
    pairs = [(opt.get("a") if opt.get("a") in cols else cols[0], opt.get("b") if opt.get("b") in cols else cols[1])] if which == "two" else [(control, c) for c in cols if c != control]
    one = opt.get("tails") == "one"
    lines += ["results = {}", f"for a, b in {pairs!r}:", "    ok = w[[a, b]].dropna()"]
    if method == "pearson":
        lines += ["    r = stats.pearsonr(ok[a], ok[b])"]
        if one:
            lines += ["    r = stats.pearsonr(ok[a], ok[b], alternative='greater' if r.statistic > 0 else 'less')"]
        lines += [f"    ci = r.confidence_interval(confidence_level={_conf(opt)})", "    results[(a, b)] = (r.statistic, ci.low, ci.high, r.pvalue)"]
    else:
        lines += ["    rho = stats.spearmanr(ok[a], ok[b])", f"    alt = {'(\"greater\" if rho.statistic > 0 else \"less\")' if one else repr('two-sided')}",
                  f"    if len(ok) <= {_EXACT_SPEARMAN}:  # " + tr("全並べ替えによる正確な P", "exact P over every ordering"),
                  "        yb = ok[b].to_numpy()",
                  "        p = stats.permutation_test((ok[a].to_numpy(),), lambda x: stats.spearmanr(x, yb).statistic, permutation_type='pairings', alternative=alt, n_resamples=np.inf).pvalue",
                  "    else:", "        p = stats.spearmanr(ok[a], ok[b], alternative=alt).pvalue", "    results[(a, b)] = (rho.statistic, p)"]
    lines.append("results")
    return "\n".join(lines)


def _mv_design_code(var: str, table: dict, opt: dict, y: str, raw_xs: list[str], cat: dict) -> list[str]:
    """Code that selects the complete rows and dummy-codes the categorical predictors (first level = reference)."""
    orig_y = next((v for v, how in (opt.get("transforms") or {}).items() if y == f"{how}({v})"), y)
    lines = [f"d = {var}[{[orig_y, *raw_xs]!r}].dropna().copy()"]
    for v, how in (opt.get("transforms") or {}).items():  # variable transforms
        if how in ("log10", "ln") and (v == orig_y or v in raw_xs):
            lines.append(f"d[{f'{how}({v})'!r}] = np.{'log10' if how == 'log10' else 'log'}(d[{v!r}])")
    for x, levels in cat.items():
        lines.append(f"# {x}: " + tr(f"カテゴリ変数。参照水準 = {levels[0]!r}(表で最初の水準)", f"categorical; reference level = {levels[0]!r} (first level in the table)"))
        for lv in levels[1:]:
            lines.append(f"d[{f'{x}[{lv}]'!r}] = (d[{x!r}].map(lambda v: v if isinstance(v, str) else f'{{v:g}}') == {lv!r}).astype(float)")
    return lines


def _ref_first(cat: dict, sub, rule: str) -> dict:
    """Put each categorical variable's reference level first (the rule as in the app)."""
    from .correlation import expand_categorical
    if not cat:
        return cat
    _d, _x, ref = expand_categorical(sub[list(cat)], list(cat), rule)
    return {x: [ref[x]] + [lv for lv in lvs if lv != ref[x]] for x, lvs in cat.items()}


def _mv_parts(table: dict, opt: dict, y_key="y"):
    from .correlation import _design, mv_frame
    d, y, xs = _design(table, opt) if y_key == "y" else (None, None, None)
    w = mv_frame(table, opt.get("categorical") or ())
    cols = list(w.columns)
    yy = next((v for v, how in (opt.get("transforms") or {}).items() if y == f"{how}({v})"), y) if y is not None else None  # the untransformed name
    raw = [c for c in (opt.get("x") or [c for c in cols if c != yy]) if c in cols and c != yy]
    cat = {}
    for x in raw:
        if isinstance(w[x].dtype, pd.CategoricalDtype):
            sub = w[[yy, *raw]].dropna() if yy else w[raw].dropna()
            cat[x] = [lv for lv in w[x].cat.categories if (sub[x] == lv).any()]
    sub = w[[yy, *raw]].dropna() if yy else w[raw].dropna()
    return d, y, xs, raw, _ref_first(cat, sub, opt.get("ref_rule", "first"))


def multiple_regression(var: str, table: dict, opt: dict) -> str:
    d, y, xs, raw, cat = _mv_parts(table, opt)
    intercept = opt.get("intercept", True) is not False
    xcode = (lambda frame: f"sm.add_constant({frame}[{xs!r}], has_constant='add')" if intercept else f"{frame}[{xs!r}]")
    lines = ["import statsmodels.api as sm", *_mv_design_code(var, table, opt, y, raw, cat),
             f"X = {xcode('d')}", f"fit = sm.OLS(d[{y!r}], X).fit(method='qr')", f"print(fit.summary(alpha={round(1 - _conf(opt), 10)}))"]
    from .correlation import mv_frame
    w = mv_frame(table, opt.get("categorical") or ())
    if y in w.columns and not opt.get("transforms") and len(w[w[y].isna()][raw].dropna()):
        design = _mv_design_code(var, table, opt, y, raw, cat)
        design[0] = f"new = {var}[{var}[{y!r}].isna()][{raw!r}].dropna().copy()"
        lines += ["", "# " + tr("内挿: Y が空の行の予測値と信頼区間", "interpolation: predicted Y with CI for rows with no Y"),
                  *[ln.replace("d[", "new[") for ln in design[:1]] , *[ln.replace("d[", "new[") for ln in design[1:]],
                  f"print(fit.get_prediction({xcode('new')}).summary_frame(alpha={round(1 - _conf(opt), 10)}))"]
    return "\n".join(lines)


def logistic_regression(var: str, table: dict, opt: dict) -> str:
    d, y, xs, raw, cat = _mv_parts(table, opt)
    return "\n".join(["import statsmodels.api as sm", *_mv_design_code(var, table, opt, y, raw, cat), f"X = sm.add_constant(d[{xs!r}], has_constant='add')",
                      f"fit = sm.Logit(d[{y!r}].to_numpy(float), X).fit(disp=0, maxiter=200)", f"print(fit.summary(alpha={round(1 - _conf(opt), 10)}))",
                      "print('odds ratios:', np.exp(fit.params).to_dict())", "print('likelihood ratio test: G2 =', fit.llr, ' P =', fit.llr_pvalue)"])


def cox_regression(var: str, table: dict, opt: dict) -> str:
    from .correlation import mv_frame
    w = mv_frame(table, opt.get("categorical") or ())
    cols = list(w.columns)
    tcol = opt.get("time") if opt.get("time") in cols else cols[0]
    ecol = opt.get("event") if opt.get("event") in cols and opt.get("event") != tcol else next(c for c in cols if c != tcol)
    xs = [c for c in (opt.get("x") or [c for c in cols if c not in (tcol, ecol)]) if c in cols and c not in (tcol, ecol)]
    ev, cen = float(opt.get("event_code", 1) or 1), float(opt.get("censor_code", 0) or 0)
    other = opt.get("other", "missing")
    ties = opt.get("ties", "efron")
    keep = {"missing": f"d = d[d[{ecol!r}].isin([{ev!r}, {cen!r}])]  # " + tr("イベントでも打ち切りでもない値の行は欠損として除く", "rows with any other code are treated as missing"),
            "censored": "# " + tr("イベント以外の値はすべて打ち切り", "every code other than the event code counts as censored"),
            "event": f"# " + tr("打ち切り以外の値はすべてイベント", "every code other than the censored code counts as an event")}[other]
    status = (f"(d[{ecol!r}] != {cen!r})" if other == "event" else f"(d[{ecol!r}] == {ev!r})")
    sub = w[[tcol, ecol, *xs]].dropna()
    cat = _ref_first({x: [lv for lv in w[x].cat.categories if (sub[x] == lv).any()] for x in xs if isinstance(w[x].dtype, pd.CategoricalDtype)}, sub, opt.get("ref_rule", "first"))
    design = _mv_design_code(var, table, opt, tcol, [ecol, *xs], cat)
    xs = [n for x in xs for n in ([f"{x}[{lv}]" for lv in cat[x][1:]] if x in cat else [x])]
    return "\n".join(["from statsmodels.duration.hazard_regression import PHReg", "from sksurv.metrics import concordance_index_censored", "",
                      *design, keep,
                      f"status = {status}.to_numpy(float)",
                      f"model = PHReg(d[{tcol!r}].to_numpy(float), d[{xs!r}].to_numpy(float), status=status, ties={ties!r})",
                      "fit = model.fit()", f"print(fit.summary(alpha={round(1 - _conf(opt), 10)}, xname={xs!r}))",
                      f"print('hazard ratios:', dict(zip({xs!r}, np.exp(fit.params))))",
                      f"ll0 = model.loglike(np.zeros({len(xs)}))",
                      f"lr = 2 * (fit.llf - ll0); print('partial likelihood ratio test: chi2 =', lr, ' P =', stats.chi2.sf(lr, {len(xs)}))",
                      f"wald = fit.wald_test(np.eye({len(xs)}), scalar=True); print('Wald test: chi2 =', float(wald.statistic), ' P =', float(wald.pvalue))",
                      f"print('AIC =', -2 * fit.llf + 2 * {len(xs)})",
                      f"print(\"Harrell's C =\", concordance_index_censored(status.astype(bool), d[{tcol!r}].to_numpy(float), d[{xs!r}].to_numpy(float) @ fit.params)[0])"])


def pca(var: str, table: dict, opt: dict) -> str:
    from .correlation import wide
    cols_all = list(wide(table).columns)
    cols = [c for c in (opt.get("vars") or cols_all) if c in cols_all and c not in (opt.get("color_by"), opt.get("label_var") if opt.get("point_labels") == "var" else None)]
    std = opt.get("scaling", "standardize") != "center"
    lines = ["from sklearn.decomposition import PCA", "",
             f"d = {var}[{cols!r}].dropna()  # " + tr("すべての変数に値がある行だけ", "rows with a value for every variable"),
             "raw = d.to_numpy(float)",
             "z = raw - raw.mean(axis=0)" + ("\nz = z / raw.std(axis=0, ddof=1)  # " + tr("標準化(相関行列の PCA)", "standardized (PCA on the correlation matrix)") if std else "  # " + tr("中心化のみ", "centered only")),
             "pca = PCA().fit(z)",
             "eigenvalues = pca.explained_variance_[: min(len(d) - 1, len(d.columns))]",
             "vectors = pca.components_[: len(eigenvalues)].T",
             "loadings = pd.DataFrame(vectors * np.sqrt(eigenvalues), index=d.columns, columns=[f'PC{i + 1}' for i in range(len(eigenvalues))])  # " + tr("固有ベクトル × √固有値", "eigenvector x sqrt(eigenvalue)"),
             "scores = pca.transform(z)[:, : len(eigenvalues)]",
             "print('eigenvalues:', eigenvalues)", "print('proportion of variance (%):', eigenvalues / eigenvalues.sum() * 100)"]
    if opt.get("select", "parallel") == "parallel":
        seed = int(float(opt.get("seed") or 0)) or 1
        lines += ["", "# " + tr("平行分析: 各変数と同じ SD の正規乱数で同じ大きさのデータを作り、同じ前処理の固有値と比べる", "parallel analysis: normal data of the same size with each variable's SD, same preprocessing"),
                  f"rng = np.random.default_rng({seed})", "sd = raw.std(axis=0, ddof=1)", "sims = []",
                  f"for _ in range({int(float(opt.get('n_sim') or 1000))}):",
                  "    s = rng.normal(0.0, sd, size=raw.shape)", "    s = s - s.mean(axis=0)" + ("\n    s = s / s.std(axis=0, ddof=1)" if std else ""),
                  "    sims.append(np.linalg.eigvalsh(np.cov(s, rowvar=False))[::-1])",
                  f"threshold = np.percentile(np.array(sims), {float(opt.get('percentile') or 95)!r}, axis=0)[: len(eigenvalues)]",
                  "selected = eigenvalues > threshold", "print('selected components:', [f'PC{i + 1}' for i in np.flatnonzero(selected)])"]
    if opt.get("pcr_y"):
        from .multivar import pca as app_pca
        eig_rows = app_pca(table, opt)["sections"][1]["rows"]
        chosen = [i for i, row in enumerate(eig_rows) if row[-1] in ("はい", "Yes")] or [0]
        lines += ["", "# " + tr("主成分回帰: 選んだ主成分のスコアで重回帰", "principal component regression on the selected PC scores"),
                  "import statsmodels.api as sm",
                  f"y = {var}.loc[d.index, {opt['pcr_y']!r}]", "ok = y.notna().to_numpy()",
                  f"use = {chosen!r}  # " + tr("選ばれた主成分(0 = PC1)", "selected components (0 = PC1)"),
                  "pcr = sm.OLS(y[ok].to_numpy(float), sm.add_constant(scores[ok][:, use], has_constant='add')).fit()", "print(pcr.summary())"]
    lines.append("loadings")
    return "\n".join(lines)


def poisson_regression(var: str, table: dict, opt: dict) -> str:
    d, y, xs, raw, cat = _mv_parts(table, opt)
    return "\n".join(["import statsmodels.api as sm", *_mv_design_code(var, table, opt, y, raw, cat), f"X = sm.add_constant(d[{xs!r}], has_constant='add')",
                      f"fit = sm.GLM(d[{y!r}].to_numpy(float), X, family=sm.families.Poisson()).fit()", f"print(fit.summary(alpha={round(1 - _conf(opt), 10)}))",
                      "print('rate ratios:', np.exp(fit.params).to_dict())",
                      "lr = fit.null_deviance - fit.deviance; print('likelihood ratio test: chi2 =', lr, ' P =', stats.chi2.sf(lr, fit.df_model))"])


def _cluster_head(var: str, table: dict, opt: dict) -> list[str]:
    from .multivar import _cluster_data
    d, cols, _labels = _cluster_data(table, opt)
    return [f"d = {var}[{cols!r}].dropna()", "raw = d.to_numpy(float)"]


def _scale_code(how: str, axis: int, var: str = "x") -> list[str]:
    if how == "none":
        return []
    lines = [f"{var} = {var} - {var}.mean(axis={axis}, keepdims=True)"]
    if how == "standardize":
        lines = [f"{var} = ({var} - {var}.mean(axis={axis}, keepdims=True)) / {var}.std(axis={axis}, ddof=1, keepdims=True)"]
    return lines


def hierarchical_clustering(var: str, table: dict, opt: dict) -> str:
    from .multivar import DISTANCE, LINKAGE
    method, metric = opt.get("linkage", "complete"), opt.get("distance", "euclidean")
    lines = ["from scipy.cluster.hierarchy import cophenet, fcluster, linkage", "from scipy.spatial.distance import pdist", "",
             *_cluster_head(var, table, opt), "x = raw.copy()",
             "# " + tr("尺度合わせ: 列を先に、行を後に", "scaling: columns first, then rows"),
             *_scale_code(opt.get("col_scale", "standardize"), 0), *_scale_code(opt.get("row_scale", "none"), 1)]
    sides = ["rows", "columns"] if opt.get("cluster", "rows") == "both" else [opt.get("cluster", "rows")]
    for side in sides:
        obs = "x" if side == "rows" else "x.T"
        lines += [f"dist_{side} = pdist({obs}, metric={DISTANCE[metric][0]!r})",
                  (f"Z_{side} = linkage(dist_{side}, method={LINKAGE[method][0]!r})" if method not in ("centroid", "median", "ward")
                   else f"Z_{side} = linkage({obs}, method={LINKAGE[method][0]!r}, metric='euclidean')"),
                  f"print('{side}: cophenetic correlation =', cophenet(Z_{side}, dist_{side})[0])"]
        k = opt.get(f"k_{side}")
        if k not in (None, "") and float(k) >= 1:
            lines.append(f"print('{side}: clusters', fcluster(Z_{side}, t={int(float(k))}, criterion='maxclust'))")
    lines.append(f"Z_{sides[0]}")
    return "\n".join(lines)


def kmeans_clustering(var: str, table: dict, opt: dict) -> str:
    seed = int(float(opt.get("seed") or 1))
    k_min, k_max = int(float(opt.get("k_min") or 2)), int(float(opt.get("k_max") or 2))
    return "\n".join(["from sklearn.cluster import KMeans", "from sklearn.metrics import silhouette_score", "",
                      *_cluster_head(var, table, opt), "x = raw.copy()", *_scale_code(opt.get("col_scale", "standardize"), 0),
                      "rows = []", f"for k in range({k_min}, {k_max + 1}):",
                      f"    fit = KMeans(n_clusters=k, init='k-means++', n_init=1, random_state={seed}).fit(x)",
                      "    rows.append([k, fit.inertia_, silhouette_score(x, fit.labels_) if 2 <= k < len(x) else None])",
                      "fits = pd.DataFrame(rows, columns=['k', 'WCSS', 'mean silhouette'])", "fits"])


def multifactor_anova(var: str, table: dict, opt: dict) -> str:
    from itertools import combinations
    from .correlation import mv_frame
    factors = list(opt.get("factors") or [])
    w = mv_frame(table, factors)
    cols = list(w.columns)
    y = opt.get("y") if opt.get("y") in cols else next(c for c in cols if not isinstance(w[c].dtype, pd.CategoricalDtype))
    factors = [f for f in factors if f in cols and f != y] or [c for c in cols if isinstance(w[c].dtype, pd.CategoricalDtype)]
    order = max(1, min(int(opt.get("interactions") or 2), 3, len(factors)))
    safe = {f: f"F{i}" for i, f in enumerate(factors)}
    terms = [f"C({safe[f]}, Sum)" for f in factors]
    for k in range(2, order + 1):
        terms += [":".join(f"C({safe[f]}, Sum)" for f in c) for c in combinations(factors, k)]
    return "\n".join([f"d = {var}[{[y, *factors]!r}].dropna().copy()", *[f"d[{f!r}] = d[{f!r}].astype(str)" for f in factors],
                      f"d.columns = {['Y', *safe.values()]!r}  # " + ", ".join(f"{v} = {k}" for k, v in safe.items()),
                      f"model = smf.ols({('Y ~ ' + ' + '.join(terms))!r}, d).fit()",
                      "anova = anova_lm(model, typ=3)  # " + tr("タイプ III の平方和(和が 0 の対比)", "Type III sums of squares (sum-to-zero contrasts)"), "anova"])


def nested(var: str, table: dict, opt: dict) -> str:
    from .nested import nested_long
    d = nested_long(table)
    names = list(dict.fromkeys(d["trt"]))
    n_sub = d["sub"].nunique()
    lines = ["import statsmodels.api as sm", f"d = {var}.copy()", "d['subject'] = d['column'] + ':' + d['subcolumn'].astype(str)", "d['centered'] = d['value'] - d['value'].mean()  # " + tr("全体の平均を引く(差・分散・検定は同じ。大きな値でも精度が保たれる)", "minus the grand mean (differences, variances and tests are unchanged; large values keep their accuracy)"), f"names = {names!r}",
             "# " + tr("REML で分散成分を推定(列 = 固定効果、副列 = 変量効果)", "REML variance components (columns fixed, subcolumns random)"),
             "md = smf.mixedlm('centered ~ 0 + C(column, levels=names)', d, groups=d['subject'])", "m = md.fit(reml=True, method='lbfgs')",
             "if not np.isfinite(m.llf):  # " + tr("L-BFGS が失敗したとき(尤度が無限大)は Powell 法でやり直す", "when L-BFGS fails (infinite likelihood), refit by Powell's method"),
             "    m = md.fit(reml=True, method='powell')",
             "s2_subject, s2_residual = m.cov_re.iloc[0, 0], m.scale",
             "# " + tr("推定した分散で一般化最小二乗法 (GLS)", "generalized least squares with the fitted variances"),
             "same = (d['subject'].to_numpy()[:, None] == d['subject'].to_numpy()[None, :]).astype(float)",
             "V = s2_residual * np.eye(len(d)) + s2_subject * same",
             "g = sm.GLS(d['centered'].to_numpy(float), md.exog, sigma=V).fit(cov_type='fixed scale', use_t=True)",
             f"g._results.df_resid_inference = {n_sub - len(names)}  # " + tr("自由度 = 副列の数 − 列の数", "df = number of subcolumns - number of columns")]
    if opt.get("drop_zero"):
        lines += ["if s2_subject <= 1e-8 * (s2_subject + s2_residual):  # " + tr("副列の分散が 0 → 変量効果を落とす", "subcolumn variance 0 -> drop the random effect"),
                  "    g = smf.ols('centered ~ 0 + C(column, levels=names)', d).fit()",
                  f"    g._results.df_resid_inference = {len(d) - len(names)}  # " + tr("自由度 = 値の総数 − 列の数", "df = values - columns")]
    if len(names) == 2:
        sign = "[1, -1]" if opt.get("swap") else "[-1, 1]"
        lines += [f"tt = g.t_test({sign})", "p_value = float(np.asarray(tt.pvalue).ravel()[0])", f"print(tt.summary(alpha={round(1 - _conf(opt), 10)}))"]
    else:
        k = len(names)
        R = [[-1 if j == 0 else (1 if j == i else 0) for j in range(k)] for i in range(1, k)]
        lines += [f"ft = g.f_test(np.array({R!r}))", "p_value = float(np.asarray(ft.pvalue).ravel()[0])", "print(ft)"]
    lines += ["column_means = pd.Series(np.asarray(g.params, float) + d['value'].mean(), index=names)  # " + tr("引いた平均を戻す", "the grand mean is added back"),
              'print("column means:", column_means.to_dict())']
    lines += ["", "# " + tr("副列どうしに差があるか: 変量効果あり(ML)と なし(OLS)の尤度比検定", "do the subcolumns differ? likelihood ratio test, with (ML) and without (OLS) the random effect"),
              "ml = md.fit(reml=False)", "fixed_only = smf.ols('centered ~ 0 + C(column, levels=names)', d).fit()",
              "lr = max(0.0, 2 * (ml.llf - fixed_only.llf))", "p_subcolumns = stats.chi2.sf(lr, 1)",
              'print("SD among subcolumns =", np.sqrt(s2_subject), " SD within (residual) =", np.sqrt(s2_residual))',
              'print("likelihood ratio chi-square =", lr, " P =", p_subcolumns)']
    return "\n".join(lines)


def three_way(var: str, table: dict, opt: dict) -> str:
    ss = int(opt.get("ss_type", 3) or 3)
    groups = [str(g) for g in table.get("groups", [])][:4]
    return "\n".join([f"cols = {groups!r}  # " + tr("A, B, C, D", "A, B, C, D"),
                      f"d = {var}.copy()", "d['f2'] = d['column'].map({cols[0]: '1', cols[1]: '1', cols[2]: '2', cols[3]: '2'})  # " + tr("A,B / C,D", "A,B vs C,D"),
                      "d['f3'] = d['column'].map({cols[0]: '1', cols[1]: '2', cols[2]: '1', cols[3]: '2'})  # " + tr("A,C / B,D", "A,C vs B,D"),
                      "fit = smf.ols('value ~ C(row, Sum) * C(f2, Sum) * C(f3, Sum)', d).fit()", f"anova = anova_lm(fit, typ={ss})", "anova"])


# ------------------------------------------------------------------------------ more XY analyses
def _xy_means(var: str) -> str:
    return f"means = {var}.groupby(['column', 'x'], sort=False)['value'].mean()"


def auc(var: str, table: dict, opt: dict) -> str:
    base = float(opt.get("baseline", 0) or 0)
    return "\n".join([_xy_means(var), "from scipy import integrate", "for c in means.index.get_level_values(0).unique():",
                      "    m = means[c].sort_index()", f"    print(c, 'total area =', integrate.trapezoid(m.to_numpy() - {base!r}, m.index.to_numpy(float)))"])


def smooth(var: str, table: dict, opt: dict) -> str:
    calc, k, order = opt.get("calc", "none"), int(opt.get("neighbors", 0) or 0), int(opt.get("order", 2) or 2)
    lines = [_xy_means(var), "from scipy import integrate, signal", "out = {}", "for c in means.index.get_level_values(0).unique():",
             "    m = means[c].sort_index()", "    x, y = m.index.to_numpy(float), m.to_numpy(float)"]
    if calc in ("d1", "d2"):
        lines += [f"    for _ in range({1 if calc == 'd1' else 2}):", "        y = np.diff(y) / np.diff(x)", "        x = (x[:-1] + x[1:]) / 2"]
    elif calc == "integral":
        lines.append(f"    y = integrate.cumulative_trapezoid(y, x, initial=0) + {float(opt.get('start', 0) or 0)!r}")
    if k > 0:
        lines.append(f"    y = signal.savgol_filter(y, {2 * k + 1}, {order}, mode='interp')")
    lines += ["    out[c] = pd.DataFrame({'x': x, 'y': y})", "out"]
    return "\n".join(lines)


def spline(var: str, table: dict, opt: dict) -> str:
    method = opt.get("method", "lowess")
    lines = ["from scipy import interpolate", "from statsmodels.nonparametric.smoothers_lowess import lowess", _xy_means(var), "curves = {}",
             "for c in means.index.get_level_values(0).unique():", "    m = means[c].sort_index()", "    x, y = m.index.to_numpy(float), m.to_numpy(float)",
             f"    xs = np.linspace(x.min(), x.max(), {int(opt.get('points', 200) or 200)})"]
    if method == "lowess":
        lines += [f"    raw = {var}[{var}['column'] == c]", f"    curves[c] = lowess(raw['value'].to_numpy(float), raw['x'].to_numpy(float), frac={float(opt.get('frac', 2 / 3))!r}, it=3, xvals=xs)"]
    elif method == "cubic":
        lines.append("    curves[c] = interpolate.CubicSpline(x, y, bc_type='natural')(xs)")
    elif method == "akima":
        lines.append("    curves[c] = interpolate.Akima1DInterpolator(x, y)(xs)")
    else:
        lines.append("    curves[c] = interpolate.make_smoothing_spline(x, y)(xs)")
    return "\n".join(lines + ["curves"])


def deming(var: str, table: dict, opt: dict) -> str:
    ratio = float(opt.get("ratio", 1) or 1)
    return "\n".join(["from scipy import odr", "fits = {}", f"for c, d in {var}.groupby('column', sort=False):",
                      "    x, y = d['x'].to_numpy(float), d['value'].to_numpy(float)", "    b, a = np.polyfit(x, y, 1)  # " + tr("初期値", "starting values"),
                      f"    out = odr.ODR(odr.RealData(x, y, sx={ratio!r}, sy=1.0), odr.unilinear, beta0=[b, a]).run()  # " + tr("sx / sy = X と Y の誤差の SD の比", "sx / sy = ratio of the SDs of the X and Y errors"),
                      "    fits[c] = {'slope': out.beta[0], 'intercept': out.beta[1], 'SE slope': out.sd_beta[0], 'SE intercept': out.sd_beta[1]}", "pd.DataFrame(fits)"])


def interpolate(var: str, table: dict, opt: dict) -> str:
    from .xymore import interpolate_curve
    res = interpolate_curve(table, opt)
    model = opt.get("model", "line")
    unknowns = {s["title"]: [r[1] for r in s["rows"]] for s in res["sections"]}
    lines = ["from scipy import optimize", "# " + tr("未知の値(X が空の行の Y)。上のデータ表には X のある行だけが入っています", "the unknowns (Y on rows with a blank X); the table above holds only rows with X"),
             f"unknowns = {unknowns!r}", "for c, d in t_std.groupby('column', sort=False):".replace("t_std", var)]
    if model == "line":
        lines += ["    b, a = np.polyfit(d['x'], d['value'], 1)", "    f = lambda x: a + b * x"]
    else:
        spec = xy.MODELS[model]
        df = to_long(table)
        starts = {}
        for g in _col_levels(table):
            d_ = df[(df["group"] == g) & df["x"].notna()]
            if len(d_):
                starts[g] = {k: float(v) for k, v in spec["guess"](d_["x"].to_numpy(float), d_["value"].to_numpy(float)).items()}
        lines[0:0] = ["from lmfit import Model", "", _EQUATIONS[model], "", f"start = {starts!r}  # " + tr("初期値(データから決めた値)", "initial values (derived from the data)")]
        lines += ["    mod = Model(model, independent_vars=['x'])", "    res = mod.fit(d['value'].to_numpy(float), mod.make_params(**start[c]), x=d['x'].to_numpy(float))",
                  "    f = lambda x: res.eval(x=np.asarray(x, float))"]
    lines += ["    grid = np.linspace(d['x'].min(), d['x'].max(), 400)", "    fy = np.asarray(f(grid), float)", "    for yv in unknowns.get(c, []):",
              "        i = np.where(np.sign(fy - yv)[:-1] * np.sign(fy - yv)[1:] <= 0)[0]",
              "        x_hat = optimize.brentq(lambda x: float(np.asarray(f(np.array([x])))[0]) - yv, grid[i[0]], grid[i[0] + 1]) if len(i) else None",
              "        print(c, 'Y =', yv, '-> X =', x_hat)"]
    return "\n".join(lines)


def row_means(var: str, table: dict, opt: dict) -> str:
    key = "x" if table.get("type") == "xy" else "row"
    calc = opt.get("calc", "sem")
    if calc in ("ci", "median_q", "geo_sd", "geo_ci"):  # row statistics
        conf = float(opt.get("conf", 95) or 95) / 100
        fn = {"ci": f"lambda v: pd.Series({{'mean': v.mean(), 'CI': stats.t.interval({conf!r}, len(v) - 1, loc=v.mean(), scale=stats.sem(v)), 'N': len(v)}})",
              "median_q": "lambda v: pd.Series({'median': v.median(), 'quartiles': tuple(np.percentile(v, [25, 75], method='weibull')), 'N': len(v)})",
              "geo_sd": "lambda v: pd.Series({'geometric mean': 10 ** np.log10(v).mean(), 'geometric SD factor': 10 ** np.log10(v).std(ddof=1), 'N': len(v)})",
              "geo_ci": f"lambda v: pd.Series({{'geometric mean': 10 ** np.log10(v).mean(), 'CI': tuple(10 ** np.array(stats.t.interval({conf!r}, len(v) - 1, loc=np.log10(v).mean(), scale=stats.sem(np.log10(v))))), 'N': len(v)}})"}[calc]
        if opt.get("scope", "each") == "each":
            return f"{var}.groupby(['column', {key!r}], sort=False)['value'].apply({fn}).unstack()"
        return f"{var}.groupby([{key!r}, 'column'], sort=False)['value'].mean().groupby(level=0, sort=False).apply({fn}).unstack()"
    agg = {"total": "['sum', 'count']", "median": "['median', 'min', 'max', 'count']", "sd": "['mean', 'std', 'count']", "sem": "['mean', 'sem', 'count']",
           "cv": "['mean', 'std', 'count']"}[opt.get("calc", "sem")]
    if opt.get("scope", "each") == "each":
        return f"{var}.groupby(['column', {key!r}], sort=False)['value'].agg({agg})"
    return f"{var}.groupby([{key!r}, 'column'], sort=False)['value'].mean().groupby(level=0, sort=False).agg({agg})"


def _lognormal(gen):
    """Lognormal ANOVA: the same code on the log10 values; differences of logs -> ratios with 10 **."""
    def wrapped(var: str, table: dict, opt: dict) -> str:
        if not opt.get("lognormal"):
            return gen(var, table, opt)
        head = (f"{var}_log = np.log10({var}.select_dtypes('number')).combine_first({var})  # "
                + tr("lognormal: すべての値を常用対数に(差は 10 ** で幾何平均の比になる)", "lognormal: every value as log10 (10 ** a difference = a ratio of geometric means)") + "\n")
        if table.get("type", "column") != "column":
            head = (f"{var}_log = {var}.copy()\n{var}_log['value'] = np.log10({var}_log['value'])  # "
                    + tr("lognormal: 値を常用対数に", "lognormal: values as log10") + "\n")
        return head + gen(f"{var}_log", table, {**opt, "lognormal": False})
    return wrapped


def _from_mv(convert_name: str, gen_name: str, extra=None):
    """Analyses from a Multiple-variables table: the rearranged table, then the usual code."""
    def wrapped(var: str, table: dict, opt: dict) -> str:
        from . import multivar
        t2 = getattr(multivar, convert_name)(table, opt)
        o2 = dict(opt, **(extra(t2) if extra else {}))
        return ("# " + tr("多変量の表を、選んだ変数で組み替えた表", "the Multiple-variables table rearranged with the chosen variables") + "\n"
                + data_cell(f"{var}_r", t2) + "\n\n" + GENERATORS[gen_name](f"{var}_r", t2, o2))
    return wrapped


GENERATORS = {
    "descriptive": descriptive, "normality": normality, "two_group": two_group, "one_way": _lognormal(one_way), "rm_one_way": _lognormal(rm_one_way),
    "two_way_anova": two_way_anova, "rm_two_way": rm_two_way, "linear_regression": linear_regression, "nonlinear": nonlinear,
    "multiple_t": multiple_t, "beta_regression": beta_regression,
    "contingency": contingency, "fraction_of_total": fraction_of_total, "goodness_of_fit": goodness_of_fit, "survival": survival,
    "one_sample": one_sample, "frequency": frequency, "roc": roc, "bland_altman": bland_altman, "outliers": outliers, "p_values": p_values,
    "correlation": correlation, "multiple_regression": multiple_regression, "logistic_regression": logistic_regression, "cox_regression": cox_regression, "pca": pca, "poisson_regression": poisson_regression, "hierarchical_clustering": hierarchical_clustering, "kmeans_clustering": kmeans_clustering, "multifactor_anova": multifactor_anova,
    "nested": nested, "three_way": three_way, "auc": auc, "smooth": smooth, "spline": spline, "deming": deming,
    "interpolate": interpolate, "row_means": row_means,
}

PRELUDE = '''import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests

import platform
from importlib.metadata import version
print("Python", platform.python_version())
for name in ["numpy", "scipy", "pandas", "statsmodels", "pingouin", "scikit-posthocs", "lmfit", "scikit-learn", "scikit-survival"]:
    print(name, version(name))'''

GENERATORS.update({
    "two_group_mv": _from_mv("mv_to_column", "two_group", lambda t2: {"a": t2["groups"][0], "b": t2["groups"][1]}),
    "survival_mv": _from_mv("mv_to_survival", "survival"),
    "nonlinear_mv": _from_mv("mv_to_xy", "nonlinear"),
})

# equivalence tests, estimation plot and Bayes factors (nbestimation.py)
from . import nbestimation  # noqa: E402

GENERATORS.update(nbestimation.GENERATORS)
for _kind in ("two_group", "one_sample", "correlation", "goodness_of_fit"):
    GENERATORS[_kind] = nbestimation.with_bayes(GENERATORS[_kind], _kind)
# agreement (ICC, kappa) and sample size / power: nbcode_agreement.py
from . import nbcode_agreement  # noqa: E402

GENERATORS.update(nbcode_agreement.GENERATORS)
# comparison of two nonlinear models, cumulative incidence with competing risks (nbcode_d.py)
from . import nbcode_d  # noqa: E402  (at the end: nbcode_d uses the helpers above)

GENERATORS.update(nbcode_d.GENERATORS)
from . import nbcode_regmeta as _regmeta  # noqa: E402 - robust / negative binomial / ordinal regression, partial correlation, meta-analysis

GENERATORS.update(_regmeta.GENERATORS)

from . import nbbayes as _nbbayes  # noqa: E402 - Bayesian mixed-effects model

GENERATORS.update(_nbbayes.GENERATORS)
