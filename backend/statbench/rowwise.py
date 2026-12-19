"""One test per row of a grouped table (rows = variables such as cell populations, columns =
groups, subcolumns = subjects), and beta regression for proportions.

"Multiple t tests - one per row": an unpaired t test on every row,
computed either from that row alone or with one SD pooled over all rows, then a decision by
statistical significance (Holm-Šídák, Šídák or none) or by the false discovery rate.
For proportions (percentages of a whole) the values can be logit-transformed first, or analysed
by beta regression (statsmodels BetaModel, the model R's betareg fits).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import special, stats
from statsmodels.othermod.betareg import BetaModel

from . import mc
from .column import yes_no
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError, is_summary, to_long

# multiple-testing choices of the multiple t tests: key -> statsmodels multipletests method
DECISIONS = {"holm-sidak": "holm-sidak", "sidak": "sidak", "none": None, "fdr_tsbky": "fdr_tsbky", "fdr_bh": "fdr_bh", "fdr_by": "fdr_by"}


def to_fraction(values: np.ndarray, scale: str) -> np.ndarray:
    """Proportions as fractions strictly between 0 and 1 (input in percent or as fractions)."""
    v = values / 100.0 if scale == "percent" else values
    if np.any(v < 0) or np.any(v > 1):
        raise TableError(tr(
            "割合として扱えない値があります(0〜100% または 0〜1 の範囲外)。値の単位(% か 0〜1 か)を確認してください。",
            "Some values are not proportions (outside 0-100% or 0-1). Check the unit of the values (percent or fraction)."))
    if np.any(v <= 0) or np.any(v >= 1):
        raise TableError(tr(
            "ちょうど 0% または 100% の値があります。logit 変換と Beta 回帰は 0 と 100% を扱えません。",
            "A value is exactly 0% or 100%. The logit transform and beta regression cannot handle 0 and 100%."))
    return v


def _rows_and_columns(table: dict):
    df = to_long(table)
    if df.empty:
        raise TableError(tr("データがありません。", "There are no data."))
    kind = table.get("type", "column")
    cols = [g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()]
    if kind == "column":  # one "row": every value of a column is a subject of that group
        df = df.assign(unit=0, unit_label=tr("(全体)", "(all)"), rep=df["row"])  # a row is a subject: pairs share a row
    else:
        labels = {i: df.loc[df["row"] == i, "row_label"].iloc[0] or tr(f"行 {i + 1}", f"Row {i + 1}") for i in sorted(df["row"].unique())}
        df = df.assign(unit=df["row"], unit_label=df["row"].map(labels))
    return df, cols


def _decide(pvalues: list[float], decision: str, level: float):
    """Adjusted P (or q) values and the yes/no decision for each test."""
    if decision not in DECISIONS:
        raise TableError(tr(f"未対応の方法です: {decision}", f"Unknown method: {decision}"))
    ok = [i for i, p in enumerate(pvalues) if p is not None and np.isfinite(p)]
    adj = [None] * len(pvalues)
    if ok:
        method = DECISIONS[decision]
        vals = [pvalues[i] for i in ok]
        out = vals if method is None else mc.multipletests(vals, alpha=level, method=method)[1]
        for i, v in zip(ok, out):
            adj[i] = float(v)
    return adj, [None if a is None else a < level for a in adj]


def _decision_text(decision: str, level: float):
    fdr = decision.startswith("fdr_")
    name = {"holm-sidak": "Holm-Šídák", "sidak": "Šídák", "none": tr("補正なし", "no correction"),
            "fdr_tsbky": tr("Benjamini-Krieger-Yekutieli の二段階法", "two-stage step-up method of Benjamini, Krieger and Yekutieli"),
            "fdr_bh": "Benjamini-Hochberg", "fdr_by": "Benjamini-Yekutieli"}[decision]
    flag = tr("発見?", "Discovery?") if fdr else tr("有意?", "Significant?")
    adj = tr("q 値", "q value") if fdr else (tr("個別の P 値", "Individual P Value") if decision == "none" else tr("補正後 P 値", "Adjusted P Value"))
    how = (tr(f"偽発見率 (FDR) で判定: {name}、Q = {level * 100:g}%", f"False Discovery Rate approach: {name}, Q = {level * 100:g}%") if fdr else
           tr(f"統計的有意性で判定: {name}、alpha = {level:g}", f"Statistical significance: {name}, alpha = {level:g}"))
    return flag, adj, how


def _level(opt: dict, decision: str) -> float:
    try:
        v = float(opt.get("level", 1 if decision.startswith("fdr_") else 0.05))
    except (TypeError, ValueError):
        v = 1 if decision.startswith("fdr_") else 0.05
    if decision.startswith("fdr_"):
        v = v / 100  # Q is entered in percent
    if not 0 < v < 1:
        raise TableError(tr("有意水準(または Q)が範囲外です。", "The significance level (or Q) is out of range."))
    return v


ROW_TESTS = {  # "Multiple t tests (and nonparametric tests)": the test other than the unpaired t test
    "paired": ("対応のある t 検定", "Paired t test"),
    "ratio": ("比の対応のある t 検定", "Ratio paired t test"),
    "mw": ("Mann-Whitney 検定", "Mann-Whitney test"),
    "ks": ("Kolmogorov-Smirnov 検定", "Kolmogorov-Smirnov test"),
    "wilcoxon": ("Wilcoxon の対応のある符号付き順位検定", "Wilcoxon matched-pairs signed rank test"),
}


def _row_pairs(df: pd.DataFrame, u, a: str, b: str):
    """Values of one row paired by subcolumn (Y2 of column A goes with Y2 of column B)."""
    d = df[(df["unit"] == u) & df["group"].isin([a, b])].pivot_table(index="rep", columns="group", values="y", aggfunc="first")
    if a not in d or b not in d:
        return np.array([]), np.array([])
    d = d.dropna()
    return d[a].to_numpy(float), d[b].to_numpy(float)


def _multiple_other(df, units, label, a, b, test, decision, level, opt):
    """Multiple paired / ratio paired t tests and the nonparametric tests, one per row."""
    from .column import rank_sum_test, signed_rank
    rows, pvals, skipped, approx = [], [], [], []
    for u in units:
        if test in ("paired", "ratio", "wilcoxon"):
            x, y = _row_pairs(df, u, a, b)
        else:
            x = df.loc[(df["unit"] == u) & (df["group"] == a), "y"].to_numpy(float)
            y = df.loc[(df["unit"] == u) & (df["group"] == b), "y"].to_numpy(float)
        need = 2 if test in ("paired", "ratio") else 1
        est = None
        if len(x) >= need and len(y) >= need:
            if test in ("paired", "ratio"):
                if test == "ratio" and (np.any(x <= 0) or np.any(y <= 0)):
                    skipped.append(label[u]); rows.append(None); pvals.append(None); continue
                lx, ly = (np.log10(x), np.log10(y)) if test == "ratio" else (x, y)
                d = lx - ly
                if np.ptp(d) == 0:
                    est = None
                else:
                    r = stats.ttest_rel(lx, ly)
                    m = float(np.mean(d))
                    eff = 10 ** m if test == "ratio" else m
                    est = [float(np.mean(x)), float(np.mean(y)), eff, float(np.std(d, ddof=1) / np.sqrt(len(d))), float(r.statistic), float(r.df), float(r.pvalue), len(d)]
            elif test == "mw":
                r, kind, _lim = rank_sum_test(x, y, opt.get("p_method", "auto"))
                est = [float(np.median(x)), float(np.median(y)), float(np.median(x) - np.median(y)), float(r.statistic), float(r.pvalue), kind]
            elif test == "ks":
                r = stats.ks_2samp(x, y, method="auto")
                est = [float(np.median(x)), float(np.median(y)), float(np.median(x) - np.median(y)), float(r.statistic), float(r.pvalue), "auto"]
            else:  # wilcoxon
                if np.all(x == y):
                    est = None
                else:
                    r, kind, _d, _lim = signed_rank(x, y, bool(opt.get("pratt")), opt.get("p_method", "auto"))
                    est = [float(np.median(x)), float(np.median(y)), float(np.median(x - y)), float(r.statistic), float(r.pvalue), kind]
        if est is None:
            skipped.append(label[u]); rows.append(None); pvals.append(None); continue
        if test in ("mw", "wilcoxon") and est[5] == "approximate":
            approx.append(label[u])
        rows.append(est)
        pvals.append(est[6] if test in ("paired", "ratio") else est[4])
    adj, flags = _decide(pvals, decision, level)
    flag_h, adj_h, how_txt = _decision_text(decision, level)
    fdr = decision.startswith("fdr_")
    P = tr("P 値", "P value")
    if test in ("paired", "ratio"):
        eff_h = tr(f"比の幾何平均 ({a} / {b})", f"Geometric mean of ratios ({a}/{b})") if test == "ratio" else tr(f"差の平均 ({a} − {b})", f"Mean of differences ({a} - {b})")
        se_h = tr("log10(比) の平均の標準誤差", "SE of mean of log10(ratio)") if test == "ratio" else tr("差の平均の標準誤差", "SE of mean difference")
        cols_h = [tr("行", "Row"), flag_h, P, tr(f"{a} の平均", f"Mean of {a}"), tr(f"{b} の平均", f"Mean of {b}"), eff_h, se_h, tr("t 値", "t ratio"), "df", tr("組の数", "Number of pairs"), adj_h]
    else:
        stat_h = {"mw": "Mann-Whitney U", "ks": "Kolmogorov-Smirnov D", "wilcoxon": tr("W(順位和の小さい方)", "W (smaller rank sum)")}[test]
        diff_h = tr(f"差の中央値 ({a} − {b})", f"Median of differences ({a} - {b})") if test == "wilcoxon" else tr(f"中央値の差 ({a} − {b})", f"Difference between medians ({a} - {b})")
        cols_h = [tr("行", "Row"), flag_h, P, tr(f"{a} の中央値", f"Median of {a}"), tr(f"{b} の中央値", f"Median of {b}"), diff_h, stat_h, adj_h]
    table_rows = []
    for u, r, p_adj, f in zip(units, rows, adj, flags):
        mark = "" if f is None else (("*" if f else "") if fdr else yes_no(f))
        if r is None:
            table_rows.append([label[u], "", None] + [None] * (len(cols_h) - 4) + [None])
        elif test in ("paired", "ratio"):
            table_rows.append([label[u], mark, r[6], r[0], r[1], r[2], r[3], r[4], r[5], r[7], p_adj])
        else:
            table_rows.append([label[u], mark, r[4], r[0], r[1], r[2], r[3], p_adj])
    name = tr(*ROW_TESTS[test])
    notes = [how_txt + tr("。", "."), tr(f"各行で{name}を行っています。", f"A {name} was run on each row.")]
    if test in ("paired", "ratio", "wilcoxon"):
        notes.append(tr("同じ副列の値を同一個体として対応づけています(列 A の Y2 と列 B の Y2 が組)。片方が空の組は除きます。",
                        "Values in the same subcolumn are matched (Y2 of column A pairs with Y2 of column B). Pairs with a missing value are left out."))
    if test == "ratio":
        notes.append(tr("比の対応のある t 検定: 各組の log10(比) の平均が 0 か(比の幾何平均が 1 か)を検定します。0 以下の値がある行は計算できません。",
                        "Ratio paired t test: tests whether the mean of log10(ratio) of the pairs is 0 (geometric mean ratio 1). Rows with zero or negative values cannot be computed."))
    if approx:
        notes.append(tr(f"P 値が近似値の行: {'、'.join(approx)}", f"Approximate P values: {', '.join(approx)}"))
    if skipped:
        notes.append(tr(f"検定を計算できなかった行: {'、'.join(skipped)}。補正の対象から除いています。",
                        f"No test could be computed for: {', '.join(skipped)}. These rows are left out of the correction."))
    found = sorted([r for r, f in zip(table_rows, flags) if f], key=lambda r: r[2])
    sig_title = tr("発見", "Discoveries") if fdr else tr("有意な結果", "Significant results")
    s2 = section(sig_title, cols_h, found)
    s2["tab"] = sig_title
    item, val = tr("項目", "Item"), tr("値", "Value")
    info = section(tr("解析の設定", "Analysis settings"), [item, val], [
        [tr("検定", "Test"), name], [tr("検定の数", "Number of tests"), sum(p is not None for p in pvals)],
        [tr("発見の数" if fdr else "有意な結果の数", "Number of discoveries" if fdr else "Number of significant results"), len(found)]])
    lib_call = {"paired": "scipy.stats.ttest_rel", "ratio": "numpy.log10 + scipy.stats.ttest_rel", "mw": "scipy.stats.mannwhitneyu",
                "ks": "scipy.stats.ks_2samp(method='auto')", "wilcoxon": "scipy.stats.wilcoxon"}[test]
    methods = [f"{lib_call} — {lib('scipy')}",
               f"statsmodels.stats.multitest.multipletests(method='{DECISIONS[decision]}') — {lib('statsmodels')}" if DECISIONS[decision] else
               tr("多重比較の補正なし", "no correction for multiple comparisons")]
    ref = {"holm-sidak": ["holm", "sidak"], "sidak": ["sidak"], "none": [], "fdr_tsbky": ["bky"], "fdr_bh": ["bh"], "fdr_by": ["by"]}[decision]
    title = tr("行ごとの検定", "Multiple tests") if test in ("mw", "ks", "wilcoxon") else tr("行ごとの t 検定", "Multiple t tests")
    return _with_volcano({"title": title, "sections": [section(name, cols_h, table_rows), info, s2],
                          "notes": notes, "methods": methods, "references": refs(*ref),
                          "comparisons": [{"row": r[0], "a": a, "b": b, "p": p} for r, p in zip(table_rows, adj) if p is not None]},
                         table_rows, flags, opt, a, b, test == "ratio", False, decision, level)


def _with_volcano(out: dict, table_rows: list, flags: list, opt: dict, a: str, b: str, ratio: bool, logit: bool, decision: str, level: float) -> dict:
    """The result with its volcano plot (a graph of the numbers already in the table; see estimation.volcano_graph)."""
    from . import estimation
    graph, notes = estimation.volcano_graph(table_rows, flags, opt, a, b, ratio, logit, decision.startswith("fdr_"), DECISIONS[decision] is not None, level)
    if graph:
        out["graph"] = graph
        if opt.get("volcano"):
            out["notes"] = [*out["notes"], *notes]
    return out


def multiple_t(table: dict, opt: dict) -> dict:
    df, cols = _rows_and_columns(table)
    if len(cols) != 2:
        raise TableError(tr(f"行ごとの t 検定は、ちょうど 2 つの列(データセット)を比べます。いまは {len(cols)} つです。",
                            f"Multiple t tests compare exactly two data set columns; there are {len(cols)}."))
    a, b = cols
    test = opt.get("test", "unpaired")
    if test not in ("unpaired", *ROW_TESTS):
        raise TableError(tr(f"未対応の検定です: {test}", f"Unknown test: {test}"))
    if test != "unpaired" and is_summary(table):
        raise TableError(tr("平均・SD・n を入力した表では、対応のある検定とノンパラメトリック検定は使えません(個々の値が必要です)。",
                            "Paired and nonparametric tests need the individual values; they are not available for tables of mean, SD and n."))
    how = opt.get("variance", "row")  # row: each row on its own; pooled: one SD for all rows; welch: unequal SDs per row
    transform = opt.get("transform", "none")
    scale = opt.get("scale", "percent")
    decision = opt.get("decision", "fdr_tsbky")
    level = _level(opt, decision)
    raw = df["value"].to_numpy(float)
    if transform == "logit":
        df = df.assign(y=special.logit(to_fraction(raw, scale)))
    elif transform == "log":  # lognormal multiple t tests (ratios of geometric means)
        if np.any(raw <= 0):
            raise TableError(tr("lognormal の検定は、0 以下の値があると計算できません。", "Lognormal tests cannot be computed with zero or negative values."))
        df = df.assign(y=np.log10(raw))
    elif transform == "none":
        df = df.assign(y=raw)
    else:
        raise TableError(tr(f"未対応の変換です: {transform}", f"Unknown transform: {transform}"))
    units = sorted(df["unit"].unique())
    label = {u: df.loc[df["unit"] == u, "unit_label"].iloc[0] for u in units}
    if test != "unpaired":
        if transform == "log":
            raise TableError(tr("lognormal は対応のない t 検定で使えます。対応のある lognormal は「比の対応のある t 検定」を選んでください。",
                                "Lognormal is for unpaired t tests; for paired lognormal data choose the ratio paired t test."))
        if transform == "logit" and test == "ratio":
            raise TableError(tr("比の対応のある t 検定には logit 変換を組み合わせられません。", "The ratio paired t test cannot be combined with the logit transform."))
        out = _multiple_other(df, units, label, a, b, test, decision, level, opt)
        if transform == "logit":
            out["notes"].append(tr("割合を logit 変換してから検定しています。", "The proportions were logit-transformed before testing."))
            out["methods"].insert(0, f"scipy.special.logit — {lib('scipy')}")
        return out
    rows, pvals, skipped = [], [], []
    pooled = None
    if how == "pooled":
        d2 = df.assign(cell=pd.Categorical([f"u{u}_{'a' if g == a else 'b'}" for u, g in zip(df["unit"], df["group"])],
                                           categories=[f"u{u}_{s}" for u in units for s in "ab"]))
        counts = d2.groupby("cell", observed=False).size()
        if (counts == 0).any():
            raise TableError(tr("値のないセルがあると、全行でプールした SD は使えません。「行ごとに解析」を選んでください。",
                                "The pooled SD cannot be used when a cell has no values. Choose to analyze each row individually."))
        model = smf.ols("y ~ C(cell)", d2).fit()
        if model.df_resid <= 0:
            raise TableError(tr("プールした SD を求めるには、反復値が必要です。", "Replicates are needed to compute the pooled SD."))
        frame = model.t_test_pairwise("C(cell)").result_frame
        pooled = {idx: r for idx, r in frame.iterrows()}
    for u in units:
        x = df.loc[(df["unit"] == u) & (df["group"] == a), "y"].to_numpy(float)
        y = df.loc[(df["unit"] == u) & (df["group"] == b), "y"].to_numpy(float)
        xo = df.loc[(df["unit"] == u) & (df["group"] == a), "value"].to_numpy(float)
        yo = df.loc[(df["unit"] == u) & (df["group"] == b), "value"].to_numpy(float)
        base = [label[u], float(np.mean(xo)) if len(xo) else None, float(np.mean(yo)) if len(yo) else None]
        if how == "pooled":
            r = pooled[f"u{u}_b-u{u}_a"]  # statsmodels reports (later - earlier) = b - a
            est = [-r["coef"], r["std err"], -r["t"], float(model.df_resid), float(r["P>|t|"])]
        elif len(x) < 2 or len(y) < 2 or (np.ptp(x) == 0 and np.ptp(y) == 0):
            skipped.append(label[u])
            est = [None, None, None, None, None]
        else:
            r = stats.ttest_ind(x, y, equal_var=how != "welch")
            diff = float(np.mean(x) - np.mean(y))
            if r.statistic:
                se = diff / r.statistic
            else:  # the difference is exactly 0: the SE from the confidence interval scipy reports (half-width / critical t)
                ci = r.confidence_interval(0.95)
                se = float((ci.high - ci.low) / (2 * stats.t.ppf(0.975, r.df)))
            est = [diff, se, float(r.statistic), float(r.df), float(r.pvalue)]
        pvals.append(est[4])
        rows.append(base + est)
    adj, flags = _decide(pvals, decision, level)
    flag_h, adj_h, how_txt = _decision_text(decision, level)
    fdr = decision.startswith("fdr_")
    unit_h = tr("行", "Row")
    diff_h = tr("差 (logit)", "Difference (logit)") if transform == "logit" else tr(f"幾何平均の比 ({a} / {b})", f"Ratio of geometric means ({a}/{b})") if transform == "log" else tr("差", "Difference")
    cols_h = [unit_h, flag_h, tr("P 値", "P value"), tr(f"{a} の平均", f"Mean of {a}"), tr(f"{b} の平均", f"Mean of {b}"),
              diff_h, tr("差の標準誤差", "SE of difference"), tr("t 値", "t ratio"), "df", adj_h]
    table_rows = []
    for r, p_adj, f in zip(rows, adj, flags):
        mark = "" if f is None else (("*" if f else "") if fdr else yes_no(f))
        eff = (None if r[3] is None else 10 ** r[3]) if transform == "log" else r[3]
        table_rows.append([r[0], mark, r[7], r[1], r[2], eff, r[4], r[5], r[6], p_adj])
    notes = [how_txt + tr("。", "."),
             {"row": tr("各行を個別に解析しています(その行の 2 列の SD は等しいと仮定)。", "Each row is analyzed individually (the two columns of a row are assumed to have the same SD)."),
              "pooled": tr("すべての行と両方の列で SD が等しいと仮定し、プールした SD を使っています(自由度が大きく、検出力が高い)。", "All rows and both columns are assumed to have the same SD; one pooled SD is used (more degrees of freedom, more power)."),
              "welch": tr("各行を個別に、Welch の補正つき t 検定で解析しています(SD が等しいと仮定しない)。", "Each row is analyzed individually with Welch's correction (equal SDs are not assumed).")}[how],
             tr("対応のない t 検定です。同じ副列の値を同一個体として対応づけてはいません。", "The t tests are unpaired: values in the same subcolumn are not treated as matched.")]
    if transform == "log":
        notes.append(tr("lognormal: 値を常用対数に変換して検定し、差を幾何平均の比に戻しています。平均は元の値の算術平均、標準誤差は log10 の尺度です。",
                        "Lognormal: the values were log10-transformed for the tests and differences back-transformed to ratios of geometric means. Means are arithmetic means of the original values; the SE is on the log10 scale."))
    if transform == "logit":
        notes.append(tr("割合を logit 変換(log(p / (1 − p)))してから検定しています。平均は元の値、差と標準誤差は logit の尺度です。",
                        "The proportions were logit-transformed (log(p / (1 - p))) before testing. Means are of the original values; the difference and its SE are on the logit scale."))
    if skipped:
        notes.append(tr(f"t 検定を計算できなかった行: {'、'.join(skipped)}(各列に 2 つ以上の値が必要で、値がすべて同じ行は計算できません)。これらは補正の対象から除いています。",
                        f"No t test could be computed for: {', '.join(skipped)} (each column needs two or more values, and they must not all be identical). These rows are left out of the correction."))
    n_tests = sum(p is not None for p in pvals)
    found = [r for r, f in zip(table_rows, flags) if f]
    found.sort(key=lambda r: r[2])
    sig_title = tr("発見", "Discoveries") if fdr else tr("有意な結果", "Significant results")
    s2 = section(sig_title, cols_h, found)
    s2["tab"] = sig_title
    item, val = tr("項目", "Item"), tr("値", "Value")
    info = section(tr("解析の設定", "Analysis settings"), [item, val], [
        [tr("t 検定の数", "Number of t tests"), n_tests], [tr("発見の数" if fdr else "有意な結果の数", "Number of discoveries" if fdr else "Number of significant results"), len(found)]])
    methods = [f"scipy.stats.ttest_ind(equal_var={how != 'welch'}) — {lib('scipy')}" if how != "pooled" else
               f"statsmodels OLS (cell means model).t_test_pairwise — {lib('statsmodels')}",
               f"statsmodels.stats.multitest.multipletests(method='{DECISIONS[decision]}') — {lib('statsmodels')}" if DECISIONS[decision] else
               tr("多重比較の補正なし", "no correction for multiple comparisons")]
    if transform == "logit":
        methods.insert(0, f"scipy.special.logit — {lib('scipy')}")
    if transform == "log":
        methods.insert(0, f"numpy.log10 — {lib('numpy')}")
    ref = ["student"] if how != "welch" else ["welch_t"]
    ref += {"holm-sidak": ["holm", "sidak"], "sidak": ["sidak"], "none": [], "fdr_tsbky": ["bky"], "fdr_bh": ["bh"], "fdr_by": ["by"]}[decision]
    if transform == "logit":
        ref.append("logit")
    return _with_volcano({"title": tr("行ごとの t 検定", "Multiple t tests"), "sections": [section(tr("t 検定", "t tests"), cols_h, table_rows), info, s2],
                          "notes": notes, "methods": methods, "references": refs(*ref),
                          "comparisons": [{"row": r[0], "a": a, "b": b, "p": p} for r, p in zip(table_rows, adj) if p is not None]},
                         table_rows, flags, opt, a, b, transform == "log", transform == "logit", decision, level)


def beta_regression(table: dict, opt: dict) -> dict:
    df, cols = _rows_and_columns(table)
    if len(cols) < 2:
        raise TableError(tr("Beta 回帰には 2 つ以上の列(群)が必要です。", "Beta regression needs at least two columns (groups)."))
    scale = opt.get("scale", "percent")
    control = opt.get("control") if opt.get("control") in cols else cols[0]
    decision = opt.get("decision", "holm-sidak")
    level = _level(opt, decision)
    df = df.assign(y=to_fraction(df["value"].to_numpy(float), scale))
    order = [control] + [c for c in cols if c != control]
    code = {g: f"g{i}" for i, g in enumerate(order)}
    df = df.assign(g=pd.Categorical(df["group"].map(code), categories=list(code.values())))
    units = sorted(df["unit"].unique())
    label = {u: df.loc[df["unit"] == u, "unit_label"].iloc[0] for u in units}
    rows, pvals, failed = [], [], []
    overall = []
    for u in units:
        d = df[df["unit"] == u]
        if d.groupby("g", observed=False).size().min() < 2:
            failed.append(label[u])
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = BetaModel.from_formula("y ~ C(g)", d).fit(disp=0)
                ci = fit.conf_int(0.05)
                term = fit.wald_test_terms(scalar=True).table.loc["C(g)"] if len(order) > 2 else None
        except Exception:
            failed.append(label[u])
            continue
        if not (getattr(fit, "mle_retvals", None) or {}).get("converged", True):
            failed.append(label[u])
            continue
        mean0 = float(d.loc[d["g"] == "g0", "value"].mean())
        for g in order[1:]:
            name = f"C(g)[T.{code[g]}]"
            coef = float(fit.params[name])
            rows.append([label[u], f"{g} vs. {control}", mean0, float(d.loc[d["g"] == code[g], "value"].mean()),
                         coef, float(fit.bse[name]), float(np.exp(coef)), float(np.exp(ci.loc[name, 0])), float(np.exp(ci.loc[name, 1])),
                         float(fit.tvalues[name]), float(fit.pvalues[name])])
            pvals.append(float(fit.pvalues[name]))
        if term is not None:
            overall.append([label[u], float(term["statistic"]), int(term["df_constraint"]), float(term["pvalue"])])
    if not rows:
        raise TableError(tr("Beta 回帰をあてはめられる行がありませんでした(各群に 2 つ以上の値が必要です)。", "Beta regression could not be fitted to any row (each group needs at least two values)."))
    adj, flags = _decide(pvals, decision, level)
    flag_h, adj_h, how_txt = _decision_text(decision, level)
    fdr = decision.startswith("fdr_")
    cols_h = [tr("行", "Row"), tr("比較", "Comparison"), flag_h, tr("P 値", "P value"), tr(f"{control} の平均", f"Mean of {control}"), tr("比べる群の平均", "Mean of the compared group"),
              tr("係数 (logit)", "Coefficient (logit)"), tr("標準誤差", "Std. Error"), tr("オッズ比", "Odds ratio"), tr("オッズ比 95% CI 下限", "Odds ratio: 95% CI, lower"),
              tr("オッズ比 95% CI 上限", "Odds ratio: 95% CI, upper"), "z", adj_h]
    out = []
    for r, p_adj, f in zip(rows, adj, flags):
        mark = (("*" if f else "") if fdr else yes_no(f))
        out.append([r[0], r[1], mark, r[10], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], p_adj])
    sections = [section(tr("Beta 回帰", "Beta regression"), cols_h, out)]
    if overall:
        s = section(tr("群の効果全体の検定(Wald)", "Overall test of the group effect (Wald)"),
                    [tr("行", "Row"), tr("カイ二乗", "Chi-square"), "df", tr("P 値", "P value")], overall)
        sections.append(s)
    notes = [tr("割合(0〜1)を Beta 分布でモデル化し、logit リンクで群の効果を推定しています(精度パラメータは共通)。R の betareg の既定と同じモデルです。",
                "Proportions (0-1) are modelled with a beta distribution and a logit link for the group effect (common precision). This is the default model of R's betareg."),
             tr(f"係数は対照(「{control}」)に対する logit(対数オッズ)の差で、オッズ比はその指数です。P 値は Wald の z 検定です。",
                f"The coefficient is the difference in logit (log odds) from the control (\"{control}\"); the odds ratio is its exponential. P values are Wald z tests."),
             how_txt + tr("(表のすべての比較を 1 つのファミリーとして扱います)。", " (all comparisons in the table form one family)."),
             tr("Wald の z 検定は漸近的な検定で、標本が小さいと P 値が小さく出やすい点に注意してください(t 検定より有意になりやすい)。",
                "The Wald z test is asymptotic: with small samples its P values tend to be too small (it reaches significance more easily than a t test).")]
    if failed:
        notes.append(tr(f"あてはめられなかった行: {'、'.join(failed)}。", f"Rows that could not be fitted: {', '.join(failed)}."))
    comps = [{"row": r[0], "a": r[1].split(" vs. ")[0], "b": control, "p": p} for r, p in zip(rows, adj)]
    if table.get("type", "column") == "column":
        for c in comps:
            del c["row"]
    return {"title": tr("Beta 回帰(割合の比較)", "Beta regression (comparing proportions)"), "sections": sections, "notes": notes,
            "methods": [f"statsmodels.othermod.betareg.BetaModel.from_formula('y ~ C(group)').fit() — {lib('statsmodels')}",
                        f"statsmodels.stats.multitest.multipletests(method='{DECISIONS[decision]}') — {lib('statsmodels')}" if DECISIONS[decision] else tr("多重比較の補正なし", "no correction for multiple comparisons")],
            "references": refs("betareg", "betareg_r", *{"holm-sidak": ["holm", "sidak"], "sidak": ["sidak"], "none": [], "fdr_tsbky": ["bky"], "fdr_bh": ["bh"], "fdr_by": ["by"]}[decision]),
            "comparisons": comps}
