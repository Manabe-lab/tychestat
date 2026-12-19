"""Analyses of tables entered as mean, SD (or SEM or %CV) and N ("error values calculated
elsewhere").

The tests offered for such data (unpaired t test, Welch's t test, ordinary and Welch one-way ANOVA
with their multiple comparisons, multiple t tests) depend on the data only through each group's
mean, SD and N. Each group is therefore replaced by N values that have exactly the entered mean and
SD (equally spaced, rescaled), and the ordinary analysis is run on them: every number comes from the
same library calls as for raw data, and equals the textbook summary-statistic formulas. Tests that
need the individual values (rank tests, paired tests, normality tests ...) are refused.
"""
from __future__ import annotations

import numpy as np

from .lang import tr
from .tables import TableError, is_summary, summary_cells

# analyses that can run on (reconstructed) mean / SD / N data, with the options they must use
NEEDS_N = {"two_group", "one_way", "multiple_t"}
OK_TESTS = {"two_group": {"unpaired_t", "welch_t"}, "one_way": {"anova", "welch"}}
# analyses that use the entered means as the data (curve fitting and the like)
MEANS_OK = {"linear_regression", "nonlinear", "auc", "smooth", "spline", "interpolate", "deming", "row_means", "correlation"}


def values_with(mean: float, sd: float, n: int) -> np.ndarray:
    """n values whose mean and SD (n - 1 in the denominator) are exactly `mean` and `sd`."""
    n = int(n)
    if n < 1:
        raise TableError(tr("N は 1 以上の整数にしてください。", "N must be a whole number of 1 or more."))
    if n == 1:
        return np.array([float(mean)])
    z = np.arange(n, dtype=float) - (n - 1) / 2
    z /= z.std(ddof=1)
    return float(mean) + float(sd) * z


def _cells_with_n(table: dict):
    sc = summary_cells(table)
    if table.get("yFormat") not in ("mean_sd_n", "mean_sem_n", "mean_cv_n"):
        raise TableError(tr("この解析には N が必要です。表の形式を「平均, SD, N」(または SEM, N / %CV, N)にしてください。",
                            "This analysis needs N. Enter the data as Mean, SD, N (or SEM, N / %CV, N)."))
    bad = sc[(sc["n"].isna()) | (sc["sd"].isna())]
    if len(bad):
        raise TableError(tr("SD(SEM / %CV)か N が空のセルがあります。", "Some cells have no SD (SEM / %CV) or no N."))
    if ((sc["n"] != sc["n"].round()) | (sc["n"] < 1)).any():
        raise TableError(tr("N は 1 以上の整数にしてください。", "N must be a whole number of 1 or more."))
    return sc


def to_raw(table: dict, kind: str, opt: dict) -> dict:
    """The table rebuilt from mean, SD and N, in the layout the analysis expects."""
    sc = _cells_with_n(table)
    groups = [str(g) for g in table.get("groups", [])]
    if kind in ("two_group", "one_way"):
        # Column analyses on a Grouped table entered as mean/SD/N use one row (by default the first)
        rows = sorted(sc["row"].unique())
        if not rows:
            raise TableError(tr("データがありません。", "There are no data."))
        row = opt.get("row")
        row = rows[0] if row is None or row not in rows else row
        cells = sc[sc["row"] == row]
        cols = {r["group"]: values_with(r["mean"], r["sd"], r["n"]) for _, r in cells.iterrows()}
        names = [g for g in groups if g in cols]
        n = max(len(v) for v in cols.values())
        return {"type": "column", "groups": names, "nrep": 1,
                "values": [[[repr(float(cols[g][i]))] if i < len(cols[g]) else [""] for g in names] for i in range(n)], "_row": row}
    if kind == "multiple_t":
        nrep = int(sc["n"].max())
        rows = sorted(sc["row"].unique())
        labels = table.get("rowLabels") or []
        vals = []
        for i in rows:
            line = []
            for g in groups:
                r = sc[(sc["row"] == i) & (sc["group"] == g)]
                v = values_with(r.iloc[0]["mean"], r.iloc[0]["sd"], r.iloc[0]["n"]) if len(r) else np.array([])
                line.append([repr(float(x)) for x in v] + [""] * (nrep - len(v)))
            vals.append(line)
        return {"type": "grouped", "groups": groups, "nrep": nrep, "rowLabels": [labels[i] if i < len(labels) else "" for i in rows], "values": vals}
    raise TableError(tr("この解析は、平均・SD・N で入力した表には使えません。", "This analysis is not available for data entered as mean, SD and N."))


def run(fn, kind: str, table: dict, opt: dict) -> dict:
    """Run an analysis on a table entered as mean and error, or refuse it."""
    if kind in NEEDS_N:
        if kind in OK_TESTS and opt.get("test", "unpaired_t" if kind == "two_group" else "anova") not in OK_TESTS[kind]:
            raise TableError(tr("平均・SD・N から計算できるのは、対応のない t 検定(Welch を含む)と通常/Welch の一元配置分散分析です。順位の検定・対応のある検定には生のデータが必要です。",
                                "From mean, SD and N only unpaired t tests (also Welch's) and ordinary / Welch one-way ANOVA can be computed. Rank tests and paired tests need the raw values."))
        if kind == "one_way" and opt.get("method") in ("dunn", "dunn_uncorrected"):
            raise TableError(tr("Dunn の検定には生のデータが必要です。", "Dunn's test needs the raw values."))
        if kind == "multiple_t" and opt.get("transform", "none") != "none":
            raise TableError(tr("logit 変換には生のデータが必要です。", "The logit transform needs the raw values."))
        if kind == "multiple_t" and opt.get("test", "unpaired") != "unpaired":
            # the rebuilt table no longer looks like a summary table, so the analysis itself cannot refuse this
            raise TableError(tr("平均・SD・N を入力した表では、対応のある検定とノンパラメトリック検定は使えません(どの値とどの値が対になるかは、平均・SD・N からは分かりません)。",
                                "Paired and nonparametric tests are not available for tables of mean, SD and N (which value pairs with which cannot be known from mean, SD and N)."))
        if kind == "one_way" and opt.get("lognormal"):
            raise TableError(tr("lognormal の分散分析には生のデータが必要です(対数にした値の平均と SD は、元の値の平均・SD・N からは決まりません)。",
                                "Lognormal ANOVA needs the raw values (the mean and SD of the logarithms are not determined by the mean, SD and N of the values)."))
        raw = to_raw(table, kind, opt)
        res = fn({k: v for k, v in raw.items() if k != "_row"}, opt)
        # the Brown-Forsythe test of equal SDs uses the individual values: not valid here (Bartlett's uses only the SDs)
        res["sections"] = [s for s in res.get("sections", []) if s.get("title") not in (tr("Brown-Forsythe 検定", "Brown-Forsythe test"),)]
        where = ""
        if "_row" in raw:
            labels = table.get("rowLabels") or []
            lab = labels[raw["_row"]] if raw["_row"] < len(labels) and str(labels[raw["_row"]]).strip() else tr(f"行 {raw['_row'] + 1}", f"row {raw['_row'] + 1}")
            where = tr(f"(「{lab}」の行)", f" (the row '{lab}')")
        res.setdefault("notes", []).insert(0, tr(
            f"入力された平均・SD・N{where}から計算しました。この検定は各群の平均・SD・N だけで決まるため、生のデータでの結果と同じになります(計算は、ちょうどその平均・SD を持つ N 個の値で行っています)。",
            f"Computed from the entered mean, SD and N{where}. This test depends only on each group's mean, SD and N, so the results equal those from the raw data (it is computed on N values with exactly that mean and SD)."))
        return res
    if kind in MEANS_OK:
        res = fn(table, opt)
        res.setdefault("notes", []).insert(0, tr("入力された平均をデータとして使いました(SD などの誤差は使っていません)。",
                                                   "The entered means were used as the data (the error values were not used)."))
        return res
    raise TableError(tr("この解析は、平均と誤差で入力した表には使えません。生のデータ(反復値)が必要です。",
                        "This analysis is not available for data entered as mean and error; it needs the raw (replicate) values."))
