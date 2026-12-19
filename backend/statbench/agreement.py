"""Agreement between raters or repeated measurements: intraclass correlation, Cohen's kappa and
Fleiss' kappa. Every number comes from pingouin or statsmodels; this module only arranges the
table for the library and lays out what it returns.

ICC and Fleiss' kappa read a table with one subject per row and one rater (or repeated
measurement) per column: a Column table or a Multiple variables table. Cohen's kappa reads a square
Contingency table of counts (rows = rater 1, columns = rater 2, same categories in the same order).
"""
from __future__ import annotations

import contextlib
import threading

import numpy as np
import pandas as pd
import pingouin as pg
from statsmodels.stats import inter_rater

from .lang import tr
from .result import lib, section
from .tables import TableError, to_long

REFS = {
    "shrout": "Shrout PE, Fleiss JL (1979) Intraclass correlations: uses in assessing rater reliability. Psychol Bull 86:420-428.",
    "mcgraw": "McGraw KO, Wong SP (1996) Forming inferences about some intraclass correlation coefficients. Psychol Methods 1:30-46.",
    "pingouin": "Vallat R (2018) Pingouin: statistics in Python. J Open Source Softw 3(31):1026.",
    "cohen": "Cohen J (1960) A coefficient of agreement for nominal scales. Educ Psychol Meas 20:37-46.",
    "cohen_w": "Cohen J (1968) Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. Psychol Bull 70:213-220.",
    "fce": "Fleiss JL, Cohen J, Everitt BS (1969) Large sample standard errors of kappa and weighted kappa. Psychol Bull 72:323-327.",
    "fleiss": "Fleiss JL (1971) Measuring nominal scale agreement among many raters. Psychol Bull 76:378-382.",
    "randolph": "Randolph JJ (2005) Free-marginal multirater kappa (multirater K[free]): an alternative to Fleiss' fixed-marginal multirater kappa. Joensuu Learning and Instruction Symposium 2005.",
}
ITEM, VAL = ("項目", "Item"), ("値", "Value")


def ratings_frame(table: dict) -> pd.DataFrame:
    """Subjects (rows) x raters (columns) as the table holds them; rows without any value are left out.
    A Multiple variables table may hold text (categories); a Column table holds numbers."""
    if table.get("type") == "multiple":
        from .correlation import mv_frame
        return mv_frame(table)
    df = to_long(table)
    names = [str(g) for g in table.get("groups", []) if (df["group"] == str(g)).any()]
    if not names:
        raise TableError(tr("データがありません。", "There are no data."))
    return df.pivot_table(index="row", columns="group", values="value", aggfunc="first").reindex(columns=names)


# ------------------------------------------------------------------------------ intraclass correlation
# pingouin's label -> (the name in Shrout & Fleiss 1979, model, what it measures, of what)
ICC_FORMS = {
    "ICC(1,1)": ("ICC(1,1)", ("一元配置・変量", "One-way random"), ("絶対一致", "absolute agreement"), ("1 回の測定", "single measurement")),
    "ICC(A,1)": ("ICC(2,1)", ("二元配置・変量", "Two-way random"), ("絶対一致", "absolute agreement"), ("1 回の測定", "single measurement")),
    "ICC(C,1)": ("ICC(3,1)", ("二元配置・混合", "Two-way mixed"), ("一貫性", "consistency"), ("1 回の測定", "single measurement")),
    "ICC(1,k)": ("ICC(1,k)", ("一元配置・変量", "One-way random"), ("絶対一致", "absolute agreement"), ("k 回の平均", "mean of k measurements")),
    "ICC(A,k)": ("ICC(2,k)", ("二元配置・変量", "Two-way random"), ("絶対一致", "absolute agreement"), ("k 回の平均", "mean of k measurements")),
    "ICC(C,k)": ("ICC(3,k)", ("二元配置・混合", "Two-way mixed"), ("一貫性", "consistency"), ("k 回の平均", "mean of k measurements")),
}


_OPTION_LOCK = threading.Lock()


@contextlib.contextmanager
def _full_precision_ci():
    """pingouin rounds the confidence limits to two decimals by default (pingouin.options
    'round.column.CI95' = 2); the limits are wanted as computed."""
    with _OPTION_LOCK:
        old = pg.options.get("round.column.CI95")
        pg.options["round.column.CI95"] = None
        try:
            yield
        finally:
            pg.options["round.column.CI95"] = old


def icc(table: dict, opt: dict) -> dict:
    wide = ratings_frame(table)
    bad = [str(c) for c in wide.columns if wide[c].dtype.kind not in "fiu"]
    if bad:
        raise TableError(tr(f"級内相関係数には数値が必要です。数値でない列: {', '.join(bad)}", f"The intraclass correlation needs numbers. Not numeric: {', '.join(bad)}"))
    if wide.shape[1] < 2:
        raise TableError(tr("評価者(または繰り返しの測定)の列が 2 つ以上必要です。", "At least two columns (raters or repeated measurements) are needed."))
    missing = opt.get("missing") or "raise"
    if missing not in ("raise", "omit"):
        missing = "raise"
    n_all = len(wide)
    n_incomplete = int(wide.isna().any(axis=1).sum())
    if n_incomplete and missing == "raise":
        raise TableError(tr(
            f"欠損値のある行(個体)が {n_incomplete} 行あります。pingouin.intraclass_corr は既定(nan_policy='raise')では欠損のあるデータを計算しません。"
            "パラメータで「欠損のある個体を除いて計算する」を選ぶと、その行を除いて計算します。",
            f"{n_incomplete} row(s) (subjects) have a missing value. pingouin.intraclass_corr does not compute with missing values by default (nan_policy='raise'). "
            "Choose \"Exclude subjects with a missing value\" in the parameters to compute without those rows."))
    if n_all - n_incomplete < 2:
        raise TableError(tr("すべての列に値のある行(個体)が 2 つ以上必要です。", "At least two rows (subjects) with a value in every column are needed."))
    long = wide.reset_index(names="subject").melt(id_vars="subject", var_name="rater", value_name="rating").dropna()  # one line per rating
    try:
        with _full_precision_ci():
            res = pg.intraclass_corr(data=long, targets="subject", raters="rater", ratings="rating", nan_policy=missing)
    except (ValueError, AssertionError) as e:
        raise TableError(tr(f"級内相関係数を計算できませんでした: {e}", f"The intraclass correlation could not be computed: {e}")) from e
    rows = []
    for _, r in res.iterrows():
        sf, model, what, unit = ICC_FORMS.get(str(r["Type"]), (str(r["Type"]), ("", ""), ("", ""), ("", "")))
        lo, hi = (float(v) for v in r["CI95"])
        rows.append([str(r["Type"]), sf, f"{tr(*model)}, {tr(*what)}, {tr(*unit)}", float(r["ICC"]), float(r["F"]), int(r["df1"]), int(r["df2"]), float(r["pval"]), lo, hi])
    main = section(tr("級内相関係数", "Intraclass correlation coefficients"),
                   [tr("型 (McGraw & Wong)", "Type (McGraw & Wong)"), tr("Shrout & Fleiss の名前", "Shrout & Fleiss name"), tr("モデルと定義", "Model and definition"), "ICC", "F", "df1", "df2",
                    tr("P 値", "P value"), tr("95% 信頼区間 下限", "95% CI lower"), tr("95% 信頼区間 上限", "95% CI upper")], rows)
    data = section(tr("解析したデータ", "Data analyzed"), [tr(*ITEM), tr(*VAL)], [
        [tr("個体の数(行)", "Number of subjects (rows)"), n_all - n_incomplete],
        [tr("評価者・測定の数 k(列)", "Number of raters / measurements k (columns)"), int(wide.shape[1])],
        [tr("欠損のため除いた個体", "Subjects excluded for a missing value"), n_incomplete]])
    notes = [
        tr("どの型を使うか: 個体ごとに評価者が違う(評価者を区別できない)なら ICC(1,1)。全員を同じ評価者が評価し、評価者を母集団からの無作為な標本とみなして値そのものの一致(絶対一致)を見るなら ICC(A,1) = ICC(2,1)。"
           "同じ評価者だけを対象とし、評価者ごとの系統的なずれを無視して順位づけの一貫性を見るなら ICC(C,1) = ICC(3,1)。",
           "Which form: ICC(1,1) when each subject is rated by different raters (raters cannot be told apart). ICC(A,1) = ICC(2,1) when the same raters rate every subject, the raters are seen as a random sample of raters, "
           "and the values themselves should agree (absolute agreement). ICC(C,1) = ICC(3,1) when these raters are the only ones of interest and a constant offset between raters does not matter (consistency)."),
        tr("(1,1)・(A,1)・(C,1) は 1 回の測定(1 人の評価者)の信頼性、(1,k)・(A,k)・(C,k) は k 回の測定(k 人の評価者)の平均を使う場合の信頼性です。",
           "(1,1), (A,1) and (C,1) give the reliability of a single measurement (one rater); (1,k), (A,k) and (C,k) give the reliability of the mean of the k measurements (k raters)."),
        tr("F 検定は H0: ICC = 0 の検定です。信頼区間は 95% です(pingouin.intraclass_corr は 95% で固定)。pingouin は既定で信頼限界を小数 2 桁に丸めますが、ここでは丸めずに表示します。",
           "The F test is the test of H0: ICC = 0. The confidence intervals are 95% intervals (fixed at 95% in pingouin.intraclass_corr). pingouin rounds the limits to two decimals by default; they are shown here unrounded."),
        (tr(f"欠損値: nan_policy='omit'。欠損値が 1 つでもある個体(行)は pingouin がすべて除いて計算します(リストワイズ除去)。{n_incomplete} 行を除きました。",
            f"Missing values: nan_policy='omit'. pingouin leaves out every subject (row) with any missing value (listwise deletion); {n_incomplete} row(s) were left out.")
         if missing == "omit" else
         tr("欠損値: nan_policy='raise'(pingouin の既定)。欠損値があると計算しません。このデータに欠損値はありません。",
            "Missing values: nan_policy='raise' (pingouin's default): nothing is computed when a value is missing. These data have none.")),
    ]
    return {"title": tr("級内相関係数 (ICC)", "Intraclass correlation (ICC)"), "sections": [main, data], "notes": notes,
            "methods": [f"pingouin.intraclass_corr(nan_policy={missing!r}); pingouin.options['round.column.CI95'] = None — {lib('pingouin')}"],
            "references": [REFS["shrout"], REFS["mcgraw"], REFS["pingouin"]]}


# ------------------------------------------------------------------------------ Cohen's kappa
KAPPA_WEIGHTS = {"none": None, "linear": "linear", "quadratic": "quadratic"}


def _square_counts(table: dict):
    from .contingency import count_frame
    m, rows, cols = count_frame(table)
    if m.shape[0] != m.shape[1] or m.shape[0] < 2:
        raise TableError(tr(f"Cohen の κ には正方形の表が必要です(行 = 評価者 1、列 = 評価者 2、同じカテゴリを同じ順に)。いまは {m.shape[0]} 行 × {m.shape[1]} 列です。",
                            f"Cohen's kappa needs a square table (rows = rater 1, columns = rater 2, the same categories in the same order). This table has {m.shape[0]} rows and {m.shape[1]} columns."))
    if (m < 0).any() or not np.all(m == np.round(m)):
        raise TableError(tr("表の値は 0 以上の整数(人数・個数)にしてください。", "The table must hold counts (whole numbers, 0 or more)."))
    if m.sum() < 2:
        raise TableError(tr("データがありません。", "There are no data."))
    return np.asarray(m, int), rows, cols


def cohen_kappa(table: dict, opt: dict) -> dict:
    m, rows, cols = _square_counts(table)
    w = opt.get("weights") or "none"
    if w not in KAPPA_WEIGHTS:
        w = "none"
    res = inter_rater.cohens_kappa(m, wt=KAPPA_WEIGHTS[w]) if KAPPA_WEIGHTS[w] else inter_rater.cohens_kappa(m)
    wname = {"none": tr("重みなし", "Unweighted"), "linear": tr("線形の重み", "Linear weights"), "quadratic": tr("2 次の重み", "Quadratic weights")}[w]
    main = section(tr("Cohen の κ", "Cohen's kappa"), [tr(*ITEM), tr(*VAL)], [
        [tr("重み", "Weights"), wname],
        ["κ (kappa)", float(res.kappa)],
        [tr("標準誤差", "Standard error"), float(res.std_kappa)],
        [tr("95% 信頼区間 下限", "95% CI lower"), float(res.kappa_low)],
        [tr("95% 信頼区間 上限", "95% CI upper"), float(res.kappa_upp)],
        [tr("H0: κ = 0 のもとでの標準誤差", "Standard error under H0: kappa = 0"), float(res.std_kappa0)],
        ["z", float(res.z_value)],
        [tr("P 値(両側)", "P value (two-sided)"), float(res.pvalue_two_sided)],
        [tr("P 値(片側、κ > 0)", "P value (one-sided, kappa > 0)"), float(res.pvalue_one_sided)],
        [tr("周辺度数のもとでの κ の最大値", "Maximum kappa given the marginal totals"), float(res.kappa_max)],
    ])
    data = section(tr("解析したデータ", "Data analyzed"), [tr(*ITEM), tr(*VAL)], [
        [tr("カテゴリの数", "Number of categories"), int(m.shape[0])],
        [tr("対象の数(表の合計)", "Number of subjects (table total)"), int(m.sum())]])
    notes = [
        tr("行が評価者 1、列が評価者 2 の判定です。行と列のカテゴリは同じ順に並んでいるものとして計算します(表の対角が一致)。",
           "Rows are the ratings of rater 1 and columns those of rater 2. The categories are taken to be in the same order in rows and columns (the diagonal holds the agreements)."),
        tr("信頼区間は κ ± 1.96 × 標準誤差の 95% 区間(statsmodels の KappaResults、95% で固定)。z 検定は H0: κ = 0 のもとでの標準誤差を使います。",
           "The CI is the 95% interval kappa ± 1.96 standard errors as returned by statsmodels' KappaResults (fixed at 95%). The z test uses the standard error under H0: kappa = 0."),
    ]
    if w != "none":
        notes.append(tr(f"{wname}: カテゴリは表の順に並んだ等間隔の順序尺度(0, 1, 2, …)として扱います。線形は |i − j|、2 次は (i − j)² に比例する不一致の重みです。カテゴリに順序がなければ重みなしを使ってください。",
                        f"{wname}: the categories are treated as ordered and equally spaced in the order of the table (scores 0, 1, 2, ...). Disagreement weights are proportional to |i - j| (linear) or (i - j)² (quadratic). Use the unweighted kappa for categories without an order."))
    refs = [REFS["cohen"]] + ([REFS["cohen_w"]] if w != "none" else []) + [REFS["fce"]]
    call = "statsmodels.stats.inter_rater.cohens_kappa" + (f"(wt={KAPPA_WEIGHTS[w]!r})" if KAPPA_WEIGHTS[w] else "")
    return {"title": tr(f"Cohen の κ({wname})", f"Cohen's kappa ({wname.lower()})"), "sections": [main, data], "notes": notes,
            "methods": [f"{call} — {lib('statsmodels')}"], "references": refs}


# ------------------------------------------------------------------------------ Fleiss' kappa
def category_codes(wide: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Subjects x raters as whole-number category codes (the order of first appearance), -1 for a blank."""
    def label(v):
        if isinstance(v, (int, float, np.integer, np.floating)):
            return str(int(v)) if float(v).is_integer() else repr(float(v))
        return str(v)
    vals = [[None if pd.isna(v) else label(v) for v in wide[c].tolist()] for c in wide.columns]
    levels = list(dict.fromkeys(v for col in vals for v in col if v is not None))
    code = {v: i for i, v in enumerate(levels)}
    return np.array([[-1 if v is None else code[v] for v in col] for col in vals], int).T, levels


def fleiss_kappa(table: dict, opt: dict) -> dict:
    wide = ratings_frame(table)
    if wide.shape[1] < 2:
        raise TableError(tr("評価者の列が 2 つ以上必要です。", "At least two columns (raters) are needed."))
    codes, levels = category_codes(wide)
    incomplete = (codes < 0).any(axis=1)
    n_incomplete = int(incomplete.sum())
    missing = opt.get("missing") or "raise"
    if n_incomplete and missing != "omit":
        raise TableError(tr(
            f"判定の欠けている行(対象)が {n_incomplete} 行あります。Fleiss の κ(statsmodels.stats.inter_rater.fleiss_kappa)は、すべての対象が同じ数の判定を受けていることを前提にします。"
            "パラメータで「欠損のある対象を除いて計算する」を選ぶと、その行を除いて計算します。",
            f"{n_incomplete} row(s) (subjects) lack a rating. Fleiss' kappa (statsmodels.stats.inter_rater.fleiss_kappa) requires the same number of ratings for every subject. "
            "Choose \"Exclude subjects with a missing value\" in the parameters to compute without those rows."))
    codes = codes[~incomplete]
    if len(codes) < 2:
        raise TableError(tr("すべての列に値のある行(対象)が 2 つ以上必要です。", "At least two rows (subjects) with a value in every column are needed."))
    method = "randolph" if opt.get("method") == "randolph" else "fleiss"
    counts, cats = inter_rater.aggregate_raters(codes)  # subjects x categories: how many raters chose each category
    if counts.shape[1] < 2:
        raise TableError(tr("すべての判定が同じカテゴリです。κ を計算できません。", "Every rating is the same category: kappa cannot be computed."))
    kappa = float(inter_rater.fleiss_kappa(counts, method=method))
    mname = tr("Fleiss(周辺度数を固定)", "Fleiss (fixed marginals)") if method == "fleiss" else tr("Randolph(周辺度数を固定しない)", "Randolph (free marginals)")
    main = section(tr("Fleiss の κ", "Fleiss' kappa"), [tr(*ITEM), tr(*VAL)], [
        [tr("方法", "Method"), mname],
        ["κ (kappa)", kappa],
        [tr("対象の数(行)", "Number of subjects (rows)"), int(len(codes))],
        [tr("評価者の数(列)", "Number of raters (columns)"), int(codes.shape[1])],
        [tr("カテゴリの数", "Number of categories"), int(counts.shape[1])],
        [tr("カテゴリ", "Categories"), ", ".join(levels[int(c)] for c in cats)],
        [tr("欠損のため除いた対象", "Subjects excluded for a missing value"), n_incomplete]])
    notes = [
        tr("1 行が 1 つの対象、1 列が 1 人の評価者で、セルの値はカテゴリ(数値のコードまたは文字)です。値は名義尺度として扱い、同じ値を同じカテゴリとみなします。",
           "One row per subject, one column per rater; a cell holds the category (a numeric code or text). The values are treated as nominal: equal values are the same category."),
        tr("statsmodels は κ の値だけを返します。標準誤差・信頼区間・検定は statsmodels にないため出しません。",
           "statsmodels returns only the value of kappa. A standard error, confidence interval and test are not in statsmodels, so none is reported."),
        (tr("Fleiss の方法: 偶然の一致を、全評価者を合わせたカテゴリの割合から求めます。評価者が 2 人のときも Cohen の κ とは一致しません(Scott の π に相当)。",
            "Fleiss' method: chance agreement comes from the category proportions pooled over all raters. With two raters it is not Cohen's kappa (it corresponds to Scott's pi).")
         if method == "fleiss" else
         tr("Randolph の方法: 偶然の一致を 1 / カテゴリ数とします(評価者がカテゴリの割合を決められていない場合)。",
            "Randolph's method: chance agreement is 1 / number of categories (raters are not bound to given category proportions).")),
    ]
    if n_incomplete:
        notes.append(tr(f"欠損値: 判定が 1 つでも欠けている対象(行){n_incomplete} 行を除いて計算しました。", f"Missing values: {n_incomplete} subject(s) (rows) lacking a rating were left out."))
    return {"title": tr("Fleiss の κ", "Fleiss' kappa") if method == "fleiss" else tr("Randolph の κ(複数の評価者)", "Randolph's multirater kappa"), "sections": [main], "notes": notes,
            "methods": [f"statsmodels.stats.inter_rater.aggregate_raters + fleiss_kappa(method={method!r}) — {lib('statsmodels')}"],
            "references": [REFS["fleiss"]] + ([REFS["randolph"]] if method == "randolph" else [])}
