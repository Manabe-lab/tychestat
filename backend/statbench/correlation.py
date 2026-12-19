"""Correlation (XY, Column and Multiple-variables tables) and the analyses of Multiple-variables
tables: multiple linear regression and multiple logistic regression.

scipy.stats.pearsonr / spearmanr, statsmodels OLS / Logit / variance_inflation_factor,
sklearn.metrics.roc_auc_score.
"""
from __future__ import annotations

import math
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .column import conf_of, pct, yes_no
from .lang import tr
from .result import lib, section, stars
from .tables import TableError, to_long

REFS = {
    "pearson": "Pearson K (1896) Mathematical contributions to the theory of evolution. III. Regression, heredity, and panmixia. Philos Trans R Soc Lond A 187:253-318.",
    "fisher_z": "Fisher RA (1921) On the 'probable error' of a coefficient of correlation deduced from a small sample. Metron 1:3-32.",
    "spearman": "Spearman C (1904) The proof and measurement of association between two things. Am J Psychol 15:72-101.",
    "ols": "Draper NR, Smith H (1998) Applied Regression Analysis, 3rd ed. Wiley, New York.",
    "logistic": "Hosmer DW, Lemeshow S, Sturdivant RX (2013) Applied Logistic Regression, 3rd ed. Wiley, Hoboken.",
    "tjur": "Tjur T (2009) Coefficients of determination in logistic regression models - a new proposal: the coefficient of discrimination. Am Stat 63:366-372.",
}
_EXACT_SPEARMAN = 9  # exact P by enumerating every ordering up to this n (9! = 362,880)


def wide(table: dict) -> pd.DataFrame:
    """One column per variable (data set), one row per subject; XY tables get the X column first."""
    df = to_long(table)
    if table.get("type") == "xy":
        if int(table.get("nrep", 1) or 1) > 1:
            df = df.groupby(["row", "group"], as_index=False).agg(value=("value", "mean"), x=("x", "first"))
        w = df.pivot_table(index="row", columns="group", values="value", aggfunc="first")
        x = df.groupby("row")["x"].first()
        w.insert(0, "X", x)
    else:
        w = df.pivot_table(index="row", columns="group", values="value", aggfunc="first")
    order = (["X"] if table.get("type") == "xy" else []) + [str(g) for g in table.get("groups", []) if str(g) in w.columns]
    return w[order]


def _pair(x, y, method: str, conf: float, one_sided: bool):
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return None
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": n, "degenerate": True}
    alt = "two-sided"
    if method == "pearson":
        r = stats.pearsonr(x, y)
        if one_sided:
            alt = "greater" if r.statistic > 0 else "less"
            r1 = stats.pearsonr(x, y, alternative=alt)
            p = float(r1.pvalue)
        else:
            p = float(r.pvalue)
        ci = r.confidence_interval(confidence_level=conf)
        return {"n": n, "r": float(r.statistic), "lo": float(ci.low), "hi": float(ci.high), "p": p, "exact": None}
    rho = stats.spearmanr(x, y)
    alt = ("greater" if rho.statistic > 0 else "less") if one_sided else "two-sided"
    if n <= _EXACT_SPEARMAN:
        # every ordering of x against the fixed y (the form scipy's documentation uses for correlation)
        res = stats.permutation_test((x,), lambda a: stats.spearmanr(a, y).statistic, permutation_type="pairings",
                                     alternative=alt, n_resamples=np.inf)
        return {"n": n, "r": float(rho.statistic), "p": float(res.pvalue), "exact": True}
    p = float(stats.spearmanr(x, y, alternative=alt).pvalue)
    return {"n": n, "r": float(rho.statistic), "p": p, "exact": False}


def correlation(table: dict, opt: dict) -> dict:
    w = wide(table)
    if w.shape[1] < 2:
        raise TableError(tr("相関には 2 つ以上の列(変数)が必要です。", "Correlation needs at least two columns (variables)."))
    method = opt.get("method", "pearson")
    conf = conf_of(opt)
    one_sided = opt.get("tails") == "one"
    which = opt.get("pairs", "matrix" if table.get("type") != "xy" else "control")
    cols = list(w.columns)
    if table.get("type") == "xy":
        which = "control"
        control = "X"
    else:
        control = opt.get("control") if opt.get("control") in cols else cols[0]
    if which == "two":
        a, b = opt.get("a") if opt.get("a") in cols else cols[0], opt.get("b") if opt.get("b") in cols else cols[1]
        pairs = [(a, b)]
    elif which == "control":
        pairs = [(control, c) for c in cols if c != control]
    else:
        pairs = list(combinations(cols, 2))
    notes, methods = [], []
    if opt.get("complete_rows"):  # drop every row with a missing value, so every coefficient uses the same rows
        used = sorted({c for p_ in pairs for c in p_})
        n0 = len(w)
        w = w[used].dropna()
        notes.append(tr(f"欠損のある行を除き、すべての係数を同じ {len(w)} 行から計算しています(除いた行: {n0 - len(w)})。", f"Rows with a missing value were removed, so every coefficient uses the same {len(w)} rows ({n0 - len(w)} removed)."))
    res = {(a, b): _pair(w[a].to_numpy(float), w[b].to_numpy(float), method, conf, one_sided and which != "matrix") for a, b in pairs}
    rname = "r" if method == "pearson" else tr("Spearman の r", "Spearman r")
    if method == "pearson":
        methods.append(f"scipy.stats.pearsonr (CI: confidence_interval, Fisher z) — {lib('scipy')}")
        refs_ = [REFS["pearson"], REFS["fisher_z"]]
    else:
        methods.append(f"scipy.stats.spearmanr; exact P for n ≤ {_EXACT_SPEARMAN}: scipy.stats.permutation_test — {lib('scipy')}")
        refs_ = [REFS["spearman"]]
        notes.append(tr(f"Spearman の P 値は、n ≤ {_EXACT_SPEARMAN} では全並べ替えによる正確値、それより大きいと t 分布による近似です。Spearman の r の信頼区間は、計算できる Python のライブラリがないため出しません。",
                        f"Spearman P values are exact (every ordering) for n ≤ {_EXACT_SPEARMAN} and from the t approximation above that. No CI is given for Spearman r: no Python library computes one."))
    if any(v and v.get("degenerate") for v in res.values()):
        notes.append(tr("値がすべて同じ列があり、その組の相関は計算できません。", "A column has identical values, so its correlation cannot be computed."))
    sections = []
    if which == "matrix":
        def grid(key, fmt=float):
            rows = []
            for a in cols:
                row = [a]
                for b in cols:
                    if a == b:
                        row.append(1.0 if key == "r" else None)
                        continue
                    v = res.get((a, b)) or res.get((b, a))
                    row.append(None if not v or v.get("degenerate") else v[key] if key != "n" else v["n"])
                rows.append(row)
            return rows
        sections.append(section(tr(f"相関係数 ({rname})", f"Correlation ({rname})"), ["", *cols], grid("r")))
        s_p = section(tr("P 値(両側、補正なし)", "P values (two-tailed, uncorrected)"), ["", *cols], grid("p"))
        s_n = section(tr("XY の組の数", "Number of XY pairs"), ["", *cols], grid("n"))
        s_p["tab"], s_n["tab"] = tr("P 値", "P values"), tr("組の数", "Number of XY pairs")
        sections += [s_p, s_n]
        rmat = [[(1.0 if v is None and i == j else v) for j, v in enumerate(row[1:])] for i, row in enumerate(grid("r"))]
        heat = {"type": "heatmap", "matrix": [[float("nan") if v is None else float(v) for v in row] for row in rmat], "rows": cols, "cols": cols, "rowLinkage": None, "colLinkage": None}
        graph = {"table": heat, "spec": {"legend": True, "vmin": -1, "vmax": 1, "annotate": True, "keepOrder": True, "cmap": "RdBu_r"}}
        notes.append(tr("相関行列は、各組で両方に値のある行だけを使います。P 値は両側で、多重比較の補正はしていません。",
                        "Each pair uses the rows with values in both columns. P values are two-tailed and not corrected for multiple comparisons."))
    else:
        head = [""] + [f"{a} vs. {b}" for a, b in pairs]
        lab = [rname] + ([tr(f"{pct(conf)} 信頼区間", f"{pct(conf)} confidence interval"), tr("R²", "R squared")] if method == "pearson" else []) + [
            tr("P 値", "P value"), tr("P 値の要約", "P value summary"), tr("有意な相関あり (alpha=0.05)?", "Significant? (alpha = 0.05)"),
            tr("片側 / 両側?", "One- or two-tailed P value?")] + ([tr("正確な P 値か近似か?", "Exact or approximate P value?")] if method == "spearman" else []) + [tr("XY の組の数", "Number of XY pairs")]
        body = [[x] for x in lab]
        for k in pairs:
            v = res[k]
            if v is None or v.get("degenerate"):
                vals = [None] * (len(lab) - 1) + [v["n"] if v else None]
            else:
                vals = [v["r"]] + ([f"{v['lo']:.4g} {tr('〜', 'to')} {v['hi']:.4g}", v["r"] ** 2] if method == "pearson" else []) + [
                    v["p"], stars(v["p"]), yes_no(v["p"] < 0.05), tr("片側", "One-tailed") if one_sided else tr("両側", "Two-tailed")] + (
                    [tr("正確", "Exact") if v["exact"] else tr("近似", "Approximate")] if method == "spearman" else []) + [v["n"]]
            for row, x in zip(body, vals):
                row.append(x)
        sections.append(section(tr("相関", "Correlation"), head, body))
        if one_sided:
            notes.append(tr("片側 P 値は、相関が観測した向き(正または負)を予測していた場合の値です。", "One-tailed P values assume the observed sign of the correlation was predicted."))
    out = {"title": tr("相関", "Correlation"), "sections": sections, "notes": notes, "methods": methods, "references": refs_}
    if which == "matrix":
        out["graph"] = graph  # heat map of the correlation matrix
    if opt.get("bayes"):  # Bayes factors of the correlations: an added section, no other number changes
        from . import estimation
        estimation.correlation_bayes(out, res, pairs, cols, which == "matrix", method, opt)
    return out


# ------------------------------------------------------------------------------ multiple variables
def mv_frame(table: dict, categorical=()) -> pd.DataFrame:
    """A Multiple-variables table with its variable types: a column whose values are not all
    numbers is categorical (levels in the order they first appear); a numeric column can be made
    categorical by naming it in `categorical`. Rows are the table rows; blank cells are missing."""
    from .tables import _num
    groups = [str(g) for g in table.get("groups", [])]
    vals = table.get("values", [])
    cols = {}
    for j, g in enumerate(groups):
        raw = []
        for row in vals:
            cell = row[j] if j < len(row) else []
            v = cell[0] if cell else None
            v = None if v is None or str(v).strip() == "" or str(v).strip().endswith("*") else str(v).strip() if not isinstance(v, (int, float)) else v
            raw.append(v)
        nums = [_num(v) if v is not None else None for v in raw]
        is_text = any(v is not None and n is None for v, n in zip(raw, nums))
        if is_text or g in set(categorical):
            def name(v):  # whole numbers without a decimal point, other numbers in full ("%g" would merge 1000001 and 1000002)
                n = float(_num(v))
                return str(int(n)) if n.is_integer() and abs(n) < 1e15 else repr(n)
            labels = [None if v is None else (str(v) if is_text else name(v)) for v in raw]
            levels = list(dict.fromkeys(x for x in labels if x is not None))
            cols[g] = pd.Categorical(labels, categories=levels)
        else:
            cols[g] = pd.array(nums, dtype="Float64").astype(float)
    df = pd.DataFrame(cols)
    keep = df.notna().any(axis=1)
    return df[keep]


def expand_categorical(d: pd.DataFrame, xs: list[str], rule: str = "first") -> tuple[pd.DataFrame, list[str], dict]:
    """Dummy (indicator) coding of the categorical predictors with the first level as the reference
    (the default). Returns the frame with the indicator columns, the predictor column names
    and {variable: reference level}."""
    out, names, ref = d.copy(), [], {}
    for x in xs:
        if isinstance(d[x].dtype, pd.CategoricalDtype):
            levels = [lv for lv in d[x].cat.categories if (d[x] == lv).any()]
            if len(levels) < 2:
                raise TableError(tr(f"カテゴリ変数「{x}」の水準が 1 つしかありません。", f"The categorical variable '{x}' has only one level."))
            counts = {lv: int((d[x] == lv).sum()) for lv in levels}
            pick = {"first": levels[0], "last": levels[-1], "most": max(levels, key=lambda lv: (counts[lv], -levels.index(lv))),
                    "least": min(levels, key=lambda lv: (counts[lv], levels.index(lv)))}.get(rule, levels[0])  # rules for the reference level
            ref[x] = pick
            for lv in [lv for lv in levels if lv != pick]:
                col = f"{x}[{lv}]"
                out[col] = (d[x] == lv).astype(float)
                names.append(col)
            out = out.drop(columns=[x])
        else:
            names.append(x)
    return out, names, ref


def _design(table: dict, opt: dict):
    w = mv_frame(table, opt.get("categorical") or ())
    cols = list(w.columns)
    y = opt.get("y") if opt.get("y") in cols else cols[0]
    xs = [c for c in (opt.get("x") or [c for c in cols if c != y]) if c in cols and c != y]
    if not xs:
        raise TableError(tr("独立変数(X)を 1 つ以上選んでください。", "Choose at least one independent variable (X)."))
    if isinstance(w[y].dtype, pd.CategoricalDtype):
        raise TableError(tr(f"従属変数(Y)「{y}」が数値ではありません。", f"The dependent variable (Y) '{y}' is not numeric."))
    d = w[[y, *xs]].dropna()
    for v, how in (opt.get("transforms") or {}).items():  # log10 / ln transforms of variables in the model
        if v in d.columns and how in ("log10", "ln") and not isinstance(d[v].dtype, pd.CategoricalDtype):
            if (d[v] <= 0).any():
                raise TableError(tr(f"「{v}」に 0 以下の値があるため、対数に変換できません。", f"'{v}' has zero or negative values and cannot be log-transformed."))
            d[v] = np.log10(d[v]) if how == "log10" else np.log(d[v])
            d = d.rename(columns={v: f"{how}({v})"})
            if v == y:
                y = f"{how}({v})"
            xs = [f"{how}({v})" if x == v else x for x in xs]
    d, xs, ref = expand_categorical(d, xs, opt.get("ref_rule", "first"))
    if len(d) <= len(xs) + 1:
        raise TableError(tr("欠損のない行の数が、推定するパラメータの数より多い必要があります。", "There must be more complete rows than parameters to estimate."))
    d.attrs["reference"] = ref
    return d, y, xs


def _reference_note(d) -> list[str]:
    ref = d.attrs.get("reference") or {}
    if not ref:
        return []
    lst = "、".join(f"{k} = {v}" for k, v in ref.items())
    lst_en = ", ".join(f"{k} = {v}" for k, v in ref.items())
    return [tr(f"カテゴリ変数はダミー変数にしています。参照水準: {lst}。係数「変数[水準]」は参照水準との差です。",
               f"Categorical variables are dummy coded. Reference levels: {lst_en}. A coefficient 'variable[level]' is the difference from the reference level.")]


def check_rank(X) -> None:
    """Refuse a design whose columns do not determine the coefficients (collinear predictors or units too far apart)."""
    Xa = np.asarray(X, float)
    if np.linalg.matrix_rank(Xa) < X.shape[1]:  # the rank test statsmodels itself applies (its df and SEs follow that rank)
        norm = np.linalg.norm(Xa, axis=0)
        unit = Xa / np.where(norm > 0, norm, 1.0)  # every column scaled to length 1: the units no longer matter
        if np.all(norm > 0) and np.linalg.matrix_rank(unit) == X.shape[1]:
            big, small = (tr("切片", "the intercept") if c == "const" else c for c in (X.columns[int(np.argmax(norm))], X.columns[int(np.argmin(norm))]))
            raise TableError(tr(f"変数どうしの値の桁が離れすぎていて(「{big}」と「{small}」で約 {norm.max() / norm.min():.1g} 倍)、倍精度では係数と標準誤差を正しく計算できないため、結果を出しません。"
                                f"変数は互いに一次従属ではありません(桁をそろえたときの条件数 {np.linalg.cond(unit):.3g})。単位を変えて桁をそろえてください"
                                "(例: mol/L を nmol/L に、個数を 10⁶ 個の単位に)。多項式なら X から平均を引いてからべき乗してください。",
                                f"The variables differ too much in size ('{big}' and '{small}' by a factor of about {norm.max() / norm.min():.1g}) for the coefficients and standard errors "
                                f"to be computed reliably in double precision, so no results are reported. The variables are not linearly dependent (condition number {np.linalg.cond(unit):.3g} "
                                "once every variable is brought to the same size). Change the units so that the variables are of similar size (for example mol/L to nmol/L, counts to millions). "
                                "For a polynomial, subtract the mean of X before taking powers."))
        raise TableError(tr("説明変数(と切片)が互いに一次従属です(ある変数がほかの変数の和や定数倍で表せる)。係数が一意に決まらないため、結果を出しません。重複している変数を外してください。",
                            "The predictors (with the intercept) are nearly linearly dependent (one variable is a combination of the others). The coefficients are not determined, "
                            "so no results are reported. Leave out the redundant variable."))


def multiple_regression(table: dict, opt: dict) -> dict:
    d, y, xs = _design(table, opt)
    conf = conf_of(opt)
    intercept = opt.get("intercept", True) is not False
    X = sm.add_constant(d[xs], has_constant="add") if intercept else d[xs]
    model = sm.OLS(d[y], X)
    check_rank(X)
    fit = model.fit(method="qr")  # QR decomposition: accurate for ill-conditioned designs (NIST Pontius, Wampler)
    ci = fit.conf_int(alpha=1 - conf)
    names = {"const": tr("β0(切片)", "β0 (intercept)")}
    rows = [[names.get(k, f"β: {k}"), float(fit.params[k]), float(fit.bse[k]), f"{ci.loc[k, 0]:.4g} {tr('〜', 'to')} {ci.loc[k, 1]:.4g}",
             float(fit.tvalues[k]), float(fit.pvalues[k]), stars(fit.pvalues[k])] for k in fit.params.index]
    s_par = section(tr("パラメータの推定値", "Parameter estimates"), [tr("変数", "Variable"), tr("推定値", "Estimate"), tr("標準誤差", "Standard error"),
                                                                     tr(f"{pct(conf)} CI", f"{pct(conf)} CI"), "t", tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows)
    item, val = tr("項目", "Item"), tr("値", "Value")
    s_fit = section(tr("あてはまりのよさ", "Goodness of Fit"), [item, val], [
        [tr("自由度", "Degrees of Freedom"), int(fit.df_resid)], [tr("R²", "R squared"), float(fit.rsquared)], [tr("自由度調整済み R²", "Adjusted R squared"), float(fit.rsquared_adj)],
        [tr("残差平方和", "Sum of Squares"), float(fit.ssr)], ["Sy.x", float(np.sqrt(fit.mse_resid))]])
    rows_a = [[tr("回帰", "Regression"), float(fit.ess), int(fit.df_model), float(fit.ess / fit.df_model) if fit.df_model else None, f"F ({int(fit.df_model)}, {int(fit.df_resid)}) = {fit.fvalue:.4g}", float(fit.f_pvalue)],
              [tr("残差", "Residual"), float(fit.ssr), int(fit.df_resid), float(fit.mse_resid), "", None]]
    s_anova = section(tr("回帰全体の検定(すべての β = 0?)", "Is the regression significant? (all β = 0)"), ["", "SS", "DF", "MS", "F (DFn, DFd)", tr("P 値", "P value")], rows_a)
    sections = [s_par, s_anova, s_fit]
    if len(xs) > 1:
        Xv = sm.add_constant(d[xs], has_constant="add").to_numpy(float)
        vif = [[x, float(variance_inflation_factor(Xv, i + 1))] for i, x in enumerate(xs)]
        s_v = section(tr("多重共線性 (VIF)", "Multicollinearity (VIF)"), [tr("変数", "Variable"), "VIF"], vif)
        sections.append(s_v)
    sections.append(section(tr("解析したデータ", "Data analyzed"), [item, val], [[tr("行の数(欠損のない行)", "Number of rows (complete)"), len(d)], [tr("従属変数 (Y)", "Dependent variable (Y)"), y]]))
    notes = [tr("最小二乗法、重みなし。" + ("切片あり。" if intercept else "切片なし(原点を通る)。"), "Least squares, no weighting. " + ("With intercept." if intercept else "No intercept (through the origin)."))] + _reference_note(d)
    # interpolation: rows that have every predictor but no Y get a predicted Y with its CI
    w_all = mv_frame(table, opt.get("categorical") or ())
    raw_xs = [c for c in (opt.get("x") or [c for c in w_all.columns if c != y]) if c in w_all.columns and c != y]
    new = w_all[w_all[y].isna()][raw_xs].dropna() if y in w_all.columns and not opt.get("transforms") else w_all.iloc[:0]
    if len(new):
        ref = d.attrs.get("reference") or {}
        Xn = pd.DataFrame(index=new.index)
        for c in xs:
            if "[" in c and c.split("[", 1)[0] in ref:
                var, lv = c.split("[", 1)[0], c.split("[", 1)[1][:-1]
                Xn[c] = (new[var].astype(str) == lv).astype(float)
            else:
                Xn[c] = new[c].astype(float)
        if intercept:
            Xn = sm.add_constant(Xn, has_constant="add")
        pr = fit.get_prediction(Xn).summary_frame(alpha=1 - conf)
        rows_i = [[str(i + 1), *[(str(new.loc[i, c]) if c in ref else float(new.loc[i, c])) for c in raw_xs], float(pr.loc[i, "mean"]),
                   float(pr.loc[i, "mean_ci_lower"]), float(pr.loc[i, "mean_ci_upper"])] for i in new.index]
        s_i = section(tr("内挿(Y が空の行の予測値)", "Interpolated values (rows with no Y)"),
                      [tr("行", "Row"), *raw_xs, tr(f"予測された {y}", f"Predicted {y}"), tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")], rows_i)
        s_i["tab"] = tr("内挿", "Interpolation")
        sections.append(s_i)
        notes.append(tr("Y が空で、すべての X に値のある行は、あてはめた式で Y を予測しています(CI は平均の予測の信頼区間)。",
                        "Rows with every X but no Y get a predicted Y from the fitted equation (the CI is the confidence interval of the predicted mean)."))
    pred = fit.fittedvalues.to_numpy(float)
    graph = {"type": "xy", "groups": [tr("実測値", "Actual")], "nrep": 1, "xTitle": tr("予測値", "Predicted"), "rowLabels": [repr(float(v)) for v in pred],
             "values": [[[repr(float(v))]] for v in d[y].to_numpy(float)]}
    return {"title": tr("重回帰", "Multiple linear regression"), "sections": sections, "notes": notes,
            "methods": [f"statsmodels.api.OLS; VIF: statsmodels.stats.outliers_influence.variance_inflation_factor — {lib('statsmodels')}"], "references": [REFS["ols"]],
            "graph": {"table": graph, "spec": {"error": "none", "showPoints": True, "legend": False, "xLabel": tr(f"予測された {y}", f"Predicted {y}"), "yLabel": tr(f"実測の {y}", f"Actual {y}")}}}


def logistic_regression(table: dict, opt: dict) -> dict:
    d, y, xs = _design(table, opt)
    conf = conf_of(opt)
    yy = d[y].to_numpy(float)
    if not set(np.unique(yy)) <= {0.0, 1.0} or len(np.unique(yy)) < 2:
        raise TableError(tr("従属変数 (Y) は 0 と 1 だけの列にしてください(両方が必要)。", "The dependent variable (Y) must hold only 0 and 1 (both)."))
    X = sm.add_constant(d[xs], has_constant="add")
    check_rank(X)
    from statsmodels.tools.sm_exceptions import PerfectSeparationError, PerfectSeparationWarning
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = sm.Logit(yy, X).fit(disp=0, maxiter=200)
        separated = any(issubclass(w.category, PerfectSeparationWarning) for w in caught)
    except PerfectSeparationError:
        fit, separated = None, True
    # separation as statsmodels detects it (from the fitted probabilities, so the units of X do not matter); a size limit on
    # the coefficients, used until 2026-12-07, refused well-determined fits whose X was in small units
    if separated or not fit.mle_retvals.get("converged", True) or not np.all(np.isfinite(fit.bse)):
        raise TableError(tr("最尤法が収束しませんでした。X の値で 0 と 1 が完全に分かれている(完全分離)可能性があります。この場合、ロジスティック回帰の係数は推定できません。",
                            "Maximum likelihood did not converge. The X values may separate the 0s and 1s completely (perfect separation); the coefficients cannot be estimated then."))
    ci = fit.conf_int(alpha=1 - conf)
    names = {"const": tr("β0(切片)", "β0 (intercept)")}
    rows = [[names.get(k, f"β: {k}"), float(fit.params[k]), float(fit.bse[k]), f"{ci.loc[k, 0]:.4g} {tr('〜', 'to')} {ci.loc[k, 1]:.4g}",
             float(fit.tvalues[k]), float(fit.pvalues[k]), stars(fit.pvalues[k])] for k in fit.params.index]
    s_par = section(tr("パラメータの推定値", "Parameter estimates"), [tr("変数", "Variable"), tr("推定値", "Estimate"), tr("標準誤差", "Standard error"), tr(f"{pct(conf)} CI", f"{pct(conf)} CI"), "z", tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows)
    rows_or = [[names.get(k, k), float(np.exp(fit.params[k])), f"{float(np.exp(ci.loc[k, 0])):.4g} {tr('〜', 'to')} {float(np.exp(ci.loc[k, 1])):.4g}", float(fit.pvalues[k]), stars(fit.pvalues[k])] for k in fit.params.index]
    s_or = section(tr("オッズ比", "Odds ratios"), [tr("変数", "Variable"), tr("オッズ比", "Odds ratio"), tr(f"{pct(conf)} CI", f"{pct(conf)} CI"), tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows_or)
    p = fit.predict(X)
    tjur = float(np.mean(p[yy == 1]) - np.mean(p[yy == 0]))
    item, val = tr("項目", "Item"), tr("値", "Value")
    s_fit = section(tr("あてはまりのよさ", "Goodness of Fit"), [item, val], [
        [tr("尤度比検定 (G²), df", "Likelihood ratio test (G squared), df"), f"{fit.llr:.4g}, {int(fit.df_model)}"], [tr("尤度比検定の P 値", "P value (likelihood ratio test)"), float(fit.llr_pvalue)],
        [tr("Tjur の R²", "Tjur's R squared"), tjur], [tr("McFadden の擬似 R²", "McFadden's pseudo R squared"), float(fit.prsquared)],
        [tr("ROC 曲線の下の面積", "Area under the ROC curve"), float(roc_auc_score(yy, p))]])
    pred1 = p >= 0.5
    s_cls = section(tr("分類表(切り捨て値 0.5)", "Classification table (cutoff 0.5)"), ["", tr("予測 = 0", "Predicted 0"), tr("予測 = 1", "Predicted 1")], [
        [tr("観測 = 0", "Observed 0"), int(((yy == 0) & ~pred1).sum()), int(((yy == 0) & pred1).sum())],
        [tr("観測 = 1", "Observed 1"), int(((yy == 1) & ~pred1).sum()), int(((yy == 1) & pred1).sum())]])
    s_cls["tab"] = tr("分類表", "Classification")
    sections = [s_par, s_or, s_fit, s_cls, section(tr("解析したデータ", "Data analyzed"), [item, val], [
        [tr("行の数(欠損のない行)", "Number of rows (complete)"), len(d)], [tr("Y = 1 の数", "Number of 1s"), int((yy == 1).sum())], [tr("Y = 0 の数", "Number of 0s"), int((yy == 0).sum())]])]
    notes = [tr("最尤法(statsmodels Logit)。信頼区間と P 値は Wald 法です。", "Maximum likelihood (statsmodels Logit). CIs and P values are Wald intervals and tests.")]  + _reference_note(d)
    return {"title": tr("多重ロジスティック回帰", "Multiple logistic regression"), "sections": sections, "notes": notes,
            "methods": [f"statsmodels.api.Logit — {lib('statsmodels')}", f"sklearn.metrics.roc_auc_score — {lib('scikit-learn')}"],
            "references": [REFS["logistic"], REFS["tjur"]]}
