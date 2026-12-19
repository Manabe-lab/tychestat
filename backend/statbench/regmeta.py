"""Robust, negative binomial and ordinal logistic regression, partial correlation and meta-analysis.

Every number comes from a library:
  robust regression          statsmodels.api.RLM (Huber's T or Tukey's biweight)
  negative binomial          statsmodels.discrete.discrete_model.NegativeBinomial (NB2)
  ordinal logistic           statsmodels.miscmodels.ordinal_model.OrderedModel (logit or probit)
  partial correlation        pingouin.partial_corr
  meta-analysis              statsmodels.stats.meta_analysis.combine_effects, effectsize_smd, effectsize_2proportions

The regressions use the design of the other regressions of Multiple-variables tables
(correlation._design: categorical predictors, reference level, log transforms).
"""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .column import conf_of, pct
from .correlation import _design, _reference_note, check_rank, mv_frame
from .lang import tr
from .result import lib, section, stars
from .tables import TableError

REFS = {
    "huber": "Huber PJ (1964) Robust estimation of a location parameter. Ann Math Stat 35:73-101.",
    "huber_book": "Huber PJ (1981) Robust Statistics. Wiley, New York.",
    "tukey": "Beaton AE, Tukey JW (1974) The fitting of power series, meaning polynomials, illustrated on band-spectroscopic data. Technometrics 16:147-185.",
    "nb": "Lawless JF (1987) Negative binomial and mixed Poisson regression. Can J Stat 15:209-225.",
    "nb_book": "Cameron AC, Trivedi PK (1998) Regression Analysis of Count Data. Cambridge University Press, Cambridge.",
    "po": "McCullagh P (1980) Regression models for ordinal data. J R Stat Soc B 42:109-142.",
    "pcorr": "Fisher RA (1924) The distribution of the partial correlation coefficient. Metron 3:329-332.",
    "pingouin": "Vallat R (2018) Pingouin: statistics in Python. J Open Source Softw 3(31):1026.",
    "dl": "DerSimonian R, Laird N (1986) Meta-analysis in clinical trials. Control Clin Trials 7:177-188.",
    "pm": "Paule RC, Mandel J (1982) Consensus values and weighting factors. J Res Natl Bur Stand 87:377-385.",
    "i2": "Higgins JPT, Thompson SG (2002) Quantifying heterogeneity in a meta-analysis. Stat Med 21:1539-1558.",
    "cochran": "Cochran WG (1954) The combination of estimates from different experiments. Biometrics 10:101-129.",
    "hedges": "Hedges LV (1981) Distribution theory for Glass's estimator of effect size and related estimators. J Educ Stat 6:107-128.",
    "borenstein": "Borenstein M, Hedges LV, Higgins JPT, Rothstein HR (2009) Introduction to Meta-Analysis. Wiley, Chichester.",
}


def _to() -> str:
    return tr("〜", "to")


def _names() -> dict:
    return {"const": tr("β0(切片)", "β0 (intercept)")}


def _coef_rows(fit, ci, keys, stat) -> list[list]:
    names = _names()
    return [[names.get(k, f"β: {k}"), float(fit.params[k]), float(fit.bse[k]), f"{ci.loc[k, 0]:.4g} {_to()} {ci.loc[k, 1]:.4g}",
             float(stat[k]), float(fit.pvalues[k]), stars(fit.pvalues[k])] for k in keys]


def _coef_head(conf: float, stat: str) -> list[str]:
    return [tr("変数", "Variable"), tr("推定値", "Estimate"), tr("標準誤差", "Standard error"), f"{pct(conf)} CI", stat, tr("P 値", "P value"), tr("P 値の要約", "P value summary")]


def _exp_rows(fit, ci, keys) -> list[list]:
    return [[k, float(np.exp(fit.params[k])), f"{np.exp(ci.loc[k, 0]):.4g} {_to()} {np.exp(ci.loc[k, 1]):.4g}"] for k in keys]


# ------------------------------------------------------------------------------ robust regression
NORMS = {"huber": ("HuberT", "t"), "tukey": ("TukeyBiweight", "c")}


def _norm(key: str):
    if key not in NORMS:
        raise TableError(tr(f"未対応の重み関数です: {key}", f"Unknown weight function: {key}"))
    return getattr(sm.robust.norms, NORMS[key][0])()  # the library's tuning constant (Huber t = 1.345, biweight c = 4.685)


def _norm_label(key: str, m) -> str:
    const = getattr(m, NORMS[key][1])
    return tr(f"Huber の T(t = {const:g})", f"Huber's T (t = {const:g})") if key == "huber" else tr(f"Tukey の biweight(c = {const:g})", f"Tukey's biweight (c = {const:g})")


def _rlm(y, X, key: str, who: str = ""):
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    m = _norm(key)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="ignore"):
            try:
                fit = sm.RLM(y, X, M=m).fit()
            except (ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError, ValueError) as e:
                raise TableError(tr(f"{who}ロバスト回帰を計算できませんでした({e})。", f"{who}The robust regression could not be computed ({e}).")) from None
    if not (np.all(np.isfinite(np.asarray(fit.params, float))) and np.all(np.isfinite(np.asarray(fit.bse, float))) and np.isfinite(fit.scale) and fit.scale > 0):
        raise TableError(tr(f"{who}残差の尺度(MAD)が 0 になり、ロバスト回帰を計算できません。半数以上の点が直線(平面)にちょうど乗っている可能性があります。",
                            f"{who}The scale of the residuals (MAD) is zero, so the robust regression cannot be computed. More than half of the points may lie exactly on the line (plane)."))
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise TableError(tr(f"{who}反復計算(IRLS)が収束しませんでした。", f"{who}The iteration (IRLS) did not converge."))
    return fit, m


def _robust_notes(key: str, m) -> list[str]:
    return [tr(f"M 推定(反復再重み付け最小二乗法、statsmodels RLM)。重み関数: {_norm_label(key, m)}。残差の尺度は反復ごとに MAD(中央絶対偏差 / 0.6745)で推定します。"
               "重みが 1 より小さい点は、直線から外れているために影響を小さくされた点です(重み 0 は無視された点)。",
               f"M-estimation (iteratively reweighted least squares, statsmodels RLM). Weight function: {_norm_label(key, m)}. The scale of the residuals is re-estimated at every iteration "
               "by the MAD (median absolute deviation / 0.6745). Points with a weight below 1 lie away from the fit and were given less influence (weight 0 = ignored)."),
            tr("標準誤差・信頼区間・P 値は漸近的な近似です(Huber の H1 共分散、正規分布)。例数が少ないと信頼区間は狭すぎ、P 値は小さすぎることがあります。",
               "The standard errors, CIs and P values are asymptotic approximations (Huber's H1 covariance, normal distribution). With few points the intervals can be too narrow and the P values too small.")]


def _robust_methods(key: str) -> list[str]:
    return [f"statsmodels.api.RLM(M=statsmodels.robust.norms.{NORMS[key][0]}()).fit() [scale_est='mad', cov='H1'] — {lib('statsmodels')}"]


def _robust_xy(table: dict, opt: dict) -> dict:
    from .xy import _xy_groups
    groups = _xy_groups(table)
    key = opt.get("norm", "huber")
    conf = conf_of(opt)
    lo_h, hi_h = tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")
    names = [tr("傾き", "Slope"), tr("傾きの SE", "Slope: Std. Error"), tr(f"傾き {lo_h}", f"Slope: {lo_h}"), tr(f"傾き {hi_h}", f"Slope: {hi_h}"),
             tr("Y 切片", "Y-intercept"), tr("Y 切片の SE", "Y-intercept: Std. Error"), tr(f"Y 切片 {lo_h}", f"Y-intercept: {lo_h}"), tr(f"Y 切片 {hi_h}", f"Y-intercept: {hi_h}"),
             tr("傾きの |z|", "Slope: |z|"), tr("P 値(傾き ≠ 0、漸近)", "P value (slope non-zero, asymptotic)"), tr("残差の尺度 (MAD)", "Scale of the residuals (MAD)"),
             tr("点の数", "Number of points"), tr("重みが 1 より小さい点の数", "Points with a weight below 1"), tr("最小の重み", "Smallest weight")]
    rows = {n: [n] for n in names}
    curves, wrows, m = [], [], None
    for g, (x, y) in groups.items():
        who = tr(f"「{g}」: ", f"\"{g}\": ")
        if len(np.unique(x)) < 2 or len(x) < 4:
            raise TableError(tr(f"「{g}」: ロバスト回帰には X の異なる 4 点以上が必要です。", f"\"{g}\": robust regression needs at least four points with different X values."))
        X = sm.add_constant(pd.DataFrame({"x": x}), has_constant="add")
        fit, m = _rlm(y, X, key, who)
        ci = fit.conf_int(alpha=1 - conf)
        w = np.asarray(fit.weights, float)
        vals = [fit.params["x"], fit.bse["x"], ci.loc["x", 0], ci.loc["x", 1], fit.params["const"], fit.bse["const"], ci.loc["const", 0], ci.loc["const", 1],
                abs(fit.tvalues["x"]), fit.pvalues["x"], fit.scale, int(len(x)), int((w < 1).sum()), float(w.min())]
        for n, v in zip(names, vals):
            rows[n].append(float(v) if not isinstance(v, int) else v)
        xs = np.array([x.min(), x.max()], float)
        curves.append({"group": g, "x": xs, "y": np.asarray(fit.predict(sm.add_constant(pd.DataFrame({"x": xs}), has_constant="add")), float)})
        wrows += [[g, float(a), float(b), float(c)] for a, b, c in zip(x, y, w)]
    s_w = section(tr("各点の重み", "Weight of each point"), [tr("データセット", "Data set"), "X", "Y", tr("重み", "Weight")], wrows)
    s_w["tab"] = tr("重み", "Weights")
    notes = _robust_notes(key, m) + [tr("反復値は 1 点ずつ個別の点として扱っています。", "Each replicate is treated as an individual point.")]
    return {"title": tr("ロバスト回帰", "Robust regression"), "sections": [section(tr("最適値", "Best-fit values"), ["", *groups.keys()], list(rows.values())), s_w],
            "notes": notes, "methods": _robust_methods(key), "references": [REFS["huber"], REFS["huber_book"]] + ([REFS["tukey"]] if key == "tukey" else []), "curves": curves}


def robust_regression(table: dict, opt: dict) -> dict:
    if table.get("type") == "xy":
        return _robust_xy(table, opt)
    d, y, xs = _design(table, opt)
    conf = conf_of(opt)
    key = opt.get("norm", "huber")
    X = sm.add_constant(d[xs], has_constant="add")
    check_rank(X)
    fit, m = _rlm(d[y], X, key)
    ci = fit.conf_int(alpha=1 - conf)
    w = np.asarray(fit.weights, float)
    fitted = np.asarray(fit.fittedvalues, float)
    yy = d[y].to_numpy(float)
    item, val = tr("項目", "Item"), tr("値", "Value")
    s_b = section(tr("パラメータの推定値", "Parameter estimates"), _coef_head(conf, "z"), _coef_rows(fit, ci, list(fit.params.index), fit.tvalues))
    s_fit = section(tr("あてはめ", "Fit"), [item, val], [
        [tr("残差の尺度 (MAD)", "Scale of the residuals (MAD)"), float(fit.scale)], [tr("重み関数", "Weight function"), _norm_label(key, m)],
        [tr("重みが 1 より小さい点の数", "Points with a weight below 1"), int((w < 1).sum())], [tr("最小の重み", "Smallest weight"), float(w.min())],
        [tr("反復の回数", "Iterations"), int(fit.fit_history["iteration"])]])
    s_w = section(tr("各点の重み", "Weight of each point"), [tr("行", "Row"), tr(f"実測の {y}", f"Actual {y}"), tr(f"予測された {y}", f"Predicted {y}"), tr("残差", "Residual"), tr("重み", "Weight")],
                  [[str(int(i) + 1), float(a), float(b), float(c), float(e)] for i, a, b, c, e in zip(d.index, yy, fitted, np.asarray(fit.resid, float), w)])
    s_w["tab"] = tr("重み", "Weights")
    s_d = section(tr("解析したデータ", "Data analyzed"), [item, val], [[tr("行の数(欠損のない行)", "Number of rows (complete)"), len(d)], [tr("従属変数 (Y)", "Dependent variable (Y)"), y]])
    one = len(xs) == 1  # one numeric predictor: Y against X with the fitted line; otherwise actual against predicted Y
    if one:
        gx = d[xs[0]].to_numpy(float)
        lx = np.array([gx.min(), gx.max()], float)
        ly = np.asarray(fit.predict(sm.add_constant(pd.DataFrame({xs[0]: lx}), has_constant="add")), float)
        x_title, y_title = xs[0], y
    else:
        gx = fitted
        lx = ly = np.array([min(fitted.min(), yy.min()), max(fitted.max(), yy.max())], float)
        x_title, y_title = tr(f"予測された {y}", f"Predicted {y}"), tr(f"実測の {y}", f"Actual {y}")
    graph = {"type": "bubble", "groups": [], "values": [], "x": gx.tolist(), "y": yy.tolist(), "xTitle": x_title, "color": None, "colorName": None, "colorIsCat": False,
             "size": w.tolist(), "sizeName": tr("重み(小さい点 = 影響を小さくされた点)", "weight (small = down-weighted)"), "line": {"x": lx.tolist(), "y": ly.tolist()}}
    return {"title": tr("ロバスト回帰", "Robust regression"), "sections": [s_b, s_fit, s_w, s_d], "notes": _robust_notes(key, m) + _reference_note(d),
            "methods": _robust_methods(key), "references": [REFS["huber"], REFS["huber_book"]] + ([REFS["tukey"]] if key == "tukey" else []),
            "graph": {"table": graph, "spec": {"legend": False, "yLabel": y_title, "xLabel": x_title}}}


# ------------------------------------------------------------------------------ negative binomial regression
def negbin_regression(table: dict, opt: dict) -> dict:
    from statsmodels.discrete.discrete_model import NegativeBinomial
    d, y, xs = _design(table, opt)
    conf = conf_of(opt)
    yy = d[y].to_numpy(float)
    if np.any(yy < 0) or np.any(np.abs(yy - np.round(yy)) > 1e-9):
        raise TableError(tr("負の二項回帰の Y は 0 以上の整数(数え上げた数)にしてください。", "Y must hold counts (whole numbers, 0 or more) for negative binomial regression."))
    X = sm.add_constant(d[xs], has_constant="add")
    check_rank(X)
    fail = TableError(tr("最尤法が収束しませんでした。データに Poisson 分布を超えるばらつき(過分散)がない場合(alpha がほぼ 0)、負の二項回帰はあてはめられません。Poisson 回帰を使ってください。",
                         "Maximum likelihood did not converge. When the counts are not more variable than a Poisson distribution allows (alpha close to 0), the negative binomial model cannot be fitted: use Poisson regression."))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with np.errstate(all="ignore"):
                fit = NegativeBinomial(yy, X, loglike_method="nb2").fit(disp=0, maxiter=500)
                pois = sm.Poisson(yy, X).fit(disp=0, maxiter=200)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            raise fail from None
    if not fit.mle_retvals.get("converged", True) or not np.all(np.isfinite(np.asarray(fit.bse, float))) or not np.all(np.isfinite(np.asarray(fit.params, float))):
        raise fail
    if not np.isfinite(fit.llr) or fit.llf <= pois.llf:  # alpha went to its boundary (0): the fit is the Poisson fit, and alpha has no usable SE
        raise fail
    ci = fit.conf_int(alpha=1 - conf)
    keys = [k for k in fit.params.index if k != "alpha"]
    s_b = section(tr("パラメータの推定値", "Parameter estimates"), _coef_head(conf, "|Z|"), _coef_rows(fit, ci, keys, fit.tvalues.abs()))
    names = _names()
    s_rr = section(tr("exp(推定値)(率の比)", "exp(estimates) (rate ratios)"), [tr("変数", "Variable"), "exp(β)", f"{pct(conf)} CI"],
                   [[names.get(r[0], r[0]), *r[1:]] for r in _exp_rows(fit, ci, keys)])
    item, val = tr("項目", "Item"), tr("値", "Value")
    alpha = float(fit.params["alpha"])
    s_a = section(tr("ばらつきのパラメータ", "Dispersion parameter"), [item, tr("推定値", "Estimate"), tr("標準誤差", "Standard error"), f"{pct(conf)} CI"], [
        ["alpha", alpha, float(fit.bse["alpha"]), f"{ci.loc['alpha', 0]:.4g} {_to()} {ci.loc['alpha', 1]:.4g}"],
        [tr("1 / alpha(R の glm.nb の theta)", "1 / alpha (theta of R's glm.nb)"), 1 / alpha if alpha > 0 else None, None, ""]])
    s_fit = section(tr("あてはまりのよさ", "Goodness of fit"), [item, val], [
        [tr("尤度比検定(すべての β = 0)χ², df", "Likelihood ratio test (all β = 0): chi-square, df"), f"{fit.llr:.4g}, {int(fit.df_model)}"],
        [tr("尤度比検定の P 値", "P value (likelihood ratio test)"), float(fit.llr_pvalue)],
        [tr("対数尤度", "Log-likelihood"), float(fit.llf)], ["AIC", float(fit.aic)], [tr("McFadden の擬似 R²", "McFadden's pseudo R squared"), float(fit.prsquared)]])
    s_cmp = section(tr("Poisson モデルとの比較", "Comparison with the Poisson model"), [tr("モデル", "Model"), tr("対数尤度", "Log-likelihood"), "AIC"], [
        [tr("負の二項 (NB2)", "Negative binomial (NB2)"), float(fit.llf), float(fit.aic)], ["Poisson", float(pois.llf), float(pois.aic)]])
    s_d = section(tr("解析したデータ", "Data analyzed"), [item, val], [[tr("行の数(欠損のない行)", "Number of rows (complete)"), len(d)], [tr("従属変数 (Y)", "Dependent variable (Y)"), y]])
    notes = [tr("最尤法(statsmodels NegativeBinomial、NB2: 分散 = 平均 + alpha × 平均²、対数リンク)。alpha も最尤法で同時に推定します。信頼区間と P 値は Wald 法です。exp(β) は X が 1 増えたときの率の比です。",
                "Maximum likelihood (statsmodels NegativeBinomial, NB2: variance = mean + alpha × mean², log link); alpha is estimated together with the coefficients. "
                "CIs and P values are Wald intervals and tests. exp(β) is the rate ratio for a one-unit increase in X."),
             tr("alpha = 0 が Poisson モデルです。alpha の Wald 信頼区間は 0 の近くでは正確でなく、下限が負になることがあります。Poisson モデルとの尤度比検定は、ライブラリに関数がないため出していません"
                "(alpha = 0 はパラメータの範囲の端にあり、通常の χ² 分布は使えません)。AIC が小さいほうがデータに合っています。",
                "alpha = 0 is the Poisson model. The Wald CI of alpha is not accurate near 0 and its lower limit can be negative. No likelihood ratio test against the Poisson model is reported: "
                "the library has no function for it (alpha = 0 lies on the boundary of the parameter space, so the usual chi-square distribution does not apply). The model with the smaller AIC fits better.")] + _reference_note(d)
    return {"title": tr("負の二項回帰", "Negative binomial regression"), "sections": [s_b, s_rr, s_a, s_fit, s_cmp, s_d], "notes": notes,
            "methods": [f"statsmodels.discrete.discrete_model.NegativeBinomial(loglike_method='nb2').fit(); Poisson: statsmodels.api.Poisson — {lib('statsmodels')}"],
            "references": [REFS["nb"], REFS["nb_book"]]}


# ------------------------------------------------------------------------------ ordinal logistic regression
MAX_LEVELS = 20  # more levels than this is not an ordinal scale but a measurement (and one threshold is estimated per level)


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def ordinal_levels(table: dict, opt: dict) -> tuple[str, list[str], pd.Series]:
    """The response column of an ordinal regression: its name, its levels from lowest to highest and the
    level of every table row. Default order: numbers in numeric order, text sorted; `levels` in the options
    gives another order (levels it does not name follow in the default order)."""
    w = mv_frame(table)
    cols = list(w.columns)
    if not cols:
        raise TableError(tr("データがありません。", "There are no data."))
    y = opt.get("y") if opt.get("y") in cols else cols[0]
    lab = mv_frame(table, [y])[y]  # every value as a label (whole numbers without a decimal point)
    seen = [str(v) for v in lab.cat.categories if (lab == v).any()]
    default = sorted(seen, key=float) if all(_is_number(s) for s in seen) else sorted(seen)
    given = [str(v) for v in (opt.get("levels") or []) if str(v) in seen]
    given = list(dict.fromkeys(given))
    return y, given + [s for s in default if s not in given], lab.astype(object)


def ordinal_coded(table: dict, opt: dict):
    """(table, options, y, levels) with the response replaced by its rank (0 = lowest level), so that the
    design code shared by the regressions (which wants a numeric Y) can read it."""
    y, levels, lab = ordinal_levels(table, opt)
    groups = [str(g) for g in table.get("groups", [])]
    j = groups.index(y)
    code = {lv: i for i, lv in enumerate(levels)}
    values = []
    for i, row in enumerate(table.get("values", [])):
        row = list(row) + [[] for _ in range(len(groups) - len(row))]
        v = lab.get(i)
        row[j] = [] if v is None or (isinstance(v, float) and np.isnan(v)) else [code[str(v)]]
        values.append(row)
    o2 = {**opt, "y": y, "categorical": [c for c in (opt.get("categorical") or []) if c != y],
          "transforms": {k: v for k, v in (opt.get("transforms") or {}).items() if k != y}}
    return {**table, "values": values}, o2, y, levels


def ordinal_design(table: dict, opt: dict):
    """(d, y, xs, levels): the complete rows with the response as an ordered categorical, the predictors
    dummy coded as in the other regressions, and the levels that occur in those rows (lowest first)."""
    t2, o2, y, levels = ordinal_coded(table, opt)
    d, _y, xs = _design(t2, o2)
    used = [lv for i, lv in enumerate(levels) if (d[y] == i).any()]
    d[y] = pd.Categorical([levels[int(v)] for v in d[y]], categories=used, ordered=True)
    return d, y, xs, used


def ordinal_regression(table: dict, opt: dict) -> dict:
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    d, y, xs, levels = ordinal_design(table, opt)
    conf = conf_of(opt)
    link = opt.get("link", "logit")
    if link not in ("logit", "probit"):
        raise TableError(tr(f"未対応のリンク関数です: {link}", f"Unknown link function: {link}"))
    if len(levels) < 3:
        raise TableError(tr(f"順序ロジスティック回帰には、Y に 3 つ以上の水準が必要です(いまは {len(levels)} つ)。2 水準なら多重ロジスティック回帰を使ってください。",
                            f"Ordinal regression needs at least three levels of Y ({len(levels)} found). With two levels use multiple logistic regression."))
    if len(levels) > MAX_LEVELS:
        raise TableError(tr(f"Y に {len(levels)} 個の異なる値があります。順序ロジスティック回帰は、段階の数が少ない Y({MAX_LEVELS} 以下)に使います。連続量なら重回帰を使ってください。",
                            f"Y has {len(levels)} different values. Ordinal regression is meant for a Y with few ordered levels ({MAX_LEVELS} at most). For a continuous Y use multiple regression."))
    if len(d) <= len(xs) + len(levels) - 1:
        raise TableError(tr("欠損のない行の数が、推定するパラメータの数より多い必要があります。", "There must be more complete rows than parameters to estimate."))
    check_rank(sm.add_constant(d[xs], has_constant="add"))  # the thresholds take the place of the intercept
    fail = TableError(tr("最尤法が収束しませんでした。X の値で Y の水準が完全に分かれている(完全分離)か、ほとんど出現しない水準がある可能性があります。",
                         "Maximum likelihood did not converge. The X values may separate the levels of Y completely (perfect separation), or a level may be too rare."))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with np.errstate(all="ignore"):
                model = OrderedModel(d[y], d[xs], distr=link)
                fit = model.fit(method="bfgs", maxiter=1000, gtol=1e-8, disp=0)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            raise fail from None
    if not fit.mle_retvals.get("converged", True) or not np.all(np.isfinite(np.asarray(fit.bse, float))) or not np.all(np.isfinite(np.asarray(fit.params, float))):
        raise fail
    p_obs = np.asarray(fit.predict(), float)[np.arange(len(d)), d[y].cat.codes.to_numpy()]
    if np.all(p_obs > 1 - 1e-6):  # every row predicted with certainty: the levels are separated and the coefficients run off to infinity
        raise fail
    ci = fit.conf_int(alpha=1 - conf)
    s_b = section(tr("パラメータの推定値", "Parameter estimates"), _coef_head(conf, "z"), _coef_rows(fit, ci, xs, fit.tvalues))
    sections = [s_b]
    if link == "logit":
        sections.append(section(tr("オッズ比", "Odds ratios"), [tr("変数", "Variable"), tr("オッズ比", "Odds ratio"), f"{pct(conf)} CI", tr("P 値", "P value"), tr("P 値の要約", "P value summary")],
                                [[*r, float(fit.pvalues[r[0]]), stars(fit.pvalues[r[0]])] for r in _exp_rows(fit, ci, xs)]))
    thr = np.asarray(model.transform_threshold_params(np.asarray(fit.params, float)), float)[1:-1]
    sections.append(section(tr("閾値(切片)", "Thresholds (cut points)"), [tr("水準の境目", "Between levels"), tr("閾値", "Threshold")],
                            [[f"{a} | {b}", float(v)] for a, b, v in zip(levels[:-1], levels[1:], thr)]))
    item, val = tr("項目", "Item"), tr("値", "Value")
    sections.append(section(tr("あてはまりのよさ", "Goodness of fit"), [item, val], [
        [tr("尤度比検定(すべての β = 0)χ², df", "Likelihood ratio test (all β = 0): chi-square, df"), f"{fit.llr:.4g}, {int(fit.df_model)}"],
        [tr("尤度比検定の P 値", "P value (likelihood ratio test)"), float(fit.llr_pvalue)],
        [tr("対数尤度", "Log-likelihood"), float(fit.llf)], ["AIC", float(fit.aic)], [tr("McFadden の擬似 R²", "McFadden's pseudo R squared"), float(fit.prsquared)]]))
    sections.append(section(tr("解析したデータ", "Data analyzed"), [item, val], [
        [tr("行の数(欠損のない行)", "Number of rows (complete)"), len(d)], [tr("従属変数 (Y)", "Dependent variable (Y)"), y],
        [tr("Y の水準の順(低 → 高)", "Order of the levels of Y (low → high)"), " < ".join(levels)],
        *[[tr(f"Y = {lv} の数", f"Number of Y = {lv}"), int((d[y] == lv).sum())] for lv in levels]]))
    name = tr("ロジット", "logit") if link == "logit" else tr("プロビット", "probit")
    notes = [tr(f"比例オッズモデル(累積リンクモデル、{name}リンク)を最尤法であてはめています(statsmodels OrderedModel、BFGS 法)。信頼区間と P 値は Wald 法です。",
                f"Proportional-odds model (cumulative link model, {name} link) fitted by maximum likelihood (statsmodels OrderedModel, BFGS). CIs and P values are Wald intervals and tests."),
             tr(f"Y の水準の順: {' < '.join(levels)}。モデルは P(Y ≤ 水準 k) = F(閾値 k − Σβx) です。β が正(オッズ比 > 1)なら、X が大きいほど Y は高い水準になりやすくなります。",
                f"Order of the levels of Y: {' < '.join(levels)}. The model is P(Y ≤ level k) = F(threshold k − Σβx): a positive β (odds ratio > 1) means that larger X goes with higher levels of Y."),
             tr("比例オッズの仮定(どの境目でも β が同じ)は検定していません。水準の境目ごとに 2 値のロジスティック回帰をして係数が大きく違わないか確かめると、目安になります。",
                "The proportional-odds assumption (the same β at every cut point) is not tested. As a rough check, fit a binary logistic regression at each cut point and see whether the coefficients are similar."),
             tr("閾値の標準誤差は出していません(ライブラリは変換した尺度のパラメータの標準誤差だけを返します)。", "No standard errors are given for the thresholds (the library reports them only for its transformed parameters).")]
    if link == "probit":
        notes.append(tr("プロビットリンクでは、係数はオッズ比になりません(オッズ比の表はありません)。", "With the probit link the coefficients are not log odds ratios, so no odds ratios are shown."))
    return {"title": tr("順序ロジスティック回帰", "Ordinal logistic regression") if link == "logit" else tr("順序プロビット回帰", "Ordinal probit regression"),
            "sections": sections, "notes": notes + _reference_note(d),
            "methods": [f"statsmodels.miscmodels.ordinal_model.OrderedModel(distr='{link}').fit(method='bfgs', maxiter=1000, gtol=1e-8) — {lib('statsmodels')}"], "references": [REFS["po"]]}


# ------------------------------------------------------------------------------ partial correlation
def _numeric_frame(table: dict) -> pd.DataFrame:
    w = mv_frame(table)
    return w[[c for c in w.columns if not isinstance(w[c].dtype, pd.CategoricalDtype)]]


def _pcorr(d: pd.DataFrame, x: str, y: str, covar: list[str], method: str, conf: float) -> dict:
    import pingouin as pg
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)  # pingouin warns when the covariance matrix is rank deficient
            r = pg.partial_corr(data=d, x=x, y=y, covar=list(covar), method=method)
    except UserWarning:
        raise TableError(tr("変数どうしが一次従属(ある変数がほかの変数の組み合わせで表せる)のため、偏相関を計算できません。",
                            "The variables are linearly dependent (one is a combination of the others), so the partial correlation cannot be computed.")) from None
    except (AssertionError, ValueError) as e:
        raise TableError(tr(f"偏相関を計算できませんでした: {e}", f"The partial correlation could not be computed: {e}")) from None
    n, rv, p = int(r["n"].iloc[0]), float(r["r"].iloc[0]), float(r["p_val"].iloc[0])
    k = len(covar)
    if not np.isfinite(rv):
        return {"n": n, "r": None, "lo": None, "hi": None, "p": None}
    # the interval pingouin.partial_corr itself computes (its CI95 column is that interval at 95%, rounded to 2 decimals)
    lo, hi = (float(v) for v in pg.compute_esci(stat=rv, nx=n - k, ny=n - k, eftype="r", confidence=conf, decimals=6))
    return {"n": n, "r": rv, "lo": lo, "hi": hi, "p": p}


def partial_correlation(table: dict, opt: dict) -> dict:
    from scipy import stats
    w = _numeric_frame(table)
    cols = list(w.columns)
    every = [str(g) for g in table.get("groups", [])]
    chosen = [opt.get("x"), opt.get("y"), *(opt.get("covar") or [])] if opt.get("mode", "pair") != "matrix" else list(opt.get("vars") or [])
    for c in chosen:
        if c in every and c not in cols:
            raise TableError(tr(f"「{c}」が数値ではありません。偏相関には数値の変数だけを使えます。", f"'{c}' is not numeric. Only numeric variables can be used in a partial correlation."))
    method = opt.get("method", "pearson")
    if method not in ("pearson", "spearman"):
        raise TableError(tr(f"未対応の方法です: {method}", f"Unknown method: {method}"))
    conf = conf_of(opt)
    mode = opt.get("mode", "pair")
    rname = tr("偏相関係数", "Partial correlation") + (" (Pearson)" if method == "pearson" else " (Spearman)")
    methods = [f"pingouin.partial_corr(method='{method}') — {lib('pingouin')}"]
    refs_ = [REFS["pcorr"], REFS["pingouin"]]
    how = tr("偏相関 = ほかの変数(共変量)の影響を直線的に取り除いたあとの、2 変数の相関です。" + ("Spearman は、すべての変数を順位に変えてから同じ計算をします。" if method == "spearman" else ""),
             "A partial correlation is the correlation of two variables after the linear effect of the other variables (covariates) is removed from both."
             + (" Spearman: the same computation after every variable is replaced by its ranks." if method == "spearman" else ""))
    pnote = tr("P 値は両側で、t 分布(自由度 n − 2 − 共変量の数)によります。信頼区間は Fisher の z 変換によります(共変量の数だけ n を減らします)。",
               "P values are two-tailed, from the t distribution with n − 2 − (number of covariates) degrees of freedom. The CI uses Fisher's z transformation (n reduced by the number of covariates).")
    if mode == "matrix":
        vs = [c for c in (opt.get("vars") or cols) if c in cols]
        if len(vs) < 3:
            raise TableError(tr("偏相関行列には、数値の変数が 3 つ以上必要です。", "A matrix of partial correlations needs at least three numeric variables."))
        d = w[vs].dropna()
        if len(d) < len(vs) + 2:
            raise TableError(tr("欠損のない行が足りません(変数の数 + 2 行以上が必要です)。", "Too few complete rows (at least the number of variables + 2 are needed)."))
        res = {(a, b): _pcorr(d, a, b, [c for c in vs if c not in (a, b)], method, 0.95) for a, b in combinations(vs, 2)}

        def grid(key):
            return [[a] + [(1.0 if key == "r" else None) if a == b else (res.get((a, b)) or res.get((b, a)))[key] for b in vs] for a in vs]
        s_r = section(rname, ["", *vs], grid("r"))
        s_p = section(tr("P 値(両側、補正なし)", "P values (two-tailed, uncorrected)"), ["", *vs], grid("p"))
        s_p["tab"] = tr("P 値", "P values")
        item, val = tr("項目", "Item"), tr("値", "Value")
        s_d = section(tr("解析したデータ", "Data analyzed"), [item, val], [[tr("行の数(欠損のない行)", "Number of rows (complete)"), len(d)], [tr("変数の数", "Number of variables"), len(vs)]])
        heat = {"type": "heatmap", "groups": [], "values": [], "matrix": [[float("nan") if v is None else float(v) for v in row[1:]] for row in grid("r")], "rows": vs, "cols": vs, "rowLinkage": None, "colLinkage": None}
        notes = [how, tr("各組の偏相関は、行列のほかのすべての変数を共変量にしています。どの組も、すべての変数に値のある同じ行から計算します。", "Each pair is controlled for all the other variables of the matrix. Every pair uses the same rows: those with a value in every variable."),
                 tr("P 値は両側で、t 分布(自由度 n − 2 − 共変量の数)によります。多重比較の補正はしていません。",
                    "P values are two-tailed, from the t distribution with n − 2 − (number of covariates) degrees of freedom, and are not corrected for multiple comparisons.")]
        return {"title": tr("偏相関行列", "Partial correlation matrix"), "sections": [s_r, s_p, s_d], "notes": notes, "methods": methods, "references": refs_,
                "graph": {"table": heat, "spec": {"legend": True, "vmin": -1, "vmax": 1, "annotate": True, "keepOrder": True, "cmap": "RdBu_r"}}}
    if len(cols) < 3:
        raise TableError(tr("偏相関には、数値の変数が 3 つ以上必要です(2 つの変数と、1 つ以上の共変量)。", "Partial correlation needs at least three numeric variables (two variables and at least one covariate)."))
    x = opt.get("x") if opt.get("x") in cols else cols[0]
    y = opt.get("y") if opt.get("y") in cols and opt.get("y") != x else next(c for c in cols if c != x)
    covar = [c for c in (opt.get("covar") or [c for c in cols if c not in (x, y)]) if c in cols and c not in (x, y)]
    covar = list(dict.fromkeys(covar))
    if not covar:
        raise TableError(tr("共変量(影響を取り除く変数)を 1 つ以上選んでください。", "Choose at least one covariate (a variable to control for)."))
    d = w[[x, y, *covar]].dropna()
    if len(d) < len(covar) + 4:
        raise TableError(tr("欠損のない行が足りません(共変量の数 + 4 行以上が必要です)。", "Too few complete rows (at least the number of covariates + 4 are needed)."))
    v = _pcorr(d, x, y, covar, method, conf)
    if v["r"] is None:
        raise TableError(tr("値がすべて同じ変数があるため、偏相関を計算できません。", "A variable has identical values, so the partial correlation cannot be computed."))
    zero = stats.pearsonr(d[x], d[y]) if method == "pearson" else stats.spearmanr(d[x], d[y])  # the ordinary correlation on the same rows, for comparison
    s = section(tr("偏相関", "Partial correlation"), ["", f"{x} vs. {y}"], [
        [rname, v["r"]], [tr(f"{pct(conf)} 信頼区間", f"{pct(conf)} confidence interval"), f"{v['lo']:.4g} {_to()} {v['hi']:.4g}"],
        [tr("P 値", "P value"), v["p"]], [tr("P 値の要約", "P value summary"), stars(v["p"])], [tr("片側 / 両側?", "One- or two-tailed P value?"), tr("両側", "Two-tailed")],
        [tr("共変量", "Covariates (controlled for)"), ", ".join(covar)], [tr("行の数(欠損のない行)", "Number of rows (complete)"), v["n"]],
        [tr("共変量を入れない相関係数(比較用)", "Correlation without the covariates (for comparison)"), float(zero.statistic)]])
    return {"title": tr("偏相関", "Partial correlation"), "sections": [s], "notes": [how, pnote],
            "methods": methods + [f"scipy.stats.{'pearsonr' if method == 'pearson' else 'spearmanr'} — {lib('scipy')}"], "references": refs_}


# ------------------------------------------------------------------------------ meta-analysis
MEASURES = {"diff": ("diff", False), "rr": ("risk-ratio", True), "or": ("odds-ratio", True)}  # option -> (statsmodels statistic, is a log ratio)


def _meta_col(w: pd.DataFrame, opt: dict, key: str, what: str, taken: list[str]) -> str:
    """The column chosen for a role (by name), or the first numeric column not used yet."""
    num = [c for c in w.columns if not isinstance(w[c].dtype, pd.CategoricalDtype)]
    c = opt.get(key)
    if c in w.columns:
        if c not in num:
            raise TableError(tr(f"「{c}」({what})が数値ではありません。", f"'{c}' ({what}) is not numeric."))
    else:
        free = [n for n in num if n not in taken and n != opt.get("label")]
        if not free:
            raise TableError(tr(f"{what}の列がありません。", f"There is no column for {what}."))
        c = free[0]
    if c in taken:
        raise TableError(tr(f"「{c}」が 2 つの役割に選ばれています。", f"'{c}' is chosen for two roles."))
    taken.append(c)
    return c


def meta_effects(table: dict, opt: dict) -> dict:
    """The effect and its variance per study, from the table and the kind of input:
    se / var: an effect with its standard error or variance; smd: mean, SD and n of two groups
    (statsmodels effectsize_smd); prop: events and totals of two groups (statsmodels effectsize_2proportions)."""
    from statsmodels.stats.meta_analysis import effectsize_2proportions, effectsize_smd
    w = mv_frame(table)
    kind = opt.get("input", "se")
    taken: list[str] = []
    roles = {"se": [("effect", tr("効果量", "the effect")), ("se", tr("標準誤差", "the standard error"))],
             "var": [("effect", tr("効果量", "the effect")), ("se", tr("分散", "the variance"))],
             "smd": [("m1", tr("群 1 の平均", "the mean of group 1")), ("sd1", tr("群 1 の SD", "the SD of group 1")), ("n1", tr("群 1 の n", "the n of group 1")),
                     ("m2", tr("群 2 の平均", "the mean of group 2")), ("sd2", tr("群 2 の SD", "the SD of group 2")), ("n2", tr("群 2 の n", "the n of group 2"))],
             "prop": [("e1", tr("群 1 のイベント数", "the events of group 1")), ("t1", tr("群 1 の総数", "the total of group 1")),
                      ("e2", tr("群 2 のイベント数", "the events of group 2")), ("t2", tr("群 2 の総数", "the total of group 2"))]}
    if kind not in roles:
        raise TableError(tr(f"未対応の入力の種類です: {kind}", f"Unknown kind of input: {kind}"))
    cols = [_meta_col(w, opt, key, what, taken) for key, what in roles[kind]]
    label = opt.get("label") if opt.get("label") in w.columns and opt.get("label") not in cols else None
    d = w[cols].dropna()
    if len(d) < 2:
        raise TableError(tr("メタ解析には、値のそろった研究(行)が 2 つ以上必要です。", "A meta-analysis needs at least two studies (rows) with every value."))
    v = [d[c].to_numpy(float) for c in cols]
    ratio, measure, methods = False, tr("効果量", "Effect"), []
    if kind in ("se", "var"):
        eff, var = v[0], (v[1] ** 2 if kind == "se" else v[1])
        if np.any(v[1] <= 0):
            raise TableError(tr("標準誤差(分散)は 0 より大きい値にしてください。", "Every standard error (variance) must be greater than 0."))
        measure = cols[0]
    elif kind == "smd":
        if np.any(v[1] <= 0) or np.any(v[4] <= 0) or np.any(v[2] < 2) or np.any(v[5] < 2):
            raise TableError(tr("SD は 0 より大きく、n は 2 以上にしてください。", "Every SD must be greater than 0 and every n at least 2."))
        eff, var = (np.asarray(a, float) for a in effectsize_smd(v[0], v[1], v[2], v[3], v[4], v[5]))
        measure = tr("標準化した平均の差(Hedges の g)", "Standardized mean difference (Hedges' g)")
        methods.append("statsmodels.stats.meta_analysis.effectsize_smd")
    else:
        stat = opt.get("statistic", "rr")
        if stat not in MEASURES:
            raise TableError(tr(f"未対応の効果量です: {stat}", f"Unknown effect measure: {stat}"))
        for a in v:
            if np.any(a < 0) or np.any(np.abs(a - np.round(a)) > 1e-9):
                raise TableError(tr("イベント数と総数は 0 以上の整数にしてください。", "Events and totals must be whole numbers, 0 or more."))
        if np.any(v[0] > v[1]) or np.any(v[2] > v[3]) or np.any(v[1] == 0) or np.any(v[3] == 0):
            raise TableError(tr("イベント数は総数以下に、総数は 1 以上にしてください。", "Events cannot exceed the total, and every total must be at least 1."))
        with np.errstate(all="ignore"):
            eff, var = (np.asarray(a, float) for a in effectsize_2proportions(v[0], v[1], v[2], v[3], statistic=MEASURES[stat][0]))
        ratio = MEASURES[stat][1]
        measure = {"diff": tr("リスク差", "Risk difference"), "rr": tr("log リスク比", "Log risk ratio"), "or": tr("log オッズ比", "Log odds ratio")}[stat]
        methods.append(f"statsmodels.stats.meta_analysis.effectsize_2proportions(statistic='{MEASURES[stat][0]}')")
        if not (np.all(np.isfinite(eff)) and np.all(np.isfinite(var)) and np.all(var > 0)):
            raise TableError(tr("イベント数が 0(または全員がイベント)の群があり、効果量かその分散を計算できません。その研究を除くか、効果量と標準誤差を別に計算して入力してください(0 のセルの補正はしていません)。",
                                "A group has no events (or only events), so the effect or its variance cannot be computed. Leave that study out, or enter effects and standard errors computed elsewhere (no correction for zero cells is applied)."))
    names = [f"{tr('研究', 'Study')} {int(i) + 1}" for i in d.index]
    if label:
        lab = w.loc[d.index, label]
        names = [n if pd.isna(x) else (str(x) if isinstance(x, str) else f"{x:g}") for n, x in zip(names, lab)]
    if len(set(names)) != len(names):  # the same label twice: keep them apart
        names = [f"{n} ({int(i) + 1})" for n, i in zip(names, d.index)]
    return {"eff": eff, "var": var, "names": names, "ratio": ratio, "measure": measure, "methods": methods, "kind": kind, "cols": cols, "label": label, "n": len(d)}


def meta_analysis(table: dict, opt: dict) -> dict:
    from statsmodels.stats.meta_analysis import combine_effects
    e = meta_effects(table, opt)
    conf = conf_of(opt)
    method = opt.get("method_re", "dl")
    if method not in ("dl", "pm"):
        raise TableError(tr(f"未対応の方法です: {method}", f"Unknown method: {method}"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = combine_effects(e["eff"], e["var"], method_re="chi2" if method == "dl" else "iterated", row_names=e["names"], alpha=1 - conf)
        sf = res.summary_frame(alpha=1 - conf)
        hom = res.test_homogeneity()
    if not np.all(np.isfinite(sf.loc[["fixed effect", "random effect"], ["eff", "sd_eff"]].to_numpy(float))):
        raise TableError(tr("統合した推定値を計算できませんでした。", "The pooled estimates could not be computed."))
    re_name = tr("変量効果 (DerSimonian-Laird)", "Random effects (DerSimonian-Laird)") if method == "dl" else tr("変量効果 (Paule-Mandel)", "Random effects (Paule-Mandel)")
    fe_name = tr("固定効果(逆分散法)", "Fixed effect (inverse variance)")
    lo_h, hi_h = tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")
    pooled = [(fe_name, "fixed effect"), (re_name, "random effect")]
    est = tr("推定値", "Estimate")
    s_pool = section(tr("統合した推定値", "Pooled estimates") + f": {e['measure']}", [tr("モデル", "Model"), est, tr("標準誤差", "Standard error"), lo_h, hi_h],
                     [[n, *[float(sf.loc[k, c]) for c in ("eff", "sd_eff", "ci_low", "ci_upp")]] for n, k in pooled])
    sections = [s_pool]
    ratio_name = None
    if e["ratio"]:
        ratio_name = tr("リスク比", "Risk ratio") if opt.get("statistic", "rr") == "rr" else tr("オッズ比", "Odds ratio")
        sections.append(section(tr("統合した推定値", "Pooled estimates") + f": {ratio_name}", [tr("モデル", "Model"), ratio_name, lo_h, hi_h],
                                [[n, *[float(np.exp(sf.loc[k, c])) for c in ("eff", "ci_low", "ci_upp")]] for n, k in pooled]))
    item, val = tr("項目", "Item"), tr("値", "Value")
    sections.append(section(tr("研究間の異質性", "Heterogeneity between studies"), [item, val], [
        [tr("Cochran の Q", "Cochran's Q"), float(res.q)], [tr("自由度", "Degrees of freedom"), int(res.df)], [tr("P 値(Q 検定)", "P value (Q test)"), float(hom.pvalue)],
        ["I² (%)", float(100 * res.i2)], ["H²", float(res.h2)], [tr("τ²(研究間の分散)", "tau² (between-study variance)"), float(res.tau2)]]))
    s_st = section(tr("各研究", "Studies"), [tr("研究", "Study"), e["measure"], tr("標準誤差", "Standard error"), lo_h, hi_h, tr("重み (%): 固定効果", "Weight (%): fixed effect"), tr("重み (%): 変量効果", "Weight (%): random effects")],
                   [[n, *[float(sf.loc[n, c]) for c in ("eff", "sd_eff", "ci_low", "ci_upp")], float(100 * sf.loc[n, "w_fe"]), float(100 * sf.loc[n, "w_re"])] for n in e["names"]])
    s_st["tab"] = tr("各研究", "Studies")
    sections.append(s_st)
    sections.append(section(tr("解析したデータ", "Data analyzed"), [item, val], [[tr("研究の数", "Number of studies"), e["n"]], [tr("使った列", "Columns used"), ", ".join(e["cols"])]]))
    notes = [tr("各研究を分散の逆数で重み付けして統合しています。固定効果モデルは、すべての研究が同じ効果を推定していると仮定します。変量効果モデルは、研究ごとに真の効果が違う(分散 τ²)と考え、重みを 1 / (分散 + τ²) にします。"
                + ("τ² は DerSimonian-Laird 法(モーメント法)で推定しています。" if method == "dl" else "τ² は Paule-Mandel 法(反復法)で推定しています。"),
                "The studies are combined with inverse-variance weights. The fixed-effect model assumes that every study estimates the same effect. The random-effects model lets the true effect differ "
                "between studies (variance tau²) and weights each study by 1 / (variance + tau²). "
                + ("tau² is estimated by the DerSimonian-Laird (moment) method." if method == "dl" else "tau² is estimated by the Paule-Mandel (iterative) method.")),
             tr("信頼区間は正規分布によります。統合した推定値の P 値は、ライブラリが返さないため出していません(信頼区間が 0 を含まなければ、その水準で有意です)。"
                "I² は、効果のばらつきのうち研究間の異質性による割合です。Q 検定は研究数が少ないと検出力が低いので、P 値が大きくても異質性がないとは言えません。",
                "The CIs use the normal distribution. No P value is given for the pooled estimates because the library does not return one (a CI that excludes 0 is significant at that level). "
                "I² is the share of the variability of the effects that is due to heterogeneity between studies. The Q test has little power with few studies: a large P value does not show that the studies are homogeneous.")]
    if e["kind"] == "smd":
        notes.append(tr("効果量は、群 1 − 群 2 の平均の差をプールした SD で割り、小標本の偏りを補正した値(Hedges の g)です。", "The effect is the difference of the means (group 1 − group 2) divided by the pooled SD, corrected for small-sample bias (Hedges' g)."))
    if e["kind"] == "prop":
        notes.append(tr("効果量は、群 1(処置)を群 2(対照)と比べた値です。リスク比とオッズ比は対数の尺度で統合し、結果を指数変換して比に戻しています。0 のセルの補正はしていません。",
                        "The effect compares group 1 (treatment) with group 2 (control). Risk ratios and odds ratios are pooled on the log scale and the results are exponentiated back to ratios. No correction for zero cells is applied."))
    studies = [{"name": n, "eff": float(sf.loc[n, "eff"]), "lo": float(sf.loc[n, "ci_low"]), "hi": float(sf.loc[n, "ci_upp"]), "w_fe": float(sf.loc[n, "w_fe"]), "w_re": float(sf.loc[n, "w_re"])} for n in e["names"]]
    forest = {"type": "forest", "groups": [], "values": [], "studies": studies, "ratio": bool(e["ratio"]),
              "pooled": [{"name": n, "eff": float(sf.loc[k, "eff"]), "lo": float(sf.loc[k, "ci_low"]), "hi": float(sf.loc[k, "ci_upp"]), "model": k.split()[0]} for n, k in pooled],
              "xTitle": (ratio_name + tr("(対数目盛)", " (log scale)")) if ratio_name else e["measure"]}
    refs_ = [REFS["cochran"], REFS["dl"] if method == "dl" else REFS["pm"], REFS["i2"], REFS["borenstein"]] + ([REFS["hedges"]] if e["kind"] == "smd" else [])
    return {"title": tr("メタ解析", "Meta-analysis"), "sections": sections, "notes": notes,
            "methods": [f"statsmodels.stats.meta_analysis.combine_effects(method_re='{'chi2' if method == 'dl' else 'iterated'}')" + "".join(f"; {m}" for m in e["methods"]) + f" — {lib('statsmodels')}"],
            "references": refs_, "graph": {"table": forest, "spec": {"legend": False}}}
