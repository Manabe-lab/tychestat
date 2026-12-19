"""Analyses of XY tables: linear regression and nonlinear curve fitting.

Fitting is done by statsmodels (linear) and lmfit (nonlinear, Levenberg-
Marquardt, unweighted). Every replicate is treated as its own point.
"""
from __future__ import annotations

import warnings

import numpy as np
import statsmodels.api as sm
from scipy import stats
from lmfit import Model

from .lang import tr
from .result import lib, refs, section
from .tables import TableError, to_long


# ---- model equations --------------------------------------------------------
def _logdose(x, Bottom, Top, LogEC50, HillSlope):
    return Bottom + (Top - Bottom) / (1 + 10 ** ((LogEC50 - x) * HillSlope))


def _dose(x, Bottom, Top, EC50, HillSlope):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return Bottom + (Top - Bottom) / (1 + (EC50 / x) ** HillSlope)


def _mm(x, Vmax, Km):
    return Vmax * x / (Km + x)


def _decay(x, Y0, Plateau, K):
    return (Y0 - Plateau) * np.exp(-K * x) + Plateau


def _assoc(x, Y0, Plateau, K):
    return Y0 + (Plateau - Y0) * (1 - np.exp(-K * x))


def _means(x, y):
    ux = np.unique(x)
    return ux, np.array([y[x == u].mean() for u in ux])


def _mid_x(x, y):
    ux, my = _means(x, y)
    mid = (my.min() + my.max()) / 2
    return float(ux[np.argmin(np.abs(my - mid))])


def _direction(x, y):
    ux, my = _means(x, y)
    return 1.0 if my[-1] >= my[0] else -1.0


def _g_logdose(x, y):
    return {"Bottom": float(y.min()), "Top": float(y.max()),
            "LogEC50": _mid_x(x, y), "HillSlope": _direction(x, y)}


def _g_dose(x, y):
    pos = x[x > 0]
    ec = _mid_x(x, y)
    if ec <= 0:
        ec = float(np.median(pos)) if len(pos) else 1.0
    return {"Bottom": float(y.min()), "Top": float(y.max()),
            "EC50": ec, "HillSlope": _direction(x, y)}


def _g_mm(x, y):
    return {"Vmax": float(y.max()), "Km": max(_mid_x(x, y), 1e-12)}


def _g_k(x, y):
    span = _mid_x(x, y) - float(x.min())
    if span <= 0:
        span = float(np.ptp(x)) / 3 or 1.0
    return float(np.log(2) / span)


def _g_decay(x, y):
    ux, my = _means(x, y)
    return {"Y0": float(my[0]), "Plateau": float(my[-1]), "K": _g_k(x, y)}


MODELS = {
    "logdose4": {
        "label": ("log(用量) vs 反応 — 可変勾配 (4 パラメータ)", "log(agonist) vs. response -- Variable slope (four parameters)"),
        "equation": "Y = Bottom + (Top − Bottom) / (1 + 10^((LogEC50 − X) × HillSlope))",
        "func": _logdose, "guess": _g_logdose,
        "params": ["Bottom", "Top", "LogEC50", "HillSlope"],
    },
    "dose4": {
        "label": ("用量 vs 反応 — 可変勾配 (4 パラメータ、X は濃度)", "[Agonist] vs. response -- Variable slope (four parameters)"),
        "equation": "Y = Bottom + (Top − Bottom) / (1 + (EC50 / X)^HillSlope)",
        "func": _dose, "guess": _g_dose,
        "params": ["Bottom", "Top", "EC50", "HillSlope"],
    },
    "mm": {
        "label": ("Michaelis-Menten / 一部位結合(双曲線)", "Michaelis-Menten / One site -- Specific binding"),
        "equation": "Y = Vmax × X / (Km + X)",
        "func": _mm, "guess": _g_mm, "params": ["Vmax", "Km"],
    },
    "decay1": {
        "label": ("一相性の指数減衰", "One phase decay"),
        "equation": "Y = (Y0 − Plateau) × exp(−K × X) + Plateau",
        "func": _decay, "guess": _g_decay, "params": ["Y0", "Plateau", "K"],
    },
    "assoc1": {
        "label": ("一相性の指数会合", "One phase association"),
        "equation": "Y = Y0 + (Plateau − Y0) × (1 − exp(−K × X))",
        "func": _assoc, "guess": _g_decay, "params": ["Y0", "Plateau", "K"],
    },
}


def _xy_groups(table: dict):
    df = to_long(table)
    if df.empty:
        raise TableError(tr("データがありません。X 列に数値が入っているか確認してください。", "There are no data. Check that the X column holds numbers."))
    out = {}
    for g in [str(g) for g in table.get("groups", [])]:
        d = df[df["group"] == g]
        if len(d):
            out[g] = (d["x"].to_numpy(float), d["value"].to_numpy(float))
    return out


def linear_regression(table: dict, opt: dict) -> dict:
    groups = _xy_groups(table)
    names = [tr("傾き", "Slope"), tr("傾きの SE", "Slope: Std. Error"), tr("傾き 95% CI 下限", "Slope: 95% CI, lower"), tr("傾き 95% CI 上限", "Slope: 95% CI, upper"),
             tr("Y 切片", "Y-intercept"), tr("Y 切片の SE", "Y-intercept: Std. Error"), tr("Y 切片 95% CI 下限", "Y-intercept: 95% CI, lower"), tr("Y 切片 95% CI 上限", "Y-intercept: 95% CI, upper"),
             tr("R²", "R squared"), "F", tr("P 値(傾き ≠ 0)", "P value (slope significantly non-zero?)"), tr("残差の自由度", "DFd"), tr("点の数", "Number of points")]
    rows = {n: [n] for n in names}
    curves, notes = [], []
    for g, (x, y) in groups.items():
        if len(np.unique(x)) < 2 or len(x) < 3:
            raise TableError(tr(f"「{g}」: 回帰には X の異なる 3 点以上が必要です。", f"\"{g}\": regression needs at least three points with different X values."))
        # X centred on its mean: the same line, and accurate when X is far from 0 (dates, X + 10^9 ...).
        # The Y-intercept (Y at X = 0) and its SE and CI are the contrast [1, -mean X] of the centred fit.
        xbar = float(np.mean(x))
        res = sm.OLS(y, sm.add_constant(x - xbar)).fit()
        ci = res.conf_int(0.05)
        y0 = res.t_test([1.0, -xbar])
        ci0 = np.ravel(y0.conf_int(0.05))
        vals = [res.params[1], res.bse[1], ci[1][0], ci[1][1],
                float(np.ravel(y0.effect)[0]), float(np.ravel(y0.sd)[0]), ci0[0], ci0[1],
                res.rsquared, res.fvalue, res.f_pvalue, res.df_resid, int(res.nobs)]
        for n, v in zip(names, vals):
            rows[n].append(v)
        xs = np.linspace(x.min(), x.max(), 100)
        curves.append({"group": g, "x": xs, "y": res.params[0] + res.params[1] * (xs - xbar)})
    notes.append(tr("反復値は 1 点ずつ個別の点として扱っています(平均してからの回帰ではありません)。", "Each replicate is treated as an individual point (the regression is not fitted to the means)."))
    return {
        "title": tr("線形回帰", "Linear regression"),
        "sections": [section(tr("最適値", "Best-fit values"), ["", *groups.keys()], list(rows.values()))],
        "notes": notes,
        "methods": [f"statsmodels.api.OLS — {lib('statsmodels')}"],
        "curves": curves,
    }


# Convergence criteria. lmfit's leastsq (MINPACK lmdif) stops at the first iteration whose relative reduction of
# the sum-of-squares is below ftol (or whose relative change of the parameters is below xtol). "medium" keeps
# lmfit's defaults (ftol = xtol = 1.49e-8, below a 0.0001% = 1e-6 change); "strict" uses 1e-10.
FIT_KWS = {"medium": {}, "strict": {"ftol": 1e-10, "xtol": 1e-10, "gtol": 0.0, "maxfev": 200000}}
UNSTABLE_CONDITION = 10 / float(np.sqrt(np.finfo(float).eps))  # 10 / sqrt(machine epsilon), about 6.7e8


BETTER_FIT = 1e-3  # a second fit counts as clearly better when its sum of squares is at least 0.1% smaller


def improvement(ss_entered: float, ss_auto: float) -> float | None:
    """(SS from the values entered - SS from the automatic values) / SS from the values entered, when it reaches
    BETTER_FIT; otherwise None. Both sums of squares unrounded, from the same data, model and constraints. This is a
    rule for the note only; it has nothing to do with the convergence criterion of the solver."""
    if not (np.isfinite(ss_entered) and np.isfinite(ss_auto)) or ss_entered <= 0:
        return None
    gain = (ss_entered - ss_auto) / ss_entered
    return float(gain) if gain >= BETTER_FIT else None


def _convergence(opt: dict) -> str:
    return "strict" if opt.get("convergence") == "strict" else "medium"


def nonlinear(table: dict, opt: dict) -> dict:
    key = opt.get("model", "logdose4")
    if key not in MODELS:
        raise TableError(tr(f"未対応のモデルです: {key}", f"Unknown model: {key}"))
    spec = MODELS[key]
    fixed = {k: float(v) for k, v in (opt.get("fixed") or {}).items()
             if k in spec["params"] and v not in (None, "")}
    initial = {}
    for k, v in (opt.get("initial") or {}).items():
        if k in spec["params"] and k not in fixed and v not in (None, ""):
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise TableError(tr(f"初期値「{k}」が数値ではありません: {v}", f"The initial value of {k} is not a number: {v}")) from None
            if np.isfinite(f):
                initial[k] = f
    fit_kws = FIT_KWS[_convergence(opt)]
    groups = _xy_groups(table)
    pnames = spec["params"]
    best = {p: [p] for p in pnames}
    se = {p: [tr(f"{p} の SE", f"{p}: Std. Error")] for p in pnames}
    lo = {p: [tr(f"{p} 95% CI 下限", f"{p}: 95% CI (profile likelihood), lower")] for p in pnames}
    hi = {p: [tr(f"{p} 95% CI 上限", f"{p}: 95% CI (profile likelihood), upper")] for p in pnames}
    extra_name = {"logdose4": "EC50 (= 10^LogEC50)"}.get(key)
    ex_lo = tr(f"{extra_name} 95% CI 下限", f"{extra_name}: 95% CI, lower")
    ex_hi = tr(f"{extra_name} 95% CI 上限", f"{extra_name}: 95% CI, upper")
    extra = {k: [k] for k in ([extra_name, ex_lo, ex_hi] if extra_name else [])}
    gof_names = [tr("自由度", "Degrees of Freedom"), tr("R²", "R squared"), tr("残差平方和", "Sum of Squares"), "Sy.x", tr("点の数", "Number of points"), tr("収束", "Converged?")]
    gof = {n: [n] for n in gof_names}
    init_rows = {p: [p] for p in pnames}
    curves, notes = [], []
    resid_pts = []

    for g, (x, y) in groups.items():
        if key == "dose4" and np.any(x < 0):
            raise TableError(tr("このモデルでは X(濃度)は 0 以上である必要があります。", "For this model X (concentration) must not be negative."))
        nvary = len(pnames) - len(fixed)
        if len(x) <= nvary:
            raise TableError(tr(f"「{g}」: 点の数({len(x)})が推定するパラメータ数({nvary})以下です。", f"\"{g}\": the number of points ({len(x)}) does not exceed the number of fitted parameters ({nvary})."))
        auto = spec["guess"](x, y)
        guess = {**auto, **initial}  # initial values entered replace the automatic ones
        model = Model(spec["func"], independent_vars=["x"])
        params = model.make_params(**guess)
        for p, v in fixed.items():
            params[p].set(value=v, vary=False)
        for p in pnames:
            init_rows[p].append(params[p].value)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = model.fit(y, params, x=x, fit_kws=fit_kws)
            except (OverflowError, FloatingPointError, ValueError) as e:
                # the search wandered to values where the equation cannot be evaluated (overflow, NaN)
                raise TableError(tr(f"「{g}」: あてはめの途中で式の値が計算できなくなりました(桁あふれ、または数にならない値)。初期値が解から遠すぎる可能性があります。初期値を入力し直すか、パラメータを固定してください。",
                                    f"\"{g}\": the equation could not be evaluated during the fit (overflow or not-a-number values). The initial values may be too far from the solution. "
                                    "Enter other initial values, or hold a parameter constant.")) from e
        if any(guess[p] != auto[p] for p in initial):
            # the result reported is the fit from the values entered; a second fit from the automatic initial values
            # only tells whether a clearly better solution exists (a fit can stop at a worse one without any sign)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p_auto = model.make_params(**auto)
                    for p, v in fixed.items():
                        p_auto[p].set(value=v, vary=False)
                    alt = model.fit(y, p_auto, x=x, fit_kws=fit_kws)
            except (OverflowError, FloatingPointError, ValueError):
                alt = None
            gain = improvement(res.chisqr, alt.chisqr) if alt is not None and alt.success else None
            if gain is not None:
                notes.append(tr(f"「{g}」: 自動の初期値からあてはめ直すと、残差平方和が {res.chisqr:.6g} から {alt.chisqr:.6g} に下がりました({gain * 100:.4g}% の改善)。"
                                "ここに示しているのは入力した初期値からの結果で、最良の解ではない可能性があります。初期値を空欄にして再計算すると、自動の初期値からの結果になります。",
                                f"\"{g}\": a fit from the automatic initial values lowered the sum of squares from {res.chisqr:.6g} to {alt.chisqr:.6g} (an improvement of {gain * 100:.4g}%). "
                                "The results shown are those from the values entered and may not be the best solution. Clear the initial values and fit again to get the fit from the automatic ones."))
        ci = None
        if res.errorbars and res.nfree > 0:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ci = res.conf_interval(sigmas=[0.95])
            except Exception:
                ci = None
        if ci is None:
            notes.append(tr(f"「{g}」: 95% CI(プロファイル尤度)を計算できませんでした。あてはめが不安定な可能性があります。", f"\"{g}\": the profile-likelihood 95% CI could not be computed; the fit may be unstable."))
        for p in pnames:
            par = res.params[p]
            best[p].append(par.value)
            se[p].append(None if not par.vary else par.stderr)
            if ci and p in ci:
                lo[p].append(ci[p][0][1])
                hi[p].append(ci[p][-1][1])
            else:
                lo[p].append(None)
                hi[p].append(None)
        if extra_name:
            v = res.params["LogEC50"].value
            extra[extra_name].append(10 ** v)
            l, h = lo["LogEC50"][-1], hi["LogEC50"][-1]
            extra[ex_lo].append(None if l is None else 10 ** l)
            extra[ex_hi].append(None if h is None else 10 ** h)
        sy = float(np.sqrt(res.redchi)) if res.nfree > 0 else None
        for n, v in zip(gof_names, [res.nfree, res.rsquared, res.chisqr, sy,
                                    res.ndata, tr("はい", "Yes") if res.success else tr("いいえ", "No")]):
            gof[n].append(v)
        if not res.success:
            notes.append(tr(f"「{g}」: 収束しませんでした({res.message})。", f"\"{g}\": the fit did not converge ({res.message})."))
        else:
            bad = _unstable(res, x)
            no_se = [p for p in pnames if res.params[p].vary and (res.params[p].stderr is None or not np.isfinite(res.params[p].stderr))]
            if bad or no_se:
                lst = ", ".join(bad or no_se)
                notes.append(tr(f"「{g}」: 不安定(Unstable)なパラメータがあります: {lst}。データからこの値が決まっていません(あてはめたあとの Hessian 行列の条件数が "
                                "10/√ε ≈ 6.7×10⁸ を超える)。その標準誤差と信頼区間は信頼できません。初期値が悪く別の解に止まったか、"
                                "モデルがデータに対して複雑すぎる可能性があります。「初期値」で値を入れて再計算するか、パラメータを固定してください。",
                                f"\"{g}\": unstable parameter(s): {lst}. The data do not determine them (the condition number of the Hessian matrix after the fit "
                                "exceeds 10/sqrt(epsilon), about 6.7e8). Their standard errors and confidence intervals cannot be trusted. "
                                "The fit may have stopped at a wrong solution from poor initial values, or the model may be too complex for the data. "
                                "Enter initial values and fit again, or hold a parameter constant."))
        if key == "dose4" and np.all(x[x > 0] > 0) and x[x > 0].size:
            xs = np.geomspace(x[x > 0].min(), x.max(), 200)
        else:
            xs = np.linspace(x.min(), x.max(), 200)
        curves.append({"group": g, "x": xs, "y": res.eval(x=xs)})
        pred = np.asarray(res.eval(x=x), float)
        resid_pts.append((g, np.asarray(x, float), np.asarray(y, float), pred, np.asarray(y, float) - pred))

    cols = ["", *groups.keys()]
    rows = []
    for p in pnames:
        rows += [best[p]]
    for p in pnames:
        if p not in fixed:
            rows += [se[p], lo[p], hi[p]]
    rows += list(extra.values())
    if fixed:
        notes.append(tr("固定したパラメータ: ", "Parameters held constant: ") + ", ".join(f"{k} = {v:g}" for k, v in fixed.items()))
    notes += [
        tr("重みづけなしの最小二乗法。反復値は 1 点ずつ個別の点として扱っています。", "Unweighted least squares; each replicate is treated as an individual point."),
        tr("95% CI は lmfit のプロファイル尤度法(F 検定に基づく非対称の区間)です。SE は漸近的な標準誤差です。",
           "95% CIs are profile-likelihood (asymmetrical) intervals from lmfit; the standard errors are asymptotic."),
    ]
    return {
        "title": tr(f"非線形回帰: {spec['label'][0]}", f"Nonlin fit: {spec['label'][1]}"),
        "sections": [
            section(tr("最適値", "Best-fit values"), cols, rows),
            section(tr("あてはまりの良さ", "Goodness of Fit"), cols, list(gof.values())),
            section(tr("初期値", "Initial values"), cols, list(init_rows.values())),
        ],
        "notes": [tr("式: ", "Equation: ") + spec["equation"], *notes],
        "references": refs("marquardt", "profile"),
        "methods": [f"lmfit.Model.fit (leastsq) / ModelResult.conf_interval — {lib('lmfit')}"],
        "curves": curves,
        "graphs": _residual_graphs(resid_pts, table.get("xTitle") or "X"),
    }


def _points_table(pts: list[tuple], x_title: str) -> dict:
    """An XY table from (group, xs, ys) point sets (each point in its own row)."""
    names = [g for g, _, _ in pts]
    rows, labels = [], []
    for j, (_g, xs, ys) in enumerate(pts):
        for xv, yv in zip(xs, ys):
            labels.append(repr(float(xv)))
            rows.append([[repr(float(yv))] if k == j else [] for k in range(len(names))])
    return {"type": "xy", "groups": names, "nrep": 1, "xTitle": x_title, "rowLabels": labels, "values": rows}


def _residual_graphs(pts: list[tuple], x_title: str) -> list[dict]:
    """Residual graphs of a nonlinear fit: residuals vs X, residuals vs predicted Y,
    homoscedasticity (|residual| vs predicted Y), QQ plot and actual vs predicted Y."""
    if not pts:
        return []
    base = {"error": "none", "showPoints": True, "connect": False, "legend": len(pts) > 1}
    qq = []
    for g, _x, _y, _p, r in pts:
        if len(r) >= 3:
            (osm, osr), _fit = stats.probplot(r, dist="norm")
            qq.append((g, osr, osm * float(np.std(r, ddof=1))))  # X = actual residuals, Y = residuals expected if Gaussian
    lim = [float(min(np.min(a) for _, a, _ in qq) if qq else 0), float(max(np.max(a) for _, a, _ in qq) if qq else 1)]
    return [
        {"key": "resid_x", "name": tr("残差 対 X", "Residuals vs X"), "table": _points_table([(g, x, r) for g, x, _y, _p, r in pts], x_title),
         "spec": {**base, "hLines": "0", "yLabel": tr("残差", "Residual"), "xLabel": x_title}},
        {"key": "resid_pred", "name": tr("残差 対 予測値", "Residuals vs predicted Y"), "table": _points_table([(g, p, r) for g, _x, _y, p, r in pts], tr("予測された Y", "Predicted Y")),
         "spec": {**base, "hLines": "0", "yLabel": tr("残差", "Residual"), "xLabel": tr("予測された Y", "Predicted Y")}},
        {"key": "homosced", "name": tr("等分散のプロット", "Homoscedasticity plot"), "table": _points_table([(g, p, np.abs(r)) for g, _x, _y, p, r in pts], tr("予測された Y", "Predicted Y")),
         "spec": {**base, "yLabel": tr("残差の絶対値", "Absolute residual"), "xLabel": tr("予測された Y", "Predicted Y"), "yMin": 0}},
        {"key": "qq", "name": tr("QQ プロット", "QQ plot"), "table": _points_table(qq, tr("実際の残差", "Actual residual")),
         "spec": {**base, "yLabel": tr("ガウス分布なら期待される残差", "Predicted residual (Gaussian)"), "xLabel": tr("実際の残差", "Actual residual"),
                  "curves": [{"group": g, "x": lim, "y": lim} for g, _a, _b in qq[:1]]}},
        {"key": "actual_pred", "name": tr("実測 対 予測値", "Actual vs predicted"), "table": _points_table([(g, p, y) for g, _x, y, p, _r in pts], tr("予測された Y", "Predicted Y")),
         "spec": {**base, "yLabel": tr("実測の Y", "Actual Y"), "xLabel": tr("予測された Y", "Predicted Y")}},
    ]


def _unstable(res, x) -> list[str]:
    """Test for "unstable" parameters:
    after the fit, the Hessian matrix (here J'J of the unweighted least-squares fit, J = the numerical Jacobian of
    the curve at the best-fit values) is checked; if its condition number exceeds 10 / sqrt(machine epsilon), the
    parameter whose removal lowers the condition most is marked unstable and its row and column are removed, and
    this is repeated until the condition is low enough. The matrix is scaled to a unit diagonal first, so that the
    units of the parameters do not matter."""
    from scipy.optimize import approx_fprime
    names = [p for p in res.params if res.params[p].vary]
    if not names:
        return []
    held = {p: res.params[p].value for p in res.params if not res.params[p].vary}
    best = np.array([res.params[p].value for p in names], float)
    with np.errstate(all="ignore"):
        jac = np.atleast_2d(approx_fprime(best, lambda v: np.asarray(res.model.func(x, **held, **dict(zip(names, v))), float)))
    if not np.all(np.isfinite(jac)):
        return names
    hess = jac.T @ jac
    d = np.sqrt(np.diag(hess))
    out = [n for n, v in zip(names, d) if v == 0]  # the curve does not depend on this parameter at all
    keep = [i for i, v in enumerate(d) if v > 0]

    def cond(idx):
        return float(np.linalg.cond(hess[np.ix_(idx, idx)] / np.outer(d[idx], d[idx]))) if idx else 1.0

    while len(keep) > 1 and not cond(keep) <= UNSTABLE_CONDITION:
        worst = min(keep, key=lambda i: cond([j for j in keep if j != i]))
        out.append(names[worst])
        keep.remove(worst)
    return [n for n in names if n in out]


def model_catalog() -> list[dict]:
    return [{"key": k, "label": tr(*v["label"]), "equation": v["equation"], "params": v["params"]}
            for k, v in MODELS.items()]
