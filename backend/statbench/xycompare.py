"""Nonlinear regression: comparing the fits of two models to the same data.

Both models are fitted by lmfit exactly as the ordinary nonlinear regression does (xy.nonlinear).
Every number of the comparison is a value lmfit reports:

- AIC and BIC: ``ModelResult.aic`` and ``ModelResult.bic``. lmfit defines them as
  n ln(SS / n) + 2 k and n ln(SS / n) + ln(n) k, with k = the number of fitted parameters. Other
  software adds constants (R: the full Gaussian log-likelihood, and the residual variance counted as
  a parameter), so the raw values differ from R's AIC() / BIC(); the difference between two models
  fitted to the same data is the same. lmfit has no AICc (small-sample correction), so none is shown.
- F test (extra sum of squares), for nested models only: ``lmfit.confidence.f_compare(larger, smaller)``.
  It returns the cumulative probability of the F distribution at the observed F, so P = 1 - that value;
  F itself is read back from the same probability with scipy.stats.f.ppf.

Two models are known to be nested when they use the same equation and one of them holds constant
everything the other does (at the same values) plus at least one more parameter. Otherwise the app
cannot know that they are nested, and the F test is not done.
"""
from __future__ import annotations

import warnings

import numpy as np
from lmfit import Model
from lmfit.confidence import f_compare
from scipy import stats

from . import xy
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError

REFS = {
    "akaike": "Akaike H (1974) A new look at the statistical model identification. IEEE Trans Autom Control 19:716-723.",
    "schwarz": "Schwarz G (1978) Estimating the dimension of a model. Ann Stat 6:461-464.",
    "bates_watts": "Bates DM, Watts DG (1988) Nonlinear Regression Analysis and Its Applications. Wiley, New York (section 3.10, comparing models).",
    "lmfit": "Newville M, Stensitzki T, Allen DB, Ingargiola A (2014) LMFIT: non-linear least-square minimization and curve-fitting for Python. Zenodo. doi:10.5281/zenodo.11813",
}


def _fixed(spec: dict, raw) -> dict:
    out = {}
    for k, v in (raw or {}).items():
        if k in spec["params"] and v not in (None, ""):
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise TableError(tr(f"固定する値「{k}」が数値ではありません: {v}", f"The constant value of {k} is not a number: {v}")) from None
            if np.isfinite(f):
                out[k] = f
    return out


def _initial(spec: dict, fixed: dict, raw) -> dict:
    out = {}
    for k, v in (raw or {}).items():
        if k in spec["params"] and k not in fixed and v not in (None, ""):
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue  # xy.nonlinear reports it
            if np.isfinite(f):
                out[k] = f
    return out


def model_options(opt: dict) -> tuple[dict, dict]:
    """The options of the two fits, each in the form xy.nonlinear takes."""
    k1 = opt.get("model", "logdose4")
    k2 = opt.get("model2") or k1
    for k in (k1, k2):
        if k not in xy.MODELS:
            raise TableError(tr(f"未対応のモデルです: {k}", f"Unknown model: {k}"))
    conv = xy._convergence(opt)
    f1, f2 = _fixed(xy.MODELS[k1], opt.get("fixed")), _fixed(xy.MODELS[k2], opt.get("fixed2"))
    # initial values entered for model 1 also start model 2 when it is the same equation, unless it has its own
    init2 = opt.get("initial2") if opt.get("initial2") is not None else (opt.get("initial") if k1 == k2 else {})
    o1 = {"model": k1, "fixed": f1, "initial": _initial(xy.MODELS[k1], f1, opt.get("initial")), "convergence": conv}
    o2 = {"model": k2, "fixed": f2, "initial": _initial(xy.MODELS[k2], f2, init2), "convergence": conv}
    return o1, o2


def nesting(o1: dict, o2: dict) -> int | None:
    """Which model is the simpler one of a nested pair: 1, 2, or None when the pair is not known to be nested.
    Same equation, and the simpler model holds constant every parameter the other one does (same values) and more."""
    if o1["model"] != o2["model"]:
        return None
    f1, f2 = o1["fixed"], o2["fixed"]

    def inside(small: dict, big: dict) -> bool:
        return len(small) < len(big) and all(k in big and big[k] == v for k, v in small.items())

    if inside(f1, f2):
        return 2
    if inside(f2, f1):
        return 1
    return None


def _fit(o: dict, x, y):
    """The same fit as xy.nonlinear (automatic initial values replaced by the ones entered, constants held)."""
    spec = xy.MODELS[o["model"]]
    guess = {**spec["guess"](x, y), **o["initial"]}
    model = Model(spec["func"], independent_vars=["x"])
    params = model.make_params(**guess)
    for p, v in o["fixed"].items():
        params[p].set(value=v, vary=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(y, params, x=x, fit_kws=xy.FIT_KWS[o["convergence"]])


def _name(o: dict) -> str:
    """Short description of a model: its equation's name and what is held constant."""
    label = tr(*xy.MODELS[o["model"]]["label"])
    if o["fixed"]:
        label += tr("、固定: ", "; constant: ") + ", ".join(f"{k} = {v:g}" for k, v in o["fixed"].items())
    return label


def f_test(larger, smaller) -> dict:
    """Extra-sum-of-squares F test from lmfit. `larger` is the fit with more fitted parameters."""
    dfn, dfd = int(larger.nvarys - smaller.nvarys), int(larger.nfree)
    with np.errstate(all="ignore"):
        prob = float(f_compare(larger, smaller))  # F cumulative probability at the observed F
        f_value = float(stats.f.ppf(prob, dfn, dfd))
    return {"p": 1.0 - prob, "F": f_value if np.isfinite(f_value) else None, "dfn": dfn, "dfd": dfd}


def nonlinear_compare(table: dict, opt: dict) -> dict:
    o1, o2 = model_options(opt)
    if o1["model"] == o2["model"] and o1["fixed"] == o2["fixed"]:
        raise TableError(tr("2 つのモデルが同じです。2 つ目のモデルは、別の式にするか、固定するパラメータを変えてください。",
                            "The two models are the same. Choose another equation for the second model, or hold different parameters constant."))
    try:
        alpha = float(opt.get("alpha") or 0.05)
    except (TypeError, ValueError):
        alpha = 0.05
    if not 0 < alpha < 1:
        alpha = 0.05
    # the full tables of each fit (best-fit values, CIs, goodness of fit, notes), as the ordinary analysis gives them
    r1, r2 = xy.nonlinear(table, o1), xy.nonlinear(table, o2)
    groups = xy._xy_groups(table)
    simpler = nesting(o1, o2)
    m1, m2 = tr("モデル 1", "Model 1"), tr("モデル 2", "Model 2")
    names = {1: m1, 2: m2}
    item, val = tr("項目", "Item"), tr("値", "Value")
    many = len(groups) > 1
    sections, notes, curves = [], [], []
    notes.append(f"{m1}: {_name(o1)} — {xy.MODELS[o1['model']]['equation']}")
    notes.append(f"{m2}: {_name(o2)} — {xy.MODELS[o2['model']]['equation']}")
    unconverged = False
    for g, (x, y) in groups.items():
        fa, fb = _fit(o1, x, y), _fit(o2, x, y)
        fits = {1: fa, 2: fb}
        unconverged = unconverged or not (fa.success and fb.success)
        pnames = list(dict.fromkeys(xy.MODELS[o1["model"]]["params"] + xy.MODELS[o2["model"]]["params"]))

        def value(fit, o, p):
            if p not in fit.params:
                return ""
            v = float(fit.params[p].value)
            return tr(f"{v:.6g}(固定)", f"{v:.6g} (constant)") if p in o["fixed"] else v

        rows = [[tr("推定したパラメータの数", "Number of fitted parameters"), int(fa.nvarys), int(fb.nvarys)],
                [tr("自由度", "Degrees of Freedom"), int(fa.nfree), int(fb.nfree)],
                [tr("残差平方和", "Sum of Squares"), float(fa.chisqr), float(fb.chisqr)],
                [tr("R²", "R squared"), float(fa.rsquared), float(fb.rsquared)],
                ["Sy.x", float(np.sqrt(fa.redchi)) if fa.nfree > 0 else None, float(np.sqrt(fb.redchi)) if fb.nfree > 0 else None],
                ["AIC", float(fa.aic), float(fb.aic)], ["BIC", float(fa.bic), float(fb.bic)],
                [tr("収束", "Converged?"), *[tr("はい", "Yes") if f.success else tr("いいえ", "No") for f in (fa, fb)]]]
        rows += [[p, value(fa, o1, p), value(fb, o2, p)] for p in pnames]
        head = f"{g}: " if many else ""
        sections.append(section(head + tr("2 つのあてはめ", "The two fits"), ["", m1, m2], rows))

        def lower(a, b):
            if np.isclose(a, b, rtol=1e-12, atol=1e-12):
                return tr("差なし", "No difference")
            return m1 if a < b else m2

        d_aic, d_bic = float(fb.aic - fa.aic), float(fb.bic - fa.bic)
        cmp_rows = [[tr("AIC の差(モデル 2 − モデル 1)", "Difference in AIC (model 2 - model 1)"), d_aic],
                    [tr("AIC で選ばれるモデル(小さい方)", "Preferred model by AIC (the lower)"), lower(fa.aic, fb.aic)],
                    [tr("BIC の差(モデル 2 − モデル 1)", "Difference in BIC (model 2 - model 1)"), d_bic],
                    [tr("BIC で選ばれるモデル(小さい方)", "Preferred model by BIC (the lower)"), lower(fa.bic, fb.bic)]]
        if simpler is not None:
            small, big = fits[simpler], fits[3 - simpler]
            if big.nfree < 1 or not big.chisqr > 1e-200 * big.ndata:
                cmp_rows.append([tr("F 検定(追加平方和)", "F test (extra sum of squares)"),
                                 tr("計算できません(複雑な方のモデルの残差の自由度か残差平方和が 0)", "Not computed (the more complex model has no residual degrees of freedom, or fits exactly)")])
            else:
                ft = f_test(big, small)
                cmp_rows += [
                    [tr("F 検定の帰無仮説(単純な方のモデル)", "F test: null hypothesis (the simpler model)"), names[simpler]],
                    [tr("対立仮説(複雑な方のモデル)", "Alternative hypothesis (the more complex model)"), names[3 - simpler]],
                    ["F", ft["F"] if ft["F"] is not None else tr("非常に大きい(P 値が 0 に丸まるため求まりません)", "very large (not recoverable: P rounds to 0)")],
                    [tr("F の自由度 (DFn, DFd)", "Degrees of freedom of F (DFn, DFd)"), f"{ft['dfn']}, {ft['dfd']}"],
                    [tr("P 値", "P value"), ft["p"]], [tr("P 値の要約", "P value summary"), stars(ft["p"])],
                    [tr(f"F 検定で選ばれるモデル (alpha = {alpha:g})", f"Preferred model by the F test (alpha = {alpha:g})"),
                     names[3 - simpler] if ft["p"] < alpha else names[simpler]]]
                if small.chisqr < big.chisqr * (1 - 1e-9):
                    notes.append(tr(f"「{g}」: 単純な方のモデルの残差平方和が、複雑な方より小さくなっています。入れ子のモデルでは起こらないはずなので、複雑な方のあてはめが最良の解に達していません。初期値を入れ直してください。F 検定の結果は使えません。",
                                    f"\"{g}\": the simpler model has the smaller sum of squares. That cannot happen with nested models, so the fit of the more complex model did not reach its best solution. Enter other initial values. The F test is not usable."))
        else:
            cmp_rows.append([tr("F 検定(追加平方和)", "F test (extra sum of squares)"), tr("行いません(入れ子のモデルと確認できない)", "Not done (the models are not known to be nested)")])
        sections.append(section(head + tr("モデルの比較", "Comparison of the models"), [item, val], cmp_rows))

        for k, (fit, o) in enumerate(((fa, o1), (fb, o2))):
            if o["model"] == "dose4" and x[x > 0].size:
                xs = np.geomspace(x[x > 0].min(), x.max(), 200)
            else:
                xs = np.linspace(x.min(), x.max(), 200)
            label = (f"{g}: " if many else "") + (m1 if k == 0 else m2)
            c = {"group": g, "x": xs, "y": fit.eval(x=xs), "label": label}
            if k == 1:
                c.update({"alt": True, "line": "--"})
            curves.append(c)

    for r, tab in ((r1, m1), (r2, m2)):
        for s in r["sections"]:
            sections.append({**s, "tab": tab})
        for n in r["notes"][1:]:  # the first note is the equation, given above
            if n not in notes and tr("固定したパラメータ: ", "Parameters held constant: ") not in n:
                notes.append(f"{tab}: {n}" if n.startswith(("「", "\"")) else n)
    notes += [
        tr(f"AIC と BIC は lmfit の値です(n·ln(残差平方和 / n) + 2k、n·ln(残差平方和 / n) + ln(n)·k。k は推定したパラメータの数)。小さい方のモデルが選ばれます。"
           "R などは定数を加えた定義を使うので値そのものは一致しませんが、同じデータにあてはめた 2 つのモデルの差は同じです。",
           "AIC and BIC are lmfit's values (n ln(SS / n) + 2k and n ln(SS / n) + ln(n) k; k = the number of fitted parameters). The model with the lower value is preferred. "
           "Other software (R, for example) adds constants, so the raw values differ, but the difference between two models fitted to the same data is the same."),
        tr("AICc(小標本の補正をした AIC)は lmfit にないため、示していません。点の数がパラメータの数に比べて少ないとき、AIC は複雑な方のモデルを選びやすくなります。",
           "AICc (AIC corrected for small samples) is not shown because lmfit does not provide it. With few points relative to the number of parameters, AIC tends to favour the more complex model."),
    ]
    if simpler is not None:
        notes.append(tr(f"F 検定(追加平方和の F 検定)は、入れ子のモデルでだけ有効です。ここでは {names[simpler]} が {names[3 - simpler]} のパラメータの一部を固定したもの(入れ子)なので行っています。"
                        f"帰無仮説は「単純な方({names[simpler]})が正しい」で、P 値が alpha より小さいとき複雑な方を選びます。lmfit.confidence.f_compare が返す F 分布の累積確率から P = 1 − 累積確率 としています。",
                        f"The F test (extra sum-of-squares F test) is valid only for nested models. It is done here because {names[simpler]} is {names[3 - simpler]} with some of its parameters held constant (nested). "
                        f"The null hypothesis is that the simpler model ({names[simpler]}) is correct; the more complex model is preferred when P is below alpha. "
                        "P = 1 - the cumulative F probability that lmfit.confidence.f_compare returns."))
    else:
        notes.append(tr("F 検定(追加平方和の F 検定)は入れ子のモデルでだけ有効です。この 2 つのモデルは、一方が他方のパラメータを固定したものではない(式が違う、または固定の仕方が入れ子でない)ため、入れ子と確認できず、F 検定は行っていません。AIC と BIC は入れ子でないモデルにも使えます。",
                        "The F test (extra sum-of-squares F test) is valid only for nested models. Here neither model is the other one with parameters held constant (the equations differ, or the constants do not nest), "
                        "so the models are not known to be nested and no F test is done. AIC and BIC can be used for models that are not nested."))
    if unconverged:
        notes.append(tr("収束していないあてはめがあります。その比較は信頼できません。", "A fit did not converge; its comparison cannot be trusted."))
    notes.append(tr("グラフでは、モデル 1 の曲線を実線、モデル 2 の曲線を破線で描きます。", "On the graph the curve of model 1 is solid and that of model 2 is dashed."))
    methods = [f"lmfit.Model.fit (leastsq): ModelResult.aic, ModelResult.bic — {lib('lmfit')}"]
    if simpler is not None:
        methods.append(f"lmfit.confidence.f_compare; scipy.stats.f.ppf — {lib('lmfit')}, {lib('scipy')}")
    return {
        "title": tr("非線形回帰: 2 つのモデルの比較", "Nonlin fit: comparison of two models"),
        "sections": sections, "notes": notes, "methods": methods + list(r1.get("methods") or []),
        "references": [REFS["akaike"], REFS["schwarz"], REFS["bates_watts"], REFS["lmfit"], *refs("marquardt", "profile")],
        "curves": curves, "graphs": r1.get("graphs") or [],
    }
