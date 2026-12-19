"""Notebook code for the comparison of two nonlinear models and for cumulative incidence with
competing risks. Like nbcode.py: plain calls to lmfit / scipy / scikit-survival, no TycheStat."""
from __future__ import annotations

import numpy as np

from . import cuminc, xy, xycompare
from .lang import tr
from .tables import to_long


def nonlinear_compare(var: str, table: dict, opt: dict) -> str:
    from .nbcode import _EQUATIONS, _col_levels
    o1, o2 = xycompare.model_options(opt)
    simpler = xycompare.nesting(o1, o2)
    df = to_long(table)
    lines = ["from lmfit import Model", "from lmfit.confidence import f_compare", ""]
    for n, o in ((1, o1), (2, o2)):
        lines += [_EQUATIONS[o["model"]].replace("def model(", f"def model{n}(", 1), ""]
    for n, o in ((1, o1), (2, o2)):
        spec = xy.MODELS[o["model"]]
        starts = {}
        for g in _col_levels(table):
            d = df[df["group"] == g]
            guess = {**spec["guess"](d["x"].to_numpy(float), d["value"].to_numpy(float)), **o["initial"], **o["fixed"]}
            starts[g] = {k: float(v) for k, v in guess.items()}
        lines += ["# " + tr(f"モデル {n} の初期値(データから決めた値。入力した値があればそれ)", f"initial values of model {n} (derived from the data, or as entered)"),
                  f"start{n} = {{", *[f"    {g!r}: {v!r}," for g, v in starts.items()], "}",
                  f"fixed{n} = {sorted(o['fixed'])!r}  # " + tr("固定するパラメータ", "parameters held constant"), ""]
    kws = xy.FIT_KWS[o1["convergence"]]
    lines += ["def fit(function, guess, fixed, d):",
              '    m = Model(function, independent_vars=["x"])',
              "    params = m.make_params(**guess)",
              "    for name in fixed:",
              "        params[name].set(vary=False)",
              f'    return m.fit(d["value"].to_numpy(float), params, x=d["x"].to_numpy(float), fit_kws={kws!r})  # ' + tr("重みなしの最小二乗法", "unweighted least squares"),
              "", "fits, comparison = {}, {}", "for name in start1:",
              f'    d = {var}[{var}["column"] == name]',
              "    fit1, fit2 = fit(model1, start1[name], fixed1, d), fit(model2, start2[name], fixed2, d)",
              "    fits[name] = (fit1, fit2)",
              "    # " + tr("AIC と BIC は lmfit の値(n ln(SS/n) + 2k、n ln(SS/n) + ln(n) k)。小さい方のモデルを選ぶ", "AIC and BIC as lmfit defines them (n ln(SS/n) + 2k, n ln(SS/n) + ln(n) k); the lower is preferred"),
              '    comparison[name] = {"SS": (fit1.chisqr, fit2.chisqr), "R squared": (fit1.rsquared, fit2.rsquared), "Sy.x": (np.sqrt(fit1.redchi), np.sqrt(fit2.redchi)),',
              '                        "AIC": (fit1.aic, fit2.aic), "BIC": (fit1.bic, fit2.bic),',
              '                        "AIC difference (2 - 1)": fit2.aic - fit1.aic, "BIC difference (2 - 1)": fit2.bic - fit1.bic}']
    if simpler is not None:
        big, small = (f"fit{3 - simpler}", f"fit{simpler}")
        lines += ["    # " + tr(f"F 検定(追加平方和): モデル {simpler} はモデル {3 - simpler} のパラメータを固定したもの(入れ子)。f_compare は F 分布の累積確率を返すので P = 1 − その値",
                                f"F test (extra sum of squares): model {simpler} is model {3 - simpler} with parameters held constant (nested). f_compare returns the cumulative F probability, so P = 1 - that value"),
                  f"    probability = f_compare({big}, {small})",
                  f"    dfn, dfd = {big}.nvarys - {small}.nvarys, {big}.nfree",
                  '    comparison[name].update({"F": stats.f.ppf(probability, dfn, dfd), "DFn": dfn, "DFd": dfd, "P": 1 - probability})']
    else:
        lines += ["    # " + tr("2 つのモデルは入れ子と確認できないので、F 検定は行わない", "the two models are not known to be nested: no F test")]
    lines += ["    print(name)", "    print(pd.Series(comparison[name]))",
              "    for k, f in enumerate((fit1, fit2), start=1):",
              "        print('model', k)",
              "        print(f.fit_report(show_correl=False))",
              "        try:",
              "            print(f.ci_report(sigmas=[0.95]))  # " + tr("プロファイル尤度による 95% CI", "profile-likelihood 95% CI"),
              "        except Exception as error:  # " + tr("標準誤差が求まらない(不安定な)あてはめでは CI も求まらない", "no CI when the fit gives no standard errors (unstable fit)"),
              '            print("no confidence intervals:", error)']
    return "\n".join(lines)


def cumulative_incidence(var: str, table: dict, opt: dict) -> str:
    from .nbcode import _conf
    conf = _conf(opt)
    ce = cuminc._num(opt.get("censor_code", 0))
    ce = 0 if ce is None else (int(ce) if ce == int(ce) else ce)
    want_ci = opt.get("ci", "log-log") != "none"
    var_type = opt.get("var_type") if opt.get("var_type") in cuminc.VAR_TYPES else "Aalen"
    lines = ["import warnings",
             "from sksurv.nonparametric import cumulative_incidence_competing_risks, kaplan_meier_estimator", "",
             "# " + tr(f"X > 0 で、コードが {ce}(打ち切り)か 1 以上の整数(イベントの種類)の行だけを使う", f"only rows with X > 0 and code {ce} (censored) or a whole number of 1 or more (the type of event)"),
             f"code = {var}['code']",
             f"d = {var}[({var}['time'] > 0) & ((code == {ce!r}) | ((code >= 1) & (code == code.round())))].copy()",
             f"d['event'] = np.where(d['code'] == {ce!r}, 0, d['code']).astype(int)",
             "groups = list(dict.fromkeys(d['column']))", "curves = {}", "",
             "for g in groups:",
             "    s = d[d['column'] == g]",
             "    types = sorted(t for t in s['event'].unique() if t > 0)",
             "    if not types:",
             "        continue",
             "    # " + tr("ライブラリはイベントの種類が 1..k と欠番なく並んでいることを求めるので、この群にある種類に番号を振り直す", "the library wants the types numbered 1..k without gaps: renumber the types present in this group"),
             "    number = s['event'].map({t: k + 1 for k, t in enumerate(types)}).fillna(0).astype(int).to_numpy()",
             "    time = s['time'].to_numpy(float)"]
    if want_ci:
        lines += ["    if len(types) == 1:  # " + tr("イベントが 1 種類だけ(競合なし): 1 − Kaplan-Meier。ライブラリの競合リスクの関数は 1 種類だけでは使えない", "one type of event only (nothing competes): 1 - Kaplan-Meier; the library's competing-risks function does not accept a single risk"),
                  f"        t, survival, km_ci = kaplan_meier_estimator(number > 0, time, conf_level={conf}, conf_type='log-log')",
                  "        curves[(g, types[0])] = curves[(g, 'any')] = pd.DataFrame({'time': t, 'cumulative incidence': 1 - survival, 'lower': 1 - km_ci[1], 'upper': 1 - km_ci[0]})",
                  "        continue",
                  "    with warnings.catch_warnings(record=True) as caught:",
                  "        warnings.simplefilter('always')",
                  f"        t, incidence, ci = cumulative_incidence_competing_risks(number, time, conf_level={conf}, conf_type='log-log', var_type={var_type!r})",
                  "    if any(issubclass(w.category, RuntimeWarning) for w in caught):  # " + tr("分散を計算できなかった(0 での割り算): 区間は使えない", "the variance could not be computed (division by zero): the limits are not usable"),
                  "        ci = np.full_like(ci, np.nan)",
                  "    for k, typ in enumerate(types):",
                  "        curves[(g, typ)] = pd.DataFrame({'time': t, 'cumulative incidence': incidence[k + 1], 'lower': ci[k + 1, 0], 'upper': ci[k + 1, 1]})",
                  "    # " + tr("いずれかのイベント: 1 − Kaplan-Meier(イベントなしの生存率)。区間はその log-log 区間を 1 から引いたもの", "any event: 1 - Kaplan-Meier (event-free survival); its interval is 1 minus the log-log interval"),
                  f"    _, survival, km_ci = kaplan_meier_estimator(number > 0, time, conf_level={conf}, conf_type='log-log')",
                  "    curves[(g, 'any')] = pd.DataFrame({'time': t, 'cumulative incidence': incidence[0], 'lower': 1 - km_ci[1], 'upper': 1 - km_ci[0]})"]
    else:
        lines += ["    if len(types) == 1:  # " + tr("イベントが 1 種類だけ(競合なし): 1 − Kaplan-Meier", "one type of event only (nothing competes): 1 - Kaplan-Meier"),
                  "        t, survival = kaplan_meier_estimator(number > 0, time)",
                  "        curves[(g, types[0])] = curves[(g, 'any')] = pd.DataFrame({'time': t, 'cumulative incidence': 1 - survival})",
                  "        continue",
                  "    t, incidence = cumulative_incidence_competing_risks(number, time)",
                  "    for k, typ in enumerate(types):",
                  "        curves[(g, typ)] = pd.DataFrame({'time': t, 'cumulative incidence': incidence[k + 1]})",
                  "    curves[(g, 'any')] = pd.DataFrame({'time': t, 'cumulative incidence': incidence[0]})"]
    lines += ["", "for key, curve in curves.items():", "    print(key)", "    print(curve.to_string())"]
    return "\n".join(lines)


GENERATORS = {"nonlinear_compare": nonlinear_compare, "cumulative_incidence": cumulative_incidence}
