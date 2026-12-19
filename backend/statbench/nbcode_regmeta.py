"""Notebook code (see nbcode.py) for the analyses of regmeta.py: plain calls to statsmodels and pingouin."""
from __future__ import annotations

from .lang import tr


def _alpha(opt: dict) -> float:
    from .nbcode import _conf
    return round(1 - _conf(opt), 10)


def _norm_code(opt: dict) -> str:
    from .regmeta import NORMS, _norm
    key = opt.get("norm", "huber")
    _norm(key)  # refuses an unknown name
    return f"sm.robust.norms.{NORMS[key][0]}()"


def robust_regression(var: str, table: dict, opt: dict) -> str:
    from .nbcode import _col_levels, _mv_design_code, _mv_parts
    a = _alpha(opt)
    asym = "# " + tr("標準誤差・信頼区間・P 値は漸近的な近似", "the standard errors, CIs and P values are asymptotic approximations")
    if table.get("type") == "xy":
        return "\n".join([
            "import statsmodels.api as sm", "",
            "fits, weights = {}, {}", f"for name in {_col_levels(table)!r}:",
            f"    d = {var}[{var}[\"column\"] == name]  # " + tr("反復値は 1 点ずつ個別の点として扱う", "each replicate is an individual point"),
            f"    fit = sm.RLM(d[\"value\"].to_numpy(float), sm.add_constant(d[[\"x\"]], has_constant='add'), M={_norm_code(opt)}).fit()",
            f"    ci = fit.conf_int(alpha={a})  {asym}",
            "    fits[name] = {\"fit\": fit, \"slope\": fit.params[\"x\"], \"slope_se\": fit.bse[\"x\"], \"slope_ci\": ci.loc[\"x\"].tolist(), \"intercept\": fit.params[\"const\"],",
            "                  \"intercept_se\": fit.bse[\"const\"], \"intercept_ci\": ci.loc[\"const\"].tolist(), \"z\": fit.tvalues[\"x\"], \"p\": fit.pvalues[\"x\"], \"scale\": fit.scale}",
            "    weights[name] = pd.DataFrame({\"x\": d[\"x\"].to_numpy(), \"y\": d[\"value\"].to_numpy(), \"weight\": np.asarray(fit.weights)})",
            "    print(name, fits[name])", "weights"])
    d, y, xs, raw, cat = _mv_parts(table, opt)
    return "\n".join(["import statsmodels.api as sm", *_mv_design_code(var, table, opt, y, raw, cat), f"X = sm.add_constant(d[{xs!r}], has_constant='add')",
                      f"fit = sm.RLM(d[{y!r}], X, M={_norm_code(opt)}).fit()", f"print(fit.summary(alpha={a}))  {asym}",
                      f"ci = fit.conf_int(alpha={a})", "print('scale of the residuals (MAD):', fit.scale)",
                      "# " + tr("各点の重み(1 より小さい = 影響を小さくされた点)", "the weight of each point (below 1 = down-weighted)"),
                      f"weights = pd.DataFrame({{'actual': d[{y!r}], 'predicted': fit.fittedvalues, 'residual': fit.resid, 'weight': fit.weights}})", "weights"])


def negbin_regression(var: str, table: dict, opt: dict) -> str:
    from .nbcode import _mv_design_code, _mv_parts
    d, y, xs, raw, cat = _mv_parts(table, opt)
    a = _alpha(opt)
    return "\n".join(["import statsmodels.api as sm", "from statsmodels.discrete.discrete_model import NegativeBinomial",
                      *_mv_design_code(var, table, opt, y, raw, cat), f"X = sm.add_constant(d[{xs!r}], has_constant='add')",
                      f"fit = NegativeBinomial(d[{y!r}].to_numpy(float), X, loglike_method='nb2').fit(disp=0, maxiter=500)  # " + tr("alpha = ばらつきのパラメータ", "alpha = the dispersion parameter"),
                      f"print(fit.summary(alpha={a}))", f"ci = fit.conf_int(alpha={a})",
                      "rate_ratios = pd.concat([np.exp(fit.params).rename('exp(b)'), np.exp(ci).rename(columns={0: 'lower', 1: 'upper'})], axis=1).drop(index='alpha'); print(rate_ratios)",
                      "print('alpha =', fit.params['alpha'], ' 1 / alpha =', 1 / fit.params['alpha'])",
                      "print('likelihood ratio test (all slopes 0): chi2 =', fit.llr, ' P =', fit.llr_pvalue, ' pseudo R2 =', fit.prsquared)",
                      "# " + tr("Poisson モデルとの比較(検定はしない)", "comparison with the Poisson model (no test)"),
                      f"poisson = sm.Poisson(d[{y!r}].to_numpy(float), X).fit(disp=0, maxiter=200)",
                      "print('log-likelihood: NB', fit.llf, ' Poisson', poisson.llf, '| AIC: NB', fit.aic, ' Poisson', poisson.aic)"])


def ordinal_regression(var: str, table: dict, opt: dict) -> str:
    from .nbcode import _mv_design_code, _mv_parts
    from .regmeta import ordinal_coded, ordinal_design
    t2, o2, y, _levels = ordinal_coded(table, opt)
    _d, _y, xs, levels = ordinal_design(table, opt)
    _d2, _y2, _xs2, raw, cat = _mv_parts(t2, o2)
    link = opt.get("link", "logit")
    a = _alpha(opt)
    lines = ["from statsmodels.miscmodels.ordinal_model import OrderedModel", *_mv_design_code(var, t2, o2, y, raw, cat),
             "# " + tr("Y を順序のあるカテゴリに(低 → 高)", "Y as an ordered categorical (low → high)"),
             "label = lambda v: v if isinstance(v, str) else (str(int(v)) if float(v).is_integer() else repr(float(v)))",
             f"y = pd.Series(pd.Categorical(d[{y!r}].map(label), categories={levels!r}, ordered=True), index=d.index)",
             f"model = OrderedModel(y, d[{xs!r}], distr={link!r})", "fit = model.fit(method='bfgs', maxiter=1000, gtol=1e-8, disp=0)",
             f"print(fit.summary(alpha={a}))", f"ci = fit.conf_int(alpha={a})"]
    if link == "logit":
        lines.append(f"odds_ratios = pd.concat([np.exp(fit.params).rename('odds ratio'), np.exp(ci).rename(columns={{0: 'lower', 1: 'upper'}})], axis=1).loc[{xs!r}]; print(odds_ratios)")
    lines += ["thresholds = model.transform_threshold_params(fit.params.to_numpy())[1:-1]; print('thresholds:', thresholds)",
              "print('likelihood ratio test (all slopes 0): chi2 =', fit.llr, ' P =', fit.llr_pvalue, ' pseudo R2 =', fit.prsquared)",
              "# " + tr("比例オッズの仮定は検定していない", "the proportional-odds assumption is not tested")]
    return "\n".join(lines)


def partial_correlation(var: str, table: dict, opt: dict) -> str:
    from .nbcode import _conf
    from .regmeta import _numeric_frame
    cols = list(_numeric_frame(table).columns)
    method = opt.get("method", "pearson")
    if opt.get("mode", "pair") == "matrix":
        vs = [c for c in (opt.get("vars") or cols) if c in cols]
        return "\n".join(["import pingouin as pg", "from itertools import combinations",
                          f"d = {var}[{vs!r}].dropna()  # " + tr("すべての変数に値のある行", "rows with a value in every variable"),
                          "r = pd.DataFrame(np.eye(d.shape[1]), index=d.columns, columns=d.columns)", "p = pd.DataFrame(np.nan, index=d.columns, columns=d.columns)",
                          "for a, b in combinations(d.columns, 2):  # " + tr("各組を、ほかのすべての変数で調整", "each pair controlled for all the other variables"),
                          f"    res = pg.partial_corr(data=d, x=a, y=b, covar=[c for c in d.columns if c not in (a, b)], method={method!r})",
                          "    r.loc[a, b] = r.loc[b, a] = res['r'].iloc[0]", "    p.loc[a, b] = p.loc[b, a] = res['p_val'].iloc[0]",
                          "print(p)", "r"])
    x = opt.get("x") if opt.get("x") in cols else cols[0]
    y = opt.get("y") if opt.get("y") in cols and opt.get("y") != x else next(c for c in cols if c != x)
    covar = list(dict.fromkeys(c for c in (opt.get("covar") or [c for c in cols if c not in (x, y)]) if c in cols and c not in (x, y)))
    return "\n".join(["import pingouin as pg", f"d = {var}[{[x, y, *covar]!r}].dropna()",
                      f"res = pg.partial_corr(data=d, x={x!r}, y={y!r}, covar={covar!r}, method={method!r})",
                      "# " + tr("信頼区間: partial_corr と同じ計算(Fisher の z、n から共変量の数を引く)を、丸めずに", "the CI as partial_corr computes it (Fisher z, n reduced by the number of covariates), without rounding"),
                      f"ci = pg.compute_esci(stat=res['r'].iloc[0], nx=len(d) - {len(covar)}, ny=len(d) - {len(covar)}, eftype='r', confidence={_conf(opt)}, decimals=6)",
                      f"plain = stats.{'pearsonr' if method == 'pearson' else 'spearmanr'}(d[{x!r}], d[{y!r}])  # " + tr("共変量を入れない相関(比較用)", "the correlation without the covariates, for comparison"),
                      "print('CI:', ci, ' correlation without the covariates:', plain.statistic)", "res"])


def meta_analysis(var: str, table: dict, opt: dict) -> str:
    from .regmeta import MEASURES, meta_effects
    e = meta_effects(table, opt)
    c = e["cols"]
    a = _alpha(opt)
    method = "chi2" if opt.get("method_re", "dl") == "dl" else "iterated"
    lines = ["from statsmodels.stats.meta_analysis import combine_effects, effectsize_2proportions, effectsize_smd", f"d = {var}[{c!r}].dropna()"]
    if e["kind"] in ("se", "var"):
        lines.append(f"effect, variance = d[{c[0]!r}].to_numpy(float), d[{c[1]!r}].to_numpy(float)" + (" ** 2" if e["kind"] == "se" else ""))
    elif e["kind"] == "smd":
        lines.append("# " + tr("標準化した平均の差(Hedges の g): 群 1 − 群 2", "standardized mean difference (Hedges' g): group 1 − group 2"))
        lines.append("effect, variance = (np.asarray(v, float) for v in effectsize_smd(" + ", ".join(f"d[{x!r}].to_numpy(float)" for x in c) + "))")
    else:
        stat = MEASURES[opt.get("statistic", "rr")][0]
        lines.append("# " + tr("群 1(処置)を群 2(対照)と比べる。リスク比とオッズ比は対数", "group 1 (treatment) against group 2 (control); risk ratios and odds ratios as logs"))
        lines.append("effect, variance = (np.asarray(v, float) for v in effectsize_2proportions(" + ", ".join(f"d[{x!r}].to_numpy(float)" for x in c) + f", statistic={stat!r}))")
    lines += [f"studies = {e['names']!r}",
              f"res = combine_effects(effect, variance, method_re={method!r}, row_names=studies, alpha={a})  # " + tr("chi2 = DerSimonian-Laird、iterated = Paule-Mandel", "chi2 = DerSimonian-Laird, iterated = Paule-Mandel"),
              f"summary = res.summary_frame(alpha={a})", "het = res.test_homogeneity()",
              "print('Q =', res.q, ' df =', res.df, ' P =', het.pvalue, ' I2 (%) =', 100 * res.i2, ' H2 =', res.h2, ' tau2 =', res.tau2)"]
    if e["ratio"]:
        lines.append("ratios = np.exp(summary.loc[['fixed effect', 'random effect'], ['eff', 'ci_low', 'ci_upp']]); print(ratios)")
    lines.append("summary")
    return "\n".join(lines)


GENERATORS = {"robust_regression": robust_regression, "negbin_regression": negbin_regression, "ordinal_regression": ordinal_regression,
              "partial_correlation": partial_correlation, "meta_analysis": meta_analysis}
