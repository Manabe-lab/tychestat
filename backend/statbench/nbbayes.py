"""Notebook code of the Bayesian mixed-effects model (bayesmixed.py): Bambi called directly."""
from __future__ import annotations

from . import bayesmixed as B
from .column import conf_of
from .lang import tr
from .nested import nested_long
from .tables import to_long


def _body(names: list[str], opt: dict, long_lines: list[str]) -> str:
    conf = conf_of(opt)
    draws = B._num(opt, "draws", B.DRAWS, 500, 20000, True)
    seed = B._num(opt, "seed", B.SEED, 0, 2**31 - 1, True)
    ta = B._num(opt, "target_accept", B.TARGET_ACCEPT, 0.6, 0.999)
    hdi = opt.get("interval") == "hdi"
    pairs = B._pairs(names, opt)
    lines = ["import arviz as az", "import bambi as bmb", "import pytensor", "",
             "pytensor.config.numba__cache = False  # " + tr("コンパイル結果を使い回さない(使い回すと、同じ種でも初回だけ結果がわずかに変わる)", "no cache of the compiled model (with it, the first run gives slightly different draws for the same seed)"), "", f"names = {names!r}", *long_lines,
             "d['trt'] = pd.Categorical(d['trt'], categories=names, ordered=True)  # " + tr("順序つきにして、最初の列を基準にする(そうしないと名前の順になる)", "ordered, so that the first column is the reference (otherwise the levels are sorted by name)"), "",
             "# " + tr("列(処置)は固定効果、個体は変量効果(切片)。事前分布は Bambi の既定(データの尺度から自動で決まる弱情報事前分布)",
                       "columns (treatments) fixed, subjects random (intercepts); the default priors of Bambi (weakly informative, scaled from the data)"),
             "def fit(sd_scale=None):",
             "    priors = None if sd_scale is None else {'1|sub': bmb.Prior('Normal', mu=0, sigma=bmb.Prior('HalfNormal', sigma=sd_scale))}",
             "    model = bmb.Model('y ~ trt + (1|sub)', d, priors=priors)",
             "    model.build()",
             f"    idata = model.fit(draws={draws}, tune={B.TUNE}, chains={B.CHAINS}, random_seed={seed}, progressbar=False, inference_method='nutpie', target_accept={ta!r})",
             "    return model, idata", "",
             "def column_means(idata):  # " + tr("各列の平均の抽出値(最初の列が基準)", "posterior draws of the column means (the first column is the reference)"),
             "    b0 = idata.posterior['Intercept'].values.reshape(-1)",
             "    assert list(idata.posterior['trt'].coords['trt_dim'].values) == names[1:]",
             "    eff = idata.posterior['trt'].values.reshape(len(b0), -1)",
             "    return pd.DataFrame(np.column_stack([b0] + [b0 + eff[:, j] for j in range(len(names) - 1)]), columns=names)", "",
             "def interval(x):",
             (f"    return np.asarray(az.hdi(np.asarray(x), prob={conf!r}), float).ravel()[:2]  # " + tr("最高密度区間", "highest-density interval")) if hdi
             else (f"    return np.quantile(x, [{(1 - conf) / 2!r}, {(1 + conf) / 2!r}])  # " + tr("等裾区間", "equal-tailed interval")), "",
             "def differences(idata, label=''):",
             "    mu, rows = column_means(idata), []",
             f"    for a, b in {pairs!r}:",
             "        x = mu[a] - mu[b]",
             "        rows.append([label, f'{a} - {b}', np.median(x), *interval(x), (x > 0).mean(), (x < 0).mean(), int(idata.sample_stats['diverging'].values.sum())])",
             "    return pd.DataFrame(rows, columns=['prior of the SD among subjects', 'comparison', 'median', 'lower', 'upper', 'P(difference > 0)', 'P(difference < 0)', 'divergences'])", "",
             "model, idata = fit()",
             "print(model)  # " + tr("使われた事前分布", "the priors used"),
             "result = differences(idata, 'default')",
             "mu = column_means(idata)",
             "means = pd.DataFrame([[n, np.median(mu[n]), *interval(mu[n])] for n in names], columns=['column', 'median', 'lower', 'upper'])",
             "sd = pd.DataFrame([[k, np.median(v), *interval(v)] for k, v in [('among subjects', idata.posterior['1|sub_sigma'].values.ravel()), ('residual', idata.posterior['sigma'].values.ravel())]], columns=['SD', 'median', 'lower', 'upper'])",
             "# " + tr(f"収束の診断: 発散 0、R-hat < {B.RHAT_MAX}、ESS > {B.ESS_MIN} が目安", f"convergence: no divergences, R-hat < {B.RHAT_MAX} and ESS > {B.ESS_MIN}"),
             "pars = ['Intercept', 'trt', '1|sub_sigma', 'sigma']",
             "diagnostics = pd.concat([az.rhat(idata, var_names=pars).to_dataframe().T if False else pd.Series({p: float(np.max(az.rhat(idata, var_names=pars)[p].values)) for p in pars}, name='R-hat (largest)'),",
             "                         pd.Series({p: float(np.min(az.ess(idata, var_names=pars, method='bulk')[p].values)) for p in pars}, name='ESS bulk (smallest)'),",
             "                         pd.Series({p: float(np.min(az.ess(idata, var_names=pars, method='tail')[p].values)) for p in pars}, name='ESS tail (smallest)')], axis=1)",
             "divergences = int(idata.sample_stats['diverging'].values.sum())"]
    if opt.get("sensitivity", True):
        lines += ["", "# " + tr("感度分析: 個体間の SD の事前分布の幅を 0.5 倍と 2 倍に", "sensitivity analysis: scale of the prior of the SD among subjects × 0.5 and × 2"),
                  "sd_scale = float(np.ravel(model.parameters['mu'].group_specific_terms['1|sub'].prior.args['sigma'].args['sigma'])[0])",
                  f"sensitivity = pd.concat([result] + [differences(fit(sd_scale * m)[1], f'scale x {{m:g}}') for m in {list(B.SENSITIVITY)!r}], ignore_index=True)"]
    shown = "result, means, sd, diagnostics" + (", sensitivity" if opt.get("sensitivity", True) else "")
    lines += ["", "print('divergences:', divergences)", f"for table in ({shown}):", "    print(table.to_string(), end='\\n\\n')"]
    return "\n".join(lines).replace("az.rhat(idata, var_names=pars).to_dataframe().T if False else ", "")


def bayes_nested(var: str, table: dict, opt: dict) -> str:
    d = nested_long(table)
    names = [str(g) for g in table.get("groups", []) if (d["trt"] == str(g)).any()]
    return _body(names, opt, [f"d = pd.DataFrame({{'y': {var}['value'], 'trt': {var}['column'], 'sub': {var}['column'] + ':' + {var}['subcolumn'].astype(str)}})"])


def bayes_rm(var: str, table: dict, opt: dict) -> str:
    df = to_long(table)
    names = [g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()]
    return _body(names, opt, ["# " + tr("行 = 個体、列 = 条件。縦長に並べ替える(欠損値は除く)", "rows = subjects, columns = conditions; to long format (missing values dropped)"),
                              f"d = {var}[names].stack().dropna().rename('y').reset_index()", "d.columns = ['row', 'trt', 'y']",
                              "d = pd.DataFrame({'y': d['y'].astype(float), 'trt': d['trt'], 'sub': ['s%d' % r for r in d['row']]})"])


GENERATORS = {"bayes_nested": bayes_nested, "bayes_rm": bayes_rm}
