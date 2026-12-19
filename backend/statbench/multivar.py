"""Analyses of Multiple-variables tables.

Cox proportional hazards regression: statsmodels PHReg, Harrell's C from
scikit-survival. Ties: Efron (default here) or Breslow; the exact method for ties is not offered.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

from .column import conf_of, pct
from .correlation import expand_categorical, mv_frame, wide
from .lang import tr
from .result import lib, section, stars
from .tables import TableError

REFS = {
    "cox": "Cox DR (1972) Regression models and life-tables. J R Stat Soc B 34:187-220.",
    "efron": "Efron B (1977) The efficiency of Cox's likelihood function for censored data. J Am Stat Assoc 72:557-565.",
    "breslow": "Breslow N (1974) Covariance analysis of censored survival data. Biometrics 30:89-99.",
    "harrell": "Harrell FE, Califf RM, Pryor DB, Lee KL, Rosati RA (1982) Evaluating the yield of medical tests. JAMA 247:2543-2546.",
}


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def cox_regression(table: dict, opt: dict) -> dict:
    w = mv_frame(table, opt.get("categorical") or ())
    cols = list(w.columns)
    if len(cols) < 3:
        raise TableError(tr("Cox 回帰には、経過時間・イベントの列と、1 つ以上の予測変数の列が必要です。",
                            "Cox regression needs a column of elapsed times, a column of event codes and at least one predictor."))
    tcol = opt.get("time") if opt.get("time") in cols else cols[0]
    ecol = opt.get("event") if opt.get("event") in cols and opt.get("event") != tcol else next(c for c in cols if c != tcol)
    xs = [c for c in (opt.get("x") or [c for c in cols if c not in (tcol, ecol)]) if c in cols and c not in (tcol, ecol)]
    if not xs:
        raise TableError(tr("予測変数を 1 つ以上選んでください。", "Choose at least one predictor variable."))
    ev_code, cen_code = _num(opt.get("event_code"), 1.0), _num(opt.get("censor_code"), 0.0)
    if ev_code == cen_code:
        raise TableError(tr("イベントと打ち切りに同じ値は使えません。", "The event and censored codes must differ."))
    other = opt.get("other", "missing")  # missing (default) | censored | event
    ties = opt.get("ties", "efron")
    if ties not in ("efron", "breslow"):
        raise TableError(tr(f"未対応の同順位の扱いです: {ties}", f"Unknown method for ties: {ties}"))
    conf = conf_of(opt)

    for c in (tcol, ecol):
        if isinstance(w[c].dtype, pd.CategoricalDtype):
            raise TableError(tr(f"「{c}」が数値ではありません。", f"'{c}' is not numeric."))
    d = w[[tcol, ecol, *xs]].dropna()
    n_complete = len(d)
    d, xs, ref = expand_categorical(d, xs, opt.get("ref_rule", "first"))
    code = d[ecol].to_numpy(float)
    is_ev, is_cen = code == ev_code, code == cen_code
    odd = ~(is_ev | is_cen)
    if other == "censored":
        is_cen = is_cen | odd
    elif other == "event":
        is_ev = is_ev | odd
    else:
        d, is_ev = d[~odd], is_ev[~odd]
    n_skip_other = int(odd.sum()) if other == "missing" else 0
    time = d[tcol].to_numpy(float)
    if np.any(time < 0):
        raise TableError(tr("経過時間に負の値があります。", "An elapsed time is negative."))
    n_ev = int(is_ev.sum())
    if n_ev == 0:
        raise TableError(tr("イベントが 1 つもありません。", "There are no events."))
    if len(d) <= len(xs):
        raise TableError(tr("行の数が予測変数の数より多い必要があります。", "There must be more rows than predictor variables."))
    X = d[xs].to_numpy(float)
    model = PHReg(time, X, status=is_ev.astype(float), ties=ties)
    bad = tr("最尤法が収束しませんでした。ある予測変数でイベントの有無が完全に分かれている、予測変数どうしが重複している、またはイベントが少なすぎる可能性があります。",
             "The fit did not converge. A predictor may separate the events from the censored subjects completely, predictors may be redundant, or there may be too few events.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = model.fit()
    except (np.linalg.LinAlgError, ValueError) as e:
        raise TableError(bad) from e
    beta, se = np.asarray(fit.params), np.asarray(fit.bse)
    if not getattr(fit, "mle_retvals", {}).get("converged", True) or np.any(se > 1e4):
        raise TableError(bad)
    if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(se))) or np.any(np.abs(beta) > 50):
        raise TableError(tr("最尤法が収束しませんでした。ある予測変数でイベントの有無が完全に分かれている可能性があります。",
                            "The fit did not converge. A predictor may separate the events from the censored subjects completely."))
    ci = np.asarray(fit.conf_int(alpha=1 - conf))
    z = beta / se
    p = 2 * stats.norm.sf(np.abs(z))
    ci_h = tr(f"{pct(conf)} CI", f"{pct(conf)} CI")
    to = tr("〜", "to")
    rows_b = [[x, float(b), float(s), f"{lo:.4g} {to} {hi:.4g}", float(abs(zz)), float(pp), stars(pp)] for x, b, s, (lo, hi), zz, pp in zip(xs, beta, se, ci, z, p)]
    s_b = section(tr("パラメータの推定値(β)", "Parameter estimates (β)"),
                  [tr("変数", "Variable"), "β", tr("標準誤差", "Standard error"), ci_h, "|Z|", tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows_b)
    rows_hr = [[x, float(np.exp(b)), f"{np.exp(lo):.4g} {to} {np.exp(hi):.4g}", float(pp), stars(pp)] for x, b, (lo, hi), pp in zip(xs, beta, ci, p)]
    s_hr = section(tr("ハザード比", "Hazard ratios"), [tr("変数", "Variable"), tr("ハザード比 = exp(β)", "Hazard ratio = exp(β)"),
                                                   ci_h, tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows_hr)
    k = len(xs)
    ll1 = float(fit.llf)
    ll0 = float(model.loglike(np.zeros(k)))
    lr = 2 * (ll1 - ll0)
    wald = fit.wald_test(np.eye(k), scalar=True)
    wald_stat, wald_p = float(np.squeeze(wald.statistic)), float(np.squeeze(wald.pvalue))
    item, val = tr("項目", "Item"), tr("値", "Value")
    s_test = section(tr("モデル全体の検定(H0: すべての β = 0)", "Global tests (H0: all β = 0)"),
                     [tr("検定", "Test"), tr("χ²", "Chi-square"), "df", tr("P 値", "P value"), tr("P 値の要約", "P value summary")],
                     [[tr("偏尤度比検定", "Partial likelihood ratio test"), lr, k, float(stats.chi2.sf(lr, k)), stars(stats.chi2.sf(lr, k))],
                      [tr("Wald 検定", "Wald test"), wald_stat, k, wald_p, stars(wald_p)]])
    s_diag = section(tr("モデルの診断", "Model diagnostics"), ["", tr("あてはめたモデル", "Fitted model"), tr("帰無モデル", "Null model")], [
        [tr("パラメータの数", "Number of parameters"), k, 0],
        [tr("偏対数尤度 (LL)", "Partial log-likelihood (LL)"), ll1, ll0],
        ["-2*LL", -2 * ll1, -2 * ll0],
        ["AIC", -2 * ll1 + 2 * k, -2 * ll0]])
    lp = X @ beta
    try:
        from sksurv.metrics import concordance_index_censored
        c_index = float(concordance_index_censored(is_ev.astype(bool), time, lp)[0])
    except Exception:  # noqa: BLE001
        c_index = None
    sections = [s_b, s_hr, s_test, s_diag]
    if c_index is not None:
        sections.append(section(tr("一致度", "Concordance"), [item, val], [[tr("Harrell の C", "Harrell's C"), c_index]]))
    uniq, counts = np.unique(time[is_ev], return_counts=True)
    tied = int(counts[counts > 1].sum())
    summ = [[tr("解析した行", "Rows analyzed"), len(d)],
            [tr("除いた行(欠損)", "Rows skipped (missing values)"), int(len(w) - n_complete + n_skip_other)],
            [tr("イベント", "Events"), n_ev], [tr("打ち切り", "Censored"), int(len(d) - n_ev)],
            [tr("同じ時刻に重なったイベント", "Events at tied times"), tied],
            [tr("パラメータ 1 つあたりのイベント数", "Events per parameter"), n_ev / k]]
    sections.append(section(tr("データの要約", "Data summary"), [item, val], summ))
    sections[-1]["tab"] = tr("データの要約", "Data summary")
    tie_name = {"efron": "Efron", "breslow": "Breslow"}[ties]
    notes = [tr(f"同じ時刻に重なったイベントは {tie_name} 法で扱っています。Exact 法を使うソフトとは、重なりがあると値が少し違います。",
                f"Tied event times are handled by {tie_name}'s method. With ties the values can differ slightly from software that uses the exact method.") if tied else
             tr("同じ時刻に重なったイベントはありません(同順位の扱いは結果に影響しません)。", "No events share a time (the method for ties does not matter)."),
             tr("係数の信頼区間と P 値は Wald 法(Z = β / SE、両側)です。ハザード比の CI は β の CI を指数変換したものです。", "CIs and P values of the coefficients are Wald intervals and two-sided tests (Z = β / SE); the hazard-ratio CIs are the exponentiated CIs of β."),
             tr("切片はありません(Cox モデルの性質)。", "There is no intercept (a property of the Cox model).")]
    if ref:
        lst = ", ".join(f"{k} = {v}" for k, v in ref.items())
        notes.append(tr(f"カテゴリ変数はダミー変数にしています。参照水準: {lst}。", f"Categorical variables are dummy coded. Reference levels: {lst}."))
    if n_ev / k < 10:
        notes.append(tr("パラメータ 1 つあたりのイベント数が 10 未満です。推定が不安定になりやすいので注意してください。",
                        "There are fewer than 10 events per parameter; the estimates may be unstable."))
    if n_skip_other:
        notes.append(tr(f"イベントでも打ち切りでもない値の行 {n_skip_other} 行を欠損として除きました。", f"{n_skip_other} rows whose code is neither the event nor the censored code were treated as missing."))
    # estimated survival curves. Unspecified variables are 0 (continuous) or the reference level
    # (categorical); one curve per level of the chosen categorical variable, or the baseline curve.
    cv = opt.get("curve_var")
    levels = [ref[cv]] + [c.split("[", 1)[1][:-1] for c in xs if c.startswith(f"{cv}[")] if cv in ref else [None]
    rows_x = []
    for lv in levels:
        row = np.zeros(len(xs))
        if lv is not None and f"{cv}[{lv}]" in xs:
            row[xs.index(f"{cv}[{lv}]")] = 1.0
        rows_x.append(row)
    curves = []
    try:
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sksurv.util import Surv
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sk = CoxPHSurvivalAnalysis(ties=ties).fit(X, Surv.from_arrays(is_ev.astype(bool), time))
            fns = sk.predict_survival_function(np.array(rows_x))
        for lv, fn in zip(levels, fns):
            tt = np.r_[0.0, np.asarray(fn.x, float)]
            curves.append({"name": f"{cv} = {lv}" if lv is not None else tr("基準(すべての変数 = 0 / 参照水準)", "Baseline (all variables 0 / reference)"),
                           "t": [float(v) for v in tt], "s": [float(v) for v in np.r_[1.0, np.asarray(fn.y, float)]]})
    except Exception:  # noqa: BLE001
        curves = []
    graph = {"table": {"type": "survcurves", "curves": curves, "xTitle": tcol}, "spec": {"legend": len(curves) > 1, "xLabel": tcol}} if curves else None
    if curves:
        notes.append(tr("推定生存曲線: 指定しない変数は 0(連続変数)か参照水準(カテゴリ変数)にしています。基準生存関数は Breslow の推定(scikit-survival、R の survfit.coxph で Breslow を使ったときと一致)。",
                        "Estimated survival curves: variables not specified are set to 0 (continuous) or the reference level (categorical). The baseline survival is Breslow's estimate (scikit-survival; equal to R survfit.coxph with the Breslow estimator)."))
    methods = [f"statsmodels.duration.hazard_regression.PHReg(ties={ties!r}) — {lib('statsmodels')}"]
    if curves:
        methods.append(f"sksurv.linear_model.CoxPHSurvivalAnalysis(ties={ties!r}).predict_survival_function — {lib('scikit-survival')}")
    if c_index is not None:
        methods.append(f"sksurv.metrics.concordance_index_censored — {lib('scikit-survival')}")
    return {"title": tr("Cox 比例ハザード回帰", "Cox proportional hazards regression"), "sections": sections, "notes": notes,
            "methods": methods, "references": [REFS["cox"], REFS[ties]] + ([REFS["harrell"]] if c_index is not None else []), **({"graph": graph} if graph else {})}


# ------------------------------------------------------------------------------ principal component analysis
REFS.update({
    "pca": "Jolliffe IT (2002) Principal Component Analysis, 2nd ed. Springer, New York.",
    "horn": "Horn JL (1965) A rationale and test for the number of factors in factor analysis. Psychometrika 30:179-185.",
    "kaiser": "Kaiser HF (1960) The application of electronic computers to factor analysis. Educ Psychol Meas 20:141-151.",
})


def _prep(a: np.ndarray, standardize: bool) -> np.ndarray:
    a = a - a.mean(axis=0)
    return a / a.std(axis=0, ddof=1) if standardize else a


def _eigenvalues(a: np.ndarray) -> np.ndarray:
    """Eigenvalues (largest first) of the covariance matrix of already centred / standardized data."""
    return np.linalg.eigvalsh(np.cov(a, rowvar=False))[::-1]


def parallel_analysis(raw: np.ndarray, standardize: bool, n_sim: int, percentile: float, seed: int):
    """Parallel analysis: n_sim data sets of the same size drawn from normal distributions with
    mean 0 and each variable's SD, given the same preprocessing; mean and upper percentile of the
    eigenvalue of each rank."""
    rng = np.random.default_rng(seed)
    n, p = raw.shape
    sd = raw.std(axis=0, ddof=1)
    sims = np.empty((n_sim, p))
    for i in range(n_sim):
        sims[i] = _eigenvalues(_prep(rng.normal(0.0, sd, size=(n, p)), standardize))
    return sims.mean(axis=0), np.percentile(sims, percentile, axis=0)


def ellipse_radius2(kind: str, level: float, n: int) -> float:
    """Squared Mahalanobis radius of an ellipse for n bivariate-normal points.
    "data": the data ellipse, 2 F(level; 2, n-1) (the radius of R car::dataEllipse and ggplot2 stat_ellipse(type="norm")).
    "mean": the confidence region of the mean from Hotelling's T2, 2 (n-1) / (n (n-2)) F(level; 2, n-2)."""
    if kind == "mean":
        return float(2 * (n - 1) / (n * (n - 2)) * stats.f.ppf(level, 2, n - 2))
    return float(2 * stats.f.ppf(level, 2, n - 1))


def ellipse_points(xy: np.ndarray, kind: str, level: float, n_points: int = 200):
    """The outline (closed) of the ellipse of the points xy (n x 2): centre = means, shape = sample covariance matrix
    (numpy.cov, n-1), size = ellipse_radius2. None when there are fewer than 3 points or the points lie on a line."""
    n = len(xy)
    if n < 3:
        return None
    centre, cov = xy.mean(axis=0), np.cov(xy.T)
    lam, vec = np.linalg.eigh(cov)
    if not np.all(np.isfinite(lam)) or lam.min() <= 1e-12 * max(lam.max(), 1e-300):
        return None
    t = np.linspace(0, 2 * np.pi, n_points + 1)
    circle = np.column_stack([np.cos(t), np.sin(t)]) * np.sqrt(ellipse_radius2(kind, level, n))
    return centre + (circle * np.sqrt(lam)) @ vec.T


REFS["hotelling"] = "Hotelling H (1931) The generalization of Student's ratio. Ann Math Stat 2:360-378."
REFS["dataellipse"] = "Fox J, Weisberg S (2019) An R Companion to Applied Regression, 3rd ed. Sage, Thousand Oaks (data ellipse; car::dataEllipse)."
MAX_COLOR_GROUPS = 20  # more values than this is a measurement, not a grouping


def pca(table: dict, opt: dict) -> dict:
    from sklearn.decomposition import PCA

    w = wide(table)
    color_by = opt.get("color_by") or None  # the variable whose values colour the points of the score graphs; not part of the PCA
    lab_how = opt.get("point_labels") or "none"  # labels of the points of the score plot: none / row (row number) / title (row title) / var (a variable)
    lab_var = (opt.get("label_var") or None) if lab_how == "var" else None
    cols = [c for c in (opt.get("vars") or list(w.columns)) if c in w.columns and c not in (color_by, lab_var)]
    if len(cols) < 2:
        raise TableError(tr("PCA には 2 つ以上の変数が必要です。", "PCA needs at least two variables."))
    d = w[cols].dropna()  # only rows with a value for every variable
    n, p = d.shape
    if n < 3 or n <= 1:
        raise TableError(tr("欠損のない行が 3 行以上必要です。", "At least three complete rows are needed."))
    raw = d.to_numpy(float)
    if np.any(raw.std(axis=0, ddof=1) == 0):
        raise TableError(tr("値がすべて同じ変数があります。PCA から外してください。", "A variable has the same value in every row; leave it out of the PCA."))
    standardize = opt.get("scaling", "standardize") != "center"
    z = _prep(raw, standardize)
    model = PCA().fit(z)
    eig = model.explained_variance_[: min(n - 1, p)]
    k_all = len(eig)
    vec = model.components_[:k_all].T  # variables x PCs
    scores = model.transform(z)[:, :k_all]
    prop = eig / eig.sum() * 100

    method = opt.get("select", "parallel")
    sim_mean = sim_pct = None
    seed = None
    if method == "parallel":
        n_sim = int(_num(opt.get("n_sim"), 1000))
        perc = _num(opt.get("percentile"), 95.0)
        if not (10 <= n_sim <= 100000) or not (50 <= perc < 100):
            raise TableError(tr("シミュレーションの回数(10〜100000)かパーセンタイル(50〜99.9)が範囲外です。", "The number of simulations (10-100000) or the percentile (50-99.9) is out of range."))
        seed = int(_num(opt.get("seed"), 0)) or int(np.random.default_rng().integers(1, 2**31 - 1))
        sim_mean, sim_pct = parallel_analysis(raw, standardize, n_sim, perc, seed)
        sim_mean, sim_pct = sim_mean[:k_all], sim_pct[:k_all]
        chosen = eig > sim_pct
    elif method == "kaiser":
        cut = _num(opt.get("cutoff"), 1.0)
        chosen = eig > cut
    elif method == "first":
        k = int(_num(opt.get("k"), 2))
        chosen = np.arange(k_all) < max(1, k)
    elif method == "variance":
        target = _num(opt.get("target"), 80.0)
        k = int(np.searchsorted(np.cumsum(prop), target - 1e-12) + 1)
        chosen = np.arange(k_all) < min(k, k_all)
    elif method == "all":
        chosen = np.ones(k_all, bool)
    else:
        raise TableError(tr(f"未対応の主成分の選び方です: {method}", f"Unknown way to select components: {method}"))
    sel = [i for i in range(k_all) if chosen[i]]
    if not sel:
        sel = [0]
        none_note = True
    else:
        none_note = False
    pcs = [f"PC{i + 1}" for i in range(k_all)]
    item, val = tr("項目", "Item"), tr("値", "Value")
    yes, no = tr("はい", "Yes"), tr("いいえ", "No")
    head = ["", tr("固有値", "Eigenvalue"), tr("寄与率 (%)", "Proportion of variance (%)"), tr("累積寄与率 (%)", "Cumulative proportion (%)")]
    if sim_mean is not None:
        head += [tr("シミュレーションの固有値の平均", "Mean of simulated eigenvalues"), tr(f"シミュレーションの固有値の {perc:g} パーセンタイル", f"{perc:g}th percentile of simulated eigenvalues")]
    head.append(tr("選ばれた?", "Selected?"))
    cum = np.cumsum(prop)
    rows_e = []
    for i in range(k_all):
        r = [pcs[i], float(eig[i]), float(prop[i]), float(cum[i])]
        if sim_mean is not None:
            r += [float(sim_mean[i]), float(sim_pct[i])]
        rows_e.append(r + [yes if chosen[i] else no])
    s_eig = section(tr("固有値", "Eigenvalues"), head, rows_e)
    s_eig["tab"] = tr("固有値", "Eigenvalues")
    loadings = vec * np.sqrt(eig)  # loadings = eigenvector * sqrt(eigenvalue)
    s_load = section(tr("負荷量", "Loadings"), [tr("変数", "Variable")] + [pcs[i] for i in sel], [[c] + [float(loadings[j, i]) for i in sel] for j, c in enumerate(cols)])
    s_load["tab"] = tr("負荷量", "Loadings")
    s_vec = section(tr("固有ベクトル", "Eigenvectors"), [tr("変数", "Variable")] + [pcs[i] for i in sel], [[c] + [float(vec[j, i]) for i in sel] for j, c in enumerate(cols)])
    s_vec["tab"] = tr("固有ベクトル", "Eigenvectors")
    row_ids = [str(i + 1) for i in d.index]
    s_sc = section(tr("主成分スコア", "PC scores"), [tr("行", "Row")] + [pcs[i] for i in sel], [[r] + [float(scores[k, i]) for i in sel] for k, r in enumerate(row_ids)])
    s_sc["tab"] = tr("主成分スコア", "PC scores")
    how_sel = {"parallel": tr(f"平行分析(シミュレーション {n_sim} 回、{perc:g} パーセンタイル)", f"Parallel analysis ({n_sim} simulations, {perc:g}th percentile)") if method == "parallel" else "",
               "kaiser": tr(f"固有値が {_num(opt.get('cutoff'), 1.0):g} より大きい主成分(Kaiser の基準)", f"Components with eigenvalues greater than {_num(opt.get('cutoff'), 1.0):g} (Kaiser rule)"),
               "first": tr(f"固有値の大きい順に {int(_num(opt.get('k'), 2))} 個", f"The first {int(_num(opt.get('k'), 2))} components"),
               "variance": tr(f"累積寄与率が {_num(opt.get('target'), 80.0):g}% に達するまで", f"Until {_num(opt.get('target'), 80.0):g}% of the total variance is explained"),
               "all": tr("すべての主成分", "All components")}[method]
    summ = [[tr("解析した行", "Rows analyzed"), n], [tr("除いた行(欠損)", "Rows skipped (missing values)"), int(len(w) - n)], [tr("変数の数", "Number of variables"), p],
            [tr("データの前処理", "Data preprocessing"), tr("標準化(相関行列の PCA)", "Standardized (PCA on the correlation matrix)") if standardize else tr("中心化(共分散行列の PCA)", "Centered (PCA on the covariance matrix)")],
            [tr("主成分の選び方", "Component selection"), how_sel], [tr("選ばれた主成分", "Selected components"), ", ".join(pcs[i] for i in sel)]]
    if seed is not None:
        summ.append([tr("乱数の種", "Random seed"), seed])
    s_sum = section(tr("表形式の結果", "Tabular results"), [item, val], summ)
    notes = [tr("負荷量 = 固有ベクトル × √固有値。標準化したデータでは、変数と主成分の相関係数に等しくなります。",
                "Loadings = eigenvector × √eigenvalue; with standardized data they equal the correlations between the variables and the PCs."),
             tr("主成分の符号(向き)は任意です。ほかのソフトと符号が逆になることがあります。", "The sign (direction) of each component is arbitrary and may be the opposite of other software's."),
             tr("欠損のある行は除いています(すべての変数に値がある行だけを使う)。", "Rows with a missing value are left out (only rows with every variable are used).")]
    if method == "parallel":
        notes.append(tr("平行分析: 各変数と同じ SD の正規分布から、元と同じ大きさのデータを作り、同じ前処理で PCA を繰り返します。実データの固有値がシミュレーションの上側パーセンタイルを上回る主成分を選びます(順位ごとに比較)。"
                        "乱数は numpy の default_rng、パーセンタイルは numpy の既定(線形補間)。同じ乱数の種で同じ結果になります。",
                        "Parallel analysis: data sets of the same size are drawn from normal distributions with each variable's SD and analysed with the same preprocessing; a component is selected when its eigenvalue exceeds the upper percentile of the simulated eigenvalues of the same rank. "
                        "Random numbers from numpy default_rng; percentiles by numpy's default (linear interpolation). The same seed gives the same result."))
        gaps = [i for i in range(1, k_all) if chosen[i] and not chosen[i - 1]]
        if gaps:
            notes.append(tr("選ばれなかった主成分より後ろに、基準を上回った主成分があります(順位ごとに判定した結果)。", "A component after an unselected one exceeds the threshold (each rank is judged on its own)."))
    if none_note:
        notes.append(tr("基準を満たす主成分がなかったため、表とグラフには PC1 を示しています。", "No component met the criterion; the tables and graphs show PC1."))
    # graphs: scree, proportion of variance, scores, loadings, biplot
    def _pc(v):  # a component number entered for the graphs (1 = PC1); None when blank or not a component
        try:
            n = int(float(v))
        except (TypeError, ValueError):
            return None
        return n - 1 if 1 <= n <= k_all else None
    want_x, want_y = _pc(opt.get("graph_x")), _pc(opt.get("graph_y"))
    for key, got in (("graph_x", want_x), ("graph_y", want_y)):
        if opt.get(key) not in (None, "") and got is None:
            raise TableError(tr(f"グラフにする主成分は 1 から {k_all} の番号で指定してください。", f"The components to graph must be numbers from 1 to {k_all}."))
    if want_x is not None and want_x == want_y:
        raise TableError(tr("グラフの X 軸と Y 軸には、別々の主成分を指定してください。", "Choose two different components for the X and Y axes of the graphs."))
    if want_x is not None or want_y is not None:
        if want_x is None:
            want_x = next(i for i in range(k_all) if i != want_y)
        if want_y is None:
            want_y = next(i for i in range(k_all) if i != want_x)
        a_i, b_i = want_x, want_y
        extra = [pcs[i] for i in (a_i, b_i) if i not in sel]
        if extra:
            notes.append(tr(f"スコア・負荷量・バイプロットのグラフは、指定された {pcs[a_i]} と {pcs[b_i]} で描いています。{'、'.join(extra)} は「主成分の選び方」の基準では選ばれていません。",
                            f"The graphs of scores, loadings and the biplot use {pcs[a_i]} and {pcs[b_i]}, as requested. {', '.join(extra)} did not meet the criterion for selecting components."))
    elif len(sel) >= 2:
        a_i, b_i = sel[0], sel[1]
    elif k_all >= 2:  # one component selected: a plot of PC1 against itself shows nothing, so the graphs add the next one
        a_i = sel[0]
        b_i = 1 if a_i == 0 else 0
        a_i, b_i = min(a_i, b_i), max(a_i, b_i)
        notes.append(tr(f"選ばれた主成分が 1 つだけなので、スコア・負荷量・バイプロットのグラフは {pcs[a_i]} と {pcs[b_i]} で描いています。表は選ばれた主成分だけを示します。",
                        f"Only one component was selected, so the graphs of scores, loadings and the biplot use {pcs[a_i]} and {pcs[b_i]}. The tables show the selected component only."))
    else:
        a_i = b_i = sel[0]
    scree_sets = {tr("固有値", "Eigenvalue"): list(eig)}
    if sim_pct is not None:
        scree_sets[tr(f"シミュレーション {perc:g} パーセンタイル", f"Simulated {perc:g}th percentile")] = list(sim_pct)
    from .xymore import _xy_table
    xs_pc = list(range(1, k_all + 1))
    scree_spec = {"error": "none", "showPoints": True, "connect": True, "legend": sim_pct is not None, "xLabel": tr("主成分", "Principal component"), "yLabel": tr("固有値", "Eigenvalue"), "xStep": 1, "xDecimals": 0}
    if method == "kaiser":
        scree_spec["hLines"] = f"{_num(opt.get('cutoff'), 1.0):g}"
    prop_spec = {"error": "none", "showPoints": True, "connect": True, "legend": True, "xLabel": tr("主成分", "Principal component"), "yLabel": tr("分散の割合 (%)", "Proportion of variance (%)"), "yMin": 0, "xStep": 1, "xDecimals": 0}
    if method == "variance":
        prop_spec["hLines"] = f"{_num(opt.get('target'), 80.0):g}"
    score_groups, member = [tr("スコア", "Scores")], np.zeros(n, int)  # one data set per group of the colouring variable
    if color_by:
        wg = mv_frame(table, [color_by])
        if color_by not in wg.columns:
            raise TableError(tr(f"色分けに使う変数「{color_by}」が表にありません。", f"The variable for colouring, \"{color_by}\", is not in the table."))
        g = wg[color_by].reindex(d.index)
        levels = [lv for lv in g.cat.categories if (g == lv).any()]
        if len(levels) > MAX_COLOR_GROUPS:
            raise TableError(tr(f"色分けに使う変数「{color_by}」には {len(levels)} 種類の値があります。群を表す変数({MAX_COLOR_GROUPS} 種類まで)を選んでください。",
                                f"The variable for colouring, \"{color_by}\", has {len(levels)} different values. Choose a variable that names groups (up to {MAX_COLOR_GROUPS})."))
        codes = np.array([levels.index(v) if v in levels else len(levels) for v in g.astype(object)])
        n_blank = int((codes == len(levels)).sum())
        score_groups = [str(lv) for lv in levels] + ([tr("(空欄)", "(blank)")] if n_blank else [])
        member = codes
        notes.append(tr(f"スコアプロットとバイプロットの点は「{color_by}」の値ごとに色分けしています。この変数は PCA の計算には使っていません。", f"The points of the score plot and the biplot are coloured by \"{color_by}\". This variable is not used in the PCA itself.")
                     + (tr(f" 「{color_by}」が空欄の {n_blank} 行は「(空欄)」として示しています。", f" The {n_blank} rows with no value of \"{color_by}\" are shown as \"(blank)\".") if n_blank else ""))
    score_tab = {"type": "xy", "groups": score_groups, "nrep": 1, "xTitle": pcs[a_i], "rowLabels": [repr(float(v)) for v in scores[:, a_i]],
                 "values": [[[repr(float(scores[r, b_i]))] if member[r] == i else [] for i in range(len(score_groups))] for r in range(n)]}
    point_labels = []
    if lab_how not in ("none", "row", "title", "var"):
        raise TableError(tr(f"未対応のラベルの種類です: {lab_how}", f"Unknown kind of point label: {lab_how}"))
    if lab_how != "none":
        texts = list(row_ids)
        if lab_how == "title":  # the row titles of the table; a row without a title keeps its number
            titles = [str(v).strip() for v in (table.get("rowLabels") or [])]
            texts = [titles[i] if i < len(titles) and titles[i] else str(i + 1) for i in d.index]
        elif lab_how == "var":
            wl = mv_frame(table, [lab_var]) if lab_var else None
            if wl is None or lab_var not in wl.columns:
                raise TableError(tr("点のラベルに使う変数を選んでください。", "Choose the variable that labels the points."))
            texts = ["" if pd.isna(v) else str(v) for v in wl[lab_var].reindex(d.index).astype(object)]
            notes.append(tr(f"スコアプロットの点のラベルは「{lab_var}」の値です。この変数は PCA の計算には使っていません。", f"The points of the score plot are labelled with \"{lab_var}\". This variable is not used in the PCA itself."))
        point_labels = [{"x": float(scores[r, a_i]), "y": float(scores[r, b_i]), "text": tx} for r, tx in enumerate(texts) if tx]
    repel = opt.get("label_repel") is not False and bool(point_labels)  # move overlapping labels apart (on unless switched off)
    ell_kind, ell_curves = opt.get("ellipse") or "", []
    if ell_kind not in ("", "none", "data", "mean"):
        raise TableError(tr(f"未対応の楕円の種類です: {ell_kind}", f"Unknown kind of ellipse: {ell_kind}"))
    if ell_kind in ("data", "mean") and a_i != b_i:
        ell_pct = _num(opt.get("ellipse_level"), 95.0)
        if not (50 <= ell_pct < 100):
            raise TableError(tr("楕円の水準は 50 以上 100 未満の % で指定してください。", "The level of the ellipses must be a percent from 50 to less than 100."))
        skipped = []
        for i, gname in enumerate(score_groups):
            pts = ellipse_points(scores[member == i][:, [a_i, b_i]], ell_kind, ell_pct / 100)
            if pts is None:
                skipped.append(gname)
            else:
                ell_curves.append({"group": gname, "x": [float(v) for v in pts[:, 0]], "y": [float(v) for v in pts[:, 1]]})
        per = tr("群ごとに、", "For each group, ") if color_by else ""
        if ell_kind == "data":
            notes.append(tr(f"楕円(スコアプロットとバイプロット): {per}{ell_pct:g}% のデータ楕円です。2 変量正規分布を仮定し、中心は平均、形は標本の共分散行列、大きさは 2·F({ell_pct:g}%; 2, n−1) です(R の car::dataEllipse、ggplot2 の stat_ellipse(type=\"norm\") と同じ)。個々の点のばらつきの範囲を示すもので、平均の信頼領域ではありません。",
                            f"Ellipses (score plot and biplot): {per}the {ell_pct:g}% data ellipse. It assumes a bivariate normal distribution: centre = means, shape = sample covariance matrix, size = 2·F({ell_pct:g}%; 2, n−1) (as R's car::dataEllipse and ggplot2's stat_ellipse(type=\"norm\")). It shows the spread of the individual points, not a confidence region of the mean."))
        else:
            notes.append(tr(f"楕円(スコアプロットとバイプロット): {per}平均の {ell_pct:g}% 信頼領域です(Hotelling の T²)。2 変量正規分布を仮定し、中心は平均、形は標本の共分散行列、大きさは 2(n−1)/(n(n−2))·F({ell_pct:g}%; 2, n−2) です。個々の点が入る範囲ではありません。",
                            f"Ellipses (score plot and biplot): {per}the {ell_pct:g}% confidence region of the mean (Hotelling's T²). It assumes a bivariate normal distribution: centre = means, shape = sample covariance matrix, size = 2(n−1)/(n(n−2))·F({ell_pct:g}%; 2, n−2). It is not the range of the individual points."))
        if skipped:
            notes.append(tr(f"点が 3 つ未満、または点が一直線に並ぶ群には楕円を描いていません: {'、'.join(skipped)}", f"No ellipse is drawn for groups with fewer than 3 points or with points on a line: {', '.join(skipped)}"))
    load_tab = {"type": "xy", "groups": [tr("負荷量", "Loadings")], "nrep": 1, "xTitle": pcs[a_i], "rowLabels": [repr(float(v)) for v in loadings[:, a_i]],
                "values": [[[repr(float(v))]] for v in loadings[:, b_i]]}
    mult = float(np.max(np.abs(scores[:, [a_i, b_i]])) / max(np.max(np.abs(loadings[:, [a_i, b_i]])), 1e-12) * 0.8)
    xy_lab = {"xLabel": pcs[a_i], "yLabel": pcs[b_i], "error": "none", "showPoints": True, "legend": False, "hLines": "0", "vLines": "0"}
    graphs = [
        {"key": "scree", "name": tr("スクリープロット", "Scree plot"), "table": _xy_table(xs_pc, scree_sets), "spec": scree_spec},
        {"key": "prop", "name": tr("寄与率", "Proportion of variance"), "table": _xy_table(xs_pc, {tr("寄与率", "Proportion"): list(prop), tr("累積", "Cumulative"): list(cum)}), "spec": prop_spec},
        {"key": "scores", "name": tr("スコアプロット", "PC scores"), "table": score_tab, "spec": {**xy_lab, "legend": bool(color_by), "curves": ell_curves, "labels": point_labels, "labelRepel": repel}},
        {"key": "loadings", "name": tr("負荷量プロット", "Loadings"), "table": load_tab, "spec": {**xy_lab, "labels": [{"x": float(loadings[j, a_i]), "y": float(loadings[j, b_i]), "text": c} for j, c in enumerate(cols)]}},
        {"key": "biplot", "name": tr("バイプロット", "Biplot"), "table": score_tab,
         "spec": {**xy_lab, "legend": bool(color_by), "curves": ell_curves, "labels": point_labels if opt.get("label_biplot") else [], "labelRepel": repel, "arrows": [{"x": float(loadings[j, a_i] * mult), "y": float(loadings[j, b_i] * mult), "text": c} for j, c in enumerate(cols)]}},
    ]
    notes.append(tr(f"バイプロットの負荷量の矢印は {mult:.3g} 倍に拡大して描いています(スコアと同じ図に収めるため)。", f"In the biplot the loading arrows are multiplied by {mult:.3g} so that they fit with the scores."))
    methods = [f"sklearn.decomposition.PCA — {lib('scikit-learn')}"]
    if ell_curves:
        methods.append(f"numpy.cov, numpy.linalg.eigh — {lib('numpy')}; scipy.stats.f.ppf — {lib('scipy')}")
    if method == "parallel":
        methods.append(f"numpy.random.default_rng(seed).normal, numpy.linalg.eigvalsh, numpy.percentile — {lib('numpy')}")
    ref = [REFS["pca"]] + ([REFS["horn"]] if method == "parallel" else [REFS["kaiser"]] if method == "kaiser" else [])
    if ell_curves:
        ref.append(REFS["hotelling"] if ell_kind == "mean" else REFS["dataellipse"])
    extra = []
    y_name = opt.get("pcr_y")
    if y_name:  # principal component regression
        import statsmodels.api as sm
        wy = mv_frame(table)
        if y_name not in wy.columns or y_name in cols or isinstance(wy[y_name].dtype, pd.CategoricalDtype):
            raise TableError(tr("主成分回帰の応答には、PCA に使っていない数値の変数を選んでください。", "For principal component regression choose a numeric outcome that is not one of the PCA variables."))
        yv = wy.loc[d.index, y_name]
        ok = yv.notna().to_numpy()
        S_ = scores[ok][:, sel]
        fit = sm.OLS(yv[ok].to_numpy(float), sm.add_constant(S_, has_constant="add")).fit()
        conf = conf_of(opt)
        ci = fit.conf_int(alpha=1 - conf)
        names_ = [tr("切片", "Intercept")] + [pcs[i] for i in sel]
        rows_pc = [[n_, float(fit.params[k]), float(fit.bse[k]), f"{ci[k, 0]:.4g} {tr('〜', 'to')} {ci[k, 1]:.4g}", float(fit.pvalues[k]), stars(fit.pvalues[k])] for k, n_ in enumerate(names_)]
        s_pc = section(tr(f"主成分回帰(応答: {y_name})", f"Principal component regression (outcome: {y_name})"),
                       [tr("項", "Term"), tr("推定値", "Estimate"), tr("標準誤差", "Standard error"), tr(f"{pct(conf)} CI", f"{pct(conf)} CI"), tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows_pc)
        # coefficients on the original scale: y = b0 + sum_j g_j * PC_j, PC = z @ V, z = (x - mean) / sd (or x - mean)
        gam = np.asarray(fit.params[1:], float)
        beta_z = vec[:, sel] @ gam
        mean_, sd_ = raw.mean(axis=0), (raw.std(axis=0, ddof=1) if standardize else np.ones(raw.shape[1]))
        beta = beta_z / sd_
        b0 = float(fit.params[0] - np.sum(beta * mean_))
        s_orig = section(tr("元の変数の尺度に戻した係数", "Coefficients on the scale of the original variables"), [tr("項", "Term"), tr("係数", "Coefficient")],
                         [[tr("切片", "Intercept"), b0]] + [[c, float(b)] for c, b in zip(cols, beta)])
        s_pc["tab"] = s_orig["tab"] = tr("主成分回帰", "PCR")
        extra = [s_pc, s_orig, section(tr("主成分回帰のあてはまり", "PCR goodness of fit"), [tr("項目", "Item"), tr("値", "Value")],
                                       [["R²", float(fit.rsquared)], [tr("自由度(回帰)", "Degrees of freedom (regression)"), int(fit.df_model)], [tr("行の数", "Rows"), int(ok.sum())]])]
        extra[-1]["tab"] = tr("主成分回帰", "PCR")
        notes.append(tr("主成分回帰: 選んだ主成分のスコアと切片で重回帰し、係数を元の変数の尺度に戻しています(元の尺度の係数には標準誤差を出していません)。",
                        "Principal component regression: multiple linear regression on the selected PC scores with an intercept; the coefficients are converted back to the original variables (no SEs are given for the converted coefficients)."))
        methods.append(f"statsmodels.api.OLS — {lib('statsmodels')}")
    return {"title": tr("主成分分析 (PCA)", "Principal component analysis (PCA)"), "sections": [s_sum, s_eig, s_load, s_vec, s_sc, *extra], "notes": notes,
            "methods": methods, "references": ref, "graphs": graphs, "graph": graphs[0]}


# ------------------------------------------------------------------------------ Poisson regression
REFS["poisson"] = "McCullagh P, Nelder JA (1989) Generalized Linear Models, 2nd ed. Chapman & Hall, London."


def poisson_regression(table: dict, opt: dict) -> dict:
    import statsmodels.api as sm
    from .correlation import _design, _reference_note, check_rank
    d, y, xs = _design(table, opt)
    conf = conf_of(opt)
    yy = d[y].to_numpy(float)
    if np.any(yy < 0) or np.any(np.abs(yy - np.round(yy)) > 1e-9):
        raise TableError(tr("Poisson 回帰の Y は 0 以上の整数(数え上げた数)にしてください。", "Y must hold counts (whole numbers, 0 or more) for Poisson regression."))
    X = sm.add_constant(d[xs], has_constant="add")
    check_rank(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.GLM(yy, X, family=sm.families.Poisson()).fit()
    ci = fit.conf_int(alpha=1 - conf)
    names = {"const": tr("β0(切片)", "β0 (intercept)")}
    to = tr("〜", "to")
    ci_h = tr(f"{pct(conf)} CI", f"{pct(conf)} CI")
    rows = [[names.get(k, f"β: {k}"), float(fit.params[k]), float(fit.bse[k]), f"{ci.loc[k, 0]:.4g} {to} {ci.loc[k, 1]:.4g}", float(abs(fit.tvalues[k])), float(fit.pvalues[k]), stars(fit.pvalues[k])]
            for k in fit.params.index]
    s_b = section(tr("パラメータの推定値", "Parameter estimates"), [tr("変数", "Variable"), tr("推定値", "Estimate"), tr("標準誤差", "Standard error"), ci_h, "|Z|", tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows)
    rows_rr = [[names.get(k, k), float(np.exp(fit.params[k])), f"{np.exp(ci.loc[k, 0]):.4g} {to} {np.exp(ci.loc[k, 1]):.4g}"] for k in fit.params.index]
    s_rr = section(tr("exp(推定値)(率の比)", "exp(estimates) (rate ratios)"), [tr("変数", "Variable"), "exp(β)", ci_h], rows_rr)
    lr = float(fit.null_deviance - fit.deviance)
    df_m = int(fit.df_model)
    item, val = tr("項目", "Item"), tr("値", "Value")
    disp = float(fit.pearson_chi2 / fit.df_resid) if fit.df_resid > 0 else None
    s_fit = section(tr("あてはまりのよさ", "Goodness of fit"), [item, val], [
        [tr("尤度比検定(すべての β = 0)χ², df", "Likelihood ratio test (all β = 0): chi-square, df"), f"{lr:.4g}, {df_m}"],
        [tr("尤度比検定の P 値", "P value (likelihood ratio test)"), float(stats.chi2.sf(lr, df_m))],
        [tr("逸脱度 (deviance)", "Deviance"), float(fit.deviance)], [tr("残差の自由度", "Residual degrees of freedom"), int(fit.df_resid)],
        [tr("過分散の目安(Pearson χ² / 自由度)", "Dispersion (Pearson chi-square / df)"), disp], ["AIC", float(fit.aic)]])
    sections = [s_b, s_rr, s_fit, section(tr("解析したデータ", "Data analyzed"), [item, val], [[tr("行の数(欠損のない行)", "Number of rows (complete)"), len(d)], [tr("従属変数 (Y)", "Dependent variable (Y)"), y]])]
    notes = [tr("最尤法(statsmodels GLM、Poisson 分布、対数リンク)。信頼区間と P 値は Wald 法です。exp(β) は X が 1 増えたときの率の比です。",
                "Maximum likelihood (statsmodels GLM, Poisson family, log link). CIs and P values are Wald intervals and tests. exp(β) is the rate ratio for a one-unit increase in X.")] + _reference_note(d)
    if disp is not None and disp > 1.5:
        notes.append(tr(f"Pearson χ² / 自由度 = {disp:.3g} で 1 より大きく、過分散の可能性があります。その場合、P 値は小さく出すぎます。",
                        f"Pearson chi-square / df = {disp:.3g}, well above 1: the data may be overdispersed, which makes the P values too small."))
    return {"title": tr("Poisson 回帰", "Poisson regression"), "sections": sections, "notes": notes,
            "methods": [f"statsmodels.api.GLM(family=Poisson()) — {lib('statsmodels')}"], "references": [REFS["poisson"]]}


# ------------------------------------------------------------------------------ clustering
REFS.update({
    "hclust": "Murtagh F, Contreras P (2012) Algorithms for hierarchical clustering: an overview. WIREs Data Min Knowl Discov 2:86-97.",
    "cophenetic": "Sokal RR, Rohlf FJ (1962) The comparison of dendrograms by objective methods. Taxon 11:33-40.",
    "kmeans": "Lloyd SP (1982) Least squares quantization in PCM. IEEE Trans Inf Theory 28:129-137.",
    "kmeanspp": "Arthur D, Vassilvitskii S (2007) k-means++: the advantages of careful seeding. Proc 18th ACM-SIAM SODA 1027-1035.",
    "silhouette": "Rousseeuw PJ (1987) Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. J Comput Appl Math 20:53-65.",
})
LINKAGE = {  # option names -> scipy.cluster.hierarchy.linkage methods
    "complete": ("complete", "Complete"), "single": ("single", "Single"), "simple_average": ("weighted", "Simple average (WPGMA)"),
    "group_average": ("average", "Group average (UPGMA)"), "centroid": ("centroid", "Centroid"), "median": ("median", "Median"), "ward": ("ward", "Ward"),
}
DISTANCE = {"euclidean": ("euclidean", "Euclidean"), "manhattan": ("cityblock", "Manhattan"), "pearson": ("correlation", "Pearson correlation (1 - r)"), "cosine": ("cosine", "Cosine (1 - cosine similarity)")}


def _scaled(a: np.ndarray, how: str, axis: int) -> np.ndarray:
    """none | center | standardize, column-wise (axis 0) or row-wise (axis 1)."""
    if how == "none":
        return a
    m = a.mean(axis=axis, keepdims=True)
    out = a - m
    if how == "standardize":
        sd = a.std(axis=axis, ddof=1, keepdims=True)
        if np.any(sd == 0):
            raise TableError(tr("SD が 0 の列(または行)は標準化できません。", "A column (or row) with SD 0 cannot be standardized."))
        out = out / sd
    return out


def _cluster_data(table: dict, opt: dict):
    w = mv_frame(table)
    cols = [c for c in (opt.get("vars") or list(w.columns)) if c in w.columns and not isinstance(w[c].dtype, pd.CategoricalDtype)]
    if len(cols) < 2:
        raise TableError(tr("2 つ以上の数値の変数が必要です。", "At least two numeric variables are needed."))
    d = w[cols].dropna()
    if len(d) < 3:
        raise TableError(tr("欠損のない行が 3 行以上必要です。", "At least three complete rows are needed."))
    labels = [str(i + 1) for i in d.index]
    lab_col = opt.get("label_var")
    if lab_col and lab_col in w.columns:
        labels = [str(v) for v in w.loc[d.index, lab_col]]
    return d, cols, labels


def hierarchical_clustering(table: dict, opt: dict) -> dict:
    from scipy.cluster.hierarchy import cophenet, fcluster, linkage
    from scipy.spatial.distance import pdist
    d, cols, labels = _cluster_data(table, opt)
    raw = d.to_numpy(float)
    col_scale, row_scale = opt.get("col_scale", "standardize"), opt.get("row_scale", "none")
    x = _scaled(_scaled(raw, col_scale, 0), row_scale, 1)  # columns first, then rows
    method = opt.get("linkage", "complete")
    metric = opt.get("distance", "euclidean")
    if method not in LINKAGE or metric not in DISTANCE:
        raise TableError(tr("未対応の連結法か距離です。", "Unknown linkage method or distance."))
    if method in ("centroid", "median", "ward") and metric != "euclidean":
        raise TableError(tr("Centroid・Median・Ward の連結法は Euclidean 距離でだけ使えます。", "The centroid, median and Ward methods need the Euclidean distance."))
    what = opt.get("cluster", "rows")
    item, val = tr("項目", "Item"), tr("値", "Value")
    sections, graphs = [], []
    results = {}
    for side in (["rows", "columns"] if what == "both" else [what]):
        obs = x if side == "rows" else x.T
        names = labels if side == "rows" else cols
        dist = pdist(obs, metric=DISTANCE[metric][0])
        Z = linkage(dist, method=LINKAGE[method][0]) if method not in ("centroid", "median", "ward") else linkage(obs, method=LINKAGE[method][0], metric="euclidean")
        coph = float(cophenet(Z, dist)[0]) if len(names) >= 3 else None
        merge = [[k + 1, _node(int(a), len(names), names), _node(int(b), len(names), names), float(h), int(n)] for k, (a, b, h, n) in enumerate(Z)]
        title = tr("行", "Rows") if side == "rows" else tr("列", "Columns")
        s_m = section(tr(f"結合の順序({title})", f"Merge map ({title})"), [tr("結合の順", "Merge order"), tr("ノード 1", "Node 1"), tr("ノード 2", "Node 2"),
                                                                       tr("結合の高さ(コーフェン距離)", "Height (cophenetic distance)"), tr("含まれる数", "Size")], merge)
        s_m["tab"] = tr("結合の順序", "Merge map")
        sections.append(s_m)
        k = int(_num(opt.get(f"k_{side}"), 0))
        cut = _num(opt.get(f"cut_{side}"), 0)
        member = None
        if k >= 1:
            member = fcluster(Z, t=min(k, len(names)), criterion="maxclust")
        elif cut > 0:
            member = fcluster(Z, t=cut, criterion="distance")
        if member is not None:
            s_c = section(tr(f"クラスタ({title})", f"Clusters ({title})"), [tr("名前", "Name"), tr("クラスタ", "Cluster")], [[n, int(c)] for n, c in zip(names, member)])
            s_c["tab"] = tr("クラスタ", "Clusters")
            sections.append(s_c)
        results[side] = (Z, names, coph, member)
    summ = [[tr("解析した行", "Rows analyzed"), len(d)], [tr("変数", "Variables"), ", ".join(cols)],
            [tr("列の尺度合わせ", "Column scaling"), {"none": tr("なし", "None"), "center": tr("中心化", "Center"), "standardize": tr("標準化", "Standardize")}[col_scale]],
            [tr("行の尺度合わせ", "Row scaling"), {"none": tr("なし", "None"), "center": tr("中心化", "Center"), "standardize": tr("標準化", "Standardize")}[row_scale]],
            [tr("距離", "Distance"), DISTANCE[metric][1]], [tr("連結法", "Linkage"), LINKAGE[method][1]]]
    for side, (_Z, _n, coph, _m) in results.items():
        if coph is not None:
            summ.append([tr(f"コーフェン相関係数({'行' if side == 'rows' else '列'})", f"Cophenetic correlation ({side})"), coph])
    sections.insert(0, section(tr("表形式の結果", "Tabular results"), [item, val], summ))
    for n_, (side, (Z, names, _c, member)) in enumerate(results.items()):
        graphs.append({"key": "dendro" if n_ == 0 else f"dendro_{side}", "name": tr(f"樹形図({'行' if side == 'rows' else '列'})", f"Dendrogram ({side})"),
                       "table": {"type": "dendrogram", "linkage": Z.tolist(), "labels": names, "clusters": None if member is None else [int(c) for c in member]}, "spec": {"legend": False}})
    hm = {"type": "heatmap", "matrix": x.tolist(), "rows": labels, "cols": cols,
          "rowLinkage": results["rows"][0].tolist() if "rows" in results else None, "colLinkage": results["columns"][0].tolist() if "columns" in results else None}
    graphs.append({"key": "heatmap", "name": tr("ヒートマップ", "Heat map"), "table": hm, "spec": {"legend": True}})
    notes = [tr("TycheStat の既定: 列を標準化、Euclidean 距離、Complete 連結(R の hclust の既定)。ほかのソフトの既定で計算した結果とは違うことがあります。", "TycheStat's defaults: standardize columns, Euclidean distance, complete linkage (R hclust's default). Results may differ from those of other software with other defaults."),
             tr("尺度合わせは列を先に、行を後に行います。Simple average = WPGMA、Group average = UPGMA。Centroid・Median・Ward は Euclidean 距離の元データから計算します(scipy)。",
                "Columns are scaled before rows. Simple average = WPGMA, group average = UPGMA. Centroid, median and Ward are computed from the observations with Euclidean distance (scipy).")]
    return {"title": tr("階層クラスタリング", "Hierarchical clustering"), "sections": sections, "notes": notes,
            "methods": [f"scipy.spatial.distance.pdist, scipy.cluster.hierarchy.linkage / fcluster / cophenet — {lib('scipy')}"],
            "references": [REFS["hclust"], REFS["cophenetic"]], "graphs": graphs, "graph": graphs[-1]}


def _node(i: int, n: int, names: list) -> str:
    """A node of scipy's linkage matrix: an observation's name, or the cluster formed at that merge."""
    return names[i] if i < n else tr(f"クラスタ {i - n + 1}", f"Cluster {i - n + 1}")


def kmeans_clustering(table: dict, opt: dict) -> dict:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    d, cols, labels = _cluster_data(table, opt)
    raw = d.to_numpy(float)
    scale = opt.get("col_scale", "standardize")
    x = _scaled(raw, scale, 0)
    k_min, k_max = int(_num(opt.get("k_min"), 2)), int(_num(opt.get("k_max"), 2))
    k_min, k_max = max(1, min(k_min, k_max)), min(len(d), max(k_min, k_max))
    seed = int(_num(opt.get("seed"), 0)) or int(np.random.default_rng().integers(1, 2**31 - 1))
    fits = {}
    for k in range(k_min, k_max + 1):
        fits[k] = KMeans(n_clusters=k, init="k-means++", n_init=1, random_state=seed).fit(x)
    item, val = tr("項目", "Item"), tr("値", "Value")
    rows_k = []
    for k, f in fits.items():
        sil = float(silhouette_score(x, f.labels_)) if 2 <= k < len(d) else None
        rows_k.append([k, float(f.inertia_), sil])
    s_k = section(tr("クラスタ数ごとのあてはまり", "Fit for each number of clusters"), [tr("クラスタ数 k", "k"), tr("群内平方和 (WCSS)", "Within-cluster sum of squares (WCSS)"), tr("平均シルエット", "Mean silhouette")], rows_k)
    show = int(_num(opt.get("k_show"), k_max))
    show = show if show in fits else k_max
    f = fits[show]
    s_c = section(tr(f"クラスタ(k = {show})", f"Clusters (k = {show})"), [tr("行", "Row"), tr("クラスタ", "Cluster")], [[n, int(c) + 1] for n, c in zip(labels, f.labels_)])
    s_c["tab"] = tr("クラスタ", "Clusters")
    centers = _scaled_back(f.cluster_centers_, raw, scale)
    s_m = section(tr(f"クラスタの中心(元の尺度、k = {show})", f"Cluster centers (original scale, k = {show})"), [tr("クラスタ", "Cluster"), tr("数", "N"), *cols],
                  [[i + 1, int((f.labels_ == i).sum()), *[float(v) for v in centers[i]]] for i in range(show)])
    s_m["tab"] = tr("クラスタ", "Clusters")
    summ = [[tr("解析した行", "Rows analyzed"), len(d)], [tr("変数", "Variables"), ", ".join(cols)],
            [tr("列の尺度合わせ", "Column scaling"), {"none": tr("なし", "None"), "center": tr("中心化", "Center"), "standardize": tr("標準化", "Standardize")}[scale]],
            [tr("乱数の種", "Random seed"), seed]]
    from .xymore import _xy_table
    ks = list(fits)
    graphs = [{"key": "elbow", "name": tr("エルボー", "Elbow plot"), "table": _xy_table(ks, {"WCSS": [r[1] for r in rows_k]}),
               "spec": {"error": "none", "showPoints": True, "connect": True, "legend": False, "xLabel": tr("クラスタ数 k", "Number of clusters k"), "yLabel": "WCSS", "xStep": 1, "xDecimals": 0}}]
    if any(r[2] is not None for r in rows_k):
        graphs.append({"key": "silhouette", "name": tr("シルエット", "Silhouette plot"), "table": _xy_table(ks, {tr("平均シルエット", "Mean silhouette"): [r[2] for r in rows_k]}),
                       "spec": {"error": "none", "showPoints": True, "connect": True, "legend": False, "xLabel": tr("クラスタ数 k", "Number of clusters k"), "yLabel": tr("平均シルエット", "Mean silhouette"), "xStep": 1, "xDecimals": 0}})
    a_, b_ = cols[0], cols[1]
    groups = [tr(f"クラスタ {i + 1}", f"Cluster {i + 1}") for i in range(show)]
    pts = {"type": "xy", "groups": groups, "nrep": 1, "xTitle": a_, "rowLabels": [repr(float(v)) for v in d[a_]],
           "values": [[[repr(float(d[b_].iloc[r]))] if f.labels_[r] == i else [] for i in range(show)] for r in range(len(d))]}
    graphs.append({"key": "clustered", "name": tr("クラスタ別のデータ", "Clustered data"), "table": pts,
                   "spec": {"error": "none", "showPoints": True, "legend": True, "xLabel": a_, "yLabel": b_}})
    notes = [tr("初期値は k-means++、計算は Lloyd 法(scikit-learn)です。Hartigan-Wong 法(R の kmeans の既定)は Python のライブラリにありません。多くの場合同じ分け方になりますが、違うこともあります。",
                "Starting centres by k-means++; iterations by Lloyd's algorithm (scikit-learn). The Hartigan-Wong algorithm (the default of R's kmeans) is not in any Python library; the partitions usually agree but can differ."),
             tr("TycheStat の既定: 列を標準化。同じ乱数の種で同じ結果になります。ほかのソフトの既定で計算した結果とは違うことがあります。", "TycheStat's default: standardize columns. The same seed gives the same result. Results may differ from those of other software with other defaults."),
             tr("クラスタ数の目安: 群内平方和の折れ曲がり(エルボー)と、平均シルエットが最大の k。gap 統計量と 17 手法の合議は入れていません。",
                "To choose k: the bend of the WCSS curve (elbow) and the k with the largest mean silhouette. The gap statistic and the 17-method consensus are not included.")]
    return {"title": tr("k-means クラスタリング", "K-means clustering"), "sections": [section(tr("表形式の結果", "Tabular results"), [item, val], summ), s_k, s_c, s_m],
            "notes": notes, "methods": [f"sklearn.cluster.KMeans(init='k-means++', n_init=1), sklearn.metrics.silhouette_score — {lib('scikit-learn')}"],
            "references": [REFS["kmeans"], REFS["kmeanspp"], REFS["silhouette"]], "graphs": graphs, "graph": graphs[-1]}


def _scaled_back(c: np.ndarray, raw: np.ndarray, how: str) -> np.ndarray:
    if how == "none":
        return c
    out = c * raw.std(axis=0, ddof=1) if how == "standardize" else c
    return out + raw.mean(axis=0)


# ------------------------------------------------------------------------------ multifactor ANOVA
def multifactor_anova(table: dict, opt: dict) -> dict:
    """Ordinary N-way ANOVA from a Multiple-variables table (one row per observation): main effects
    and chosen 2- and 3-way interactions, Type III sums of squares with sum-to-zero contrasts."""
    import statsmodels.formula.api as smf
    from itertools import combinations
    from statsmodels.stats.anova import anova_lm
    factors = list(opt.get("factors") or [])
    w = mv_frame(table, factors)
    cols = list(w.columns)
    y = opt.get("y") if opt.get("y") in cols else next((c for c in cols if not isinstance(w[c].dtype, pd.CategoricalDtype)), None)
    factors = [f for f in factors if f in cols and f != y] or [c for c in cols if isinstance(w[c].dtype, pd.CategoricalDtype)]
    if y is None or isinstance(w[y].dtype, pd.CategoricalDtype):
        raise TableError(tr("応答(Y)にする数値の変数を選んでください。", "Choose a numeric response variable (Y)."))
    if not factors:
        raise TableError(tr("要因(カテゴリ変数)を 1 つ以上選んでください。", "Choose at least one factor (categorical variable)."))
    d = w[[y, *factors]].dropna().copy()
    safe = {f: f"F{i}" for i, f in enumerate(factors)}
    for f in factors:
        d[f] = d[f].astype(str) if not isinstance(d[f].dtype, pd.CategoricalDtype) else d[f].cat.remove_unused_categories()
        if d[f].nunique() < 2:
            raise TableError(tr(f"要因「{f}」の水準が 1 つしかありません。", f"The factor '{f}' has only one level."))
    yv = d[y].to_numpy(float)
    dd = pd.DataFrame({"Y": yv - yv.mean(), **{safe[f]: d[f] for f in factors}})  # centred: same ANOVA, accurate for values with a large common level
    order = int(_num(opt.get("interactions"), 2 if len(factors) >= 2 else 1))  # highest order of interaction
    order = max(1, min(order, 3, len(factors)))
    terms = [f"C({safe[f]}, Sum)" for f in factors]
    for k in range(2, order + 1):
        terms += [":".join(f"C({safe[f]}, Sum)" for f in combo) for combo in combinations(factors, k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = smf.ols("Y ~ " + " + ".join(terms), dd).fit()
    if np.linalg.matrix_rank(model.model.exog) < model.model.exog.shape[1]:
        # an empty combination of levels: the Type III tests of the model with that interaction are not defined
        raise TableError(tr("値が 1 つもない水準の組み合わせ(空のセル)があるため、この交互作用を含むモデルは解析できません。交互作用の次数を下げるか(主効果だけなら空のセルがあっても解析できます)、要因を減らしてください。",
                            "A combination of levels has no values (an empty cell), so the model with these interactions cannot be analysed. Lower the order of the interactions "
                            "(main effects only can be analysed with empty cells) or use fewer factors."))
    if model.df_resid <= 0:
        raise TableError(tr("残差の自由度がありません(各セルに 2 つ以上の値が必要です)。", "There are no residual degrees of freedom (each cell needs two or more values)."))
    aov = anova_lm(model, typ=3)
    back = {f"C({safe[f]}, Sum)": f for f in factors}
    def name(term):
        return " × ".join(back[p] for p in term.split(":"))
    res = aov.loc["Residual"]
    total = float(model.centered_tss)
    rows, eff = [], []
    for term in aov.index:
        if term in ("Intercept", "Residual"):
            continue
        r = aov.loc[term]
        rows.append([name(term), float(r["sum_sq"]), int(r["df"]), float(r["sum_sq"] / r["df"]), f"F ({int(r['df'])}, {int(res['df'])}) = {r['F']:.4g}", float(r["PR(>F)"]), stars(r["PR(>F)"])])
        pe = float(r["sum_sq"] / (r["sum_sq"] + res["sum_sq"]))
        eff.append([name(term), float(r["sum_sq"]) / total, pe, float(np.sqrt(pe / (1 - pe))) if pe < 1 else None])
    rows.append([tr("残差", "Residual"), float(res["sum_sq"]), int(res["df"]), float(res["sum_sq"] / res["df"]), "", None, ""])
    item, val = tr("項目", "Item"), tr("値", "Value")
    sections = [section(tr("分散分析表(タイプ III)", "ANOVA table (Type III)"), ["", "SS", "DF", "MS", "F (DFn, DFd)", tr("P 値", "P value"), tr("P 値の要約", "P value summary")], rows)]
    if opt.get("effect_sizes"):
        sections.append(section(tr("効果量", "Effect sizes"), [tr("変動要因", "Source of Variation"), "η²", tr("偏 η²", "Partial η²"), tr("Cohen の f", "Cohen's f")], eff))
    cells = d.groupby(factors, observed=True)[y].agg(["mean", "std", "count"]).reset_index()
    s_c = section(tr("セルの平均", "Cell means"), [*factors, tr("平均", "Mean"), "SD", "N"], [[*(str(v) for v in r[:len(factors)]), float(r[-3]), None if pd.isna(r[-2]) else float(r[-2]), int(r[-1])] for r in cells.itertuples(index=False)])
    s_c["tab"] = tr("セルの平均", "Cell means")
    sections += [s_c, section(tr("データの要約", "Data summary"), [item, val], [[tr("値の数", "Number of values"), len(d)], [tr("応答", "Response"), y],
                                                                             [tr("要因", "Factors"), ", ".join(f"{f}({d[f].nunique()} {tr('水準', 'levels')})" for f in factors)]])]
    notes = [tr(f"通常の(反復測定でない)多因子分散分析です。主効果と {order} 次までの交互作用、タイプ III の平方和(和が 0 の対比)。各観測は独立と仮定します。",
                f"Ordinary (not repeated measures) multifactor ANOVA: main effects and interactions up to order {order}, Type III sums of squares (sum-to-zero contrasts). Observations are assumed independent."),
             tr("多重比較はまだありません。", "Multiple comparisons are not yet available.")]
    return {"title": tr("多因子分散分析", "Multifactor ANOVA"), "sections": sections, "notes": notes,
            "methods": [f"statsmodels OLS (C(factor, Sum)) + anova_lm(typ=3) — {lib('statsmodels')}"], "references": []}


# ------------------------------------------------------------------------------ analyses of other table types from a Multiple-variables table
def _levels(w, g):
    if g not in w.columns:
        raise TableError(tr("群(グループ)の変数を選んでください。", "Choose the grouping variable."))
    col = w[g]
    return [lv for lv in (col.cat.categories if isinstance(col.dtype, pd.CategoricalDtype) else sorted(col.dropna().unique()))], col.astype(str) if not isinstance(col.dtype, pd.CategoricalDtype) else col


def mv_to_column(table: dict, opt: dict) -> dict:
    """A Column table: one data set per level of the grouping variable. With a subject variable the
    rows are the subjects (paired / repeated measures)."""
    w = mv_frame(table, [opt.get("group")] if opt.get("group") else ())
    y, g, subj = opt.get("y"), opt.get("group"), opt.get("subject")
    if y not in w.columns or isinstance(w[y].dtype, pd.CategoricalDtype):
        raise TableError(tr("応答(Y)にする数値の変数を選んでください。", "Choose a numeric response variable (Y)."))
    levels, gcol = _levels(w, g)
    levels = [str(lv) if not isinstance(lv, str) else lv for lv in levels]
    gcol = gcol.astype(str)
    if subj and subj in w.columns:
        d = pd.DataFrame({"y": w[y], "g": gcol, "s": w[subj].astype(str)}).dropna()
        if d.duplicated(["g", "s"]).any():
            raise TableError(tr("同じ個体・同じ群の値が 2 つ以上あります。", "A subject has more than one value in the same group."))
        wide = d.pivot(index="s", columns="g", values="y").reindex(columns=levels)
        vals = [[[repr(float(v))] if pd.notna(v) else [] for v in row] for row in wide.to_numpy()]
    else:
        d = pd.DataFrame({"y": w[y], "g": gcol}).dropna()
        cols = [d.loc[d["g"] == lv, "y"].to_numpy(float) for lv in levels]
        n = max((len(c) for c in cols), default=0)
        vals = [[[repr(float(c[i]))] if i < len(c) else [] for c in cols] for i in range(n)]
    return {"type": "column", "groups": levels, "nrep": 1, "values": vals}


def mv_to_survival(table: dict, opt: dict) -> dict:
    """A Survival table (X = elapsed time; one data set per group, event code in its column)."""
    w = mv_frame(table, [opt.get("group")] if opt.get("group") else ())
    t, e, g = opt.get("time"), opt.get("event"), opt.get("group")
    if t not in w.columns or e not in w.columns:
        raise TableError(tr("経過時間とイベントの変数を選んでください。", "Choose the elapsed time and event variables."))
    if g and g in w.columns:
        levels, gcol = _levels(w, g)
        gcol = gcol.astype(str)
        levels = [str(lv) for lv in levels]
    else:
        levels, gcol = [tr("全体", "All")], pd.Series([tr("全体", "All")] * len(w), index=w.index)
    d = pd.DataFrame({"t": w[t], "e": w[e], "g": gcol}).dropna()
    rows, labels = [], []
    for _, r in d.iterrows():
        labels.append(repr(float(r["t"])))
        rows.append([[repr(float(r["e"]))] if lv == r["g"] else [] for lv in levels])
    return {"type": "survival", "groups": levels, "nrep": 1, "rowLabels": labels, "values": rows}


def mv_to_xy(table: dict, opt: dict) -> dict:
    """An XY table: X and Y variables, one data set per level of the grouping variable."""
    w = mv_frame(table, [opt.get("group")] if opt.get("group") else ())
    x, y, g = opt.get("x_var"), opt.get("y"), opt.get("group")
    if x not in w.columns or y not in w.columns:
        raise TableError(tr("X と Y の変数を選んでください。", "Choose the X and Y variables."))
    if g and g in w.columns:
        levels, gcol = _levels(w, g)
        gcol, levels = gcol.astype(str), [str(lv) for lv in levels]
    else:
        levels, gcol = [y], pd.Series([y] * len(w), index=w.index)
    d = pd.DataFrame({"x": w[x], "y": w[y], "g": gcol}).dropna()
    return {"type": "xy", "groups": levels, "nrep": 1, "xTitle": x, "rowLabels": [repr(float(v)) for v in d["x"]],
            "values": [[[repr(float(r["y"]))] if lv == r["g"] else [] for lv in levels] for _, r in d.iterrows()]}


def _from_mv(convert, analysis):
    def run(table: dict, opt: dict) -> dict:
        res = analysis(convert(table, opt), opt)
        res = dict(res)
        res["notes"] = [tr("多変量の表から、選んだ変数で組み替えた表を解析しています。", "The Multiple-variables table was rearranged with the chosen variables and analysed.")] + list(res.get("notes") or [])
        return res
    return run


def two_group_mv(table: dict, opt: dict) -> dict:
    from .column import two_group
    t = mv_to_column(table, opt)
    if len(t["groups"]) != 2:
        raise TableError(tr(f"群の変数の水準がちょうど 2 つ必要です(いまは {len(t['groups'])} つ)。", f"The grouping variable needs exactly two levels ({len(t['groups'])} now)."))
    return _from_mv(lambda *_: t, two_group)(table, {**opt, "a": t["groups"][0], "b": t["groups"][1]})


def survival_mv(table: dict, opt: dict) -> dict:
    from .survival import survival
    return _from_mv(mv_to_survival, survival)(table, opt)


def nonlinear_mv(table: dict, opt: dict) -> dict:
    from .xy import nonlinear
    return _from_mv(mv_to_xy, nonlinear)(table, opt)


# ------------------------------------------------------------------------------ compact letter display
def compact_letters(comparisons: list[dict], means: dict, alpha: float) -> dict | None:
    """Letters for groups after comparing every pair: groups that share a letter do not differ
    (adjusted P >= alpha). R multcompView (Piepho's insert-absorb algorithm); groups are passed in
    order of decreasing mean so that the largest mean gets A. None without R / multcompView."""
    from . import rbridge
    if not rbridge.capabilities().get("cld") or not comparisons:
        return None
    order = sorted(means, key=lambda g: -means[g])
    code = {g: f"g{i + 1}" for i, g in enumerate(order)}
    rows = [(code[c["a"]], code[c["b"]], float(c["p"])) for c in comparisons if c["a"] in code and c["b"] in code]
    if len(rows) != len(order) * (len(order) - 1) // 2:
        return None
    data = pd.DataFrame(rows, columns=["a", "b", "p"]).assign(alpha=alpha)
    out = rbridge.run(rbridge.CLD, data)
    back = {v: k for k, v in code.items()}
    raw = {back[k]: v for k, v in out.items()}
    # rename the letters in order of first appearance, scanning the groups from the largest mean down
    rename, nxt = {}, 0
    for g in order:
        for ch in raw.get(g, ""):
            if ch not in rename:
                rename[ch] = chr(65 + nxt) if nxt < 26 else f"A{nxt}"
                nxt += 1
    return {g: "".join(sorted(rename[ch] for ch in raw[g])) for g in order if g in raw}
