"""Cox proportional hazards regression checked against R survival::coxph."""
import numpy as np
import pytest

from statbench import nbcode
from statbench.multivar import cox_regression
from statbench.tables import TableError


def _table():
    # synthetic data (no real research data); the same draw was analysed with R survival 3.x coxph
    rng = np.random.default_rng(3)
    n = 40
    age = rng.normal(60, 8, n).round()
    trt = rng.integers(0, 2, n).astype(float)
    t = np.round(rng.exponential(10 * np.exp(-0.03 * (age - 60) + 0.7 * trt)), 0) + 1
    ev = (rng.random(n) < 0.75).astype(float)
    return {"type": "multiple", "groups": ["time", "event", "age", "trt"], "values": [[[float(a)] for a in row] for row in zip(t, ev, age, trt)]}


# R: coxph(Surv(time, event) ~ age + trt, ties = ...); summary()$coefficients, logtest, waldtest, loglik, AIC, concordance
R = {"efron": {"coef": [0.04282398, -0.36620759], "se": [0.02387059, 0.36439765], "p": [0.07281223, 0.31491277], "lr": 5.2175817, "wald": 4.66,
               "ll": [-91.4303554, -88.8215646], "aic": 181.6431291, "c": 0.6477273},
     "breslow": {"coef": [0.03996362, -0.36852986], "se": [0.0235035, 0.3646517], "p": [0.08906956, 0.31219110], "lr": 4.8083064, "wald": 4.34,
                 "ll": [-92.7285231, -90.3243699], "aic": 184.6487398, "c": 0.6525974}}


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_cox_matches_r(ties):
    r = cox_regression(_table(), {"time": "time", "event": "event", "ties": ties})
    beta = r["sections"][0]["rows"]
    exp = R[ties]
    assert [row[1] for row in beta] == pytest.approx(exp["coef"], rel=1e-6)
    assert [row[2] for row in beta] == pytest.approx(exp["se"], rel=1e-6)
    assert [row[5] for row in beta] == pytest.approx(exp["p"], rel=1e-6)
    tests = r["sections"][2]["rows"]
    assert tests[0][1] == pytest.approx(exp["lr"], rel=1e-6)
    assert tests[1][1] == pytest.approx(exp["wald"], abs=0.006)
    diag = r["sections"][3]["rows"]
    assert diag[1][2] == pytest.approx(exp["ll"][0], rel=1e-7) and diag[1][1] == pytest.approx(exp["ll"][1], rel=1e-7)
    assert diag[3][1] == pytest.approx(exp["aic"], rel=1e-7)
    assert r["sections"][4]["rows"][0][1] == pytest.approx(exp["c"], rel=1e-6)


def test_other_codes_and_errors():
    t = _table()
    t["values"][0][1] = [2.0]  # a code that is neither event nor censored
    r = cox_regression(t, {"time": "time", "event": "event"})
    summ = r["sections"][-1]["rows"]
    assert summ[0][1] == 39  # the row is treated as missing (the default)
    r2 = cox_regression(t, {"time": "time", "event": "event", "other": "censored"})
    assert r2["sections"][-1]["rows"][0][1] == 40
    with pytest.raises(TableError):
        cox_regression(_table(), {"time": "time", "event": "event", "ties": "exact"})


def test_cox_notebook_code_reproduces():
    ns = {}
    t = _table()
    exec(nbcode.PRELUDE, ns)
    exec(nbcode.data_cell("t1", t), ns)
    exec(nbcode.GENERATORS["cox_regression"]("t1", t, {"time": "time", "event": "event", "ties": "efron"}), ns)
    assert list(ns["fit"].params) == pytest.approx(R["efron"]["coef"], rel=1e-6)
    src = nbcode.GENERATORS["cox_regression"]("t1", t, {})
    assert "statbench" not in src


# ------------------------------------------------------------------------------ PCA
from statbench.multivar import pca  # noqa: E402


def _pca_table():
    rng = np.random.default_rng(0)
    n = 30
    f = rng.normal(size=(n, 2))
    X = np.c_[f[:, 0] + .3 * rng.normal(size=n), f[:, 0] + .3 * rng.normal(size=n), f[:, 1] + .3 * rng.normal(size=n), f[:, 1] * 2 + .5 * rng.normal(size=n), rng.normal(size=n)]
    return {"type": "multiple", "groups": list("ABCDE"), "values": [[[float(v)] for v in r] for r in X]}


# R: prcomp(d, scale. = TRUE)$sdev^2 and prcomp(d)$sdev^2; loadings of PC1 = rotation[, 1] * sdev[1] (R's sign is opposite)
R_EIG_STD = [2.85203090, 1.14821673, 0.86088383, 0.09262587, 0.04624268]
R_EIG_CEN = [4.19169655, 1.25943888, 0.79156786, 0.09711034, 0.04291008]
R_LOAD1 = [-0.83177444, -0.86024255, -0.86277366, -0.81845123, 0.07696836]


def test_pca_matches_r():
    r = pca(_pca_table(), {"select": "all"})
    assert [row[1] for row in r["sections"][1]["rows"]] == pytest.approx(R_EIG_STD, rel=1e-7)
    load1 = [row[1] for row in r["sections"][2]["rows"]]
    assert np.abs(load1) == pytest.approx(np.abs(R_LOAD1), rel=1e-7)
    r2 = pca(_pca_table(), {"select": "all", "scaling": "center"})
    assert [row[1] for row in r2["sections"][1]["rows"]] == pytest.approx(R_EIG_CEN, rel=2e-7)
    assert [g["key"] for g in r["graphs"]] == ["scree", "prop", "scores", "loadings", "biplot"]


def test_pca_selection_rules():
    t = _pca_table()
    sel = lambda r: [row[0] for row in r["sections"][1]["rows"] if row[-1] in ("はい", "Yes")]  # noqa: E731
    assert sel(pca(t, {"select": "kaiser"})) == ["PC1", "PC2"]
    assert sel(pca(t, {"select": "first", "k": 3})) == ["PC1", "PC2", "PC3"]
    assert sel(pca(t, {"select": "variance", "target": 80})) == ["PC1", "PC2"]
    a = pca(t, {"select": "parallel", "seed": 123})
    b = pca(t, {"select": "parallel", "seed": 123})
    assert a["sections"][1]["rows"] == b["sections"][1]["rows"]  # the same seed gives the same thresholds
    assert sel(a) == ["PC1"]


def test_pca_notebook_code_reproduces():
    t = _pca_table()
    ns = {}
    exec(nbcode.PRELUDE, ns)
    exec(nbcode.data_cell("t1", t), ns)
    opt = {"select": "parallel", "seed": 77, "n_sim": 200, "percentile": 95}
    exec(nbcode.GENERATORS["pca"]("t1", t, opt), ns)
    app = pca(t, opt)["sections"][1]["rows"]
    assert list(ns["eigenvalues"]) == pytest.approx([row[1] for row in app], rel=1e-10)
    assert list(ns["threshold"]) == pytest.approx([row[5] for row in app], rel=1e-10)
    assert "statbench" not in nbcode.GENERATORS["pca"]("t1", t, opt)


# ------------------------------------------------------------------------------ two-way ANOVA, main effects only
def test_two_way_main_effects_only_matches_additive_model():
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    from statbench.grouped import two_way_anova
    from statbench.tables import to_long
    rng = np.random.default_rng(5)
    vals = [[list(np.round(rng.normal(10 + r + 2 * c, 1, 3), 2)) for c in range(3)] for r in range(2)]
    vals[1][2] = []  # an empty cell is allowed without the interaction
    t = {"type": "grouped", "groups": ["A", "B", "C"], "rowLabels": ["r1", "r2"], "nrep": 3, "values": vals}
    r = two_way_anova(t, {"model": "main"})
    d = to_long(t)
    ref = anova_lm(smf.ols("value ~ C(row, Sum) + C(group, Sum)", d).fit(), typ=3)
    ps = [row[-1] for row in r["sections"][1]["rows"][:2]]
    assert ps == pytest.approx([ref.loc["C(row, Sum)", "PR(>F)"], ref.loc["C(group, Sum)", "PR(>F)"]], rel=1e-10)
    assert all("交互作用" not in str(row[0]) and "Interaction" not in str(row[0]) for row in r["sections"][1]["rows"])
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["two_way_anova"]("t1", t, {"model": "main"}), ns)
    assert "C(row, Sum):C(column, Sum)" not in ns["anova"].index


# ------------------------------------------------------------------------------ lognormal t tests
@pytest.mark.parametrize("test,eq", [("lognormal_t", True), ("lognormal_welch_t", False)])
def test_lognormal_t_is_a_t_test_on_logs(test, eq):
    from scipy import stats
    from statbench.column import two_group
    x, y = [12.1, 15.3, 9.8, 22.4, 18.0], [30.2, 41.5, 25.9, 60.3, 35.0, 28.8]
    t = {"type": "column", "groups": ["A", "B"], "nrep": 1, "values": [[[a], [b]] for a, b in zip(x + [None], y)]}
    t["values"][-1][0] = []
    r = two_group(t, {"test": test, "a": "A", "b": "B"})
    ref = stats.ttest_ind(np.log10(x), np.log10(y), equal_var=eq)
    rows = {row[0]: row[1] for s in r["sections"] for row in s["rows"]}
    assert rows["P 値"] == pytest.approx(ref.pvalue, rel=1e-12)
    ratio = 10 ** (np.mean(np.log10(x)) - np.mean(np.log10(y)))
    assert rows["幾何平均の比 (A / B)"] == pytest.approx(ratio, rel=1e-12)
    ci = ref.confidence_interval(0.95)
    assert rows["比の 95% CI 下限"] == pytest.approx(10 ** ci.low, rel=1e-12)
    # the same with natural logs (the base does not matter)
    assert np.exp(stats.ttest_ind(np.log(x), np.log(y), equal_var=eq).confidence_interval(0.95).low) == pytest.approx(10 ** ci.low, rel=1e-10)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["two_group"]("t1", t, {"test": test, "a": "A", "b": "B"}), ns)
    assert ns["p_value"] == pytest.approx(ref.pvalue, rel=1e-12)
    with pytest.raises(TableError):
        bad = {**t, "values": [[[0.0], [1.0]], [[2.0], [3.0]], [[1.0], [2.0]]]}
        two_group(bad, {"test": test, "a": "A", "b": "B"})


# ------------------------------------------------------------------------------ lognormal one-sample t and one-way ANOVA
LOGN = {"type": "column", "groups": ["A", "B", "C"], "nrep": 1,
        "values": [[[12.1], [30.2], [8.1]], [[15.3], [41.5], [9.9]], [[9.8], [25.9], [7.2]], [[22.4], [60.3], [12.5]], [[18.0], [35.0], [10.1]]]}


def test_lognormal_one_sample():
    from scipy import stats
    from statbench.colmore import one_sample
    r = one_sample(LOGN, {"test": "lognormal", "mu": 10})
    rows = {row[0]: row[1:] for row in r["sections"][0]["rows"]}
    a = np.array([12.1, 15.3, 9.8, 22.4, 18.0])
    ref = stats.ttest_1samp(np.log10(a), 1.0)
    assert rows["P 値"][0] == pytest.approx(ref.pvalue, rel=1e-12)
    assert rows["比 (実際 / 仮説)"][0] == pytest.approx(10 ** np.log10(a).mean() / 10, rel=1e-12)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", LOGN), ns); exec(nbcode.GENERATORS["one_sample"]("t1", LOGN, {"test": "lognormal", "mu": 10}), ns)
    assert ns["result"]["P"].iloc[0] == pytest.approx(ref.pvalue, rel=1e-12)


def test_lognormal_one_way_anova():
    from scipy import stats
    from statbench.column import one_way
    r = one_way(LOGN, {"test": "anova", "lognormal": True, "compare": "all", "method": "tukey"})
    logs = [np.log10([row[j][0] for row in LOGN["values"]]) for j in range(3)]
    p = next(row[1] for row in r["sections"][0]["rows"] if row[0] == "P 値")
    assert p == pytest.approx(stats.f_oneway(*logs).pvalue, rel=1e-10)
    mc_sec = next(s for s in r["sections"] if "幾何平均の比" in s["columns"])
    tk = stats.tukey_hsd(*logs)
    assert mc_sec["rows"][0][1] == pytest.approx(10 ** tk.statistic[0, 1], rel=1e-10)
    assert mc_sec["rows"][0][2] == pytest.approx(10 ** tk.confidence_interval(0.95).low[0, 1], rel=1e-10)
    assert r["title"].startswith("lognormal")
    with pytest.raises(TableError):
        one_way({**LOGN, "values": [[[0.0], [1.0], [2.0]]] + LOGN["values"][1:]}, {"test": "anova", "lognormal": True})
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", LOGN), ns); src = nbcode.GENERATORS["one_way"]("t1", LOGN, {"test": "anova", "lognormal": True})
    exec(src, ns)
    assert "np.log10" in src


def test_lognormal_rm_one_way():
    from statbench.repeated import rm_one_way
    plain = rm_one_way(LOGN, {"test": "rm_anova", "compare": "all", "method": "sidak"})
    logged = rm_one_way(LOGN, {"test": "rm_anova", "compare": "all", "method": "sidak", "lognormal": True})
    assert logged["title"].startswith("lognormal")
    sec = next(s for s in logged["sections"] if "幾何平均の比" in s["columns"])
    a, b = np.log10([row[0][0] for row in LOGN["values"]]), np.log10([row[1][0] for row in LOGN["values"]])
    assert sec["rows"][0][1] == pytest.approx(10 ** (a.mean() - b.mean()), rel=1e-10)
    assert plain["sections"][0]["rows"] != logged["sections"][0]["rows"]


# ------------------------------------------------------------------------------ estimation plot
def test_estimation_plot():
    from scipy import stats
    from statbench import plots
    from statbench.column import two_group
    t = {"type": "column", "groups": ["Ctrl", "Drug"], "nrep": 1, "values": [[[10.1], [13.2]], [[11.5], [14.9]], [[9.3], [12.0]], [[12.2], [15.8]], [[10.8], [13.1]]]}
    c, d = np.array([10.1, 11.5, 9.3, 12.2, 10.8]), np.array([13.2, 14.9, 12.0, 15.8, 13.1])
    for test, ref in [("unpaired_t", stats.ttest_ind(d, c)), ("welch_t", stats.ttest_ind(d, c, equal_var=False)), ("paired_t", stats.ttest_rel(d, c))]:
        # the graph shows second - first whatever direction the results report
        e = two_group(t, {"test": test, "a": "Ctrl", "b": "Drug", "direction": "b_a"})["graph"]["spec"]["estimation"]
        ci = ref.confidence_interval(0.95)
        assert (e["diff"], e["lo"], e["hi"], e["ref"]) == pytest.approx((d.mean() - c.mean(), ci.low, ci.high, c.mean()), rel=1e-12)
        g = two_group(t, {"test": test, "a": "Ctrl", "b": "Drug"})["graph"]
        assert plots.render(g["table"], g["spec"], "svg").startswith(b"<?xml")
    assert "graph" not in two_group(t, {"test": "mann_whitney", "a": "Ctrl", "b": "Drug"})


# ------------------------------------------------------------------------------ Kaplan-Meier additions
def _km_table():
    rng = np.random.default_rng(11)
    groups, rows, labels = ["A", "B", "C"], [], []
    for k, g in enumerate(groups):
        t = np.round(rng.exponential(10 + 6 * k, 25), 1) + 0.1
        c = (rng.random(25) < 0.8).astype(int)
        for ti, ci in zip(t, c):
            labels.append(repr(float(ti)))
            r = [[] for _ in groups]
            r[k] = [int(ci)]
            rows.append(r)
    return {"type": "survival", "groups": groups, "rowLabels": labels, "values": rows}


def test_median_ci_and_pairwise_logrank_match_r():
    from statbench.survival import survival
    r = survival(_km_table(), {"compare": "all", "method": "lsd"})
    med = next(s for s in r["sections"] if s["title"] == "生存期間の中央値")["rows"]
    # R: survfit(Surv(time, status) ~ grp, conf.type = "log-log") medians and CIs
    assert [row[1:] for row in med] == [pytest.approx(v, rel=1e-9) for v in ([8.2, 3.6, 23.6], [9.8, 2.9, 19.9], [19.6, 8.6, 41.1])]
    mcs = next(s for s in r["sections"] if s["title"].startswith("対比較"))["rows"]
    # R: survdiff on each pair
    assert [row[1] for row in mcs] == pytest.approx([0.02782802, 5.786025, 4.992879], rel=1e-6)
    assert [row[2] for row in mcs] == pytest.approx([0.8675138, 0.01615407, 0.02545183], rel=1e-6)
    hs = survival(_km_table(), {"compare": "control", "control": "C"})
    rows = next(s for s in hs["sections"] if s["title"].startswith("対比較"))["rows"]
    from statsmodels.stats.multitest import multipletests
    assert [row[3] for row in rows] == pytest.approx(list(multipletests([row[2] for row in rows], method="holm-sidak")[1]), rel=1e-12)
    ns = {}
    t = _km_table()
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["survival"]("t1", t, {"compare": "all", "method": "lsd"}), ns)
    assert list(ns["pairwise"]["P"]) == pytest.approx([row[2] for row in mcs], rel=1e-10)


def test_number_at_risk_table_draws():
    from statbench import plots
    t = _km_table()
    svg = plots.render(t, {"riskTable": True, "riskCensored": True}, "svg").decode()
    assert "25 (0)" in svg  # everyone is at risk at time 0
    plain = plots.render(t, {}, "svg").decode()
    assert "25 (0)" not in plain


# ------------------------------------------------------------------------------ effect sizes
def test_effect_sizes():
    import pingouin as pg
    from statbench.column import one_way, two_group
    from statbench.grouped import two_way_anova
    x, y = np.array([12.1, 15.3, 9.8, 22.4, 18.0]), np.array([30.2, 41.5, 25.9, 60.3, 35.0])
    t2 = {"type": "column", "groups": ["A", "B"], "nrep": 1, "values": [[[a], [b]] for a, b in zip(x, y)]}
    r = two_group(t2, {"test": "unpaired_t", "a": "A", "b": "B", "effect_sizes": True, "f_test": False})
    es = next(s for s in r["sections"] if s["title"] == "効果量")["rows"]
    sp = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
    assert es[0][1] == pytest.approx((x.mean() - y.mean()) / sp, rel=1e-12)  # difference / pooled SD
    assert es[1][1] == pytest.approx(pg.compute_effsize(x, y, eftype="hedges"), rel=1e-12)
    r1 = one_way(LOGN, {"test": "anova", "effect_sizes": True})
    eta = next(s for s in r1["sections"] if s["title"] == "効果量")["rows"][0][1]
    r2 = next(row[1] for row in r1["sections"][0]["rows"] if row[0] == "R²")
    assert eta == pytest.approx(r2, rel=1e-12)  # one-way: eta² = R²
    rng = np.random.default_rng(2)
    t = {"type": "grouped", "groups": ["A", "B"], "rowLabels": ["r1", "r2"], "nrep": 3, "values": [[list(rng.normal(10 + i + 2 * j, 1, 3)) for j in range(2)] for i in range(2)]}
    rr = two_way_anova(t, {"effect_sizes": True})
    eff = next(s for s in rr["sections"] if s["title"] == "効果量")["rows"]
    tab = {row[0]: row for row in rr["sections"][1]["rows"]}
    total = sum(row[1] for row in rr["sections"][1]["rows"])
    for row in eff:
        ss = tab[row[0]][1]
        assert row[1] == pytest.approx(ss / total, rel=1e-9)
        assert row[2] == pytest.approx(ss / (ss + tab["残差"][1]), rel=1e-9)
        assert row[3] == pytest.approx(np.sqrt(row[2] / (1 - row[2])), rel=1e-9)
    for kind, tb, opt in [("two_group", t2, {"test": "unpaired_t", "a": "A", "b": "B", "effect_sizes": True, "f_test": False}),
                          ("one_way", LOGN, {"test": "anova", "effect_sizes": True}), ("two_way_anova", t, {"effect_sizes": True})]:
        ns = {}
        exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", tb), ns); exec(nbcode.GENERATORS[kind]("t1", tb, opt), ns)


# ------------------------------------------------------------------------------ categorical variables in Multiple-variables tables
def _cat_table():
    rng = np.random.default_rng(21)
    n = 45
    grp = np.array(["ctrl", "low", "high"] * 15)
    age = rng.normal(50, 10, n).round(1)
    y = 3 + 0.1 * age + np.where(grp == "low", 1.5, np.where(grp == "high", 3.0, 0)) + rng.normal(0, 1, n)
    t = np.round(rng.exponential(8 * np.exp(-0.5 * (grp == "high")), n), 1) + 0.1
    ev = (rng.random(n) < 0.8).astype(int)
    cols = ["y", "age", "grp", "time", "event"]
    rows = [[[repr(float(a))], [repr(float(b))], [c], [repr(float(d))], [str(int(e))]] for a, b, c, d, e in zip(y, age, grp, t, ev)]
    return {"type": "multiple", "groups": cols, "values": rows}


def test_categorical_predictors_match_r():
    from statbench.correlation import multiple_regression
    t = _cat_table()
    r = multiple_regression(t, {"y": "y", "x": ["age", "grp"]})
    est = {row[0]: row[1:] for row in r["sections"][0]["rows"]}
    # R: lm(y ~ age + grp) with grp levels in the order they appear (ctrl, low, high)
    assert est["β: grp[low]"][0] == pytest.approx(1.38858743, rel=1e-7)
    assert est["β: grp[high]"][0] == pytest.approx(2.76871198, rel=1e-7)
    assert est["β: grp[high]"][1] == pytest.approx(0.28336308, rel=1e-7)
    assert any("ctrl" in n for n in r["notes"])
    c = cox_regression(t, {"time": "time", "event": "event", "x": ["age", "grp"]})
    b = {row[0]: row[1:] for row in c["sections"][0]["rows"]}
    # R: coxph(Surv(time, event) ~ age + grp, ties = "efron")
    assert [b["age"][0], b["grp[low]"][0], b["grp[high]"][0]] == pytest.approx([0.005279186, 1.023974457, 1.086638061], rel=1e-6)
    assert b["grp[high]"][1] == pytest.approx(0.45662364, rel=1e-6)
    for kind, opt in [("multiple_regression", {"y": "y", "x": ["age", "grp"]}), ("cox_regression", {"time": "time", "event": "event", "x": ["age", "grp"]})]:
        ns = {}
        exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS[kind]("t1", t, opt), ns)
        params = np.asarray(ns["fit"].params)
        assert params[-1] == pytest.approx(2.76871198 if kind == "multiple_regression" else 1.086638061, rel=1e-6)


def test_row_statistics():
    from scipy import stats
    from statbench.xymore import row_means
    t = {"type": "grouped", "groups": ["A", "B"], "rowLabels": ["r1", "r2"], "nrep": 3, "values": [[[1.2, 2.5, 3.1], [4.0, 5.5, 6.1]], [[2.2, 2.0, 2.9], [9.0, 7.5, 8.1]]]}
    v = np.array([1.2, 2.5, 3.1])
    assert row_means(t, {"calc": "ci"})["sections"][0]["rows"][0][2:4] == pytest.approx(list(stats.t.interval(.95, 2, loc=v.mean(), scale=stats.sem(v))), rel=1e-12)
    assert row_means(t, {"calc": "median_q"})["sections"][0]["rows"][0][1:4] == pytest.approx(list(np.percentile(v, [50, 25, 75], method="weibull")), rel=1e-12)
    g = row_means(t, {"calc": "geo_ci", "conf": 90})["sections"][0]["rows"][0]
    lv = np.log10(v)
    assert g[1:4] == pytest.approx([10 ** lv.mean(), *(10 ** np.array(stats.t.interval(.90, 2, loc=lv.mean(), scale=stats.sem(lv))))], rel=1e-12)
    for calc in ("ci", "median_q", "geo_sd", "geo_ci"):
        ns = {}
        exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns)
        eval(nbcode.GENERATORS["row_means"]("t1", t, {"calc": calc}), ns)


def test_correlation_complete_rows():
    from scipy import stats
    from statbench.correlation import correlation
    vals = [[[1.0], [2.0], [3.1]], [[2.0], [2.9], [4.2]], [[3.0], [4.1], []], [[4.0], [5.2], [6.8]], [[5.0], [5.8], [7.1]], [[6.0], [], [8.0]]]
    t = {"type": "multiple", "groups": ["a", "b", "c"], "values": vals}
    r = correlation(t, {"pairs": "matrix", "complete_rows": True})
    rows = [[1, 2, 3.1], [2, 2.9, 4.2], [4, 5.2, 6.8], [5, 5.8, 7.1]]
    ref = stats.pearsonr([x[0] for x in rows], [x[1] for x in rows]).statistic
    assert any(pytest.approx(ref, rel=1e-12) == v for s in r["sections"] for row in s["rows"] for v in row if isinstance(v, float))
    assert any("4 行" in n for n in r["notes"])


def test_mlr_interpolation():
    import pandas as pd
    import statsmodels.formula.api as smf
    from statbench.correlation import multiple_regression
    t = _cat_table()
    t["values"].append([[""], ["55.0"], ["low"], [""], [""]])
    r = multiple_regression(t, {"y": "y", "x": ["age", "grp"]})
    row = next(s for s in r["sections"] if s.get("tab") == "内挿")["rows"][0]
    d = pd.DataFrame([[float(v[0][0]), float(v[1][0]), v[2][0]] for v in t["values"][:-1]], columns=["y", "age", "grp"])
    d["grp"] = pd.Categorical(d["grp"], categories=["ctrl", "low", "high"])
    ref = smf.ols("y ~ age + grp", d).fit().get_prediction(pd.DataFrame({"age": [55.0], "grp": pd.Categorical(["low"], categories=["ctrl", "low", "high"])})).summary_frame()
    assert row[3:6] == pytest.approx([ref["mean"][0], ref["mean_ci_lower"][0], ref["mean_ci_upper"][0]], rel=1e-10)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["multiple_regression"]("t1", t, {"y": "y", "x": ["age", "grp"]}), ns)


def test_poisson_regression_matches_r():
    from statbench.multivar import poisson_regression
    rng = np.random.default_rng(4)
    n = 40
    x = rng.normal(0, 1, n).round(2)
    g = np.array(["a", "b"] * 20)
    yv = rng.poisson(np.exp(0.5 + 0.4 * x + 0.6 * (g == "b")))
    t = {"type": "multiple", "groups": ["y", "x", "g"], "values": [[[str(a)], [str(b)], [c]] for a, b, c in zip(yv, x, g)]}
    r = poisson_regression(t, {"y": "y", "x": ["x", "g"]})
    # R: glm(y ~ x + g, poisson)
    assert [row[1] for row in r["sections"][0]["rows"]] == pytest.approx([0.6625475, 0.4389680, 0.5074029], rel=1e-6)
    assert [row[2] for row in r["sections"][0]["rows"]] == pytest.approx([0.16309438, 0.09295597, 0.20252072], rel=1e-5)
    assert r["sections"][2]["rows"][2][1] == pytest.approx(36.54256, rel=1e-6)
    with pytest.raises(TableError):
        poisson_regression({**t, "values": t["values"][:-1] + [[["1.5"], ["0.1"], ["a"]]]}, {"y": "y", "x": ["x", "g"]})
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["poisson_regression"]("t1", t, {"y": "y", "x": ["x", "g"]}), ns)
    assert list(ns["fit"].params) == pytest.approx([0.6625475, 0.4389680, 0.5074029], rel=1e-6)


def test_fisher_rxc_with_r():
    from statbench import rbridge
    from statbench.contingency import contingency
    if not rbridge.capabilities()["base"]:
        pytest.skip("R is not installed")
    t = {"type": "contingency", "groups": ["x", "y", "z"], "rowLabels": ["a", "b"], "values": [[["3"], ["1"], ["4"]], [["1"], ["5"], ["2"]]]}
    r = contingency(t, {"test": "fisher"})
    p = next(row[1] for s in r["sections"] for row in s["rows"] if row[0] in ("P 値", "P value"))
    assert p == pytest.approx(0.2307692, rel=1e-6)  # R: fisher.test(matrix(c(3, 1, 1, 5, 4, 2), 2))
    # hand-computable: [[3, 0], [0, 3]] two-sided P = 0.1 (2/20 tables as extreme)
    t2 = {"type": "contingency", "groups": ["x", "y"], "rowLabels": ["a", "b"], "values": [[["3"], ["0"]], [["0"], ["3"]]]}
    p2 = next(row[1] for s in contingency(t2, {"test": "fisher"})["sections"] for row in s["rows"] if row[0] in ("P 値", "P value"))
    assert p2 == pytest.approx(0.1, rel=1e-12)


def test_fisher_rxc_notebook():
    from statbench import rbridge
    if not rbridge.capabilities()["base"]:
        pytest.skip("R is not installed")
    t = {"type": "contingency", "groups": ["x", "y", "z"], "rowLabels": ["a", "b"], "values": [[["3"], ["1"], ["4"]], [["1"], ["5"], ["2"]]]}
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["contingency"]("t1", t, {"test": "fisher"}), ns)
    assert ns["p_value"] == pytest.approx(0.2307692, rel=1e-6)


# ------------------------------------------------------------------------------ Kenward-Roger degrees of freedom
def test_mixed_model_kenward_roger():
    import copy
    from statbench import rbridge
    from statbench.repeated import rm_one_way
    if not rbridge.capabilities()["kr"]:
        pytest.skip("R with lmerTest and pbkrtest is not installed")
    t = copy.deepcopy(LOGN)
    t["values"][1][2] = []
    # R: anova(lmer(value ~ cond + (1 | subject)), type = 3, ddf = ...)
    for ddf, p, f in [("satterthwaite", 0.0004779, "F (2, 7.398) = 25.53"), ("kr", 0.0005665, "F (2, 7.183) = 25.2")]:
        row = rm_one_way(t, {"test": "rm_anova", "missing": "mixed", "ddf": ddf})["sections"][0]["rows"][0]
        assert row[1] == pytest.approx(p, rel=2e-4) and row[4] == f
    r = rm_one_way(t, {"test": "rm_anova", "missing": "mixed", "ddf": "kr"})
    assert any("Kenward-Roger" in n for n in r["notes"]) and "Kenward-Roger" in r["methods"][0]


# ------------------------------------------------------------------------------ clustering
def test_hierarchical_clustering_matches_r():
    from statbench import plots
    from statbench.multivar import hierarchical_clustering
    # R: hclust(dist(scale(d)), method) heights of the last three merges (centroid/median: sqrt of the heights on squared distances)
    R_TOP3 = {"complete": [4.74684, 4.883378, 6.629638], "single": [1.767086, 1.939879, 2.139338], "group_average": [3.112153, 3.670012, 4.219066],
              "simple_average": [3.080165, 3.871792, 4.277446], "ward": [5.71717, 7.179247, 10.51621], "centroid": [2.545245, 3.249378, 3.85273],
              "median": [2.889597, 3.405132, 3.148896]}
    R_COPH = {"complete": 0.605529, "single": 0.65458, "group_average": 0.744436, "simple_average": 0.606525, "ward": 0.622672}
    t = _pca_table()
    for m, top in R_TOP3.items():
        r = hierarchical_clustering(t, {"linkage": m})
        assert [row[3] for row in r["sections"][1]["rows"][-3:]] == pytest.approx(top, abs=2e-6)
        if m in R_COPH:
            assert r["sections"][0]["rows"][-1][1] == pytest.approx(R_COPH[m], abs=2e-6)
    r = hierarchical_clustering(t, {"k_rows": 3, "cluster": "both"})
    assert sorted({row[1] for row in next(s for s in r["sections"] if s["title"].startswith("クラスタ"))["rows"]}) == [1, 2, 3]
    for g in r["graphs"]:
        assert plots.render(g["table"], g["spec"], "svg").startswith(b"<?xml")
    with pytest.raises(TableError):
        hierarchical_clustering(t, {"linkage": "ward", "distance": "manhattan"})
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["hierarchical_clustering"]("t1", t, {"linkage": "ward"}), ns)
    assert list(ns["Z_rows"][-3:, 2]) == pytest.approx(R_TOP3["ward"], abs=2e-6)


def test_kmeans_clustering():
    from statbench.multivar import kmeans_clustering
    t = _pca_table()
    opt = {"k_min": 1, "k_max": 4, "k_show": 2, "seed": 7}
    r = kmeans_clustering(t, opt)
    wcss = [row[1] for row in r["sections"][1]["rows"]]
    assert wcss[0] == pytest.approx(29 * 5, rel=1e-12)  # k = 1: total sum of squares of standardized data = (n - 1) p
    assert all(a >= b for a, b in zip(wcss, wcss[1:]))
    again = kmeans_clustering(t, opt)  # the same seed gives the same result (up to the last floating-point digit)
    assert [row[1] for row in again["sections"][1]["rows"]] == pytest.approx(wcss, rel=1e-12)
    assert again["sections"][2]["rows"] == r["sections"][2]["rows"]
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["kmeans_clustering"]("t1", t, opt), ns)
    assert list(ns["fits"]["WCSS"]) == pytest.approx(wcss, rel=1e-10)


# ------------------------------------------------------------------------------ multifactor ANOVA
def _mf_table():
    rng = np.random.default_rng(8)
    rows = []
    for a in ["a1", "a2"]:
        for b in ["b1", "b2", "b3"]:
            for c in ["c1", "c2"]:
                for _ in range(rng.integers(2, 5)):
                    yv = 10 + (a == "a2") * 2 + (b == "b3") * 1.5 + (a == "a2") * (c == "c2") * 1 + rng.normal()
                    rows.append([[repr(float(yv))], [a], [b], [c]])
    return {"type": "multiple", "groups": ["y", "A", "B", "C"], "values": rows}


def test_multifactor_anova_matches_r():
    from statbench.multivar import multifactor_anova
    t = _mf_table()
    r = multifactor_anova(t, {"y": "y", "factors": ["A", "B", "C"], "interactions": 3, "effect_sizes": True})
    # R: options(contrasts = c("contr.sum", "contr.poly")); drop1(lm(y ~ A * B * C), . ~ ., test = "F")
    R = [("A", 38.502, 1.973e-06), ("B", 14.015, 0.004378), ("C", 4.811, 0.040923), ("A × B", 6.729, 0.055568),
         ("A × C", 5.362, 0.031651), ("B × C", 3.024, 0.251871), ("A × B × C", 3.295, 0.224119)]
    rows = r["sections"][0]["rows"]
    for (nm_, ss, p), row in zip(R, rows):
        assert row[0] == nm_ and row[1] == pytest.approx(ss, abs=6e-4) and row[5] == pytest.approx(p, rel=1e-3)
    assert rows[-1][1] == pytest.approx(27.026, abs=6e-4)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns)
    exec(nbcode.GENERATORS["multifactor_anova"]("t1", t, {"y": "y", "factors": ["A", "B", "C"], "interactions": 3}), ns)
    assert list(ns["anova"]["PR(>F)"].dropna())[1:] == pytest.approx([row[5] for row in rows[:-1]], rel=1e-10)


def test_nested_drop_zero_variance():
    from scipy import stats
    from statbench.nested import nested
    # synthetic data without a subject effect: the subject variance is estimated as 0
    vals = [[[9.99, 11.05, 10.74], [12.72, 13.62, 10.79]], [[9.37, 8.68, 9.89], [13.0, 11.98, 12.5]], [[8.09, 10.15, 9.09], [13.78, 12.89, 12.95]], [[9.94, 10.61, 10.66], [11.66, 11.5, 11.89]]]
    t = {"type": "nested", "groups": ["A", "B"], "nrep": 3, "values": vals}
    keep = nested(t, {})
    drop = nested(t, {"drop_zero": True})
    a = [row[0][k] for row in vals for k in range(3)]
    b = [row[1][k] for row in vals for k in range(3)]
    assert any("落として" in n for n in drop["notes"])
    p_drop = drop["sections"][0]["rows"][0][1]
    assert p_drop == pytest.approx(stats.ttest_ind(a, b).pvalue, rel=1e-6)  # the ordinary t test of all values
    assert keep["sections"][0]["rows"][0][1] != pytest.approx(p_drop)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["nested"]("t1", t, {"drop_zero": True}), ns)
    assert ns["p_value"] == pytest.approx(p_drop, rel=1e-6)


def test_correlation_matrix_heat_map():
    from statbench import plots
    from statbench.correlation import correlation
    r = correlation(_pca_table(), {"pairs": "matrix"})
    g = r["graph"]
    assert g["table"]["type"] == "heatmap" and g["table"]["matrix"][0][0] == 1.0
    assert g["table"]["matrix"][0][1] == pytest.approx(r["sections"][0]["rows"][0][2])
    assert plots.render(g["table"], g["spec"], "svg").startswith(b"<?xml")
    assert "graph" not in correlation(_pca_table(), {"pairs": "control"})


def test_cox_estimated_survival_curves_match_r():
    from statbench import plots
    t = _cat_table()
    r = cox_regression(t, {"time": "time", "event": "event", "x": ["age", "grp"], "curve_var": "grp", "ties": "breslow"})
    # R: survfit(coxph(..., ties = "breslow"), newdata = data.frame(age = 0, grp = c("ctrl", "low", "high")))
    R = {"grp = ctrl": [0.9141431, 0.8451458, 0.7114043], "grp = low": [0.7788098, 0.6259182, 0.3874098], "grp = high": [0.7674386, 0.6088992, 0.3663870]}
    for c in r["graph"]["table"]["curves"]:
        tt, ss = np.array(c["t"]), np.array(c["s"])
        assert [ss[np.searchsorted(tt, x, side="right") - 1] for x in (2, 5, 10)] == pytest.approx(R[c["name"]], rel=1e-6)
    assert plots.render(r["graph"]["table"], r["graph"]["spec"], "svg").startswith(b"<?xml")


def test_reference_level_rules():
    import pandas as pd
    import statsmodels.formula.api as smf
    from statbench.correlation import multiple_regression
    t = _cat_table()
    t["values"] = [v for v in t["values"] if not (v[2][0] == "ctrl" and float(v[1][0]) > 55)]  # make "ctrl" the least frequent level
    for rule, ref in [("first", "ctrl"), ("last", "high"), ("least", "ctrl")]:
        r = multiple_regression(t, {"y": "y", "x": ["age", "grp"], "ref_rule": rule})
        names = [row[0] for row in r["sections"][0]["rows"]]
        assert f"β: grp[{ref}]" not in names
        d = pd.DataFrame([[float(v[0][0]), float(v[1][0]), v[2][0]] for v in t["values"]], columns=["y", "age", "grp"])
        f = smf.ols(f"y ~ age + C(grp, Treatment(reference={ref!r}))", d).fit()
        est = {row[0]: row[1] for row in r["sections"][0]["rows"]}
        lv = next(n for n in ["low", "high", "ctrl"] if n != ref)
        assert est[f"β: grp[{lv}]"] == pytest.approx(f.params[f"C(grp, Treatment(reference={ref!r}))[T.{lv}]"], rel=1e-9)
        ns = {}
        exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["multiple_regression"]("t1", t, {"y": "y", "x": ["age", "grp"], "ref_rule": rule}), ns)
        assert ns["fit"].params[f"grp[{lv}]"] == pytest.approx(est[f"β: grp[{lv}]"], rel=1e-9)


def test_graphs_of_multiple_variables_tables():
    from statbench import plots
    t = _cat_table()
    tab, spec = plots.mv_graph(t, {"mvX": "grp", "mvY": "y", "style": "violin"})
    assert tab["type"] == "column" and tab["groups"] == ["ctrl", "low", "high"] and spec["yLabel"] == "y"
    tab2, _ = plots.mv_graph(t, {"mvX": "age", "mvY": "y", "mvColor": "grp", "mvSize": "time"})
    assert tab2["type"] == "bubble" and len(tab2["x"]) == 45 and tab2["colorIsCat"]
    for spec in ({"style": "box"}, {"mvX": "age", "mvY": "y", "mvColor": "time"}, {"mvX": "age", "mvY": "y"}):
        assert plots.render(t, spec, "svg").startswith(b"<?xml")
    with pytest.raises(TableError):
        plots.mv_graph({"type": "multiple", "groups": ["g"], "values": [[["a"]], [["b"]]]}, {})


# ------------------------------------------------------------------------------ analyses from Multiple-variables tables
def test_analyses_from_variables():
    from scipy import stats
    from statbench.multivar import nonlinear_mv, survival_mv, two_group_mv
    t = _cat_table()
    t2 = {**t, "values": [v for v in t["values"] if v[2][0] != "high"]}
    y = {g: [float(v[0][0]) for v in t2["values"] if v[2][0] == g] for g in ("ctrl", "low")}
    r = two_group_mv(t2, {"y": "y", "group": "grp", "test": "welch_t"})
    assert r["sections"][1]["rows"][0][1] == pytest.approx(stats.ttest_ind(y["ctrl"], y["low"], equal_var=False).pvalue, rel=1e-12)
    # paired by a subject variable
    pt = {"type": "multiple", "groups": ["v", "when", "id"], "values": [[[str(v)], [w], [str(i)]] for i, (a, b) in enumerate([(5.1, 6.0), (4.8, 5.9), (6.2, 6.4), (5.5, 6.9)]) for v, w in ((a, "pre"), (b, "post"))]}
    rp = two_group_mv(pt, {"y": "v", "group": "when", "subject": "id", "test": "paired_t"})
    assert rp["sections"][1]["rows"][0][1] == pytest.approx(stats.ttest_rel([5.1, 4.8, 6.2, 5.5], [6.0, 5.9, 6.4, 6.9]).pvalue, rel=1e-12)
    with pytest.raises(TableError):
        two_group_mv(t, {"y": "y", "group": "grp", "test": "unpaired_t"})  # three levels
    s = survival_mv(t, {"time": "time", "event": "event", "group": "grp"})
    assert s["sections"][0]["title"].startswith("Log-rank")
    rng = np.random.default_rng(1)
    xs = np.repeat([0.1, 1, 10, 100, 1000], 2)
    ys = 10 + 90 / (1 + 10 ** (1.0 * (1.5 - np.log10(xs)))) + rng.normal(0, 2, 10)
    nt = {"type": "multiple", "groups": ["dose", "resp"], "values": [[[str(a)], [str(b)]] for a, b in zip(np.log10(xs), ys)]}
    n = nonlinear_mv(nt, {"x_var": "dose", "y": "resp", "model": "logdose4"})
    assert n["sections"]
    for kind, tb, opt in [("two_group_mv", t2, {"y": "y", "group": "grp", "test": "welch_t"}), ("survival_mv", t, {"time": "time", "event": "event", "group": "grp"})]:
        ns = {}
        exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", tb), ns); exec(nbcode.GENERATORS[kind]("t1", tb, opt), ns)


# ------------------------------------------------------------------------------ compact letter display
def test_compact_letter_display():
    import json
    from statbench import plots, rbridge
    from statbench.server import AnalyzeReq, analyze
    if not rbridge.capabilities().get("cld"):
        pytest.skip("R multcompView is not installed")
    r = analyze(AnalyzeReq(table=LOGN, kind="one_way", options={"test": "anova", "compare": "all", "method": "tukey"}))
    r = r if isinstance(r, dict) else json.loads(r.body)
    # Tukey: A vs C not significant, B differs from both -> B (largest mean) = A, A and C share B
    assert r["letters"] == {"B": "A", "A": "B", "C": "B"}
    svg = plots.render(LOGN, {"letters": r["letters"], "comparisons": r["comparisons"]}, "svg").decode()
    assert ">A<" in svg or "A</text>" in svg or "A\n" in svg
    r2 = analyze(AnalyzeReq(table=LOGN, kind="one_way", options={"test": "anova", "compare": "control", "method": "dunnett"}))
    r2 = r2 if isinstance(r2, dict) else json.loads(r2.body)
    assert "letters" not in r2  # only when every pair is compared


def test_multiple_t_lognormal():
    from scipy import stats
    from statbench.rowwise import multiple_t
    t = {"type": "grouped", "groups": ["A", "B"], "rowLabels": ["r1", "r2"], "nrep": 3, "values": [[[1.2, 2.5, 3.1], [4.0, 5.5, 6.1]], [[2.2, 2.0, 2.9], [9.0, 7.5, 8.1]]]}
    r = multiple_t(t, {"transform": "log", "variance": "welch", "decision": "none", "level": 0.05})
    row = r["sections"][0]["rows"][0]
    a, b = np.log10([1.2, 2.5, 3.1]), np.log10([4.0, 5.5, 6.1])
    assert row[2] == pytest.approx(stats.ttest_ind(a, b, equal_var=False).pvalue, rel=1e-12)
    assert row[5] == pytest.approx(10 ** (a.mean() - b.mean()), rel=1e-12)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns); exec(nbcode.GENERATORS["multiple_t"]("t1", t, {"transform": "log", "variance": "welch", "decision": "none", "level": 0.05}), ns)
    assert list(ns["res"]["P"])[0] == pytest.approx(row[2], rel=1e-12)
    with pytest.raises(TableError):
        multiple_t(t, {"transform": "log", "test": "paired", "decision": "none", "level": 0.05})


def test_geometric_error_bars():
    from scipy import stats
    from statbench.plots import _summary
    v = np.array([1.2, 2.5, 3.1, 8.0])
    lv = np.log10(v)
    gm, lo, hi = _summary(v, "geo_sd")
    f = 10 ** lv.std(ddof=1)
    assert (gm, lo, hi) == pytest.approx((10 ** lv.mean(), 10 ** lv.mean() / f, 10 ** lv.mean() * f), rel=1e-12)
    gm2, lo2, hi2 = _summary(v, "geo_ci")
    ci = stats.t.interval(0.95, 3, loc=lv.mean(), scale=stats.sem(lv))
    assert (lo2, hi2) == pytest.approx((10 ** ci[0], 10 ** ci[1]), rel=1e-12)


def test_nonlinear_residual_graphs():
    from statbench import plots
    from statbench.xy import nonlinear
    rng = np.random.default_rng(1)
    xs = np.repeat([-1, 0, 1, 2, 3], 2).astype(float)
    ys = 10 + 90 / (1 + 10 ** (1.0 * (1.5 - xs))) + rng.normal(0, 2, 10)
    t = {"type": "xy", "groups": ["A"], "nrep": 1, "xTitle": "log dose", "rowLabels": [repr(float(v)) for v in xs], "values": [[[repr(float(v))]] for v in ys]}
    r = nonlinear(t, {"model": "logdose4"})
    keys = [g["key"] for g in r["graphs"]]
    assert keys == ["resid_x", "resid_pred", "homosced", "qq", "actual_pred"]
    g = {x["key"]: x for x in r["graphs"]}
    resid = [float(row[0][0]) for row in g["resid_x"]["table"]["values"]]
    actual = [float(row[0][0]) for row in g["actual_pred"]["table"]["values"]]
    pred = [float(v) for v in g["actual_pred"]["table"]["rowLabels"]]
    assert np.allclose(np.array(actual) - np.array(pred), resid)
    for x in r["graphs"]:
        assert plots.render(x["table"], x["spec"], "svg").startswith(b"<?xml")


def test_principal_component_regression():
    import statsmodels.api as sm
    t = _pca_table()
    rng = np.random.default_rng(9)
    raw = np.array([[float(c[0]) for c in row] for row in t["values"]])
    yv = raw @ np.array([1.0, -0.5, 0.3, 0.2, 0.0]) + rng.normal(0, 0.3, len(raw))
    t2 = {"type": "multiple", "groups": t["groups"] + ["Y"], "values": [row + [[repr(float(v))]] for row, v in zip(t["values"], yv)]}
    for scaling in ("standardize", "center"):
        r = pca(t2, {"vars": list("ABCDE"), "select": "all", "pcr_y": "Y", "scaling": scaling})
        orig = next(s for s in r["sections"] if s["title"].startswith("元の変数"))["rows"]
        ols = sm.OLS(yv, sm.add_constant(raw)).fit()  # with every PC, PCR equals ordinary least squares on the variables
        assert [row[1] for row in orig] == pytest.approx(list(ols.params), rel=1e-8)
    with pytest.raises(TableError):
        pca(t2, {"vars": list("ABCDE"), "pcr_y": "A"})


def test_pcr_notebook():
    t = _pca_table()
    raw = np.array([[float(c[0]) for c in row] for row in t["values"]])
    t2 = {"type": "multiple", "groups": t["groups"] + ["Y"], "values": [row + [[repr(float(v))]] for row, v in zip(t["values"], raw[:, 0] * 2 + raw[:, 2])]}
    opt = {"vars": list("ABCDE"), "select": "kaiser", "pcr_y": "Y"}
    app = pca(t2, opt)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t2), ns); exec(nbcode.GENERATORS["pca"]("t1", t2, opt), ns)
    pc_rows = next(s for s in app["sections"] if s["title"].startswith("主成分回帰"))["rows"]
    assert list(ns["pcr"].params) == pytest.approx([row[1] for row in pc_rows], rel=1e-9)


def test_convex_hulls_draw():
    from statbench import plots
    svg = plots.render(_cat_table(), {"mvX": "age", "mvY": "y", "mvColor": "grp", "hulls": True}, "svg")
    assert svg.startswith(b"<?xml") and svg.count(b"<path") > plots.render(_cat_table(), {"mvX": "age", "mvY": "y", "mvColor": "grp"}, "svg").count(b"<path")


def test_regression_variable_transforms():
    import pandas as pd
    import statsmodels.formula.api as smf
    from statbench.correlation import logistic_regression, multiple_regression
    t = _cat_table()
    r = multiple_regression(t, {"y": "y", "x": ["age", "grp"], "transforms": {"age": "log10", "y": "ln"}})
    est = {row[0]: row[1] for row in r["sections"][0]["rows"]}
    d = pd.DataFrame([[float(v[0][0]), float(v[1][0]), v[2][0]] for v in t["values"]], columns=["y", "age", "grp"])
    d["grp"] = pd.Categorical(d["grp"], categories=["ctrl", "low", "high"])
    f = smf.ols("np.log(y) ~ np.log10(age) + grp", d).fit()
    assert est["β: log10(age)"] == pytest.approx(f.params["np.log10(age)"], rel=1e-9)
    ns = {}
    exec(nbcode.PRELUDE, ns); exec(nbcode.data_cell("t1", t), ns)
    exec(nbcode.GENERATORS["multiple_regression"]("t1", t, {"y": "y", "x": ["age", "grp"], "transforms": {"age": "log10", "y": "ln"}}), ns)
    assert ns["fit"].params["log10(age)"] == pytest.approx(f.params["np.log10(age)"], rel=1e-9)
    lg = logistic_regression(t, {"y": "event", "x": ["age"]})
    orr = next(s for s in lg["sections"] if s["title"] == "オッズ比")
    assert orr["columns"][3] == "P 値"


KR_MISS = [[10.09, 15.01, 10.27], [9.97, 14.63, None], [9.34, 10.78, 10.13], [8.37, 8.31, 7.64], [None, 9.7, 6.87], [6.67, None, 8.43]]
KR_FLAT = [[10.31, 12.63, 5.97], [8.92, 12.9, 11.23], [6.94, None, 9.04], [8.38, 15.12, 9.38], [9.93, 14.77, 9.83], [9.78, 13.22, 11.13]]


def test_kenward_roger_matches_pbkrtest_directly():
    """Checked against pbkrtest 0.5.5 itself (not through lmerTest): KRmodcomp(full, reduced) for the F test,
    KRmodcomp(m, L) per contrast for the P values, and estimate +/- qt(.975, ddf) * sqrt(L vcovAdj(m) L') for the CI.
    Missing / unbalanced data, and data whose subject variance is estimated as 0 (singular fit)."""
    from statbench import rbridge
    from statbench.repeated import rm_one_way
    if not rbridge.capabilities()["kr"]:
        pytest.skip("R with lmerTest and pbkrtest is not installed")
    ref = {"miss": (KR_MISS, 6.500940158, 7.358852028, 0.02364585693, [0.01154432203, 0.6362375197, 0.02353072131]),
           "flat": (KR_FLAT, 15.41450057, 9.471359125, 0.001051349491, [0.0005160845159, 0.665196003, 0.0009525095779])}
    for name, (rows, f, ddf, p, pc) in ref.items():
        t = {"type": "column", "groups": ["A", "B", "C"], "nrep": 1, "values": [[[v] if v is not None else [] for v in r] for r in rows]}
        r = rm_one_way(t, {"test": "rm_anova", "missing": "mixed", "ddf": "kr", "compare": "all", "method": "lsd"})
        row = r["sections"][0]["rows"][0]
        assert row[1] == pytest.approx(p, rel=1e-6) and row[4] == f"F (2, {ddf:.4g}) = {f:.4g}", name
        comps = next(s for s in r["sections"] if s["title"].startswith("多重比較"))["rows"]
        assert [c[-1] for c in comps] == pytest.approx(pc, rel=1e-6), name
        if name == "miss":
            assert comps[0][2:4] == pytest.approx([-4.947358682, -0.8695179474], rel=1e-8)
        else:
            assert any("0 と推定" in n for n in r["notes"])


def test_saved_mixed_analysis_without_a_method_uses_satterthwaite():
    """Saved analyses that record no ddf keep the former default (Satterthwaite); new ones get Kenward-Roger from the dialog."""
    from statbench import rbridge
    from statbench.repeated import rm_one_way
    if not rbridge.capabilities()["mixed"]:
        pytest.skip("R with lmerTest is not installed")
    t = {"type": "column", "groups": ["A", "B", "C"], "nrep": 1, "values": [[[v] if v is not None else [] for v in r] for r in KR_MISS]}
    old = rm_one_way(t, {"test": "rm_anova", "missing": "mixed"})
    sat = rm_one_way(t, {"test": "rm_anova", "missing": "mixed", "ddf": "satterthwaite"})
    assert old["sections"][0]["rows"][0] == sat["sections"][0]["rows"][0]
    assert "Satterthwaite" in old["methods"][0]


def test_pca_graphs_use_two_components_when_only_one_is_selected():
    from statbench import lang, multivar
    old_lang = lang.current()
    lang.set("en")
    try:
        _pca_two_components(multivar)
    finally:
        lang.set(old_lang)


def _pca_two_components(multivar):
    rng = np.random.default_rng(3)
    base = rng.normal(size=30)
    cols = {"a": base + rng.normal(scale=0.2, size=30), "b": base + rng.normal(scale=0.2, size=30), "c": base + rng.normal(scale=0.2, size=30)}
    t = {"type": "multiple", "groups": list(cols), "nrep": 1, "values": [[[repr(float(cols[k][i]))] for k in cols] for i in range(30)]}
    res = multivar.pca(t, {"select": "first", "k": 1})
    g = {x["key"]: x for x in res["graphs"]}
    assert g["scores"]["spec"]["xLabel"] == "PC1" and g["scores"]["spec"]["yLabel"] == "PC2"
    assert g["loadings"]["spec"]["yLabel"] == "PC2" and g["biplot"]["spec"]["yLabel"] == "PC2"
    xs = [float(v) for v in g["scores"]["table"]["rowLabels"]]
    ys = [float(r[0][0]) for r in g["scores"]["table"]["values"]]
    assert not np.allclose(xs, ys)
    assert any("Only one component was selected" in n for n in res["notes"])
    # the tables still show the selected component only
    assert next(s for s in res["sections"] if s["title"] == "Loadings")["columns"] == ["Variable", "PC1"]
    # components chosen for the graphs: any two, whatever was selected
    res3 = multivar.pca(t, {"select": "first", "k": 1, "graph_x": "3", "graph_y": 1})
    g3 = {x["key"]: x for x in res3["graphs"]}
    assert g3["scores"]["spec"]["xLabel"] == "PC3" and g3["scores"]["spec"]["yLabel"] == "PC1" and g3["biplot"]["spec"]["xLabel"] == "PC3"
    assert any("as requested" in n and "PC3" in n for n in res3["notes"])
    only_y = {x["key"]: x for x in multivar.pca(t, {"select": "first", "k": 2, "graph_y": 3})["graphs"]}["loadings"]["spec"]
    assert only_y["xLabel"] == "PC1" and only_y["yLabel"] == "PC3"
    with pytest.raises(TableError, match="from 1 to 3"):
        multivar.pca(t, {"graph_x": 4})
    with pytest.raises(TableError, match="two different"):
        multivar.pca(t, {"graph_x": 2, "graph_y": 2})
    # two or more selected: unchanged, no note
    res2 = multivar.pca(t, {"select": "first", "k": 2})
    assert not any("Only one component" in n for n in res2["notes"])


def test_pca_scores_coloured_by_a_group_variable():
    """The colouring variable splits the score points into data sets; the PCA itself does not change."""
    from statbench import lang, multivar
    rng = np.random.default_rng(11)
    rows = []
    for i in range(12):
        g = ["ctl", "trt", "ko"][i % 3] if i != 5 else ""
        rows.append([[repr(float(v))] for v in rng.normal(size=3) + i % 3] + [[g]] + [[str(1000001 + i)]])
    t = {"type": "multiple", "groups": ["a", "b", "c", "grp", "id"], "nrep": 1, "values": rows}
    old_lang = lang.current()
    lang.set("en")
    try:
        plain = multivar.pca(t, {"vars": ["a", "b", "c"], "seed": 1})
        col = multivar.pca(t, {"seed": 1, "color_by": "grp", "vars": ["a", "b", "c", "grp"]})
        assert col["sections"] == plain["sections"]  # same numbers; the variable is left out of the PCA
        g = {x["key"]: x for x in col["graphs"]}
        tab = g["scores"]["table"]
        assert tab["groups"] == ["ctl", "trt", "ko", "(blank)"] and g["scores"]["spec"]["legend"] and g["biplot"]["spec"]["legend"]
        assert g["biplot"]["table"] == tab and g["loadings"]["table"]["groups"] == ["Loadings"]
        p_tab = {x["key"]: x for x in plain["graphs"]}["scores"]["table"]
        assert p_tab["groups"] == ["Scores"] and tab["rowLabels"] == p_tab["rowLabels"]
        for r, cells in enumerate(tab["values"]):  # every point once, in the data set of its group
            want = 3 if r == 5 else r % 3
            assert [i for i, c in enumerate(cells) if c] == [want] and cells[want] == p_tab["values"][r][0]
        assert any('coloured by "grp"' in n and "1 rows" in n for n in col["notes"])
        with pytest.raises(Exception, match="12 different values"):
            multivar.MAX_COLOR_GROUPS, keep = 10, multivar.MAX_COLOR_GROUPS
            try:
                multivar.pca(t, {"vars": ["a", "b", "c"], "seed": 1, "color_by": "id"})
            finally:
                multivar.MAX_COLOR_GROUPS = keep
        with pytest.raises(Exception, match="not in the table"):
            multivar.pca(t, {"vars": ["a", "b", "c"], "seed": 1, "color_by": "nope"})
    finally:
        lang.set(old_lang)


def test_pca_ellipses():
    """Data ellipse = R car::dataEllipse / ggplot2 stat_ellipse(type="norm"); ellipse of the mean = Hotelling's T2."""
    import pingouin as pg
    from statbench import lang, multivar
    rng = np.random.default_rng(5)
    xy = rng.multivariate_normal([1, 2], [[2, 0.8], [0.8, 1]], size=14)
    centre, inv = xy.mean(axis=0), np.linalg.inv(np.cov(xy.T))
    data = multivar.ellipse_points(xy, "data", 0.9)
    q = data - centre
    # R 4.x: car::dataEllipse(x, y, levels = 0.9, draw = FALSE) and ggplot2 stat_ellipse(type = "norm", level = 0.9): squared radius 5.526334713939
    assert np.allclose(np.einsum("ij,jk,ik->i", q, inv, q), 5.526334713939, rtol=1e-10) and np.allclose(data[0], data[-1])
    mean = multivar.ellipse_points(xy, "mean", 0.9)
    for k in (0, 37, 111):  # a point on the outline, taken as the null mean, has P = 1 - level
        assert float(pg.multivariate_ttest(xy, Y=mean[k])["pval"].iloc[0]) == pytest.approx(0.1, abs=1e-9)
    assert multivar.ellipse_points(xy[:2], "data", 0.95) is None
    assert multivar.ellipse_points(np.column_stack([np.arange(5.0), 2 * np.arange(5.0)]), "data", 0.95) is None

    rows = []
    for i in range(14):
        g = "a" if i < 6 else "b" if i < 12 else "c"  # group c has 2 points: no ellipse
        rows.append([[repr(float(v))] for v in rng.normal(size=3) + (i < 6)] + [[g]])
    t = {"type": "multiple", "groups": ["x", "y", "z", "grp"], "nrep": 1, "values": rows}
    old_lang = lang.current()
    lang.set("en")
    try:
        base = multivar.pca(t, {"seed": 1, "color_by": "grp", "graph_x": 1, "graph_y": 3})
        for kind, word in (("data", "data ellipse"), ("mean", "confidence region of the mean")):
            r = multivar.pca(t, {"seed": 1, "color_by": "grp", "ellipse": kind, "ellipse_level": 90, "graph_x": 1, "graph_y": 3})
            assert r["sections"] == base["sections"]
            g = {x["key"]: x for x in r["graphs"]}
            cur = g["scores"]["spec"]["curves"]
            assert [c["group"] for c in cur] == ["a", "b"] and g["biplot"]["spec"]["curves"] == cur and "curves" not in g["loadings"]["spec"]
            tab = g["scores"]["table"]
            pts = np.array([[float(tab["rowLabels"][k]), float(tab["values"][k][0][0])] for k in range(6)])  # group a
            want = multivar.ellipse_points(pts, kind, 0.9)
            assert np.allclose(np.column_stack([cur[0]["x"], cur[0]["y"]]), want)
            assert any(word in n and "90%" in n for n in r["notes"]) and any("fewer than 3 points" in n and n.endswith(": c") for n in r["notes"])
        one = multivar.pca(t, {"seed": 1, "vars": ["x", "y", "z"], "ellipse": "data"})
        assert [c["group"] for c in {x["key"]: x for x in one["graphs"]}["scores"]["spec"]["curves"]] == ["Scores"]
        assert not {x["key"]: x for x in base["graphs"]}["scores"]["spec"]["curves"]
        with pytest.raises(Exception, match="from 50 to less than 100"):
            multivar.pca(t, {"seed": 1, "ellipse": "data", "ellipse_level": 100})
    finally:
        lang.set(old_lang)


def test_pca_point_labels():
    """Labels of the score points: row number, row title or a variable (left out of the PCA)."""
    from statbench import lang, multivar
    rng = np.random.default_rng(8)
    rows = [[[repr(float(v))] for v in rng.normal(size=3)] + [[f"m{i}" if i != 2 else ""]] for i in range(8)]
    rows[4][0] = [""]  # an incomplete row: left out of the PCA, so it has no point and no label
    t = {"type": "multiple", "groups": ["x", "y", "z", "mouse"], "nrep": 1, "values": rows, "rowLabels": ["s1", "s2", "", "s4", "s5", "s6", "s7", "s8"]}
    old_lang = lang.current()
    lang.set("en")
    try:
        base = multivar.pca(t, {"seed": 1, "vars": ["x", "y", "z"]})
        g0 = {x["key"]: x for x in base["graphs"]}
        tab = g0["scores"]["table"]
        xy = [(float(tab["rowLabels"][k]), float(tab["values"][k][0][0])) for k in range(7)]
        assert g0["scores"]["spec"]["labels"] == [] and g0["biplot"]["spec"]["labels"] == []
        want = {"row": ["1", "2", "3", "4", "6", "7", "8"], "title": ["s1", "s2", "3", "s4", "s6", "s7", "s8"], "var": ["m0", "m1", None, "m3", "m5", "m6", "m7"]}
        for how, texts in want.items():
            r = multivar.pca(t, {"seed": 1, "point_labels": how, "label_var": "mouse", "label_biplot": how == "row"})
            assert r["sections"] == base["sections"]
            g = {x["key"]: x for x in r["graphs"]}
            labs = g["scores"]["spec"]["labels"]
            assert [(p["x"], p["y"], p["text"]) for p in labs] == [(x, y, tx) for (x, y), tx in zip(xy, texts) if tx]
            assert g["biplot"]["spec"]["labels"] == (labs if how == "row" else [])
            assert len(g["loadings"]["spec"]["labels"]) == 3  # the variable names, as before
        with pytest.raises(Exception, match="Choose the variable"):
            multivar.pca(t, {"seed": 1, "point_labels": "var"})
    finally:
        lang.set(old_lang)


def _labelled_pca():
    from statbench import multivar
    rng = np.random.default_rng(2)
    rows = []
    for i in range(18):
        rows.append([[repr(float(v))] for v in rng.normal(size=4) + (i % 3) * np.array([1.5, 0, -1, 0.5])] + [[f"mouse{i + 1}"]])
    t = {"type": "multiple", "groups": ["vA", "vB", "vC", "vD", "id"], "nrep": 1, "values": rows}
    return lambda **o: {g["key"]: g for g in multivar.pca(t, {"seed": 1, "point_labels": "var", "label_var": "id", "label_biplot": True, **o})["graphs"]}


def test_pca_labels_are_moved_apart():
    """adjustText: the moved labels do not overlap each other, and the same graph is drawn the same way twice."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from statbench import plots
    run = _labelled_pca()
    on, off = run(), run(label_repel=False)
    assert on["scores"]["spec"]["labelRepel"] is True and on["biplot"]["spec"]["labelRepel"] is True and off["scores"]["spec"]["labelRepel"] is False
    assert on["scores"]["spec"]["labels"] == off["scores"]["spec"]["labels"]
    a, b = (plots.render(on["scores"]["table"], on["scores"]["spec"], "svg") for _ in range(2))
    strip = lambda svg: __import__("re").sub(rb"(id|href|clip-path)=\"[^\"]*\"|<dc:date>.*?</dc:date>", b"", svg)
    assert strip(a) == strip(b)
    assert strip(a) != strip(plots.render(off["scores"]["table"], off["scores"]["spec"], "svg"))

    fig, ax = plt.subplots(figsize=(4, 3))
    try:
        pts = [{"x": 1 + 0.01 * k, "y": 1 + 0.005 * k, "text": f"label{k}"} for k in range(6)]
        ax.plot([p["x"] for p in pts], [p["y"] for p in pts], "o")
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        plots._repel_labels(ax, pts, 8, [])
        fig.canvas.draw()
        boxes = [t.get_window_extent() for t in ax.texts if t.get_text().startswith("label")]
        assert len(boxes) == 6
        assert not any(boxes[i].overlaps(boxes[j]) for i in range(6) for j in range(i))
    finally:
        plt.close(fig)


def test_biplot_ranges_hold_every_arrow():
    """An arrow that ends outside the axes is not drawn by matplotlib, so the automatic ranges include the arrows."""
    from statbench import plots
    g = _labelled_pca()(point_labels="none")["biplot"]
    xs = [float(v) for v in g["table"]["rowLabels"]]
    ys = [float(c[0]) for row in g["table"]["values"] for c in row if c]
    assert any(a["x"] > max(xs) or a["x"] < min(xs) or a["y"] > max(ys) or a["y"] < min(ys) for a in g["spec"]["arrows"])  # the case that was cut
    svg = plots.render(g["table"], g["spec"], "svg").decode()
    for name in ("vA", "vB", "vC", "vD"):
        assert f">{name}<" in svg or f"<!-- {name} -->" in svg


def test_point_labels_and_arrow_names_have_their_own_sizes():
    """pointLabelSize sets the labels of points, arrowLabelSize the names of arrows; without one, the size is as before (axis-title size, else base - 2)."""
    import re
    from statbench import plots
    g = _labelled_pca()(label_repel=False)["biplot"]

    def sizes(**spec):  # font sizes (px) of a point label, an arrow name and the axis title in the SVG
        svg = plots.render(g["table"], {**g["spec"], **spec}, "svg").decode()
        px = lambda text: float(re.search(r'<text style="[^"]*?font(?:-size)?: ?(?:[a-z ]*?)?([\d.]+)px[^"]*"[^>]*>' + re.escape(text) + "<", svg).group(1))
        return px("mouse3"), px("vA"), px("PC1")

    base = sizes()
    assert base[0] == base[1] and base[0] == pytest.approx(base[2] * 8 / 10)  # base 10: labels 8, axis title 10
    point = sizes(pointLabelSize=14)  # only the labels of points change
    assert point[0] == pytest.approx(base[2] * 1.4) and point[1:] == base[1:]
    arrow = sizes(arrowLabelSize=5)  # only the names of arrows change
    assert arrow[1] == pytest.approx(base[2] * 0.5) and (arrow[0], arrow[2]) == (base[0], base[2])
    two = sizes(pointLabelSize=14, arrowLabelSize=5)
    assert two[0] == pytest.approx(base[2] * 1.4) and two[1] == pytest.approx(base[2] * 0.5)
    old = sizes(labelSize=12)  # as before: both follow the axis-title size when only that is set
    assert old[0] == old[1] == old[2] == pytest.approx(base[2] * 1.2)
    both = sizes(labelSize=12, pointLabelSize=6)  # the arrow names still follow the axis-title size
    assert both[0] == pytest.approx(base[2] * 0.6) and both[1] == both[2] == pytest.approx(base[2] * 1.2)


def test_arrow_colour_can_be_set():
    """arrowColor colours the arrows and their names; without it (or with a text that is no colour) they keep the default colour."""
    from statbench import plots
    g = _labelled_pca()(label_repel=False)["biplot"]
    svg = lambda **spec: plots.render(g["table"], {**g["spec"], **spec}, "svg").decode()
    base, own, bad = svg(), svg(arrowColor="#1f77b4"), svg(arrowColor="no colour")
    assert "#c0392b" in base and "#1f77b4" not in base
    assert "#1f77b4" in own and "#c0392b" not in own
    assert bad == base or ("#c0392b" in bad and "no colour" not in bad)


def test_arrow_thickness_can_be_set():
    """arrowWidth sets the thickness of the arrows; without it they are drawn as before (axis thickness x 1.2)."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Annotation
    from statbench import plots
    g = _labelled_pca()(label_repel=False)["biplot"]

    def widths(**spec):
        seen = []
        orig = Annotation.__init__

        def spy(self, *a, **k):
            if k.get("arrowprops") and k["arrowprops"].get("arrowstyle") == "-|>":
                seen.append((k["arrowprops"]["lw"], k["arrowprops"]["mutation_scale"]))
            orig(self, *a, **k)
        Annotation.__init__ = spy
        try:
            plots.render(g["table"], {**g["spec"], **spec}, "svg")
        finally:
            Annotation.__init__ = orig
            plt.close("all")
        return seen

    base, thick, thin = widths(), widths(arrowWidth=3), widths(arrowWidth=0.5)
    assert len(base) == len(g["spec"]["arrows"]) and len(set(base)) == 1 and base[0][1] == 10
    assert thick[0][0] == 3 and thick[0][1] == pytest.approx(10 * 3 / base[0][0])  # the head grows with the line
    assert thin[0] == (0.5, 10)  # a thinner arrow keeps the usual head
    assert base[0][0] == pytest.approx(0.8 * 1.2) and widths(axisWidth=2)[0] == (pytest.approx(2.4), 10)  # as before: follows the axis thickness
    # arrowHeadSize sets the head by itself, whatever the thickness
    assert widths(arrowHeadSize=20)[0] == (base[0][0], 20)
    assert widths(arrowWidth=3, arrowHeadSize=6)[0] == (3, 6)
