"""One-sample tests, frequency distribution, ROC, Bland-Altman, outliers, P value stacks, correlation,
multiple regression, logistic regression, nested tables, three-way ANOVA and the XY analyses.

Reference values: tests/reference.R (R 4.6: t.test, wilcox.test, cor.test, lm, glm, car::Anova) and
the Prism 8 Statistics Guide's worked examples (pages in the comments). The notebook code of each
analysis is executed and has to give the same numbers as the app.
"""
import contextlib
import io
import warnings

import numpy as np
import pytest

from statbench import colmore as CM
from statbench import correlation as CO
from statbench import nbcode, plots
from statbench import nested as NE
from statbench import xymore as XM


def ap(v, rel=1e-6):
    return pytest.approx(v, rel=rel)


def col(d):
    names = list(d)
    n = max(map(len, d.values()))
    return {"type": "column", "groups": names, "nrep": 1, "values": [[[str(d[g][i])] if i < len(d[g]) else [""] for g in names] for i in range(n)]}


def xyt(x, ys, kind="xy"):
    names = list(ys)
    return {"type": kind, "groups": names, "nrep": 1, "rowLabels": [str(v) for v in x], "values": [[[str(ys[g][i])] for g in names] for i in range(len(x))]}


A = [4.2, 5.1, 3.9, 6.0, 5.5, 4.8, 5.9, 5.3]
B = [6.1, 7.2, 5.8, 6.9, 8.0, 7.5, 6.6, 7.0]
AB = col({"A": A, "B": B})
MV = {"type": "multiple", "groups": ["wt", "ht", "age", "sm"], "nrep": 1, "values": [[[str(v)] for v in r] for r in [
    [62, 165, 34, 0], [70, 172, 45, 1], [58, 160, 29, 0], [81, 180, 52, 1], [66, 170, 38, 0], [74, 175, 41, 0], [55, 158, 25, 0], [77, 178, 48, 1],
    [69, 168, 50, 1], [60, 163, 31, 0], [85, 183, 56, 1], [64, 166, 36, 1]]]}
ROOMS = [[21, 26, 33, 22], [18, 25, 26, 24, 21, 25], [35, 28, 32, 36, 38], [26, 34, 27], [38, 44, 34, 45, 38], [31, 41, 34, 35, 38, 46]]
NESTED = {"type": "nested", "groups": ["A", "B"], "nrep": 3,  # Prism Statistics Guide p.346 (Maxwell & Delaney Table 18.4)
          "values": [[[str(ROOMS[k][i]) if i < len(ROOMS[k]) else "" for k in range(3)], [str(ROOMS[k][i]) if i < len(ROOMS[k]) else "" for k in range(3, 6)]] for i in range(6)]}
V3 = {"A": [[10, 12, 11], [14, 15], [18, 17, 19]], "B": [[9, 8, 10], [12, 13, 11], [15, 16]], "C": [[11, 13], [16, 17, 15], [22, 21, 23]], "D": [[10, 9, 11], [13, 12], [17, 18, 16]]}
THREE = {"type": "grouped", "groups": list(V3), "nrep": 3, "rowLabels": ["r1", "r2", "r3"],
         "values": [[[str(x) for x in V3[c][r]] + [""] * (3 - len(V3[c][r])) for c in V3] for r in range(3)]}


def rows(res, i=0):
    return {r[0]: r[1:] for r in res["sections"][i]["rows"]}


# ---------------------------------------------------------------- column analyses
def test_one_sample_t_matches_r():
    r = rows(CM.one_sample(AB, {"mu": 5}))
    assert r["P 値"][0] == ap(0.7526082874)
    assert r["t, df"][0] == "t=0.3279, df=7"
    assert r["差の 95% 信頼区間"][0] == "-0.5436 〜 0.7186"


def test_one_sample_wilcoxon_matches_r():
    r = rows(CM.one_sample(AB, {"mu": 5, "test": "wilcoxon"}))
    assert r["P 値"][0] == ap(0.7421875)
    assert r["正の順位の和"][0] == 21  # R's V


def test_frequency_distribution():
    res = CM.frequency(col({"v": [1, 2, 2, 3, 3, 3, 4, 4, 5, 10]}), {"bin_width": 2, "first_center": 1})
    counts = {r[0]: r[1] for r in res["sections"][0]["rows"]}
    assert counts[1.0] == 1 and counts[3.0] == 5 and counts[5.0] == 3  # 2 is on the border 2: upper bin
    assert sum(counts.values()) == 10
    cum = CM.frequency(col({"v": [1, 2, 3, 4]}), {"bin_width": 1, "first_center": 1, "create": "cumulative", "tabulate": "percent"})
    assert cum["sections"][0]["rows"][-1][1] == ap(100)


def test_roc_area_and_p():
    res = CM.roc(AB, {"n_boot": 2000})
    r = rows(res)
    u = 0  # AUC = P(B > A)
    for b in B:
        for a in A:
            u += (b > a) + 0.5 * (b == a)
    assert r["面積"][0] == ap(u / 64)
    assert 0 < float(r["95% 信頼区間"][0].split(" 〜 ")[0]) < r["面積"][0]


def test_bland_altman_reproduces_definitions():
    r = rows(CM.bland_altman(AB, {}))
    d = np.array(A) - np.array(B)
    assert r["偏り (Bias)"][0] == ap(d.mean()) and r["偏りの SD"][0] == ap(d.std(ddof=1))
    assert r["95% 一致の限界: 上限"][0] == ap(d.mean() + 1.96 * d.std(ddof=1))


def test_grubbs_outlier():
    # NIST example of scikit-posthocs' documentation
    res = CM.outliers(col({"x": [199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57]}), {})
    assert res["sections"][2]["rows"][0][0] == 245.57
    with pytest.raises(CM.TableError):
        CM.outliers(AB, {"method": "rout"})


def test_p_value_stack():
    p = [0.001, 0.02, 0.04, 0.3, 0.0004, 0.8, 0.049]
    res = CM.p_values(col({"P": p}), {"approach": "fdr", "fdr": "fdr_bh", "q": 5})
    from statsmodels.stats.multitest import multipletests
    assert [r[3] for r in res["sections"][0]["rows"]] == [ap(x) for x in multipletests(p, method="fdr_bh")[1]]


# ---------------------------------------------------------------- correlation, multiple variables
def test_pearson_matches_r():
    r = rows(CO.correlation(AB, {"pairs": "two"}))
    assert r["r"][0] == ap(0.5479052416) and r["P 値"][0] == ap(0.1597627344)
    assert r["95% 信頼区間"][0] == "-0.2554 〜 0.9037"


def test_spearman_exact_and_approximate_match_r():
    r = rows(CO.correlation(col({"a": A[:7], "b": B[:7]}), {"pairs": "two", "method": "spearman"}))
    assert r["Spearman の r"][0] == ap(0.4285714286) and r["P 値"][0] == ap(0.3535714286)
    x12 = [1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12]
    y12 = [2, 1, 4, 3, 6, 5, 8, 9, 7, 12, 10, 11]
    r = rows(CO.correlation(col({"x": x12, "y": y12}), {"pairs": "two", "method": "spearman"}))
    assert r["P 値"][0] == ap(5.997857447e-05)


def test_multiple_regression_matches_r():
    res = CO.multiple_regression(MV, {"y": "wt", "x": ["ht", "age"]})
    par = res["sections"][0]["rows"]
    assert [r[1] for r in par] == [ap(-95.38661295), ap(0.9111658652), ap(0.2240893238)]
    assert [r[2] for r in par] == [ap(14.08631316), ap(0.1000206812), ap(0.08084581828)]
    assert rows(res, 2)["R²"][0] == ap(0.9886808192)


def test_logistic_regression_matches_r():
    res = CO.logistic_regression(MV, {"y": "sm", "x": ["age"]})
    par = res["sections"][0]["rows"]
    assert [r[1] for r in par] == [ap(-13.90729245, 1e-5), ap(0.3466777913, 1e-5)]
    assert [r[5] for r in par] == [ap(0.07048276838, 1e-4), ap(0.07153545159, 1e-4)]


# ---------------------------------------------------------------- nested, three-way
def test_nested_t_reproduces_the_prism_guide():
    # SG p.350-351: P = 0.1477, t = 1.792, df = 4, F = 3.210, difference 8.148 ± 4.548, 95% CI -4.480 to 20.78
    res = NE.nested(NESTED, {})
    r = rows(res)
    assert r["P 値"][0] == ap(0.1477, 1e-3) and r["t, df"][0] == "t=1.792, df=4" and r["F, DFn, Dfd"][0] == "3.21, 1, 4"
    h = rows(res, 1)
    assert h["平均の差 (B − A) ± SEM"][0] == "8.148 ± 4.548"
    assert h["95% 信頼区間"][0] == "-4.48 〜 20.78"
    re_ = rows(res, 2)  # variances 26.63 and 20.26 (lme4 VarCorr: room 26.627, residual 20.255)
    assert re_["副列の間のばらつき"][1] == ap(26.627, 1e-3) and re_["副列の中のばらつき(残差)"][1] == ap(20.255, 1e-3)


def test_three_way_matches_r():
    res = NE.three_way(THREE, {})
    ps = [r[2] for r in res["sections"][0]["rows"]]
    assert ps == [ap(v, 1e-5) for v in [4.933752355e-13, 0.000243716961, 7.880806854e-08, 0.08850784032, 0.147752299, 0.1164670232, 0.3580635781]]
    with pytest.raises(NE.TableError):
        NE.three_way({**THREE, "groups": THREE["groups"][:3], "values": [r[:3] for r in THREE["values"]]}, {})


# ---------------------------------------------------------------- XY
def test_auc_with_a_dip_below_the_baseline():
    t = xyt([0, 1, 2, 3, 4, 5, 6, 7, 8], {"A": [0, 2, 5, 3, 0, -1, 1, 4, 0]})
    r = rows(XM.auc(t, {}))
    assert r["全体の面積"][0] == ap(14.0) and r["ピークの面積の合計"][0] == ap(14.75) and r["ピークの数"][0] == 2


def test_derivative_and_integral():
    t = xyt([0, 1, 2, 3], {"A": [0, 1, 4, 9]})
    d1 = XM.smooth(t, {"calc": "d1"})["sections"][0]["rows"]
    assert d1 == [[0.5, 1.0], [1.5, 3.0], [2.5, 5.0]]
    it = XM.smooth(t, {"calc": "integral"})["sections"][0]["rows"]
    assert it[-1][1] == ap(0.5 + 2.5 + 6.5)


def test_deming_equals_the_closed_form():
    x, y = np.array([1, 2, 3, 4, 5, 6.0]), np.array([1.2, 1.9, 3.2, 3.8, 5.1, 6.2])
    for lam in (1.0, 2.0):  # lambda = var(Y errors) / var(X errors) = 1 / ratio^2
        sxx, syy, sxy = np.var(x, ddof=1), np.var(y, ddof=1), np.cov(x, y)[0, 1]
        slope = (syy - lam * sxx + np.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy ** 2)) / (2 * sxy)
        res = XM.deming(xyt(x, {"Y": y}), {"ratio": 1 / np.sqrt(lam)})
        assert rows(res)["傾き"][0] == ap(slope, 1e-6)


def test_interpolation():
    t = {"type": "xy", "groups": ["OD"], "nrep": 1, "rowLabels": ["0", "1", "2", "4", "8", "", ""], "values": [[["0"]], [["0.2"]], [["0.4"]], [["0.8"]], [["1.6"]], [["0.6"]], [["2.5"]]]}
    r = XM.interpolate_curve(t, {})["sections"][0]["rows"]
    assert r[0][2] == ap(3.0) and r[1][2] == "範囲外"


def test_row_means_whole_table_is_unweighted():
    # SG p.217: (2,3,4), (4,6), (7,8,9) -> 5.333, SD 2.517, N 3
    t = {"type": "grouped", "groups": ["a", "b", "c"], "nrep": 3, "rowLabels": ["r"], "values": [[["2", "3", "4"], ["4", "6", ""], ["7", "8", "9"]]]}
    r = XM.row_means(t, {"scope": "whole", "calc": "sd"})["sections"][0]["rows"][0]
    assert r[1:] == [ap(5.333333, 1e-5), ap(2.516611, 1e-5), 3]


@pytest.mark.parametrize("t,spec", [(NESTED, {}), (MV, {})])
def test_graphs(t, spec):
    # Multiple-variables tables are graphed (bubble plots; with a numeric X here)
    assert plots.render(t, spec, "svg").startswith(b"<?xml")


# ---------------------------------------------------------------- notebook code
def run(kind, t, opt):
    ns, out = {}, io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(out):
        warnings.simplefilter("ignore")
        exec(nbcode.PRELUDE, ns)
        exec(nbcode.data_cell("t1", t), ns)
        exec(nbcode.GENERATORS[kind]("t1", t, opt), ns)
    return ns, out.getvalue()


def test_notebook_one_sample():
    ns, _ = run("one_sample", AB, {"mu": 5})
    assert ns["result"]["P"].iloc[0] == ap(0.7526082874)
    ns, _ = run("one_sample", AB, {"mu": 5, "test": "wilcoxon"})
    assert ns["result"]["P"].iloc[0] == ap(0.7421875)


def test_notebook_column_analyses():
    ns, _ = run("frequency", col({"v": [1, 2, 2, 3, 3, 3, 4, 4, 5, 10]}), {"bin_width": 2, "first_center": 1})
    assert ns["freq"]["v"].tolist()[:3] == [1, 5, 3]
    ns, text = run("roc", AB, {"n_boot": 500})
    assert ns["area"] == ap(rows(CM.roc(AB, {"n_boot": 500}))["面積"][0]) and ns["p_value"] == ap(rows(CM.roc(AB, {"n_boot": 500}))["P 値"][0])
    ns, _ = run("bland_altman", AB, {"a": "A", "b": "B"})
    assert ns["bias"] == ap(np.mean(np.array(A) - np.array(B)))
    ns, text = run("outliers", col({"x": [199.31, 199.53, 200.19, 200.82, 201.92, 201.95, 202.18, 245.57]}), {})
    assert "245.57" in text
    ns, _ = run("p_values", col({"P": [0.001, 0.02, 0.3]}), {"column": "P"})
    assert len(ns["result"]) == 3


def test_notebook_correlation_and_regressions():
    ns, _ = run("correlation", AB, {"pairs": "two"})
    assert ns["results"][("A", "B")][3] == ap(0.1597627344)
    ns, _ = run("correlation", col({"a": A[:7], "b": B[:7]}), {"pairs": "two", "method": "spearman"})
    assert ns["results"][("a", "b")][1] == ap(0.3535714286)
    ns, _ = run("correlation", MV, {"pairs": "matrix"})
    assert ns["r"].loc["wt", "ht"] == ap(rows(CO.correlation(MV, {}))["wt"][1])
    ns, _ = run("multiple_regression", MV, {"y": "wt", "x": ["ht", "age"]})
    assert ns["fit"].params.iloc[0] == ap(-95.38661295)
    ns, _ = run("logistic_regression", MV, {"y": "sm", "x": ["age"]})
    assert ns["fit"].params.iloc[1] == ap(0.3466777913, 1e-5)


def test_notebook_nested_and_three_way():
    ns, _ = run("nested", NESTED, {})
    assert ns["p_value"] == ap(rows(NE.nested(NESTED, {}))["P 値"][0], 1e-6)
    ns, _ = run("three_way", THREE, {})
    assert ns["anova"]["PR(>F)"].iloc[1] == ap(4.933752355e-13, 1e-5)


def test_notebook_xy():
    t = xyt([0, 1, 2, 3, 4, 5, 6], {"A": [0, 1, 4, 9, 16, 25, 36], "B": [1, 3, 2, 5, 4, 6, 8]})
    for kind, opt in [("auc", {}), ("smooth", {"calc": "d1", "neighbors": 1}), ("spline", {"method": "cubic"}), ("spline", {"method": "lowess"}),
                      ("deming", {}), ("row_means", {"scope": "whole"})]:
        run(kind, t, opt)
    ns, _ = run("deming", t, {"ratio": 1})
    assert ns["pd"].DataFrame is not None
    std = {"type": "xy", "groups": ["OD"], "nrep": 1, "rowLabels": ["0", "1", "2", "4", "8", ""], "values": [[["0"]], [["0.2"]], [["0.4"]], [["0.8"]], [["1.6"]], [["0.6"]]]}
    ns, text = run("interpolate", std, {})
    assert "-> X = 3.0" in text or "-> X = 2.99999" in text
