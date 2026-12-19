"""Equivalence tests (TOST), Bayes factors, the estimation plot and the volcano plot (estimation.py).

Reference values come from R (TOSTER 0.8, BayesFactor 0.9.12, boot), run once; the R code is in the comment
next to each value. The tests themselves do not need R. All data are made up for these tests.
"""
import math

import numpy as np
import pytest

import nbcheck
from statbench import lang, nbcode, plots, server
from statbench.tables import TableError

A = server.ANALYSES

# x <- c(10.2, 9.8, 11.4, 10.9, 9.5, 10.1, 11.0, 10.6, 9.9, 10.4)
# y <- c(10.8, 10.1, 11.9, 10.2, 10.7, 11.3, 9.9, 10.5)
# yp <- c(10.6, 9.9, 11.1, 11.3, 9.9, 10.0, 11.4, 10.9, 10.3, 10.2)
X = [10.2, 9.8, 11.4, 10.9, 9.5, 10.1, 11.0, 10.6, 9.9, 10.4]
Y = [10.8, 10.1, 11.9, 10.2, 10.7, 11.3, 9.9, 10.5]
YP = [10.6, 9.9, 11.1, 11.3, 9.9, 10.0, 11.4, 10.9, 10.3, 10.2]


def col(d: dict) -> dict:
    n = max(len(v) for v in d.values())
    return {"type": "column", "groups": list(d), "nrep": 1, "rowLabels": [""] * n,
            "values": [[[str(v[i])] if i < len(v) else [] for v in d.values()] for i in range(n)]}


def rows_of(res: dict, k: int = 0, column: int = 1) -> list:
    return [r[column] for r in res["sections"][k]["rows"]]


def close(a, b, rel=1e-9):
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)


def interval(text: str) -> tuple[float, float]:
    lo, hi = text.replace("〜", "to").split("to")
    return float(lo), float(hi)


# ------------------------------------------------------------------------------ equivalence test
def test_tost_unpaired_pooled_matches_toster():
    # library(TOSTER); r <- t_TOST(x=x, y=y, low_eqbound=-1, high_eqbound=1, var.equal=TRUE, alpha=0.05); r$TOST; r$effsize
    #   TOST Lower  t = 2.370271020013, df = 16, p = 0.015339404826570
    #   TOST Upper  t = -4.353902086407,         p = 0.000246102456454
    #   Raw estimate -0.295, 90% CI -0.814285761578 to 0.224285761578
    # the same from base R: t.test(x, y, var.equal=TRUE, mu=-1, alternative="greater")$p.value = 0.0153394048266
    #                       t.test(x, y, var.equal=TRUE, mu=1, alternative="less")$p.value = 0.000246102456454
    #                       t.test(x, y, var.equal=TRUE, conf.level=0.9)$conf.int = -0.814285761578 0.224285761578
    res = A["equivalence_test"](col({"A": X, "B": Y}), {"low": -1, "upp": 1})
    v = rows_of(res)
    assert v[0] == -1 and v[1] == 1 and close(v[2], -0.295)
    assert close(v[3], 2.370271020013, 1e-11) and close(v[4], 0.015339404826570, 1e-10)
    assert close(v[5], -4.353902086407, 1e-11) and close(v[6], 0.000246102456454, 1e-10)
    assert v[7] == 16 and close(v[8], 0.015339404826570, 1e-10)  # overall P = the larger one
    assert v[9] == "はい"
    lo, hi = interval(v[10])
    assert abs(lo - -0.814285761578) < 5e-5 and abs(hi - 0.224285761578) < 5e-5  # shown with 4 significant digits
    assert "90%" in res["sections"][0]["rows"][10][0]
    assert any("ttost_ind(usevar='pooled')" in m for m in res["methods"])


def test_tost_unpaired_welch_matches_toster():
    # r <- t_TOST(x=x, y=y, low_eqbound=-1, high_eqbound=1, var.equal=FALSE, alpha=0.05)
    #   TOST Lower  t = 2.339895680778, df = 14.2951246142, p = 0.017141995663628
    #   TOST Upper  t = -4.298106250508,                    p = 0.000351798096694
    #   Raw 90% CI -0.824901723789 to 0.234901723789
    v = rows_of(A["equivalence_test"](col({"A": X, "B": Y}), {"low": -1, "upp": 1, "usevar": "unequal"}))
    assert close(v[3], 2.339895680778, 1e-11) and close(v[4], 0.017141995663628, 1e-10)
    assert close(v[5], -4.298106250508, 1e-11) and close(v[6], 0.000351798096694, 1e-10)
    assert close(v[7], 14.2951246142, 1e-10) and close(v[8], 0.017141995663628, 1e-10)
    lo, hi = interval(v[10])
    assert abs(lo - -0.824901723789) < 5e-5 and abs(hi - 0.234901723789) < 5e-5


def test_tost_paired_matches_toster():
    # r <- t_TOST(x=x, y=yp, paired=TRUE, low_eqbound=-0.5, high_eqbound=0.5, alpha=0.05)
    #   TOST Lower  t = 3.58768844521, df = 9, p = 2.92995439454e-03
    #   TOST Upper  t = -7.62383794607,        p = 1.62269939573e-05
    #   Raw estimate -0.18, 90% CI -0.343502530225 to -0.0164974697752
    v = rows_of(A["equivalence_test"](col({"A": X, "B": YP}), {"low": -0.5, "upp": 0.5, "design": "paired"}))
    assert close(v[2], -0.18) and close(v[3], 3.58768844521, 1e-11) and close(v[4], 2.92995439454e-03, 1e-10)
    assert close(v[5], -7.62383794607, 1e-11) and close(v[6], 1.62269939573e-05, 1e-10) and v[7] == 9 and v[11] == 10
    lo, hi = interval(v[10])
    assert abs(lo - -0.343502530225) < 5e-5 and abs(hi - -0.0164974697752) < 5e-6


def test_tost_one_sample_matches_toster():
    # bounds -0.8 and 0.8 around the hypothetical value 10 = absolute bounds 9.2 and 10.8:
    # r <- t_TOST(x=x, low_eqbound=9.2, high_eqbound=10.8, alpha=0.05)
    #   TOST Lower  t = 6.26180986844, df = 9, p = 7.37701318819e-05
    #   TOST Upper  t = -2.22877978368,        p = 2.64009361351e-02
    # t.test(x, conf.level=0.9)$conf.int - 10 = 0.034561012554 0.725438987446
    res = A["equivalence_test"](col({"A": X, "B": Y}), {"low": -0.8, "upp": 0.8, "design": "one_sample", "mu": 10})
    v = rows_of(res)
    assert close(v[2], 0.38) and close(v[3], 6.26180986844, 1e-11) and close(v[4], 7.37701318819e-05, 1e-10)
    assert close(v[5], -2.22877978368, 1e-11) and close(v[6], 2.64009361351e-02, 1e-10) and close(v[8], 2.64009361351e-02, 1e-10)
    lo, hi = interval(v[10])
    assert abs(lo - 0.034561012554) < 5e-6 and abs(hi - 0.725438987446) < 5e-5
    assert len(res["sections"][0]["columns"]) == 3  # one column per data set


def test_tost_direction_alpha_and_refusals():
    t = col({"A": X, "B": Y})
    fwd = rows_of(A["equivalence_test"](t, {"low": -1, "upp": 0.5}))
    back = rows_of(A["equivalence_test"](t, {"low": -0.5, "upp": 1, "direction": "b_a"}))
    assert close(fwd[2], -back[2]) and close(fwd[4], back[6]) and close(fwd[6], back[4])  # B - A against mirrored bounds
    r99 = A["equivalence_test"](t, {"low": -1, "upp": 1, "alpha": 0.01})
    assert "98%" in r99["sections"][0]["rows"][10][0] and rows_of(r99)[9] == "いいえ"  # P = 0.0153 > 0.01
    for bad in ({}, {"low": 1, "upp": -1}, {"low": "a", "upp": 1}, {"low": -1, "upp": 1, "alpha": 0.6}, {"low": -1, "upp": 1, "usevar": "x"}):
        with pytest.raises(TableError):
            A["equivalence_test"](t, bad)
    r = server.analyze(server.AnalyzeReq(kind="equivalence_test", table=t, options={"low": -1, "upp": 1}))
    assert isinstance(r, dict) and r["sections"][0]["rows"][8][1] is not None


# ------------------------------------------------------------------------------ Bayes factors
def bf_section(res: dict) -> dict:
    return next(s for s in res["sections"] if "Bayes" in s["title"])


def test_bayes_factor_of_t_tests_matches_r_bayesfactor():
    # library(BayesFactor)
    # extractBF(ttestBF(x=x, y=y, rscale=0.707))$bf              = 0.578033390676
    # extractBF(ttestBF(x=x, y=y, rscale=1))$bf                  = 0.475981153258
    # extractBF(ttestBF(x=x, y=yp, paired=TRUE, rscale=0.707))$bf = 1.31024266532
    # x2 <- c(12.9, 13.5, 12.8, 15.1, 14.2, 13.9, 14.8, 13.1, 15.4, 14.0); y2 <- c(11.2, 12.1, 10.9, 12.8, 11.7, 12.4, 11.0, 12.6)
    # extractBF(ttestBF(x=x2, y=y2, rscale=0.707))$bf            = 259.524225051
    t = col({"A": X, "B": Y})
    s = bf_section(A["two_group"](t, {"test": "unpaired_t", "bayes": True, "f_test": False}))
    assert close(s["rows"][0][1], 0.578033390676, 1e-8) and close(s["rows"][1][1], 1 / 0.578033390676, 1e-8) and s["rows"][3][1] == 0.707
    s = bf_section(A["two_group"](t, {"test": "unpaired_t", "bayes": True, "bf_r": 1, "f_test": False}))
    assert close(s["rows"][0][1], 0.475981153258, 1e-8)
    s = bf_section(A["two_group"](col({"A": X, "B": YP}), {"test": "paired_t", "bayes": True}))
    assert close(s["rows"][0][1], 1.31024266532, 1e-8)
    x2, y2 = [12.9, 13.5, 12.8, 15.1, 14.2, 13.9, 14.8, 13.1, 15.4, 14.0], [11.2, 12.1, 10.9, 12.8, 11.7, 12.4, 11.0, 12.6]
    s = bf_section(A["two_group"](col({"A": x2, "B": y2}), {"test": "unpaired_t", "bayes": True, "f_test": False}))
    assert close(s["rows"][0][1], 259.524225051, 1e-8)


def test_bayes_factor_of_one_sample_t_test_matches_r_bayesfactor():
    # extractBF(ttestBF(x=x, mu=10, rscale=0.707))$bf = 1.30781019283
    res = A["one_sample"](col({"A": X, "B": Y}), {"test": "t", "mu": 10, "bayes": True})
    s = bf_section(res)
    assert s["columns"] == ["", "A", "B"] and close(s["rows"][0][1], 1.30781019283, 1e-8)
    # log10 of the values against log10(10): ttestBF(x=log10(x), mu=1, rscale=0.707) -- same call on other numbers, so only its presence is checked
    assert bf_section(A["one_sample"](col({"A": X}), {"test": "lognormal", "mu": 10, "bayes": True}))["rows"][0][1] > 0


def test_bayes_factor_of_correlation_matches_r_bayesfactor():
    # a <- c(1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.4, 8.0, 9.3, 9.9, 11.2, 12.5)
    # b <- c(2.0, 1.4, 3.9, 3.1, 6.0, 4.4, 6.1, 9.2, 7.0, 8.8, 9.1, 13.0)
    # cc <- c(5.1, 3.2, 6.4, 2.2, 4.9, 6.6, 3.0, 5.8, 4.1, 6.9, 2.7, 5.5)
    # extractBF(correlationBF(a, b, rscale=1))$bf    = 2247.07906585     (rscale = kappa; 1 = uniform prior)
    # extractBF(correlationBF(a, cc, rscale=1))$bf   = 0.358687249052
    # extractBF(correlationBF(a, cc, rscale=1/3))$bf = 0.583887284477
    # extractBF(correlationBF(a, cc, rscale=0.5))$bf = 0.498840499778
    a = [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.4, 8.0, 9.3, 9.9, 11.2, 12.5]
    b = [2.0, 1.4, 3.9, 3.1, 6.0, 4.4, 6.1, 9.2, 7.0, 8.8, 9.1, 13.0]
    c = [5.1, 3.2, 6.4, 2.2, 4.9, 6.6, 3.0, 5.8, 4.1, 6.9, 2.7, 5.5]
    t = col({"a": a, "b": b, "c": c})
    s = bf_section(A["correlation"](t, {"bayes": True}))  # matrix
    assert close(s["rows"][0][2], 2247.07906585, 1e-8) and close(s["rows"][1][1], 2247.07906585, 1e-8)
    assert close(s["rows"][0][3], 0.358687249052, 1e-8) and s["rows"][0][1] is None
    s = bf_section(A["correlation"](t, {"bayes": True, "pairs": "two", "a": "a", "b": "c", "bf_kappa": 1 / 3}))
    assert close(s["rows"][0][1], 0.583887284477, 1e-8) and close(s["rows"][1][1], 1 / 0.583887284477, 1e-8)
    s = bf_section(A["correlation"](t, {"bayes": True, "pairs": "control", "control": "a", "bf_kappa": 0.5}))
    assert close(s["rows"][0][2], 0.498840499778, 1e-8)
    w = bf_section(A["correlation"](t, {"bayes": True, "pairs": "two", "a": "a", "b": "c", "bf_method": "wetzels"}))
    assert w["rows"][0][1] > 0 and not close(w["rows"][0][1], 0.358687249052, 1e-3)  # the other method the library offers
    sp = A["correlation"](t, {"bayes": True, "method": "spearman"})
    assert not any("Bayes" in x["title"] for x in sp["sections"]) and any("Spearman" in n and "Bayes" in n for n in sp["notes"])


def _numbers(res):
    return [(s["title"], s["rows"]) for s in res["sections"]]


@pytest.mark.parametrize("kind,table,opt", [
    ("two_group", col({"A": X, "B": Y}), {"test": "unpaired_t", "f_test": False}),
    ("two_group", col({"A": X, "B": Y}), {"test": "welch_t"}),
    ("two_group", col({"A": X, "B": YP}), {"test": "paired_t", "tails": "one"}),
    ("two_group", col({"A": X, "B": YP}), {"test": "ratio_paired_t"}),
    ("two_group", col({"A": X, "B": Y}), {"test": "lognormal_t"}),
    ("two_group", col({"A": X, "B": Y}), {"test": "mann_whitney"}),
    ("one_sample", col({"A": X, "B": Y}), {"test": "t", "mu": 10}),
    ("one_sample", col({"A": X, "B": Y}), {"test": "wilcoxon", "mu": 10}),
    ("correlation", col({"A": X, "B": YP}), {}),
    ("correlation", col({"A": X, "B": YP}), {"pairs": "two", "a": "A", "b": "B"}),
])
def test_bayes_option_changes_no_existing_number(kind, table, opt):
    plain, with_bf = A[kind](table, opt), A[kind](table, {**opt, "bayes": True})
    n = len(plain["sections"])
    assert _numbers(with_bf)[:n] == _numbers(plain)
    extra = with_bf["sections"][n:]
    student = opt.get("test") not in ("welch_t", "mann_whitney", "wilcoxon")
    matrix = kind == "correlation" and "pairs" not in opt  # a matrix has a second grid, with the labels
    assert len(extra) == ((2 if matrix else 1) if student else 0)
    assert with_bf["methods"][:len(plain["methods"])] == plain["methods"]
    if opt.get("test") == "welch_t":
        assert any("Welch" in x and "Bayes" in x for x in with_bf["notes"])


def test_bayes_prior_scale_must_be_positive():
    with pytest.raises(TableError):
        A["two_group"](col({"A": X, "B": Y}), {"test": "unpaired_t", "bayes": True, "bf_r": -1, "f_test": False})
    with pytest.raises(TableError):
        A["correlation"](col({"A": X, "B": YP}), {"bayes": True, "bf_kappa": 0})


# ------------------------------------------------------------------------------ estimation plot
GA = [10.2, 9.8, 11.4, 10.9, 9.5, 10.1, 11.0, 10.6, 9.9, 10.4, 10.7, 9.6]
GB = [10.8, 10.1, 11.9, 10.2, 10.7, 11.3, 9.9, 10.5, 11.6, 10.9]
GC = [11.6, 10.9, 12.1, 12.3, 10.9, 11.0, 12.4, 11.9, 11.3, 11.2, 12.8, 11.5]


def test_estimation_plot_intervals_agree_with_r_boot():
    # library(boot)   (another implementation of BCa and another random number generator: agreement within Monte Carlo error)
    # f <- function(x, cc) { d <- data.frame(v=c(x, cc), g=rep(c(1,2), c(length(x), length(cc)))); set.seed(1)
    #   b <- boot(d, function(d, i) mean(d$v[i][d$g[i]==1]) - mean(d$v[i][d$g[i]==2]), R=200000, strata=d$g)
    #   print(b$t0); print(boot.ci(b, type="bca", conf=0.95)$bca[4:5]); print(boot.ci(b, type="bca", conf=0.90)$bca[4:5]) }
    # f(B, A): 0.4483333333; 95% -0.04333333333 0.95666666667; 90% 0.03333333333 0.87666666667
    # f(C, A): 1.316666667;  95%  0.8416666667  1.7916666667;  90% 0.9166666667  1.7083333333
    t = col({"A": GA, "B": GB, "C": GC})
    res = A["estimation_plot"](t, {})
    r = res["sections"][0]["rows"]
    assert [x[0] for x in r] == ["B − A", "C − A"] and [x[4:] for x in r] == [[10, 12], [12, 12]]
    assert close(r[0][1], 0.4483333333, 1e-9) and close(r[1][1], 1.316666667, 1e-9)
    for got, ref in zip([r[0][2], r[0][3], r[1][2], r[1][3]], [-0.04333333333, 0.95666666667, 0.8416666667, 1.7916666667]):
        assert abs(got - ref) < 0.03  # the intervals are about 1.0 wide: within 3% of the width
    r90 = A["estimation_plot"](t, {"conf": 90})["sections"][0]["rows"]
    for got, ref in zip([r90[0][2], r90[0][3], r90[1][2], r90[1][3]], [0.03333333333, 0.87666666667, 0.9166666667, 1.7083333333]):
        assert abs(got - ref) < 0.03
    assert any("n_resamples=9999" in m and "BCa" in m for m in res["methods"])


def test_estimation_plot_is_reproducible_and_independent_of_other_groups():
    t = col({"A": GA, "B": GB, "C": GC})
    first, again = A["estimation_plot"](t, {}), A["estimation_plot"](t, {})
    assert first["sections"] == again["sections"]  # fixed seed
    assert A["estimation_plot"](t, {"seed": 5})["sections"][0]["rows"] != first["sections"][0]["rows"]
    only_c = A["estimation_plot"](col({"A": GA, "C": GC}), {})["sections"][0]["rows"][0]
    assert only_c == first["sections"][0]["rows"][1]  # C - A is the same with or without group B
    other = A["estimation_plot"](t, {"control": "B"})
    assert [x[0] for x in other["sections"][0]["rows"]] == ["A − B", "C − B"]
    assert close(other["sections"][0]["rows"][0][1], -0.4483333333, 1e-9)
    g = other["graph"]
    assert g["table"]["groups"] == ["B", "A", "C"] and close(g["spec"]["estimation"]["ref"], float(np.mean(GB)))
    assert [close(i["diff"], row[1]) and i["lo"] == row[2] and i["hi"] == row[3] for i, row in zip(g["spec"]["estimation"]["items"], other["sections"][0]["rows"])] == [True, True]


def test_estimation_plot_refusals_and_drawing():
    with pytest.raises(TableError):
        A["estimation_plot"](col({"A": GA}), {})
    with pytest.raises(TableError):
        A["estimation_plot"](col({"A": GA, "B": [1.0]}), {})
    with pytest.raises(TableError):
        A["estimation_plot"](col({"A": GA, "B": GB}), {"n_boot": 10})
    for groups in ({"A": GA, "B": GB}, {"A": GA, "B": GB, "C": GC, "D": [v + 0.5 for v in GB]}):
        g = A["estimation_plot"](col(groups), {"n_boot": 500})["graph"]
        svg = plots.render(g["table"], g["spec"], "svg")
        assert svg.startswith(b"<?xml") and b"</svg>" in svg
    # the two-group estimation plot of the t tests (one difference, t interval) still draws as before
    g = A["two_group"](col({"A": X, "B": Y}), {"test": "unpaired_t", "f_test": False})["graph"]
    assert "items" not in g["spec"]["estimation"] and plots.render(g["table"], g["spec"], "svg").startswith(b"<?xml")


# ------------------------------------------------------------------------------ volcano plot
def grouped(seed=3, n_rows=30):
    rng = np.random.default_rng(seed)
    vals = [[[f"{v:.3f}" for v in rng.normal(10, 1, 4)], [f"{v:.3f}" for v in rng.normal(10 + (2.5 if i < 6 else -2 if i < 9 else 0), 1, 4)]] for i in range(n_rows)]
    return {"type": "grouped", "groups": ["Ctrl", "Trt"], "nrep": 4, "rowLabels": [f"gene{i}" for i in range(n_rows)], "values": vals}


def volcano_points(graph):
    """(x, y, discovery?) of every point of the volcano graph."""
    t = graph["table"]
    out = []
    for lab, row in zip(t["rowLabels"], t["values"]):
        j = 0 if row[0][0] != "" else 1
        out.append((float(lab), float(row[j][0]), j == 1))
    return out


@pytest.mark.parametrize("opt", [
    {"decision": "fdr_bh", "level": 5}, {"decision": "none", "level": 0.05}, {"decision": "holm-sidak", "level": 0.05},
    {"decision": "fdr_tsbky", "level": 5, "variance": "welch"}, {"decision": "fdr_bh", "level": 5, "variance": "pooled"},
    {"decision": "fdr_bh", "level": 10, "test": "paired"}, {"decision": "none", "level": 0.05, "test": "mw"},
])
def test_volcano_plot_shows_the_numbers_of_the_table(opt):
    plain = A["multiple_t"](grouped(), opt)
    res = A["multiple_t"](grouped(), {**opt, "volcano": True})
    assert res["sections"] == plain["sections"]  # the graph adds nothing to the tables
    rows = [r for r in res["sections"][0]["rows"] if r[2] is not None]
    pts = volcano_points(res["graph"])
    assert len(pts) == len(rows) == 30
    fdr = opt["decision"].startswith("fdr_")
    for (x, y, found), r in zip(pts, rows):
        assert close(x, r[5]) and close(y, -math.log10(r[2]))  # the difference and -log10(P) of the row
        assert found == (r[1] == ("*" if fdr else "はい"))
    line = float(res["graph"]["spec"]["hLines"])
    level = opt["level"] / 100 if fdr else opt["level"]
    if opt["decision"] == "none":
        assert close(line, -math.log10(level), 1e-5)
    else:  # the line sits at the largest P value among the discoveries
        assert close(line, min(y for _, y, f in pts if f), 1e-5)
    assert all((y >= line - 1e-5) == f for _, y, f in pts)  # the line separates discoveries from the rest
    assert res["graph"]["spec"]["vLines"] == "0" and any("ボルケーノ" in n for n in res["notes"])
    assert not any("ボルケーノ" in n for n in plain["notes"])


def test_volcano_plot_adjusted_axis_ratio_and_labels():
    t = grouped()
    res = A["multiple_t"](t, {"decision": "fdr_bh", "level": 5, "volcano": True, "volcano_y": "adjusted", "volcano_labels": True})
    rows = res["sections"][0]["rows"]
    pts = volcano_points(res["graph"])
    assert all(close(y, -math.log10(r[-1])) for (_, y, _), r in zip(pts, rows))  # q values on the Y axis
    assert close(float(res["graph"]["spec"]["hLines"]), -math.log10(0.05), 1e-5)
    labels = res["graph"]["spec"]["labels"]
    assert sorted(p["text"] for p in labels) == sorted(r[0] for r in res["sections"][2]["rows"]) and res["graph"]["spec"]["labelRepel"] is True
    assert "labels" not in A["multiple_t"](t, {"decision": "fdr_bh", "level": 5})["graph"]["spec"]
    log = A["multiple_t"](t, {"decision": "fdr_bh", "level": 5, "transform": "log", "volcano": True})
    for (x, y, _), r in zip(volcano_points(log["graph"]), log["sections"][0]["rows"]):
        assert close(x, math.log2(r[5])) and close(y, -math.log10(r[2]))  # ratios of geometric means on a log2 axis
    assert "log2" in log["graph"]["spec"]["xLabel"]
    ratio = A["multiple_t"](t, {"decision": "fdr_bh", "level": 5, "test": "ratio"})
    assert "log2" in ratio["graph"]["spec"]["xLabel"]
    for g in (res["graph"], log["graph"]):
        assert plots.render(g["table"], g["spec"], "svg").startswith(b"<?xml")


def test_volcano_plot_without_discoveries_has_no_line():
    rng = np.random.default_rng(1)
    t = {"type": "grouped", "groups": ["A", "B"], "nrep": 3, "rowLabels": [f"r{i}" for i in range(6)],
         "values": [[[f"{v:.3f}" for v in rng.normal(5, 1, 3)], [f"{v:.3f}" for v in rng.normal(5, 1, 3)]] for _ in range(6)]}
    res = A["multiple_t"](t, {"decision": "fdr_bh", "level": 1, "volcano": True})
    assert not res["sections"][2]["rows"] and "hLines" not in res["graph"]["spec"]
    assert all(not f for _, _, f in volcano_points(res["graph"]))


# ------------------------------------------------------------------------------ notebook and languages
NB_CASES = [
    ("equivalence_test", col({"A": X, "B": Y}), {"low": -1, "upp": 1}),
    ("equivalence_test", col({"A": X, "B": Y}), {"low": -1, "upp": 1, "usevar": "unequal"}),
    ("equivalence_test", col({"A": X, "B": YP}), {"low": -0.5, "upp": 0.5, "design": "paired"}),
    ("equivalence_test", col({"A": X, "B": Y}), {"low": -0.8, "upp": 0.8, "design": "one_sample", "mu": 10}),
    ("estimation_plot", col({"A": GA, "B": GB, "C": GC}), {"n_boot": 2000}),
    ("two_group", col({"A": X, "B": Y}), {"test": "unpaired_t", "a": "A", "b": "B", "bayes": True, "f_test": False}),
    ("two_group", col({"A": X, "B": YP}), {"test": "paired_t", "a": "A", "b": "B", "bayes": True, "bf_r": 1}),
    ("one_sample", col({"A": X, "B": Y}), {"test": "t", "mu": 10, "bayes": True}),
    ("correlation", col({"A": X, "B": YP, "C": GA[:10]}), {"bayes": True}),
    ("correlation", col({"A": X, "B": YP, "C": GA[:10]}), {"bayes": True, "pairs": "control", "control": "A", "bf_kappa": 0.5}),
]


@pytest.mark.parametrize("i", range(len(NB_CASES)), ids=lambda i: f"{NB_CASES[i][0]}-{i}")
def test_notebook_reproduces_the_new_numbers(i):
    kind, table, opt = NB_CASES[i]
    assert "statbench" not in nbcode.GENERATORS[kind]("t1", table, opt)
    rep = nbcheck.compare(kind, table, opt)
    assert rep.app_error is None and rep.nb_error is None, f"{rep.app_error} {rep.nb_error}\n{rep.code}"
    mine = [n for n in rep.missing if kind in ("equivalence_test", "estimation_plot") or "Bayes" in n.section]
    assert not mine, "\n".join(map(str, mine)) + "\n" + rep.code  # every number of the new sections is computed by the notebook
    assert not rep.p_missing


def test_texts_exist_in_both_languages():
    calls = [("equivalence_test", col({"A": X, "B": Y}), {"low": -1, "upp": 1}),
             ("estimation_plot", col({"A": GA, "B": GB}), {"n_boot": 500}),
             ("two_group", col({"A": X, "B": Y}), {"test": "unpaired_t", "bayes": True, "f_test": False}),
             ("correlation", col({"A": X, "B": YP}), {"bayes": True}),
             ("multiple_t", grouped(), {"decision": "fdr_bh", "level": 5, "volcano": True})]
    ja = [A[k](t, o) for k, t, o in calls]
    lang.set("en")
    try:
        en = [A[k](t, o) for k, t, o in calls]
    finally:
        lang.set("ja")
    import re
    kana = re.compile(r"[぀-ヿ一-鿿]")
    for j, e in zip(ja, en):
        text_en = " ".join([e["title"], *e["notes"], *[s["title"] for s in e["sections"]], *[str(c) for s in e["sections"] for c in s["columns"]],
                            *[str(r[0]) for s in e["sections"] for r in s["rows"]], str(e.get("graph", {}).get("spec", {}))])
        assert not kana.search(text_en), text_en
        assert kana.search(" ".join([j["title"], *j["notes"]]))
        assert [[c for c in r if not isinstance(c, str)] for s in j["sections"] for r in s["rows"]] == [[c for c in r if not isinstance(c, str)] for s in e["sections"] for r in s["rows"]]


# ------------------------------------------------------------------------------ reading a Bayes factor
def test_evidence_labels_follow_lee_and_wagenmakers():
    # Limits 1-3 anecdotal, 3-10 moderate, 10-30 strong, 30-100 very strong, > 100 extreme: Lee & Wagenmakers (2013), adapted
    # from Jeffreys (1961); read in the JASP team's primer "How to Interpret a Bayes Factor" (its table of evidence labels).
    from statbench import estimation as est
    lang.set("en")
    try:
        got = [est.bf_label(b, est.HYP_DIFF) for b in (1, 1.01, 2.99, 3, 9.99, 10, 29.9, 30, 99, 100, 1e6)]
        assert got == ["No evidence either way"] + [f"{w} evidence for a difference" for w in
                                                    ("Anecdotal", "Anecdotal", "Moderate", "Moderate", "Strong", "Strong", "Very strong", "Very strong", "Extreme", "Extreme")]
        back = [est.bf_label(1 / b, est.HYP_DIFF) for b in (2, 5, 20, 50, 500)]
        assert back == [f"{w} evidence for no difference" for w in ("Anecdotal", "Moderate", "Strong", "Very strong", "Extreme")]
        assert est.bf_sentence(8.3, est.HYP_DIFF) == "The data are 8.3 times more likely under the hypothesis of a difference than under the hypothesis of no difference (BF10 = 8.3)."
        assert est.bf_sentence(0.25, est.HYP_DIFF) == "The data are 4 times more likely under the hypothesis of no difference than under the hypothesis of a difference (BF01 = 4)."
        assert est.bf_label(None, est.HYP_DIFF) is None and est.bf_sentence(float("nan"), est.HYP_DIFF) is None
    finally:
        lang.set("ja")
    assert est.bf_label(5, est.HYP_CORR) == "「相関がある」を支持する中程度の証拠"


PARTS = {"type": "parts", "groups": ["Count"], "nrep": 1, "rowLabels": ["Yes", "No"], "values": [[["16"]], [["4"]]]}
BAYES_CALLS = [
    ("two_group", col({"A": X, "B": Y}), {"test": "unpaired_t", "bayes": True, "f_test": False, "bf_robust": True}),
    ("two_group", col({"A": X, "B": YP}), {"test": "paired_t", "bayes": True}),
    ("one_sample", col({"A": X, "B": Y}), {"test": "t", "mu": 10, "bayes": True, "bf_robust": True}),
    ("correlation", col({"A": X, "B": YP, "C": GA[:10]}), {"bayes": True}),
    ("correlation", col({"A": X, "B": YP, "C": GA[:10]}), {"bayes": True, "pairs": "control", "control": "A", "bf_robust": True}),
    ("goodness_of_fit", PARTS, {"expected_as": "percent", "expected": ["50", "50"], "test": "binomial", "bayes": True}),
]


@pytest.mark.parametrize("language", ["ja", "en"])
def test_bayes_factor_is_read_in_words_without_the_word_significant(language):
    lang.set(language)
    try:
        for kind, table, opt in BAYES_CALLS:
            plain, res = A[kind](table, {**opt, "bayes": False}), A[kind](table, opt)
            new_notes = [n for n in res["notes"] if n not in plain["notes"]]
            new_sections = [x for x in res["sections"] if x not in plain["sections"]]
            text = " ".join(new_notes + [str(c) for x in new_sections for r in x["rows"] for c in r] + [x["title"] for x in new_sections])
            assert "ignifican" not in text and "有意" not in text, text
            assert ("times more likely" if language == "en" else "倍起こりやすい") in text or kind == "correlation" and "pairs" not in opt
            assert ("conventions" if language == "en" else "慣例") in text and "Lee" in text and "Jeffreys" in text
            assert any("Lee MD" in r for r in res["references"])
            labels = [c for x in new_sections for r in x["rows"] for c in r[1:] if isinstance(c, str)]
            assert labels and all(("evidence" in c) if language == "en" else ("証拠" in c) for c in labels)
    finally:
        lang.set("ja")


def test_label_and_sentence_agree_with_the_bayes_factor():
    lang.set("en")
    try:
        res = A["two_group"](col({"A": X, "B": Y}), {"test": "unpaired_t", "bayes": True, "f_test": False})  # BF10 = 0.578, BF01 = 1.73
        assert bf_section(res)["rows"][2][1] == "Anecdotal evidence for no difference"
        assert "The data are 1.73 times more likely under the hypothesis of no difference than under the hypothesis of a difference (BF01 = 1.73)." in res["notes"]
        x2, y2 = [12.9, 13.5, 12.8, 15.1, 14.2, 13.9, 14.8, 13.1, 15.4, 14.0], [11.2, 12.1, 10.9, 12.8, 11.7, 12.4, 11.0, 12.6]
        res = A["two_group"](col({"A": x2, "B": y2}), {"test": "unpaired_t", "bayes": True, "f_test": False})  # BF10 = 259.5
        assert bf_section(res)["rows"][2][1] == "Extreme evidence for a difference"
        assert any(n.startswith("The data are 260 times more likely under the hypothesis of a difference") for n in res["notes"])
        one = A["one_sample"](col({"A": X, "B": Y}), {"test": "t", "mu": 10, "bayes": True})  # 1.31 and 3.31
        assert bf_section(one)["rows"][2][1:] == ["Anecdotal evidence for a mean that differs from the hypothetical value", "Moderate evidence for a mean that differs from the hypothetical value"]
        assert sum(n.startswith(("A: The data are", "B: The data are")) for n in one["notes"]) == 2
    finally:
        lang.set("ja")


# ------------------------------------------------------------------------------ robustness plot
def robust_section(res):
    return next(x for x in res["sections"] if "事前分布の幅を変えた" in x["title"])


def test_robustness_table_matches_r_bayesfactor_at_the_named_widths():
    # The names and their widths are those of R's BayesFactor (help of ttestBF: "medium", "wide", and "ultrawide" correspond to
    # r scale values of sqrt(2)/2, 1, and sqrt(2); help of correlationBF: "medium.narrow", "medium", "wide", "ultrawide" = 1/sqrt(27), 1/3, 1/sqrt(3), 1).
    # for (rs in c("medium","wide","ultrawide")) print(extractBF(ttestBF(x=x, y=y, rscale=rs))$bf)     0.577989952876 0.475981153258 0.375620893924
    # for (rs in c("medium","wide","ultrawide")) print(extractBF(ttestBF(x=x, mu=10, rscale=rs))$bf)   1.30774860244 1.13739717898 0.930500146569
    res = A["two_group"](col({"A": X, "B": Y}), {"test": "unpaired_t", "bayes": True, "bf_robust": True, "f_test": False})
    rows = robust_section(res)["rows"]
    assert [r[0].split(" ")[0] for r in rows[1:]] == ["medium", "wide", "ultrawide"]
    assert close(rows[0][1], bf_section(res)["rows"][0][1])  # the chosen width: the Bayes factor of the result
    for r, ref in zip(rows[1:], [0.577989952876, 0.475981153258, 0.375620893924]):
        assert close(r[1], ref, 1e-8)
    one = A["one_sample"](col({"A": X, "B": Y}), {"test": "t", "mu": 10, "bayes": True, "bf_robust": True})
    for r, ref in zip(robust_section(one)["rows"][1:], [1.30774860244, 1.13739717898, 0.930500146569]):
        assert close(r[1], ref, 1e-8)
    # a <- ...; cc <- ... (as above); for (rs in c("medium.narrow","medium","wide","ultrawide")) print(extractBF(correlationBF(a, cc, rscale=rs))$bf)
    #   0.693700251105 0.583887284477 0.468803350343 0.358687249052
    a = [1.1, 2.3, 2.9, 4.2, 5.1, 5.8, 7.4, 8.0, 9.3, 9.9, 11.2, 12.5]
    c = [5.1, 3.2, 6.4, 2.2, 4.9, 6.6, 3.0, 5.8, 4.1, 6.9, 2.7, 5.5]
    cor = A["correlation"](col({"a": a, "c": c}), {"bayes": True, "bf_robust": True, "pairs": "two", "a": "a", "b": "c"})
    rows = robust_section(cor)["rows"]
    assert [r[0].split(" ")[0] for r in rows[1:]] == ["medium.narrow", "medium", "wide", "ultrawide"]
    for r, ref in zip(rows[1:], [0.693700251105, 0.583887284477, 0.468803350343, 0.358687249052]):
        assert close(r[1], ref, 1e-8)


def test_robustness_graph():
    import pingouin as pg
    from scipy import stats
    opt = {"test": "unpaired_t", "bayes": True, "bf_robust": True, "f_test": False}
    res = A["two_group"](col({"A": X, "B": Y}), opt)
    plain = A["two_group"](col({"A": X, "B": Y}), {**opt, "bf_robust": False})
    assert res["sections"][:len(plain["sections"])] == plain["sections"] and "graphs" not in plain
    assert res["graph"] == plain["graph"]  # the estimation plot of the t test is still the graph of the result
    (g,) = res["graphs"]
    assert g["key"] == "bf_robust" and g["table"]["type"] == "xy" and g["spec"]["yLog"] is True and g["spec"]["hLines"] == "1, 3, 0.333333"
    (curve,) = g["spec"]["curves"]
    assert curve["x"][0] == 0.05 and curve["x"][-1] == 2.0 and len(curve["x"]) == 40
    t = stats.ttest_ind(X, Y).statistic
    assert all(close(y, pg.bayesfactor_ttest(t, 10, 8, r=w)) for w, y in zip(curve["x"], curve["y"]))  # the library call at every width
    assert [float(v) for v in g["table"]["rowLabels"]] == pytest.approx([0.707, 2 ** 0.5 / 2, 1, 2 ** 0.5])
    assert [p["text"].split(" ")[0] for p in g["spec"]["labels"]] == ["選んだ値", "wide", "ultrawide"] and "medium" in g["spec"]["labels"][0]["text"]
    assert plots.render(g["table"], g["spec"], "svg").startswith(b"<?xml")
    wide = A["two_group"](col({"A": X, "B": Y}), {**opt, "bf_r": 0.3})["graphs"][0]
    assert len(wide["spec"]["labels"]) == 4 and float(wide["table"]["rowLabels"][0]) == 0.3
    # several series: one curve each, no point labels
    cor = A["correlation"](col({"A": X, "B": YP, "C": GA[:10]}), {"bayes": True, "bf_robust": True, "pairs": "control", "control": "A"})
    (g,) = cor["graphs"]
    assert g["table"]["groups"] == ["A vs. B", "A vs. C"] and len(g["spec"]["curves"]) == 2 and "labels" not in g["spec"] and g["spec"]["legend"] is True
    assert plots.render(g["table"], g["spec"], "svg").startswith(b"<?xml")
    # asked for but not available: an empty list of graphs (the graph sheet then says there is no graph) and a note
    assert A["two_group"](col({"A": X, "B": Y}), {**opt, "test": "welch_t"})["graphs"] == []
    m = A["correlation"](col({"A": X, "B": YP, "C": GA[:10]}), {"bayes": True, "bf_robust": True})
    assert m["graphs"] == [] and any("相関行列では作りません" in n for n in m["notes"])
    w = A["correlation"](col({"A": X, "B": YP}), {"bayes": True, "bf_robust": True, "pairs": "two", "a": "A", "b": "B", "bf_method": "wetzels"})
    assert w["graphs"] == []


# ------------------------------------------------------------------------------ a proportion: Bayes factor and Jeffreys interval
def parts(rows: dict) -> dict:
    return {"type": "parts", "groups": ["Count"], "nrep": 1, "rowLabels": list(rows), "values": [[[str(v)]] for v in rows.values()]}


def test_binomial_bayes_factor_matches_the_beta_binomial_ratio_in_r():
    # The same Bayes factor from base R: marginal likelihood under Beta(a, b) / likelihood at p (the binomial coefficient cancels)
    # bfb <- function(k,n,p,a,b) (beta(k+a, n-k+b)/beta(a,b)) / (p^k*(1-p)^(n-k))
    # bfb(16,20,0.5,1,1) = 10.3059216669; bfb(16,20,0.5,0.5,0.5) = 8.28203201294; bfb(3,40,0.2,2,3) = 1.06404185479
    # and by numerical integration: integrate(function(th) dbinom(16,20,th)*dbeta(th,1,1),0,1,rel.tol=1e-12)$value/dbinom(16,20,0.5) = 10.3059216669
    #                               integrate(function(th) dbinom(3,40,th)*dbeta(th,2,3),0,1,rel.tol=1e-12)$value/dbinom(3,40,0.2) = 1.06404185479
    base = {"expected_as": "percent", "expected": ["50", "50"], "test": "binomial"}
    t = parts({"Yes": 16, "No": 4})
    plain = A["goodness_of_fit"](t, base)
    res = A["goodness_of_fit"](t, {**base, "bayes": True})
    assert res["sections"][:2] == plain["sections"] and len(res["sections"]) == 3  # nothing else changes
    s = bf_section(res)
    assert close(s["rows"][0][1], 10.3059216669, 1e-10) and close(s["rows"][1][1], 1 / 10.3059216669, 1e-10) and s["rows"][3][1] == 1 and s["rows"][4][1] == 1
    assert "強い証拠" in s["rows"][2][1] and "Yes" in s["rows"][2][1]
    s = bf_section(A["goodness_of_fit"](t, {**base, "bayes": True, "bf_a": 0.5, "bf_b": "0.5"}))
    assert close(s["rows"][0][1], 8.28203201294, 1e-10)
    s = bf_section(A["goodness_of_fit"](parts({"Yes": 3, "No": 37}), {"expected_as": "number", "expected": ["8", "32"], "test": "binomial", "bayes": True, "bf_a": 2, "bf_b": 3}))
    assert close(s["rows"][0][1], 1.06404185479, 1e-10)
    # only with the binomial test (two rows): the chi-square test and three rows get no Bayes factor
    assert len(A["goodness_of_fit"](t, {**base, "test": "chi2", "bayes": True})["sections"]) == 2
    three = A["goodness_of_fit"](parts({"a": 10, "b": 6, "c": 4}), {"expected_as": "number", "expected": ["8", "8", "4"], "bayes": True})
    assert len(three["sections"]) == 2
    with pytest.raises(TableError):
        A["goodness_of_fit"](t, {**base, "bayes": True, "bf_a": 0})
    edge = A["goodness_of_fit"](t, {"expected_as": "number", "expected": ["20", "0"], "test": "binomial", "bayes": True})
    assert len(edge["sections"]) == 2 and any("Bayes" in n for n in edge["notes"])  # expected proportion 1: not defined


def test_jeffreys_interval_matches_qbeta():
    # qbeta(c(0.025,0.975), 16+0.5, 4+0.5) = 0.591774237483 0.928479947521
    # qbeta(c(0.05,0.95), 3+0.5, 37+0.5)   = 0.0275889236041 0.1661125858035
    # qbeta(c(0.025,0.975), 0+0.5, 12+0.5) = 4.00753100766e-05 1.85305938312e-01  (statsmodels does not move the limit to 0 at k = 0)
    r = A["fraction_of_total"](parts({"Yes": 16, "No": 4}), {"prop_ci": "jeffreys"})
    row = r["sections"][0]["rows"][0]
    assert close(row[3], 0.591774237483, 1e-10) and close(row[4], 0.928479947521, 1e-10)
    assert any("Jeffreys" in n for n in r["notes"]) and any("jeffreys" in m for m in r["methods"]) and any("Brown LD" in x for x in r["references"])
    row = A["fraction_of_total"](parts({"Yes": 3, "No": 37}), {"prop_ci": "jeffreys", "conf": 90})["sections"][0]["rows"][0]
    assert close(row[3], 0.0275889236041, 1e-10) and close(row[4], 0.1661125858035, 1e-10)
    row = A["fraction_of_total"](parts({"Yes": 0, "No": 12}), {"prop_ci": "jeffreys"})["sections"][0]["rows"][0]
    assert close(row[3], 4.00753100766e-05, 1e-9) and close(row[4], 1.85305938312e-01, 1e-10)
    # the other choices are as they were
    w = A["fraction_of_total"](parts({"Yes": 16, "No": 4}), {})["sections"][0]["rows"][0]
    assert w == A["fraction_of_total"](parts({"Yes": 16, "No": 4}), {"prop_ci": "wilson"})["sections"][0]["rows"][0] and not close(w[3], 0.591774237483, 1e-4)
    # sensitivity and specificity of a 2x2 table: the same interval (sensitivity 16/20)
    t22 = {"type": "contingency", "groups": ["Positive", "Negative"], "nrep": 1, "rowLabels": ["Disease", "Healthy"], "values": [[["16"], ["4"]], [["3"], ["37"]]]}
    eff = next(x for x in A["contingency"](t22, {"effects": ["diag"], "prop_ci": "jeffreys"})["sections"] if x["title"] == "効果の大きさ")
    sens = next(r for r in eff["rows"] if r[0] == "感度")
    assert close(sens[2], 0.591774237483, 1e-10) and close(sens[3], 0.928479947521, 1e-10)


NB_CASES_2 = [
    ("two_group", col({"A": X, "B": Y}), {"test": "unpaired_t", "a": "A", "b": "B", "bayes": True, "bf_robust": True, "f_test": False}),
    ("two_group", col({"A": X, "B": YP}), {"test": "paired_t", "a": "A", "b": "B", "bayes": True, "bf_robust": True, "bf_r": 0.4}),
    ("one_sample", col({"A": X, "B": Y}), {"test": "t", "mu": 10, "bayes": True, "bf_robust": True}),
    ("correlation", col({"A": X, "B": YP, "C": GA[:10]}), {"bayes": True, "bf_robust": True, "pairs": "control", "control": "A"}),
    ("goodness_of_fit", PARTS, {"expected_as": "percent", "expected": ["50", "50"], "test": "binomial", "bayes": True}),
    ("goodness_of_fit", PARTS, {"expected_as": "number", "expected": ["12", "8"], "test": "binomial", "bayes": True, "bf_a": 2, "bf_b": 0.5}),
    ("fraction_of_total", PARTS, {"prop_ci": "jeffreys"}),
]


@pytest.mark.parametrize("i", range(len(NB_CASES_2)), ids=lambda i: f"{NB_CASES_2[i][0]}-{i}")
def test_notebook_reproduces_robustness_binomial_and_jeffreys(i):
    kind, table, opt = NB_CASES_2[i]
    assert "statbench" not in nbcode.GENERATORS[kind]("t1", table, opt)
    rep = nbcheck.compare(kind, table, opt)
    assert rep.app_error is None and rep.nb_error is None, f"{rep.app_error} {rep.nb_error}\n{rep.code}"
    mine = [n for n in rep.missing if "Bayes" in n.section or kind in ("goodness_of_fit", "fraction_of_total")]
    assert not mine, "\n".join(map(str, mine)) + "\n" + rep.code
    assert not rep.p_missing
