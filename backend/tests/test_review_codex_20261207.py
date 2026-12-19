"""Defects found by an outside review on 2026-12-07 (each reproduced before the fix)."""
import copy

import numpy as np
import pytest

from statbench import column, contingency, derive, grouped, lang, multivar, rowwise, summary
from statbench import nested as NE
from statbench.tables import TableError
from tests.test_analyses_more import NESTED

@pytest.fixture(autouse=True)
def english():
    lang.set("en")
    yield
    lang.set("ja")


SUMMARY2 = {"type": "grouped", "yFormat": "mean_sd_n", "groups": ["A", "B"], "nrep": 3, "rowLabels": ["r1"],
            "values": [[["10", "1", "5"], ["11", "1.2", "5"]]]}


@pytest.mark.parametrize("test", ["paired", "ratio", "mw", "ks", "wilcoxon"])
def test_mean_sd_n_refuses_row_tests_that_need_the_values(test):
    with pytest.raises(TableError, match="mean, SD and N"):
        summary.run(rowwise.multiple_t, "multiple_t", SUMMARY2, {"test": test})
    assert summary.run(rowwise.multiple_t, "multiple_t", SUMMARY2, {})["comparisons"][0]["p"] == pytest.approx(0.192074, abs=1e-6)


def test_mean_sd_n_refuses_lognormal_anova():
    t = {"type": "grouped", "yFormat": "mean_sd_n", "groups": ["A", "B", "C"], "nrep": 3, "rowLabels": ["r1"], "values": [[["10", "2", "5"]] * 3]}
    with pytest.raises(TableError, match="raw values"):
        summary.run(column.one_way, "one_way", t, {"lognormal": True})
    summary.run(column.one_way, "one_way", t, {})


@pytest.mark.parametrize("kind", sorted(derive.DERIVE))
def test_tables_of_mean_and_error_are_not_recomputed(kind):
    t = {"type": "grouped", "yFormat": "mean_sd_n", "groups": ["A"], "nrep": 3, "rowLabels": ["r1"], "values": [[["10", "2", "5"]]]}
    with pytest.raises(TableError, match="mean and error"):
        derive.derive(t, kind, {"y_func": "k_times", "k": 2})


def _nested_p(table):
    res = NE.nested(table, {"drop_zero": True})
    return [r[1] for r in res["sections"][0]["rows"] if r[0] in ("P 値", "P value")][0]


def test_nested_zero_variance_does_not_depend_on_the_units():
    small = copy.deepcopy(NESTED)
    small["values"] = [[[repr(float(v) * 1e-5) if str(v).strip() else v for v in cell] for cell in row] for row in small["values"]]
    assert _nested_p(NESTED) == pytest.approx(0.14769, abs=1e-5)
    assert _nested_p(small) == pytest.approx(_nested_p(NESTED), rel=1e-6)


def test_two_way_main_effects_refuses_confounded_rows_and_columns():
    t = {"type": "grouped", "groups": ["c1", "c2"], "nrep": 3, "rowLabels": ["r1", "r2"],
         "values": [[["1", "2", "3"], ["", "", ""]], [["", "", ""], ["7", "8", "9"]]]}
    with pytest.raises(TableError, match="cannot be told apart"):
        grouped.two_way_anova(t, {"model": "main"})
    # one empty cell out of four still runs with main effects only
    t["values"][0][1] = ["4", "5", "6"]
    grouped.two_way_anova(t, {"model": "main"})


def test_poisson_regression_refuses_a_duplicated_predictor():
    y = [1, 3, 2, 6, 7, 9, 12, 11]
    t = {"type": "multiple", "groups": ["y", "x1", "x2"], "nrep": 1, "values": [[[str(v)], [str(i)], [str(i)]] for i, v in enumerate(y)]}
    with pytest.raises(TableError, match="linearly dependent"):
        multivar.poisson_regression(t, {"y": "y", "x": ["x1", "x2"]})
    multivar.poisson_regression(t, {"y": "y", "x": ["x1"]})


def test_trend_test_uses_the_counts_as_entered_when_a_cell_is_zero():
    t = {"type": "contingency", "groups": ["a", "b"], "nrep": 1, "rowLabels": ["1", "2", "3"], "values": [[["0"], ["4"]], [["2"], ["2"]], [["4"], ["0"]]]}
    rows = contingency.contingency(t, {"test": "trend"})["sections"][0]["rows"]
    p = [r[1] for r in rows if r[0] in ("P 値", "P value")][0]
    # R: prop.trend.test(c(0,2,4), c(4,4,4)) -> X-squared = 8; the linear-by-linear statistic is (N-1)/N = 11/12 of it
    from scipy import stats
    assert p == pytest.approx(stats.chi2.sf(8 * 11 / 12, 1), rel=1e-9)
    assert p == pytest.approx(0.0067687, abs=1e-7)


# ---------------------------------------------------------------- second list of the same review (items 8, 11-15)
def _col(names, rows, kind="column"):
    return {"type": kind, "groups": names, "nrep": 1, "values": [[[str(v)] for v in row] for row in rows]}


def test_roc_threshold_sign_when_low_values_are_abnormal():
    from statbench import colmore
    rows = colmore.roc(_col(["A", "B"], [(3, 1), (4, 2), (5, 4)]), {"n_boot": 99})["sections"][1]["rows"]
    assert rows[0][0] == "≤ 1" and rows[0][1] == pytest.approx(100 / 3)  # one patient of three has a value of 1 or less


def test_numeric_group_names_are_not_merged():
    t = _col(["g", "y"], [(1000001, 2), (1000002, 8), (1000003, 20), (2.5, 1)], "multiple")
    assert multivar.mv_to_column(t, {"group": "g", "y": "y"})["groups"] == ["1000001", "1000002", "1000003", "2.5"]  # in the order they first appear


def test_row_t_test_reports_the_se_when_the_difference_is_zero():
    t = {"type": "grouped", "groups": ["A", "B"], "nrep": 2, "values": [[["1", "3"], ["1", "3"]], [["1", "3"], ["2", "6"]]]}
    rows = rowwise.multiple_t(t, {})["sections"][0]["rows"]
    assert rows[0][6] == pytest.approx(np.sqrt(2)) and rows[0][5] == 0
    assert rows[1][6] == pytest.approx(np.sqrt((2 + 8) / 2))  # sqrt(sp² (1/2 + 1/2)), sp² = (2 + 8) / 2


def test_computed_tables_keep_small_values():
    out = derive.derive(_col(["Y"], [(1e-13,), (2e-13,), (0.1 + 0.2,)]), "transform", {"y_func": "k_times", "k": 1})
    assert out["values"] == [[["1e-13"]], [["2e-13"]], [["0.3"]]]


def test_notebook_one_way_matches_the_app_on_large_values():
    from statbench import column as C
    from test_nist_strd import _anova_cert, _anova_groups, _column_table
    from test_notebook_code import run
    t = _column_table(_anova_groups("SmLs07"))
    ns, _ = run("one_way", t, {})
    app = [r[1] for r in C.one_way(t, {})["sections"][0]["rows"] if r[0] == "F"][0]
    assert ns["anova"].iloc[0]["F"] == pytest.approx(app, rel=1e-12)
    assert app == pytest.approx(_anova_cert("SmLs07")["F"], rel=1e-4)


@pytest.mark.parametrize("origin", [0, 10 ** 9, -10 ** 12])
def test_linear_regression_does_not_depend_on_the_origin_of_x(origin):
    from statbench import xy
    from test_notebook_code import run
    t = _col(["Y"], [(2,), (4,), (5,), (8,), (11,)], "xy")
    t["rowLabels"] = [str(origin + i) for i in range(5)]
    r = {row[0]: row[1] for row in xy.linear_regression(t, {})["sections"][0]["rows"]}
    # R: summary(lm(c(2,4,5,8,11) ~ I(0:4))): slope 2.2 (SE 0.2309401), intercept 1.6 (SE 0.5656854), R² 0.9680
    assert r["Slope"] == pytest.approx(2.2, rel=1e-9) and r["Slope: Std. Error"] == pytest.approx(0.2309401, rel=1e-6)
    assert r["R squared"] == pytest.approx(0.96800, abs=1e-5)
    assert r["Y-intercept"] == pytest.approx(1.6 - 2.2 * origin, rel=1e-9, abs=1e-6)
    if origin == 0:
        assert r["Y-intercept: Std. Error"] == pytest.approx(0.5656854, rel=1e-6)
    ns, _ = run("linear_regression", t, {})
    assert ns["fits"]["Y"]["slope"] == pytest.approx(r["Slope"], rel=1e-12)
    assert ns["fits"]["Y"]["intercept"] == pytest.approx(r["Y-intercept"], rel=1e-12)


def test_one_tailed_mann_whitney_is_the_one_sided_test_not_half_the_two_tailed_p():
    # R: wilcox.test(c(1,4), c(2,3), alternative="greater", exact=TRUE) -> 0.6667 (two-tailed 1, half of it 0.5)
    res = column.two_group(_col(["A", "B"], [(1, 2), (4, 3)]), {"test": "mann_whitney", "tails": "one"})
    assert res["comparisons"][0]["p"] == pytest.approx(4 / 6)
    assert any("direction the data went" in n for n in res["notes"])
    # where the two-tailed P is not capped the result is half of it, as before
    # R: wilcox.test(c(1.1,2.2,3.5,4.1,9), c(3,5.5,6,7.2,8,10), alternative="less", exact=TRUE) -> 0.08874459; two-sided 0.1774892
    t = {"type": "column", "groups": ["A", "B"], "nrep": 1,
         "values": [[[a], [b]] for a, b in zip(["1.1", "2.2", "3.5", "4.1", "9", ""], ["3", "5.5", "6", "7.2", "8", "10"])]}
    one = column.two_group(t, {"test": "mann_whitney", "tails": "one"})["comparisons"][0]["p"]
    two = column.two_group(t, {"test": "mann_whitney"})["comparisons"][0]["p"]
    assert one == pytest.approx(0.08874459, rel=1e-6) and two == pytest.approx(0.1774892, rel=1e-6)
    from test_notebook_code import run
    ns, _ = run("two_group", _col(["A", "B"], [(1, 2), (4, 3)]), {"test": "mann_whitney", "tails": "one", "a": "A", "b": "B"})
    assert ns["p_value"] == pytest.approx(4 / 6)


def test_logistic_regression_does_not_depend_on_the_units_of_x():
    from statbench import correlation
    y = [0, 0, 0, 1, 0, 1, 1, 1]
    for factor in (1, 0.01, 1e-4):
        t = _col(["y", "x"], [(v, x * factor) for v, x in zip(y, [0, 0, 0, 0, 1, 1, 1, 1])], "multiple")
        rows = correlation.logistic_regression(t, {"y": "y", "x": ["x"]})["sections"][0]["rows"]
        # R: glm(y ~ x, binomial) with x in {0, 1}: slope 2.197225, SE 1.632993, P 0.1784574
        assert rows[1][1] == pytest.approx(2.197225 / factor, rel=1e-5) and rows[1][2] == pytest.approx(1.632993 / factor, rel=1e-5)
        assert rows[1][5] == pytest.approx(0.1784574, rel=1e-5)
    # complete separation is still refused, in any units
    for factor in (1, 100):
        t = _col(["y", "x"], [(v, x * factor) for v, x in zip([0, 0, 0, 0, 1, 1, 1, 1], [1, 2, 3, 4, 5, 6, 7, 8])], "multiple")
        with pytest.raises(TableError, match="separation"):
            correlation.logistic_regression(t, {"y": "y", "x": ["x"]})


# ---------------------------------------------------------------- stress test of the same review (2026-12-07)
def _p_values(res):
    import nbcheck
    return [n.value for n in nbcheck.app_numbers(res) if n.is_p and not n.from_text]


def _plus(table, k):
    return {**table, "values": [[[repr(float(v) + k) if str(v).strip() else v for v in cell] for cell in row] for row in table["values"]]}


R_TWO_WAY = {"r": 0.0001473192049, "c": 0.3674652711, "r:c": 0.1692468711}
UNBALANCED = {"type": "grouped", "groups": ["c1", "c2", "c3"], "nrep": 4, "rowLabels": ["r1", "r2"],
              "values": [[["3", "5", "4", ""], ["7", "9", "", ""], ["2", "6", "5", "8"]],
                         [["9", "12", "10", "14"], ["8", "13", "11", ""], ["15", "11", "", ""]]]}


@pytest.mark.parametrize("offset", [1e6, 1e9, 1e12, 1e15])
@pytest.mark.parametrize("opt", [{}, {"ss_type": 2}, {"model": "main"}, {"compare": "within_rows", "method": "bonferroni"}])
def test_two_way_anova_does_not_depend_on_the_level_of_the_values(offset, opt):
    """Whole numbers plus 10^15 are still exact in double precision: every P value must stay the same."""
    base = _p_values(grouped.two_way_anova(UNBALANCED, opt))
    moved = _p_values(grouped.two_way_anova(_plus(UNBALANCED, offset), opt))
    assert len(base) >= 2 and moved == pytest.approx(base, rel=1e-6)


def test_two_way_anova_reference_values_of_the_unbalanced_table():
    # R: car::Anova(lm(y ~ r * c, contrasts = list(r = contr.sum, c = contr.sum)), type = 3)
    rows = {r[0]: r for r in grouped.two_way_anova(UNBALANCED, {})["sections"][1]["rows"]}
    assert rows["Row Factor"][-1] == pytest.approx(R_TWO_WAY["r"], rel=1e-6)
    assert rows["Column Factor"][-1] == pytest.approx(R_TWO_WAY["c"], rel=1e-6)
    assert rows["Interaction"][-1] == pytest.approx(R_TWO_WAY["r:c"], rel=1e-6)


@pytest.mark.parametrize("offset", [1e9, 1e12])
def test_nested_three_way_and_multifactor_do_not_depend_on_the_level(offset):
    from statbench import nested as N
    from test_analyses_more import THREE
    assert _p_values(N.nested(_plus(NESTED, offset), {})) == pytest.approx(_p_values(N.nested(NESTED, {})), rel=1e-5)
    three = {**THREE, "values": [[[v if v is not None else "" for v in cell] for cell in row] for row in THREE["values"]]}
    assert _p_values(N.three_way(_plus(three, offset), {})) == pytest.approx(_p_values(N.three_way(three, {})), rel=1e-6)


def test_median_survival_without_a_lower_limit_says_undefined():
    from statbench import survival
    # R: survfit(Surv(c(1, 1), c(0, 0)) ~ 1, conf.type = "log-log") -> median NA, limits NA NA
    t = {"type": "survival", "groups": ["A"], "nrep": 1, "rowLabels": ["1", "1"], "values": [[["0"]], [["0"]]]}
    row = [s for s in survival.survival(t, {})["sections"] if s["title"] == "Median survival"][0]["rows"][0]
    assert row[1:] == ["Undefined", "Undefined", "+infinity (undefined)"]


def test_nonlinear_fit_that_overflows_gives_a_message_not_a_crash():
    from statbench import xy
    from test_nist_strd import _data_tokens
    tok = _data_tokens("BoxBOD")
    t = {"type": "xy", "groups": ["y"], "nrep": 1, "rowLabels": [r[1] for r in tok], "values": [[[r[0]]] for r in tok]}
    opt = {"model": "assoc1", "fixed": {"Y0": 0}, "initial": {"Plateau": 2.1380940889, "K": 0.27361874271}, "convergence": "strict"}
    try:
        res = xy.nonlinear(t, opt)
    except TableError as e:
        assert "initial values" in str(e)
    else:  # or it converges; then the result must be the certified fit or carry a warning
        rss = [r[1] for r in res["sections"][1]["rows"] if r[0] == "Sum of Squares"][0]
        assert rss == pytest.approx(1168.0088766, rel=1e-6) or any("unstable" in n for n in res["notes"])


def test_one_tailed_wilcoxon_is_the_one_sided_test_not_half_the_two_tailed_p():
    from statbench import colmore
    from test_notebook_code import run

    def p_of(res):
        return next(r[1] for s in res["sections"] for r in s["rows"] if r[0] == "P value")

    # R: wilcox.test(c(2,1,1,9), c(1,3,4,5), paired=TRUE, exact=TRUE): two-sided 1; "less" and "greater" both 0.5625
    t = _col(["A", "B"], list(zip([2, 1, 1, 9], [1, 3, 4, 5])))
    assert p_of(column.two_group(t, {"test": "wilcoxon", "tails": "one"})) == pytest.approx(0.5625)
    assert p_of(column.two_group(t, {"test": "wilcoxon"})) == pytest.approx(1.0)
    ns, _ = run("two_group", t, {"test": "wilcoxon", "tails": "one", "a": "A", "b": "B"})
    assert ns["p_value"] == pytest.approx(0.5625)
    # where the two-tailed P is not capped the result is half of it, as before. R: two-sided 0.03125, "less" 0.015625
    t = _col(["A", "B"], list(zip([1.5, 2.9, 4.2, 6.1, 3.3, 8.8, 7.4], [2.1, 4.4, 4.0, 9.9, 5.6, 9.1, 12.3])))
    assert p_of(column.two_group(t, {"test": "wilcoxon", "tails": "one"})) == pytest.approx(0.015625)
    assert p_of(column.two_group(t, {"test": "wilcoxon"})) == pytest.approx(0.03125)
    # one sample. R: wilcox.test(c(4,7,8,11), mu=7.5, exact=TRUE): two-sided 1; one-sided 0.625
    t = _col(["V"], [(4,), (7,), (8,), (11,)])
    res = colmore.one_sample(t, {"test": "wilcoxon", "mu": 7.5, "tails": "one"})
    assert p_of(res) == pytest.approx(0.625) and any("direction the data went" in n for n in res["notes"])
    ns, _ = run("one_sample", t, {"test": "wilcoxon", "mu": 7.5, "tails": "one"})
    assert ns["result"]["P"][0] == pytest.approx(0.625)


def test_nonlinear_fit_says_when_the_automatic_initial_values_give_a_better_fit():
    from statbench import xy
    # NIST BoxBOD, y = b1 (1 - exp(-b2 x)); certified residual sum of squares 1168.0088766
    X, Y = [1, 2, 3, 5, 7, 10], [109, 149, 149, 191, 213, 224]
    t = {"type": "xy", "groups": ["Y"], "nrep": 1, "rowLabels": [str(v) for v in X], "values": [[[str(v)]] for v in Y]}

    def fit(initial):
        res = xy.nonlinear(t, {"model": "assoc1", "fixed": {"Y0": 0}, "initial": initial})
        ss = next(r[1] for r in res["sections"][1]["rows"] if r[0] == "Sum of Squares")
        return ss, [n for n in res["notes"] if "automatic initial values" in n]

    ss, said = fit({"Plateau": 21380.94, "K": 0.0547})  # stops at a far worse solution and reports convergence
    assert ss == pytest.approx(25055.93, rel=1e-5)      # the reported fit is still the one from the values entered
    assert len(said) == 1 and "from 25055.9 to 1168.01" in said[0] and "95.34%" in said[0]
    ss, said = fit({"Plateau": 100, "K": 0.75})         # NIST start 2: reaches the certified solution
    assert ss == pytest.approx(1168.0088766, rel=1e-7) and not said
    assert not fit({})[1]


def test_nonlinear_better_fit_threshold_is_a_tenth_of_a_percent_inclusive():
    from statbench import xy
    assert xy.BETTER_FIT == 1e-3
    assert xy.improvement(1000.0, 999.001) is None                      # just short of 0.1%
    assert xy.improvement(1000.0, 999.0) == pytest.approx(0.001)        # exactly 0.1%
    assert xy.improvement(1000.0, 998.999) == pytest.approx(0.001001)   # just beyond
    assert xy.improvement(1000.0, 1000.0) is None and xy.improvement(1000.0, 1200.0) is None  # no better, or worse
    assert xy.improvement(0.0, 0.0) is None and xy.improvement(float("nan"), 1.0) is None and xy.improvement(1.0, float("inf")) is None
