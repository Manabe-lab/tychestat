"""Data entry formats: X as numbers with errors, dates or elapsed times; Y as mean and error
(error values calculated elsewhere)."""
import contextlib
import io
import json
import warnings

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.oneway import anova_generic

from statbench import column, notebook, plots, rowwise, summary
from statbench.tables import TableError, summary_cells, to_long, x_values

G = {"type": "grouped", "yFormat": "mean_sd_n", "groups": ["A", "B", "C"], "nrep": 3, "rowLabels": ["r1", "r2"],
     "values": [[["10", "2", "5"], ["13", "3", "6"], ["15", "2", "5"]], [["11", "2", "4"], ["12", "2.5", "4"], ["9", "1", "4"]]]}


def test_dates_and_elapsed_times_become_elapsed_x():
    t = {"type": "xy", "xFormat": "dates", "groups": ["A"], "nrep": 1, "rowLabels": ["2026-01-01", "2026-01-08", "2026/01/15", "not a date"],
         "values": [[["1"]], [["2"]], [["3"]], [["4"]]]}
    assert x_values(t) == [0.0, 7.0, 14.0, None]
    assert x_values({**t, "xUnit": "weeks"})[1] == pytest.approx(1.0)
    assert x_values({**t, "xOrigin": "2025-12-31"})[0] == pytest.approx(1.0)
    assert len(to_long(t)) == 3  # the row that is not a date is left out
    e = {"type": "xy", "xFormat": "elapsed", "rowLabels": ["0:00:30", "1:30", "2:00:00", "45"]}
    assert x_values(e) == [pytest.approx(0.5), 90.0, 120.0, 45.0]
    assert x_values({**e, "xUnit": "hours"})[2] == pytest.approx(2.0)


def test_summary_cells_convert_the_error_values():
    sc = summary_cells({**G, "yFormat": "mean_sem_n", "values": [[["10", "1", "4"]]], "groups": ["A"]})
    assert sc.iloc[0]["sd"] == pytest.approx(2.0) and sc.iloc[0]["lo"] == pytest.approx(9.0)
    cv = summary_cells({"type": "grouped", "yFormat": "mean_cv", "groups": ["A"], "nrep": 2, "values": [[["20", "10"]]]})
    assert cv.iloc[0]["sd"] == pytest.approx(2.0)
    ul = summary_cells({"type": "grouped", "yFormat": "mean_ul", "groups": ["A"], "nrep": 3, "values": [[["5", "9", "4"]]]})
    assert (ul.iloc[0]["lo"], ul.iloc[0]["hi"]) == (4.0, 9.0)


def test_values_with_exact_mean_and_sd():
    for n in (2, 3, 7):
        v = summary.values_with(3.5, 1.25, n)
        assert v.mean() == pytest.approx(3.5) and v.std(ddof=1) == pytest.approx(1.25) and len(v) == n


@pytest.mark.parametrize("test,eq", [("unpaired_t", True), ("welch_t", False)])
def test_t_test_from_mean_sd_n_equals_scipy(test, eq):
    res = summary.run(column.two_group, "two_group", G, {"test": test, "a": "A", "b": "B"})
    p = {r[0]: r[1] for r in res["sections"][1]["rows"]}["P 値"]
    assert p == pytest.approx(stats.ttest_ind_from_stats(10, 2, 5, 13, 3, 6, equal_var=eq).pvalue, rel=1e-9)


@pytest.mark.parametrize("test,use_var", [("anova", "equal"), ("welch", "unequal")])
def test_one_way_from_mean_sd_n_equals_statsmodels(test, use_var):
    res = summary.run(column.one_way, "one_way", G, {"test": test, "compare": "none"})
    want = anova_generic(np.array([10, 13, 15.0]), np.array([4, 9, 4.0]), np.array([5, 6, 5]), use_var=use_var).pvalue
    title = "Welch の分散分析" if test == "welch" else "分散分析の要約"
    ps = [r[1] for s in res["sections"] if s["title"] == title for r in s["rows"] if r and r[0] == "P 値"]
    assert ps[0] == pytest.approx(want, rel=1e-8)
    assert not any(s["title"] == "Brown-Forsythe 検定" for s in res["sections"])


def test_multiple_t_from_mean_sd_n():
    t2 = {**G, "groups": ["A", "B"], "values": [r[:2] for r in G["values"]]}
    res = summary.run(rowwise.multiple_t, "multiple_t", t2, {"variance": "row", "decision": "holm-sidak", "level": 0.05})
    assert res["sections"][0]["rows"][1][2] == pytest.approx(stats.ttest_ind_from_stats(11, 2, 4, 12, 2.5, 4).pvalue)


def test_tests_that_need_raw_values_are_refused():
    for kind, fn, opt in [("two_group", column.two_group, {"test": "mann_whitney", "a": "A", "b": "B"}), ("one_way", column.one_way, {"test": "kruskal"}),
                          ("normality", column.normality, {})]:
        with pytest.raises(TableError):
            summary.run(fn, kind, G, opt)
    with pytest.raises(TableError):
        summary.run(column.two_group, "two_group", {**G, "yFormat": "mean_sd", "nrep": 2}, {"test": "unpaired_t", "a": "A", "b": "B"})


@pytest.mark.parametrize("t,spec", [
    (G, {"error": "sem"}), (G, {"style": "line", "error": "ci95"}),
    ({"type": "xy", "yFormat": "mean_ul", "groups": ["A"], "nrep": 3, "rowLabels": ["1", "2"], "values": [[["5", "7", "4"]], [["6", "8", "5"]]]}, {"error": "sd"}),
    ({"type": "xy", "xFormat": "err", "xErr": ["0.2", "0.3"], "groups": ["A"], "nrep": 2, "rowLabels": ["1", "2"], "values": [[["5", "6"]], [["6", "7"]]]}, {"error": "sd"}),
])
def test_graphs_of_entered_errors(t, spec):
    assert plots.render(t, spec, "svg").startswith(b"<?xml")


def test_notebook_runs_tests_from_mean_sd_n():
    project = {"name": "p", "tables": [{"id": "t1", "name": "G", **G}],
               "analyses": [{"id": "a1", "name": "t", "tableId": "t1", "kind": "two_group", "options": {"test": "unpaired_t", "a": "A", "b": "B"}},
                            {"id": "a2", "name": "anova", "tableId": "t1", "kind": "one_way", "options": {"test": "anova", "compare": "all", "method": "tukey"}}],
               "graphs": []}
    nb = notebook.build(project, "test")
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    ns = {}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        exec(code, ns)
    assert "t1_entered" in ns and "t1_a1" in ns and len(ns["t1_a1"]) == 6
