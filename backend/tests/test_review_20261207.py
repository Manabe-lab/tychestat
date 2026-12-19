"""Defects found by the review of 2026-12-07 and the rules taken from Prism's
Curve Fitting Guide for Strict convergence and unstable parameters."""
import warnings

import numpy as np
import pytest
from lmfit import Model

from statbench import correlation, lang, multivar, xy
from statbench.tables import TableError


@pytest.fixture(autouse=True)
def _english():
    lang.set("en")
    yield
    lang.set("ja")


def _mv(cols: dict) -> dict:
    names = list(cols)
    n = len(cols[names[0]])
    return {"type": "multivar", "groups": names, "nrep": 1,
            "values": [[[v if isinstance(v, str) else repr(float(v))] for v in (cols[c][i] for c in names)] for i in range(n)]}


def _xy(x, y) -> dict:
    return {"type": "xy", "groups": ["Y"], "nrep": 1, "rowLabels": [repr(float(v)) for v in x], "values": [[[repr(float(v))]] for v in y]}


# ------------------------------------------------------------------------------- nonlinear regression
def test_strict_uses_prisms_published_threshold():
    """Prism Curve Fitting Guide, "Method tab": Strict = sum-of-squares changes by less than 0.00000001% (1e-10)."""
    assert xy.FIT_KWS["strict"]["ftol"] == 1e-10 and xy.FIT_KWS["strict"]["xtol"] == 1e-10
    assert xy.FIT_KWS["medium"] == {}  # lmfit's defaults: saved analyses keep their results


def test_unstable_threshold_is_10_over_sqrt_epsilon():
    assert xy.UNSTABLE_CONDITION == pytest.approx(10 / np.sqrt(2.220446049250313e-16))
    assert 6.7e8 < xy.UNSTABLE_CONDITION < 6.72e8  # "about 670 million" in Prism's guide


def _fit(func, x, y, **start):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Model(func, independent_vars=["x"]).fit(y, x=x, **start)


def test_redundant_parameter_is_unstable_although_its_se_is_small():
    """y = a + b + c*x: a and b cannot be told apart. The old rule (SE > 1000 x |value|) could miss this."""
    x = np.arange(10.0)
    y = 3 + 2 * x + np.random.default_rng(0).normal(0, 0.1, 10)
    res = _fit(lambda x, a, b, c: a + b + c * x, x, y, a=1, b=1, c=1)
    bad = xy._unstable(res, x)
    assert len(bad) == 1 and bad[0] in ("a", "b")


def test_well_determined_parameter_near_zero_is_not_unstable():
    """A well determined intercept that happens to be near 0 has SE >> |value| but a well conditioned Hessian."""
    x = np.arange(20.0)
    y = 1e-6 + 2 * x + np.random.default_rng(1).normal(0, 0.05, 20)
    res = _fit(lambda x, a, c: a + c * x, x, y, a=1, c=1)
    assert res.params["a"].stderr > 1000 * abs(res.params["a"].value) or abs(res.params["a"].value) < 0.1
    assert xy._unstable(res, x) == []


def test_units_of_the_parameters_do_not_make_them_unstable():
    """Michaelis-Menten with Vmax ~ 2000 and Km ~ 1e-6: the unscaled Hessian is ill conditioned from the units alone."""
    rng = np.random.default_rng(0)
    x = np.array([1e-7, 2e-7, 5e-7, 1e-6, 2e-6, 5e-6, 1e-5])
    y = 2000 * x / (1e-6 + x) * (1 + rng.normal(0, 0.02, 7))
    res = xy.nonlinear(_xy(x, y), {"model": "mm"})
    assert not any("unstable" in n for n in res["notes"])


def test_plateau_near_zero_is_not_reported_unstable():
    rng = np.random.default_rng(0)
    x = np.arange(0, 10.0)
    y = 5 * np.exp(-0.5 * x) + rng.normal(0, 0.05, 10)
    res = xy.nonlinear(_xy(x, y), {"model": "decay1"})
    assert not any("unstable" in n for n in res["notes"])


def test_initial_value_that_is_not_a_number_is_explained():
    x = np.arange(0, 10.0)
    with pytest.raises(TableError, match="not a number"):
        xy.nonlinear(_xy(x, 5 * np.exp(-0.5 * x) + 0.01 * x), {"model": "decay1", "initial": {"K": "abc"}})


# ------------------------------------------------------------------------------- multiple regression
def test_regression_with_variables_of_very_different_size_names_the_units():
    """Independent predictors (condition number ~20 once scaled) whose sizes differ by 1e16: statsmodels' rank test
    fails from the units alone. The message must say so, not call the variables linearly dependent."""
    rng = np.random.default_rng(1)
    n = 30
    x1, x2 = rng.normal(5e7, 1e7, n), rng.normal(5e-9, 1e-9, n)
    y = 2e-7 * x1 + 3e8 * x2 + rng.normal(0, 1, n)
    with pytest.raises(TableError, match="differ too much in size") as e:
        correlation.multiple_regression(_mv({"y": y, "x1": x1, "x2": x2}), {"y": "y"})
    assert "not linearly dependent" in str(e.value) and "'x1'" in str(e.value) and "'x2'" in str(e.value)
    # the same data in sensible units is analysed
    res = correlation.multiple_regression(_mv({"y": y, "x1": x1 / 1e7, "x2": x2 * 1e9}), {"y": "y"})
    assert res["sections"][0]["rows"][1][1] == pytest.approx(2.0, abs=1.0)


def test_regression_with_a_redundant_variable_says_linearly_dependent():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 20), rng.normal(0, 1, 20)
    with pytest.raises(TableError, match="linearly dependent"):
        correlation.multiple_regression(_mv({"y": a + rng.normal(0, 1, 20), "a": a, "b": b, "c": a + b}), {"y": "y"})


# ------------------------------------------------------------------------------- multifactor ANOVA
def _two_factor(skip=None):
    rng = np.random.default_rng(3)
    rows = [(rng.normal(10 + 2 * (a == "Q") + "UVW".index(b), 1), a, b) for a in "PQ" for b in "UVW" for _ in range(3) if (a, b) != skip]
    return _mv({"y": [r[0] for r in rows], "A": [r[1] for r in rows], "B": [r[2] for r in rows]})


def test_multifactor_anova_refuses_an_empty_cell_with_the_interaction():
    """Before 2026-12-07 this returned a table with the wrong df for A x B (2 instead of 1) without a word."""
    with pytest.raises(TableError, match="empty cell"):
        multivar.multifactor_anova(_two_factor(skip=("Q", "W")), {"y": "y", "factors": ["A", "B"], "interactions": 2})


def test_multifactor_anova_main_effects_with_an_empty_cell_and_complete_data_still_run():
    r = multivar.multifactor_anova(_two_factor(skip=("Q", "W")), {"y": "y", "factors": ["A", "B"], "interactions": 1})
    assert [row[2] for row in r["sections"][0]["rows"]] == [1, 2, 11]
    r = multivar.multifactor_anova(_two_factor(), {"y": "y", "factors": ["A", "B"], "interactions": 2})
    assert [row[2] for row in r["sections"][0]["rows"]] == [1, 2, 2, 12]


# ------------------------------------------------------------------------------- Fisher's exact test, R x C
def test_rxc_fisher_too_large_falls_back_to_chi_square_with_the_reason(monkeypatch):
    """A 4 x 5 table with ~30 per cell: R's fisher.test ran 260 s and then failed (FEXACT workspace), so the user
    waited minutes for an error. Now it stops after a limit and the chi-square test is reported with the reason."""
    from statbench import contingency, rbridge
    if not rbridge.capabilities()["base"]:
        pytest.skip("needs R")
    monkeypatch.setattr(contingency, "FISHER_RXC_SECONDS", 3)
    m = np.random.default_rng(1).poisson(30, size=(4, 5))
    t = {"type": "contingency", "groups": [f"c{j}" for j in range(5)], "nrep": 1, "rowLabels": [f"r{i}" for i in range(4)],
         "values": [[[str(int(v))] for v in row] for row in m]}
    res = contingency.contingency(t, {"test": "fisher"})
    assert any("too large for Fisher's exact test" in n for n in res["notes"])
    assert any("Chi-square" in str(r) for s in res["sections"] for r in s["rows"])


# ------------------------------------------------------------------------------- median survival, as R survfit
def _surv(times, events):
    return {"type": "survival", "groups": ["A"], "nrep": 1, "rowLabels": [repr(float(t)) for t in times], "values": [[[str(e)]] for e in events]}


@pytest.mark.parametrize("times, events, median, lower, upper, open_ended", [
    # R 4.6, survival: summary(survfit(Surv(t, e) ~ 1, conf.type = "log-log"))$table[c("median", "0.95LCL", "0.95UCL")]
    ([1, 2, 3, 4], [1, 1, 0, 0], 2.0, 1.0, None, True),          # 50% from time 2 to the end of follow-up
    ([1, 2, 3, 4, 5, 6], [1, 1, 1, 0, 0, 0], 3.0, 1.0, None, True),
    ([1, 2, 3, 4], [1, 1, 1, 1], 2.5, 1.0, None, False),         # survival reaches 0: no upper limit
    ([5, 6, 7, 8, 9, 10, 11, 12], [1, 0, 1, 1, 0, 1, 1, 0], 10.0, 5.0, None, False),
    ([2, 4, 6, 8], [1, 1, 1, 1], 5.0, 2.0, None, False),
])
def test_median_survival_edges_match_r_survfit(times, events, median, lower, upper, open_ended):
    from statbench import survival
    res = survival.survival(_surv(times, events), {})
    row = next(s for s in res["sections"] if s["title"] == "Median survival")["rows"][0]
    assert row[1] == pytest.approx(median) and row[2] == pytest.approx(lower)
    assert (row[3] == pytest.approx(upper)) if upper is not None else isinstance(row[3], str)
    assert any("true median may be later" in n for n in res["notes"]) == open_ended


def test_screen_files_are_revalidated_by_the_browser():
    from fastapi.testclient import TestClient
    from statbench.server import app
    c = TestClient(app)
    r = c.get("/app.js")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    again = c.get("/app.js", headers={"If-None-Match": r.headers["etag"]})
    assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"
    assert c.get("/").headers["cache-control"] == "no-cache"
