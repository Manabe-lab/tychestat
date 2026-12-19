"""Contingency, parts-of-whole and survival tables.

Checked against R (tests/reference.R, R 4.6: fisher.test, chisq.test, prop.trend.test, binom.test,
prop.test, survival::survfit / survdiff / coxph) and against the worked examples of the Prism 8
Statistics Guide (pages in the comments). The notebook code for each analysis is executed and has
to give the same numbers as the app.
"""
import contextlib
import io
import warnings

import numpy as np
import pytest

from statbench import contingency as C
from statbench import nbcode, plots
from statbench import survival as S


def ap(v, rel=1e-6):
    return pytest.approx(v, rel=rel)


def table(kind, m, rows=None, cols=None):
    return {"type": kind, "groups": cols or [f"c{j}" for j in range(len(m[0]))], "nrep": 1,
            "rowLabels": rows or [f"r{i}" for i in range(len(m))], "values": [[[str(v)] for v in r] for r in m]}


AZT = table("contingency", [[76, 399], [129, 332]], ["AZT", "Placebo"], ["Progress", "No progress"])  # SG p.555
TREND = table("contingency", [[15, 35], [25, 25], [32, 18], [40, 10]])
TA, EA = [5, 8, 8, 12, 15, 20, 22, 30, 31, 40], [1, 1, 0, 1, 0, 1, 1, 0, 1, 1]
TB, EB = [9, 14, 18, 25, 33, 36, 41, 45, 50, 60], [1, 0, 1, 1, 0, 1, 0, 1, 1, 0]
SURV = {"type": "survival", "groups": ["A", "B"], "nrep": 1, "rowLabels": [str(x) for x in TA + TB] + ["0", "7"],
        "values": [[[str(e)], [""]] for e in EA] + [[[""], [str(e)]] for e in EB] + [[["1"], [""]], [["5"], [""]]]}


def main(res):
    return {r[0]: r[1] for r in res["sections"][0]["rows"]}


def effect(res):
    s = [s for s in res["sections"] if s["title"] == "効果の大きさ"][0]
    return {r[0]: r[1:] for r in s["rows"]}


# ---------------------------------------------------------------- contingency
def test_fisher_matches_r():
    assert main(C.contingency(AZT, {"test": "fisher"}))["P 値"] == ap(9.239661011e-06)
    assert main(C.contingency(AZT, {"test": "fisher", "sided": "one"}))["P 値"] == ap(6.250520467e-06)


@pytest.mark.parametrize("test,chi2,p", [("chi2", 19.63833367, 9.357288717e-06), ("yates", 18.94404068, 1.346090809e-05)])
def test_chi_square_matches_r(test, chi2, p):
    r = main(C.contingency(AZT, {"test": test}))
    assert r["P 値"] == ap(p)
    assert r["χ², df"] == f"{chi2:.4g}, 1"
    assert main(C.contingency(AZT, {"test": test, "sided": "one"}))["P 値"] == ap(p / 2)


def test_effect_sizes():
    e = effect(C.contingency(AZT, {"test": "fisher", "effects": ["rr", "or", "diff", "diag"]}))
    rr = e["相対危険度「Progress」: AZT / Placebo"]
    assert rr[0] == ap((76 / 475) / (129 / 461))  # SG p.557: 16% / 28% = 0.57
    assert e["オッズ比"] == [ap(0.4902177925), ap(0.3564605577), ap(0.6741657077)]  # R, Woolf
    assert e["割合の差(寄与危険度)「Progress」: AZT − Placebo"][0] == ap(76 / 475 - 129 / 461)  # SG p.555: 12%
    assert e["感度"][1:] == [ap(0.1297784019), ap(0.1956768317)]  # R prop.test(correct = FALSE) = Wilson
    nnt = e["NNT(差の逆数)"]
    assert nnt[0] == ap(1 / (76 / 475 - 129 / 461))  # SG p.556: 1/0.12 = 8.3


def test_odds_ratio_reproduces_the_prism_guide():
    # SG p.559: Doll & Hill, 688/21 smokers among cases, 650/59 among controls: 2.974 [1.787, 4.950]
    t = table("contingency", [[688, 650], [21, 59]])
    orr = effect(C.contingency(t, {"test": "fisher", "effects": ["or"]}))["オッズ比"]
    assert [round(v, 3) for v in orr] == [2.974, 1.787, 4.949]  # 4.9494 (the guide rounds to 4.950)


def test_koopman_interval_of_the_original_paper():
    # Koopman (1984) Biometrics 40:513, example: 36/40 vs 16/80, 95% CI 2.94 to 7.15
    t = table("contingency", [[36, 4], [16, 64]])
    rr = effect(C.contingency(t, {"test": "fisher", "effects": ["rr"]}))
    lo, hi = list(rr.values())[0][1:]
    assert (round(lo, 2), round(hi, 2)) == (2.94, 7.15)


def test_trend_and_larger_tables():
    r = main(C.contingency(TREND, {"test": "trend"}))
    n = 200  # linear-by-linear = Cochran-Armitage x (N-1)/N
    assert float(r["χ², df"].split(",")[0]) == ap(27.28896104 * (n - 1) / n, rel=1e-3)
    big = C.contingency(TREND, {"test": "fisher"})
    from statbench import rbridge
    if rbridge.capabilities()["base"]:  # Fisher's exact test on any R x C table (R fisher.test)
        assert main(big)["P 値"] == ap(3.35404079632e-06, rel=1e-9)
    else:  # without R: chi-square
        assert main(big)["P 値"] == ap(4.771858704e-06)


def test_bad_counts_are_refused():
    with pytest.raises(C.TableError):
        C.contingency(table("contingency", [[1.5, 2], [3, 4]]), {})
    with pytest.raises(C.TableError):
        C.contingency(table("contingency", [[1, 2], [3, ""]]), {})


# ---------------------------------------------------------------- parts of whole
def test_binomial_test_reproduces_the_prism_guide():
    # SG p.567: 7 of 100 when 20% are expected: one-tailed 0.0002769, two-tailed 0.00061307
    r = main(C.goodness_of_fit(table("parts", [[7], [93]]), {"expected": [20, 80]}))
    assert r["P 値(片側)"] == ap(0.0002769869007)
    assert r["P 値(両側)"] == ap(0.0006130740623)


def test_chi_square_goodness_of_fit_mendel():
    t = table("parts", [[315], [108], [101], [32]])
    r = main(C.goodness_of_fit(t, {"expected": [56.25, 18.75, 18.75, 6.25], "expected_as": "percent"}))
    assert r["P 値"] == ap(0.9254258951)  # SG p.566: P = 0.93
    with pytest.raises(C.TableError):
        C.goodness_of_fit(t, {"expected": [50, 20, 20, 5]})  # does not add up to the observed total


def test_fraction_of_total():
    t = table("parts", [[6], [79]])
    rows = C.fraction_of_total(t, {"prop_ci": "clopper"})["sections"][0]["rows"]
    assert rows[0][2:] == [ap(6 / 85), ap(0.02634393035), ap(0.1473334588)]  # SG p.541: 0.0706, 0.0263 to 0.1473
    pct = C.fraction_of_total(table("parts", [[1, 3], [3, 1]]), {"divide": "row", "display": "percent", "ci": False})
    assert pct["sections"][0]["rows"][0][2] == ap(25) and pct["sections"][1]["rows"][0][2] == ap(75)


# ---------------------------------------------------------------- survival
def test_kaplan_meier_matches_r():
    res = S.survival(SURV, {})
    a = [s for s in res["sections"] if s["title"] == "A" and s.get("tab")][0]["rows"]
    surv = [r[1] / 100 for r in a[1:]]
    assert surv == [ap(v) for v in [0.9, 0.8, 0.6857142857, 0.6857142857, 0.5485714286, 0.4114285714, 0.4114285714, 0.2057142857, 0]]
    assert [r[2] / 100 for r in a[1:-1]] == [ap(v) for v in [0.4730092714, 0.4086907816, 0.3045850742, 0.3045850742, 0.187255954, 0.1025110703, 0.1025110703, 0.01225896299]]
    assert [r[3] / 100 for r in a[1:-1]] == [ap(v) for v in [0.9852813934, 0.9458726458, 0.887148495, 0.887148495, 0.806377491, 0.7073126519, 0.7073126519, 0.5666119701]]
    assert a[-1][2] is None  # no interval once survival is zero (R: NA)


def test_survival_comparison_matches_r():
    res = S.survival(SURV, {})
    lr = {r[0]: r[1] for r in res["sections"][0]["rows"]}
    assert lr["χ²"] == ap(4.000544244) and lr["P 値"] == ap(0.04548557427)
    hr = [s for s in res["sections"] if s["title"].startswith("ハザード比")][0]["rows"]
    assert hr[1][1:] == [ap(0.293283596), ap(0.08265843815), ap(1.040610851)]  # B / A, coxph(ties = "breslow")
    med = {r[0]: r[1] for r in [s for s in res["sections"] if s["title"] == "生存期間の中央値"][0]["rows"]}
    assert med == {"A": 22.0, "B": 45.0}
    n = {r[0]: r[1:] for r in [s for s in res["sections"] if s["title"] == "解析したデータ"][0]["rows"]}
    assert n["A"] == [10, 7, 3]  # the X = 0 row and the row with code 5 are ignored
    assert any("2 個の値を除きました" in x for x in res["notes"])


# ---------------------------------------------------------------- graphs
@pytest.mark.parametrize("t,spec", [(AZT, {"error": "none"}), (SURV, {"survError": "ci"}), (table("parts", [[3], [5], [2]]), {"donut": True, "pieLabels": "both"})])
def test_graphs_draw(t, spec):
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


@pytest.mark.parametrize("t,opt", [(AZT, {"test": "fisher"}), (AZT, {"test": "fisher", "sided": "one"}), (AZT, {"test": "yates"}),
                                   (AZT, {"test": "chi2", "sided": "one"}), (TREND, {"test": "trend"}), (TREND, {"test": "fisher"}),
                                   (AZT, {"test": "fisher", "effects": ["rr", "or", "diff", "diag"], "or_ci": "exact", "rr_ci": "katz"})])
def test_contingency_code(t, opt):
    ns, text = run("contingency", t, opt)
    assert ns["p_value"] == ap(main(C.contingency(t, opt))["P 値"], rel=1e-9)
    if opt.get("effects"):
        assert "relative risk" in text and "odds ratio" in text and "sensitivity" in text


def test_parts_code():
    t = table("parts", [[7], [93]])
    ns, _ = run("goodness_of_fit", t, {"expected": [20, 80]})
    assert ns["p_value"] == ap(0.0006130740623)
    t4 = table("parts", [[315], [108], [101], [32]])
    ns, _ = run("goodness_of_fit", t4, {"expected": [56.25, 18.75, 18.75, 6.25], "expected_as": "percent"})
    assert ns["p_value"] == ap(0.9254258951)
    t2 = table("parts", [[6, 1], [79, 3]])
    for opt in ({"prop_ci": "clopper"}, {"divide": "row", "display": "percent"}, {"divide": "grand"}):
        ns, _ = run("fraction_of_total", t2, opt)
        app = C.fraction_of_total(t2, opt)["sections"]
        assert ns["fraction"].iloc[0, 0] == ap(app[0]["rows"][0][2])
        assert ns["ci_lower"].iloc[1, 1] == ap(app[1]["rows"][1][3])


def test_survival_code():
    ns, text = run("survival", SURV, {})
    assert ns["p_logrank"] == ap(0.04548557427)
    assert ns["hr"] == ap(1 / 0.293283596)
    assert "median survival = 22.0" in text
