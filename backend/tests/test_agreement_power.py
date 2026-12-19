"""Agreement (ICC, Cohen's kappa, Fleiss' kappa), sample size and power, and the methods paragraph.

Reference values come from R 4.6.0 (psych 2.6.9, irr 0.85, vcd 1.4-14, pwr 1.3-0); the R code is next to each
value. All data are public textbook examples or made up for the test.
"""
import json

import numpy as np
import pytest

import nbcheck
from statbench import agreement, lang, methods_text, nbcode, notebook, power, server
from statbench.tables import TableError


def col(rows, names):
    return {"type": "column", "groups": names, "nrep": 1, "rowLabels": [], "values": [[[None if v is None else str(v)] for v in row] for row in rows]}


def rows_of(res, i=0):
    return {r[0]: r[1:] for r in res["sections"][i]["rows"]}


# Shrout & Fleiss (1979) Table 2: six targets rated by four judges
SF = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
# R: sf <- matrix(c(9,2,5,8, 6,1,3,2, 8,4,6,8, 7,1,2,6, 10,5,6,9, 6,2,4,7), ncol=4, byrow=TRUE)
#    psych::ICC(sf, lmer=FALSE)$results[, c("ICC","F","df1","df2","p","lower bound","upper bound")]
R_ICC = {
    "ICC(1,1)": [0.165741768405, 1.79467849224, 5, 18, 0.164768808344640, -0.1329323248748, 0.722560062328],
    "ICC(A,1)": [0.289763779528, 11.02724795640, 5, 15, 0.000134566516484, 0.0187865133747, 0.761084369649],
    "ICC(C,1)": [0.714840714841, 11.02724795640, 5, 15, 0.000134566516484, 0.3424647650339, 0.945858259955],
    "ICC(1,k)": [0.442797133679, 1.79467849224, 5, 18, 0.164768808344640, -0.8844421552381, 0.912415420341],
    "ICC(A,k)": [0.620050547599, 11.02724795640, 5, 15, 0.000134566516484, 0.0711368153025, 0.927232040168],
    "ICC(C,k)": [0.909315542377, 11.02724795640, 5, 15, 0.000134566516484, 0.6756747138163, 0.985891678169],
}


def test_icc_matches_r_psych_and_the_paper():
    res = agreement.icc(col(SF, list("ABCD")), {})
    got = {r[0]: r[3:] for r in res["sections"][0]["rows"]}
    assert list(got) == list(R_ICC)
    for k, exp in R_ICC.items():
        assert got[k] == pytest.approx(exp, rel=1e-9), k
    # the values printed in Shrout & Fleiss (1979), Table 4: .17, .29, .71, .44, .62, .91
    assert [round(got[k][0], 2) for k in R_ICC] == [0.17, 0.29, 0.71, 0.44, 0.62, 0.91]
    # irr::icc(sf, model="twoway", type="agreement", unit="single"): value 0.289763779528, lbound 0.0187865133747, ubound 0.761084369649
    assert [r[1] for r in res["sections"][0]["rows"]] == ["ICC(1,1)", "ICC(2,1)", "ICC(3,1)", "ICC(1,k)", "ICC(2,k)", "ICC(3,k)"]
    assert rows_of(res, 1) == {"個体の数(行)": [6], "評価者・測定の数 k(列)": [4], "欠損のため除いた個体": [0]}
    assert "pingouin.intraclass_corr" in res["methods"][0] and "pingouin 0." in res["methods"][0]


def test_icc_missing_values_follow_pingouin():
    with_gap = SF + [[5, None, 3, 4]]
    with pytest.raises(TableError, match="nan_policy"):
        agreement.icc(col(with_gap, list("ABCD")), {})  # pingouin's default: nothing is computed
    res = agreement.icc(col(with_gap, list("ABCD")), {"missing": "omit"})
    full = agreement.icc(col(SF, list("ABCD")), {})
    assert [r[3:] for r in res["sections"][0]["rows"]] == [r[3:] for r in full["sections"][0]["rows"]]  # the incomplete subject is left out entirely
    assert rows_of(res, 1)["欠損のため除いた個体"] == [1]
    assert any("nan_policy='omit'" in n for n in res["notes"])
    import pingouin as pg
    assert pg.options["round.column.CI95"] == 2  # the library's option is put back


def test_icc_reads_a_multiple_variables_table_and_refuses_text():
    mv = {"type": "multiple", "groups": list("ABCD"), "values": [[[v] for v in row] for row in SF]}
    a, b = agreement.icc(mv, {}), agreement.icc(col(SF, list("ABCD")), {})
    assert [r[3:] for r in a["sections"][0]["rows"]] == [r[3:] for r in b["sections"][0]["rows"]]
    mv["values"][0][0] = ["high"]
    with pytest.raises(TableError):
        agreement.icc(mv, {})
    with pytest.raises(TableError):
        agreement.icc(col([[1], [2], [3]], ["A"]), {})


KAPPA_TABLE = {"type": "contingency", "groups": ["a", "b", "c"], "nrep": 1, "rowLabels": ["a", "b", "c"],
               "values": [[[str(v)] for v in row] for row in [[20, 5, 1], [3, 15, 4], [2, 2, 10]]]}
# R: m <- matrix(c(20,5,1, 3,15,4, 2,2,10), 3, byrow=TRUE)
#    vcd::Kappa(m) / vcd::Kappa(m, weights="Fleiss-Cohen"): value, ASE; confint(): lwr, upr   (weights "Equal-Spacing" = linear, "Fleiss-Cohen" = quadratic)
#    long <- cbind(rep(row(m), m), rep(col(m), m)); irr::kappa2(long, weight="unweighted" / "equal" / "squared"): statistic (z under H0), p.value
#    psych::cohen.kappa(m)$confid gives the same limits (0.408270331622, 0.748529668378; weighted 0.472621703374, 0.844327449169)
R_KAPPA = {
    "none": dict(kappa=0.5784, ase=0.0868024462, lo=0.408270331622, hi=0.748529668378, z=6.34561866384, p=2.21533458244e-10),
    "linear": dict(kappa=0.617283950617, ase=0.0854248287, lo=0.449854363060, hi=0.784713538175, z=6.20065978530, p=5.62269342197e-10),
    "quadratic": dict(kappa=0.658474576271, ase=0.0948246368, lo=0.472621703374, hi=0.844327449169, z=5.18945752266, p=2.10907607157e-07),
}


@pytest.mark.parametrize("weights", ["none", "linear", "quadratic"])
def test_cohen_kappa_matches_r(weights):
    res = agreement.cohen_kappa(KAPPA_TABLE, {"weights": weights})
    v = [r[1] for r in res["sections"][0]["rows"]]
    exp = R_KAPPA[weights]
    assert v[1] == pytest.approx(exp["kappa"], rel=1e-10)
    assert v[2] == pytest.approx(exp["ase"], rel=1e-8)
    assert v[3:5] == pytest.approx([exp["lo"], exp["hi"]], rel=1e-9)
    assert v[6] == pytest.approx(exp["z"], rel=1e-9)
    assert v[7] == pytest.approx(exp["p"], rel=1e-6)
    assert v[8] == pytest.approx(exp["p"] / 2, rel=1e-6)
    assert rows_of(res, 1)["対象の数(表の合計)"] == [62]
    assert ("wt=" in res["methods"][0]) == (weights != "none")


def test_cohen_kappa_needs_a_square_table_of_counts():
    t = json.loads(json.dumps(KAPPA_TABLE))
    t["groups"] = ["a", "b"]
    t["values"] = [row[:2] for row in t["values"]]
    with pytest.raises(TableError):
        agreement.cohen_kappa(t, {})
    t = json.loads(json.dumps(KAPPA_TABLE))
    t["values"][0][0] = ["2.5"]
    with pytest.raises(TableError):
        agreement.cohen_kappa(t, {})


# R: data(diagnoses, package="irr"); lv <- sort(unique(unlist(lapply(diagnoses, as.character))))
#    m <- sapply(diagnoses, function(x) match(as.character(x), lv))   # 30 patients x 6 raters, categories coded 1-5
#    irr::kappam.fleiss(m)$value   -> 0.43024452006
DIAGNOSES = [[4, 4, 4, 4, 4, 4], [2, 2, 2, 5, 5, 5], [2, 3, 3, 3, 3, 5], [5, 5, 5, 5, 5, 5], [2, 2, 2, 4, 4, 4], [1, 1, 3, 3, 3, 3], [3, 3, 3, 3, 5, 5], [1, 1, 3, 3, 3, 4],
             [1, 1, 4, 4, 4, 4], [5, 5, 5, 5, 5, 5], [1, 4, 4, 4, 4, 4], [1, 2, 4, 4, 4, 4], [2, 2, 2, 3, 3, 3], [1, 4, 4, 4, 4, 4], [2, 2, 4, 4, 4, 5], [3, 3, 3, 3, 3, 5],
             [1, 1, 1, 4, 5, 5], [1, 1, 1, 1, 1, 2], [2, 2, 4, 4, 4, 4], [1, 3, 3, 5, 5, 5], [5, 5, 5, 5, 5, 5], [2, 4, 4, 4, 4, 4], [2, 2, 4, 5, 5, 5], [1, 1, 4, 4, 4, 4],
             [1, 4, 4, 4, 4, 5], [2, 2, 2, 2, 2, 4], [1, 1, 1, 1, 5, 5], [2, 2, 4, 4, 4, 4], [1, 3, 3, 3, 3, 3], [5, 5, 5, 5, 5, 5]]


def test_fleiss_kappa_matches_r_irr():
    res = agreement.fleiss_kappa(col(DIAGNOSES, list("abcdef")), {})
    r = rows_of(res)
    assert r["κ (kappa)"][0] == pytest.approx(0.43024452006, rel=1e-10)
    assert r["対象の数(行)"] == [30] and r["評価者の数(列)"] == [6] and r["カテゴリの数"] == [5]
    # text categories in a Multiple variables table give the same kappa
    names = {1: "Depression", 2: "Personality", 3: "Schizophrenia", 4: "Neurosis", 5: "Other"}
    mv = {"type": "multiple", "groups": list("abcdef"), "values": [[[names[v]] for v in row] for row in DIAGNOSES]}
    assert rows_of(agreement.fleiss_kappa(mv, {}))["κ (kappa)"][0] == pytest.approx(0.43024452006, rel=1e-10)
    # Randolph's free-marginal kappa: the library's other method (chance agreement 1/5); P_o from the Fleiss value
    rand = rows_of(agreement.fleiss_kappa(col(DIAGNOSES, list("abcdef")), {"method": "randolph"}))["κ (kappa)"][0]
    from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
    assert rand == pytest.approx(fleiss_kappa(aggregate_raters(np.array(DIAGNOSES))[0], method="randolph"), rel=1e-12)
    assert rand != pytest.approx(r["κ (kappa)"][0])


def test_fleiss_kappa_missing_ratings():
    gap = [row[:] for row in DIAGNOSES] + [[1, None, 2, 2, 2, 2]]
    with pytest.raises(TableError):
        agreement.fleiss_kappa(col(gap, list("abcdef")), {})
    res = rows_of(agreement.fleiss_kappa(col(gap, list("abcdef")), {"missing": "omit"}))
    assert res["κ (kappa)"][0] == pytest.approx(0.43024452006, rel=1e-10) and res["欠損のため除いた対象"] == [1]


# ------------------------------------------------------------------------------ sample size and power
def solved(opt):
    res = power.power({}, opt)
    hit = [r[1] for r in res["sections"][0]["rows"] if "求めた値" in str(r[0])]
    assert len(hit) == 1
    return hit[0]


# R (pwr 1.3): the call that gave each value is in the comment
POWER_CASES = [
    # pwr.t.test(d=0.5, power=0.8, sig.level=0.05, type="two.sample")$n
    ({"test": "ttest_ind", "solve": "n", "effect": 0.5, "alpha": 0.05, "power": 0.8}, 63.7656104441, 1e-6),
    # pwr.t.test(d=0.5, n=30, sig.level=0.05, type="two.sample")$power
    ({"test": "ttest_ind", "solve": "power", "effect": 0.5, "n": 30, "alpha": 0.05}, 0.47789652076, 1e-8),
    # pwr.t.test(n=30, power=0.8, sig.level=0.05, type="two.sample")$d
    ({"test": "ttest_ind", "solve": "effect", "n": 30, "alpha": 0.05, "power": 0.8}, 0.735629236718, 1e-4),
    # pwr.t.test(d=0.5, power=0.9, sig.level=0.01, type="two.sample", alternative="greater")$n
    ({"test": "ttest_ind", "solve": "n", "effect": 0.5, "alpha": 0.01, "power": 0.9, "alternative": "larger"}, 105.500382268, 1e-6),
    # pwr.t2n.test(n1=20, n2=40, d=0.6, sig.level=0.05)$power   (means 12.4 and 10, SD 4: d = 0.6)
    ({"test": "ttest_ind", "solve": "power", "effect_mode": "raw", "mean1": 12.4, "mean2": 10, "sd": 4, "n": 20, "ratio": 2, "alpha": 0.05}, 0.577149574557, 1e-8),
    # pwr.t.test(d=0.5, n=30, power=0.8, sig.level=NULL, type="two.sample")$sig.level
    ({"test": "ttest_ind", "solve": "alpha", "effect": 0.5, "n": 30, "power": 0.8}, 0.275925432921, 1e-4),
    # pwr.t.test(d=0.4, power=0.8, sig.level=0.05, type="paired")$n   (mean difference 2, SD of the differences 5)
    ({"test": "ttest_paired", "solve": "n", "effect_mode": "raw", "mean_diff": 2, "sd_diff": 5, "alpha": 0.05, "power": 0.8}, 51.009448345, 1e-6),
    # pwr.t.test(d=0.4, n=25, sig.level=0.05, type="one.sample")$power
    ({"test": "ttest_paired", "solve": "power", "effect": 0.4, "n": 25, "alpha": 0.05}, 0.484018280696, 1e-8),
    # pwr.anova.test(k=3, f=0.25, sig.level=0.05, power=0.8)$n   (per group)
    ({"test": "anova", "solve": "n", "effect": 0.25, "k_groups": 3, "alpha": 0.05, "power": 0.8}, 52.3966016056, 1e-6),
    # pwr.anova.test(k=4, f=0.3, n=20, sig.level=0.05)$power
    ({"test": "anova", "solve": "power", "effect": 0.3, "k_groups": 4, "n": 20, "alpha": 0.05}, 0.578595635572, 1e-8),
    # pwr.2p.test(h=ES.h(0.6, 0.4), power=0.8, sig.level=0.05)$n
    ({"test": "proportions", "solve": "n", "effect_mode": "raw", "p1": 0.6, "p2": 0.4, "alpha": 0.05, "power": 0.8}, 96.7919365519, 1e-6),
    # pwr.2p.test(h=ES.h(0.6, 0.4), n=50, sig.level=0.05)$power
    ({"test": "proportions", "solve": "power", "effect_mode": "raw", "p1": 0.6, "p2": 0.4, "n": 50, "alpha": 0.05}, 0.521414541921, 1e-8),
    # pwr.2p2n.test(h=ES.h(0.6, 0.4), n1=50, n2=100, sig.level=0.05)$power
    ({"test": "proportions", "solve": "power", "effect_mode": "raw", "p1": 0.6, "p2": 0.4, "n": 50, "ratio": 2, "alpha": 0.05}, 0.642497103442, 1e-8),
    # pwr.r.test(r=0.3, power=0.8, sig.level=0.05)$n
    ({"test": "correlation", "solve": "n", "effect": 0.3, "alpha": 0.05, "power": 0.8}, 84.0736397823, 1e-4),
    # pwr.r.test(r=0.3, n=50, sig.level=0.05)$power
    ({"test": "correlation", "solve": "power", "effect": 0.3, "n": 50, "alpha": 0.05}, 0.57155584186, 1e-8),
    # pwr.r.test(n=50, power=0.8, sig.level=0.05)$r   (uniroot's default tolerance limits R to about four digits here)
    ({"test": "correlation", "solve": "effect", "n": 50, "alpha": 0.05, "power": 0.8}, 0.384318619638, 1e-4),
]


@pytest.mark.parametrize("i", range(len(POWER_CASES)), ids=lambda i: f"{POWER_CASES[i][0]['test']}-{POWER_CASES[i][0]['solve']}-{i}")
def test_power_matches_r_pwr(i):
    opt, expected, rel = POWER_CASES[i]
    assert solved(opt) == pytest.approx(expected, rel=rel)


def test_power_effect_sizes_from_raw_values():
    # Cohen's h: R pwr::ES.h(0.6, 0.4) = 0.402715841581
    res = power.power({}, {"test": "proportions", "solve": "n", "effect_mode": "raw", "p1": 0.6, "p2": 0.4, "alpha": 0.05, "power": 0.8})
    assert rows_of(res)["効果量 (Cohen's h)"][0] == pytest.approx(0.402715841581, rel=1e-10)
    assert any("proportion_effectsize" in m for m in res["methods"])
    # Cohen's f from means 10, 12, 15 and SD 4 (equal n): R  mm <- c(10,12,15); sqrt(mean((mm-mean(mm))^2))/4 = 0.513701166914
    res = power.power({}, {"test": "anova", "solve": "n", "effect_mode": "raw", "means": [10, 12, 15], "sd": 4, "alpha": 0.05, "power": 0.8})
    r = rows_of(res)
    assert r["効果量 (Cohen's f)"][0] == pytest.approx(0.513701166914, rel=1e-10)
    assert r["群の数"] == [3]
    # R: pwr.anova.test(k=3, f=0.513701166914, sig.level=0.05, power=0.8)$n = 13.2217486403 (per group)
    assert r["1 群あたりの例数(求めた値、端数つき)"][0] == pytest.approx(13.2217486403, rel=1e-6)
    assert r["1 群あたりの例数(切り上げ)"] == [14] and r["全体の例数"] == [42]
    assert any("effectsize_oneway" in m for m in res["methods"]) and any("effectsize_oneway" in n for n in res["notes"])
    # the definition of d is written out with the numbers
    res = power.power({}, {"test": "ttest_ind", "solve": "power", "effect_mode": "raw", "mean1": 12.4, "mean2": 10, "sd": 4, "n": 20, "alpha": 0.05})
    assert any("(12.4 − 10) / 4" in n for n in res["notes"])


def test_power_rounds_n_up_and_reports_the_power_reached():
    from statsmodels.stats.power import TTestIndPower
    res = power.power({}, {"test": "ttest_ind", "solve": "n", "effect": 0.5, "alpha": 0.05, "power": 0.8, "ratio": 1.5})
    r = rows_of(res)
    n1 = r["群 1 の例数 n1(切り上げ)"][0]
    n2 = r["群 2 の例数 n2(n1 × 比を切り上げ)"][0]
    assert n1 == int(np.ceil(r["群 1 の例数 n1(求めた値、端数つき)"][0])) and n2 == int(np.ceil(n1 * 1.5)) and r["全体の例数"] == [n1 + n2]
    assert r["切り上げた例数での検出力"][0] == pytest.approx(TTestIndPower().power(0.5, n1, 0.05, ratio=n2 / n1), rel=1e-12)
    assert r["切り上げた例数での検出力"][0] >= 0.8


def test_power_curve_is_the_library_at_each_n():
    from statsmodels.stats.power import TTestIndPower
    res = power.power({}, {"test": "ttest_ind", "solve": "n", "effect": 0.5, "alpha": 0.05, "power": 0.8, "curve_max": 100})
    curve = res["sections"][1]["rows"]
    assert curve[0][0] == 2 and curve[-1][0] == 100 and len(curve) == 99
    for n, p in curve[::7]:
        assert p == pytest.approx(TTestIndPower().power(0.5, n, 0.05), rel=1e-12)
    g = res["graph"]
    assert g["table"]["type"] == "xy" and len(g["table"]["values"]) == len(curve) and g["spec"]["hLines"] == "0.8"
    from statbench import plots
    assert plots.render(g["table"], g["spec"], "svg")[:5] in (b"<?xml", b"<svg ")


def test_power_refuses_incomplete_or_impossible_input():
    for opt in ({"test": "ttest_ind", "solve": "n", "alpha": 0.05, "power": 0.8},                       # no effect size
                {"test": "ttest_ind", "solve": "n", "effect": 0, "alpha": 0.05, "power": 0.8},          # zero effect
                {"test": "ttest_ind", "solve": "power", "effect": 0.5, "alpha": 0.05},                  # no n
                {"test": "ttest_ind", "solve": "n", "effect": 0.5, "alpha": 0.05, "power": 1.2},        # power out of range
                {"test": "ttest_ind", "solve": "n", "effect": -0.5, "alpha": 0.05, "power": 0.8, "alternative": "larger"},  # wrong direction
                {"test": "anova", "solve": "n", "effect_mode": "raw", "means": [5, 5, 5], "sd": 2, "alpha": 0.05, "power": 0.8},
                {"test": "proportions", "solve": "n", "effect_mode": "raw", "p1": 1.4, "p2": 0.4, "alpha": 0.05, "power": 0.8},
                {"test": "correlation", "solve": "power", "effect": 0.3, "n": 3, "alpha": 0.05},
                {"test": "nothing"}):
        with pytest.raises(TableError):
            power.power({}, opt)


def test_power_runs_through_the_server_without_a_table():
    res = server.analyze(server.AnalyzeReq(kind="power", table={}, options={"test": "ttest_paired", "solve": "n", "effect": 0.4, "alpha": 0.05, "power": 0.8}))
    assert isinstance(res, dict) and res["graph"]["table"]["groups"]
    bad = server.analyze(server.AnalyzeReq(kind="power", table={}, options={"test": "ttest_paired", "solve": "n"}))
    assert bad.status_code == 400


# ------------------------------------------------------------------------------ both languages, notebook
CASES = [
    ("icc", col(SF, list("ABCD")), {}),
    ("icc", col(SF + [[5, None, 3, 4]], list("ABCD")), {"missing": "omit"}),
    ("cohen_kappa", KAPPA_TABLE, {}),
    ("cohen_kappa", KAPPA_TABLE, {"weights": "linear"}),
    ("cohen_kappa", KAPPA_TABLE, {"weights": "quadratic"}),
    ("fleiss_kappa", col(DIAGNOSES, list("abcdef")), {}),
    ("fleiss_kappa", col(DIAGNOSES + [[1, None, 2, 2, 2, 2]], list("abcdef")), {"missing": "omit", "method": "randolph"}),
] + [("power", {}, c[0]) for c in POWER_CASES]


@pytest.mark.parametrize("i", range(len(CASES)), ids=lambda i: f"{CASES[i][0]}-{i}")
def test_notebook_reproduces_the_app(i):
    kind, table, opt = CASES[i]
    rep = nbcheck.compare(kind, table, opt)
    assert rep.app_error is None and rep.nb_error is None, f"{rep.app_error} {rep.nb_error}\n{rep.code}"
    assert not rep.p_missing
    assert rep.coverage >= 0.95, [str(m) for m in rep.missing]
    assert "statbench" not in rep.code and "pip install" not in rep.code


def test_results_exist_in_both_languages():
    try:
        for kind, table, opt in CASES[:7] + CASES[7:10]:
            lang.set("ja")
            ja = server.ANALYSES[kind](table, opt)
            lang.set("en")
            en = server.ANALYSES[kind](table, opt)
            assert ja["title"] != en["title"] or kind == "x"
            assert not any(ord(ch) > 0x3000 for n in en["notes"] for ch in n), en["notes"]  # no Japanese left in the English notes
            assert not any(ord(ch) > 0x3000 for s in en["sections"] for c in s["columns"] for ch in str(c))
            assert not any(ord(ch) > 0x3000 for s in en["sections"] for r in s["rows"] for ch in str(r[0]))
            assert [[r[1:] for r in s["rows"]] for s in ja["sections"][1:]] == [[r[1:] for r in s["rows"]] for s in en["sections"][1:]]
    finally:
        lang.set("ja")


def test_notebook_writes_power_without_a_data_table():
    project = {"name": "plan", "tables": [], "analyses": [{"id": "A1", "name": "power", "kind": "power", "tableId": None,
                                                         "options": {"test": "anova", "solve": "n", "effect": 0.25, "k_groups": 3, "alpha": 0.05, "power": 0.8}}]}
    nb = notebook.build(project, "test")
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 2 and "FTestAnovaPower" in code[1] and "statbench" not in code[1]
    ns, pool = {"__name__": "__main__"}, []
    for src in code:
        nbcheck._run_cell(src, ns, pool)
    assert ns["n"] == pytest.approx(52.3966016056, rel=1e-6)  # per group; pwr.anova.test(k=3, f=0.25, sig.level=0.05, power=0.8)$n
    # an analysis of a kind that needs a table but has none is still skipped
    project["analyses"].append({"id": "A2", "name": "x", "kind": "icc", "tableId": None, "options": {}})
    assert len(notebook.build(project, "test")["cells"]) == len(nb["cells"])


def test_every_new_analysis_is_registered():
    for kind in ("icc", "cohen_kappa", "fleiss_kappa", "power"):
        assert kind in server.ANALYSES and kind in nbcode.GENERATORS


# ------------------------------------------------------------------------------ the methods paragraph
def _two_group(opt):
    t = col([[4.2, 5.9], [5.1, 6.4], [3.9, 7.0], [4.8, 6.1], [5.5, 5.2], [4.4, 6.8]], ["ctrl", "drug"])
    return server.clean(server.ANALYSES["two_group"](t, {"a": "ctrl", "b": "drug", **opt}))


def test_methods_paragraph_states_only_what_the_result_states():
    try:
        lang.set("en")
        res = _two_group({"test": "welch_t", "tails": "one", "conf": 90})
        out = methods_text.paragraph([{"name": "x", "table": "Weights", "kind": "ttests", "result": res}], "9.9.9")
        text = out["text"]
        assert "TycheStat 9.9.9" in text and "\"Weights\"" in text
        assert res["title"] in text and "Welch" in text
        assert "One-tailed" in text and "90%" in text and "P < 0.05" in text
        for m in res["methods"]:
            assert m.rpartition(" — ")[0] in text  # every function of the result
        from importlib.metadata import version
        assert f"scipy {version('scipy')}" in text
        assert all(ref in text for ref in res["references"]) and out["references"] == res["references"]
        low = text.lower()
        for claim in ("normal", "gaussian", "equal varian", "mean ±", "sd", "sem", "randomi", "blind", "outlier"):
            assert claim not in low.replace("welch's", ""), claim
        # none of the result's numbers is restated (no P value, no statistic)
        p = [r[1] for r in res["sections"][1]["rows"] if r[0] == "P value"][0]
        assert f"{p:.4f}" not in text and f"{p:.3g}" not in text

        lang.set("ja")
        res = _two_group({"test": "paired_t"})
        text = methods_text.paragraph([{"name": "x", "table": "体重", "kind": "ttests", "result": res}], "9.9.9")["text"]
        assert text.startswith("統計解析: ") and "「体重」" in text and res["title"] in text and "両側" in text and "95%" in text and "文献" in text
        assert "正規" not in text and "等分散" not in text
    finally:
        lang.set("ja")


def test_methods_paragraph_leaves_out_what_a_result_does_not_show():
    try:
        lang.set("en")
        res = server.clean(agreement.fleiss_kappa(col(DIAGNOSES, list("abcdef")), {}))
        text = methods_text.paragraph([{"name": "k", "table": "Diagnoses", "kind": "fleiss", "result": res}], "1.0")["paragraph"]
        assert "Confidence intervals" not in text and "significant" not in text  # the result has no CI and no test
        assert "Fleiss' kappa" in text and "fleiss_kappa(method='fleiss')" in text and "statsmodels" in text
        # a result without methods or references still gives a sentence, and nothing is invented
        text = methods_text.paragraph([{"name": "k", "table": None, "kind": "x", "result": {"title": "Something", "sections": []}}], "1.0")["text"]
        assert text == "Statistical analysis. Analysis performed: Something. Calculations were done with TycheStat 1.0."
        assert methods_text.paragraph([{"name": "k", "result": None}], "1.0")["text"] == ""
    finally:
        lang.set("ja")


def test_methods_paragraph_for_a_whole_project_and_through_the_server():
    try:
        lang.set("en")
        one_way = server.clean(server.analyze(server.AnalyzeReq(kind="one_way", options={"test": "anova", "compare": "all", "method": "tukey"}, table=col(
            [[4.2, 5.9, 7.7], [5.1, 6.4, 8.1], [3.9, 7.0, 6.9], [4.8, 6.1, 7.5], [5.5, 5.2, 8.4]], ["a", "b", "c"]))))
        items = [{"name": "1", "table": "T1", "kind": "ttests", "result": _two_group({"test": "unpaired_t"})},
                 {"name": "2", "table": "T2", "kind": "oneway", "result": one_way},
                 {"name": "3", "table": None, "kind": "power", "result": server.clean(power.power({}, POWER_CASES[0][0]))},
                 {"name": "4", "table": "T4", "kind": "kappa", "result": server.clean(agreement.cohen_kappa(KAPPA_TABLE, {"weights": "quadratic"}))}]
        out = server.methods_paragraph(server.MethodsReq(items=items))
        text = out["text"]
        assert text.count("Statistical analysis.") == 1 and text.count("TycheStat " + server.__version__) == 1
        assert "\"T1\"" in text and "\"T2\"" in text and "Tukey's multiple comparisons test" in text
        assert "Effect size (Cohen's d): 0.5" in text and "Target power: 0.8" in text
        assert "quadratic weights" in text.lower()
        refs = out["references"]
        assert len(refs) == len(set(refs)) and all(f"{i + 1}. {r}" in text for i, r in enumerate(refs))
        assert server.methods_paragraph(server.MethodsReq(items=[]))["text"] == ""
    finally:
        lang.set("ja")
