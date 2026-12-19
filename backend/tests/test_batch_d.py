"""Comparison of two nonlinear models, SuperPlots of Nested tables, cumulative incidence with competing risks.

Reference values come from R (the code is in the comments next to them); the tests do not need R.
"""
import contextlib
import io

import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure

from statbench import cuminc, lang, nbcode, notebook, plots, server, superplot, xy, xycompare
from statbench.tables import TableError


@pytest.fixture
def english():
    old = lang.current()
    lang.set("en")
    try:
        yield
    finally:
        lang.set(old)


def _rows(res, title):
    s = [s for s in res["sections"] if s["title"] == title]
    assert s, [s["title"] for s in res["sections"]]
    return {r[0]: r[1:] for r in s[0]["rows"]}


def _run_notebook(kind, table, opt):
    ns = {}
    src = nbcode.GENERATORS[kind]("t1", table, opt)
    assert "statbench" not in src
    with contextlib.redirect_stdout(io.StringIO()):
        exec(nbcode.PRELUDE, ns)
        exec(nbcode.data_cell("t1", table), ns)
        exec(src, ns)
    return ns


# ---------------------------------------------------------------------------- comparison of two models
# log(dose)-response data, synthetic
DOSE_X = [-9, -8.5, -8, -7.5, -7, -6.5, -6, -5.5, -5]
DOSE_Y = [[3.1, 1.2, 4.5], [4.9, 2.2, 6.8], [9.5, 12.1, 7.3], [22.4, 27.9, 25.1], [52.3, 47.5, 55.0], [76.1, 80.4, 73.2], [90.3, 93.8, 88.1], [97.5, 95.2, 99.9], [98.4, 101.7, 96.0]]
DOSE = {"type": "xy", "groups": ["Y"], "nrep": 3, "rowLabels": [str(v) for v in DOSE_X], "values": [[[str(v) for v in row]] for row in DOSE_Y]}
# R (4.x):
#   x <- rep(c(-9,-8.5,-8,-7.5,-7,-6.5,-6,-5.5,-5), each=3)
#   y <- c(3.1,1.2,4.5, 4.9,2.2,6.8, 9.5,12.1,7.3, 22.4,27.9,25.1, 52.3,47.5,55.0, 76.1,80.4,73.2, 90.3,93.8,88.1, 97.5,95.2,99.9, 98.4,101.7,96.0)
#   f4 <- nls(y ~ Bottom + (Top-Bottom)/(1+10^((LogEC50-x)*HillSlope)), start=list(Bottom=0,Top=100,LogEC50=-7,HillSlope=1))
#   f3 <- nls(y ~ Bottom + (Top-Bottom)/(1+10^((LogEC50-x)*1)), start=list(Bottom=0,Top=100,LogEC50=-7))
#   f2 <- nls(y ~ 0 + (Top-0)/(1+10^((LogEC50-x)*1)), start=list(Top=100,LogEC50=-7))
#   anova(f3, f4): F = 0.126557748501, Pr(>F) = 0.725270288347 (Df 1, Res.Df 23)
#   anova(f2, f4): F = 1.07680856531,  Pr(>F) = 0.35724403314  (Df 2, Res.Df 23)
#   AIC(f3)-AIC(f4) = -1.85183946296; BIC(f3)-BIC(f4) = -3.14767632896
#   AIC(f2)-AIC(f4) = -1.58329770072; BIC(f2)-BIC(f4) = -4.17497143273
#   deviance(f4), deviance(f3), deviance(f2) = 146.900677383, 147.708999948, 160.655799788
#   AIC(f4) = 132.358516159 (R's own definition: lmfit's value differs from it by a constant)
R_3V4 = {"F": 0.126557748501, "p": 0.725270288347, "d_aic": -1.85183946296, "d_bic": -3.14767632896, "ss": (146.900677383, 147.708999948)}
R_2V4 = {"F": 1.07680856531, "p": 0.35724403314, "d_aic": -1.58329770072, "d_bic": -4.17497143273, "ss": (146.900677383, 160.655799788)}


@pytest.mark.parametrize("fixed2, ref, dfn", [({"HillSlope": 1}, R_3V4, 1), ({"HillSlope": 1, "Bottom": 0}, R_2V4, 2)])
def test_model_comparison_matches_r_anova_and_aic_differences(english, fixed2, ref, dfn):
    res = xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "model2": "logdose4", "fixed2": fixed2})
    fits = _rows(res, "The two fits")
    assert fits["Sum of Squares"] == pytest.approx(list(ref["ss"]), rel=1e-8)
    assert fits["Number of fitted parameters"] == [4, 4 - dfn]
    cmp_ = _rows(res, "Comparison of the models")
    assert cmp_["Difference in AIC (model 2 - model 1)"][0] == pytest.approx(ref["d_aic"], abs=1e-7)
    assert cmp_["Difference in BIC (model 2 - model 1)"][0] == pytest.approx(ref["d_bic"], abs=1e-7)
    assert cmp_["F"][0] == pytest.approx(ref["F"], rel=1e-6)
    assert cmp_["P value"][0] == pytest.approx(ref["p"], rel=1e-7)
    assert cmp_["Degrees of freedom of F (DFn, DFd)"][0] == f"{dfn}, 23"
    # the simpler model has the lower AIC and BIC, and the F test does not reject it
    assert cmp_["Preferred model by AIC (the lower)"][0] == "Model 2"
    assert cmp_["Preferred model by BIC (the lower)"][0] == "Model 2"
    assert cmp_["F test: null hypothesis (the simpler model)"][0] == "Model 2"
    assert cmp_["Preferred model by the F test (alpha = 0.05)"][0] == "Model 2"
    text = " ".join(res["notes"])
    assert "valid only for nested models" in text and "AICc" in text and "raw values differ" in text


def test_model_comparison_does_not_depend_on_which_model_is_entered_first(english):
    a = _rows(xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "model2": "logdose4", "fixed2": {"HillSlope": 1}}), "Comparison of the models")
    b = _rows(xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "fixed": {"HillSlope": 1}, "model2": "logdose4"}), "Comparison of the models")
    assert b["F"][0] == pytest.approx(a["F"][0], rel=1e-12) and b["P value"][0] == pytest.approx(a["P value"][0], rel=1e-12)
    assert b["Difference in AIC (model 2 - model 1)"][0] == pytest.approx(-a["Difference in AIC (model 2 - model 1)"][0], rel=1e-12)
    assert b["F test: null hypothesis (the simpler model)"][0] == "Model 1" and b["Preferred model by AIC (the lower)"][0] == "Model 1"


def test_aic_and_bic_are_lmfit_values_and_the_f_test_is_lmfit_f_compare(english):
    from lmfit.confidence import f_compare
    o1, o2 = xycompare.model_options({"model": "logdose4", "model2": "logdose4", "fixed2": {"HillSlope": 1}})
    x = np.repeat(DOSE_X, 3).astype(float)
    y = np.ravel(DOSE_Y).astype(float)
    big, small = xycompare._fit(o1, x, y), xycompare._fit(o2, x, y)
    res = xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "model2": "logdose4", "fixed2": {"HillSlope": 1}})
    fits = _rows(res, "The two fits")
    assert fits["AIC"] == [big.aic, small.aic] and fits["BIC"] == [big.bic, small.bic]
    assert _rows(res, "Comparison of the models")["P value"][0] == 1 - f_compare(big, small)
    # the same fits as the ordinary analysis reports
    plain = xy.nonlinear(DOSE, {"model": "logdose4"})
    gof = _rows(plain, "Goodness of Fit")
    assert gof["Sum of Squares"][0] == fits["Sum of Squares"][0]
    assert [s.get("tab") for s in res["sections"]].count("Model 1") == len(plain["sections"])


def test_f_test_is_refused_when_the_models_are_not_nested(english):
    # the same equation, but each model holds a different parameter constant: neither is a special case of the other
    res = xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "fixed": {"Bottom": 0}, "model2": "logdose4", "fixed2": {"HillSlope": 1}})
    cmp_ = _rows(res, "Comparison of the models")
    assert "F" not in cmp_ and "P value" not in cmp_
    assert cmp_["F test (extra sum of squares)"][0].startswith("Not done")
    assert any("not known to be nested and no F test is done" in n for n in res["notes"])
    assert not any("f_compare" in m for m in res["methods"])
    # the same parameter held at two different values is not nested either
    assert xycompare.nesting(*xycompare.model_options({"model": "logdose4", "fixed": {"Bottom": 0}, "model2": "logdose4", "fixed2": {"Bottom": 1, "HillSlope": 1}})) is None
    assert xycompare.nesting(*xycompare.model_options({"model": "logdose4", "fixed": {"Bottom": 0}, "model2": "logdose4", "fixed2": {"Bottom": 0, "HillSlope": 1}})) == 2


# Michaelis-Menten against one-phase association: different equations
MM_X = [0.5, 1, 2, 4, 8, 16, 32]
MM_Y = [[8.9, 11.2], [18.1, 16.0], [27.5, 30.2], [41.0, 38.3], [52.9, 50.1], [58.8, 61.5], [63.9, 66.7]]
MM = {"type": "xy", "groups": ["v"], "nrep": 2, "rowLabels": [str(v) for v in MM_X], "values": [[[str(v) for v in row]] for row in MM_Y]}
# R: xx <- rep(c(0.5,1,2,4,8,16,32), each=2); yy <- c(8.9,11.2,18.1,16.0,27.5,30.2,41.0,38.3,52.9,50.1,58.8,61.5,63.9,66.7)
#    mm <- nls(yy ~ Vmax*xx/(Km+xx), start=list(Vmax=70,Km=3)); as1 <- nls(yy ~ Y0+(Plateau-Y0)*(1-exp(-K*xx)), start=list(Y0=5,Plateau=65,K=0.2))
#    AIC(as1)-AIC(mm) = 14.2701714386; BIC(as1)-BIC(mm) = 14.9092287682; deviance(mm), deviance(as1) = 26.1867131047, 62.9092345272


def test_models_with_different_equations_are_compared_by_aic_and_bic_only(english):
    res = xycompare.nonlinear_compare(MM, {"model": "mm", "model2": "assoc1"})
    fits = _rows(res, "The two fits")
    assert fits["Sum of Squares"] == pytest.approx([26.1867131047, 62.9092345272], rel=1e-7)
    cmp_ = _rows(res, "Comparison of the models")
    assert cmp_["Difference in AIC (model 2 - model 1)"][0] == pytest.approx(14.2701714386, abs=1e-6)
    assert cmp_["Difference in BIC (model 2 - model 1)"][0] == pytest.approx(14.9092287682, abs=1e-6)
    assert cmp_["Preferred model by AIC (the lower)"][0] == "Model 1" and cmp_["Preferred model by BIC (the lower)"][0] == "Model 1"
    assert "P value" not in cmp_
    assert fits["Vmax"][1] == "" and fits["Plateau"][0] == ""  # each model has its own parameters


def test_model_comparison_refuses_identical_models_and_unknown_models(english):
    with pytest.raises(TableError, match="The two models are the same"):
        xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "model2": "logdose4"})
    with pytest.raises(TableError, match="The two models are the same"):
        xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "fixed": {"HillSlope": 1}, "fixed2": {"HillSlope": 1.0}})
    with pytest.raises(TableError, match="Unknown model"):
        xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "model2": "nope"})


def test_model_comparison_draws_both_curves_per_data_set(english):
    two = {**DOSE, "groups": ["A", "B"], "values": [[c[0], [str(float(v) * 0.8 + 3) for v in c[0]]] for c in DOSE["values"]]}
    res = server.analyze(server.AnalyzeReq(kind="nonlinear_compare", table=two, options={"model": "logdose4", "model2": "logdose4", "fixed2": {"HillSlope": 1}}))
    assert isinstance(res, dict)
    assert [(c["group"], bool(c.get("alt"))) for c in res["curves"]] == [("A", False), ("A", True), ("B", False), ("B", True)]
    assert [s["title"] for s in res["sections"][:4]] == ["A: The two fits", "A: Comparison of the models", "B: The two fits", "B: Comparison of the models"]
    ax = Figure().subplots()
    plots._draw_xy(ax, two, plots.Style({"curves": res["curves"], "error": "sem"}, "xy"))
    curves = [ln for ln in ax.lines if len(ln.get_xdata()) == 200]
    assert len(curves) == 4 and [ln.get_linestyle() for ln in curves] == ["-", "--", "-", "--"]
    assert curves[0].get_color() == curves[1].get_color() != curves[2].get_color()  # both curves of a data set in its colour
    assert [ln.get_label() for ln in curves] == ["A: Model 1", "A: Model 2", "B: Model 1", "B: Model 2"]
    assert plots.render(two, {"curves": res["curves"]}, "svg").startswith(b"<?xml")
    # a graph without a second curve is drawn as before
    ax2 = Figure().subplots()
    plain = xy.nonlinear(DOSE, {"model": "logdose4"})
    assert plots._draw_xy(ax2, DOSE, plots.Style({"curves": plain["curves"]}, "xy"))[2] is False


def test_model_comparison_in_japanese_and_on_entered_means():
    old = lang.current()
    lang.set("ja")
    try:
        res = xycompare.nonlinear_compare(DOSE, {"model": "logdose4", "model2": "logdose4", "fixed2": {"HillSlope": 1}})
        assert res["title"] == "非線形回帰: 2 つのモデルの比較"
        assert any("入れ子のモデルでだけ有効" in n for n in res["notes"])
        assert _rows(res, "モデルの比較")["F 検定で選ばれるモデル (alpha = 0.05)"][0] == "モデル 2"
    finally:
        lang.set(old)
    # a table entered as mean, SD and N: the comparison needs the replicate values and is refused with a message
    means = {"type": "xy", "groups": ["Y"], "nrep": 3, "yFormat": "mean_sd_n", "rowLabels": [str(v) for v in DOSE_X],
             "values": [[[str(np.mean(r)), str(np.std(r, ddof=1)), "3"]] for r in DOSE_Y]}
    out = server.analyze(server.AnalyzeReq(kind="nonlinear_compare", table=means, options={"model": "logdose4", "model2": "logdose4", "fixed2": {"HillSlope": 1}}))
    assert not isinstance(out, dict) and out.status_code == 400
    assert isinstance(server.analyze(server.AnalyzeReq(kind="nonlinear", table=means, options={"model": "logdose4"})), dict)


def test_model_comparison_notebook_gives_the_same_numbers_without_tychestat(english):
    opt = {"model": "logdose4", "model2": "logdose4", "fixed2": {"HillSlope": 1}}
    ns = _run_notebook("nonlinear_compare", DOSE, opt)
    c = ns["comparison"]["Y"]
    assert c["F"] == pytest.approx(R_3V4["F"], rel=1e-6) and c["P"] == pytest.approx(R_3V4["p"], rel=1e-7)
    assert c["AIC difference (2 - 1)"] == pytest.approx(R_3V4["d_aic"], abs=1e-7)
    src = nbcode.GENERATORS["nonlinear_compare"]("t1", MM, {"model": "mm", "model2": "assoc1"})
    assert "f_compare(" not in src.replace("import f_compare", "") and "no F test" in src
    # the graph cell of the notebook redraws both curves
    project = {"name": "p", "tables": [{**DOSE, "id": "T", "name": "d"}], "analyses": [{"id": "A", "name": "cmp", "kind": "nonlinear_compare", "tableId": "T", "options": opt}],
               "graphs": [{"id": "G", "name": "g", "tableId": "T", "analysisId": "A", "spec": {}}]}
    code = [c["source"] for c in notebook.build(project, "test")["cells"] if c["cell_type"] == "code"]
    assert "xycompare.nonlinear_compare(" in code[-1] and "from statbench import xycompare" in code[-2]


# ---------------------------------------------------------------------------- SuperPlots
CTRL = [[10.1, 9.4, 11.2, 10.6], [12.3, 11.8, 12.9], [11.0, 10.2, 11.9, 10.7, 11.4]]
DRUG = [[13.2, 12.5, 14.1], [16.4, 15.8, 16.9, 15.5], [14.0, 14.9, 13.6, 14.4]]
NESTED = {"type": "nested", "groups": ["Control", "Drug"], "nrep": 3, "rowLabels": [""] * 5,
          "values": [[[CTRL[k][i] if i < len(CTRL[k]) else "" for k in range(3)], [DRUG[k][i] if i < len(DRUG[k]) else "" for k in range(3)]] for i in range(5)]}
# R: ctrl <- list(c(10.1,9.4,11.2,10.6), c(12.3,11.8,12.9), c(11.0,10.2,11.9,10.7,11.4)); m <- sapply(ctrl, mean)
#    m = 10.325, 12.3333333333, 11.04; mean(m) = 11.2327777778; sd(m) = 1.0179504645; sd(m)/sqrt(3) = 0.5877139747; t.test(m)$conf.int = 8.7040486403, 13.7615069153
#    drug <- list(c(13.2,12.5,14.1), c(16.4,15.8,16.9,15.5), c(14.0,14.9,13.6,14.4)); m <- sapply(drug, mean)
#    m = 13.2666666667, 16.15, 14.225; mean(m) = 14.5472222222; sd(m) = 1.4684253975; sd(m)/sqrt(3) = 0.8477957986; conf.int = 10.8994513153, 18.1949931291
R_SUPER = {"Control": ([10.325, 12.3333333333, 11.04], 11.2327777778, 1.0179504645, 0.5877139747, (8.7040486403, 13.7615069153)),
           "Drug": ([13.2666666667, 16.15, 14.225], 14.5472222222, 1.4684253975, 0.8477957986, (10.8994513153, 18.1949931291))}


def _superplot(spec):
    ax = Figure().subplots()
    out = plots._draw_nested(ax, NESTED, plots.Style({"style": "superplot", **spec}, "nested"))
    return ax, out


def _error_bars(ax):
    return [c.lines[2][0].get_segments()[0] for c in ax.containers]


def test_superplot_replicate_means_and_their_mean_and_error_match_r(english):
    means = superplot.replicate_means(NESTED)
    for g, (m, grand, sd, sem, ci) in R_SUPER.items():
        assert [means[g][k] for k in range(3)] == pytest.approx(m, abs=1e-9)
    for err, pick in (("sd", lambda r: (r[1] - r[2], r[1] + r[2])), ("sem", lambda r: (r[1] - r[3], r[1] + r[3])), ("ci95", lambda r: r[4])):
        ax, (_br, tops, want_legend) = _superplot({"error": err})
        assert want_legend is True
        bars = _error_bars(ax)
        assert len(bars) == 2
        for i, g in enumerate(R_SUPER):
            lo, hi = pick(R_SUPER[g])
            assert bars[i][0] == pytest.approx([i, lo], abs=1e-8) and bars[i][1] == pytest.approx([i, hi], abs=1e-8)
            centre = [ln for ln in ax.lines if list(ln.get_ydata()) == pytest.approx([R_SUPER[g][1]] * 2, abs=1e-8)]
            assert len(centre) == 1  # the line at the mean of the replicate means
    ax, _ = _superplot({"error": "none"})
    assert not ax.containers


def test_superplot_colours_follow_the_colour_scheme_and_replicates_get_a_legend(english):
    for palette in ("okabe", next(k for k in plots.PALETTES if k not in ("okabe", "black"))):
        ax, _ = _superplot({"palette": palette})
        pal = [to_hex(c) for c in plots.PALETTES[palette]]
        points = [c for c in ax.collections if type(c).__name__ == "PathCollection"]
        big = [c for c in points if c.get_sizes()[0] == 81.0]      # replicate means: size 9 pt
        small = [c for c in points if c.get_sizes()[0] == 9.0]     # individual values: size 3 pt
        assert len(big) == 6 and len(small) == 6
        # replicate k has colour k of the scheme in both columns, for the values and for the mean
        assert [to_hex(c.get_facecolor()[0]) for c in big] == pal[:3] * 2
        assert [to_hex(c.get_facecolor()[0]) for c in small] == pal[:3] * 2
        assert [len(c.get_offsets()) for c in small] == [4, 3, 5, 3, 4, 4]
        assert sorted(float(c.get_offsets()[0][1]) for c in big) == pytest.approx(sorted(R_SUPER["Control"][0] + R_SUPER["Drug"][0]), abs=1e-9)
        handles, labels = ax.get_legend_handles_labels()
        assert labels == ["Replicate 1", "Replicate 2", "Replicate 3"]
    scatter = lambda ax: [c for c in ax.collections if type(c).__name__ == "PathCollection"]  # noqa: E731
    ax, _ = _superplot({"showPoints": False})
    assert len(scatter(ax)) == 6
    ax, _ = _superplot({"superShapes": True})
    assert len({tuple(map(tuple, c.get_paths()[0].vertices)) for c in scatter(ax)}) == 3  # one marker shape per replicate


def test_superplot_is_an_option_of_the_nested_graph_and_renders(english):
    assert plots.render(NESTED, {"style": "superplot", "error": "sem", "legend": True}, "svg").startswith(b"<?xml")
    assert plots.render(NESTED, {"style": "superplot", "legend": False, "yLog": True}, "png")[:4] == b"\x89PNG"
    # without the option the graph of a Nested table is the one it always was: no legend, a mean line per subcolumn
    ax = Figure().subplots()
    _br, _tops, want_legend = plots._draw_nested(ax, NESTED, plots.Style({}, "nested"))
    assert want_legend is False and len(ax.lines) == 8 and not ax.containers
    with pytest.raises(TableError):
        superplot.draw(Figure().subplots(), {**NESTED, "values": []}, plots.Style({"style": "superplot"}, "nested"))


# ---------------------------------------------------------------------------- cumulative incidence, competing risks
CR_TIME = [1.2, 2.5, 2.5, 3.1, 4.0, 4.4, 5.0, 5.0, 6.3, 7.7, 8.1, 9.0, 9.5, 10.2, 11.0, 12.4, 13.0, 13.0, 14.8, 16.0,
           0.8, 1.9, 2.2, 3.0, 3.6, 4.1, 4.9, 5.5, 6.0, 6.6, 7.2, 7.9, 8.5, 9.9, 10.5, 11.1, 12.0, 12.9, 14.0, 15.5]
CR_STATUS = [1, 2, 0, 1, 1, 0, 2, 1, 1, 0, 2, 1, 0, 1, 2, 0, 1, 2, 0, 1,
             2, 1, 2, 0, 2, 1, 2, 2, 0, 1, 2, 0, 2, 1, 0, 2, 2, 0, 1, 0]


def _cr_table(status=CR_STATUS, time=CR_TIME):
    return {"type": "survival", "groups": ["A", "B"], "nrep": 1, "rowLabels": [str(x) for x in time],
            "values": [[[str(s)], []] if i < 20 else [[], [str(s)]] for i, s in enumerate(status)]}


# R, cmprsk 2.2-12:
#   time <- c(<CR_TIME>); status <- c(<CR_STATUS>); group <- rep(c("A","B"), each=20)
#   fit <- cuminc(time, status, group)
#   for (nm in c("A 1","A 2","B 1","B 2")) { f <- fit[[nm]]; i <- seq(2, length(f$time), by=2); est <- f$est[i]; se <- sqrt(f$var[i]); z <- qnorm(0.975)
#     print(f$time[i]); print(est); print(est^exp(-z*se/(est*log(est)))); print(est^exp(z*se/(est*log(est)))) }   # log-log limits from cmprsk's variance
# (time, estimate, lower, upper) at each jump of the curve
R_CIF = {
    ("A", 1): [(1.2, 0.05, 0.0031419879, 0.2107097517), (3.1, 0.1029411765, 0.0162408746, 0.2851890223), (4.0, 0.1558823529, 0.0365311187, 0.3521095601),
               (5.0, 0.2126050420, 0.0625929331, 0.4210077919), (6.3, 0.2693277311, 0.0930683638, 0.4844402228), (9.0, 0.3317226891, 0.1279514566, 0.5531117925),
               (10.2, 0.4030312125, 0.1676201489, 0.6297919189), (13.0, 0.4921668667, 0.2088223106, 0.7255070190), (16.0, 0.6704381753, 0.1284520713, 0.9250602068)],
    ("A", 2): [(2.5, 0.05, 0.0031256266, 0.2110069638), (5.0, 0.1067226891, 0.0164736587, 0.2954321759), (8.1, 0.1691176471, 0.0382522624, 0.3799372792),
               (11.0, 0.2404261705, 0.0664543502, 0.4726854191), (13.0, 0.3295618247, 0.1013046465, 0.5838477104)],
    ("B", 1): [(1.9, 0.05, 0.0031256266, 0.2110069638), (4.1, 0.103125, 0.0161482280, 0.2862476320), (6.6, 0.1610795455, 0.0368661559, 0.3641872309),
               (9.9, 0.2262784091, 0.0636908212, 0.4484825955), (14.0, 0.3436363636, 0.0830098793, 0.6322625175)],
    ("B", 2): [(0.8, 0.05, 0.0031419879, 0.2107097517), (2.2, 0.1, 0.0159176820, 0.2778840664), (3.6, 0.153125, 0.0359460534, 0.3468753937),
               (4.9, 0.20625, 0.0609853568, 0.4102523589), (5.5, 0.259375, 0.0899071906, 0.4695582966), (7.2, 0.3173295455, 0.1229329467, 0.5333737274),
               (8.5, 0.3825284091, 0.1604584282, 0.6036966998), (11.1, 0.4607670455, 0.2013430528, 0.6875540084), (12.0, 0.5390056818, 0.2486019793, 0.7600159336)],
}


def _curve(res, title):
    s = [s for s in res["sections"] if s["title"] == title][0]
    return {r[0]: r[1:] for r in s["rows"]}


def test_cumulative_incidence_matches_r_cmprsk(english):
    res = cuminc.cumulative_incidence(_cr_table(), {"tabulate": "fraction"})
    for (g, typ), ref in R_CIF.items():
        cur = _curve(res, f"{g}: Event {typ}")
        assert cur[0.0][0] == 0.0 and cur[0.0][1] is None  # the curve starts at 0, without an interval
        for t, est, lo, hi in ref:
            assert cur[t][0] == pytest.approx(est, abs=1e-9)  # the estimate: identical to cmprsk, every group and type
            if g == "B":
                # group B (no two types at the same time, last subject censored): limits identical to cmprsk's variance
                assert cur[t][1:] == pytest.approx([lo, hi], abs=1e-9)
            elif t < 5.0:
                assert cur[t][1:] == pytest.approx([lo, hi], abs=1e-9)
            elif t < 16.0:
                # after events of two types at the same time (t = 5) scikit-survival's variance differs slightly (documented by the library)
                assert cur[t][1:] == pytest.approx([lo, hi], abs=2e-3)
    # the types add up to the incidence of any event at every time
    for g in ("A", "B"):
        c1, c2, tot = (_curve(res, f"{g}: {n}") for n in ("Event 1", "Event 2", "Any event"))
        for t in tot:
            assert c1[t][0] + c2[t][0] == pytest.approx(tot[t][0], abs=1e-12)
    text = " ".join(res["notes"])
    assert "No test between groups is done" in text and "Gray's test" in text and "competing risks" in text
    assert "var_type='Aalen'" in res["methods"][0] and "scikit-survival" in res["methods"][0]


def test_cumulative_incidence_of_any_event_matches_r_survfit(english):
    # R: time, status = group B of the data above
    #    s <- summary(survfit(Surv(time, status > 0) ~ 1, conf.type="log-log", conf.int=lv), times=c(4.1, 9.9, 15.5)); 1 - s$surv; 1 - s$upper; 1 - s$lower
    ref = {95: {4.1: (0.25625, 0.1153308967, 0.5109218492), 9.9: (0.6088068182, 0.3928511281, 0.8288753862), 15.5: (0.8826420455, 0.6259202918, 0.9906131618)},
           90: {4.1: (0.25625, 0.1316951803, 0.4624138130), 9.9: (0.6088068182, 0.4243913302, 0.7970625310), 15.5: (0.8826420455, 0.6719047179, 0.9837391680)}}
    for conf, want in ref.items():
        cur = _curve(cuminc.cumulative_incidence(_cr_table(), {"conf": conf, "tabulate": "fraction"}), "B: Any event")
        for t, vals in want.items():
            assert cur[t] == pytest.approx(list(vals), abs=1e-9)
    pc = _curve(cuminc.cumulative_incidence(_cr_table(), {}), "B: Any event")  # percents by default
    assert pc[15.5] == pytest.approx([88.26420455, 62.59202918, 99.06131618], abs=1e-6)


def test_cumulative_incidence_options_and_summary(english):
    res = cuminc.cumulative_incidence(_cr_table(), {"event_names": {"1": "Relapse", "2": "Death"}, "tabulate": "fraction"})
    end = {(r[0], r[1]): r[2:] for r in res["sections"][0]["rows"]}
    assert end[("A", "Relapse")][:3] == [9, 16.0, pytest.approx(0.6704381753, abs=1e-9)]
    assert end[("B", "Death")] == [9, 15.5, pytest.approx(0.5390056818, abs=1e-9), pytest.approx(0.2486019793, abs=1e-9), pytest.approx(0.7600159336, abs=1e-9)]
    assert end[("A", "Any event")][2:] == [1.0, None, None]  # everybody had an event: no interval at 100%
    assert res["sections"][1]["rows"] == [["A", 20, 9, 5, 6], ["B", 20, 5, 9, 6]]
    # no confidence intervals
    plain = cuminc.cumulative_incidence(_cr_table(), {"ci": "none", "total": False})
    assert plain["sections"][0]["columns"][-1] == "Cumulative incidence (%)" and not any(s["title"].endswith("Any event") for s in plain["sections"])
    assert "conf_type=None" in plain["methods"][0]
    # the other variance estimators: usable in group B; in group A the last subject at risk has an event, where their formula divides by zero
    for vt in ("Dinse", "Dinse_Approx"):
        r = cuminc.cumulative_incidence(_cr_table(), {"var_type": vt, "tabulate": "fraction"})
        end = {(r_[0], r_[1]): r_[2:] for r_ in r["sections"][0]["rows"]}
        assert end[("A", "Event 1")][3:] == [None, None] and any("could not be computed" in n for n in r["notes"])
        lo, hi = end[("B", "Event 1")][3:]
        assert 0.05 < lo < 0.3436363636 < hi < 0.7 and (lo, hi) != pytest.approx((0.0830098793, 0.6322625175), abs=1e-4)


def test_cumulative_incidence_reads_the_codes_as_documented(english):
    # event codes 1 and 3 (no 2), censored coded 9, a text, a negative code and a fraction are ignored, as is X <= 0
    status = [{0: 9, 1: 1, 2: 3}[s] for s in CR_STATUS]
    t = _cr_table(status)
    t["rowLabels"] += ["5", "6", "7", "0", "8"]
    t["values"] += [[["x"], []], [["-1"], []], [["1.5"], []], [["1"], []], [["2*"], []]]
    res = cuminc.cumulative_incidence(t, {"censor_code": 9, "tabulate": "fraction"})
    assert any("5 value(s) were ignored" in n for n in res["notes"])
    cur = _curve(res, "A: Event 3")
    for tt, est, _lo, _hi in R_CIF[("A", 2)]:
        assert cur[tt][0] == pytest.approx(est, abs=1e-9)
    # a type that one group does not have, a group without events, and a table without any event
    only1 = [1 if (s == 2 and i < 20) else s for i, s in enumerate(CR_STATUS)]
    res = cuminc.cumulative_incidence(_cr_table(only1), {})
    assert any("\"A\": no events of type Event 2" in n for n in res["notes"])
    assert "A: Event 2" not in [s["title"] for s in res["sections"]] and "B: Event 2" in [s["title"] for s in res["sections"]]
    none_a = [0 if i < 20 else s for i, s in enumerate(CR_STATUS)]
    res = cuminc.cumulative_incidence(_cr_table(none_a), {})
    assert any("\"A\": no events" in n for n in res["notes"]) and res["sections"][1]["rows"][0] == ["A", 20, 0, 0, 20]
    with pytest.raises(TableError, match="no events"):
        cuminc.cumulative_incidence(_cr_table([0] * 40), {})
    with pytest.raises(TableError, match="There are no data"):
        cuminc.cumulative_incidence({"type": "survival", "groups": ["A"], "nrep": 1, "rowLabels": [], "values": []}, {})


def test_cumulative_incidence_with_one_type_of_event_is_one_minus_kaplan_meier(english):
    # every event of the same type: nothing competes. R (group B, see above): 1 - survfit(Surv(time, status > 0) ~ 1, conf.type="log-log")
    one = [1 if s else 0 for s in CR_STATUS]
    res = cuminc.cumulative_incidence(_cr_table(one), {"tabulate": "fraction"})
    cur = _curve(res, "B: Event 1")
    assert cur[4.1] == pytest.approx([0.25625, 0.1153308967, 0.5109218492], abs=1e-9)
    assert cur[15.5] == pytest.approx([0.8826420455, 0.6259202918, 0.9906131618], abs=1e-9)
    assert any("only one type of event" in n for n in res["notes"]) and "kaplan_meier_estimator" in res["methods"][0]
    assert not any(s_["title"].endswith("Any event") for s_ in res["sections"])
    ns = _run_notebook("cumulative_incidence", _cr_table(one), {})
    assert list(ns["curves"][("B", 1)].set_index("time").loc[4.1]) == pytest.approx([0.25625, 0.1153308967, 0.5109218492], abs=1e-9)
    assert cuminc.cumulative_incidence(_cr_table(one), {"ci": "none"})["sections"][0]["rows"][1][4] == pytest.approx(88.26420455, abs=1e-6)


def test_cumulative_incidence_graph_and_japanese():
    old = lang.current()
    lang.set("ja")
    try:
        res = server.analyze(server.AnalyzeReq(kind="cumulative_incidence", table=_cr_table(), options={}))
        assert isinstance(res, dict) and res["title"] == "累積発生率(競合リスク)"
        assert any("群の間の検定は行っていません" in n for n in res["notes"])
        g = res["graph"]
        assert g["table"]["type"] == "survcurves" and [c["name"] for c in g["table"]["curves"]][:3] == ["A: イベント 1", "A: イベント 2", "A: いずれかのイベント"]
        assert [c["color"] for c in g["table"]["curves"]] == [0, 0, 0, 1, 1, 1] and [c["ls"] for c in g["table"]["curves"]][:3] == ["-", "--", ":"]
        for spec in ({}, {"survError": "ci"}, {"survScale": "fraction", "legend": False}):
            assert plots.render(g["table"], {**g["spec"], **spec}, "svg").startswith(b"<?xml")
        ax = Figure().subplots()
        plots._draw_survcurves(ax, g["table"], plots.Style({"survError": "ci"}, "survcurves"))
        assert ax.get_ylabel() == "累積発生率 (%)" and len(ax.lines) == 6 and len(ax.collections) == 6  # a band for each curve
        assert max(ax.lines[0].get_ydata()) == pytest.approx(67.04381753, abs=1e-6)
    finally:
        lang.set(old)
    # the estimated survival curves of a Cox model (the other user of this graph) keep their look
    ax = Figure().subplots()
    plots._draw_survcurves(ax, {"type": "survcurves", "curves": [{"name": "a", "t": [0, 1, 2], "s": [1, 0.8, 0.5]}, {"name": "b", "t": [0, 1, 2], "s": [1, 0.9, 0.7]}]}, plots.Style({"survError": "ci"}, "survcurves"))
    assert len(ax.lines) == 2 and not ax.collections and [ln.get_linestyle() for ln in ax.lines] == ["-", "-"]


def test_cumulative_incidence_notebook_gives_the_same_numbers_without_tychestat(english):
    ns = _run_notebook("cumulative_incidence", _cr_table(), {"conf": 90})
    app = cuminc.cumulative_incidence(_cr_table(), {"conf": 90, "tabulate": "fraction"})
    for (g, typ) in R_CIF:
        nb = ns["curves"][(g, typ)]
        cur = _curve(app, f"{g}: Event {typ}")
        for _, row in nb.iterrows():
            assert cur[row["time"]][0] == pytest.approx(row["cumulative incidence"], abs=1e-12)
            if row["cumulative incidence"] > 0:
                assert cur[row["time"]][1:] == pytest.approx([row["lower"], row["upper"]], abs=1e-12)
    nb = ns["curves"][("B", "any")].set_index("time")
    assert list(nb.loc[9.9]) == pytest.approx([0.6088068182, 0.4243913302, 0.7970625310], abs=1e-9)  # R survfit, 90%, see above


def test_the_new_analyses_are_registered_everywhere():
    for kind in ("nonlinear_compare", "cumulative_incidence"):
        assert kind in server.ANALYSES and kind in nbcode.GENERATORS


def test_notebook_cases_of_this_batch_cover_both_analyses():
    import json
    import pathlib
    cases = json.loads((pathlib.Path(__file__).parent / "data" / "notebook_cases_d.json").read_text(encoding="utf-8"))
    assert {c["kind"] for c in cases} == {"nonlinear_compare", "cumulative_incidence"}
