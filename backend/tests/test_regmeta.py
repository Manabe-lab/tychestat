"""Robust, negative binomial and ordinal logistic regression, partial correlation and meta-analysis (regmeta.py),
checked against R: MASS::rlm, MASS::glm.nb, MASS::polr / ordinal::clm, ppcor, metafor and meta.

The regression and correlation data are synthetic (drawn once with numpy and written out below, so that the R
reference values stay valid). The meta-analysis data are public textbook data sets: the BCG vaccine trials
(Colditz et al. 1994, JAMA 271:698-702; metafor::dat.bcg) and the stroke-unit trials of Normand (1999,
Stat Med 18:321-359; metafor::dat.normand1999).

R reference code (R 4.x; MASS 7.3, ordinal, ppcor 1.1, metafor 4.x, meta 8.x), with `d` = the data below as a data frame:
see the comment above each block of reference values.
"""
import numpy as np
import pytest

from statbench import lang, nbcode, plots, regmeta, server
from statbench.tables import TableError

# ------------------------------------------------------------------ data
ROB_Y = [10.5, 14.35, 11.93, 20.35, 10.32, 7.12, 11.75, 11.38, 11.03, 3.15, 15.54, 8.96, 2.64, 8.81, 7.2, 10.06, 11.24, 8.51, 9.56, 11.82, 7.78, 5.78, 12.31, 7.39, 4.7, 21.72, 8.2, 6.52,
    4.26, 9.45]
ROB_X = [5.07, 7.72, 7.45, 3.98, 4.4, 3.95, 6.14, 4.89, 6.49, 1.31, 8.13, 4.81, 6.36, 4.73, 4.24, 5.93, 6.65, 4.59, 4.69, 6.37, 3.26, 1.97, 5.79, 3.66, 1.16, 3.37, 4.06, 2.61, 2.02, 5.07]
NB_Y = [3, 9, 0, 9, 8, 0, 1, 7, 1, 3, 1, 2, 0, 1, 0, 9, 2, 2, 2, 4, 3, 1, 0, 10, 1, 10, 2, 2, 1, 2, 2, 1, 0, 0, 4, 10, 0, 0, 0, 10, 3, 6, 2, 1, 3, 5, 5, 0, 3, 1, 5, 4, 7, 0, 2, 18, 0, 6,
    8, 3]
NB_X = [-0.01, 1.05, 0.74, 0.72, 1.62, -1.21, -0.63, -1.32, -0.11, 1.0, -0.02, 0.5, -1.91, 0.15, -0.91, 1.78, 0.89, 0.95, -0.06, 0.61, 0.66, -0.34, -0.5, -0.11, -0.61, -0.59, -0.28, -0.73,
    0.77, -1.6, 0.82, -0.63, -0.55, -1.35, -0.14, -0.25, 0.19, -0.53, 0.09, 1.82, 0.41, -0.57, 0.95, -0.13, 0.59, 0.61, -0.39, -1.93, -0.35, 0.55, -0.38, 0.44, 0.98, -0.54, 1.23,
    1.62, 1.08, 1.17, 1.1, 2.25]
ORD_Y = [3, 0, 3, 1, 2, 2, 2, 2, 3, 2, 2, 0, 2, 3, 2, 2, 1, 0, 2, 2, 3, 1, 2, 2, 1, 3, 0, 3, 1, 1, 2, 2, 3, 0, 3, 1, 0, 1, 1, 3, 2, 0, 1, 1, 1, 1, 0, 0, 3, 3, 0, 0, 3, 0, 0, 1, 2, 3, 0, 1,
    1, 2, 0, 1, 2, 3, 3, 0, 0, 0, 1, 2, 2, 1, 1, 3, 1, 1, 1, 2, 1, 2, 2, 0, 0, 1, 0, 0, 1, 1]
ORD_X = [1.83, -3.08, 0.96, 0.07, 1.32, 0.39, 1.83, 0.03, -0.52, 0.58, 0.43, -0.36, -0.25, 0.72, 0.7, -0.49, -0.37, -1.81, 1.68, -0.22, 1.34, 0.42, 1.94, 1.54, 0.32, 1.48, -0.95, 1.26,
    -1.48, 0.34, 1.06, 0.22, -0.37, -0.81, -0.34, 1.05, 0.89, -0.26, -1.25, 0.67, -1.45, -0.53, -0.73, 0.74, 0.24, 0.46, 0.27, -0.68, 0.54, 1.41, -0.04, 0.63, -0.13, 1.03, 0.67,
    0.88, 0.35, 1.64, -0.36, -0.33, -0.59, 0.61, -0.62, -0.64, 0.73, 1.16, 0.57, -2.68, -0.95, -1.07, -1.21, -0.41, 1.82, -0.31, -0.74, 0.7, 0.07, 0.12, -0.69, -0.0, 0.43, -1.91,
    -1.61, 1.08, 0.84, -0.51, -1.02, -0.19, -1.19, -0.34]
PC_A = [0.696, -0.979, -1.573, -2.925, -0.353, 1.248, 0.033, 0.512, 1.023, -0.882, 2.652, -0.877, 0.374, 2.74, -0.114, 0.114, -0.512, 0.335, -2.127, -0.647, 1.694, 0.211, -0.24, 0.373,
    0.415, 0.152, 0.579, -1.66, 0.591, -0.674, 0.786, -0.021, -0.998, -0.072, -1.007, 1.013, -0.029, 0.853, -1.115, 1.619]
PC_B = [0.394, 0.386, -0.719, -4.026, -0.03, 0.705, 0.442, 1.944, 1.712, 0.186, 1.481, -0.673, 0.733, 3.828, -0.734, 0.683, -0.082, -1.19, -3.166, -0.202, 0.518, -1.016, 0.655, 0.658,
    0.179, 0.258, 0.174, -2.197, 0.131, -0.287, 2.107, -0.492, -1.067, -0.29, -2.267, 1.265, 0.838, 0.009, -0.282, 1.048]
PC_C = [1.796, 0.685, -1.772, -5.659, -0.607, -0.236, -1.115, 0.883, 2.761, -0.635, 2.229, -2.734, -0.052, 2.054, 0.147, -0.175, -0.435, -0.258, -2.943, 0.419, 1.88, -0.578, 0.247, 1.077,
    1.733, 0.339, 1.922, -2.635, 0.232, -2.074, 2.215, -1.244, -2.158, 0.675, -2.144, 0.462, 1.268, 0.417, 0.027, 1.15]
PC_D = [3.545, 3.611, 0.638, 1.107, 0.561, 0.754, 0.775, 3.563, 1.717, 0.534, 2.516, 1.537, 0.649, 0.516, 0.917, 1.77, 0.51, 1.048, 0.064, 1.158, 1.948, 1.567, 1.467, 2.989, 0.622, 2.143,
    0.341, 0.25, 3.24, 1.257, 0.305, 1.24, 0.34, 0.563, 0.645, 1.307, 5.899, 0.268, 0.657, 1.224]
LEVELS = ["none", "mild", "moderate", "severe"]
# (study, vaccinated: cases, non-cases, control: cases, non-cases) - metafor::dat.bcg
BCG = [("Aronson 1948", 4, 119, 11, 128), ("Ferguson & Simes 1949", 6, 300, 29, 274), ("Rosenthal et al 1960", 3, 228, 11, 209), ("Hart & Sutherland 1977", 62, 13536, 248, 12619),
       ("Frimodt-Moller et al 1973", 33, 5036, 47, 5761), ("Stein & Aronson 1953", 180, 1361, 372, 1079), ("Vandiviere et al 1973", 8, 2537, 10, 619), ("TPT Madras 1980", 505, 87886, 499, 87892),
       ("Coetzee & Berjak 1968", 29, 7470, 45, 7232), ("Rosenthal et al 1961", 17, 1699, 65, 1600), ("Comstock et al 1974", 186, 50448, 141, 27197), ("Comstock & Webster 1969", 5, 2493, 3, 2338),
       ("Comstock et al 1976", 27, 16886, 29, 17825)]
# (source, n1, mean1, sd1, n2, mean2, sd2) - metafor::dat.normand1999
NORMAND = [("Edinburgh", 155, 55, 47, 156, 75, 64), ("Orpington-Mild", 31, 27, 7, 32, 29, 4), ("Orpington-Moderate", 75, 64, 17, 71, 119, 29), ("Orpington-Severe", 18, 66, 20, 18, 137, 48),
           ("Montreal-Home", 8, 14, 8, 13, 18, 11), ("Montreal-Transfer", 57, 19, 7, 52, 18, 4), ("Newcastle", 34, 52, 45, 33, 41, 34), ("Umea", 110, 21, 16, 183, 31, 27), ("Uppsala", 60, 30, 27, 52, 23, 20)]


def mv(**cols):
    names = list(cols)
    n = len(cols[names[0]])
    return {"type": "multiple", "groups": names, "values": [[[cols[c][i] if isinstance(cols[c][i], str) else repr(float(cols[c][i]))] for c in names] for i in range(n)]}


def rob_table():
    return mv(y=ROB_Y, x=ROB_X, g=["a", "b", "c"] * 10)


def nb_table():
    return mv(y=NB_Y, x=NB_X, g=["a", "b"] * 30)


def ord_table(as_text=True):
    return mv(y=[LEVELS[i] for i in ORD_Y] if as_text else ORD_Y, x=ORD_X, g=["a", "b", "c"] * 30)


def pc_table():
    return mv(a=PC_A, b=PC_B, c=PC_C, d=PC_D)


def bcg_table():
    return mv(study=[r[0] for r in BCG], tpos=[r[1] for r in BCG], tn=[r[1] + r[2] for r in BCG], cpos=[r[3] for r in BCG], cn=[r[3] + r[4] for r in BCG])


BCG_OPT = {"input": "prop", "label": "study", "e1": "tpos", "t1": "tn", "e2": "cpos", "t2": "cn"}


def normand_table():
    return mv(source=[r[0] for r in NORMAND], n1=[r[1] for r in NORMAND], m1=[r[2] for r in NORMAND], sd1=[r[3] for r in NORMAND],
              n2=[r[4] for r in NORMAND], m2=[r[5] for r in NORMAND], sd2=[r[6] for r in NORMAND])


NORMAND_OPT = {"input": "smd", "label": "source", "m1": "m1", "sd1": "sd1", "n1": "n1", "m2": "m2", "sd2": "sd2", "n2": "n2"}


def sec(res, i):
    return res["sections"][i]["rows"]


def col(res, i, j):
    return [r[j] for r in sec(res, i)]


def run_nb(kind, table, opt):
    ns = {}
    exec(nbcode.PRELUDE, ns)
    exec(nbcode.data_cell("t1", table), ns)
    src = nbcode.GENERATORS[kind]("t1", table, opt)
    assert "statbench" not in src and "tychestat" not in src.lower()
    exec(src, ns)
    return ns


# ------------------------------------------------------------------ robust regression
# R: library(MASS); d$g <- factor(d$g)
#    f <- rlm(y ~ x + g, d, maxit=200, acc=1e-10); summary(f)$coefficients; f$s; f$w
#    f <- rlm(y ~ x + g, d, psi=psi.bisquare, maxit=200, acc=1e-10)   # Tukey's biweight, c = 4.685
#    f <- rlm(y ~ x, d, maxit=200, acc=1e-10)
# MASS divides the MAD by 0.6745, statsmodels by qnorm(0.75) = 0.67449: the scale, and through it the fit, differ in the 5th to 6th digit.
# The standard errors differ by about 0.15%: MASS::summary.rlm and statsmodels (cov="H1") implement Huber's H1 with small differences.
R_RLM = {"huber": {"coef": [2.9901683610, 1.3332574416, 0.9477766077, -0.5768072682], "se": [0.5751784949, 0.1177547815, 0.5154191623, 0.4947422267], "scale": 0.878002831, "w4": 0.098},
         "tukey": {"coef": [2.4930583638, 1.4669414946, 0.3920778578, -0.7245993230], "se": [0.5124596519, 0.1049145176, 0.4592166203, 0.4407943474], "scale": 0.9623259348, "w4": 0.0}}
R_RLM_X = {"coef": [2.491293329, 1.443896553], "se": [0.6082474333, 0.1210593564], "scale": 1.144556887, "w": {3: 0.1271, 7: 0.8421, 12: 0.1704, 25: 0.1072}}


@pytest.mark.parametrize("norm", ["huber", "tukey"])
def test_robust_regression_matches_r(norm):
    r = regmeta.robust_regression(rob_table(), {"y": "y", "x": ["x", "g"], "norm": norm})
    ref = R_RLM[norm]
    assert col(r, 0, 1) == pytest.approx(ref["coef"], rel=2e-5)
    assert col(r, 0, 2) == pytest.approx(ref["se"], rel=3e-3)
    assert sec(r, 1)[0][1] == pytest.approx(ref["scale"], rel=5e-5)
    w = col(r, 2, 4)
    assert len(w) == 30 and w[3] == pytest.approx(ref["w4"], abs=5e-4)
    assert sec(r, 2)[3][0] == "4"  # the table row of the first outlier
    assert all(0 <= v <= 1 for v in w)
    # z = estimate / SE and the asymptotic (normal) P value, as statsmodels reports them
    from scipy import stats
    for row in sec(r, 0):
        assert row[4] == pytest.approx(row[1] / row[2], rel=1e-9)
        assert row[5] == pytest.approx(2 * stats.norm.sf(abs(row[4])), rel=1e-9)
    assert any("漸近" in n for n in r["notes"])
    assert r["graph"]["table"]["type"] == "bubble" and r["graph"]["table"]["size"] == pytest.approx(w)
    ns = run_nb("robust_regression", rob_table(), {"y": "y", "x": ["x", "g"], "norm": norm})
    assert list(ns["fit"].params) == pytest.approx(col(r, 0, 1), rel=1e-12)
    assert list(ns["weights"]["weight"]) == pytest.approx(w, rel=1e-12)


def test_robust_regression_one_predictor_and_xy_table():
    r = regmeta.robust_regression(rob_table(), {"y": "y", "x": ["x"]})
    assert col(r, 0, 1) == pytest.approx(R_RLM_X["coef"], rel=2e-5)
    assert col(r, 0, 2) == pytest.approx(R_RLM_X["se"], rel=3e-3)
    w = col(r, 2, 4)
    for i, v in R_RLM_X["w"].items():
        assert w[i] == pytest.approx(v, abs=5e-4)
    assert sum(1 for v in w if v < 1) == 4 == sec(r, 1)[2][1]
    g = r["graph"]["table"]
    assert g["x"] == pytest.approx(ROB_X) and g["y"] == pytest.approx(ROB_Y)
    b0, b1 = col(r, 0, 1)
    assert g["line"]["y"] == pytest.approx([b0 + b1 * v for v in g["line"]["x"]], rel=1e-10)  # the line drawn is the fitted line
    assert plots.render(g, r["graph"]["spec"], "svg").startswith(b"<?xml")
    # the same data as an XY table: the same fit, with the line on the data's graph
    xy = {"type": "xy", "groups": ["Y"], "nrep": 1, "rowLabels": [repr(v) for v in ROB_X], "values": [[[repr(v)]] for v in ROB_Y]}
    rx = regmeta.robust_regression(xy, {})
    rows = {row[0]: row[1] for row in sec(rx, 0)}
    assert rows["傾き"] == pytest.approx(b1, rel=1e-10) and rows["Y 切片"] == pytest.approx(b0, rel=1e-10)
    assert rows["傾きの SE"] == pytest.approx(col(r, 0, 2)[1], rel=1e-10)
    assert rows["重みが 1 より小さい点の数"] == 4
    assert rx["curves"][0]["group"] == "Y" and len(rx["curves"][0]["x"]) == 2
    assert [row[3] for row in sec(rx, 1)] == pytest.approx(w, rel=1e-9)
    ns = run_nb("robust_regression", xy, {})
    assert ns["fits"]["Y"]["slope"] == pytest.approx(b1, rel=1e-12)
    # a 90% interval is narrower than the 95% interval
    lo95, hi95 = (float(v) for v in sec(r, 0)[1][3].split(" 〜 "))
    lo90, hi90 = (float(v) for v in sec(regmeta.robust_regression(rob_table(), {"y": "y", "x": ["x"], "conf": 90}), 0)[1][3].split(" 〜 "))
    assert lo95 < lo90 < hi90 < hi95


def test_robust_regression_refuses_what_it_cannot_fit():
    with pytest.raises(TableError):
        regmeta.robust_regression(rob_table(), {"norm": "andrews"})
    line = mv(y=[2.0 * i + 1 for i in range(12)], x=list(range(12)))  # every point on the line: the MAD is 0
    with pytest.raises(TableError):
        regmeta.robust_regression(line, {})
    with pytest.raises(TableError):
        regmeta.robust_regression(mv(y=ROB_Y, x=ROB_X, x2=[2 * v for v in ROB_X]), {})  # collinear predictors


# ------------------------------------------------------------------ negative binomial regression
# R: library(MASS); f <- glm.nb(y ~ x + g, d, control=glm.control(epsilon=1e-12, maxit=200))
#    summary(f)$coefficients; c(f$theta, 1/f$theta, logLik(f), AIC(f)); p <- glm(y ~ x + g, poisson, d); c(logLik(p), AIC(p))
# Standard errors: statsmodels inverts the observed information of the joint likelihood of the coefficients and alpha. The same in R:
#    X <- model.matrix(f); nll <- function(p) -sum(dnbinom(d$y, size=1/p[4], mu=exp(X %*% p[1:3]), log=TRUE))
#    sqrt(diag(solve(numDeriv::hessian(nll, c(coef(f), 1/f$theta)))))
# summary(glm.nb) itself uses the expected information with theta held at its estimate: 0.18989, 0.13421, 0.24832 (up to 1.6% smaller here).
R_NB = {"coef": [0.6654012407, 0.4871348700, 0.6810705613], "se": [0.1903229467, 0.1363668115, 0.2484333039], "se_alpha": 0.1815045127, "se_glm_nb": [0.1898860202, 0.1342050605, 0.2483221495],
        "theta": 1.7899233020, "alpha": 0.5586831564, "ll": -132.8945217348, "aic": 273.7890434696, "pois_ll": -152.5831097, "pois_aic": 311.1662195}


def test_negative_binomial_matches_r():
    r = regmeta.negbin_regression(nb_table(), {"y": "y", "x": ["x", "g"]})
    assert col(r, 0, 1) == pytest.approx(R_NB["coef"], rel=1e-5)
    assert col(r, 0, 2) == pytest.approx(R_NB["se"], rel=2e-5) and col(r, 0, 2) == pytest.approx(R_NB["se_glm_nb"], rel=2e-2)
    assert sec(r, 2)[0][2] == pytest.approx(R_NB["se_alpha"], rel=2e-5)
    from scipy import stats
    lo, hi = (float(v) for v in sec(r, 2)[0][3].split(" 〜 "))  # Wald interval of alpha
    assert [lo, hi] == pytest.approx([R_NB["alpha"] - stats.norm.ppf(0.975) * R_NB["se_alpha"], R_NB["alpha"] + stats.norm.ppf(0.975) * R_NB["se_alpha"]], abs=6e-5)
    assert col(r, 1, 1) == pytest.approx(np.exp(R_NB["coef"]), rel=1e-5)  # rate ratios
    assert sec(r, 2)[0][1] == pytest.approx(R_NB["alpha"], rel=1e-5) and sec(r, 2)[1][1] == pytest.approx(R_NB["theta"], rel=1e-5)
    fit = {row[0]: row[1] for row in sec(r, 3)}
    assert fit["対数尤度"] == pytest.approx(R_NB["ll"], rel=1e-9) and fit["AIC"] == pytest.approx(R_NB["aic"], rel=1e-9)
    assert sec(r, 4)[0][1:] == pytest.approx([R_NB["ll"], R_NB["aic"]], rel=1e-9)
    assert sec(r, 4)[1][1:] == pytest.approx([R_NB["pois_ll"], R_NB["pois_aic"]], rel=1e-9)
    assert not any("P" in str(c) for c in r["sections"][4]["columns"])  # no test against the Poisson model
    ns = run_nb("negbin_regression", nb_table(), {"y": "y", "x": ["x", "g"]})
    assert list(ns["fit"].params) == pytest.approx(col(r, 0, 1) + [sec(r, 2)[0][1]], rel=1e-10)
    assert ns["poisson"].llf == pytest.approx(R_NB["pois_ll"], rel=1e-9)


def test_negative_binomial_refuses_bad_counts_and_data_without_overdispersion():
    t = nb_table()
    with pytest.raises(TableError):
        regmeta.negbin_regression({**t, "values": t["values"][:-1] + [[["1.5"], ["0.1"], ["a"]]]}, {})
    rng = np.random.default_rng(1)
    under = mv(y=[int(v) for v in rng.binomial(10, 0.5, 50)], x=[round(float(v), 2) for v in rng.normal(size=50)])  # less variable than Poisson
    with pytest.raises(TableError, match="Poisson"):
        regmeta.negbin_regression(under, {})


# ------------------------------------------------------------------ ordinal logistic regression
# R: library(ordinal); d$y <- factor(d$y, levels=c("none","mild","moderate","severe"), ordered=TRUE); d$g <- factor(d$g)
#    f <- clm(y ~ x + g, data=d); summary(f)$coefficients; logLik(f); AIC(f)          # logit (MASS::polr agrees to 5 digits)
#    f <- MASS::polr(y ~ x + g, d, Hess=TRUE, method="probit"); summary(f)$coefficients; logLik(f)
R_CLM = {"coef": [0.9465531826, 0.5410980317, -0.4512920585], "se": [0.2216549996, 0.4822221574, 0.4920214148], "p": [1.951318841e-05, 2.618229665e-01, 3.590271808e-01],
         "thr": [-1.2608223591, 0.3281406793, 1.8708442794], "ll": -111.6478914, "aic": 235.2957827}
R_POLR_PROBIT = {"coef": [0.5578169272, 0.3380730387, -0.2351778081], "se": [0.1273302352, 0.2861478232, 0.2857921327], "thr": [-0.7311095899, 0.2090929238, 1.1133488631], "ll": -111.9696963}


def test_ordinal_logistic_matches_r():
    opt = {"y": "y", "x": ["x", "g"], "levels": LEVELS}
    r = regmeta.ordinal_regression(ord_table(), opt)
    assert col(r, 0, 1) == pytest.approx(R_CLM["coef"], rel=1e-6)
    assert col(r, 0, 2) == pytest.approx(R_CLM["se"], rel=1e-5)
    assert col(r, 0, 5) == pytest.approx(R_CLM["p"], rel=1e-5)
    assert col(r, 1, 1) == pytest.approx(np.exp(R_CLM["coef"]), rel=1e-6)  # odds ratios
    assert col(r, 2, 1) == pytest.approx(R_CLM["thr"], rel=1e-6) and col(r, 2, 0) == ["none | mild", "mild | moderate", "moderate | severe"]
    fit = {row[0]: row[1] for row in sec(r, 3)}
    assert fit["対数尤度"] == pytest.approx(R_CLM["ll"], rel=1e-9) and fit["AIC"] == pytest.approx(R_CLM["aic"], rel=1e-9)
    assert any("検定していません" in n for n in r["notes"])  # the proportional-odds assumption
    # the same levels entered as the numbers 0-3: numeric order is the default
    rn = regmeta.ordinal_regression(ord_table(as_text=False), {"y": "y", "x": ["x", "g"]})
    assert col(rn, 0, 1) == pytest.approx(col(r, 0, 1), rel=1e-9) and col(rn, 2, 0) == ["0 | 1", "1 | 2", "2 | 3"]
    # the reversed order turns the signs round
    rr = regmeta.ordinal_regression(ord_table(), {**opt, "levels": LEVELS[::-1]})
    assert col(rr, 0, 1) == pytest.approx([-v for v in col(r, 0, 1)], rel=1e-5)
    # text levels without an order are sorted: mild < moderate < none < severe
    assert "mild < moderate < none < severe" in str(sec(regmeta.ordinal_regression(ord_table(), {"y": "y"}), 4))
    ns = run_nb("ordinal_regression", ord_table(), opt)
    assert list(ns["fit"].params[:3]) == pytest.approx(col(r, 0, 1), rel=1e-10) and list(ns["thresholds"]) == pytest.approx(col(r, 2, 1), rel=1e-10)
    ns = run_nb("ordinal_regression", ord_table(as_text=False), {"y": "y", "x": ["x", "g"]})
    assert list(ns["fit"].params[:3]) == pytest.approx(col(r, 0, 1), rel=1e-9)


def test_ordinal_probit_matches_r_and_bad_input_is_refused():
    r = regmeta.ordinal_regression(ord_table(), {"y": "y", "x": ["x", "g"], "levels": LEVELS, "link": "probit"})
    assert col(r, 0, 1) == pytest.approx(R_POLR_PROBIT["coef"], rel=1e-4)
    assert col(r, 0, 2) == pytest.approx(R_POLR_PROBIT["se"], rel=1e-4)
    assert col(r, 1, 1) == pytest.approx(R_POLR_PROBIT["thr"], rel=1e-4)  # no odds ratios with the probit link: the thresholds come second
    assert {row[0]: row[1] for row in sec(r, 2)}["対数尤度"] == pytest.approx(R_POLR_PROBIT["ll"], rel=1e-8)
    two = mv(y=["lo", "hi"] * 10, x=ROB_X[:20])
    with pytest.raises(TableError, match="3"):
        regmeta.ordinal_regression(two, {})
    with pytest.raises(TableError):
        regmeta.ordinal_regression(ord_table(), {"link": "cloglog"})
    sep = mv(y=["a"] * 8 + ["b"] * 8 + ["c"] * 8, x=list(range(24)))  # X separates the levels completely
    with pytest.raises(TableError):
        regmeta.ordinal_regression(sep, {})
    with pytest.raises(TableError, match="30"):
        regmeta.ordinal_regression(mv(y=ROB_Y, x=ROB_X), {})  # a measurement, not an ordinal scale: 30 different values


# ------------------------------------------------------------------ partial correlation
# R: library(ppcor); pcor.test(d$b, d$c, d[, c("a","d")]); pcor.test(d$b, d$c, d[, c("a","d")], method="spearman"); pcor.test(d$b, d$c, d[, "a"])
#    pcor(d)$estimate; pcor(d)$p.value; pcor(d, method="spearman")
#    CI (Fisher z, n reduced by the number of covariates gp): tanh(atanh(r) + c(-1, 1) * qnorm(0.975) / sqrt(n - gp - 3))
R_PCOR = {"pearson": (0.4442968216, 0.005198148967, [0.1452429465, 0.6689643014]), "spearman": (0.4155576958, 0.009469692807, None), "one": (0.4769712624, 0.002140201972)}
R_PCOR_SPEARMAN_CI90 = [0.1628173295, 0.6171207336]
R_PCOR_MATRIX = [[1.0, 0.44514775930, 0.4474222616, -0.14772366609], [0.4451477593, 1.0, 0.4442968216, 0.08804915575], [0.4474222616, 0.44429682159, 1.0, 0.21902879618], [-0.1477236661, 0.08804915575, 0.2190287962, 1.0]]
R_PCOR_P = [[None, 0.005102652833, 0.004854812140, 0.3761134543], [0.005102652833, None, 0.005198148967, 0.5991224271], [0.004854812140, 0.005198148967, None, 0.1864379681], [0.376113454288, 0.599122427123, 0.186437968100, None]]
R_PCOR_MATRIX_SPEARMAN = [[1.0, 0.3965015497, 0.45357413334, -0.05345049263], [0.39650154970, 1.0, 0.41555769582, 0.19287854398], [0.45357413334, 0.4155576958, 1.0, 0.09880390476], [-0.05345049263, 0.1928785440, 0.09880390476, 1.0]]


def test_partial_correlation_matches_r():
    r = regmeta.partial_correlation(pc_table(), {"x": "b", "y": "c", "covar": ["a", "d"]})
    rows = sec(r, 0)
    assert rows[0][1] == pytest.approx(R_PCOR["pearson"][0], rel=1e-9) and rows[2][1] == pytest.approx(R_PCOR["pearson"][1], rel=1e-8)
    assert [float(v) for v in rows[1][1].split(" 〜 ")] == pytest.approx(R_PCOR["pearson"][2], abs=6e-5)  # shown with 4 significant digits
    assert rows[6][1] == 40
    r = regmeta.partial_correlation(pc_table(), {"x": "b", "y": "c", "covar": ["a", "d"], "method": "spearman", "conf": 90})
    assert sec(r, 0)[0][1] == pytest.approx(R_PCOR["spearman"][0], rel=1e-9) and sec(r, 0)[2][1] == pytest.approx(R_PCOR["spearman"][1], rel=1e-8)
    assert [float(v) for v in sec(r, 0)[1][1].split(" 〜 ")] == pytest.approx(R_PCOR_SPEARMAN_CI90, abs=6e-5)
    r = regmeta.partial_correlation(pc_table(), {"x": "b", "y": "c", "covar": ["a"]})
    assert sec(r, 0)[0][1] == pytest.approx(R_PCOR["one"][0], rel=1e-9) and sec(r, 0)[2][1] == pytest.approx(R_PCOR["one"][1], rel=1e-8)
    # no covariates chosen = all the other numeric variables
    assert sec(regmeta.partial_correlation(pc_table(), {"x": "b", "y": "c"}), 0)[0][1] == pytest.approx(R_PCOR["pearson"][0], rel=1e-9)
    ns = run_nb("partial_correlation", pc_table(), {"x": "b", "y": "c", "covar": ["a", "d"]})
    assert ns["res"]["r"].iloc[0] == pytest.approx(R_PCOR["pearson"][0], rel=1e-9) and list(ns["ci"]) == pytest.approx(R_PCOR["pearson"][2], abs=1e-6)
    assert list(ns["res"]["CI95"].iloc[0]) == pytest.approx(np.round(ns["ci"], 2), abs=1e-9)  # pingouin's own CI column is this interval, rounded


@pytest.mark.parametrize("method,ref", [("pearson", R_PCOR_MATRIX), ("spearman", R_PCOR_MATRIX_SPEARMAN)])
def test_partial_correlation_matrix_matches_r(method, ref):
    r = regmeta.partial_correlation(pc_table(), {"mode": "matrix", "method": method})
    got = [row[1:] for row in sec(r, 0)]
    for a, b in zip(got, ref):
        assert a == pytest.approx(b, rel=1e-8)
    if method == "pearson":
        for a, b in zip([row[1:] for row in sec(r, 1)], R_PCOR_P):
            assert a == [pytest.approx(v, rel=1e-8) if v is not None else None for v in b]
        import pandas as pd
        import pingouin  # noqa: F401 - registers DataFrame.pcorr
        assert np.asarray(got, float) == pytest.approx(pd.DataFrame({"a": PC_A, "b": PC_B, "c": PC_C, "d": PC_D}).pcorr().to_numpy(), rel=1e-9)
    assert r["graph"]["table"]["type"] == "heatmap" and plots.render(r["graph"]["table"], r["graph"]["spec"], "svg").startswith(b"<?xml")
    ns = run_nb("partial_correlation", pc_table(), {"mode": "matrix", "method": method})
    assert ns["r"].to_numpy() == pytest.approx(np.asarray(got, float), rel=1e-12)


def test_partial_correlation_refuses_bad_input():
    with pytest.raises(TableError):
        regmeta.partial_correlation(mv(a=PC_A, b=PC_B), {})  # nothing to control for
    with pytest.raises(TableError):
        regmeta.partial_correlation(mv(a=PC_A, b=PC_B, c=[2 * v for v in PC_A], d=PC_D), {"mode": "matrix"})  # linearly dependent
    t = mv(a=PC_A, b=PC_B, c=PC_C, g=["u", "v"] * 20)
    assert sec(regmeta.partial_correlation(t, {"x": "a", "y": "b"}), 0)[5][1] == "c"  # the text column is not a covariate
    with pytest.raises(TableError):
        regmeta.partial_correlation(pc_table(), {"method": "kendall"})
    with pytest.raises(TableError, match="数値"):
        regmeta.partial_correlation(t, {"x": "a", "y": "g"})  # a text column chosen as a variable
    with pytest.raises(TableError, match="数値"):
        regmeta.partial_correlation(t, {"mode": "matrix", "vars": ["a", "b", "g"]})


# ------------------------------------------------------------------ meta-analysis
# R: library(metafor); es <- escalc(measure="RR", ai=tpos, bi=tneg, ci=cpos, di=cneg, data=dat.bcg)     # also measure="OR", "RD"
#    f <- rma(yi, vi, data=es, method="FE")   # also "DL", "PM" (control=list(tol=1e-12, maxiter=1000))
#    c(f$beta, f$se, f$ci.lb, f$ci.ub, f$QE, f$QEp, f$I2, f$tau2); weights(f)
# metafor's I² under PM is computed from the PM tau²; statsmodels always reports (Q - df) / Q, which equals metafor's I² under DL.
R_META = {
    "rr": {"fe": [-0.4302851637, 0.04049875171, -0.5096612584, -0.3509090689], "dl": [-0.7141172221, 0.1787420895, -1.06444528, -0.3637891641], "pm": [-0.7149681535, 0.1808921915, -1.069510334, -0.360425973],
           "q": 152.2330081, "qp": 1.996764591e-26, "i2": 92.11734685, "tau2": {"dl": 0.3087602629, "pm": 0.3180684522}},
    "or": {"fe": [-0.4361390761, 0.04226545699, -0.5189778496, -0.3533003026], "dl": [-0.7473923497, 0.192262849, -1.124220609, -0.3705640902], "pm": [-0.7454603905, 0.1867903365, -1.111562723, -0.3793580584],
           "q": 163.1649152, "qp": 1.188772591e-28, "i2": 92.64547774, "tau2": {"dl": 0.3663434067, "pm": 0.3412051022}},
    "diff": {"fe": [-0.0009142634685, 0.0002260339297, -0.00135728183, -0.000471245107], "dl": [-0.007055263566, 0.001563390207, -0.01011945207, -0.003991075066],
             "pm": [-0.02528083988, 0.01108680388, -0.04701057618, -0.003551103579], "q": 276.4737127, "qp": 4.020805972e-52, "i2": 95.65962352, "tau2": {"dl": 1.873474993e-05, "pm": 0.001494193545}},
}
R_BCG_YI = [-0.88931133392, -1.58538865720, -1.34807314830, -1.44155119002, -0.21754732221, -0.78611558582, -1.62089822360, 0.01195233352, -0.46941764874, -1.37134480347, -0.33935882834, 0.44591340057, -0.01731394822]
R_BCG_VI = [0.325584765004, 0.194581121398, 0.415367965368, 0.020010031902, 0.051210172170, 0.006905618456, 0.223017247572, 0.003961579298, 0.056434210463, 0.073024793613, 0.012412213972, 0.532505845200, 0.071404659684]
R_BCG_W_DL = [5.036492, 6.347329, 4.412027, 9.717646, 8.875377, 10.121060, 6.007914, 10.216343, 8.748417, 8.368252, 9.947532, 3.797697, 8.403914]
R_BCG_W_FE = [0.503755, 0.842913, 0.394866, 8.196633, 3.202779, 23.750934, 0.735436, 41.401390, 2.906303, 2.246016, 13.213991, 0.308006, 2.296977]
R_BCG_DL_CI90 = [-1.008121796, -0.4201126478]  # rma(yi, vi, data=es, method="DL", level=90)


@pytest.mark.parametrize("stat", ["rr", "or", "diff"])
@pytest.mark.parametrize("method", ["dl", "pm"])
def test_meta_analysis_of_two_proportions_matches_metafor(stat, method):
    r = regmeta.meta_analysis(bcg_table(), {**BCG_OPT, "statistic": stat, "method_re": method})
    ref = R_META[stat]
    assert sec(r, 0)[0][1:] == pytest.approx(ref["fe"], rel=1e-8)
    assert sec(r, 0)[1][1:] == pytest.approx(ref[method], rel=1e-6)
    het = {row[0]: row[1] for row in sec(r, -3)}
    assert het["Cochran の Q"] == pytest.approx(ref["q"], rel=1e-9) and het["自由度"] == 12 and het["P 値(Q 検定)"] == pytest.approx(ref["qp"], rel=1e-7)
    assert het["I² (%)"] == pytest.approx(ref["i2"], rel=1e-9) and het["τ²(研究間の分散)"] == pytest.approx(ref["tau2"][method], rel=1e-6)
    if stat != "diff":  # the ratios are the exponentiated log ratios
        assert sec(r, 1)[1][1:] == pytest.approx(np.exp([ref[method][0], ref[method][2], ref[method][3]]), rel=1e-6)
    else:
        assert len(r["sections"]) == 4


def test_meta_analysis_studies_weights_confidence_level_and_forest_plot():
    r = regmeta.meta_analysis(bcg_table(), BCG_OPT)
    st = sec(r, 3)
    assert [row[0] for row in st] == [b[0] for b in BCG]
    assert [row[1] for row in st] == pytest.approx(R_BCG_YI, rel=1e-9) and [row[2] ** 2 for row in st] == pytest.approx(R_BCG_VI, rel=1e-9)
    assert [row[5] for row in st] == pytest.approx(R_BCG_W_FE, abs=1e-6) and [row[6] for row in st] == pytest.approx(R_BCG_W_DL, abs=1e-6)
    assert sec(regmeta.meta_analysis(bcg_table(), {**BCG_OPT, "conf": 90}), 0)[1][3:] == pytest.approx(R_BCG_DL_CI90, rel=1e-8)
    g = r["graph"]["table"]
    assert g["type"] == "forest" and g["ratio"] and len(g["studies"]) == 13 and [p["model"] for p in g["pooled"]] == ["fixed", "random"]
    assert g["pooled"][1]["eff"] == pytest.approx(R_META["rr"]["dl"][0], rel=1e-8) and g["studies"][0]["lo"] == pytest.approx(st[0][3])
    for spec in ({}, {"forestExp": False, "forestWeights": "fe", "forestValues": False, "title": "BCG", "xLabel": "log RR", "xMin": -3, "xMax": 2, "frame": "box", "fontSize": 8, "heightMm": 90}):
        for fmt in ("svg", "png", "pdf"):
            assert len(plots.render(g, {**r["graph"]["spec"], **spec}, fmt)) > 1000
    # the same effects entered directly, with their standard errors or variances
    eff = mv(name=[b[0] for b in BCG], yi=R_BCG_YI, se=[float(np.sqrt(v)) for v in R_BCG_VI], vi=R_BCG_VI)
    for opt in ({"input": "se", "effect": "yi", "se": "se", "label": "name"}, {"input": "var", "effect": "yi", "se": "vi", "label": "name"}):
        r2 = regmeta.meta_analysis(eff, opt)
        assert sec(r2, 0)[1][1:] == pytest.approx(R_META["rr"]["dl"], rel=1e-8) and len(r2["sections"]) == 4 and not r2["graph"]["table"]["ratio"]
    ns = run_nb("meta_analysis", bcg_table(), BCG_OPT)
    assert ns["summary"].loc["random effect", "eff"] == pytest.approx(R_META["rr"]["dl"][0], rel=1e-8) and ns["res"].tau2 == pytest.approx(R_META["rr"]["tau2"]["dl"], rel=1e-8)


# R: library(meta); m <- metacont(n1i, m1i, sd1i, n2i, m2i, sd2i, data=metadat::dat.normand1999, sm="SMD", method.smd="Hedges", method.tau="DL", exact.smd=FALSE)   # also "PM"
#    cbind(m$TE, m$seTE); c(m$TE.common, m$seTE.common, m$TE.random, m$seTE.random, m$Q, m$tau2)
# exact.smd=FALSE: the small-sample correction 1 - 3 / (4 N - 9) and the variance N / (n1 n2) + g² / (2 (N - 3.94)) of Hedges & Olkin (1985), which
# statsmodels.effectsize_smd uses. With the exact correction (gamma functions; the default of meta 8 and of metafor) the pooled values differ by up to 5e-4:
# fixed effect -0.4078109, DerSimonian-Laird -0.5293556.
R_SMD_TE = [-0.3551697577, -0.3479430167, -2.3175726892, -1.8880355422, -0.3840000000, 0.1721491455, 0.2720541325, -0.4245964294, 0.2895569881]
R_SMD_SE = [0.1143121951, 0.2540334451, 0.2152262264, 0.4082951991, 0.4541417896, 0.1921345073, 0.2455639315, 0.1219312594, 0.1904872268]
R_SMD = {"fe": [-0.4076610514, 0.06166833282], "dl": [-0.5292846833, 0.2582766023], "pm": [-0.5361895419, 0.3091325362], "q": 122.3468753, "tau2": {"dl": 0.5347368002, "pm": 0.792766202},
         "exact": {"fe": -0.407810872, "dl": -0.5293555571}}


@pytest.mark.parametrize("method", ["dl", "pm"])
def test_meta_analysis_of_standardized_mean_differences_matches_r_meta(method):
    r = regmeta.meta_analysis(normand_table(), {**NORMAND_OPT, "method_re": method})
    st = sec(r, 2)
    assert [row[1] for row in st] == pytest.approx(R_SMD_TE, rel=1e-9) and [row[2] for row in st] == pytest.approx(R_SMD_SE, rel=1e-9)
    tol = 1e-8 if method == "dl" else 5e-5  # Paule-Mandel is iterative
    assert sec(r, 0)[0][1:3] == pytest.approx(R_SMD["fe"], rel=1e-8) and sec(r, 0)[1][1:3] == pytest.approx(R_SMD[method], rel=tol)
    het = {row[0]: row[1] for row in sec(r, 1)}
    assert het["Cochran の Q"] == pytest.approx(R_SMD["q"], rel=1e-8) and het["τ²(研究間の分散)"] == pytest.approx(R_SMD["tau2"][method], rel=tol)
    assert sec(r, 0)[0][1] == pytest.approx(R_SMD["exact"]["fe"], rel=1e-3)  # close to, but not the same as, the exact correction
    assert any("Hedges" in n for n in r["notes"])


def test_meta_analysis_refuses_bad_input():
    with pytest.raises(TableError):
        regmeta.meta_analysis(mv(yi=[0.1], se=[0.2]), {})  # one study
    with pytest.raises(TableError):
        regmeta.meta_analysis(mv(yi=[0.1, 0.2, 0.3], se=[0.2, 0.0, 0.1]), {})  # a standard error of 0
    zero = mv(e1=[0, 3, 5], t1=[20, 30, 40], e2=[2, 6, 9], t2=[20, 30, 40])
    with pytest.raises(TableError):
        regmeta.meta_analysis(zero, {"input": "prop", "statistic": "rr"})  # a group without events: no log risk ratio
    assert len(sec(regmeta.meta_analysis(zero, {"input": "prop", "statistic": "diff"}), 0)) == 2  # the risk difference exists
    with pytest.raises(TableError):
        regmeta.meta_analysis(bcg_table(), {**BCG_OPT, "t1": "tpos"})  # one column in two roles
    with pytest.raises(TableError):
        regmeta.meta_analysis(bcg_table(), {**BCG_OPT, "method_re": "reml"})
    # without a column of names the studies are numbered by their table rows
    assert [row[0] for row in sec(regmeta.meta_analysis(mv(yi=[0.1, 0.2, 0.4], se=[0.2, 0.1, 0.1]), {}), 2)] == ["研究 1", "研究 2", "研究 3"]


# ------------------------------------------------------------------ the app around the analyses
# test_notebook_matches_app.py runs these cases too: the exported notebook must reproduce every P value of the app
NB_CASES = [
    {"kind": "robust_regression", "table": rob_table(), "options": {"y": "y", "x": ["x", "g"]}},
    {"kind": "robust_regression", "table": rob_table(), "options": {"y": "y", "x": ["x"], "norm": "tukey", "conf": 90, "transforms": {"x": "ln"}}},
    {"kind": "robust_regression", "table": {"type": "xy", "groups": ["Y"], "nrep": 1, "rowLabels": [repr(v) for v in ROB_X], "values": [[[repr(v)]] for v in ROB_Y]}, "options": {}},
    {"kind": "negbin_regression", "table": nb_table(), "options": {"y": "y", "x": ["x", "g"]}},
    {"kind": "negbin_regression", "table": nb_table(), "options": {"y": "y", "x": ["x"], "conf": 99}},
    {"kind": "ordinal_regression", "table": ord_table(), "options": {"y": "y", "x": ["x", "g"], "levels": LEVELS}},
    {"kind": "ordinal_regression", "table": ord_table(), "options": {"y": "y", "link": "probit", "ref_rule": "last"}},
    {"kind": "ordinal_regression", "table": ord_table(as_text=False), "options": {"y": "y", "x": ["x"]}},
    {"kind": "partial_correlation", "table": pc_table(), "options": {"x": "b", "y": "c", "covar": ["a", "d"]}},
    {"kind": "partial_correlation", "table": pc_table(), "options": {"x": "b", "y": "c", "covar": ["a"], "method": "spearman", "conf": 90}},
    {"kind": "partial_correlation", "table": pc_table(), "options": {"mode": "matrix"}},
    {"kind": "partial_correlation", "table": pc_table(), "options": {"mode": "matrix", "method": "spearman", "vars": ["a", "b", "c"]}},
    {"kind": "meta_analysis", "table": bcg_table(), "options": BCG_OPT},
    {"kind": "meta_analysis", "table": bcg_table(), "options": {**BCG_OPT, "statistic": "diff", "method_re": "pm", "conf": 90}},
    {"kind": "meta_analysis", "table": normand_table(), "options": NORMAND_OPT},
]
KINDS = ["robust_regression", "negbin_regression", "ordinal_regression", "partial_correlation", "meta_analysis"]


def test_the_analyses_are_registered_everywhere():
    import pathlib
    static = pathlib.Path(server.__file__).parent / "static"
    js = (static / "analyze_regmeta.js").read_text(encoding="utf-8")
    for k in KINDS:
        assert k in server.ANALYSES and k in nbcode.GENERATORS and f'"{k}"' in js
    assert "analyze_regmeta.js" in (static / "analyze.js").read_text(encoding="utf-8") and "guide_regmeta.js" in (static / "guide.js").read_text(encoding="utf-8")
    guide = (static / "guide_regmeta.js").read_text(encoding="utf-8")
    for entry in ("robust", "negbin", "ordinal", "pcorr", "meta"):
        assert f'entry: "{entry}"' in guide and f"{entry}:" in js


@pytest.mark.parametrize("i", range(len(NB_CASES)), ids=lambda i: f"{NB_CASES[i]['kind']}-{i}")
def test_results_in_both_languages_and_through_the_server(i):
    c = NB_CASES[i]
    old = lang.current()
    try:
        out = {}
        for code in ("ja", "en"):
            lang.set(code)
            res = server.analyze(server.AnalyzeReq(kind=c["kind"], table=c["table"], options=c["options"]))
            assert isinstance(res, dict), bytes(res.body).decode("utf-8")
            assert res["title"] and res["sections"] and res["notes"] and res["methods"] and res["references"]
            out[code] = res
        assert out["ja"]["title"] != out["en"]["title"]
        assert out["ja"]["notes"][0] != out["en"]["notes"][0]
        text = str(out["en"]["sections"]) + str(out["en"]["notes"]) + out["en"]["title"]
        assert not any("぀" <= ch <= "ヿ" or "一" <= ch <= "鿿" for ch in text), "Japanese text in the English result"
        assert "Prism" not in str(out)
    finally:
        lang.set(old)


def test_guide_examples_can_be_analysed():
    """The example tables of the analysis guide (guide_regmeta.js), with the options the guide presets."""
    y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 30.5, 18.1, 19.9, 22.3, 9.0, 26.1, 27.8]
    r = regmeta.robust_regression(mv(Response=y, Dose=list(range(1, 15))), {"y": "Response", "x": ["Dose"]})
    assert sec(r, 0)[1][1] == pytest.approx(2.0, abs=0.1) and sec(r, 1)[2][1] >= 2  # the two outliers are down-weighted
    counts = [2, 0, 5, 1, 9, 3, 14, 2, 4, 22, 6, 1, 12, 3, 25, 7, 41, 9, 18, 66]
    r = regmeta.negbin_regression(mv(Colonies=counts, Treatment=["ctrl"] * 10 + ["drug"] * 10, Dose=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4] * 2), {"y": "Colonies"})
    assert sec(r, 2)[0][1] > 0.1  # overdispersed
    score = [0, 1, 0, 1, 2, 1, 0, 2, 1, 3, 1, 2, 1, 2, 1, 3, 2, 3, 0, 3, 2, 3, 2, 1]
    age = [8, 9, 10, 12, 14, 15, 9, 16, 11, 18, 13, 17] * 2
    r = regmeta.ordinal_regression(mv(Score=score, Treatment=["ctrl"] * 12 + ["drug"] * 12, Age=age), {"y": "Score"})
    assert col(r, 2, 0) == ["0 | 1", "1 | 2", "2 | 3"] and sec(r, 1)[0][1] > 1
    a = [4.1, 5.0, 5.2, 6.3, 6.1, 7.4, 7.0, 8.2, 8.9, 9.1, 5.6, 7.9]
    b = [10.2, 11.9, 11.1, 13.4, 14.0, 14.2, 15.9, 16.1, 17.8, 17.0, 12.8, 15.0]
    r = regmeta.partial_correlation(mv(A=a, B=b, Age=[31, 38, 42, 47, 51, 55, 60, 63, 68, 72, 44, 58]), {"x": "A", "y": "B", "covar": ["Age"]})
    assert abs(sec(r, 0)[0][1]) < abs(sec(r, 0)[7][1])  # the correlation shrinks once age is accounted for


def test_notebook_graph_section_draws_the_robust_line_on_an_xy_graph():
    from statbench import notebook
    xy = {"type": "xy", "groups": ["Y"], "nrep": 1, "rowLabels": [repr(v) for v in ROB_X], "values": [[[repr(v)]] for v in ROB_Y]}
    project = {"name": "p", "tables": [{**xy, "id": "T", "name": "data"}], "analyses": [{"id": "A", "name": "robust", "kind": "robust_regression", "tableId": "T", "options": {}}],
               "graphs": [{"id": "G", "name": "g", "tableId": "T", "analysisId": "A", "spec": {}}]}
    nb = notebook.build(project, "test")
    src = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    assert "regmeta.robust_regression(g1_table" in src[-1] and "regmeta" in src[-2]
    ns = {}
    exec(src[-2], ns)
    exec(src[-1].replace("show_graph(g1_table, g1_spec)", ""), ns)
    assert len(ns["g1_spec"]["curves"]) == 1 and len(plots.render(ns["g1_table"], ns["g1_spec"], "svg")) > 1000
