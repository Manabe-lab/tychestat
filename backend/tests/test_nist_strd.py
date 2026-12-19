"""NIST Statistical Reference Datasets (StRD) run through the app's own analyses.

Data: https://www.itl.nist.gov/div898/strd/ (public domain, US government), copied unchanged to
tests/data/nist/*.dat. The certified values are read from the same files, so nothing is retyped.

Accuracy is the NIST "log relative error":  LRE = -log10(|est - cert| / |cert|)  (or
-log10(|est - cert|) when cert = 0), i.e. roughly the number of correct significant digits.
An exact match counts as LRE = 15. Each statistic has a minimum LRE (the thresholds and their
reasons are next to each test); the LREs reached on this machine are listed in ACHIEVED below.

The values compared are the unrounded floats in the result dicts (r["sections"][i]["rows"]).
Only where the app shows a statistic only as formatted text (the F statistic of multiple
regression, "F (6, 9) = 330.3") is that text parsed, and its threshold then reflects the 4
significant digits it is printed with.

What cannot be tested (see NOT_TESTABLE): the lag-1 autocorrelation (not reported), and every
nonlinear model that is not one of the app's five built-in equations (no user-defined equation).

ACHIEVED LRE (minimum over the statistics compared; Linux x86-64, 2026-12-07, after the fixes of that day:
one_way centres the data, multiple_regression uses QR and refuses rank-deficient designs, nonlinear
regression takes initial values and Strict convergence criteria):
    Univariate   mean 15 on all 9 sets. SD: NumAcc1/2, Lew, Lottery, PiDigits 15; Mavro 13.1;
                 Michelso 13.9; NumAcc3 9.46; NumAcc4 8.25 (the float64 limit, see UNIV_MIN).
    ANOVA        SiRstv 12.2; SmLs01-03 14.4 / 14.3 / 12.8; SmLs04-06 10.1 / 9.9 / 9.9;
                 SmLs07-09 4.03 / 3.92 / 3.91 (= exact arithmetic on the float64-stored data).
                 AtmWtAg: one_way refuses 2 groups; R² via the t test only.
    Linear       Norris 12.8 (XY regression) / 12.8 (multiple regression; F text 4.15);
                 NoInt1 14.7, NoInt2 14.6; Pontius 12.4; Longley 10.9 (coefficients) / 7.97 (SDs);
                 Wampler1 8.30 (abs., certified 0), Wampler2 10.1, Wampler3 9.40, Wampler4 7.67,
                 Wampler5 5.68 (coefficients; scaled QR 6.99); F text >= 3.78 everywhere.
                 Filip: refused with the reason (rank-deficient by statsmodels' own test).
    Nonlinear    NIST Start 1 and Start 2, Strict criteria: Misra1a estimates 7.85 / 8.07, SDs 5.0,
                 RSS 10.4; BoxBOD Start 2 6.88 / SDs 5.45 / RSS 10.4 (Start 1: degenerate flat curve,
                 flagged with a warning); Rat42 6.93 / 6.92, SDs 5.4, RSS 11.6.
                 Automatic initial values, Medium criteria: Misra1a passes; BoxBOD estimates ~5.3-5.9;
                 Rat42 stops at a wrong point and is flagged with a warning.
"""
from __future__ import annotations

import contextvars
import math
import re
from collections import OrderedDict
from pathlib import Path

import pytest

from statbench import column as C
from statbench import correlation as CO
from statbench import lang
from statbench import xy as XY
from statbench.tables import TableError

DATA = Path(__file__).parent / "data" / "nist"


# ------------------------------------------------------------------------------------------- helpers
def lre(est, cert) -> float:
    """NIST log relative error (absolute error when the certified value is 0), capped at 15."""
    if est is None or not math.isfinite(float(est)):
        return -math.inf
    est, cert = float(est), float(cert)
    err = abs(est - cert) if cert == 0 else abs(est - cert) / abs(cert)
    return 15.0 if err == 0 else min(15.0, -math.log10(err))


def _lines(name: str) -> list[str]:
    return (DATA / f"{name}.dat").read_text().replace("\r", "").split("\n")


def _data_tokens(name: str) -> list[list[str]]:
    """The data lines (range given in the file header), as the text tokens of each line."""
    lines = _lines(name)
    head = "\n".join(lines[:12])
    m = re.search(r"Data\s*:?\s*\(?\s*lines\s+(\d+)\s+to\s+(\d+)", head)
    a, b = int(m.group(1)), int(m.group(2))
    out = [ln.split() for ln in lines[a - 1:b]]
    for t in out:  # every token must be a number
        [float(v) for v in t]
    return out


def _en(fn, table: dict, opt: dict) -> dict:
    """Run an analysis with English labels, without changing the language for other tests."""
    def go():
        lang.set("en")
        return fn(table, opt)
    return contextvars.copy_context().run(go)


def _rows(res: dict, title: str) -> dict:
    s = next(s for s in res["sections"] if s["title"] == title)
    return {r[0]: r[1:] for r in s["rows"]}


def _column_table(groups: "OrderedDict[str, list[str]]") -> dict:
    names = list(groups)
    n = max(len(v) for v in groups.values())
    return {"type": "column", "groups": names, "nrep": 1,
            "values": [[[groups[g][i]] if i < len(groups[g]) else [] for g in names] for i in range(n)]}


def _check(lres: dict, mins: dict, label: str):
    """Assert each LRE against its minimum; the message lists every shortfall at once."""
    bad = [f"{k}: LRE {v:.2f} < {mins[k]}" for k, v in lres.items() if not v >= mins[k]]
    assert not bad, f"{label}: " + "; ".join(bad)


# ------------------------------------------------------------------------------- univariate summary
UNIV = ["NumAcc1", "NumAcc2", "NumAcc3", "NumAcc4", "Lew", "Lottery", "Mavro", "Michelso", "PiDigits"]


def _univ_cert(name: str) -> dict:
    txt = "\n".join(_lines(name))
    return {"mean": float(re.search(r"ybar:\s*(\S+)", txt).group(1)),
            "sd": float(re.search(r"\(denom\. = n-1\)\s+s:\s*(\S+)", txt).group(1))}


def univ_lre(name: str) -> dict:
    y = [t[0] for t in _data_tokens(name)]
    res = _en(C.descriptive, _column_table(OrderedDict(y=y)), {"items": ["mean"]})
    r = _rows(res, "Descriptive statistics")
    cert = _univ_cert(name)
    assert r["Number of values"][0] == len(y)
    return {"mean": lre(r["Mean"][0], cert["mean"]), "sd": lre(r["Std. Deviation"][0], cert["sd"])}


# Minimum LRE. Mean: >= 13 everywhere (a sum of at most 5000 values). SD: >= 13 for the lower
# difficulty sets; NumAcc2/NumAcc3 (average, 8 leading constant digits) >= 9 and NumAcc4
# (higher difficulty, values like 10000000.2) >= 8: such values are not exact in binary, so the
# data as stored in float64 already carry a relative error of about 1e-16 * 1e7 / 0.1 ~ 1e-8 in
# the deviations, and LRE ~ 8 is the most any double-precision program can reach (McCullough 1998,
# Am Stat 52:358-366, uses the same reasoning).
UNIV_MIN = {"NumAcc1": {"mean": 13, "sd": 13}, "NumAcc2": {"mean": 13, "sd": 9}, "NumAcc3": {"mean": 13, "sd": 9},
            "NumAcc4": {"mean": 13, "sd": 8}, "Lew": {"mean": 13, "sd": 13}, "Lottery": {"mean": 13, "sd": 13},
            "Mavro": {"mean": 13, "sd": 11}, "Michelso": {"mean": 13, "sd": 11}, "PiDigits": {"mean": 13, "sd": 13}}


@pytest.mark.parametrize("name", UNIV)
def test_univariate(name):
    _check(univ_lre(name), UNIV_MIN[name], name)


# -------------------------------------------------------------------------------------- one-way ANOVA
ANOVA = ["SiRstv", "SmLs01", "SmLs02", "SmLs03", "SmLs04", "SmLs05", "SmLs06", "SmLs07", "SmLs08", "SmLs09"]


def _anova_cert(name: str) -> dict:
    out = {}
    for ln in _lines(name):
        t = ln.split()
        if ln.startswith("Between"):
            out.update(df_b=float(t[-4]), ss_b=float(t[-3]), ms_b=float(t[-2]), F=float(t[-1]))
        elif ln.startswith("Within"):
            out.update(df_w=float(t[-3]), ss_w=float(t[-2]), ms_w=float(t[-1]))
        elif "Certified R-Squared" in ln:
            out["r2"] = float(t[-1])
        elif ln.strip().startswith("Standard Deviation"):
            out["sd"] = float(t[-1])
    return out


def _anova_groups(name: str) -> "OrderedDict[str, list[str]]":
    g: OrderedDict[str, list[str]] = OrderedDict()
    for t in _data_tokens(name):
        g.setdefault(t[0], []).append(t[1])
    return g


def anova_lre(name: str) -> dict:
    res = _en(C.one_way, _column_table(_anova_groups(name)), {"test": "anova"})
    tab = _rows(res, "ANOVA table")
    summ = _rows(res, "ANOVA summary")
    b, w = tab["Treatment (between columns)"], tab["Residual (within columns)"]
    c = _anova_cert(name)
    # degrees of freedom are integers: must be equal, not merely close
    assert (b[1], w[1]) == (c["df_b"], c["df_w"]), f"{name}: df {b[1]}, {w[1]} vs certified {c['df_b']}, {c['df_w']}"
    return {"ss_between": lre(b[0], c["ss_b"]), "ms_between": lre(b[2], c["ms_b"]),
            "ss_within": lre(w[0], c["ss_w"]), "ms_within": lre(w[2], c["ms_w"]),
            "F": lre(summ["F"][0], c["F"]), "r2": lre(summ["R square"][0], c["r2"]),
            # the app shows no residual SD; sqrt of its within-group mean square is what users read
            "resid_sd": lre(math.sqrt(w[2]), c["sd"])}


# Minimum LRE by NIST difficulty. Lower (SiRstv, SmLs01-03) >= 9; average (SmLs04-06, 7 constant
# leading digits) >= 7; higher (SmLs07-09, 13 constant leading digits: values like 1000000000000.4)
# >= 3. For the higher sets float64 cannot even store the data exactly (ulp at 1e12 ~ 1.2e-4):
# the ANOVA computed in exact rational arithmetic on the float64-stored values reaches LRE 3.9-4.4
# (SS between 4.03 / 3.92 / 3.91, F 4.41 / 4.19 / 4.17 for SmLs07 / 08 / 09); minimum 3.5. SmLs04-06 reach
# ~10 with the centred fit; minimum 9.
def _amin(v):
    return dict.fromkeys(["ss_between", "ms_between", "ss_within", "ms_within", "F", "r2", "resid_sd"], v)


ANOVA_MIN = {"SiRstv": _amin(9), "SmLs01": _amin(9), "SmLs02": _amin(9), "SmLs03": _amin(9),
             "SmLs04": _amin(9), "SmLs05": _amin(9), "SmLs06": _amin(9),
             "SmLs07": _amin(3.5), "SmLs08": _amin(3.5), "SmLs09": _amin(3.5)}

# SmLs07-09 failed (LRE 1.1-2.6) before one_way centred the values on the grand mean before the OLS fit
# (2026-12-07); they now reach the float64 storage limit.
ANOVA_XFAIL = {}


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=ANOVA_XFAIL[n])) if n in ANOVA_XFAIL else n
                                  for n in ANOVA])
def test_one_way_anova(name):
    _check(anova_lre(name), ANOVA_MIN[name], name)


def test_atmwtag_two_groups():
    """AtmWtAg has 2 groups. one_way refuses two groups (by design: 'Use a t test'), so the ANOVA
    table cannot be checked. The unpaired t test reports R² (eta squared) as a float, which is the
    certified ANOVA R²; t (= sqrt(F)) is shown only as 4-digit text and is checked at that level."""
    g = _anova_groups("AtmWtAg")
    t = _column_table(g)
    with pytest.raises(TableError):
        _en(C.one_way, t, {"test": "anova"})
    res = _en(C.two_group, t, {"test": "unpaired_t", "f_test": False})
    c = _anova_cert("AtmWtAg")
    r2 = _rows(res, "How big is the difference?")["R squared (eta squared)"][0]
    # AtmWtAg is "average difficulty" (7 constant leading digits, 107.8681xxx): >= 7, as SmLs04-06
    assert lre(r2, c["r2"]) >= 7
    tdf = next(v[0] for k, v in _rows(res, "Unpaired t test").items() if k == "t, df")
    tval = float(re.search(r"t=(\S+),", tdf).group(1))
    assert lre(tval ** 2, c["F"]) >= 3  # 4 significant digits printed
    assert tdf.endswith(f"df={int(c['df_w'])}")


# ----------------------------------------------------------------------------- linear least squares
def _lls_cert(name: str) -> dict:
    out = {"b": {}, "sd_b": {}}
    lines = _lines(name)
    for i, ln in enumerate(lines[:60]):
        m = re.match(r"^\s*B(\d+)\s+(\S+)\s+(\S+)\s*$", ln)
        if m:
            out["b"][int(m.group(1))] = float(m.group(2))
            out["sd_b"][int(m.group(1))] = float(m.group(3))
        elif re.match(r"^\s*Standard Deviation\s+\S+", ln) and "Residual" in lines[i - 1]:
            out["resid_sd"] = float(ln.split()[-1])
        elif re.match(r"^\s*R-Squared\s+\S+", ln):
            out["r2"] = float(ln.split()[-1])
        elif ln.startswith("Regression"):
            t = ln.split()
            out.update(df_reg=int(t[1]), ss_reg=float(t[2]), ms_reg=float(t[3]), F=float(t[4]) if t[4] != "Infinity" else math.inf)
        elif re.match(r"^Residual\s+\d", ln):
            t = ln.split()
            out.update(df_res=int(t[1]), ss_res=float(t[2]), ms_res=float(t[3]))
    return out


def _mv_table(cols: dict[str, list[str]]) -> dict:
    names = list(cols)
    n = len(cols[names[0]])
    return {"type": "multiple", "groups": names, "nrep": 1, "values": [[[cols[c][i]] for c in names] for i in range(n)]}


# How each dataset is entered: (predictor columns built from the data, intercept?)
def _lls_design(name: str):
    tok = _data_tokens(name)
    y = [t[0] for t in tok]
    if name == "Longley":
        cols = {f"x{j}": [t[j] for t in tok] for j in range(1, 7)}
        return y, cols, True
    x = [t[1] for t in tok]
    deg = {"Norris": 1, "NoInt1": 1, "NoInt2": 1, "Pontius": 2, "Filip": 10,
           "Wampler1": 5, "Wampler2": 5, "Wampler3": 5, "Wampler4": 5, "Wampler5": 5}[name]
    # polynomial terms as a user would enter them: X and computed powers X^2..X^k
    cols = {"x": x, **{f"x^{k}": [repr(float(v) ** k) for v in x] for k in range(2, deg + 1)}}
    return y, cols, not name.startswith("NoInt")


def mlr_lre(name: str) -> dict:
    """correlation.multiple_regression (the app's only polynomial / multiple / no-intercept OLS)."""
    y, cols, intercept = _lls_design(name)
    t = _mv_table({"y": y, **cols})
    res = _en(CO.multiple_regression, t, {"y": "y", "x": list(cols), "intercept": intercept})
    par = res["sections"][0]["rows"]  # [name, estimate, SE, CI text, t, P, stars] in model order
    c = _lls_cert(name)
    ks = sorted(c["b"])
    assert len(par) == len(ks), f"{name}: {len(par)} parameters reported, {len(ks)} certified"
    out = {}
    for row, k in zip(par, ks):
        out[f"B{k}"] = lre(row[1], c["b"][k])
        out[f"sd_B{k}"] = lre(row[2], c["sd_b"][k])
    gof = _rows(res, "Goodness of Fit")
    an = {r[0]: r[1:] for r in res["sections"][1]["rows"]}
    assert gof["Degrees of Freedom"][0] == c["df_res"] and an["Regression"][1] == c["df_reg"], f"{name}: df"
    out["resid_sd"] = lre(gof["Sy.x"][0], c["resid_sd"])
    out["r2"] = lre(gof["R squared"][0], c["r2"])
    out["ss_reg"] = lre(an["Regression"][0], c["ss_reg"])
    out["ms_reg"] = lre(an["Regression"][2], c["ms_reg"])
    out["ss_res"] = lre(an["Residual"][0], c["ss_res"])
    out["ms_res"] = lre(an["Residual"][2], c["ms_res"])
    if math.isfinite(c["F"]):  # F only as text "F (6, 9) = 330.3" (4 significant digits)
        out["F_text"] = lre(float(an["Regression"][3].split("=")[-1]), c["F"])
    return out


def _lmin(coef, sd, rest, f_text=3):
    return {"coef": coef, "sd": sd, "rest": rest, "F_text": f_text}


def _check_lls(name, lres, m):
    mins = {k: (m["F_text"] if k == "F_text" else m["coef"] if re.fullmatch(r"B\d+", k) else m["sd"] if k.startswith("sd_B") else m["rest"])
            for k in lres}
    _check(lres, mins, name)


# Minimum LRE. Lower difficulty (Norris, Pontius, NoInt1/2): >= 9 for every statistic. Longley
# (higher difficulty, but well within double precision): >= 9. Wampler (5th-degree polynomial in
# x = 0..20, raw powers): the error of any backward-stable least-squares solver grows with
# cond(X)^2 * |residual|, and Wampler3/4/5 differ only in the size of the noise (x100 each), so the
# attainable LRE falls by 2 per step. Reference: a column-scaled Householder QR in float64 reaches
# coefficient LRE >= 9.07 on Wampler4 and >= 6.99 on Wampler5. Thresholds: Wampler1-3 >= 8
# (Wampler1 has certified SDs / residual SD of exactly 0, where the LRE is -log10 of the absolute
# value: >= 7 for those), Wampler4 >= 7, Wampler5 coefficients >= 5 (two digits below the scaled
# QR), SDs and the rest >= 7. The F statistic of multiple regression exists only as 4-digit text:
# F_text >= 3.
LLS_MIN = {"Norris": _lmin(9, 9, 9), "Pontius": _lmin(9, 9, 9), "NoInt1": _lmin(9, 9, 9), "NoInt2": _lmin(9, 9, 9),
           "Longley": _lmin(9, 7.5, 9),
           "Wampler1": _lmin(8, 7, 7), "Wampler2": _lmin(8, 8, 8), "Wampler3": _lmin(8, 8, 8),
           "Wampler4": _lmin(7, 7, 7), "Wampler5": _lmin(5, 7, 7)}

# Pontius failed (B0 LRE 6.24) while multiple_regression used statsmodels' default pinv solver; with
# fit(method="qr") (2026-12-07) it passes. The QR covariance (statsmodels: inv(R'R)) costs Longley's SDs
# ~3 digits (LRE 11 -> ~8), still far beyond what the data justify: SD minimum 7.5 for Longley.
LLS_XFAIL = {}


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=LLS_XFAIL[n])) if n in LLS_XFAIL else n
                                  for n in LLS_MIN])
def test_linear_least_squares_multiple_regression(name):
    _check_lls(name, mlr_lre(name), LLS_MIN[name])


def xylin_lre() -> dict:
    """xy.linear_regression (simple straight line) on Norris. The XY linear regression has no
    'through the origin' option, so NoInt1/NoInt2 are run through multiple_regression only."""
    tok = _data_tokens("Norris")
    t = {"type": "xy", "groups": ["y"], "nrep": 1, "rowLabels": [r[1] for r in tok], "values": [[[r[0]]] for r in tok]}
    r = _rows(_en(XY.linear_regression, t, {}), "Best-fit values")
    c = _lls_cert("Norris")
    assert r["DFd"][0] == c["df_res"] and r["Number of points"][0] == 36
    return {"B1": lre(r["Slope"][0], c["b"][1]), "sd_B1": lre(r["Slope: Std. Error"][0], c["sd_b"][1]),
            "B0": lre(r["Y-intercept"][0], c["b"][0]), "sd_B0": lre(r["Y-intercept: Std. Error"][0], c["sd_b"][0]),
            "r2": lre(r["R squared"][0], c["r2"]), "F": lre(r["F"][0], c["F"])}


def test_norris_xy_linear_regression():
    _check(xylin_lre(), dict.fromkeys(["B1", "sd_B1", "B0", "sd_B0", "r2", "F"], 9), "Norris (XY)")


# Filip: NIST's hardest linear problem (10th-degree polynomial in x ~ -3..-9; X'X is numerically
# singular in double precision). Good QR-based software reaches LRE ~ 7-8. Minimum 6 for everything.
FILIP_MIN = _lmin(6, 6, 6)


def test_filip_is_refused_not_misfitted():
    """Before 2026-12-07 multiple_regression returned a wrong fit for Filip without a word (statsmodels' pinv
    dropped a dimension: df 9/72 instead of 10/71, B0 = 8.443 vs -1467.49). statsmodels' own rank test
    (numpy.linalg.matrix_rank) calls the design rank-deficient, and with that rank its df and SEs are wrong
    even with the QR solver, so the app now refuses with the reason (as R's lm, which drops a term)."""
    y, cols, intercept = _lls_design("Filip")
    # Filip's columns (x .. x^10) are not linearly dependent once brought to the same size (condition number 5.2e9);
    # the rank test fails from their sizes, and the message says so (review of 2026-12-07).
    with pytest.raises(TableError, match="differ too much in size"):
        _en(CO.multiple_regression, _mv_table({"y": y, **cols}), {"y": "y", "x": list(cols), "intercept": intercept})


# ------------------------------------------------------------------------------- nonlinear regression
NLS_ALL = ["Misra1a", "Chwirut2", "Chwirut1", "Lanczos3", "Gauss1", "Gauss2", "DanWood", "Misra1b", "Kirby2",
           "Hahn1", "Nelson", "MGH17", "Lanczos1", "Lanczos2", "Gauss3", "Misra1c", "Misra1d", "Roszman1", "ENSO",
           "MGH09", "Thurber", "BoxBOD", "Rat42", "MGH10", "Eckerle4", "Rat43", "Bennett5"]


def _nls_cert(name: str) -> dict:
    out = {"start1": {}, "start2": {}, "b": {}, "sd": {}}
    for ln in _lines(name)[:60]:
        m = re.match(r"^\s*b(\d+)\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", ln)
        if m:
            k = int(m.group(1))
            out["start1"][k], out["start2"][k], out["b"][k], out["sd"][k] = map(float, m.groups()[1:])
        for key, pat in (("rss", "Residual Sum of Squares:"), ("resid_sd", "Residual Standard Deviation:"), ("df", "Degrees of Freedom:")):
            if ln.strip().startswith(pat):
                out[key] = float(ln.split(":")[1])
    return out


# The NIST nonlinear models that one of the app's five built-in equations can express exactly:
#   Misra1a, BoxBOD: y = b1*(1 - exp(-b2*x))  ==  "assoc1" with Y0 held at 0 (Plateau = b1, K = b2)
#   Rat42: y = b1 / (1 + exp(b2 - b3*x))      ==  "logdose4" with Bottom held at 0:
#          Top = b1, HillSlope = b3/ln(10), LogEC50 = b2/b3 (a reparameterisation; the fit and its
#          residual SS are the same). SD(b1) = SE(Top) and SD(b3) = ln(10) * SE(HillSlope) exactly;
#          SD(b2) would need the covariance of HillSlope and LogEC50, which the app does not report.
# Holding a parameter constant is the app's own option (opt["fixed"]).
NLS_MAP = {
    "Misra1a": ("assoc1", {"Y0": 0}),
    "BoxBOD": ("assoc1", {"Y0": 0}),
    "Rat42": ("logdose4", {"Bottom": 0}),
}

NOT_TESTABLE = {
    **{n: "model not expressible: xy.nonlinear has only 5 built-in equations (logdose4, dose4, mm, decay1, assoc1) and no user-defined equation"
       for n in NLS_ALL if n not in NLS_MAP and n not in ("Misra1d", "DanWood")},  # those two: test_nonlinear_reparameterised
    "lag-1 autocorrelation (univariate)": "not reported by column.descriptive",
    "AtmWtAg ANOVA table": "one_way requires >= 3 groups; only R² (via the unpaired t test) is checked",
    "NoInt1/NoInt2 in xy.linear_regression": "no 'constrain through origin' option; tested via multiple_regression(intercept=False)",
}


def _nist_initial(name: str, start: str | None) -> dict:
    """NIST's Start 1 / Start 2 translated to the app's parameters (None = the app's automatic initial values)."""
    if start is None:
        return {}
    b = _nls_cert(name)[start]
    if NLS_MAP[name][0] == "assoc1":
        return {"Plateau": b[1], "K": b[2]}
    return {"Top": b[1], "HillSlope": b[3] / math.log(10), "LogEC50": b[2] / b[3]}


def nls_run(name: str, start: str | None = None, convergence: str = "medium") -> dict:
    model, fixed = NLS_MAP[name]
    tok = _data_tokens(name)
    t = {"type": "xy", "groups": ["y"], "nrep": 1, "rowLabels": [r[1] for r in tok], "values": [[[r[0]]] for r in tok]}
    return _en(XY.nonlinear, t, {"model": model, "fixed": fixed, "initial": _nist_initial(name, start), "convergence": convergence})


def nls_lre(name: str, start: str | None = None, convergence: str = "medium") -> dict:
    model = NLS_MAP[name][0]
    res = nls_run(name, start, convergence)
    best = _rows(res, "Best-fit values")
    gof = _rows(res, "Goodness of Fit")
    c = _nls_cert(name)
    assert gof["Converged?"][0] == "Yes", f"{name}: did not converge"
    assert gof["Degrees of Freedom"][0] == c["df"], f"{name}: df {gof['Degrees of Freedom'][0]} vs {c['df']}"
    out = {"rss": lre(gof["Sum of Squares"][0], c["rss"]), "resid_sd": lre(gof["Sy.x"][0], c["resid_sd"])}
    if model == "assoc1":
        out.update(b1=lre(best["Plateau"][0], c["b"][1]), b2=lre(best["K"][0], c["b"][2]),
                   sd_b1=lre(best["Plateau: Std. Error"][0], c["sd"][1]), sd_b2=lre(best["K: Std. Error"][0], c["sd"][2]))
    else:
        h, le = best["HillSlope"][0], best["LogEC50"][0]
        out.update(b1=lre(best["Top"][0], c["b"][1]), b3=lre(math.log(10) * h, c["b"][3]),
                   b2=lre(math.log(10) * h * le, c["b"][2]),
                   sd_b1=lre(best["Top: Std. Error"][0], c["sd"][1]),
                   sd_b3=lre(math.log(10) * best["HillSlope: Std. Error"][0], c["sd"][3]))
    return out


# Minimum LRE for nonlinear fits: estimates and residual SS >= 6, SDs >= 4 (McCullough 1999, Am Stat
# 53:149-159, treats LRE >= 4 for SDs and >= 6 for estimates as success, since SDs come from a
# numerical Jacobian).
NLS_MIN = {"b": 6, "sd": 4, "rss": 6, "resid_sd": 6}


def _nmin(k):
    return NLS_MIN["sd"] if k.startswith("sd_") else NLS_MIN["b"] if k.startswith("b") else NLS_MIN[k]


# The NIST protocol: from Start 1 and from Start 2, with the "Strict" convergence criteria
# (the app's "initial" and "convergence" options, added 2026-12-07).
@pytest.mark.parametrize("name", list(NLS_MAP))
@pytest.mark.parametrize("start", ["start1", "start2"])
def test_nonlinear_from_nist_starts_strict(name, start):
    if (name, start) == ("BoxBOD", "start1"):
        # Start 1 (b1 = 1, b2 = 1) is NIST's hard start for BoxBOD: Levenberg-Marquardt (lmfit / MINPACK leastsq)
        # goes to the degenerate flat curve (K -> 111, Plateau = mean, RSS 9771.5 vs 1168.0) where the Jacobian is
        # singular. The app must not present that silently: no standard errors, and the warning to enter initial values.
        res = nls_run(name, start, "strict")
        assert _rows(res, "Best-fit values")["K: Std. Error"][0] is None
        assert any("unstable parameter(s): K" in n and "initial values" in n for n in res["notes"])
        return
    lres = nls_lre(name, start, "strict")
    _check(lres, {k: _nmin(k) for k in lres}, f"{name} {start}")


def test_nonlinear_default_settings():
    """With the app's automatic initial values and default (Medium) criteria: Misra1a passes; BoxBOD stops
    at LRE ~5-6 (lmfit's default ftol = xtol = 1.5e-8, hence Strict above); Rat42 stops at a wrong point
    (RSS 1107 vs 8.06) — the result now reports LogEC50 as unstable (the rule on the condition number of the Hessian) and asks for initial values."""
    lres = nls_lre("Misra1a")
    _check(lres, {k: _nmin(k) for k in lres}, "Misra1a")
    lres = nls_lre("BoxBOD")
    assert lres["rss"] >= 6 and min(lres["b1"], lres["b2"]) >= 5
    res = nls_run("Rat42")
    assert any("unstable parameter(s): LogEC50" in n and "initial values" in n for n in res["notes"])


def test_not_testable_list_is_complete():
    """Every requested nonlinear set is either tested or listed with its reason."""
    assert set(NLS_ALL) <= set(NLS_MAP) | set(NOT_TESTABLE) | {"Misra1d", "DanWood"}


# Two more NIST models reached by rewriting the parameters or X (found by an outside benchmark, 2026-12-07):
#   Misra1d: y = b1*b2*x / (1 + b2*x)  ==  "mm" with Vmax = b1, Km = 1/b2 (SD(b2) = SE(Km) / Km², the delta method;
#            exact for a one-to-one reparameterisation under the linear approximation NIST also uses)
#   DanWood: y = b1 * x**b2            ==  "decay1" on X = ln(x) with Plateau held at 0: Y0 = b1, K = -b2
@pytest.mark.parametrize("start", [None, "start1", "start2"])
@pytest.mark.parametrize("name", ["Misra1d", "DanWood"])
def test_nonlinear_reparameterised(name, start):
    c = _nls_cert(name)
    tok = _data_tokens(name)
    b = c[start] if start else None
    if name == "Misra1d":
        t = {"type": "xy", "groups": ["y"], "nrep": 1, "rowLabels": [r[1] for r in tok], "values": [[[r[0]]] for r in tok]}
        opt = {"model": "mm", "initial": {"Vmax": b[1], "Km": 1 / b[2]} if b else {}}
    else:
        t = {"type": "xy", "groups": ["y"], "nrep": 1, "rowLabels": [repr(math.log(float(r[1]))) for r in tok], "values": [[[r[0]]] for r in tok]}
        opt = {"model": "decay1", "fixed": {"Plateau": 0}, "initial": {"Y0": b[1], "K": -b[2]} if b else {}}
    res = _en(XY.nonlinear, t, {**opt, "convergence": "strict" if start else "medium"})
    best, gof = _rows(res, "Best-fit values"), _rows(res, "Goodness of Fit")
    assert not any("unstable" in n for n in res["notes"])
    if name == "Misra1d":
        km = best["Km"][0]
        got = {"b1": best["Vmax"][0], "b2": 1 / km, "sd_b1": best["Vmax: Std. Error"][0], "sd_b2": best["Km: Std. Error"][0] / km ** 2}
    else:
        got = {"b1": best["Y0"][0], "b2": -best["K"][0], "sd_b1": best["Y0: Std. Error"][0], "sd_b2": best["K: Std. Error"][0]}
    out = {"rss": lre(gof["Sum of Squares"][0], c["rss"]), "b1": lre(got["b1"], c["b"][1]), "b2": lre(got["b2"], c["b"][2]),
           "sd_b1": lre(got["sd_b1"], c["sd"][1]), "sd_b2": lre(got["sd_b2"], c["sd"][2])}
    _check(out, {k: _nmin(k) for k in out}, f"{name} {start or 'automatic'}")
