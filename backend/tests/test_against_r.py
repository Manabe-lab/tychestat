"""Every analysis is checked against R (values from tests/reference.R, R 4.6).

Results are looked up by their Japanese labels (the default language without a request).
"""
import pytest

from statbench import column, grouped, repeated, xy

PG = [[4.17, 4.81, 6.31], [5.58, 4.17, 5.12], [5.18, 4.41, 5.54], [6.11, 3.59, 5.50], [4.50, 5.87, 5.37],
      [4.61, 3.83, 5.29], [5.17, 6.03, 4.92], [4.53, 4.89, 6.15], [5.33, 4.32, 5.80], [5.14, 4.69, 5.26]]
PLANT = {"type": "column", "groups": ["ctrl", "trt1", "trt2"], "nrep": 1,
         "values": [[[v] for v in row] for row in PG]}


def sec(result, title):
    """The rows of the section with this title, keyed by their first cell."""
    for s in result["sections"]:
        if s["title"] == title:
            return {r[0]: r[1:] for r in s["rows"]}
    raise AssertionError(f"no section {title!r}; have {[s['title'] for s in result['sections']]}")


def rows(result, i=0):
    return {r[0]: r[1:] for r in result["sections"][i]["rows"]}


def approx(v, rel=1e-6):
    return pytest.approx(v, rel=rel)


# ---------------------------------------------------------------- descriptive, normality
def test_descriptive_defaults():
    r = rows(column.descriptive(PLANT, {}))
    assert list(r) == ["値の数", "最小値", "最大値", "平均", "標準偏差 (SD)", "標準誤差 (SEM)"]
    assert r["平均"] == [approx(5.032), approx(4.661), approx(5.526)]


def test_descriptive_options():
    r = rows(column.descriptive(PLANT, {"items": ["quartiles", "cv", "geomean", "ci_mean"]}))
    assert (r["25 パーセンタイル"][0], r["75 パーセンタイル"][0]) == (approx(4.5225), approx(5.3925))  # R quantile type 6
    assert r["変動係数 (CV)"][0] == approx(0.115876665)
    assert r["幾何平均"][0] == approx(5.001881212)
    r7 = rows(column.descriptive(PLANT, {"items": ["quartiles"], "quantile": "linear"}))
    assert (r7["25 パーセンタイル"][0], r7["75 パーセンタイル"][0]) == (approx(4.55), approx(5.2925))  # R type 7


def test_normality_tests():
    res = column.normality(PLANT, {})
    assert sec(res, "Shapiro-Wilk 検定")["W"][0] == approx(0.9566814904)
    assert sec(res, "Shapiro-Wilk 検定")["P 値"][0] == approx(0.7474734438, rel=1e-5)
    ad = sec(res, "Anderson-Darling 検定")
    assert ad["A2*"][0] == approx(0.2828625937) and ad["P 値"][0] == approx(0.5546099131, rel=1e-5)  # nortest::ad.test
    assert sec(res, "Kolmogorov-Smirnov 検定(Lilliefors の P 値)")["KS distance"][0] == approx(0.1734716341)
    short = {"type": "column", "groups": ["a"], "nrep": 1, "values": [[[1]], [[2]], [[4]], [[3.5]]]}
    res = column.normality(short, {"tests": ["shapiro", "dagostino"]})
    assert sec(res, "D'Agostino-Pearson のオムニバス検定")["P 値"] == [None]
    assert sec(res, "Shapiro-Wilk 検定")["W"][0] is not None


# ---------------------------------------------------------------- two groups
def test_unpaired_t():
    res = column.two_group(PLANT, {"test": "unpaired_t", "a": "ctrl", "b": "trt1"})
    assert sec(res, "対応のない t 検定")["P 値"][0] == approx(0.249023166)
    assert sec(res, "対応のない t 検定")["t, df"][0] == "t=1.191, df=18"
    d = sec(res, "差の大きさ")
    assert d["平均の差 (ctrl − trt1)"][0] == approx(0.371)
    assert d["差の 95% CI 下限"][0] == approx(-0.2833003434) and d["差の 95% CI 上限"][0] == approx(1.025300343)
    assert d["R²(イータ二乗)"][0] == approx(0.07307759899)


def test_welch_t_one_sided_reversed_90():
    res = column.two_group(PLANT, {"test": "welch_t", "a": "ctrl", "b": "trt1", "tails": "one", "direction": "b_a", "conf": 90})
    main = sec(res, "Welch の補正つき対応のない t 検定")
    assert main["P 値"][0] == approx(0.1251912543)  # half the two-tailed value
    assert main["Welch の補正つき t, df"][0] == "t=-1.191, df=16.52"
    d = sec(res, "差の大きさ")
    assert d["平均の差 (trt1 − ctrl)"][0] == approx(-0.371)
    assert d["差の 90% CI 下限"][0] == approx(-0.9136742931) and d["差の 90% CI 上限"][0] == approx(0.1716742931)


def test_paired_and_ratio_paired_t():
    res = column.two_group(PLANT, {"test": "paired_t", "a": "ctrl", "b": "trt1"})
    assert sec(res, "対応のある t 検定")["P 値"][0] == approx(0.3462672871)
    assert sec(res, "差の大きさ")["95% CI 上限"][0] == approx(1.215460909)
    pairing = sec(res, "対応づけは有効だったか")
    assert pairing["相関係数 (r)"][0] == approx(-0.4576682771) and pairing["P 値(片側)"][0] == approx(0.90824422)
    res = column.two_group(PLANT, {"test": "ratio_paired_t", "a": "ctrl", "b": "trt1"})
    assert sec(res, "比の対応のある t 検定")["P 値"][0] == approx(0.3071197578)
    d = sec(res, "差の大きさ")
    assert d["比の幾何平均 (ctrl / trt1)"][0] == approx(1.086775885)
    assert d["95% CI 下限"][0] == approx(0.9133267781) and d["95% CI 上限"][0] == approx(1.293164563)


def test_mann_whitney_exact_with_ties():
    # ties present: R >= 4.6 still gives an exact P value; scipy's default would not
    res = column.two_group(PLANT, {"test": "mann_whitney", "a": "ctrl", "b": "trt1"})
    m = sec(res, "Mann-Whitney 検定")
    assert m["P 値"][0] == approx(0.1967568036) and m["正確な P 値か近似か?"][0] == "正確"
    assert m["Mann-Whitney U"][0] == 32.5  # the smaller of U and U'
    assert m["順位和 (ctrl, trt1)"][0] == "122.5, 87.5"
    lib_default = column.two_group(PLANT, {"test": "mann_whitney", "a": "ctrl", "b": "trt1", "p_method": "scipy"})
    m = sec(lib_default, "Mann-Whitney 検定")
    assert m["P 値"][0] == approx(0.1985957586) and m["正確な P 値か近似か?"][0] == "近似"  # R: exact=FALSE


def test_mann_whitney_exact_without_ties():
    a = [1.1, 2.3, 0.7, 3.9, 2.8, 5.1, 4.4, 1.9, 3.3, 2.2, 6.0, 0.4]
    b = [3.6, 5.5, 4.9, 7.2, 6.1, 2.9, 8.3, 5.8, 7.7, 4.1, 6.6, None]
    t = {"type": "column", "groups": ["a", "b"], "nrep": 1, "values": [[[x], [y]] for x, y in zip(a, b)]}
    m = sec(column.two_group(t, {"test": "mann_whitney"}), "Mann-Whitney 検定")
    assert m["Mann-Whitney U"][0] == 16 and m["P 値"][0] == approx(0.001294304027)
    m = sec(column.two_group(t, {"test": "mann_whitney", "p_method": "asymptotic"}), "Mann-Whitney 検定")
    assert m["P 値"][0] == approx(0.002315113883)


def test_kolmogorov_smirnov():
    m = sec(column.two_group(PLANT, {"test": "ks", "a": "ctrl", "b": "trt1"}), "Kolmogorov-Smirnov 検定")
    assert m["Kolmogorov-Smirnov D"][0] == approx(0.4) and m["P 値"][0] == approx(0.4175236528)


def test_wilcoxon_zero_differences_wilcoxon_and_pratt():
    a = [1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30, 2.0, 2.0]
    b = [0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29, 1.5, 2.0]
    t = {"type": "column", "groups": ["a", "b"], "nrep": 1, "values": [[[x], [y]] for x, y in zip(a, b)]}
    name = "Wilcoxon の対応のある符号付き順位検定"
    w = sec(column.two_group(t, {"test": "wilcoxon"}), name)
    assert w["P 値"][0] == approx(0.01953125)  # zero dropped; R: wilcox.test(d[d != 0])
    assert w["正・負の順位の和"][0] == "50, -5" and w["差が 0 の対の数(除外)"][0] == 1
    p = sec(column.two_group(t, {"test": "wilcoxon", "pratt": True}), name)
    assert p["P 値"][0] == approx(0.021484375)  # zero kept in the ranking; R >= 4.6 default
    res = column.two_group(PLANT, {"test": "wilcoxon", "a": "ctrl", "b": "trt1"})
    assert sec(res, name)["P 値"][0] == approx(0.375)
    assert sec(res, "対応づけは有効だったか")["Spearman の順位相関係数 (rs)"][0] == approx(-0.6242424242)


def test_two_groups_are_required():
    with pytest.raises(Exception) as e:
        column.two_group({"type": "column", "groups": ["a"], "nrep": 1, "values": [[[1]], [[2]]]}, {})
    assert "2 つ" in str(e.value)


# ---------------------------------------------------------------- one-way
def test_ordinary_anova():
    res = column.one_way(PLANT, {"test": "anova"})
    s = sec(res, "分散分析の要約")
    assert s["F"][0] == approx(4.846087862) and s["P 値"][0] == approx(0.01590995833)
    t = sec(res, "分散分析表")
    assert t["処置(列間)"][0] == approx(3.76634) and t["残差(列内)"][0] == approx(10.49209)
    assert t["処置(列間)"][3] == "F (2, 27) = 4.846"
    assert sec(res, "Brown-Forsythe 検定")["P 値"][0] == approx(0.3412266241)
    assert sec(res, "Brown-Forsythe 検定")["F (DFn, DFd)"][0] == "1.119 (2, 27)"
    assert sec(res, "Bartlett 検定")["P 値"][0] == approx(0.2370967736)
    assert res["comparisons"] == [] and all("tab" not in s for s in res["sections"])


def test_bartlett_needs_five_per_group():
    t = {**PLANT, "values": PLANT["values"][:4]}
    res = column.one_way(t, {})
    assert "Bartlett 検定" not in [s["title"] for s in res["sections"]]


def test_tukey_on_its_own_tab():
    res = column.one_way(PLANT, {"compare": "all"})
    mc_ = [s for s in res["sections"] if s.get("tab") == "多重比較"]
    assert [s["title"] for s in mc_] == ["Tukey の多重比較検定", "比較の設定"]
    r = sec(res, "Tukey の多重比較検定")
    assert r["ctrl vs. trt1"][0] == approx(0.371)
    assert r["ctrl vs. trt1"][1] == approx(-0.3202160514, rel=1e-4) and r["ctrl vs. trt1"][2] == approx(1.062216051, rel=1e-4)
    assert [r[k][5] for k in r] == [approx(v, rel=1e-4) for v in (0.3908711442, 0.1979959913, 0.01200642398)]
    assert r["trt1 vs. trt2"][3:5] == ["はい", "*"]
    assert [c["p"] for c in res["comparisons"]] == [r[k][5] for k in r]


def test_dunnett():
    r = sec(column.one_way(PLANT, {"compare": "control", "control": "ctrl"}), "Dunnett の多重比較検定")
    assert r["trt1 vs. ctrl"][5] == pytest.approx(0.3226956858, abs=2e-3)
    assert r["trt2 vs. ctrl"][5] == pytest.approx(0.1534858615, abs=2e-3)


def test_sidak_and_bonferroni_with_simultaneous_intervals():
    # R: summary(pairs(emmeans(lm(weight ~ group)), adjust = "sidak"), infer = TRUE)
    r = sec(column.one_way(PLANT, {"compare": "all", "method": "sidak"}), "多重比較検定: Šidák")
    assert r["ctrl vs. trt1"][1:3] == [approx(-0.3385170622), approx(1.0805170622)]
    assert [r[k][5] for k in r] == [approx(v) for v in (0.47714896281, 0.24065490016, 0.01331814213)]
    r = sec(column.one_way(PLANT, {"compare": "all", "method": "bonferroni"}), "多重比較検定: Bonferroni")
    assert r["trt1 vs. trt2"][1:3] == [approx(-1.5765785713), approx(-0.1534214287)]
    assert [r[k][5] for k in r] == [approx(v) for v in (0.58316364016, 0.26304502519, 0.01337770781)]


def test_swap_direction():
    r = sec(column.one_way(PLANT, {"compare": "all", "method": "sidak", "swap": True}), "多重比較検定: Šidák")
    assert r["trt1 vs. ctrl"][0] == approx(-0.371)
    assert r["trt1 vs. ctrl"][1:3] == [approx(-1.0805170622), approx(0.3385170622)]


def test_lsd_fdr_and_holm_sidak():
    lsd = sec(column.one_way(PLANT, {"compare": "all", "method": "lsd"}), "多重比較検定: Fisher の LSD(補正なし)")
    raw = [0.1943878801, 0.08768167506, 0.004459235938]  # R: pairwise.t.test(p.adjust = "none")
    assert [lsd[k][5] for k in lsd] == [approx(v) for v in raw]
    bh = sec(column.one_way(PLANT, {"compare": "all", "method": "fdr_bh"}), "多重比較検定: FDR: Benjamini-Hochberg")
    assert [bh[k][5] for k in bh] == [approx(v) for v in (0.1943878801, 0.1315225126, 0.01337770781)]  # p.adjust("BH")
    assert bh["ctrl vs. trt1"][1:3] == [None, None]  # no confidence intervals with FDR
    hs = sec(column.one_way(PLANT, {"compare": "control", "control": "ctrl", "method": "holm-sidak"}), "多重比較検定: Holm-Šidák")
    assert hs["trt2 vs. ctrl"][5] == approx(1 - (1 - raw[1]) ** 2) and hs["trt1 vs. ctrl"][5] == approx(raw[0])
    assert "holm" not in __import__("statbench.mc", fromlist=["x"]).CORRECTIONS  # plain Holm is not offered (Holm-Sidak is)


def test_welch_and_brown_forsythe_anova():
    res = column.one_way(PLANT, {"test": "welch", "compare": "all", "method": "games_howell"})
    assert sec(res, "Welch の分散分析")["P 値"][0] == approx(0.01739282149)
    assert sec(res, "Welch の分散分析")["W (DFn, DFd)"][0] == "5.181 (2, 17.13)"
    assert sec(res, "Brown-Forsythe の分散分析")["P 値"][0] == approx(0.02054872747, rel=1e-6)
    g = sec(res, "Games-Howell の多重比較検定")
    assert [g[k][5] for k in g] == [approx(v, rel=1e-4) for v in (0.4745549222, 0.1128891769, 0.02370345474)]
    t3 = sec(column.one_way(PLANT, {"test": "welch", "compare": "all"}), "Dunnett の T3 多重比較検定")
    assert 0.02 < t3["trt1 vs. trt2"][5] < 0.03 and t3["trt1 vs. trt2"][1] is None


def test_kruskal_dunn():
    res = column.one_way(PLANT, {"test": "kruskal", "compare": "all"})
    k = sec(res, "Kruskal-Wallis 検定")
    assert k["Kruskal-Wallis 統計量"][0] == approx(7.988228749) and k["P 値"][0] == approx(0.01842375573)
    d = sec(res, "Dunn の多重比較検定")  # rstatix::dunn_test(p.adjust.method = "bonferroni")
    assert [d[x][3] for x in d] == [approx(v, rel=1e-5) for v in (0.7910528037, 0.2734918321, 0.01500087111)]
    u = sec(column.one_way(PLANT, {"test": "kruskal", "compare": "all", "method": "dunn_uncorrected"}), "補正なしの Dunn 検定")
    assert [u[x][3] for x in u] == [approx(v, rel=1e-5) for v in (0.2636842679, 0.09116394405, 0.00500029037)]


# ---------------------------------------------------------------- two-way
TOOTH = {"type": "grouped", "groups": ["OJ", "VC"], "nrep": 4, "rowLabels": ["0.5", "1", "2"], "values": [
    [[None, 21.5, 17.6, 9.7], [4.2, 11.5, 7.3, 5.8]],
    [[19.7, 23.3, 23.6, 26.4], [16.5, 16.5, 15.2, 17.3]],
    [[25.5, 26.4, 22.4, 24.5], [23.6, 18.5, 33.9, 25.5]]]}


def test_two_way_type3_unbalanced():
    res = grouped.two_way_anova(TOOTH, {"ss_type": 3, "row_factor": "dose", "col_factor": "supp"})
    r = sec(res, "分散分析表")
    assert r["dose"][0] == approx(657.8988333) and r["supp"][0] == approx(147.202807)
    assert r["交互作用"][0] == approx(99.72383333) and r["残差"][0] == approx(258.6316667)
    assert [r[k][4] for k in ("dose", "supp", "交互作用")] == [approx(2.135726328e-05), approx(0.006358674443), approx(0.06253523772)]
    pctv = sec(res, "変動要因")
    assert 0 < pctv["交互作用"][0] < pctv["supp"][0] < pctv["dose"][0] < 100


def test_two_way_type2_unbalanced():
    r = sec(grouped.two_way_anova(TOOTH, {"ss_type": 2, "row_factor": "dose", "col_factor": "supp"}), "分散分析表")
    assert r["dose"][0] == approx(694.8029848) and r["supp"][0] == approx(136.6405714)
    assert [r[k][4] for k in ("dose", "supp")] == [approx(1.526938399e-05), approx(0.008107961274)]


def test_two_way_simple_effects_one_family_per_row_by_default():
    raw = [0.00734053269, 0.02329274199, 0.8095885463]  # emmeans, unadjusted
    res = grouped.two_way_anova(TOOTH, {"compare": "within_rows", "method": "bonferroni"})
    r = [s for s in res["sections"] if s["title"] == "多重比較検定: Bonferroni"][0]["rows"]
    assert [x[2] for x in r] == [approx(9.066666667), approx(6.875), approx(-0.675)]
    assert [x[7] for x in r] == [approx(v) for v in raw]  # one comparison per family: no correction left
    assert sec(res, "比較の設定")["ファミリーの数"] == [3]
    res = grouped.two_way_anova(TOOTH, {"compare": "within_rows", "method": "bonferroni", "family_scope": "all"})
    r = [s for s in res["sections"] if s["title"] == "多重比較検定: Bonferroni"][0]["rows"]
    assert [x[7] for x in r] == [approx(min(1, 3 * v)) for v in raw]
    assert res["comparisons"][0] == {"row": "0.5", "a": "OJ", "b": "VC", "p": approx(3 * raw[0])}


# ---------------------------------------------------------------- regression
X = [-9, -8.5, -8, -7.5, -7, -6.5, -6, -5.5, -5]
Y = [[6.4, 8.3, 6.3], [11.1, 7.3, 9.1], [14.6, 13.1, 15.4], [32.3, 35.3, 34.1], [62.5, 53.5, 58.3],
     [80.3, 94.1, 86.9], [91.2, 96.7, 91.5], [97.1, 95.4, 99.0], [103.2, 101.3, 101.6]]
DOSE = {"type": "xy", "groups": ["Drug A"], "nrep": 3, "rowLabels": X, "values": [[y] for y in Y]}


def test_four_parameter_fit_matches_nls():
    res = xy.nonlinear(DOSE, {"model": "logdose4"})
    r = rows(res)
    est = {"Bottom": 6.111718344, "Top": 100.4385891, "LogEC50": -7.119997424, "HillSlope": 1.09468643}
    se = {"Bottom": 1.6823722, "Top": 1.480786404, "LogEC50": 0.03308475008, "HillSlope": 0.08551963626}
    lo = {"Bottom": 2.37453332, "Top": 97.49911029, "LogEC50": -7.189247398, "HillSlope": 0.928354283}
    hi = {"Bottom": 9.455127437, "Top": 103.6688826, "LogEC50": -7.051751856, "HillSlope": 1.289207951}
    for p in est:
        assert r[p][0] == approx(est[p], rel=1e-5)
        assert r[f"{p} の SE"][0] == approx(se[p], rel=1e-4)
        # both are profile-likelihood intervals; R's confint interpolates on a grid
        assert r[f"{p} 95% CI 下限"][0] == approx(lo[p], rel=2e-3)
        assert r[f"{p} 95% CI 上限"][0] == approx(hi[p], rel=2e-3)
    assert rows(res, 1)["残差平方和"][0] == approx(267.5166466)
    assert r["EC50 (= 10^LogEC50)"][0] == approx(10 ** -7.119997424, rel=1e-4)
    assert len(res["curves"][0]["x"]) == 200


def test_fixed_parameter_is_not_estimated():
    res = xy.nonlinear(DOSE, {"model": "logdose4", "fixed": {"Bottom": 0}})
    r = rows(res)
    assert r["Bottom"][0] == 0
    assert "Bottom の SE" not in r
    assert rows(res, 1)["自由度"][0] == 24


def test_linear_regression():
    r = rows(xy.linear_regression(DOSE, {}))
    assert r["Y 切片"][0] == approx(255.242963)
    assert r["傾き"][0] == approx(28.49555556)
    assert r["Y 切片の SE"][0] == approx(10.78040893)
    assert r["傾きの SE"][0] == approx(1.514516707)
    assert r["R²"][0] == approx(0.9340373448)


# ---------------------------------------------------------------- repeated measures
RM1 = {"type": "column", "groups": ["c0", "c1", "c2", "c3"], "nrep": 1, "values": [[[v] for v in row] for row in [
    [30, 28, 16, 34], [14, 18, 10, 22], [24, 20, 18, 30], [38, 34, 20, 44], [26, 28, 14, 30], [22, 25, 17, 29],
    [31, 26, 21, 40]]]}
_A = [[11.53, 15.5, 15.51, 16.63], [7.55, 10.34, 10.7, 15.89], [10.1, 11.17, 11.78, 12.4], [9.7, 9.98, 12.18, 12.02],
      [11.59, 11.59, 11.54, 12.87]]
_B = [[13.02, 13.31, 15.84, 19.58], [7.94, 11.61, 13.81, 15.82], [8.51, 14.86, 15.38, 17.17],
      [11.25, 12.61, 14.48, 18.08]]
MIXED = {"type": "grouped", "groups": ["A", "B"], "nrep": 5, "rowLabels": ["t0", "t1", "t2", "t3"], "values": [
    [[s[t] for s in _A], [s[t] for s in _B] + [None]] for t in range(4)]}
MIXED_BALANCED = {**MIXED, "nrep": 4, "values": [[[s[t] for s in _A[:4]], [s[t] for s in _B]] for t in range(4)]}
_W = [[21.95, 22.46, 23.13, 23.51, 24.23, 25.85], [22.63, 22.93, 23.58, 24.1, 22.71, 30.19],
      [19.02, 23.07, 23.03, 24.61, 23.12, 27.5], [23.86, 20.39, 24.38, 24.62, 25.91, 31.91],
      [16.96, 16.35, 21.54, 18.39, 20.57, 21.25], [26.17, 27.68, 29.75, 27.57, 28.79, 31.25]]
BOTH = {"type": "grouped", "groups": ["b0", "b1", "b2"], "nrep": 6, "rowLabels": ["a0", "a1"], "values": [
    [[s[a * 3 + b] for s in _W] for b in range(3)] for a in range(2)]}


def test_rm_one_way_default_uses_geisser_greenhouse():
    res = repeated.rm_one_way(RM1, {})
    s = sec(res, "反復測定の分散分析の要約")
    assert s["球面性を仮定?"] == ["いいえ"]
    assert s["F"][0] == approx(35.39890959)
    assert s["P 値"][0] == approx(7.31e-06, rel=2e-3)  # rstatix p[GG]
    assert s["Geisser-Greenhouse のイプシロン"][0] == approx(0.684, rel=1e-3)
    t = sec(res, "分散分析表")
    assert t["処置(列間)"][0] == approx(927.53571) and t["処置(列間)"][3] == "F (2.051, 12.31) = 35.4"
    assert t["個体(行間)"][0] == approx(771.35714) and t["残差(ランダム)"][0] == approx(157.21429)
    m = sec(res, "対応づけは有効だったか")
    assert m["F"][0] == approx(14.71922, rel=1e-6) and m["P 値"][0] == approx(4.5186e-06, rel=1e-4)
    assert "Mauchly" not in str(res)  # not reported


def test_rm_one_way_sphericity_assumed():
    res = repeated.rm_one_way(RM1, {"sphericity": "assumed", "compare": "all", "method": "bonferroni"})
    s = sec(res, "反復測定の分散分析の要約")
    assert s["P 値"][0] == approx(9.27e-08, rel=2e-3) and s["球面性を仮定?"] == ["はい"]
    assert sec(res, "分散分析表")["処置(列間)"][3] == "F (3, 18) = 35.4"
    # pooled residual MS for every comparison; R: pairs(emmeans(lm(y ~ cond + s), ~cond), adjust = "bonferroni")
    r = sec(res, "多重比較検定: Bonferroni")
    assert r["c0 vs. c2"][0:3] == [approx(9.8571428571), approx(5.176899185), approx(14.537386530)]
    assert r["c0 vs. c2"][5] == approx(4.152921310e-05) and r["c2 vs. c3"][5] == approx(3.835918805e-08)
    assert r["c0 vs. c1"][5] == 1.0


def test_rm_one_way_comparisons_without_sphericity_are_paired():
    res = repeated.rm_one_way(RM1, {"compare": "all", "method": "sidak"})
    r = sec(res, "多重比較検定: Šidák")
    # each comparison uses its own two columns; R: t.test(paired = TRUE, conf.level = Sidak level)
    assert r["c0 vs. c2"][1:3] == [approx(2.333020504), approx(17.38126521)]
    assert r["c0 vs. c2"][5] == approx(0.01410223933)
    with pytest.raises(Exception) as e:
        repeated.rm_one_way(RM1, {"compare": "all", "method": "tukey"})
    assert "Tukey" in str(e.value)


def test_friedman_and_dunn():
    res = repeated.rm_one_way(RM1, {"test": "friedman", "compare": "control", "control": "c0"})
    f = sec(res, "Friedman 検定")
    assert f["Friedman 統計量"][0] == approx(18.942857, rel=1e-6) and f["P 値"][0] == approx(0.0002809384, rel=1e-6)
    d = sec(res, "Dunn の多重比較検定")
    assert list(d) == ["c1 vs. c0", "c2 vs. c0", "c3 vs. c0"]
    assert d["c2 vs. c0"][0] == -11 and d["c2 vs. c0"][3] == approx(3 * 0.022773, rel=1e-3)


def test_incomplete_subjects_are_refused_unless_dropped():
    t = {**RM1, "values": RM1["values"] + [[[5], [6], [None], [7]]]}
    with pytest.raises(Exception) as e:
        repeated.rm_one_way(t, {})
    assert "行 8" in str(e.value)
    res = repeated.rm_one_way(t, {"drop_incomplete": True})
    assert sec(res, "反復測定の分散分析の要約")["F"][0] == approx(35.39890959)
    assert any("除外" in n for n in res["notes"])


def test_mixed_anova_balanced_matches_type3():
    res = repeated.rm_two_way(MIXED_BALANCED, {"design": "rows_within", "row_factor": "time", "col_factor": "g"})
    r = sec(res, "分散分析表")
    assert r["time"][0] == approx(150.680, rel=1e-4)
    assert r["time"][3] == "F (2.119, 12.71) = 30.25"
    assert r["time"][4] == approx(1.24e-05, rel=5e-3) and r["time"][6] == approx(0.706, rel=1e-3)
    assert r["g"][0] == approx(28.671, rel=1e-4) and r["g"][4] == approx(0.141, rel=5e-3) and r["g"][6] is None
    assert r["time x g"][4] == approx(0.179, rel=5e-3)
    r = sec(repeated.rm_two_way(MIXED_BALANCED, {"sphericity": "assumed", "row_factor": "time", "col_factor": "g"}), "分散分析表")
    assert r["time"][4] == approx(3.03e-07, rel=3e-3) and r["time x g"][4] == approx(0.155, rel=5e-3)
    assert r["time"][3] == "F (3, 18) = 30.25"


def test_mixed_anova_unbalanced_is_type2_and_says_so():
    res = repeated.rm_two_way(MIXED, {"design": "rows_within", "row_factor": "time", "col_factor": "g"})
    r = sec(res, "分散分析表")
    assert r["time"][0] == approx(140.708, rel=1e-5)  # car::Anova type II (type III: 149.591)
    assert r["g"][3] == "F (1, 7) = 3.841"
    assert r["time x g"][4] == approx(0.0660, rel=1e-2)
    assert any("タイプ II" in n for n in res["notes"])
    s = sec(res, "データの要約")
    assert s["個体の数(A)"] == [5] and s["個体の数(B)"] == [4]


def test_mixed_follow_up_tests():
    opt = {"design": "rows_within", "compare": "within_rows", "method": "bonferroni", "family_scope": "all"}
    r = [s for s in repeated.rm_two_way(MIXED, opt)["sections"] if s.get("tab")][0]["rows"]
    assert r[0][7] == approx(min(1, 4 * 0.9506331844)) and r[3][7] == approx(4 * 0.02373877598)  # unpaired, per time point
    r = [s for s in repeated.rm_two_way(MIXED, {**opt, "between_test": "welch"})["sections"] if s.get("tab")][0]["rows"]
    assert r[3][7] == approx(4 * 0.02039442726)
    res = repeated.rm_two_way(MIXED, {**opt, "compare": "within_cols", "family_scope": "per"})
    r = [s for s in res["sections"] if s.get("tab")][0]["rows"]
    a03 = [x for x in r if x[0] == "A" and x[1] == "t0 vs. t3"][0]
    assert a03[2] == approx(-3.868) and a03[7] == approx(min(1, 6 * 0.03962527755))  # paired within group A
    assert res["comparisons"] == [] and any("プール" in n or "pool the error term" in n for n in res["notes"])


def test_two_way_both_repeated():
    r = sec(repeated.rm_two_way(BOTH, {"design": "both_within", "row_factor": "A", "col_factor": "B"}), "分散分析表")
    assert r["A"][4] == approx(0.0030591, rel=1e-4) and r["A"][3] == "F (1, 5) = 28.64"
    assert r["B"][4] == approx(0.000451, rel=3e-3) and r["B"][6] == approx(0.693, rel=1e-3)
    assert r["A x B"][4] == approx(0.445, rel=3e-3)


def test_design_with_columns_as_the_repeated_factor():
    # the same data transposed: columns = time (repeated), rows = treatment (between)
    t = {"type": "grouped", "groups": ["t0", "t1", "t2", "t3"], "nrep": 4, "rowLabels": ["A", "B"],
         "values": [[[s[k] for s in grp] for k in range(4)] for grp in (_A[:4], _B)]}
    r = sec(repeated.rm_two_way(t, {"design": "groups_within", "row_factor": "g", "col_factor": "time"}), "分散分析表")
    assert r["time"][3] == "F (2.119, 12.71) = 30.25" and r["g"][3] == "F (1, 6) = 2.867"


def test_results_cite_the_original_papers():
    res = column.one_way(PLANT, {"compare": "all", "method": "holm-sidak"})
    text = " ".join(res["references"])
    assert "Holm S (1979)" in text and "Sidak Z (1967)" in text and "Fisher RA (1925)" in text


def test_english_results():
    from statbench import lang
    lang.set("en")
    try:
        res = column.one_way(PLANT, {"compare": "all"})
        assert res["title"] == "Ordinary one-way ANOVA"
        assert sec(res, "ANOVA summary")["Significant diff. among means (P < 0.05)?"] == ["Yes"]
        assert [s["title"] for s in res["sections"] if s.get("tab") == "Multiple comparisons"][0] == "Tukey's multiple comparisons test"
        res = repeated.rm_one_way(RM1, {})
        assert sec(res, "Repeated measures ANOVA summary")["Assume sphericity?"] == ["No"]
        assert "Treatment (between columns)" in sec(res, "ANOVA table")
    finally:
        lang.set("ja")


# ---------------------------------------------------------------- one test per row, proportions
from statbench import rowwise  # noqa: E402

FACS = {"type": "grouped", "groups": ["Control", "Treated"], "nrep": 5, "rowLabels": ["CD4 T", "CD8 T", "B cell", "Monocyte"], "values": [
    [[32.1, 35.4, 30.8, 33.9, 36.2], [25.3, 27.9, 24.1, 28.8, 26.0]], [[18.4, 16.9, 19.8, 17.5, 18.9], [22.7, 24.1, 21.5, 25.3, 23.0]],
    [[12.3, 11.1, 13.8, 12.9, 10.7], [11.9, 13.2, 10.8, 12.5, 12.1]], [[6.1, 7.4, 5.2, 6.8, 7.0], [9.8, 11.2, 8.9, 12.4, 10.1]]]}


def test_multiple_t_tests_each_row_individually():
    res = rowwise.multiple_t(FACS, {"decision": "none"})
    r = res["sections"][0]["rows"]
    assert [x[2] for x in r] == [approx(v) for v in (0.000572036946, 0.0002896892972, 0.9331574538, 0.0005448964127)]  # R: t.test(var.equal = TRUE)
    assert r[0][3:6] == [approx(33.68), approx(26.42), approx(7.26)] and r[0][8] == 8
    assert [x[1] for x in r] == ["はい", "はい", "いいえ", "はい"]


def test_multiple_t_tests_default_is_fdr_with_discoveries_tab():
    res = rowwise.multiple_t(FACS, {})
    assert res["sections"][0]["columns"][1] == "発見?" and [x[1] for x in res["sections"][0]["rows"]] == ["*", "*", "", "*"]
    found = [s for s in res["sections"] if s.get("tab") == "発見"][0]["rows"]
    assert [x[0] for x in found] == ["CD8 T", "Monocyte", "CD4 T"]  # sorted by P value
    assert any("Q = 1%" in n for n in res["notes"])


def test_multiple_t_tests_pooled_sd_matches_emmeans():
    r = rowwise.multiple_t(FACS, {"variance": "pooled", "decision": "none"})["sections"][0]["rows"]
    assert [x[2] for x in r] == [approx(v) for v in (5.767963937e-09, 5.625129839e-06, 9.486228828e-01, 1.463728736e-04)]
    assert r[0][6] == approx(0.9238776975) and r[0][8] == 32


def test_multiple_t_tests_on_logit_proportions():
    r = rowwise.multiple_t(FACS, {"transform": "logit", "decision": "holm-sidak", "level": 0.05})["sections"][0]["rows"]
    assert [x[2] for x in r] == [approx(v) for v in (0.0005689364249, 0.000270853209, 0.9595724677, 0.000472938937)]  # R: t.test(qlogis(y / 100))
    w = rowwise.multiple_t(FACS, {"transform": "logit", "variance": "welch", "decision": "fdr_bh", "level": 5})["sections"][0]["rows"]
    assert [x[9] for x in w] == [approx(v) for v in (0.0007601187421, 0.0007601187421, 0.9597186541, 0.0007601187421)]  # p.adjust("BH")
    fractions = {**FACS, "values": [[[v / 100 for v in c] for c in row] for row in FACS["values"]]}
    f = rowwise.multiple_t(fractions, {"transform": "logit", "scale": "fraction", "decision": "holm-sidak", "level": 0.05})["sections"][0]["rows"]
    assert [x[2] for x in f] == [approx(x[2]) for x in r]


def test_proportions_must_be_strictly_inside_0_and_100():
    bad = {**FACS, "values": [[[0, 35.4, 30.8, 33.9, 36.2], FACS["values"][0][1]]] + FACS["values"][1:]}
    with pytest.raises(Exception) as e:
        rowwise.multiple_t(bad, {"transform": "logit"})
    assert "0%" in str(e.value)
    with pytest.raises(Exception):
        rowwise.beta_regression({**FACS, "values": [[[132.1, 35.4, 30.8], [25.3, 27.9, 24.1]]]}, {})
    assert rowwise.multiple_t(bad, {"decision": "none"})["sections"][0]["rows"][0][2] is not None  # fine without the transform


def test_beta_regression_matches_betareg():
    res = rowwise.beta_regression(FACS, {"decision": "none"})
    r = res["sections"][0]["rows"]
    expected = [(-0.3463545259, 0.0564384569, 8.41720898e-10), (0.3054097337, 0.04465813709, 7.98384954e-12),
                (-0.003405533038, 0.05821731604, 0.9533528245), (0.518428217, 0.08324492941, 4.731955427e-10)]
    for row, (coef, se, p) in zip(r, expected):
        assert row[6] == approx(coef, rel=1e-4) and row[7] == approx(se, rel=1e-3) and row[3] == approx(p, rel=5e-3)
    assert r[0][1] == "Treated vs. Control" and r[0][8] == approx(2.718281828 ** -0.3463545259, rel=1e-4)
    col = {"type": "column", "groups": ["A", "B", "C"], "nrep": 1, "values": [[[32.1], [25.3], [40.2]], [[35.4], [27.9], [38.8]], [[30.8], [24.1], [42.5]], [[33.9], [28.8], [41.1]], [[36.2], [26.0], [39.0]]]}
    res = rowwise.beta_regression(col, {"control": "B"})
    assert [x[1] for x in res["sections"][0]["rows"]] == ["A vs. B", "C vs. B"]
    assert res["sections"][1]["rows"][0][2] == 2 and res["comparisons"][0] == {"a": "A", "b": "B", "p": pytest.approx(1.3547752625671857e-11, rel=1e-3)}


# ---------------------------------------------------------------- computed by R (skipped when R is not installed)
from statbench import rbridge  # noqa: E402

needs_r = pytest.mark.skipif(not rbridge.capabilities()["mixed"], reason="R with emmeans / lmerTest is not installed")
RM1_MISSING = {**RM1, "values": [r if i != 1 else [[14], [None], [10], [22]] for i, r in enumerate(RM1["values"])]}


@needs_r
def test_tukey_and_dunnett_after_rm_one_way_use_the_anova_residual():
    r = sec(repeated.rm_one_way(RM1, {"sphericity": "assumed", "compare": "all", "method": "tukey"}), "Tukey の多重比較検定")
    assert r["c0 vs. c2"][0:3] == [approx(9.8571428571), approx(5.39244110326946, rel=1e-4), approx(14.3218446110162, rel=1e-4)]
    assert r["c0 vs. c1"][5] == approx(0.947347550811266, rel=1e-4)
    d = sec(repeated.rm_one_way(RM1, {"sphericity": "assumed", "compare": "control", "control": "c1", "method": "dunnett"}), "Dunnett の多重比較検定")
    assert list(d) == ["c0 vs. c1", "c2 vs. c1", "c3 vs. c1"] and d["c2 vs. c1"][0] == approx(-9)
    assert d["c0 vs. c1"][5] == pytest.approx(0.906, abs=3e-3)
    with pytest.raises(Exception) as e:
        repeated.rm_one_way(RM1, {"compare": "all", "method": "tukey"})  # sphericity not assumed
    assert "球面性" in str(e.value)


@needs_r
def test_tukey_for_simple_effects_after_two_way():
    res = grouped.two_way_anova(TOOTH, {"compare": "within_cols", "method": "tukey"})
    r = [s for s in res["sections"] if s["title"] == "Tukey の多重比較検定"][0]["rows"]
    assert r[0][:3] == ["OJ", "0.5 vs. 1", approx(-6.98333333333333)] and r[0][7] == approx(0.0764475833592341, rel=1e-4)
    assert sec(res, "比較の設定")["ファミリーの数"] == [2]
    with pytest.raises(Exception):
        grouped.two_way_anova(TOOTH, {"compare": "within_cols", "method": "tukey", "family_scope": "all"})


@needs_r
def test_mixed_model_equals_rm_anova_without_missing_values():
    from statbench import rjobs
    out = rjobs.run(rjobs.job_mixed_one_way(RM1, {}))
    assert out["anova"][0]["F value"] == approx(35.39890959, rel=1e-5) and out["anova"][0]["Pr(>F)"] == approx(9.27e-08, rel=2e-3)


@needs_r
def test_mixed_model_with_a_missing_value():
    with pytest.raises(repeated.MissingValues):
        repeated.rm_one_way(RM1_MISSING, {})
    res = repeated.rm_one_way(RM1_MISSING, {"missing": "mixed", "compare": "all", "method": "tukey"})
    assert res["title"].startswith("混合効果モデル")
    assert sec(res, "固定効果(タイプ III)")["処置(列間)"][3] == "F (3, 16.93) = 34.35"
    assert sec(res, "データの要約") == {"値の数": [27], "個体の数": [7], "欠損値の数": [1]}
    assert sec(res, "Tukey の多重比較検定")["c0 vs. c1"][5] == approx(0.913085948090113, rel=1e-4)
    hs = sec(repeated.rm_one_way(RM1_MISSING, {"missing": "mixed", "compare": "control", "method": "holm-sidak"}), "多重比較検定: Holm-Šidák")
    assert list(hs) == ["c1 vs. c0", "c2 vs. c0", "c3 vs. c0"] and hs["c1 vs. c0"][1] is None
    # complete data: the option changes nothing
    assert repeated.rm_one_way(RM1, {"missing": "mixed"})["title"] == "反復測定の一元配置分散分析"


@needs_r
def test_two_way_mixed_model():
    m2 = {**MIXED, "values": [[[None if (t == 2 and k == 0) else v for k, v in enumerate(c)] if j == 0 else c for j, c in enumerate(row)]
                              for t, row in enumerate(MIXED["values"])]}
    res = repeated.rm_two_way(m2, {"missing": "mixed", "design": "rows_within", "compare": "within_rows", "method": "sidak", "row_factor": "time", "col_factor": "g"})
    f = sec(res, "固定効果(タイプ III)")
    assert list(f) == ["time", "g", "time x g"] and f["time"][3].startswith("F (3, 19.61)")
    assert len([s for s in res["sections"] if s.get("tab")][0]["rows"]) == 4 and len(res["comparisons"]) == 4
    assert repeated.rm_two_way(MIXED_BALANCED, {"missing": "mixed"})["title"] == "反復測定の二元配置分散分析"


# ---------------------------------------------------------------- median CI, trend, selected pairs, exact rank tests
TREND = {"type": "column", "groups": ["d0", "d1", "d2", "d3"], "nrep": 1, "values": [[[a], [b], [c], [d]] for a, b, c, d in [
    (4.1, 5.9, 6.8, 7.2), (5.2, 6.3, 7.4, 8.8), (4.8, 5.1, 6.1, 8.1), (5.5, 6.0, 7.0, 7.7), (4.4, None, 6.6, 8.4), (None, None, 7.9, None)]]}


def test_ci_of_the_median():
    r = rows(column.descriptive(PLANT, {"items": ["quartiles", "ci_median"]}))
    assert r["中央値の 95% CI 下限"][0] == 4.5 and r["中央値の 95% CI 上限"][0] == 5.58  # data values, not interpolated


def test_linear_trend_with_unequal_n():
    # R: anova(lm(y ~ x + factor(g))) row x, and anova(lm(y ~ x), lm(y ~ factor(g)))
    res = column.one_way(TREND, {"compare": "trend"})
    t = sec(res, "線形トレンドの検定")
    assert t["傾き"][0] == approx(1.0855711422845702) and t["P 値"][0] == approx(9.0236e-08, rel=1e-4)
    assert t["R²"][0] == approx(29.4026944 / 35.0055, rel=1e-6)
    n = sec(res, "非線形のトレンド")
    assert n["F (DFn, DFd)"][0] == "F (2, 16) = 0.01426" and n["P 値"][0] == approx(0.98585, rel=1e-4)
    with pytest.raises(Exception):
        column.one_way(TREND, {"test": "kruskal", "compare": "trend"})


def test_selected_pairs():
    res = column.one_way(PLANT, {"compare": "pairs", "pairs": [["trt1", "trt2"], ["ctrl", "trt2"]]})
    r = sec(res, "多重比較検定: Šidák")  # the recommended test for selected pairs
    raw = {"trt1 vs. trt2": 0.004459235938, "ctrl vs. trt2": 0.08768167506}
    assert {k: v[5] for k, v in r.items()} == {k: approx(1 - (1 - p) ** 2) for k, p in raw.items()}
    assert r["trt1 vs. trt2"][0] == approx(-0.865)
    k = sec(column.one_way(PLANT, {"test": "kruskal", "compare": "pairs", "pairs": [["trt1", "trt2"]]}), "Dunn の多重比較検定")
    assert k["trt1 vs. trt2"][3] == approx(0.00500029037, rel=1e-5)  # one comparison: nothing to correct
    p = sec(repeated.rm_one_way(RM1, {"compare": "pairs", "pairs": [["c0", "c2"]], "method": "bonferroni"}), "多重比較検定: Bonferroni")
    assert p["c0 vs. c2"][5] == approx(0.0023643040798)
    with pytest.raises(Exception):
        column.one_way(PLANT, {"compare": "pairs", "pairs": []})


def test_exact_kruskal_wallis_and_friedman_for_small_samples():
    small = {"type": "column", "groups": ["a", "b", "c"], "nrep": 1, "values": [[[1.1], [2.9], [6.0]], [[2.4], [4.1], [5.5]], [[3.3], [5.2], [7.1]], [[4.0], [3.9], [4.4]]]}
    k = sec(column.one_way(small, {"test": "kruskal"}), "Kruskal-Wallis 検定")
    assert k["正確な P 値か近似か?"] == ["正確"] and k["P 値"][0] == approx(0.007619047619047619)  # 264 of 34650 arrangements
    a = sec(column.one_way(small, {"test": "kruskal", "p_method": "asymptotic"}), "Kruskal-Wallis 検定")
    assert a["正確な P 値か近似か?"] == ["近似"] and a["P 値"][0] == approx(0.02177651732, rel=1e-6)
    assert sec(column.one_way(PLANT, {"test": "kruskal"}), "Kruskal-Wallis 検定")["正確な P 値か近似か?"] == ["近似"]  # too many arrangements
    three = {**RM1, "values": RM1["values"][:3]}
    f = sec(repeated.rm_one_way(three, {"test": "friedman"}), "Friedman 検定")
    assert f["正確な P 値か近似か?"] == ["正確"] and 0 < f["P 値"][0] < sec(repeated.rm_one_way(three, {"test": "friedman", "p_method": "asymptotic"}), "Friedman 検定")["P 値"][0]
    assert sec(repeated.rm_one_way(RM1, {"test": "friedman"}), "Friedman 検定")["正確な P 値か近似か?"] == ["近似"]


@needs_r
def test_tukey_after_two_way_repeated_measures():
    res = repeated.rm_two_way(MIXED_BALANCED, {"design": "rows_within", "compare": "within_cols", "method": "tukey"})
    r = [s for s in res["sections"] if s["title"] == "Tukey の多重比較検定"][0]["rows"]
    assert r[0][:3] == ["A", "t0 vs. t1", approx(-2.0275)] and r[0][7] == approx(0.154160454667785, rel=1e-4)
    assert len(r) == 12 and sec(res, "比較の設定")["ファミリーの数"] == [2]
    # both factors repeated: the classical ANOVA with its error strata (R: aov(... + Error(subject / (row * column))) + emmeans)
    res = repeated.rm_two_way(BOTH, {"design": "both_within", "compare": "within_rows", "method": "tukey"})
    r = [s for s in res["sections"] if s["title"] == "Tukey の多重比較検定"][0]["rows"]
    assert r[1][:3] == ["a0", "b0 vs. b2", approx(-2.47)] and r[1][7] == pytest.approx(0.029, abs=5e-4)


@needs_r
def test_two_way_rm_comparisons_with_the_model_error_or_separate_tests():
    opt = {"design": "rows_within", "compare": "within_cols", "method": "sidak"}
    model = [s for s in repeated.rm_two_way(MIXED_BALANCED, {**opt, "error": "model"})["sections"] if s.get("tab")][0]["rows"]
    separate = [s for s in repeated.rm_two_way(MIXED_BALANCED, opt)["sections"] if s.get("tab")][0]["rows"]
    assert [x[1] for x in model] == [x[1] for x in separate] and len(model) == 12
    assert model[0][2] == approx(separate[0][2])  # same mean difference ...
    assert model[0][7] != approx(separate[0][7], rel=1e-3)  # ... different error term, so a different P value
    # raw P for A: t0 vs t1 from emmeans is 0.0390 (t = -2.225 on 18 df); Sidak over the 6 comparisons of that column
    assert model[0][7] == approx(1 - (1 - 0.03903277) ** 6, rel=2e-3)
    d = [s for s in repeated.rm_two_way(MIXED_BALANCED, {"design": "rows_within", "compare": "within_cols", "method": "dunnett", "control": "t0"})["sections"] if s.get("tab")][0]["rows"]
    assert [x[1] for x in d][:3] == ["t1 vs. t0", "t2 vs. t0", "t3 vs. t0"] and len(d) == 6
    v = [s for s in repeated.rm_two_way(MIXED_BALANCED, {**opt, "versus": "control", "control": "t3"})["sections"] if s.get("tab")][0]["rows"]
    assert [x[1] for x in v][:3] == ["t0 vs. t3", "t1 vs. t3", "t2 vs. t3"]


@needs_r
def test_dunnett_and_versus_control_after_ordinary_two_way():
    res = grouped.two_way_anova(TOOTH, {"compare": "within_cols", "method": "dunnett", "control": "0.5"})
    r = [s for s in res["sections"] if s["title"] == "Dunnett の多重比較検定"][0]["rows"]
    assert [x[1] for x in r] == ["1 vs. 0.5", "2 vs. 0.5"] * 2 and r[0][2] == approx(6.98333333333333)
    py = grouped.two_way_anova(TOOTH, {"compare": "within_cols", "method": "sidak", "versus": "control", "control": "2"})
    rows_ = [s for s in py["sections"] if s.get("tab")][0]["rows"]
    assert [x[1] for x in rows_] == ["0.5 vs. 2", "1 vs. 2"] * 2


@needs_r
def test_f_test_to_compare_variances():
    res = column.two_group(PLANT, {"test": "unpaired_t", "a": "ctrl", "b": "trt1"})
    f = sec(res, "分散を比べる F 検定")
    assert f["F, DFn, Dfd"] == ["1.853, 9, 9"] and f["P 値"][0] == approx(0.3718962712)  # R: var.test
    assert "分散を比べる F 検定" not in [s["title"] for s in column.two_group(PLANT, {"test": "welch_t", "a": "ctrl", "b": "trt1"})["sections"]]


@needs_r
def test_mixed_model_with_both_factors_repeated():
    miss = {**BOTH, "values": [[[None if (a == 0 and b == 1 and k == 2) else v for k, v in enumerate(c)] for b, c in enumerate(row)] for a, row in enumerate(BOTH["values"])]}
    with pytest.raises(repeated.MissingValues):
        repeated.rm_two_way(miss, {"design": "both_within"})
    res = repeated.rm_two_way(miss, {"design": "both_within", "missing": "mixed", "compare": "within_rows", "method": "tukey", "row_factor": "A", "col_factor": "B"})
    assert list(sec(res, "固定効果(タイプ III)")) == ["A", "B", "A x B"]
    assert "個体 x 行の要因" in sec(res, "変量効果") and sec(res, "データの要約")["欠損値の数"] == [1]
    assert len([s for s in res["sections"] if s.get("tab")][0]["rows"]) == 6


def test_without_r_everything_else_still_works(monkeypatch):
    monkeypatch.setenv("TYCHESTAT_RSCRIPT", "none")
    rbridge._cache = None
    try:
        cap = rbridge.capabilities()
        assert not cap["available"] and not cap["emmeans"] and not cap["mixed"] and not cap["base"]
        res = column.two_group(PLANT, {"test": "unpaired_t", "a": "ctrl", "b": "trt1"})
        assert "分散を比べる F 検定" not in [s["title"] for s in res["sections"]]  # silently left out
        with pytest.raises(Exception) as e:
            repeated.rm_one_way(RM1, {"sphericity": "assumed", "compare": "all", "method": "tukey"})
        assert "R" in str(e.value)
        assert repeated.rm_one_way(RM1, {"compare": "all"})["title"] == "反復測定の一元配置分散分析"
    finally:
        monkeypatch.delenv("TYCHESTAT_RSCRIPT")
        rbridge._cache = None


def test_r_next_to_the_app_is_preferred(tmp_path, monkeypatch):
    from pathlib import Path
    fake_root = tmp_path / "app"
    exe = fake_root / "R" / "bin" / "Rscript"
    exe.parent.mkdir(parents=True)
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(rbridge, "__file__", str(fake_root / "backend" / "statbench" / "rbridge.py"))
    monkeypatch.delenv("TYCHESTAT_RSCRIPT", raising=False)
    assert rbridge.bundled_rscript() == str(exe) and rbridge.rscript() == str(exe)
    assert Path(rbridge.rscript()).is_file()
