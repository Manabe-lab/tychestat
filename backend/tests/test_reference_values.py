"""Reference values for the analyses, beyond those in test_against_r.py / test_tables_more.py /
test_multivar.py / test_analyses_more.py.

(A) Cases computable by hand or by complete enumeration (itertools / fractions): the expected value is
    derived in the test itself, independently of the app's libraries (only the normal / t / chi-square
    distribution functions are taken from the standard library or scipy.stats.distributions).
(B) R with fixed settings: tests/reference_more.R prints the values (17 significant digits); they are
    hard-coded here with the R call in a comment, so these tests do not need R. Only the mixed-effects
    model tests need R at run time, because the app itself computes them through R.
    R 4.6.0 (2026-04-24); survival 3.8.6, lme4 2.0.6, lmerTest 3.2.1, pbkrtest 0.5.5.

Tolerances (relative unless noted):
    1e-12  closed-form statistics and exact (enumerated) P values
    1e-9   values computed by the same algorithm in R and scipy (Shapiro-Wilk AS R94, t / chi-square tails)
    1e-7   iterative maximum-likelihood fits (logistic Newton vs IRLS, Cox partial likelihood)
    1e-6   REML mixed models (computed by R itself, passed through JSON with 15 digits; optimizer tolerance)
Values that the app shows only as text (t / F / chi-square with 4 significant digits) are compared as text.

Data: public textbook data (R datasets sleep, women, InsectSprays; Freireich et al. 1963 leukaemia
remission times = MASS::gehan; lme4::sleepstudy; Spector & Mazzeo 1980 from statsmodels) or synthetic.
Results are looked up by their Japanese labels (the default language).
"""
import itertools
import math
from fractions import Fraction
from statistics import NormalDist

import pytest
from scipy.stats import distributions as D

from statbench import rbridge
from statbench.server import ANALYSES
from statbench.tables import TableError

EXACT, SAME_ALGO, ML, REML = 1e-12, 1e-9, 1e-7, 1e-6


def ap(v, rel):
    return pytest.approx(v, rel=rel)


def col(d):
    """A Column table: one data set per key, None = empty cell."""
    names = list(d)
    n = max(map(len, d.values()))
    return {"type": "column", "groups": names, "nrep": 1,
            "values": [[[d[g][i]] if i < len(d[g]) and d[g][i] is not None else [] for g in names] for i in range(n)]}


def table(kind, m, rows=None, cols=None):
    return {"type": kind, "groups": cols or [f"c{j}" for j in range(len(m[0]))], "nrep": 1,
            "rowLabels": rows or [f"r{i}" for i in range(len(m))], "values": [[[v] for v in r] for r in m]}


def surv_table(groups):
    """groups: {name: (times, events)} -> a Survival table (one subject per row)."""
    names = list(groups)
    labels, values = [], []
    for j, g in enumerate(names):
        for t, e in zip(*groups[g]):
            labels.append(str(t))
            values.append([[str(e)] if k == j else [] for k in range(len(names))])
    return {"type": "survival", "groups": names, "nrep": 1, "rowLabels": labels, "values": values}


def sec(result, title):
    for s in result["sections"]:
        if s["title"] == title:
            return {r[0]: r[1:] for r in s["rows"]}
    raise AssertionError(f"no section {title!r}; have {[s['title'] for s in result['sections']]}")


def run(kind, t, opt):
    return ANALYSES[kind](t, opt)


Z975 = NormalDist().inv_cdf(0.975)


def chi2_sf_df1(x):  # P(chi2_1 > x) = erfc(sqrt(x / 2))
    return math.erfc(math.sqrt(x / 2))


# ============================================================================ (A) by hand / by enumeration
# ---------------------------------------------------------------------------- Fisher's exact test
def _fisher_two_sided(m):
    """Two-sided P: sum of the hypergeometric probabilities of every table (same margins) no more likely
    than the observed one, in exact rational arithmetic."""
    (a, b), (c, d) = m
    r1, c1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    prob = {x: Fraction(math.comb(c1, x) * math.comb(n - c1, r1 - x), math.comb(n, r1)) for x in range(lo, hi + 1)}
    return sum(p for p in prob.values() if p <= prob[a]), prob


def test_fisher_3_0_0_3_is_one_tenth():
    # margins 3/3, 3/3: P(a=3) = P(a=0) = 1/C(6,3) = 1/20, the only tables as extreme -> 2/20 = 0.1
    p, _ = _fisher_two_sided([[3, 0], [0, 3]])
    assert p == Fraction(1, 10)
    r = sec(run("contingency", table("contingency", [[3, 0], [0, 3]]), {"test": "fisher"}), "P 値と統計的有意性")
    assert r["P 値"][0] == ap(0.1, EXACT)


def test_fisher_1_9_11_3_hypergeometric_sum():
    m = [[1, 9], [11, 3]]
    p, prob = _fisher_two_sided(m)
    # one-sided in the direction of the data (ad < bc -> "less"): P(a <= 1)
    one = prob[0] + prob[1]
    res = sec(run("contingency", table("contingency", m), {"test": "fisher"}), "P 値と統計的有意性")
    assert res["P 値"][0] == ap(float(p), EXACT)  # = 0.0027594561852200832
    res1 = sec(run("contingency", table("contingency", m), {"test": "fisher", "sided": "one"}), "P 値と統計的有意性")
    assert res1["P 値"][0] == ap(float(one), EXACT)


# ---------------------------------------------------------------------------- chi-square 2x2 by formula
@pytest.mark.parametrize("yates", [False, True])
def test_chi_square_2x2_by_formula(yates):
    a, b, c, d = 12, 5, 7, 16
    n = a + b + c + d
    num = (abs(a * d - b * c) - (n / 2 if yates else 0)) ** 2 * n
    chi2 = num / ((a + b) * (c + d) * (a + c) * (b + d))
    r = sec(run("contingency", table("contingency", [[a, b], [c, d]]), {"test": "yates" if yates else "chi2"}), "P 値と統計的有意性")
    assert r["χ², df"][0] == f"{chi2:.4g}, 1"
    assert r["P 値"][0] == ap(chi2_sf_df1(chi2), SAME_ALGO)


# ---------------------------------------------------------------------------- binomial test, McNemar
def test_binomial_test_small_n_exact():
    # 2 of 10 when 50 % are expected: P(X <= 2) = (1 + 10 + 45) / 1024; two-sided doubles it (symmetric)
    r = sec(run("goodness_of_fit", table("parts", [[2], [8]]), {"expected": [5, 5]}), "観測値と期待値の比較")
    assert r["P 値(片側)"][0] == ap(56 / 1024, EXACT)
    assert r["P 値(両側)"][0] == ap(112 / 1024, EXACT)


def test_mcnemar_exact_as_binomial_test_of_the_discordant_pairs():
    # McNemar is done as a binomial test of the two discordant counts (b = 2, c = 11)
    # against 50 %. Exact McNemar P = 2 * P(X <= 2 | n = 13, 1/2) = 2 * (1 + 13 + 78) / 8192.
    # R: binom.test(2, 13, 0.5)$p.value = 0.022460937500000017. (R's mcnemar.test is the continuity-corrected
    # chi-square, a different method: chi2 = 4.923076923, P = 0.02650028060.)
    r = sec(run("goodness_of_fit", table("parts", [[2], [11]], ["b", "c"]), {"expected": [6.5, 6.5]}), "観測値と期待値の比較")
    assert r["P 値(両側)"][0] == ap(2 * 92 / 8192, EXACT)
    assert r["P 値(両側)"][0] == ap(0.022460937500000017, EXACT)


# ---------------------------------------------------------------------------- t test by hand
def test_unpaired_t_by_hand():
    # x = 1..5, y = 3..7: difference -2, pooled variance 2.5, SE = sqrt(2.5 (1/5 + 1/5)) = 1, t = -2, df = 8
    res = run("two_group", col({"x": [1, 2, 3, 4, 5], "y": [3, 4, 5, 6, 7]}), {"test": "unpaired_t", "f_test": False})
    main = sec(res, "対応のない t 検定")
    assert main["t, df"][0] == "t=-2, df=8"
    assert main["P 値"][0] == ap(2 * D.t.sf(2, 8), SAME_ALGO)
    d = sec(res, "差の大きさ")
    assert d["平均の差 (x − y)"][0] == ap(-2, EXACT) and d["差の標準誤差"][0] == ap(1, EXACT)
    q = D.t.ppf(0.975, 8)
    assert d["差の 95% CI 下限"][0] == ap(-2 - q, SAME_ALGO) and d["差の 95% CI 上限"][0] == ap(-2 + q, SAME_ALGO)


# ---------------------------------------------------------------------------- rank tests by enumeration
def test_mann_whitney_exact_by_enumeration():
    x, y = [1.2, 3.4, 5.6], [2.3, 4.5, 6.7, 7.8]
    n1, n2 = len(x), len(y)
    u_obs = sum(a > b for a in x for b in y)  # = 3
    us = [sum(r) - n1 * (n1 + 1) // 2 for r in itertools.combinations(range(1, n1 + n2 + 1), n1)]  # 35 arrangements
    le, ge = Fraction(sum(u <= u_obs for u in us), len(us)), Fraction(sum(u >= u_obs for u in us), len(us))
    p = min(1, 2 * min(le, ge))  # = 2 * 7/35 = 0.4
    m = sec(run("two_group", col({"x": x, "y": y}), {"test": "mann_whitney"}), "Mann-Whitney 検定")
    assert m["Mann-Whitney U"][0] == u_obs and m["正確な P 値か近似か?"][0] == "正確"
    assert m["P 値"][0] == ap(float(p), EXACT)


def test_wilcoxon_signed_rank_exact_n5_by_enumeration():
    d = [1.5, -0.5, 2.5, 3.5, 4.5]  # |d| ranks 2, 1, 3, 4, 5 -> T+ = 14, T- = 1
    a = [10 + v for v in d]
    t_plus = 14
    sums = [sum(r for r, s in zip(range(1, 6), signs) if s) for signs in itertools.product([0, 1], repeat=5)]  # 32 sign patterns
    p = min(1, 2 * min(Fraction(sum(s >= t_plus for s in sums), 32), Fraction(sum(s <= t_plus for s in sums), 32)))  # 2 * 2/32
    w = sec(run("two_group", col({"a": a, "b": [10] * 5}), {"test": "wilcoxon"}), "Wilcoxon の対応のある符号付き順位検定")
    assert w["正・負の順位の和"][0] == "14, -1" and w["正確な P 値か近似か?"][0] == "正確"
    assert w["P 値"][0] == ap(float(p), EXACT) == 0.125


def test_spearman_n4_exact_permutation():
    x, y = [1, 2, 3, 4], [1, 3, 2, 4]
    n = 4

    def rho(yy):
        return 1 - 6 * sum((a - b) ** 2 for a, b in zip(x, yy)) / (n * (n * n - 1))
    obs = rho(y)  # 1 - 6*2/60 = 0.8
    rs = [rho(p) for p in itertools.permutations(y)]  # 24 orderings
    p = min(1, 2 * min(Fraction(sum(r >= obs - 1e-12 for r in rs), 24), Fraction(sum(r <= obs + 1e-12 for r in rs), 24)))  # 2 * 4/24
    r = sec(run("correlation", col({"x": x, "y": y}), {"pairs": "two", "method": "spearman"}), "相関")
    assert r["Spearman の r"][0] == ap(0.8, EXACT) and r["正確な P 値か近似か?"][0] == "正確"
    assert r["P 値"][0] == ap(float(p), EXACT) == ap(1 / 3, EXACT)


KW_SMALL = {"a": [1.1, 2.4, 3.3], "b": [2.9, 4.1, 5.2], "c": [6.0, 5.5, 7.1]}


def _kw_h(groups):
    allv = sorted(v for g in groups for v in g)
    rank = {v: i + 1 for i, v in enumerate(allv)}  # no ties
    n = len(allv)
    return 12 / (n * (n + 1)) * sum(sum(rank[v] for v in g) ** 2 / len(g) for g in groups) - 3 * (n + 1)


def test_kruskal_wallis_statistic_by_formula_and_exact_p_by_enumeration():
    groups = list(KW_SMALL.values())
    h = _kw_h(groups)  # rank sums 7, 14, 24: H = 12/90 * (49 + 196 + 576)/3 - 30 = 292/45
    allv = [v for g in groups for v in g]
    count = total = 0
    for first in itertools.combinations(range(9), 3):  # 9! / (3! 3! 3!) = 1680 assignments
        rest = [i for i in range(9) if i not in first]
        for second in itertools.combinations(rest, 3):
            third = [i for i in rest if i not in second]
            total += 1
            count += _kw_h([[allv[i] for i in idx] for idx in (first, second, third)]) >= h - 1e-9
    res = sec(run("one_way", col(KW_SMALL), {"test": "kruskal"}), "Kruskal-Wallis 検定")
    assert res["Kruskal-Wallis 統計量"][0] == ap(h, EXACT) == ap(292 / 45, EXACT)
    assert res["正確な P 値か近似か?"][0] == "正確" and total == 1680
    assert res["P 値"][0] == ap(count / total, EXACT)
    asym = sec(run("one_way", col(KW_SMALL), {"test": "kruskal", "p_method": "asymptotic"}), "Kruskal-Wallis 検定")
    assert asym["P 値"][0] == ap(math.exp(-h / 2), SAME_ALGO)  # chi-square with 2 df: P = exp(-H/2)


# ---------------------------------------------------------------------------- Kaplan-Meier by hand
def test_kaplan_meier_six_subjects_by_hand():
    # times 2, 3+, 4, 4, 6+, 8 (+ = censored). Product-limit:
    #   t=2: 6 at risk, 1 death -> 5/6;  t=4: 4 at risk, 2 deaths -> 5/6 * 2/4 = 5/12;  t=8: 1 at risk, 1 death -> 0
    # Greenwood: Var = S^2 * sum d / (n (n - d)); log-log CI: S^exp(+-z * sqrt(sum) / log S)
    # Median: first time S < 0.5 -> 4.
    res = run("survival", surv_table({"g": ([2, 3, 4, 4, 6, 8], [1, 0, 1, 1, 0, 1])}), {})
    curve = {r[0]: r[1:] for r in [s for s in res["sections"] if s["title"] == "g" and s.get("tab")][0]["rows"]}
    expect = {2.0: (Fraction(5, 6), 1 / 30), 3.0: (Fraction(5, 6), 1 / 30), 4.0: (Fraction(5, 12), 1 / 30 + 2 / 8), 6.0: (Fraction(5, 12), 1 / 30 + 2 / 8)}
    for t, (s, g) in expect.items():
        s = float(s)
        se_ll = math.sqrt(g) / abs(math.log(s))
        theta = math.log(-math.log(s))
        lo, hi = math.exp(-math.exp(theta + Z975 * se_ll)), math.exp(-math.exp(theta - Z975 * se_ll))
        assert curve[t][0] == ap(100 * s, EXACT), t
        assert curve[t][3] == ap(100 * s * math.sqrt(g), SAME_ALGO), t
        assert curve[t][1] == ap(100 * lo, SAME_ALGO) and curve[t][2] == ap(100 * hi, SAME_ALGO), t
    assert curve[8.0][0] == 0 and curve[8.0][1] is None
    assert sec(res, "生存期間の中央値")["g"][0] == 4.0


# ============================================================================ (B) R with fixed settings
SLEEP1 = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0]  # R datasets::sleep
SLEEP2 = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4]
SLEEP = col({"g1": SLEEP1, "g2": SLEEP2})


# ---------------------------------------------------------------------------- t tests
@pytest.mark.parametrize("test,title,ci_keys,ref", [
    # R: t.test(g1, g2, var.equal = TRUE): t, df, P, conf.int
    ("unpaired_t", "対応のない t 検定", ("差の 95% CI 下限", "差の 95% CI 上限"),
     (-1.860813467486852835, 18, 0.079186714215938175, -3.363874032287598403, 0.203874032287598594)),
    # R: t.test(g1, g2)  (Welch)
    ("welch_t", "Welch の補正つき対応のない t 検定", ("差の 95% CI 下限", "差の 95% CI 上限"),
     (-1.860813467486853057, 17.776473516178498357, 0.079394140187358173, -3.365483230711710405, 0.205483230711710180)),
    # R: t.test(g1, g2, paired = TRUE)
    ("paired_t", "対応のある t 検定", ("95% CI 下限", "95% CI 上限"),
     (-4.0621276833820365582, 9, 0.0028328901973842702, -2.4598857632769823844, -0.7001142367230175356)),
])
def test_t_tests_sleep(test, title, ci_keys, ref):
    t, df, p, lo, hi = ref
    res = run("two_group", SLEEP, {"test": test, "f_test": False})
    m = sec(res, title)
    label = "Welch の補正つき t, df" if test == "welch_t" else "t, df"
    assert m[label][0] == f"t={t:.4g}, df={df:.4g}"
    assert m["P 値"][0] == ap(p, SAME_ALGO)
    d = sec(res, "差の大きさ")
    assert d[ci_keys[0]][0] == ap(lo, SAME_ALGO) and d[ci_keys[1]][0] == ap(hi, SAME_ALGO)


# ---------------------------------------------------------------------------- rank tests with ties
def test_mann_whitney_normal_approximation_with_ties_and_continuity_correction():
    # R: wilcox.test(g1, g2, exact = FALSE, correct = TRUE): W = 25.5, P = 0.069327575433626581
    m = sec(run("two_group", SLEEP, {"test": "mann_whitney", "p_method": "asymptotic"}), "Mann-Whitney 検定")
    assert m["Mann-Whitney U"][0] == 25.5 and m["正確な P 値か近似か?"][0] == "近似"
    assert m["P 値"][0] == ap(0.069327575433626581, SAME_ALGO)


def test_mann_whitney_exact_with_ties_matches_r46():
    # R 4.6: wilcox.test(g1, g2) (exact with ties by default): P = 0.065816536404771697
    m = sec(run("two_group", SLEEP, {"test": "mann_whitney"}), "Mann-Whitney 検定")
    assert m["正確な P 値か近似か?"][0] == "正確" and m["P 値"][0] == ap(0.065816536404771697, EXACT)


SR_TITLE = "Wilcoxon の対応のある符号付き順位検定"


def test_signed_rank_exact_with_ties_and_a_zero():
    # sleep differences: one zero (dropped, Wilcoxon's method) and ties among the rest; all 9 negative.
    # R: d <- g1 - g2; wilcox.test(d[d != 0], exact = TRUE): V = 0, P = 0.00390625 (= 2 / 2^9)
    w = sec(run("two_group", SLEEP, {"test": "wilcoxon"}), SR_TITLE)
    assert w["P 値"][0] == ap(0.00390625, EXACT) and w["正確な P 値か近似か?"][0] == "正確"
    assert w["差が 0 の対の数(除外)"][0] == 1


def test_signed_rank_scipy_default_p_value():
    # p_method "scipy" (the library's default rule): with ties and n <= 13 scipy 1.18 enumerates
    # every sign pattern, so P is exact: 0.00390625 (R exact, above). R's normal approximation would be
    # wilcox.test(d[d != 0], exact = FALSE, correct = FALSE)$p.value = 0.0076324416482055155.
    w = sec(run("two_group", SLEEP, {"test": "wilcoxon", "p_method": "scipy"}), SR_TITLE)
    assert w["P 値"][0] == ap(0.00390625, EXACT)


# Fixed 2026-12-07: column.signed_rank now labels scipy's complete permutation P (ties/zeros, n <= 13) as exact.
def test_signed_rank_scipy_default_is_labelled_exact_when_it_is():
    w = sec(run("two_group", SLEEP, {"test": "wilcoxon", "p_method": "scipy"}), SR_TITLE)
    assert w["正確な P 値か近似か?"][0] == "正確"


def test_signed_rank_normal_approximation_for_200_or_more_pairs():
    # 230 pairs, 10 zero differences (dropped) -> 220 ranked, ties: the app uses the normal approximation
    # with tie and continuity correction. R: dl <- ((1:230 * 37) %% 23) - 9
    #   wilcox.test(dl[dl != 0], exact = FALSE, correct = TRUE): V = 16165, P = 2.1787562426434093e-05
    dl = [(i * 37) % 23 - 9 for i in range(1, 231)]
    w = sec(run("two_group", col({"a": dl, "b": [0] * 230}), {"test": "wilcoxon"}), SR_TITLE)
    assert w["正確な P 値か近似か?"][0] == "近似" and w["差が 0 の対の数(除外)"][0] == 10
    assert w["正・負の順位の和"][0].split(",")[0] == "16165"
    assert w["P 値"][0] == ap(2.1787562426434093e-05, SAME_ALGO)


INSECT = {s: c for s, c in zip("ABCDEF", [[10, 7, 20, 14, 14, 12, 10, 23, 17, 20, 14, 13], [11, 17, 21, 11, 16, 14, 17, 17, 19, 21, 7, 13],
                                          [0, 1, 7, 2, 3, 1, 2, 1, 3, 0, 1, 4], [3, 5, 12, 6, 4, 3, 5, 5, 5, 5, 2, 4],
                                          [3, 5, 3, 5, 3, 6, 1, 1, 3, 2, 6, 4], [11, 9, 15, 22, 15, 16, 13, 10, 26, 26, 24, 13]])}


def test_kruskal_wallis_with_ties_insectsprays():
    # R: kruskal.test(count ~ spray, InsectSprays): H = 54.691344622371446, P = 1.5108444394185103e-10 (tie-corrected)
    r = sec(run("one_way", col(INSECT), {"test": "kruskal"}), "Kruskal-Wallis 検定")
    assert r["正確な P 値か近似か?"][0] == "近似"  # far too many arrangements to enumerate
    assert r["Kruskal-Wallis 統計量"][0] == ap(54.691344622371446, SAME_ALGO) and r["P 値"][0] == ap(1.5108444394185103e-10, SAME_ALGO)


def test_kruskal_wallis_asymptotic_hollander_wolfe():
    # ?kruskal.test example (Hollander & Wolfe): kruskal.test(list(x, y, z)): H = 0.77142857142857224, P = 0.67996477357889362
    hw = {"x": [2.9, 3.0, 2.5, 2.6, 3.2], "y": [3.8, 2.7, 4.0, 2.4], "z": [2.8, 3.4, 3.7, 2.2, 2.0]}
    r = sec(run("one_way", col(hw), {"test": "kruskal", "p_method": "asymptotic"}), "Kruskal-Wallis 検定")
    assert r["Kruskal-Wallis 統計量"][0] == ap(0.77142857142857224, SAME_ALGO) and r["P 値"][0] == ap(0.67996477357889362, SAME_ALGO)


def test_friedman_with_ties():
    # 8 subjects x 3 treatments with ties within rows (6^8 orderings: too many for the exact P).
    # R: friedman.test(FR): chi2 = 10.32, P = 0.0057416996856542021
    fr = [[5, 7, 7], [3, 4, 6], [6, 6, 8], [2, 5, 5], [4, 4, 4], [7, 9, 8], [1, 3, 2], [5, 6, 9]]
    t = {"type": "column", "groups": ["a", "b", "c"], "nrep": 1, "values": [[[v] for v in r] for r in fr]}
    f = sec(run("rm_one_way", t, {"test": "friedman"}), "Friedman 検定")
    assert f["正確な P 値か近似か?"][0] == "近似"
    assert f["Friedman 統計量"][0] == ap(10.32, SAME_ALGO) and f["P 値"][0] == ap(0.0057416996856542021, SAME_ALGO)


def test_kolmogorov_smirnov_exact():
    # R: ks.test(kx, ky) (exact, no ties): D = 0.7, P = 0.012020659079482608
    kx = [0.61, 0.29, 0.06, 0.59, -1.73, -0.74, 0.51, -0.56]
    ky = [1.39, 1.64, 0.05, 1.12, 0.64, 2.82, 0.37, 1.77, 1.09, 0.28]
    m = sec(run("two_group", col({"x": kx, "y": ky}), {"test": "ks"}), "Kolmogorov-Smirnov 検定")
    assert m["Kolmogorov-Smirnov D"][0] == ap(0.7, EXACT) and m["P 値"][0] == ap(0.012020659079482608, SAME_ALGO)


@pytest.mark.parametrize("values,w,p", [
    ([115, 117, 120, 123, 126, 129, 132, 135, 139, 142, 146, 150, 154, 159, 164], 0.96035718052678753, 0.69860547352489777),  # shapiro.test(women$weight)
    (SLEEP1 + SLEEP2, 0.94607276250996897, 0.31137541672322422),  # shapiro.test(c(g1, g2))
])
def test_shapiro_wilk(values, w, p):
    r = sec(run("normality", col({"v": values}), {"tests": ["shapiro"]}), "Shapiro-Wilk 検定")
    assert r["W"][0] == ap(w, SAME_ALGO) and r["P 値"][0] == ap(p, SAME_ALGO)


# ---------------------------------------------------------------------------- correlation
def test_spearman_with_ties_t_approximation():
    # n = 12 > 9: the app uses the t approximation. R: cor.test(sx, sy, method = "spearman", exact = FALSE):
    # rho = 0.94190140845070425, P = 4.7266562385357668e-06
    sx = [1, 2, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10]
    sy = [2, 1, 3, 3, 5, 4, 6, 8, 7, 7, 10, 9]
    r = sec(run("correlation", col({"x": sx, "y": sy}), {"pairs": "two", "method": "spearman"}), "相関")
    assert r["Spearman の r"][0] == ap(0.94190140845070425, EXACT) and r["P 値"][0] == ap(4.7266562385357668e-06, SAME_ALGO)


def test_pearson_women():
    # R: cor.test(women$height, women$weight): r, P, conf.int (Fisher z)
    h = list(range(58, 73))
    w = [115, 117, 120, 123, 126, 129, 132, 135, 139, 142, 146, 150, 154, 159, 164]
    r = sec(run("correlation", col({"h": h, "w": w}), {"pairs": "two"}), "相関")
    assert r["r"][0] == ap(0.99549476778421608, EXACT)
    assert r["P 値"][0] == ap(1.0909729585999657e-14, 1e-6)  # far tail of t(13): both libraries, 1e-6
    assert r["95% 信頼区間"][0] == f"{0.98609700126076505:.4g} 〜 {0.99854474525651316:.4g}"


# ---------------------------------------------------------------------------- multiple comparisons of a stack of P values
PV = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]


def _adjusted(opt):
    return [r[3] for r in run("p_values", col({"P": PV}), opt)["sections"][0]["rows"]]


@pytest.mark.parametrize("opt,ref", [
    # R: p.adjust(pv, "bonferroni")
    ({"approach": "sig", "sig": "bonferroni"}, [0.01, 0.08, 0.39, 0.41, 0.42, 0.6, 0.74, 1, 1, 1]),
    # R: p.adjust(pv, "BH")
    ({"approach": "fdr", "fdr": "fdr_bh", "q": 5}, [0.01, 0.04, 0.084, 0.084, 0.084, 0.1, 0.105714285714285705, 0.216, 0.216, 0.216]),
    # R: p.adjust(pv, "BY")
    ({"approach": "fdr", "fdr": "fdr_by", "q": 5}, [0.029289682539682539, 0.117158730158730157, 0.246033333333333326, 0.246033333333333326,
                                                   0.246033333333333326, 0.292896825396825378, 0.309633786848072523, 0.632657142857142807,
                                                   0.632657142857142807, 0.632657142857142807]),
])
def test_p_adjust_matches_r(opt, ref):
    assert _adjusted(opt) == [ap(v, EXACT) for v in ref]


def test_sidak_and_holm_sidak_by_formula():
    # not in R's p.adjust. Sidak: 1 - (1 - p)^m. Holm-Sidak (step-down): p_(i) -> 1 - (1 - p_(i))^(m - i + 1),
    # made monotone by a running maximum (PV is already sorted).
    m = len(PV)
    assert _adjusted({"approach": "sig", "sig": "sidak"}) == [ap(1 - (1 - p) ** m, EXACT) for p in PV]
    step = [1 - (1 - p) ** (m - i) for i, p in enumerate(PV)]
    assert _adjusted({"approach": "sig", "sig": "holm-sidak"}) == [ap(max(step[: i + 1]), EXACT) for i in range(m)]


def test_holm_hochberg_hommel_are_not_offered():
    # The only Holm variant offered is Holm-Sidak; R's holm / hochberg / hommel have no counterpart.
    for key in ("holm", "hochberg", "hommel"):
        with pytest.raises(TableError):
            run("p_values", col({"P": PV}), {"approach": "sig", "sig": key})


# ---------------------------------------------------------------------------- prop.test = chi-square on the 2x2 table
@pytest.mark.parametrize("test,chi2,p", [
    ("chi2", 4.166666666666666963, 0.041226833337163572),   # R: prop.test(c(15, 25), c(50, 50), correct = FALSE)
    ("yates", 3.375, 0.06619257972219339),                  # R: prop.test(c(15, 25), c(50, 50), correct = TRUE)
])
def test_two_proportions_like_prop_test(test, chi2, p):
    r = sec(run("contingency", table("contingency", [[15, 35], [25, 25]]), {"test": test}), "P 値と統計的有意性")
    assert r["χ², df"][0] == f"{chi2:.4g}, 1" and r["P 値"][0] == ap(p, SAME_ALGO)


# ---------------------------------------------------------------------------- logistic regression (Spector & Mazzeo 1980)
SPECTOR = [  # GPA, TUCE, PSI, GRADE (statsmodels.datasets.spector)
    (2.66, 20, 0, 0), (2.89, 22, 0, 0), (3.28, 24, 0, 0), (2.92, 12, 0, 0), (4.00, 21, 0, 1), (2.86, 17, 0, 0), (2.76, 17, 0, 0), (2.87, 21, 0, 0),
    (3.03, 25, 0, 0), (3.92, 29, 0, 1), (2.63, 20, 0, 0), (3.32, 23, 0, 0), (3.57, 23, 0, 0), (3.26, 25, 0, 1), (3.53, 26, 0, 0), (2.74, 19, 0, 0),
    (2.75, 25, 0, 0), (2.83, 19, 0, 0), (3.12, 23, 1, 0), (3.16, 25, 1, 1), (2.06, 22, 1, 0), (3.62, 28, 1, 1), (2.89, 14, 1, 0), (3.51, 26, 1, 0),
    (3.54, 24, 1, 1), (2.83, 27, 1, 1), (3.39, 17, 1, 1), (2.67, 24, 1, 0), (3.65, 21, 1, 1), (4.00, 23, 1, 1), (3.10, 21, 1, 0), (2.39, 19, 1, 1)]
SPECTOR_T = {"type": "multiple", "groups": ["GPA", "TUCE", "PSI", "GRADE"], "nrep": 1, "values": [[[v] for v in r] for r in SPECTOR]}
# R: glm(GRADE ~ GPA + TUCE + PSI, binomial, control = glm.control(epsilon = 1e-14, maxit = 100)). With the default
# epsilon = 1e-8 the coefficients agree to ~1e-10 but the SEs only to ~1e-5 (IRLS stops one step before the maximum).
LOGIT = {"coef": [-13.02134685811568637, 2.82611259488932198, 0.09515766131790919, 2.37868765509335311],
         "se": [4.93132421298961177, 1.26294107552788404, 0.14155420566544136, 1.06456425440956837],
         "z": [-2.64053757078395446, 2.23772323954865726, 0.67223478716563989, 2.23442375154013373],
         "p": [0.008277461427468033, 0.025239108790862882, 0.501434238056974735, 0.025455204349196934],
         # confint.default (Wald) -- the app's method (its note says Wald). Profile likelihood, confint(), would be
         # lower -25.168, 0.63937, -0.17021, 0.47861 / upper -4.9024, 5.7573, 0.40504, 4.8103.
         "lo": [-22.68656471166564970, 0.35079357225838947, -0.18228348364653146, 0.29218005722186424],
         "hi": [-3.35612900456572305, 5.30143161752025449, 0.37259880628234987, 4.46519525296484154],
         "dev": 25.779268444262829, "null": 41.183459393234578}


def test_logistic_regression_spector():
    res = run("logistic_regression", SPECTOR_T, {"y": "GRADE", "x": ["GPA", "TUCE", "PSI"]})
    par = sec(res, "パラメータの推定値")
    names = ["β0(切片)", "β: GPA", "β: TUCE", "β: PSI"]
    for i, k in enumerate(names):
        est, se, ci, z, p = par[k][:5]
        assert est == ap(LOGIT["coef"][i], ML) and se == ap(LOGIT["se"][i], ML), k
        assert z == ap(LOGIT["z"][i], ML) and p == ap(LOGIT["p"][i], ML), k
        assert ci == f"{LOGIT['lo'][i]:.4g} 〜 {LOGIT['hi'][i]:.4g}", k
    odds = sec(res, "オッズ比")
    for i, k in enumerate(["β0(切片)", "GPA", "TUCE", "PSI"]):
        assert odds[k][0] == ap(math.exp(LOGIT["coef"][i]), ML)  # R: exp(coef(f))
        assert odds[k][1] == f"{math.exp(LOGIT['lo'][i]):.4g} 〜 {math.exp(LOGIT['hi'][i]):.4g}", k  # exp(confint.default(f))
    fit = sec(res, "あてはまりのよさ")
    g2 = LOGIT["null"] - LOGIT["dev"]  # R: f$null.deviance - deviance(f); AIC(f) = 33.779268444 is not shown by the app
    assert fit["尤度比検定 (G²), df"][0] == f"{g2:.4g}, 3"
    assert fit["尤度比検定の P 値"][0] == ap(D.chi2.sf(g2, 3), ML)
    assert fit["McFadden の擬似 R²"][0] == ap(1 - LOGIT["dev"] / LOGIT["null"], ML)  # = 1 - logLik / logLik(null)


def test_logistic_regression_perfect_separation_is_refused():
    # R: glm(y ~ x, binomial) on x = 1..6, y = 0,0,0,1,1,1 only warns ("glm.fit: fitted probabilities numerically 0 or 1
    # occurred") and returns slope 47.23 (meaningless). The app refuses and names perfect separation.
    t = {"type": "multiple", "groups": ["x", "y"], "nrep": 1, "values": [[[x], [y]] for x, y in zip(range(1, 7), [0, 0, 0, 1, 1, 1])]}
    with pytest.raises(TableError, match="完全分離"):
        run("logistic_regression", t, {"y": "y", "x": ["x"]})


# ---------------------------------------------------------------------------- survival: Freireich et al. (1963) leukaemia remission
MP_T = [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35]
MP_E = [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
PL_T = [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23]
LEUK = surv_table({"6-MP": (MP_T, MP_E), "Placebo": (PL_T, [1] * 21)})


def test_kaplan_meier_with_ties_and_censoring_leukaemia():
    # R: survfit(Surv(t, e) ~ 1, subset = 6-MP, conf.type = "log-log"): surv, lower, upper, surv * std.err (Greenwood)
    ref = {6: (0.85714285714285710, 0.61971795526598394, 0.95155174764699701, 0.076360354832121252),
           7: (0.80672268907563016, 0.56314656462223334, 0.92280901920288039, 0.086935285180057192),
           10: (0.75294117647058811, 0.50319951079995651, 0.88936183516926537, 0.096349652994320495),
           13: (0.69019607843137243, 0.43161022248618408, 0.84906596334945061, 0.106814707775009815),
           16: (0.62745098039215674, 0.36751085598750205, 0.80491218947184118, 0.114053865256752526),
           22: (0.53781512605042003, 0.26777893676713499, 0.74679071763539440, 0.128233751693033970),
           23: (0.44817927170868338, 0.18805200595923241, 0.68014262849524132, 0.134591456755760425),
           35: (0.44817927170868338, 0.18805200595923241, 0.68014262849524132, 0.134591456755760425)}
    res = run("survival", LEUK, {})
    curve = {r[0]: r[1:] for r in [s for s in res["sections"] if s["title"] == "6-MP" and s.get("tab")][0]["rows"]}
    for t, (s, lo, hi, se) in ref.items():
        assert curve[float(t)] == [ap(100 * s, EXACT), ap(100 * lo, SAME_ALGO), ap(100 * hi, SAME_ALGO), ap(100 * se, SAME_ALGO)], t
    # R: summary(survfit(...))$table: median 23 [13, NA] (6-MP), 8 [4, 11] (placebo)
    med = sec(res, "生存期間の中央値")
    assert med["6-MP"] == [23.0, 13.0, "+∞(未定義)"] and med["Placebo"] == [8.0, 4.0, 11.0]


def test_log_rank_and_gehan_breslow_wilcoxon_leukaemia():
    res = run("survival", LEUK, {})
    lr = sec(res, "Log-rank (Mantel-Cox) 検定")
    # R: survdiff(Surv(t, e) ~ trt): chisq = 16.792940989216525, P = 4.1688091093345626e-05
    assert lr["χ²"][0] == ap(16.792940989216525, SAME_ALGO) and lr["P 値"][0] == ap(4.1688091093345626e-05, SAME_ALGO)
    gb = sec(res, "Gehan-Breslow-Wilcoxon 検定")
    # survival has no Gehan test (survdiff rho = 1 is Peto-Peto); reference_more.R writes out the two-group weighted
    # log-rank statistic with weight = number at risk: 13.457852049631065, P = 2.4398292189055371e-04
    # (SAS PROC LIFETEST "Wilcoxon" for these data: 13.4579).
    assert gb["χ²"][0] == ap(13.457852049631065, SAME_ALGO) and gb["P 値"][0] == ap(2.4398292189055371e-04, SAME_ALGO)
    hr = {r[0]: r[1:] for r in [s for s in res["sections"] if s["title"].startswith("ハザード比")][0]["rows"]}
    # R: coxph(Surv(t, e) ~ trt, ties = "breslow"): exp(coef), lower .95, upper .95 (trt = 1 for 6-MP)
    assert hr["6-MP / Placebo"] == [ap(0.22108867522365330, ML), ap(0.09907056565000069, ML), ap(0.49338773823938209, ML)]


@pytest.mark.parametrize("ties,ref", [
    # R: summary(coxph(Surv(t, e) ~ trt, ties = ...)): coef, se, P (Wald); exp(coef) and CI; logtest; loglik (null, model)
    ("efron", (-1.57212514882906618, 0.41239671770945546, 0.00013775376198676533, 0.09251283726200352, 0.46587289723447267,
               16.351690838952209, -93.184269996847732, -85.008424577371628)),
    ("breslow", (-1.50919141258587808, 0.40956440636674124, 0.00022881979907346756, 0.09907056565000069, 0.49338773823938209,
                 15.210856814199275, -93.985050478245185, -86.379622071145548)),
])
def test_cox_regression_tied_times(ties, ref):
    coef, se, p, lo, hi, lrt, ll0, ll1 = ref
    t = {"type": "multiple", "groups": ["t", "e", "trt"], "nrep": 1,
         "values": [[[a], [b], [c]] for a, b, c in zip(MP_T + PL_T, MP_E + [1] * 21, [1] * 21 + [0] * 21)]}
    res = run("cox_regression", t, {"time": "t", "event": "e", "ties": ties})
    b = sec(res, "パラメータの推定値(β)")["trt"]
    assert b[0] == ap(coef, ML) and b[1] == ap(se, ML) and b[4] == ap(p, ML)
    h = sec(res, "ハザード比")["trt"]
    assert h[0] == ap(math.exp(coef), ML) and h[1] == f"{lo:.4g} 〜 {hi:.4g}"
    assert sec(res, "モデル全体の検定(H0: すべての β = 0)")["偏尤度比検定"][0] == ap(lrt, ML)
    assert sec(res, "モデルの診断")["偏対数尤度 (LL)"] == [ap(ll1, ML), ap(ll0, ML)]


def test_median_survival_not_reached_is_undefined():
    # times 3, 5+, 7, 9+, 10+, 12+: S falls to 5/6 * 3/4 = 0.625 and no lower.
    # R: summary(survfit(...))$table["median"] = NA; min(surv) = 0.625
    res = run("survival", surv_table({"g": ([3, 5, 7, 9, 10, 12], [1, 0, 1, 0, 0, 0])}), {})
    assert sec(res, "生存期間の中央値")["g"][0] == "未定義"
    assert any("未定義" in n for n in res["notes"])


# Fixed 2026-12-07: Prism Statistics Guide (Interpreting results: Median survival times): when the curve is horizontal at 50%,
# Prism reports the average of the first and last times at which survival is 50% (Machin); R survfit agrees.
def test_median_survival_when_the_curve_sits_at_exactly_one_half():
    res = run("survival", surv_table({"g": ([2, 4, 6, 8], [1, 1, 1, 1])}), {})
    assert sec(res, "生存期間の中央値")["g"][0] == 5.0  # R: summary(survfit(Surv(c(2,4,6,8), rep(1,4)) ~ 1))$table["median"]


# ---------------------------------------------------------------------------- mixed-effects model (R at run time)
# lme4::sleepstudy, Days 0-3 (Reaction rounded to 4 decimals), one row per subject; five values deleted.
SLEEPSTUDY = [
    [249.5600, 258.7047, 250.8006, 321.4398], [222.7339, 205.2658, None, 204.7070], [199.0539, 194.3322, 234.3200, 232.8416],
    [321.5426, 300.4002, 283.8565, 285.1330], [287.6079, 285.0000, 301.8206, None], [234.8606, 242.8118, 272.9613, 309.7688],
    [283.8424, 289.5550, 276.7693, 299.8097], [265.4731, 276.2012, 243.3647, 254.6723], [241.6083, None, 254.4907, 270.8021],
    [312.3666, 313.8058, 291.6112, 346.1222], [236.1032, 230.3167, 238.9256, 254.9220], [256.2968, 243.4543, 256.2046, 255.5271],
    [250.5265, 300.0576, 269.8939, 280.5891], [None, 298.1939, 326.8785, None], [271.9235, 268.4369, 257.2424, 277.6566],
    [225.2640, 234.5235, 238.9008, 240.4730], [269.8804, 272.4428, 277.8989, 281.7895], [269.4117, 273.4740, 297.5968, 310.6316]]
SLEEPSTUDY_T = {"type": "column", "groups": ["d0", "d1", "d2", "d3"], "nrep": 1,
                "values": [[[v] if v is not None else [] for v in r] for r in SLEEPSTUDY]}


@pytest.mark.parametrize("ddf,need,ref", [
    # R: anova(lmer(value ~ cond + (1 | subject), REML = TRUE), type = 3, ddf = "Satterthwaite"): NumDF, DenDF, F, P
    ("satterthwaite", "mixed", (3, 45.9338474519196893, 4.7426736792778366, 0.0057841603799459532)),
    # R: ... ddf = "Kenward-Roger" (pbkrtest)
    ("kr", "kr", (3, 46.2609935437610815, 4.7393904430343703, 0.0057775745839900158)),
])
def test_mixed_model_sleepstudy(ddf, need, ref):
    if not rbridge.capabilities()[need]:
        pytest.skip("R with lmerTest (and pbkrtest for Kenward-Roger) is not installed")
    ndf, dendf, f, p = ref
    res = run("rm_one_way", SLEEPSTUDY_T, {"test": "rm_anova", "missing": "mixed", "ddf": ddf})
    fixed = sec(res, "固定効果(タイプ III)")["処置(列間)"]
    assert fixed[0] == ap(p, REML) and fixed[3] == f"F ({ndf}, {dendf:.4g}) = {f:.4g}"
    rand = sec(res, "変量効果")
    # R: as.data.frame(VarCorr(m)): vcov / sdcor of subject and residual (the same for both ddf methods)
    assert rand["個体"] == [ap(28.801643283243063, REML), ap(829.53465581518026, REML)]
    assert rand["残差"] == [ap(16.371321645237838, REML), ap(268.02017241183296, REML)]
    m = sec(res, "対応づけは有効だったか")
    # R: ranova(m): LRT = 42.606576408199771, Df = 1, P = 6.6933966071378575e-11
    assert m["カイ二乗, df"][0] == f"{42.606576408199771:.4g}, 1" and m["P 値"][0] == ap(6.6933966071378575e-11, REML)
    assert sec(res, "データの要約") == {"値の数": [67], "個体の数": [18], "欠損値の数": [5]}
