"""The notebook's code calls the libraries directly. Run it and check that it reproduces the
numbers the app shows, for every analysis and every kind of option."""
import contextlib
import io
import warnings

import pytest

from statbench import column, grouped, nbcode, repeated, xy

from test_against_r import BOTH, DOSE, MIXED, PLANT, RM1, TOOTH

APP = {"descriptive": column.descriptive, "normality": column.normality, "two_group": column.two_group, "one_way": column.one_way,
       "rm_one_way": repeated.rm_one_way, "two_way_anova": grouped.two_way_anova, "rm_two_way": repeated.rm_two_way,
       "linear_regression": xy.linear_regression, "nonlinear": xy.nonlinear}


def run(kind, table, opt):
    """Execute the generated notebook code for one analysis; returns its namespace and printed text."""
    ns = {}
    out = io.StringIO()
    with warnings.catch_warnings(), contextlib.redirect_stdout(out):
        warnings.simplefilter("ignore")
        exec(nbcode.PRELUDE, ns)
        exec(nbcode.data_cell("t1", table), ns)
        exec(nbcode.GENERATORS[kind]("t1", table, opt), ns)
    return ns, out.getvalue()


def mc_rows(result):
    return [s for s in result["sections"] if s.get("tab")][0]["rows"]


TWO = [
    {"test": "unpaired_t"}, {"test": "welch_t", "tails": "one", "direction": "b_a", "conf": 90}, {"test": "paired_t"},
    {"test": "ratio_paired_t"}, {"test": "mann_whitney"}, {"test": "mann_whitney", "p_method": "scipy"},
    {"test": "mann_whitney", "p_method": "asymptotic"}, {"test": "ks"}, {"test": "wilcoxon"}, {"test": "wilcoxon", "pratt": True},
    {"test": "wilcoxon", "p_method": "scipy"},
]


@pytest.mark.parametrize("opt", TWO, ids=lambda o: "-".join(f"{v}" for v in o.values()))
def test_two_group_code_reproduces_the_p_value(opt):
    opt = {"a": "ctrl", "b": "trt1", **opt}
    ns, _ = run("two_group", PLANT, opt)
    assert ns["p_value"] == pytest.approx(column.two_group(PLANT, opt)["comparisons"][0]["p"], rel=1e-9)


def test_t_test_code_reports_the_same_interval():
    opt = {"test": "welch_t", "a": "ctrl", "b": "trt1", "direction": "b_a", "conf": 90}
    ns, text = run("two_group", PLANT, opt)
    assert (ns["ci"].low, ns["ci"].high) == (pytest.approx(-0.9136742931), pytest.approx(0.1716742931))
    assert "difference between means (trt1 - ctrl)" in text


ONE = [
    {"compare": "all"}, {"compare": "control"}, {"compare": "control", "control": "trt1", "swap": True},
    {"compare": "all", "method": "sidak"}, {"compare": "all", "method": "bonferroni", "swap": True},
    {"compare": "control", "control": "trt2", "method": "holm-sidak"}, {"compare": "all", "method": "lsd"},
    {"compare": "all", "method": "fdr_tsbky"}, {"compare": "all", "method": "fdr_bh"},
    {"test": "welch", "compare": "all"}, {"test": "welch", "compare": "all", "method": "games_howell"},
    {"test": "welch", "compare": "all", "method": "tamhane_t2"},
    {"test": "kruskal", "compare": "all"}, {"test": "kruskal", "compare": "control", "control": "trt1", "method": "dunn_uncorrected"},
]


@pytest.mark.parametrize("opt", ONE, ids=lambda o: "-".join(f"{v}" for v in o.values()))
def test_one_way_code_reproduces_the_comparisons(opt):
    ns, _ = run("one_way", PLANT, opt)
    app = mc_rows(column.one_way(PLANT, opt))
    got = ns["comparisons"]
    assert list(got["comparison"]) == [r[0] for r in app]
    tol = 2e-3 if opt.get("method") is None and opt.get("compare") == "control" else 1e-9  # Dunnett integrates numerically
    assert list(got["adjusted P"]) == [pytest.approx(r[-1], rel=tol, abs=tol if tol > 1e-6 else 0) for r in app]
    assert list(got.iloc[:, 1]) == [pytest.approx(r[1], rel=1e-9) for r in app]  # mean (rank) difference, with its sign
    if "CI lower" in got and app[0][2] is not None:
        assert list(got["CI lower"]) == [pytest.approx(r[2], rel=tol, abs=tol if tol > 1e-6 else 0) for r in app]
        assert list(got["CI upper"]) == [pytest.approx(r[3], rel=tol, abs=tol if tol > 1e-6 else 0) for r in app]


def test_one_way_code_reproduces_the_anova_tables():
    ns, _ = run("one_way", PLANT, {})
    assert ns["anova"].loc["C(group)", "PR(>F)"] == pytest.approx(0.01590995833)
    assert ns["brown_forsythe"].pvalue == pytest.approx(0.3412266241) and ns["bartlett"].pvalue == pytest.approx(0.2370967736)
    ns, _ = run("one_way", PLANT, {"test": "welch"})
    assert ns["welch"].pvalue == pytest.approx(0.01739282149) and ns["brown_forsythe"].pvalue == pytest.approx(0.02054872747)
    ns, _ = run("one_way", PLANT, {"test": "kruskal"})
    assert ns["kruskal"].pvalue == pytest.approx(0.01842375573)


RM = [
    {"compare": "all"}, {"compare": "all", "method": "bonferroni"}, {"compare": "control", "control": "c1", "method": "holm-sidak"},
    {"sphericity": "assumed", "compare": "all", "method": "bonferroni"}, {"sphericity": "assumed", "compare": "control", "method": "sidak", "swap": True},
    {"test": "friedman", "compare": "all"}, {"test": "friedman", "compare": "control", "control": "c0", "method": "dunn_uncorrected"},
]


@pytest.mark.parametrize("opt", RM, ids=lambda o: "-".join(f"{v}" for v in o.values()))
def test_repeated_measures_code_reproduces_the_comparisons(opt):
    ns, _ = run("rm_one_way", RM1, opt)
    app = mc_rows(repeated.rm_one_way(RM1, opt))
    got = ns["comparisons"]
    assert list(got["comparison"]) == [r[0] for r in app]
    assert list(got["adjusted P"]) == [pytest.approx(r[-1], rel=1e-9) for r in app]
    assert list(got.iloc[:, 1]) == [pytest.approx(r[1], rel=1e-9) for r in app]
    if "CI lower" in got and app[0][2] is not None and len(app[0]) == 7:
        assert list(got["CI lower"]) == [pytest.approx(r[2], rel=1e-9) for r in app]


def test_repeated_measures_code_reproduces_the_anova():
    ns, _ = run("rm_one_way", RM1, {})
    assert ns["anova"].loc["C(cond)", "F"] == pytest.approx(35.39890959)
    assert ns["anova"].loc["C(subject)", "F"] == pytest.approx(14.71922, rel=1e-6)
    assert ns["gg"].loc[0, "eps"] == pytest.approx(0.684, rel=1e-3)
    incomplete = {**RM1, "values": RM1["values"] + [[[5], [6], [None], [7]]]}
    ns, _ = run("rm_one_way", incomplete, {"drop_incomplete": True})
    assert len(ns["wide"]) == 7 and ns["anova"].loc["C(cond)", "F"] == pytest.approx(35.39890959)
    ns, _ = run("rm_one_way", RM1, {"test": "friedman"})
    assert ns["friedman"].pvalue == pytest.approx(0.0002809384, rel=1e-6)


TWOWAY = [{"compare": "within_rows"}, {"compare": "within_rows", "method": "bonferroni", "family_scope": "all"},
          {"compare": "within_cols", "method": "holm-sidak"}, {"compare": "within_cols", "method": "fdr_bh", "family_scope": "all"}]


@pytest.mark.parametrize("opt", TWOWAY, ids=lambda o: "-".join(f"{v}" for v in o.values()))
def test_two_way_code_reproduces_the_comparisons(opt):
    ns, _ = run("two_way_anova", TOOTH, opt)
    app = mc_rows(grouped.two_way_anova(TOOTH, opt))
    got = ns["comparisons"]
    assert list(got["comparison"]) == [r[1] for r in app]
    assert list(got["mean diff"]) == [pytest.approx(r[2], rel=1e-9) for r in app]
    assert list(got["adjusted P"]) == [pytest.approx(r[-1], rel=1e-9) for r in app]


def test_two_way_code_reproduces_the_anova():
    for typ, expected in ((3, 657.8988333), (2, 694.8029848)):
        ns, _ = run("two_way_anova", TOOTH, {"ss_type": typ})
        assert ns["anova"].loc["C(row, Sum)", "sum_sq"] == pytest.approx(expected)
    one = {**TOOTH, "nrep": 1, "values": [[[c[1]] for c in row] for row in TOOTH["values"]]}
    ns, _ = run("two_way_anova", one, {})
    assert "C(row, Sum):C(column, Sum)" not in ns["anova"].index


RM2 = [(MIXED, {"design": "rows_within", "compare": "within_rows"}), (MIXED, {"design": "rows_within", "compare": "within_cols", "method": "bonferroni", "family_scope": "all"}),
       (MIXED, {"design": "rows_within", "compare": "within_rows", "between_test": "welch", "method": "holm-sidak", "family_scope": "all"}),
       (BOTH, {"design": "both_within", "compare": "within_rows"}), (BOTH, {"design": "both_within", "compare": "within_cols", "method": "lsd"})]


@pytest.mark.parametrize("table,opt", RM2, ids=lambda v: "-".join(f"{x}" for x in v.values()) if "design" in v else "t")
def test_two_way_repeated_code_reproduces_the_comparisons(table, opt):
    ns, _ = run("rm_two_way", table, opt)
    app = mc_rows(repeated.rm_two_way(table, opt))
    got = ns["comparisons"]
    assert list(got["comparison"]) == [r[1] for r in app]
    assert list(got["mean diff"]) == [pytest.approx(r[2], rel=1e-9) for r in app]
    assert list(got["adjusted P"]) == [pytest.approx(r[-1], rel=1e-9) for r in app]


def test_two_way_repeated_code_reproduces_the_anova():
    ns, _ = run("rm_two_way", MIXED, {"design": "rows_within"})
    a = ns["anova"].set_index("Source")
    assert a.loc["row", "SS"] == pytest.approx(140.708, rel=1e-5) and a.loc["Interaction", "F"] == pytest.approx(3.209, rel=1e-3)
    ns, _ = run("rm_two_way", BOTH, {"design": "both_within"})
    a = ns["anova"].set_index("Source")
    assert a.loc["column", "p_GG_corr"] == pytest.approx(0.000451, rel=3e-3)
    transposed = {"type": "grouped", "groups": ["t0", "t1", "t2", "t3"], "nrep": 5, "rowLabels": ["A", "B"],
                  "values": [[c for c in col] for col in zip(*MIXED["values"])]}
    ns, _ = run("rm_two_way", transposed, {"design": "groups_within"})
    assert ns["anova"].set_index("Source").loc["column", "SS"] == pytest.approx(140.708, rel=1e-5)


def test_descriptive_and_normality_code():
    opt = {"items": ["minmax", "quartiles", "mean", "ci_mean", "cv", "geomean", "hmean", "skew", "sum"], "conf": 90}
    ns, _ = run("descriptive", PLANT, opt)
    app = {r[0]: r[1:] for r in column.descriptive(PLANT, opt)["sections"][0]["rows"]}
    got = ns["summary"]
    assert got.loc["25% Percentile", "ctrl"] == pytest.approx(app["25 パーセンタイル"][0])
    assert got.loc["Lower 90% CI of mean", "trt1"] == pytest.approx(app["平均の 90% CI 下限"][1])
    assert got.loc["Kurtosis", "trt2"] == pytest.approx(app["尖度"][2]) and got.loc["Geometric SD factor", "ctrl"] == pytest.approx(app["幾何 SD 係数"][0])
    assert len(got) == len(app)
    ns, _ = run("normality", PLANT, {})
    n = ns["normality"].set_index(["column", "test"])
    assert n.loc[("ctrl", "Shapiro-Wilk"), "P value"] == pytest.approx(0.7474734438, rel=1e-5)
    assert n.loc[("ctrl", "Anderson-Darling"), "statistic"] == pytest.approx(0.2828625937)
    assert len(n) == 12


def test_regression_code():
    ns, _ = run("nonlinear", DOSE, {"model": "logdose4"})
    fit = ns["fits"]["Drug A"]
    assert fit.params["LogEC50"].value == pytest.approx(-7.119997424, rel=1e-5) and fit.chisqr == pytest.approx(267.5166466)
    ns, _ = run("nonlinear", DOSE, {"model": "logdose4", "fixed": {"Bottom": 0}})
    assert ns["fits"]["Drug A"].params["Bottom"].value == 0 and ns["fits"]["Drug A"].nfree == 24
    ns, _ = run("linear_regression", DOSE, {})
    assert ns["fits"]["Drug A"]["slope"] == pytest.approx(28.49555556)
    app = {r[0]: r[1] for r in xy.linear_regression(DOSE, {})["sections"][0]["rows"]}
    assert ns["fits"]["Drug A"]["intercept"] == pytest.approx(app["Y 切片"], rel=1e-12)
    assert ns["fits"]["Drug A"]["intercept_ci"] == pytest.approx([app["Y 切片 95% CI 下限"], app["Y 切片 95% CI 上限"]], rel=1e-12)
    # initial values and Strict convergence criteria: the notebook starts where the app starts and gets its values
    opt = {"model": "logdose4", "initial": {"LogEC50": -6, "HillSlope": 2}, "convergence": "strict"}
    ns, _ = run("nonlinear", DOSE, opt)
    app = xy.nonlinear(DOSE, opt)
    best = {r[0]: r[1:] for r in app["sections"][0]["rows"]}
    assert ns["fits"]["Drug A"].params["LogEC50"].value == pytest.approx(best["LogEC50"][0], rel=1e-10)
    assert ns["fits"]["Drug A"].init_values["HillSlope"] == 2


def test_the_code_does_not_use_tychestat():
    for kind, table, opt in [("one_way", PLANT, {"compare": "all"}), ("rm_two_way", MIXED, {"compare": "within_rows"}), ("nonlinear", DOSE, {})]:
        src = nbcode.PRELUDE + nbcode.data_cell("t1", table) + nbcode.GENERATORS[kind]("t1", table, opt)
        assert "statbench" not in src and "tychestat" not in src.lower()


from statbench import rowwise  # noqa: E402
from test_against_r import FACS  # noqa: E402

APP.update({"multiple_t": rowwise.multiple_t, "beta_regression": rowwise.beta_regression})
ROWWISE = [("multiple_t", {}), ("multiple_t", {"decision": "holm-sidak", "level": 0.05, "transform": "logit"}), ("multiple_t", {"variance": "pooled", "decision": "sidak", "level": 0.05}),
           ("multiple_t", {"variance": "welch", "decision": "fdr_bh", "level": 5, "transform": "logit"}), ("multiple_t", {"decision": "none", "level": 0.05}),
           ("beta_regression", {}), ("beta_regression", {"control": "Treated", "decision": "fdr_tsbky", "level": 5}),
           ("multiple_t", {"test": "paired", "decision": "none", "level": 0.05}), ("multiple_t", {"test": "ratio", "decision": "holm-sidak", "level": 0.05}),
           ("multiple_t", {"test": "mw", "decision": "fdr_tsbky", "level": 1}), ("multiple_t", {"test": "ks", "decision": "none", "level": 0.05}),
           ("multiple_t", {"test": "wilcoxon", "decision": "none", "level": 0.05}), ("multiple_t", {"test": "paired", "transform": "logit", "decision": "none", "level": 0.05})]


@pytest.mark.parametrize("kind,opt", ROWWISE, ids=lambda v: v if isinstance(v, str) else "-".join(f"{x}" for x in v.values()))
def test_rowwise_code_reproduces_the_results(kind, opt):
    ns, _ = run(kind, FACS, opt)
    app = APP[kind](FACS, opt)["sections"][0]["rows"]
    got = ns["res"]
    p_col = 2 if kind == "multiple_t" else 3
    assert list(got["P"]) == [pytest.approx(r[p_col], rel=1e-8) for r in app]
    assert list(got["adjusted P"]) == [pytest.approx(r[-1], rel=1e-8) for r in app]
    assert list(got.iloc[:, 1 if kind == "multiple_t" else 2]) == [pytest.approx(r[5 if kind == "multiple_t" else 6], rel=1e-8) for r in app]


def test_beta_regression_code_for_a_column_table():
    col = {"type": "column", "groups": ["A", "B", "C"], "nrep": 1, "values": [[[32.1], [25.3], [40.2]], [[35.4], [27.9], [38.8]], [[30.8], [24.1], [42.5]], [[33.9], [28.8], [41.1]], [[36.2], [26.0], [39.0]]]}
    ns, _ = run("beta_regression", col, {"control": "B"})
    app = rowwise.beta_regression(col, {"control": "B"})["sections"][0]["rows"]
    assert list(ns["res"]["comparison"]) == [r[1] for r in app] and list(ns["res"]["adjusted P"]) == [pytest.approx(r[-1], rel=1e-8) for r in app]


from statbench import rbridge  # noqa: E402
from test_against_r import RM1_MISSING  # noqa: E402

needs_r = pytest.mark.skipif(not rbridge.capabilities()["mixed"], reason="R with emmeans / lmerTest is not installed")


@needs_r
def test_r_backed_code_reproduces_the_comparisons():
    for kind, table, opt, app_fn in [
        ("rm_one_way", RM1, {"sphericity": "assumed", "compare": "all", "method": "tukey"}, repeated.rm_one_way),
        ("rm_one_way", RM1, {"sphericity": "assumed", "compare": "control", "control": "c1", "method": "dunnett"}, repeated.rm_one_way),
        ("two_way_anova", TOOTH, {"compare": "within_rows", "method": "tukey"}, grouped.two_way_anova),
        ("rm_one_way", RM1_MISSING, {"missing": "mixed", "compare": "all", "method": "tukey"}, repeated.rm_one_way),
        ("rm_one_way", RM1_MISSING, {"missing": "mixed", "compare": "control", "method": "holm-sidak"}, repeated.rm_one_way),
    ]:
        ns, _ = run(kind, table, opt)
        app = mc_rows(app_fn(table, opt))
        got = ns["comparisons"]
        p = got["adjusted P"] if "adjusted P" in got else got["p.value"]
        tol = 3e-3 if opt["method"] == "dunnett" else 1e-6
        assert list(p) == [pytest.approx(r[-1], rel=tol, abs=tol if tol > 1e-4 else 0) for r in app], (kind, opt)
        assert "statbench" not in nbcode.GENERATORS[kind]("t1", table, opt)
    ns, text = run("rm_one_way", RM1_MISSING, {"missing": "mixed"})
    assert ns["r_result"]["anova"][0]["NumDF"] == 3 and "Pr(>F)" in text


from test_against_r import MIXED_BALANCED, TREND  # noqa: E402


def test_code_for_the_added_python_features():
    ns, _ = run("descriptive", PLANT, {"items": ["ci_median"]})
    assert ns["summary"].loc["Lower 95% CI of median", "ctrl"] == 4.5 and ns["summary"].loc["Upper 95% CI of median", "ctrl"] == 5.58
    ns, _ = run("one_way", TREND, {"compare": "trend"})
    assert float(ns["trend"].pvalue) == pytest.approx(9.0236e-08, rel=1e-4) and ns["nonlinear"].iloc[1]["Pr(>F)"] == pytest.approx(0.98585, rel=1e-4)
    opt = {"compare": "pairs", "pairs": [["trt1", "trt2"], ["ctrl", "trt2"]]}
    ns, _ = run("one_way", PLANT, opt)
    assert list(ns["comparisons"]["adjusted P"]) == [pytest.approx(r[-1]) for r in mc_rows(column.one_way(PLANT, opt))]
    small = {"type": "column", "groups": ["a", "b", "c"], "nrep": 1, "values": [[[1.1], [2.9], [6.0]], [[2.4], [4.1], [5.5]], [[3.3], [5.2], [7.1]], [[4.0], [3.9], [4.4]]]}
    ns, _ = run("one_way", small, {"test": "kruskal"})
    assert ns["p_exact"] == pytest.approx(0.007619047619047619)
    ns, _ = run("one_way", small, {"test": "kruskal", "p_method": "asymptotic"})
    assert "p_exact" not in ns
    three = {**RM1, "values": RM1["values"][:3]}
    ns, _ = run("rm_one_way", three, {"test": "friedman"})
    assert ns["p_exact"] == pytest.approx(repeated.rm_one_way(three, {"test": "friedman"})["sections"][0]["rows"][0][1])


@needs_r
def test_tukey_code_after_two_way_repeated_measures():
    opt = {"design": "rows_within", "compare": "within_cols", "method": "tukey"}
    ns, _ = run("rm_two_way", MIXED_BALANCED, opt)
    app = mc_rows(repeated.rm_two_way(MIXED_BALANCED, opt))
    assert list(ns["comparisons"]["p.value"]) == [pytest.approx(r[-1], rel=1e-6) for r in app]


@needs_r
def test_code_for_model_based_two_way_comparisons_and_f_test():
    for table, opt in [(MIXED_BALANCED, {"design": "rows_within", "compare": "within_cols", "method": "sidak", "error": "model"}),
                       (MIXED_BALANCED, {"design": "rows_within", "compare": "within_rows", "method": "holm-sidak", "error": "model", "family_scope": "all"}),
                       (BOTH, {"design": "both_within", "compare": "within_rows", "method": "tukey"}),
                       (MIXED_BALANCED, {"design": "rows_within", "compare": "within_cols", "method": "sidak", "versus": "control", "control": "t3"})]:
        ns, _ = run("rm_two_way", table, opt)
        app = mc_rows(repeated.rm_two_way(table, opt))
        got = ns["comparisons"]
        p = got["adjusted P"] if "adjusted P" in got else got["p.value"]
        assert list(p) == [pytest.approx(r[-1], rel=1e-6) for r in app], opt
    opt = {"compare": "within_cols", "method": "sidak", "versus": "control", "control": "2"}
    ns, _ = run("two_way_anova", TOOTH, opt)
    assert list(ns["comparisons"]["adjusted P"]) == [pytest.approx(r[-1], rel=1e-8) for r in mc_rows(grouped.two_way_anova(TOOTH, opt))]
    ns, _ = run("two_group", PLANT, {"test": "unpaired_t", "a": "ctrl", "b": "trt1"})
    assert ns["f_test"]["p"] == pytest.approx(0.3718962712)


def test_survival_median_flat_at_one_half_in_notebook():
    """Prism: a curve horizontal at exactly 50% gives the average of the first and last times at 50%; the notebook agrees."""
    t = {"type": "survival", "groups": ["g"], "nrep": 1, "rowLabels": [2, 4, 6, 8], "values": [[[1]], [[1]], [[1]], [[1]]]}
    _, text = run("survival", t, {})
    assert "median survival = 5.0" in text


def test_the_notebook_lists_python_and_r_versions():
    import contextlib
    import io
    import platform

    from statbench import notebook, rbridge

    def project(opt):
        return {"name": "p", "tables": [dict(RM1, id="t")], "analyses": [{"id": "a", "name": "a", "kind": "rm_one_way", "tableId": "t", "options": opt}], "graphs": []}

    plain = notebook.build(project({"sphericity": "assumed"}), "test")["cells"]
    assert f"| Python | {platform.python_version()} |" in plain[0]["source"] and "| R |" not in plain[0]["source"]
    assert not any("Rscript" in c["source"] for c in plain)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(plain[1]["source"], {})
    assert f"Python {platform.python_version()}" in out.getvalue()

    if not rbridge.capabilities()["emmeans"]:
        pytest.skip("needs R with emmeans")
    with_r = notebook.build(project({"sphericity": "assumed", "compare": "all", "method": "tukey"}), "test")["cells"]
    caps = rbridge.capabilities()
    head = with_r[0]["source"]
    assert f"| R | {caps['version'].removeprefix('R version ')} |" in head and f"| R: emmeans | {caps['packages']['emmeans']} |" in head
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(with_r[2]["source"], {})  # the cell that prints the versions of R and its packages when the notebook runs
    assert caps["version"] in out.getvalue() and f"emmeans {caps['packages']['emmeans']}" in out.getvalue()
