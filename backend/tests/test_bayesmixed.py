"""Bayesian mixed-effects model (bayesmixed.py): Bambi does the sampling; these tests check what the app does around it
(the data given to the model, the order of the columns, the summaries, the warnings, the notebook code).
Skipped when the optional Bayesian libraries are not installed."""
import numpy as np
import pytest

pytest.importorskip("bambi")
pytest.importorskip("nutpie")

from statbench import bayesmixed as B, lang, nbcode, nested, server  # noqa: E402
from statbench.tables import TableError  # noqa: E402

FAST = {"draws": 500, "sensitivity": False}


def _nested(names=("Control", "Drug"), mice=4, cells=8, seed=11, shift=2.0):
    rng = np.random.default_rng(seed)
    cols = [[[round(float(10 + shift * j + b + rng.normal(0, 1)), 3) for _ in range(cells)] for b in rng.normal(0, 1.0, mice)] for j in range(len(names))]
    return {"type": "nested", "groups": list(names), "nrep": mice, "values": [[[cols[j][m][r] for m in range(mice)] for j in range(len(names))] for r in range(cells)]}


def _rm(names=("pre", "mid", "post"), n=8, seed=5):
    rng = np.random.default_rng(seed)
    return {"type": "column", "groups": list(names), "values": [[[round(float(5 + j + s + rng.normal()), 2)] for j in range(len(names))] for s in range(n)]}


def _nums(rows):
    """Rows of numbers; a posterior probability shown as "< 0.0001" / "> 0.9999" (no or every draw) is 0 / 1."""
    return [[(0.0 if v.startswith("<") else 1.0) if isinstance(v, str) else v for v in r] for r in rows]


def _sec(res, i):
    return res["sections"][i]["rows"]


def test_nested_two_columns_agrees_with_the_data_and_reml():
    lang.set("ja")
    t = _nested()
    res = server.ANALYSES["bayes_nested"](t, FAST)
    d = nested.nested_long(t)
    raw = d.groupby("trt")["y"].mean()
    means = {r[0]: r[1:] for r in _sec(res, 1)}
    for g in ("Control", "Drug"):  # balanced data and weak priors: the posterior median is close to the column mean
        assert means[g][0] == pytest.approx(raw[g], abs=0.15) and means[g][1] < raw[g] < means[g][2]
    label, med, lo, hi, p_pos, p_neg = _sec(res, 0)[0]
    assert label == "Drug − Control" and med == pytest.approx(raw["Drug"] - raw["Control"], abs=0.15) and lo < med < hi
    assert p_pos + p_neg == pytest.approx(1) and p_pos > 0.9
    freq = nested.nested(t, {})  # the REML interval (4 + 4 subjects): the posterior interval is of the same order
    f_lo, f_hi = map(float, freq["sections"][1]["rows"][3][1].split(" 〜 "))
    assert 0.6 < (hi - lo) / (f_hi - f_lo) < 1.8
    assert _sec(res, 0)[0][1:] == _sec(server.ANALYSES["bayes_nested"](t, FAST), 0)[0][1:]  # the same seed, the same draws
    assert _sec(server.ANALYSES["bayes_nested"](t, {**FAST, "swap": True}), 0)[0][1] == pytest.approx(-med)
    assert _sec(server.ANALYSES["bayes_nested"](t, {**FAST, "seed": 2}), 0)[0][1] != med


def test_columns_keep_their_order_whatever_their_names():
    """Bambi sorts the levels of a factor by name; the first column must stay the reference."""
    lang.set("ja")
    t = _rm()
    raw = [np.mean([r[j][0] for r in t["values"]]) for j in range(3)]
    res = B.bayes_rm(t, {**FAST, "compare": "all"})
    assert [r[0] for r in _sec(res, 1)] == ["pre", "mid", "post"]
    assert [r[1] for r in _sec(res, 1)] == pytest.approx(raw, abs=0.15)
    assert [r[0] for r in _sec(res, 0)] == ["mid − pre", "post − pre", "post − mid"]
    assert _sec(res, 0)[2][1] == pytest.approx(raw[2] - raw[1], abs=0.15)
    ctrl = B.bayes_rm(t, {**FAST, "control": "mid"})
    assert [r[0] for r in _sec(ctrl, 0)] == ["pre − mid", "post − mid"]
    assert _sec(ctrl, 0)[0][1] == pytest.approx(raw[0] - raw[1], abs=0.15)


def test_repeated_measures_uses_subjects_with_missing_values():
    lang.set("en")
    try:
        t = _rm()
        t["values"][2][1] = [None]
        res = B.bayes_rm(t, FAST)
        data = dict(res["sections"][-1]["rows"])
        assert data["Number of subjects (rows)"] == 8 and data["Total number of values"] == 23 and data["Number of missing values"] == 1
        assert res["sections"][0]["columns"][2:4] == ["95% ETI, lower", "95% ETI, upper"]
    finally:
        lang.set("ja")


def test_sensitivity_table_diagnostics_and_interval_kinds():
    lang.set("ja")
    t = _nested()
    res = B.bayes_nested(t, {"draws": 500})
    by = {s["title"]: s for s in res["sections"]}
    sens = by["感度分析: 副列の間の SD の事前分布"]["rows"]
    assert len(sens) == 3 and [r[0].split(":")[0] for r in sens] == ["既定", "幅 × 0.5", "幅 × 2"]
    assert sens[0][2:7] == _sec(res, 0)[0][1:6]
    scale = [float(r[0].split("= ")[1].rstrip(")")) for r in sens]
    assert scale[1] == pytest.approx(scale[0] / 2, rel=1e-3) and scale[2] == pytest.approx(scale[0] * 2, rel=1e-3)
    assert sens[1][4] - sens[1][3] < sens[2][4] - sens[2][3]  # a wider prior of the SD among subjects, a wider interval
    assert [r[0] for r in by["事前分布"]["rows"]] == ["切片(Control の平均)", "Control との平均の差", "副列の間の SD", "残差の SD"]
    assert by["事前分布"]["rows"][2][1].startswith("HalfNormal(") and by["事前分布"]["rows"][3][1].startswith("HalfStudentT(")
    diag = dict(by["収束の診断"]["rows"])
    assert isinstance(diag["発散した遷移の数"], int) and float(diag["R-hat の最大"]) < 1.05
    assert len(by["パラメータごとの診断"]["rows"]) == 4
    hdi = B.bayes_nested(t, {**FAST, "interval": "hdi", "conf": 90})
    assert hdi["sections"][0]["columns"][2] == "90% HDI 下限"
    eti = B.bayes_nested(t, {**FAST, "conf": 90})
    assert _sec(hdi, 0)[0][1] == _sec(eti, 0)[0][1] and _sec(hdi, 0)[0][2:4] != _sec(eti, 0)[0][2:4]
    assert (_sec(hdi, 0)[0][3] - _sec(hdi, 0)[0][2]) <= (_sec(eti, 0)[0][3] - _sec(eti, 0)[0][2]) + 1e-9  # the HDI is the shortest interval


def test_warning_when_the_criteria_are_not_met():
    lang.set("ja")
    res = B.bayes_nested(_nested(mice=2, cells=3, seed=1), {"draws": 500, "target_accept": 0.6, "sensitivity": False})
    diag = dict(res["sections"][3]["rows"])
    met = diag["基準(発散 0、R-hat < 1.01、ESS > 400)を満たす?"]
    assert (met == "いいえ") == res["notes"][0].startswith("⚠")


def test_refusals():
    lang.set("ja")
    with pytest.raises(TableError):
        B.bayes_nested({"type": "nested", "groups": ["A", "B"], "nrep": 1, "values": [[[1], [2]], [[2], [3]]]}, FAST)  # one subject per column
    with pytest.raises(TableError):
        B.bayes_nested(_nested(), {"draws": 10})
    with pytest.raises(TableError):
        B.bayes_nested(_nested(), {"target_accept": 1.5})
    with pytest.raises(TableError):
        B.bayes_rm({"type": "column", "groups": ["A", "B"], "values": [[[1.0], [2.0]]]}, FAST)


@pytest.mark.parametrize("kind,table,opt", [("bayes_nested", _nested(("B", "A", "C"), mice=3, cells=5), {"draws": 500, "compare": "all"}),
                                             ("bayes_rm", _rm(), {**FAST, "interval": "hdi", "control": "mid"})])
def test_notebook_code_gives_the_numbers_of_the_app(kind, table, opt):
    lang.set("en")
    try:
        if kind == "bayes_rm":
            table = {**table, "values": [list(r) for r in table["values"]]}
            table["values"][1][2] = [None]
        src = nbcode.GENERATORS[kind]("t1", table, opt)
        assert "statbench" not in src
        ns = {"display": lambda *a: None}
        exec(nbcode.PRELUDE, ns)
        exec(nbcode.data_cell("t1", table), ns)
        exec(src, ns)
        res = server.ANALYSES[kind](table, opt)
        assert np.allclose(ns["result"].iloc[:, 2:7].to_numpy(float), _nums(r[1:6] for r in res["sections"][0]["rows"]), rtol=1e-9)
        assert np.allclose(ns["means"].iloc[:, 1:].to_numpy(float), [r[1:] for r in res["sections"][1]["rows"]], rtol=1e-9)
        if opt.get("sensitivity", True):
            sens = next(s for s in res["sections"] if s["title"].startswith("Sensitivity"))["rows"]
            got = ns["sensitivity"]
            assert [r[1] for r in sens[::3]] == ["A − B", "C − B", "C − A"]  # the first column (B) is the reference
            for i, name in enumerate(["A - B", "C - B", "C - A"]):  # the app lists the three priors under each comparison
                assert np.allclose(got[got["comparison"] == name].iloc[:, 2:7].to_numpy(float), _nums(r[2:7] for r in sens[3 * i:3 * i + 3]), rtol=1e-9)
    finally:
        lang.set("ja")


def test_a_probability_of_no_or_every_draw_is_shown_as_a_bound():
    assert B._prob(np.zeros(10000, bool)) == "< 0.0001" and B._prob(np.ones(10000, bool)) == "> 0.9999" and B._prob(np.arange(8) < 2) == 0.25
