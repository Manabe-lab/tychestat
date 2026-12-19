"""Tables computed from another table (Transform, Normalize, Prune, Remove baseline, Transpose)."""
import math

import pytest

from statbench import derive as D


def xy(x, ys, nrep=1):
    names = list(ys)
    return {"type": "xy", "groups": names, "nrep": nrep, "rowLabels": [str(v) for v in x], "values": [[[str(v) for v in ys[g][i]] for g in names] for i in range(len(x))]}


T = xy([1, 2, 4, 8], {"A": [[1, 3], [10, 30], [100, 300], [0, ""]], "B": [[2, 2], [4, 6], [8, 8], [16, 16]]}, nrep=2)


def num(v):
    return float(v) if v != "" else None


def test_log_transform_blanks_what_cannot_be_computed():
    out = D.transform(T, {"y_func": "log10"})
    assert [num(v) for v in out["values"][1][0]] == [pytest.approx(1.0), pytest.approx(math.log10(30))]
    assert out["values"][3][0] == ["", ""]  # log(0) and a blank cell
    assert out["rowLabels"] == T["rowLabels"] and out["nrep"] == 2


def test_x_transform_and_y_using_x():
    out = D.transform(T, {"y_func": "y_div_x", "x_func": "log10"})
    assert float(out["rowLabels"][2]) == pytest.approx(math.log10(4))
    assert num(out["values"][2][1][0]) == pytest.approx(8 / 4)  # uses the original X


def test_probit_adds_5_by_default():
    t = {"type": "column", "groups": ["p"], "nrep": 1, "values": [[["0.5"]], [["0.975"]]]}
    assert num(D.transform(t, {"y_func": "probit"})["values"][0][0][0]) == pytest.approx(5.0)
    assert num(D.transform(t, {"y_func": "probit0"})["values"][1][0][0]) == pytest.approx(1.959964, 1e-5)


def test_rank_and_zscore_within_each_data_set():
    t = {"type": "column", "groups": ["a"], "nrep": 1, "values": [[["5"]], [["1"]], [["3"]]]}
    assert [num(r[0][0]) for r in D.transform(t, {"y_func": "rank"})["values"]] == [3, 1, 2]
    z = [num(r[0][0]) for r in D.transform(t, {"y_func": "zscore"})["values"]]
    assert z == [pytest.approx(1.0), pytest.approx(-1.0), pytest.approx(0.0)]


def test_transform_concentrations():
    t = xy([0, 1e-9, 1e-6], {"A": [[1], [2], [3]]})
    out = D.transform_x(t, {"replace_zero": True, "zero_value": 1e-10, "units": "none", "log": "log10"})
    assert [float(x) for x in out["rowLabels"]] == [pytest.approx(-10), pytest.approx(-9), pytest.approx(-6)]


def test_normalize_means_smallest_to_largest():
    out = D.normalize(T, {})
    a = [num(r[0][0]) for r in out["values"]]
    assert out["nrep"] == 1
    assert a == [pytest.approx(100 * (2 - 0) / 200), pytest.approx(100 * 20 / 200), pytest.approx(100.0), pytest.approx(0.0)]  # means 2, 20, 200, 0
    b = [num(r[1][0]) for r in out["values"]]
    assert b == [pytest.approx(0.0), pytest.approx(100 * 3 / 14), pytest.approx(100 * 6 / 14), pytest.approx(100.0)]
    frac = D.normalize(T, {"display": "fraction", "hundred_is": "sum", "zero_is": "value", "zero": 0})
    assert sum(num(r[1][0]) for r in frac["values"]) == pytest.approx(1.0)


def test_prune():
    out = D.prune(T, {"how": "range", "from": 2, "to": 4})
    assert out["rowLabels"] == ["2", "4"]
    avg = D.prune(T, {"how": "average", "every": 2})
    assert [float(x) for x in avg["rowLabels"]] == [1.5, 6.0]
    assert num(avg["values"][0][1][0]) == pytest.approx(3.0)


def test_baseline_column_and_rows():
    out = D.baseline(T, {"where": "column", "base_column": "B", "calc": "diff"})
    assert out["groups"] == ["A - B"] and num(out["values"][1][0][1]) == pytest.approx(30 - 6)
    pct = D.baseline(T, {"where": "rows", "base_rows": "first", "n_rows": 1, "calc": "percent"})
    assert num(pct["values"][1][1][0]) == pytest.approx(100 * 4 / 2)


def test_transpose():
    t = {"type": "grouped", "groups": ["WT", "KO"], "nrep": 2, "rowLabels": ["low", "high"], "values": [[["1", "3"], ["5", ""]], [["2", "2"], ["7", "9"]]]}
    out = D.transpose(t, {})
    assert out["type"] == "grouped" and out["groups"] == ["low", "high"] and out["rowLabels"] == ["WT", "KO"]
    assert num(out["values"][0][0][0]) == pytest.approx(2.0) and num(out["values"][1][1][0]) == pytest.approx(8.0)
    x = D.transpose(t, {"kind": "xy"})
    assert x["type"] == "xy" and x["rowLabels"] == ["1", "2"]


def test_refuses_other_tables():
    with pytest.raises(D.TableError):
        D.derive({"type": "survival", "groups": [], "values": []}, "transform", {})


def test_fraction_of_total_per_subcolumn():
    from statbench.derive import derive
    from statbench.tables import TableError
    t = {"type": "grouped", "groups": ["WT", "KO"], "nrep": 2, "rowLabels": ["CD4", "CD8", "B"],
         "values": [[["30", "20"], ["10", ""]], [["10", "20"], ["30", "5"]], [["60", "60"], ["60", "15"]]]}
    out = derive(t, "fraction", {"divide": "column", "display": "percent"})
    v = [[[float(x) if x else None for x in c] for c in r] for r in out["values"]]
    assert [v[i][0][0] for i in range(3)] == [30.0, 10.0, 60.0]  # WT mouse 1: total 100
    assert [v[i][0][1] for i in range(3)] == [20.0, 20.0, 60.0]
    assert v[0][1][1] is None and v[1][1][1] == 25.0  # blank stays blank, counts as 0 in the total
    with pytest.raises(TableError):
        derive(t, "fraction", {"divide": "row"})


def test_fraction_of_total_rows_of_a_column_table():
    from statbench.derive import derive
    from statbench.tables import TableError
    t = {"type": "column", "groups": ["CD4", "CD8", "B"], "nrep": 1, "values": [[["1"], ["1"], ["2"]], [["3"], ["1"], ["0"]]]}
    out = derive(t, "fraction", {"divide": "row"})
    assert [float(c[0]) for c in out["values"][0]] == [0.25, 0.25, 0.5]
    assert [float(c[0]) for c in out["values"][1]] == [0.75, 0.25, 0.0]
    g = derive(t, "fraction", {"divide": "grand", "display": "percent"})
    assert float(g["values"][1][0][0]) == 37.5
