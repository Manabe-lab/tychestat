"""Data tables computed from another table ("Transform, Normalize ..."):
Transform, Transform concentrations (X), Normalize, Prune rows, Remove baseline and column math,
Transpose X and Y. Each function takes a table payload and returns a new one (same layout as the
tables the browser holds: values[row][data set][subcolumn] as text). Each result is shown as a
new table that can be graphed and analyzed, and that updates when the data change.

No statistics here: elementwise arithmetic with numpy (and scipy.stats.norm.ppf / rankdata / zscore).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from .lang import tr
from .tables import TableError, _num, is_summary


def _cells(table: dict) -> tuple[np.ndarray, list[str], list, int]:
    """(values as float array [row, set, rep] with NaN for blanks, group names, row labels, nrep)."""
    groups = [str(g) for g in table.get("groups", [])]
    nrep = int(table.get("nrep", 1) or 1)
    vals = table.get("values", [])
    a = np.full((len(vals), len(groups), nrep), np.nan)
    for i, row in enumerate(vals):
        for j in range(len(groups)):
            cell = row[j] if j < len(row) else []
            for k in range(nrep):
                raw = cell[k] if k < len(cell) else None
                if isinstance(raw, str) and raw.strip().endswith("*"):
                    continue  # excluded values stay out of the computed table
                v = _num(raw)
                if v is not None:
                    a[i, j, k] = v
    labels = list(table.get("rowLabels") or [])
    labels += [""] * (len(vals) - len(labels))
    return a, groups, labels[: len(vals)], nrep


def _out(table: dict, a: np.ndarray, groups=None, labels=None, kind=None, nrep=None, x_title=None) -> dict:
    def txt(v):
        if not np.isfinite(v):
            return ""
        return repr(float(f"{v:.15g}"))  # 15 significant digits: drops binary noise (0.30000000000000004), keeps small values
    labels = table.get("rowLabels", []) if labels is None else labels
    return {"type": kind or table.get("type", "column"), "groups": list(groups if groups is not None else table.get("groups", [])),
            "nrep": int(nrep or a.shape[2]), "rowLabels": [str(x) for x in labels], "xTitle": table.get("xTitle", "") if x_title is None else x_title,
            "values": [[[txt(v) for v in a[i, j]] for j in range(a.shape[1])] for i in range(a.shape[0])]}


def _k(opt: dict, key: str = "k", default: float = 1.0) -> float:
    v = _num(opt.get(key, default))
    if v is None:
        raise TableError(tr("K には数を入れてください。", "Enter a number for K."))
    return v


# ------------------------------------------------------------------------------ Transform
Y_FUNCS = {
    "none": lambda y, x, k: y, "k_times": lambda y, x, k: k * y, "plus_k": lambda y, x, k: y + k, "minus_k": lambda y, x, k: y - k, "div_k": lambda y, x, k: y / k,
    "square": lambda y, x, k: y ** 2, "pow_k": lambda y, x, k: np.power(y, k), "log10": lambda y, x, k: np.log10(y), "neglog10": lambda y, x, k: -np.log10(y),
    "ln": lambda y, x, k: np.log(y), "log2": lambda y, x, k: np.log2(y), "pow10": lambda y, x, k: 10.0 ** y, "exp": lambda y, x, k: np.exp(y), "pow2": lambda y, x, k: 2.0 ** y,
    "recip": lambda y, x, k: 1 / y, "sqrt": lambda y, x, k: np.sqrt(y), "logit": lambda y, x, k: np.log(y / (1 - y)),
    "probit": lambda y, x, k: stats.norm.ppf(y) + 5, "probit0": lambda y, x, k: stats.norm.ppf(y),
    "sin": lambda y, x, k: np.sin(y), "cos": lambda y, x, k: np.cos(y), "tan": lambda y, x, k: np.tan(y), "arcsin": lambda y, x, k: np.arcsin(y), "abs": lambda y, x, k: np.abs(y),
    "x_div_y": lambda y, x, k: x / y, "y_div_x": lambda y, x, k: y / x, "y_minus_x": lambda y, x, k: y - x, "y_plus_x": lambda y, x, k: y + x, "y_times_x": lambda y, x, k: y * x,
    "x_minus_y": lambda y, x, k: x - y, "k_minus_y": lambda y, x, k: k - y, "k_div_y": lambda y, x, k: k / y, "round": lambda y, x, k: np.round(y, int(k)),
}
X_FUNCS = {
    "none": lambda x, k: x, "k_times": lambda x, k: k * x, "plus_k": lambda x, k: x + k, "minus_k": lambda x, k: x - k, "div_k": lambda x, k: x / k, "square": lambda x, k: x ** 2,
    "pow_k": lambda x, k: np.power(x, k), "log10": lambda x, k: np.log10(x), "ln": lambda x, k: np.log(x), "log2": lambda x, k: np.log2(x), "pow10": lambda x, k: 10.0 ** x,
    "exp": lambda x, k: np.exp(x), "recip": lambda x, k: 1 / x, "sqrt": lambda x, k: np.sqrt(x), "abs": lambda x, k: np.abs(x),
}


def transform(table: dict, opt: dict) -> dict:
    a, groups, labels, nrep = _cells(table)
    k = _k(opt)
    yf, xf = opt.get("y_func", "none"), opt.get("x_func", "none")
    if (yf not in Y_FUNCS and yf not in ("rank", "zscore")) or xf not in X_FUNCS:
        raise TableError(tr("未対応の変換です。", "Unknown transform."))
    xy = table.get("type") == "xy"
    xv = np.array([_num(x) if _num(x) is not None else np.nan for x in labels], float) if xy else np.full(len(labels), np.nan)
    if yf in ("x_div_y", "y_div_x", "y_minus_x", "y_plus_x", "y_times_x", "x_minus_y") and not xy:
        raise TableError(tr("X を使う変換は XY 表だけで使えます。", "Transforms using X are only for XY tables."))
    with np.errstate(all="ignore"):
        if yf == "rank":  # smallest = 1, within each data set (ties share the mean rank)
            out = a.copy()
            for j in range(a.shape[1]):
                v = a[:, j, :]
                ok = np.isfinite(v)
                r = np.full(v.shape, np.nan)
                r[ok] = stats.rankdata(v[ok])
                out[:, j, :] = r
        elif yf == "zscore":  # (Y - mean) / SD within each data set
            out = a.copy()
            for j in range(a.shape[1]):
                v = a[:, j, :]
                ok = np.isfinite(v)
                out[:, j, :][ok] = stats.zscore(v[ok], ddof=1)
        else:
            out = Y_FUNCS[yf](a, xv[:, None, None], k) if yf in Y_FUNCS else a
        out = np.where(np.isfinite(out), out, np.nan)
        new_labels = labels
        if xy and xf != "none":
            kx = _k(opt, "kx", 1.0)
            nx = X_FUNCS[xf](xv, kx)
            new_labels = [("" if not np.isfinite(v) else repr(float(round(v, 12)))) for v in nx]
    return _out(table, out, labels=new_labels)


def transform_x(table: dict, opt: dict) -> dict:
    """The "Transform concentrations (X)": replace X = 0, change units, then take logarithms."""
    if table.get("type") != "xy":
        raise TableError(tr("XY 表だけで使えます。", "Only for XY tables."))
    a, groups, labels, nrep = _cells(table)
    x = np.array([_num(v) if _num(v) is not None else np.nan for v in labels], float)
    with np.errstate(all="ignore"):
        if opt.get("replace_zero", True):
            x = np.where(x == 0, float(_num(opt.get("zero_value", 1e-10)) or 1e-10), x)
        if opt.get("units", "none") == "multiply":
            x = x * _k(opt, "factor", 1000)
        elif opt.get("units") == "divide":
            x = x / _k(opt, "factor", 1000)
        log = opt.get("log", "log10")
        if log == "log10":
            x = np.log10(x)
        elif log == "ln":
            x = np.log(x)
    return _out(table, a, labels=[("" if not np.isfinite(v) else repr(float(round(v, 12)))) for v in x])


# ------------------------------------------------------------------------------ Normalize
def normalize(table: dict, opt: dict) -> dict:
    a, groups, labels, nrep = _cells(table)
    each_sub = opt.get("subcolumns", "average") == "each"
    with np.errstate(all="ignore"):
        data = a if each_sub else np.nanmean(a, axis=2, keepdims=True)
        out = np.full(data.shape, np.nan)
        for j in range(data.shape[1]):
            for k in range(data.shape[2]):
                y = data[:, j, k]
                ok = np.where(np.isfinite(y))[0]
                if not len(ok):
                    continue
                z = {"smallest": np.nanmin(y), "first": y[ok[0]] if y[ok[0]] <= y[ok[-1]] else y[ok[-1]], "value": _k(opt, "zero", 0)}[opt.get("zero_is", "smallest")]
                hund = {"largest": np.nanmax(y), "last": y[ok[-1]] if y[ok[-1]] >= y[ok[0]] else y[ok[0]], "value": _k(opt, "hundred", 100), "sum": np.nansum(y)}[opt.get("hundred_is", "largest")]
                if hund == z:
                    raise TableError(tr(f"{groups[j]}: 0% と 100% が同じ値になります。", f"{groups[j]}: 0% and 100% are the same value."))
                out[:, j, k] = (y - z) / (hund - z)
        if opt.get("display", "percent") == "percent":
            out = out * 100
    return _out(table, out, nrep=out.shape[2])


# ------------------------------------------------------------------------------ Prune rows
def prune(table: dict, opt: dict) -> dict:
    a, groups, labels, nrep = _cells(table)
    if opt.get("how", "range") == "range":
        if table.get("type") != "xy":
            raise TableError(tr("X の範囲での除外は XY 表だけで使えます。", "Excluding by X range is only for XY tables."))
        lo, hi = _num(opt.get("from")), _num(opt.get("to"))
        x = np.array([_num(v) if _num(v) is not None else np.nan for v in labels], float)
        keep = np.isfinite(x) & (x >= (lo if lo is not None else -np.inf)) & (x <= (hi if hi is not None else np.inf))
        return _out(table, a[keep], labels=[l for l, k in zip(labels, keep) if k])
    k = int(_k(opt, "every", 2))
    if k < 2:
        raise TableError(tr("K は 2 以上にしてください。", "K must be 2 or more."))
    if table.get("type") == "xy":
        x = np.array([_num(v) if _num(v) is not None else np.nan for v in labels], float)
        order = np.argsort(np.where(np.isfinite(x), x, np.inf), kind="stable")
        x, a = x[order], a[order]
        n = int(np.isfinite(x).sum())
        x, a = x[:n], a[:n]
    else:
        x = None
        n = a.shape[0]
    blocks = [slice(i, min(i + k, n)) for i in range(0, n, k)]
    with np.errstate(all="ignore"):
        out = np.stack([np.nanmean(a[b], axis=0) for b in blocks]) if blocks else a[:0]
        new_labels = [repr(float(np.mean(x[b]))) for b in blocks] if x is not None else [labels[b.start] for b in blocks]
    return _out(table, out, labels=new_labels)


# ------------------------------------------------------------------------------ Remove baseline and column math
def baseline(table: dict, opt: dict) -> dict:
    a, groups, labels, nrep = _cells(table)
    calc = opt.get("calc", "diff")
    with np.errstate(all="ignore"):
        if opt.get("where", "column") == "column":
            b = opt.get("base_column")
            if b not in groups:
                raise TableError(tr("ベースラインの列を選んでください。", "Choose the baseline column."))
            jb = groups.index(b)
            base = a[:, jb:jb + 1, :]
            if opt.get("average_base"):
                base = np.nanmean(base, axis=2, keepdims=True)
            keep = [j for j in range(len(groups)) if j != jb]
            v = a[:, keep, :]
            new_groups = [f"{groups[j]} - {b}" if calc == "diff" else f"{groups[j]} / {b}" if calc == "ratio" else groups[j] for j in keep]
        else:
            n = int(_k(opt, "n_rows", 1))
            rows = {"first": a[:n], "last": a[-n:]}.get(opt.get("base_rows", "first"))
            if rows is None or not len(rows):
                raise TableError(tr("ベースラインの行がありません。", "There are no baseline rows."))
            base = np.nanmean(rows, axis=0, keepdims=True)
            v, new_groups = a, groups
        out = {"diff": lambda v, b: v - b, "sum": lambda v, b: v + b, "product": lambda v, b: v * b, "ratio": lambda v, b: v / b,
               "percent": lambda v, b: 100 * v / b, "fracdiff": lambda v, b: (v - b) / b, "pctdiff": lambda v, b: 100 * (v - b) / b}[calc](v, base)
    return _out(table, np.where(np.isfinite(out), out, np.nan), groups=new_groups)


# ------------------------------------------------------------------------------ Transpose
def transpose(table: dict, opt: dict) -> dict:
    a, groups, labels, nrep = _cells(table)
    with np.errstate(all="ignore"):
        m = np.nanmean(a, axis=2)  # one value per cell (the mean of the replicates)
    if m.shape[0] > 256:
        raise TableError(tr("行が 256 を超える表は入れ替えられません。", "Tables with more than 256 rows cannot be transposed."))
    xy = table.get("type") == "xy"
    row_names = [str(l).strip() or tr(f"行 {i + 1}", f"Row {i + 1}") for i, l in enumerate(labels)]
    names = {"titles": row_names, "numbers": [str(i + 1) for i in range(len(labels))]}.get(opt.get("set_titles", "titles"), row_names)
    if len(set(names)) != len(names):
        names = [f"{n} ({i + 1})" for i, n in enumerate(names)]
    out = m.T[:, :, None]
    kind = opt.get("kind", "grouped")
    if kind == "xy":
        new_labels = [str(i + 1) for i in range(len(groups))] if opt.get("x_values", "numbers") == "numbers" else groups
        return _out(table, out, groups=names, labels=new_labels, kind="xy", nrep=1, x_title="")
    return {**_out(table, out, groups=names, labels=groups, kind="grouped", nrep=1, x_title=""), "showRowTitles": True}


# ------------------------------------------------------------------------------ Fraction of total
def fraction(table: dict, opt: dict) -> dict:
    """The "Fraction of total" as a computed table, so that it can be graphed and analyzed.

    Each value is divided by the total of its column, its row or the whole table. In tables
    with subcolumns, each subcolumn (a replicate, e.g. one mouse) is divided by its own total, so
    that every replicate's parts add up to 100%. Blank cells count as 0 in the totals and stay blank.
    """
    a, groups, labels, nrep = _cells(table)
    if np.any(a[np.isfinite(a)] < 0):
        raise TableError(tr("負の値があるため、合計に対する割合は計算できません。", "There are negative values, so fractions of the total cannot be computed."))
    by = opt.get("divide", "column")
    with np.errstate(all="ignore"):
        if by == "column":  # each subcolumn by its own total
            tot = np.nansum(a, axis=0, keepdims=True)
        elif by == "row":
            if nrep > 1:
                raise TableError(tr("副列のある表では「行の合計」は使えません(どの副列どうしが同じ個体か決まらないため)。列の合計を選んでください。",
                                    "Row totals are not available for tables with subcolumns (which subcolumns belong together is not defined). Choose column totals."))
            tot = np.nansum(a, axis=1, keepdims=True)
        elif by == "grand":
            tot = np.full((1, 1, 1), np.nansum(a))
        else:
            raise TableError(tr("割る合計の指定が正しくありません。", "Unknown choice of total."))
        tot = np.broadcast_to(tot, a.shape)
        out = np.where(tot > 0, a / np.where(tot > 0, tot, 1), np.nan)
        out = np.where(np.isfinite(a), out, np.nan)
    if opt.get("display", "fraction") == "percent":
        out = out * 100
    return _out(table, out)


DERIVE = {"transform": transform, "transform_x": transform_x, "normalize": normalize, "prune": prune, "baseline": baseline, "transpose": transpose,
          "fraction": fraction}


def derive(table: dict, kind: str, opt: dict) -> dict:
    fn = DERIVE.get(kind)
    if fn is None:
        raise TableError(tr(f"未対応の操作です: {kind}", f"Unknown operation: {kind}"))
    if is_summary(table):
        # the subcolumns are a mean, its error and N, not replicates: computing on them as values would be wrong
        raise TableError(tr("平均と誤差(SD・SEM・N など)で入力した表は、変換・正規化などの計算した表にできません。生のデータ(反復値)の表で行ってください。",
                            "Tables entered as mean and error (SD, SEM, N ...) cannot be transformed, normalized or otherwise recomputed. Use a table of the raw (replicate) values."))
    if table.get("type") not in ("xy", "column", "grouped"):
        raise TableError(tr("XY・列・グループの表で使えます。", "Available for XY, Column and Grouped tables."))
    out = fn(table, opt)
    if table.get("type") == "column" and out["type"] == "column":
        out["nrep"] = 1
    return out
