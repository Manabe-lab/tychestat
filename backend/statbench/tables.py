"""Table payload -> tidy (long) DataFrame.

A table as sent by the UI:
    type      : "column" | "xy" | "grouped"
    groups    : list of group names (data set columns)
    nrep      : sub-columns (replicates) per group; always 1 for column tables
    rowLabels : xy -> X values, grouped -> row names, column -> unused
    values    : values[row][group][rep], None for an empty cell

The long form (one row per measured value) is the single representation every
analysis and plot works from, and it is also what the CSV export writes.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .lang import tr


class TableError(ValueError):
    """Problem with the data that the user can fix (shown as-is in the UI)."""


def _num(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if math.isfinite(v) else None
    s = str(v).strip().replace(",", "")
    if not s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return f if math.isfinite(f) else None


# ------------------------------------------------------------------ data entry formats
# Y "error values calculated elsewhere": subcolumns hold a mean and its error instead of replicates.
Y_SUMMARY = {
    "mean_sd_n": ["Mean", "SD", "N"], "mean_sem_n": ["Mean", "SEM", "N"], "mean_cv_n": ["Mean", "%CV", "N"],
    "mean_sd": ["Mean", "SD"], "mean_sem": ["Mean", "SEM"], "mean_cv": ["Mean", "%CV"],
    "mean_pm": ["Mean", "+/- Error"], "mean_ul": ["Mean", "Upper", "Lower"],
}
X_UNITS = {"days": 1.0, "hours": 1 / 24, "minutes": 1 / 1440, "seconds": 1 / 86400, "weeks": 7.0, "years": 365.25}


def is_summary(table: dict) -> bool:
    return table.get("type") in ("xy", "grouped") and table.get("yFormat") in Y_SUMMARY


def _elapsed_minutes(s: str):
    """'hh:mm:ss', 'hh:mm' or a plain number of minutes -> minutes."""
    s = str(s).strip()
    if not s:
        return None
    if ":" not in s:
        return _num(s)
    parts = s.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        h, m, sec = nums
    elif len(nums) == 2:
        h, m, sec = nums[0], nums[1], 0.0
    else:
        return None
    sign = -1 if str(parts[0]).strip().startswith("-") else 1
    return sign * (abs(h) * 60 + m + sec / 60)


def x_values(table: dict) -> list:
    """The X of each row as a number (dates and elapsed times converted to elapsed time)."""
    labels = list(table.get("rowLabels") or [])
    fmt = table.get("xFormat", "numbers")
    if fmt == "dates":
        d = pd.to_datetime(pd.Series([str(x).strip() for x in labels], dtype=object), errors="coerce", format="mixed")
        origin = pd.to_datetime(table.get("xOrigin"), errors="coerce") if table.get("xOrigin") else (d.dropna().iloc[0] if d.notna().any() else None)
        unit = X_UNITS.get(table.get("xUnit", "days"), 1.0)
        return [None if pd.isna(v) or origin is None else (v - origin) / pd.Timedelta(days=1) / unit for v in d]
    if fmt == "elapsed":
        unit = {"minutes": 1.0, "hours": 60.0, "seconds": 1 / 60, "days": 1440.0}.get(table.get("xUnit", "minutes"), 1.0)
        return [None if (m := _elapsed_minutes(x)) is None else m / unit for x in labels]
    return [_num(x) for x in labels]


def summary_cells(table: dict) -> pd.DataFrame:
    """For tables entered as mean and error: one line per cell with mean, sd, n (when known) and the
    ends of the error bar as entered (row, row_label, x, group, group_idx, mean, sd, sem, n, lo, hi)."""
    fmt = table.get("yFormat")
    groups = [str(g) for g in table.get("groups", [])]
    labels = table.get("rowLabels") or []
    xs = x_values(table) if table.get("type") == "xy" else [None] * len(table.get("values", []))
    recs = []
    for i, row in enumerate(table.get("values", [])):
        if table.get("type") == "xy" and (i >= len(xs) or xs[i] is None):
            continue
        for j, cell in enumerate(row[: len(groups)]):
            c = [_num(v) for v in (cell or [])] + [None, None, None]
            m = c[0]
            if m is None:
                continue
            sd = sem = n = None
            lo = hi = m
            if fmt in ("mean_sd_n", "mean_sem_n", "mean_cv_n"):
                n = c[2]
            if fmt in ("mean_sd_n", "mean_sd") and c[1] is not None:
                sd = c[1]
            elif fmt in ("mean_cv_n", "mean_cv") and c[1] is not None:
                sd = abs(c[1] * m / 100)  # %CV = 100 SD / mean
            elif fmt in ("mean_sem_n", "mean_sem") and c[1] is not None:
                sem = c[1]
                if n:
                    sd = sem * math.sqrt(n)
            if sd is not None and n and sem is None:
                sem = sd / math.sqrt(n)
            if fmt == "mean_pm" and c[1] is not None:
                lo, hi = m - c[1], m + c[1]
            elif fmt == "mean_ul":
                hi = c[1] if c[1] is not None else m
                lo = c[2] if c[2] is not None else m
            elif fmt in ("mean_sem_n", "mean_sem") and sem is not None:
                lo, hi = m - sem, m + sem
            elif sd is not None:
                lo, hi = m - sd, m + sd
            label = labels[i] if i < len(labels) else ""
            recs.append({"row": i, "row_label": str(label or ""), "x": xs[i], "group": groups[j], "group_idx": j, "mean": m, "sd": sd, "sem": sem,
                         "n": n, "lo": lo, "hi": hi})
    return pd.DataFrame(recs, columns=["row", "row_label", "x", "group", "group_idx", "mean", "sd", "sem", "n", "lo", "hi"])


def to_long(table: dict) -> pd.DataFrame:
    """One line per value. For tables entered as mean and error the value is the mean of each cell."""
    ttype = table.get("type", "column")
    groups = [str(g) for g in table.get("groups", [])]
    if len(set(groups)) != len(groups):
        raise TableError(tr("列のタイトルが重複しています。別の名前にしてください。", "Two columns have the same title. Give them different names."))
    if is_summary(table):
        sc = summary_cells(table)
        out = sc[["row", "row_label", "x", "group", "group_idx"]].copy()
        out["rep"] = 0
        out["value"] = sc["mean"].astype(float)
        return out[["row", "row_label", "x", "group", "group_idx", "rep", "value"]]
    labels = table.get("rowLabels") or []
    xs = x_values(table) if ttype == "xy" else None
    recs = []
    for i, row in enumerate(table.get("values", [])):
        label = labels[i] if i < len(labels) else None
        x = (xs[i] if i < len(xs) else None) if ttype == "xy" else None
        if ttype == "xy" and x is None:
            continue
        for j, cell in enumerate(row[: len(groups)]):
            for k, v in enumerate(cell or []):
                f = _num(v)
                if f is None:
                    continue
                recs.append(
                    {
                        "row": i,
                        "row_label": "" if label is None else str(label),
                        "x": x,
                        "group": groups[j],
                        "group_idx": j,
                        "rep": k,
                        "value": f,
                    }
                )
    df = pd.DataFrame(
        recs, columns=["row", "row_label", "x", "group", "group_idx", "rep", "value"]
    )
    return df


def group_arrays(table: dict) -> dict[str, np.ndarray]:
    """Values per group in table order (groups without data are dropped)."""
    df = to_long(table)
    out = {}
    for g in [str(g) for g in table.get("groups", [])]:
        v = df.loc[df["group"] == g, "value"].to_numpy(dtype=float)
        if len(v):
            out[g] = v
    return out


def select(table: dict, datasets: list[int]) -> dict:
    """The table with only these data sets (column indices), as an analysis of a subset sees it."""
    keep = [i for i in datasets if 0 <= i < len(table.get("groups", []))]
    return {**table, "groups": [table["groups"][i] for i in keep],
            "values": [[row[i] if i < len(row) else [] for i in keep] for row in table.get("values", [])]}


def long_csv(table: dict) -> str:
    """Tidy CSV for other tools (R / metis): one measured value per line."""
    df = to_long(table)
    ttype = table.get("type", "column")
    if ttype == "column":
        out = df[["group", "row", "value"]].rename(columns={"row": "row_index"})
        out["row_index"] += 1
    elif ttype == "xy":
        out = df[["x", "group", "rep", "value"]].copy()
        out["rep"] += 1
    else:
        out = df[["row_label", "group", "rep", "value"]].rename(
            columns={"row_label": "row"}
        )
        out["rep"] += 1
    return out.to_csv(index=False)
