"""Read an Excel / CSV file into plain grids of cells (one grid per sheet).

How a grid becomes a data table (which row is the header, how columns map to
groups and replicates) is decided in the UI, where the user sees a preview.
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import math

from .lang import tr
from .tables import TableError

MAX_ROWS, MAX_COLS = 5000, 300


def _cell(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return v if math.isfinite(v) else ""
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return v.isoformat()
    return str(v).strip()


def _trim(rows: list[list]) -> list[list]:
    """Drop empty edge rows / columns and make the grid rectangular."""
    rows = [[_cell(v) for v in r] for r in rows]
    while rows and all(v == "" for v in rows[-1]):
        rows.pop()
    while rows and all(v == "" for v in rows[0]):
        rows.pop(0)
    if not rows:
        return []
    width = max((max((i + 1 for i, v in enumerate(r) if v != ""), default=0) for r in rows), default=0)
    rows = [(r + [""] * width)[:width] for r in rows]
    first = min((next((i for i, v in enumerate(r) if v != ""), width) for r in rows), default=0)
    return [r[first:] for r in rows]


def _excel(data: bytes) -> list[dict]:
    from openpyxl import load_workbook

    try:
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as e:
        raise TableError(tr(f"Excel ファイルとして開けませんでした({type(e).__name__})。", f"The file could not be opened as an Excel file ({type(e).__name__}).")) from e
    sheets = []
    for ws in wb.worksheets:
        if ws.sheet_state != "visible":
            continue
        rows = []
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= MAX_ROWS:
                break
            rows.append(list(row[:MAX_COLS]))
        grid = _trim(rows)
        if grid:
            sheets.append({"name": ws.title, "rows": grid})
    wb.close()
    return sheets


def _text(data: bytes, name: str) -> list[dict]:
    for enc in ("utf-8-sig", "cp932", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    sample = text[:20000]
    if name.lower().endswith((".tsv", ".tab")) or sample.count("\t") > sample.count(","):
        delim = "\t"
    elif sample.count(";") > sample.count(","):
        delim = ";"
    else:
        delim = ","
    rows = []
    for i, row in enumerate(csv.reader(io.StringIO(text), delimiter=delim)):
        if i >= MAX_ROWS:
            break
        out = []
        for v in row[:MAX_COLS]:
            s = v.strip()
            try:
                f = float(s.replace(",", "")) if s else ""
                out.append(f if f == "" or math.isfinite(f) else s)
            except ValueError:
                out.append(s)
        rows.append(out)
    grid = _trim(rows)
    return [{"name": name, "rows": grid}] if grid else []


def read(name: str, data: bytes) -> list[dict]:
    lower = name.lower()
    if lower.endswith(".xls"):
        raise TableError(tr("古い形式 (.xls) には対応していません。Excel で .xlsx として保存し直してください。", "The old .xls format is not supported. Save the file as .xlsx in Excel."))
    if lower.endswith((".xlsx", ".xlsm")) or data[:2] == b"PK":
        sheets = _excel(data)
    else:
        sheets = _text(data, name)
    if not sheets:
        raise TableError(tr("データのあるシートが見つかりませんでした。", "No sheet with data was found."))
    return sheets
