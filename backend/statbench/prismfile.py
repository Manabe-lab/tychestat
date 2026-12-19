"""Reading GraphPad Prism .pzfx files (the XML format).

What is read: the data tables of the kinds TycheStat has (XY, Column = "OneWay", Grouped =
"TwoWay", Contingency, Survival, Parts of whole, Multiple variables, Nested) entered as raw values, with their titles, row titles, subcolumns and excluded
values (excluded values are marked with a trailing "*", as TycheStat does), and the Info sheets
(constants and notes). Prism's analyses and graphs are stored in an undocumented binary part of
the file (the <Template> element) and cannot be read. The binary .pzf format cannot be read at all:
re-save such files as .pzfx in Prism.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

from .lang import tr
from .tables import TableError

KINDS = {"XY": "xy", "OneWay": "column", "TwoWay": "grouped", "Contingency": "contingency", "Survival": "survival", "PartsOfWhole": "parts",
         "MultipleVariables": "multiple", "Nested": "nested"}
OTHER_KINDS = {"ThreeWay": ("三元配置", "Three-way")}
COLUMN_LIKE = {"column", "contingency", "parts", "multiple"}  # one value per cell, row titles optional
X_LIKE = {"xy", "survival"}  # an X column first


def _local(tag: str) -> str:
    return tag.split("}", 1)[1] if tag.startswith("{") else tag


def _children(el, name: str):
    return [c for c in el if _local(c.tag) == name]


def _child(el, name: str):
    for c in el:
        if _local(c.tag) == name:
            return c
    return None


def _text(el) -> str:
    """Text of an element without Prism's rich-text markup (<Font>, <B>, <Sup> ...)."""
    if el is None:
        return ""
    return " ".join("".join(el.itertext()).split())


def _cells(col) -> list[list[str]]:
    """The values of a column as [subcolumn][row] strings; an excluded value gets a trailing "*"."""
    out = []
    for sub in _children(col, "Subcolumn"):
        vals = []
        for d in _children(sub, "d"):
            v = (d.text or "").strip()
            if v and (d.get("Excluded") in ("1", "true", "True") or d.get("Excluded") == "") and not v.endswith("*"):
                v += "*"
            vals.append(v)
        out.append(vals)
    return out


def _check_safe(data: bytes) -> None:
    head = data[:4096].lstrip()
    if not head.startswith(b"<?xml") and not head.startswith(b"<GraphPadPrismFile"):
        if data[:4] == b"PCFF":
            raise TableError(tr("これは Prism のバイナリ形式 (.pzf) のファイルで、読み込めません。Prism で開き、「名前を付けて保存」で .pzfx 形式にしてください。",
                                "This is a binary Prism file (.pzf), which cannot be read. Open it in Prism and save it as a .pzfx file."))
        raise TableError(tr("Prism の .pzfx ファイルではありません。", "This is not a Prism .pzfx file."))
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:  # Prism files never use them; refuse entity tricks
        raise TableError(tr("このファイルは読み込めません(DOCTYPE / ENTITY を含んでいます)。", "This file cannot be read (it contains DOCTYPE / ENTITY declarations)."))


def read(data: bytes) -> dict:
    """{"tables": [...], "infos": [...], "skipped": [{"name", "reason"}], "version": str}"""
    _check_safe(data)
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise TableError(tr(f"Prism のファイルとして読めませんでした({e})。", f"The Prism file could not be read ({e}).")) from e
    if _local(root.tag) != "GraphPadPrismFile":
        raise TableError(tr("Prism の .pzfx ファイルではありません。", "This is not a Prism .pzfx file."))
    created = _child(root, "Created")
    orig = _child(created, "OriginalVersion") if created is not None else None
    version = orig.get("CreatedByVersion", "") if orig is not None else ""

    tables, skipped = [], []
    for i, t in enumerate(el for el in root.iter() if _local(el.tag) == "Table"):
        name = _text(_child(t, "Title")) or tr(f"データ {i + 1}", f"Data {i + 1}")
        ttype = t.get("TableType", "")
        kind = KINDS.get(ttype)
        if kind is None:
            label = OTHER_KINDS.get(ttype, (ttype or "?", ttype or "?"))
            skipped.append({"name": name, "reason": tr(f"{label[0]}の表には TycheStat はまだ対応していません", f"{label[1]} tables are not available in TycheStat yet")})
            continue
        yformat = t.get("YFormat") or "replicates"
        if yformat != "replicates":
            skipped.append({"name": name, "reason": tr(f"平均と誤差(SD / SEM / N など、形式 {yformat})で入力された表は読み込めません。生データの表だけに対応しています",
                                                      f"tables entered as mean and error ({yformat}) cannot be read; only raw replicate values are supported")})
            continue
        ycols = _children(t, "YColumn")
        if not ycols:
            skipped.append({"name": name, "reason": tr("データの列がありません", "no data columns")})
            continue
        groups = [_text(_child(c, "Title")) for c in ycols]
        cells = [_cells(c) for c in ycols]
        row_titles = _children(t, "RowTitlesColumn")
        row_labels = (_cells(row_titles[0]) or [[]])[0] if row_titles else []
        x_title, notes = "", []
        if kind in COLUMN_LIKE:
            # Prism's Column tables have no subcolumns; if a file has some, stack them down the column
            nrep = 1
            stacked = [[v for sub in cs for v in sub] if len(cs) > 1 else (cs[0] if cs else []) for cs in cells]
            if any(len(cs) > 1 for cs in cells):
                notes.append(tr("副列のある列の表だったため、副列の値を縦に並べました", "subcolumns of a column table were stacked into the column"))
            n_rows = max([len(c) for c in stacked] + [len(row_labels)] + [0])
            values = [[[c[r] if r < len(c) else ""] for c in stacked] for r in range(n_rows)]
            row_labels = [row_labels[r] if r < len(row_labels) else "" for r in range(n_rows)] if row_titles else []
        else:
            nrep = max(1, max(len(cs) for cs in cells))
            if kind in X_LIKE:
                xcol = _child(t, "XColumn")
                if xcol is None:
                    adv = _child(t, "XAdvancedColumn")
                    skipped.append({"name": name, "reason": tr("X が日付や経過時間の表は読み込めません" if adv is not None else "X の列がありません",
                                                              "tables with dates or elapsed times as X cannot be read" if adv is not None else "there is no X column")})
                    continue
                x_title = _text(_child(xcol, "Title"))
                xs = _cells(xcol)
                if len(xs) > 1:
                    notes.append(tr("X の誤差の列は読み込んでいません", "X error values were not read"))
                row_labels = xs[0] if xs else []
            n_rows = max([len(sub) for cs in cells for sub in cs] + [len(row_labels)] + [0])
            values = [[[cs[k][r] if k < len(cs) and r < len(cs[k]) else "" for k in range(nrep)] for cs in cells] for r in range(n_rows)]
            row_labels = [row_labels[r] if r < len(row_labels) else "" for r in range(n_rows)]
        # trailing empty rows
        while values and all(v == "" for cell in values[-1] for v in cell) and (not row_labels or row_labels[-1] == ""):
            values.pop()
            if row_labels:
                row_labels.pop()
        if not any(v != "" for row in values for cell in row for v in cell):
            skipped.append({"name": name, "reason": tr("値がありません", "there are no values")})
            continue
        if kind in ("survival", "contingency", "parts", "multiple"):
            nrep = 1
            values = [[cell[:1] for cell in row] for row in values]
        tables.append({"name": name, "type": kind, "groups": groups, "nrep": nrep, "rowLabels": row_labels, "values": values,
                       "xTitle": x_title, "showRowTitles": bool(row_titles) and kind in COLUMN_LIKE, "notes": notes})

    infos = []
    for info in (el for el in root.iter() if _local(el.tag) == "Info"):
        consts = [[_text(_child(c, "Name")), _text(_child(c, "Value"))] for c in _children(info, "Constant")]
        infos.append({"name": _text(_child(info, "Title")) or tr("情報", "Info"), "constants": consts, "notes": "".join(_child(info, "Notes").itertext()).strip() if _child(info, "Notes") is not None else ""})
    if not tables and not skipped:
        raise TableError(tr("データ表が見つかりませんでした。", "No data tables were found."))
    return {"tables": tables, "infos": infos, "skipped": skipped, "version": version}
