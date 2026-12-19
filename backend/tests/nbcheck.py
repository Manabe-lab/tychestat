"""Does the exported notebook give the numbers the app shows?

One method for every analysis: the notebook is built exactly as the app exports it (notebook.build), every
code cell is executed in a fresh namespace, and each number the app reports is looked up among the numbers
the notebook computed (its variables, the values of the cells' last expressions, and what it printed).

    report = compare(kind, table, options)
    report.missing      numbers of the app that the notebook does not reproduce
    report.p_missing    the P values among them

The notebook must not use TycheStat: a cell that imports statbench fails the comparison.
"""
from __future__ import annotations

import ast
import contextlib
import dataclasses
import io
import math
import numbers
import re
import types
import warnings

import numpy as np
import pandas as pd

from statbench import lang, notebook, server

REL = 1e-6          # variables hold full precision
REL_PRINTED = 2e-3  # printed tables are rounded (pandas shows 6 significant digits; "%.4g" texts 4)
P_WORDS = ("P 値", "P value", "調整済み P", "Adjusted P", "adjusted P", "p-value", "q 値", "q value")
_NUM = re.compile(r"(?<![\w.])[-+−]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


@dataclasses.dataclass
class Number:
    section: str
    row: str
    column: str
    value: float
    is_p: bool
    from_text: bool = False  # read from a formatted text of the app ("t=2.31, df=8", "1.2 to 3.4")

    def __str__(self):
        return f"[{self.section}] {self.row} / {self.column} = {self.value!r}"


@dataclasses.dataclass
class Report:
    kind: str
    app_error: str | None = None
    nb_error: str | None = None
    numbers: list = dataclasses.field(default_factory=list)
    missing: list = dataclasses.field(default_factory=list)
    printed_only: list = dataclasses.field(default_factory=list)
    code: str = ""

    @property
    def p_missing(self):
        return [n for n in self.missing if n.is_p]

    @property
    def coverage(self):
        return 1.0 if not self.numbers else 1 - len(self.missing) / len(self.numbers)


# ------------------------------------------------------------------ the app's numbers
def _texts_numbers(s: str) -> list[float]:
    out = []
    for m in _NUM.findall(s.replace("−", "-")):
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


def _interesting(v: float) -> bool:
    """Whole numbers (counts, df) and 0 / 1 match by chance; they prove nothing."""
    return math.isfinite(v) and v != round(v)


def app_numbers(result: dict) -> list[Number]:
    out = []
    for s in result.get("sections") or []:
        cols = [str(c) for c in s.get("columns") or []]
        title = str(s.get("title", ""))
        for row in s.get("rows") or []:
            if not isinstance(row, list) or not row:
                continue
            label = str(row[0])
            for j, v in enumerate(row):
                col = cols[j] if j < len(cols) else ""
                is_p = any(w in label for w in P_WORDS) or any(w in col for w in P_WORDS) or col.strip() in ("P", "p")
                if isinstance(v, numbers.Real) and not isinstance(v, bool):
                    if _interesting(float(v)) or (is_p and math.isfinite(float(v)) and 0 < float(v) < 1):
                        out.append(Number(title, label, col, float(v), is_p))
                elif isinstance(v, str) and j > 0:
                    for x in _texts_numbers(v):
                        if _interesting(x):
                            out.append(Number(title, label, col, x, is_p, from_text=True))
    return out


# ------------------------------------------------------------------ the notebook's numbers
def _collect(obj, pool: list, depth: int = 0, seen=None):
    seen = {} if seen is None else seen
    if id(obj) in seen or depth > 4 or len(pool) > 400000:
        return
    seen[id(obj)] = obj  # kept alive: the id of a freed temporary would be given to the next one
    if isinstance(obj, (bool, np.bool_, str, bytes, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)) or obj is None:
        return
    if isinstance(obj, numbers.Real):
        pool.append(float(obj))
    elif isinstance(obj, numbers.Complex):
        pool.append(float(obj.real))
    elif isinstance(obj, np.ndarray):
        if obj.dtype.kind in "fiu" and obj.size <= 200000:
            pool.extend(float(v) for v in np.ravel(obj))
        elif obj.dtype.kind == "O" and obj.size <= 20000:
            for v in np.ravel(obj):
                _collect(v, pool, depth + 1, seen)
    elif isinstance(obj, (pd.DataFrame, pd.Series, pd.Index)):
        frame = obj.to_frame() if not isinstance(obj, pd.DataFrame) else obj
        for c in frame.columns:
            col = frame[c]
            if col.dtype.kind in "fiu":
                pool.extend(float(v) for v in col.to_numpy())
            elif col.dtype.kind == "O":
                for v in col.to_numpy():
                    _collect(v, pool, depth + 1, seen)
        if not isinstance(obj, pd.Index) and obj.index.dtype.kind in "fiu":
            pool.extend(float(v) for v in obj.index.to_numpy())
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect(v, pool, depth + 1, seen)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _collect(v, pool, depth + 1, seen)
    else:  # a result object of a library: its public data attributes (methods are not called)
        for name in dir(obj):
            if name.startswith("_"):
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    v = getattr(obj, name)
            except Exception:
                continue
            if callable(v) and not isinstance(v, (np.ndarray, pd.DataFrame, pd.Series)):
                continue
            _collect(v, pool, depth + 1, seen)


def _run_cell(src: str, ns: dict, pool: list):
    """Execute a cell as Jupyter does: the value of a last expression is its output."""
    tree = ast.parse(src)
    last = tree.body[-1] if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    if last is not None:
        tree.body.pop()
    exec(compile(tree, "<cell>", "exec"), ns)
    if last is not None:
        _collect(eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns), pool)


class _Pool:
    def __init__(self, exact, printed):
        self.exact = np.unique(np.array([v for v in exact if math.isfinite(v)], float))
        self.printed = np.unique(np.array([v for v in printed if math.isfinite(v)], float))

    @staticmethod
    def _has(arr, v, rel):
        if not arr.size:
            return False
        tol = rel * max(abs(v), 1e-300)
        i = np.searchsorted(arr, v)
        return any(0 <= k < arr.size and abs(arr[k] - v) <= tol for k in (i - 1, i))

    def where(self, n: Number) -> str | None:
        """'exact', 'printed' or None. A number may appear as itself, with the other sign, or as a fraction / percent."""
        v = n.value
        variants = (v, -v, v / 100, v * 100, -v / 100, -v * 100)
        rel = REL_PRINTED if n.from_text else REL
        if any(self._has(self.exact, x, rel) for x in variants):
            return "exact"
        if any(self._has(self.printed, x, REL_PRINTED) for x in variants):
            return "printed"
        return None


def compare(kind: str, table: dict, opt: dict, language: str = "en") -> Report:
    rep = Report(kind)
    old = lang.current()
    lang.set(language)
    try:
        res = server.analyze(server.AnalyzeReq(kind=kind, table=table, options=opt))
        if not isinstance(res, dict):
            rep.app_error = bytes(res.body).decode("utf-8", "replace")[:300]
            return rep
        rep.numbers = app_numbers(res)
        project = {"name": "check", "tables": [{**table, "id": "T", "name": "data"}],
                   "analyses": [{"id": "A", "name": kind, "kind": kind, "tableId": "T", "options": opt}]}
        nb = notebook.build(project, "check")
        cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
        md = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "markdown"]
        rep.code = cells[-1] if cells else ""
        if any("could not be written" in m for m in md):
            rep.nb_error = [m for m in md if "could not be written" in m][0][:300]
            return rep
        if kind not in notebook.nbcode.GENERATORS:
            rep.nb_error = "no notebook code for this analysis"
            return rep
        ns, pool, out = {"__name__": "__main__"}, [], io.StringIO()
        try:
            with warnings.catch_warnings(), contextlib.redirect_stdout(out):
                warnings.simplefilter("ignore")
                for src in cells:
                    if re.search(r"^\s*(from|import)\s+statbench\b", src, re.M):
                        raise RuntimeError("the notebook imports statbench")
                    _run_cell(src, ns, pool)
        except Exception as e:  # noqa: BLE001 - any failure of the notebook is the finding
            rep.nb_error = f"{type(e).__name__}: {e}"[:300]
            return rep
        data_vars = {k for k in ns if re.fullmatch(r"t\d+(_entered|_a\d+)?", k)}  # the data themselves are not results
        for k, v in ns.items():
            if not k.startswith("_") and k not in data_vars:
                _collect(v, pool)
        p = _Pool(pool, _texts_numbers(out.getvalue()))
        for n in rep.numbers:
            w = p.where(n)
            if w is None:
                rep.missing.append(n)
            elif w == "printed":
                rep.printed_only.append(n)
        return rep
    finally:
        lang.set(old)
