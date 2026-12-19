"""Record the analysis calls made by the test suite, as cases for tests/test_notebook_matches_app.py.

    cd backend && PYTHONPATH=../tools ../.venv/bin/python -m pytest -q -p record_analysis_calls

Every successful call of an analysis (kind, table, options) is written to
tests/data/notebook_cases.jsonl.gz: one case per analysis and distinct set of options (at most
PER_KIND per analysis). All tables of the test suite are synthetic or public reference data.
Run it again after adding an analysis or an option, and commit the file.
"""
import functools
import gzip
import json
import pathlib
import sys

PER_KIND = 40
TYPES = {"xy", "column", "grouped", "contingency", "survival", "parts", "multiple", "nested"}  # the table types of the app
OUT = pathlib.Path(__file__).resolve().parent.parent / "backend" / "tests" / "data" / "notebook_cases.jsonl.gz"
_calls = {}


def _wrap(kind, fn):
    @functools.wraps(fn)
    def inner(table, opt=None, *a, **kw):
        res = fn(table, opt, *a, **kw) if opt is not None or a or kw else fn(table)
        try:
            if not a and not kw and isinstance(table, dict) and table.get("type") in TYPES and isinstance(res, dict) and res.get("sections"):
                o = opt or {}
                key = (kind, table.get("type"), table.get("yFormat"), json.dumps(o, sort_keys=True, ensure_ascii=False, default=str))
                if key not in _calls:
                    _calls[key] = json.dumps({"kind": kind, "table": table, "options": o}, ensure_ascii=False)
        except (TypeError, ValueError):
            pass  # arguments that are not plain data: not a case
        return res
    return inner


def pytest_configure(config):
    from statbench import server
    for kind, fn in list(server.ANALYSES.items()):
        w = _wrap(kind, fn)
        mod = sys.modules[fn.__module__]
        if getattr(mod, fn.__name__, None) is fn:
            setattr(mod, fn.__name__, w)
        server.ANALYSES[kind] = w


def pytest_sessionfinish(session, exitstatus):
    per = {}
    for (kind, *_), line in _calls.items():
        per.setdefault(kind, []).append(line)
    with gzip.open(OUT, "wt", encoding="utf-8") as f:
        for kind in sorted(per):
            for line in per[kind][:PER_KIND]:
                f.write(line + "\n")
    print(f"\n{sum(min(len(v), PER_KIND) for v in per.values())} cases of {len(per)} analyses -> {OUT}")
