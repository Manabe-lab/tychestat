"""Saved analyses keep their results.

tests/data/legacy_54fb011.jsonl.gz holds every analysis call (table, options, result) made by the test suite of
commit 54fb011 — the version before the analyses added in December 2026. All tables are the synthetic ones of that test suite.
Each call is run again with the current code and every number of every result section must be unchanged
(relative 1e-9), so analyses saved with an older version reopen with the same results.

Intended differences (listed in INTENDED and checked as such):
- logistic regression: the odds-ratio table gained P value columns; the old columns are unchanged.
- survival: the median table gained its 95% CI; the medians are unchanged.
- contingency, test "fisher" on a table larger than 2x2: version 54fb011 could not compute it and reported the
  chi-square test instead (labelled as such); now R's fisher.test gives the exact test.
"""
import gzip
import json
import math
import numbers
import pathlib
import re

import pytest

from statbench import lang, rbridge, server

FIXTURE = pathlib.Path(__file__).parent / "data" / "legacy_54fb011.jsonl.gz"
RECORDS = [json.loads(line) for line in gzip.open(FIXTURE, "rt", encoding="utf-8")]


def _numbers(sections):
    out = {}
    for s in sections or []:
        vals = out.setdefault(s.get("title"), [])
        for row in s.get("rows", []):
            for v in (row if isinstance(row, list) else [row]):
                if isinstance(v, numbers.Real) and not isinstance(v, bool):
                    vals.append(float(v))
    return out


def _same(a, b):
    return a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= 1e-9 * max(1.0, abs(a))


def _is_rxc_fisher(rec):
    t, opt = rec["args"][0], rec["args"][1] if len(rec["args"]) > 1 else {}
    return rec["kind"] == "contingency" and opt.get("test", "fisher") == "fisher" and (len(t["values"]) > 2 or len(t["values"][0]) > 2)


# section title -> the old columns must stay a prefix of each row's numbers
INTENDED = {("logistic_regression", "オッズ比"), ("logistic_regression", "Odds ratios"),
            ("survival", "生存期間の中央値"), ("survival", "Median survival")}


@pytest.mark.parametrize("i", range(len(RECORDS)))
def test_saved_analysis_gives_the_same_numbers(i):
    rec = RECORDS[i]
    if _is_rxc_fisher(rec):
        if not rbridge.capabilities()["available"]:
            pytest.skip("R x C Fisher needs R")
        res = server.ANALYSES[rec["kind"]](*rec["args"], **rec["kwargs"])
        rows = {r[0]: r[1] for s in res["sections"] for r in s["rows"] if isinstance(r, list) and len(r) > 1}
        assert any("Fisher" in str(v) for v in rows.values())  # now the exact test, no longer the chi-square fallback
        return
    titles = " ".join(s.get("title") or "" for s in rec["result"]["sections"] or [])
    lang.set("ja" if re.search(r"[぀-ヿ一-鿿]", titles) else "en")
    try:
        res = server.ANALYSES[rec["kind"]](*rec["args"], **rec["kwargs"])
    finally:
        lang.set("ja")
    old, new = _numbers(rec["result"]["sections"]), _numbers(res.get("sections"))
    for title, vals in old.items():
        assert title in new, f"section gone: {title}"
        nv = new[title]
        if (rec["kind"], title) in INTENDED:
            # rows gained columns: compare row by row on the old columns
            old_rows = next(s for s in rec["result"]["sections"] if s.get("title") == title)["rows"]
            new_rows = next(s for s in res["sections"] if s.get("title") == title)["rows"]
            for o, n in zip(old_rows, new_rows):
                assert n[:len(o)] == o or all(_same(float(a), float(b)) if isinstance(a, numbers.Real) else a == b for a, b in zip(o, n))
            continue
        assert len(nv) == len(vals), f"{title}: {len(vals)} -> {len(nv)} numbers"
        bad = [(a, b) for a, b in zip(vals, nv) if not _same(a, b)]
        assert not bad, f"{title}: {bad[:3]}"
