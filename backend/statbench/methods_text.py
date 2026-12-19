"""A "Statistical analysis" paragraph for a paper, written from results the app already holds.

Nothing is computed here and nothing is claimed that a result does not state. The text is put
together from what each result sheet shows:

- the title of the analysis (it names the test: "Unpaired t test with Welch's correction" ...);
- rows of the result that state a setting (one- or two-tailed, sphericity assumed or not, the test
  used for a contingency table, weights of kappa ...), quoted as "label: value";
- the titles of the multiple comparison tables ("Tukey's multiple comparisons test" ...);
- the confidence level and the significance level, only when the result's own labels show them
  ("95% CI", "(P < 0.05)");
- the library functions with their versions (the result's `methods`) and the original papers
  (its `references`);
- the name and version of the app.

Assumptions (normality, equal variances ...) are never asserted: a result does not establish them.
"""
from __future__ import annotations

import re

from .lang import tr

# labels of result rows that state how the analysis was set up (either language)
SETTING = re.compile(
    r"One- or two-(tailed|sided)|片側\s*/\s*両側|Assume sphericity|球面性を仮定|^Test$|^検定$|Exact or approximate|正確な P 値か近似か"
    r"|^Weights$|^重み$|^Method$|^方法$")
# sample size and power: the whole design is the result
POWER_SETTING = re.compile(r"^(Solved for|求める値|Effect size|効果量|Significance level|有意水準|Alternative hypothesis|対立仮説|Number of groups|群の数"
                           r"|Sample size|例数|全体の例数|Total sample size|群 [12] の例数|Number of pairs|対の数|Power|検出力|切り上げた例数での検出力|Target power|目標の検出力"
                           r"|Mean of|Group means|SD |Proportion of|群 [12] の平均|群の平均|群内の SD|差の平均|差の SD|群 [12] の割合)")
MC_TITLE = re.compile(r"multiple comparisons|多重比較|対比較", re.I)
CI_LEVEL = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:CI\b|信頼区間|confidence)", re.I)
ALPHA = re.compile(r"(?:\(P\s*<\s*|alpha\s*=\s*|α\s*=\s*)(0?\.\d+)", re.I)
LIB = re.compile(r"^(?:R version \S+(?: \([^)]*\))?|[A-Za-z][\w.-]* \d[\w.]*)$")


def _fmt(v) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _rows(result: dict):
    for s in result.get("sections") or []:
        cols = [str(c) for c in s.get("columns") or []]
        for row in s.get("rows") or []:
            if isinstance(row, list) and row:
                yield s, cols, row


def settings(result: dict, kind: str | None = None) -> list[str]:
    """"label: value" for the rows that state a setting. A row with several value columns is quoted
    only when every column says the same."""
    out = []
    first = (result.get("sections") or [None])[0]
    for s, _cols, row in _rows(result):
        label = str(row[0]).strip()
        vals = [v for v in row[1:] if v is not None and str(v).strip() != ""]
        if not label or not vals:
            continue
        is_setting = bool(SETTING.search(label)) or (kind == "power" and s is first and bool(POWER_SETTING.search(label)))
        if not is_setting or len({_fmt(v) for v in vals}) != 1:
            continue
        text = f"{label.rstrip('??::')}: {_fmt(vals[0])}"
        if text not in out:
            out.append(text)
    return out


def comparison_tests(result: dict) -> list[str]:
    out = []
    for s in result.get("sections") or []:
        t = str(s.get("title", "")).strip()
        if t and MC_TITLE.search(t) and s.get("rows") and t not in out:
            out.append(t)
    return out


def _labels(result: dict):
    for s in result.get("sections") or []:
        yield str(s.get("title", ""))
        for c in s.get("columns") or []:
            yield str(c)
        for row in s.get("rows") or []:
            if isinstance(row, list) and row:
                yield str(row[0])


def ci_levels(result: dict) -> list[str]:
    return sorted({m.group(1) for text in _labels(result) for m in CI_LEVEL.finditer(text)}, key=float)


def alphas(result: dict) -> list[str]:
    return sorted({m.group(1) if m.group(1).startswith("0") else "0" + m.group(1) for text in _labels(result) for m in ALPHA.finditer(text)}, key=float)


def functions(result: dict) -> tuple[list[str], list[str]]:
    """(what was called, libraries with versions) from the result's `methods` ("call — library version")."""
    calls, libs = [], []
    for m in result.get("methods") or []:
        m = str(m).strip()
        if not m:
            continue
        call, sep, tail = m.rpartition(" — ")
        parts = [p.strip() for p in tail.split(",")] if sep else []
        if sep and parts and all(LIB.match(p) for p in parts):
            for p in parts:
                if p not in libs:
                    libs.append(p)
        else:
            call = m
        call = call.strip()
        if call and call not in calls:
            calls.append(call)
    return calls, libs


def _join(items: list[str]) -> str:
    return tr("、", ", ").join(items)


def paragraph(items: list[dict], app_version: str) -> dict:
    """items: [{"name": sheet name, "table": data table name or None, "kind": analysis kind, "result": result dict}].
    Returns {"text": the paragraph followed by the reference list, "paragraph": ..., "references": [...]}."""
    items = [it for it in items if isinstance(it.get("result"), dict) and it["result"].get("title")]
    if not items:
        return {"text": "", "paragraph": "", "references": []}
    sentences, calls, libs, refs, levels, sig = [], [], [], [], set(), set()
    for it in items:
        r = it["result"]
        title = str(r["title"]).strip()
        st = settings(r, it.get("kind"))
        mc = comparison_tests(r)
        extra = [x for x in st if x.split(": ", 1)[-1] not in title] + mc  # a setting the title already names is not repeated
        detail = tr(f"({_join(extra)})", f" ({_join(extra)})") if extra else ""
        table = str(it.get("table") or "").strip()
        if table:
            sentences.append(tr(f"データ表「{table}」は「{title}」で解析した{detail}。", f"The data table \"{table}\" was analysed with: {title}{detail}."))
        else:
            sentences.append(tr(f"「{title}」を行った{detail}。", f"Analysis performed: {title}{detail}."))
        c, lb = functions(r)
        calls += [x for x in c if x not in calls]
        libs += [x for x in lb if x not in libs]
        refs += [str(x) for x in (r.get("references") or []) if str(x) not in refs]
        levels.update(ci_levels(r))
        if it.get("kind") != "power":
            sig.update(alphas(r))
    parts = list(sentences)
    if levels:
        lv = _join([f"{x}%" for x in sorted(levels, key=float)])
        parts.append(tr(f"信頼区間は {lv} 信頼区間である。", f"Confidence intervals are {lv} intervals."))
    if sig:
        parts.append(tr(f"P < {_join(sorted(sig, key=float))} を統計学的に有意とした。", f"P < {_join(sorted(sig, key=float))} was considered statistically significant."))
    tail = tr(f"計算には TycheStat {app_version} を用いた", f"Calculations were done with TycheStat {app_version}")
    if calls:
        tail += tr(f"(使用した関数: {'; '.join(calls)}", f" (functions used: {'; '.join(calls)}") + (tr(f"。ライブラリ: {_join(libs)})", f"; libraries: {_join(libs)})") if libs else tr(")", ")"))
    elif libs:
        tail += tr(f"(ライブラリ: {_join(libs)})", f" (libraries: {_join(libs)})")
    parts.append(tail + tr("。", "."))
    head = tr("統計解析: ", "Statistical analysis. ")
    para = head + tr("", " ").join(parts)
    text = para
    if refs:
        text += "\n\n" + tr("文献", "References") + "\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(refs))
    return {"text": text, "paragraph": para, "references": refs}
