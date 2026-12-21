"""Reproducibility: write a project out as a Jupyter notebook that re-runs
every analysis and graph with the same functions the app itself calls."""
from __future__ import annotations

import datetime as _dt
import json
import platform
from importlib.metadata import version

from . import lang, nbcode, rbridge, summary, tables
from .lang import tr

LIBS = ["numpy", "scipy", "pandas", "statsmodels", "pingouin", "lmfit", "scikit-posthocs", "scikit-learn", "scikit-survival", "matplotlib"]

# prints the versions of R and of the R packages in the environment that runs the notebook
R_VERSIONS = (
    "import subprocess\n\n"
    "r_versions = 'cat(R.version.string, \"\\\\n\"); for (p in commandArgs(TRUE)) if (requireNamespace(p, quietly = TRUE)) "
    "cat(p, as.character(packageVersion(p)), \"\\\\n\")'\n"
    "print(subprocess.run([\"Rscript\", \"-e\", r_versions, "
    + ", ".join(f'"{p}"' for p in rbridge.PACKAGES) + "], check=True, capture_output=True, text=True).stdout)"
)

MODULE = {
    "descriptive": "column", "normality": "column", "two_group": "column", "one_way": "column",
    "linear_regression": "xy", "nonlinear": "xy", "two_way_anova": "grouped",
    "rm_one_way": "repeated", "rm_two_way": "repeated",
    "multiple_t": "rowwise", "beta_regression": "rowwise", "cox_regression": "multivar", "pca": "multivar", "poisson_regression": "multivar", "hierarchical_clustering": "multivar", "kmeans_clustering": "multivar", "multifactor_anova": "multivar", "two_group_mv": "multivar", "survival_mv": "multivar", "nonlinear_mv": "multivar",
}
MODULE["robust_regression"] = "regmeta"  # its fitted lines are drawn on the graph of an XY table

MODULE["nonlinear_compare"] = "xycompare"  # the graph of the data shows both fitted curves


def show(result: dict):
    """Display an analysis result inside a notebook."""
    import pandas as pd
    from IPython.display import Markdown, display

    display(Markdown(f"### {result['title']}"))
    for s in result.get("sections", []):
        display(Markdown(f"**{s['title']}**"))
        display(pd.DataFrame(s["rows"], columns=s["columns"]))
    for n in result.get("notes", []):
        display(Markdown(f"- {n}"))
    for m in result.get("methods", []):
        display(Markdown(f"- `{m}`"))


def show_graph(table: dict, spec: dict):
    from IPython.display import SVG, display

    from . import plots

    display(SVG(plots.render(table, spec, "svg")))


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def _code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


def _lit(obj) -> str:
    """A Python expression that rebuilds obj (JSON keeps null/true/false exact)."""
    return f"json.loads(r'''{json.dumps(obj, ensure_ascii=False, indent=1)}''')"


def _table_payload(t: dict) -> dict:
    return {k: t.get(k) for k in ("type", "groups", "nrep", "rowLabels", "values")}


def build(project: dict, app_version: str) -> dict:
    """The notebook: data as pandas tables, then every analysis as direct calls to the general
    libraries (see nbcode.py). Only the optional last section, which redraws the graphs, needs
    TycheStat itself."""
    tabs = {t["id"]: (i + 1, t) for i, t in enumerate(project.get("tables", []))}
    analyses = {a["id"]: (i + 1, a) for i, a in enumerate(project.get("analyses", []))}
    now = _dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    cells = [
        None,  # the heading: written last, when it is known whether a cell calls R
        _code(nbcode.PRELUDE),
    ]
    for n, t in tabs.values():
        kind = t.get("type", "column")
        how = {
            "column": tr("1 列が 1 群、1 行が 1 個体(対応のあるデータでは同じ行が同じ個体)です。", "One column per group, one row per subject (matched data share a row)."),
            "xy": tr("1 行が 1 測定値です(x、データセット、反復番号、値)。", "One line per measured value (x, data set, replicate, value)."),
            "grouped": tr("1 行が 1 測定値です(行の要因、列の要因、反復番号、値)。", "One line per measured value (row factor, column factor, replicate, value)."),
            "contingency": tr("人数(個数)の表です。行が行のタイトル、列がデータセットです。", "A table of counts: rows are the row titles, columns the data sets."),
            "parts": tr("各列が 1 つの全体、各行がその部分です。", "Each column is a whole and each row a part of it."),
            "survival": tr("1 行が 1 人(1 匹)です(時間、群、コード)。", "One line per subject (time, group, code)."),
        }.get(kind, "")
        if tables.is_summary(t):
            how = tr("平均と誤差(SD / SEM / N など)で入力された表です。下は入力された値と、データとして使う平均です。",
                     "Entered as mean and error (SD / SEM / N ...). Below: the entered values, then the means used as the data.")
        cells.append(_md(tr(f"## データ表 {n}: {t.get('name', '')}\n\n{how}", f"## Data table {n}: {t.get('name', '')}\n\n{how}")))
        if tables.is_summary(t):
            sc = tables.summary_cells(t)
            key = "x" if kind == "xy" else "row_label"
            recs = [[(float(r[key]) if key == "x" else str(r[key])), str(r["group"]), *[None if v != v else float(v) for v in (r["mean"], r["sd"], r["sem"], r["n"])]] for _, r in sc.iterrows()]
            cells.append(_code(f"t{n}_entered = pd.DataFrame({recs!r}, columns={[key if key == 'x' else 'row', 'column', 'mean', 'SD', 'SEM', 'N']!r})\nt{n}_entered"))
        cells.append(_code(nbcode.data_cell(f"t{n}", t)))
    for n, a in analyses.values():
        if a.get("kind") in nbcode.nbcode_agreement.NO_TABLE and a.get("tableId") not in tabs:  # sample size and power: no data table
            cells.append(_md(tr(f"## 解析 {n}: {a.get('name', '')}", f"## Analysis {n}: {a.get('name', '')}")))
            try:
                cells.append(_code(nbcode.GENERATORS[a["kind"]]("", {}, a.get("options") or {})))
            except Exception as e:
                cells.append(_md(tr(f"この解析のコードは書き出せませんでした({type(e).__name__}: {e})。",
                                    f"The code for this analysis could not be written ({type(e).__name__}: {e}).")))
            continue
        if a.get("tableId") not in tabs or a.get("kind") not in nbcode.GENERATORS:
            continue
        tn, t = tabs[a["tableId"]]
        subset = a.get("datasets_in_table")
        table = tables.select(t, subset) if subset else t
        cells.append(_md(tr(f"## 解析 {n}: {a.get('name', '')}", f"## Analysis {n}: {a.get('name', '')}")))
        try:
            var = f"t{tn}"
            if tables.is_summary(table) and a["kind"] in summary.NEEDS_N:
                # the test depends only on mean, SD and N: run it on values that have exactly those
                raw = summary.to_raw(table, a["kind"], a.get("options") or {})
                raw.pop("_row", None)
                var = f"t{tn}_a{n}"
                cells.append(_md(tr("この検定は各群の平均・SD・N だけで決まります。入力された平均・SD・N をちょうど持つ値(等間隔の値を尺度変換したもの)で計算します。生のデータでの結果と同じになります。",
                                    "This test depends only on each group's mean, SD and N. It is computed on values that have exactly the entered mean, SD and N (equally spaced values, rescaled); the results equal those from the raw data.")))
                cells.append(_code(nbcode.data_cell(var, raw)))
                table = raw
            cells.append(_code(nbcode.GENERATORS[a["kind"]](var, table, a.get("options") or {})))
        except Exception as e:  # e.g. the data no longer fit the analysis: say so instead of failing the export
            cells.append(_md(tr(f"この解析のコードは書き出せませんでした({type(e).__name__}: {e})。",
                                f"The code for this analysis could not be written ({type(e).__name__}: {e}).")))
    graphs = [g for g in project.get("graphs", []) if g.get("tableId") in tabs]
    if graphs:
        cells.append(_md(tr(
            "## グラフ(この節だけ TycheStat が必要)\n\nアプリと同じ図を描き直します。TycheStat の Python 環境(`backend/` を import できる環境)で実行してください。"
            "解析の再現には、この節は不要です。",
            "## Graphs (only this section needs TycheStat)\n\nRedraws the figures exactly as the app does. Run it in TycheStat's Python environment "
            "(one that can import `backend/`). It is not needed to reproduce the analyses.")))
        cells.append(_code("import json\nfrom statbench import column, grouped, lang, multivar, plots, regmeta, repeated, rowwise, tables, xy\n"
                           "from statbench import xycompare\n"
                           "from statbench.notebook import show_graph\n\n"
                           f"lang.set({lang.current()!r})"))
        for i, g in enumerate(graphs):
            tn, t = tabs[g["tableId"]]
            spec = {k: v for k, v in (g.get("spec") or {}).items() if k not in ("comparisons", "curves")}
            src = f"g{i + 1}_table = {_lit(_table_payload(t))}\ng{i + 1}_spec = {_lit(spec)}\n"
            a = analyses.get(g.get("analysisId"))
            if a and a[1].get("kind") in MODULE:
                sub = a[1].get("datasets_in_table")
                src_table = f"tables.select(g{i + 1}_table, {sub!r})" if sub else f"g{i + 1}_table"
                src += (f"g{i + 1}_analysis = {MODULE[a[1]['kind']]}.{a[1]['kind']}({src_table}, {_lit(a[1].get('options') or {})})\n"
                        f"g{i + 1}_spec['comparisons'] = g{i + 1}_analysis.get('comparisons')\n"
                        f"g{i + 1}_spec['curves'] = g{i + 1}_analysis.get('curves')\n")
            src += f"show_graph(g{i + 1}_table, g{i + 1}_spec)"
            cells.append(_md(tr(f"### グラフ {i + 1}: {g.get('name', '')}", f"### Graph {i + 1}: {g.get('name', '')}")))
            cells.append(_code(src))
    uses_r = any(c["cell_type"] == "code" and "Rscript" in c["source"] for c in cells[1:])
    rows = [("Python", platform.python_version()), *((n, version(n)) for n in LIBS)]
    if uses_r:
        caps = rbridge.capabilities()
        if caps["available"]:
            rows.append(("R", caps["version"].removeprefix("R version ")))
            rows += [(f"R: {p}", v) for p, v in caps["packages"].items() if v]
        cells.insert(2, _code(R_VERSIONS))
    libs = "\n".join(f"| {n} | {v} |" for n, v in rows)
    cells[0] = _md(
            f"# {project.get('name') or 'TycheStat project'}\n\n"
            + tr(f"TycheStat {app_version} が {now} に書き出した、解析の再現用ノートブックです。\n\n"
                 "解析はすべて、一般に使われている Python ライブラリ(scipy、statsmodels、pingouin、scikit-posthocs、lmfit)を"
                 "直接呼ぶコードで書いてあります(scikit-learn と scikit-survival も使います)。**TycheStat がなくても実行できます。**\n\n"
                 f"書き出し時のバージョン:\n\n| ライブラリ | バージョン |\n|---|---|\n{libs}",
                 f"Written by TycheStat {app_version} on {now} to reproduce the analyses.\n\n"
                 "Every analysis is written as direct calls to widely used Python libraries (scipy, statsmodels, pingouin, "
                 "scikit-posthocs, lmfit). **It runs without TycheStat.**\n\n"
                 f"Versions at the time of writing:\n\n| Library | Version |\n|---|---|\n{libs}")
    )
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
