"""The analyses that are computed by R (see rbridge.py): what is sent, and how the answer is read.

A "job" is the R script plus the data frame it runs on. The app runs the job; the notebook
writes the same script and data out, so the R part is reproducible with R alone.
"""
from __future__ import annotations

import pandas as pd

from . import mc, rbridge
from .column import yes_no
from .lang import tr
from .result import section, stars
from .tables import TableError, to_long


def _col_names(df: pd.DataFrame, table: dict) -> list[str]:
    return [g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()]


def _row_names(df: pd.DataFrame) -> dict[int, str]:
    return {int(i): df.loc[df["row"] == i, "row_label"].iloc[0] or tr(f"行 {i + 1}", f"Row {i + 1}") for i in sorted(df["row"].unique())}


# --------------------------------------------------------------------------- jobs
def rm_one_way_frame(table: dict, complete_only: bool):
    df = to_long(table)
    names = _col_names(df, table)
    df = df[df["group"].isin(names)]
    if complete_only:
        n = df.groupby("row")["group"].nunique()
        df = df[df["row"].isin(n[n == len(names)].index)]
    code = {g: f"c{i}" for i, g in enumerate(names)}
    d = pd.DataFrame({"value": df["value"].to_numpy(float), "cond": df["group"].map(code).to_numpy(), "subject": [f"s{r}" for r in df["row"]]})
    return d, names, code


def job_rm_one_way_pairs(table: dict, opt: dict) -> dict:
    """Tukey / Dunnett after RM one-way ANOVA with sphericity assumed."""
    d, names, code = rm_one_way_frame(table, True)
    control = opt.get("control") if opt.get("control") in names else names[0]
    conf = float(opt.get("conf", 95)) / 100
    src = rbridge.emmeans_rm_one_way(list(code.values()), opt.get("compare", "all"), opt["method"], names.index(control), conf)
    return {"code": src, "data": d, "labels": {v: k for k, v in code.items()}, "needs": "emmeans"}


def two_way_frame(table: dict):
    df = to_long(table)
    rows = _row_names(df)
    cols = sorted(df["group_idx"].unique())
    col_name = {int(j): df.loc[df["group_idx"] == j, "group"].iloc[0] for j in cols}
    d = pd.DataFrame({"value": df["value"].to_numpy(float), "rowf": [f"r{i}" for i in df["row"]], "colf": [f"g{j}" for j in df["group_idx"]],
                      "rep": df["rep"].to_numpy()})
    labels = {**{f"r{i}": n for i, n in rows.items()}, **{f"g{j}": n for j, n in col_name.items()}}
    return d, [f"r{i}" for i in rows], [f"g{j}" for j in cols], labels


def job_two_way_pairs(table: dict, opt: dict) -> dict:
    """Tukey / Dunnett for simple effects after ordinary two-way ANOVA (one family per row or column)."""
    d, rows, cols, labels = two_way_frame(table)
    compare = opt.get("compare", "within_rows")
    levels = cols if compare == "within_rows" else rows
    control = next((c for c in levels if labels[c] == opt.get("control")), levels[0])
    conf = float(opt.get("conf", 95)) / 100
    src = rbridge.emmeans_two_way(rows, cols, compare, opt["method"], levels.index(control), conf)
    return {"code": src, "data": d[["value", "rowf", "colf"]], "labels": labels, "needs": "emmeans",
            "by": "rowf" if compare == "within_rows" else "colf"}


def _contrast(opt: dict):
    """How comparisons of a mixed model are asked of emmeans: (contrast, adjust done in R)."""
    compare = opt.get("compare", "none")
    if compare == "none":
        return None, "none"
    method = opt.get("method") or "sidak"
    kind = "control" if compare == "control" else "pairwise"
    return kind, {"tukey": "tukey", "dunnett": "mvt"}.get(method, "none")


def ddf_of(opt: dict) -> str:
    """Denominator degrees of freedom of the mixed model: Satterthwaite (default here) or Kenward-Roger."""
    return "Kenward-Roger" if opt.get("ddf") == "kr" else "Satterthwaite"


def mixed_note(note: tuple, opt: dict) -> tuple:
    """The note on the mixed model, naming the degrees-of-freedom method actually used."""
    if ddf_of(opt) == "Satterthwaite":
        return note
    return (note[0].replace("Satterthwaite の方法", "Kenward-Roger の方法(固定効果の共分散に小標本の補正もかける)"),
            note[1].replace("Satterthwaite's denominator degrees of freedom", "Kenward-Roger denominator degrees of freedom (with the small-sample adjustment of the fixed-effect covariance)"))


def job_mixed_one_way(table: dict, opt: dict) -> dict:
    d, names, code = rm_one_way_frame(table, False)
    control = opt.get("control") if opt.get("control") in names else names[0]
    kind, adjust = _contrast(opt)
    src = rbridge.mixed_code("value ~ cond + (1 | subject)", {"cond": list(code.values())}, "~ cond" if kind else None, kind, adjust,
                             names.index(control), float(opt.get("conf", 95)) / 100, ddf_of(opt))
    return {"code": src, "data": d, "labels": {v: k for k, v in code.items()}, "needs": "mixed"}


def job_mixed_two_way(table: dict, opt: dict, complete: bool = False) -> dict:
    """Model-based comparisons / tests for two-way repeated measures.

    One repeated factor: the mixed model value ~ row * column + (1 | subject), which reproduces the
    ANOVA for complete data. Both factors repeated: for complete data the classical ANOVA with its
    error strata (aov); with missing values the mixed model with random subject, subject x row and
    subject x column effects."""
    design = opt.get("design", "rows_within")
    d, rows, cols, labels = two_way_frame(table)
    if design == "both_within":
        d["subject"] = "s" + d["rep"].astype(str)
    else:  # the subject is one subcolumn of a column (rows repeated) or of a row (columns repeated)
        d["subject"] = (d["colf"] if design == "rows_within" else d["rowf"]) + "_s" + d["rep"].astype(str)
    if complete:  # keep the subjects that were measured in every cell they belong to
        need = len(rows) * len(cols) if design == "both_within" else (len(rows) if design == "rows_within" else len(cols))
        n = d.groupby("subject").size()
        d = d[d["subject"].isin(n[n == need].index)]
    compare = opt.get("compare", "none")
    method = opt.get("method") or "sidak"
    levels = cols if compare == "within_rows" else rows
    control = next((c for c in levels if labels[c] == opt.get("control")), levels[0])
    versus_control = compare != "none" and (method == "dunnett" or opt.get("versus") == "control")
    kind = None if compare == "none" else ("control" if versus_control else "pairwise")
    spec = None if compare == "none" else ("~ colf | rowf" if compare == "within_rows" else "~ rowf | colf")
    adjust = {"tukey": "tukey", "dunnett": "mvt"}.get(method, "none")
    conf = float(opt.get("conf", 95)) / 100
    by = None if compare == "none" else ("rowf" if compare == "within_rows" else "colf")
    data = d[["value", "rowf", "colf", "subject"]]
    if design == "both_within" and complete:
        if not spec:
            raise TableError(tr("比較の種類を選んでください。", "Choose the kind of comparison."))
        src = rbridge.aov_both_code(rows, cols, spec, kind, adjust, levels.index(control), conf)
        return {"code": src, "data": data, "labels": labels, "needs": "emmeans", "by": by, "model": "aov"}
    formula = ("value ~ rowf * colf + (1 | subject) + (1 | subject:rowf) + (1 | subject:colf)" if design == "both_within"
               else "value ~ rowf * colf + (1 | subject)")
    src = rbridge.mixed_code(formula, {"rowf": rows, "colf": cols}, spec, kind, adjust, levels.index(control), conf, ddf_of(opt))
    return {"code": src, "data": data, "labels": labels, "needs": "mixed", "by": by, "model": "lmer"}


def job_var_test(x, y) -> dict:
    data = pd.DataFrame({"value": list(x) + list(y), "g": ["a"] * len(x) + ["b"] * len(y)})
    return {"code": rbridge.VAR_TEST, "data": data, "labels": {}, "needs": "base"}


def run(job: dict):
    rbridge.need(job["needs"])
    return rbridge.run(job["code"], job["data"])


# --------------------------------------------------------------------------- reading the answers
def pairs(rows: list[dict], labels: dict, by: str | None = None) -> list[dict]:
    """emmeans contrasts ("c0 - c1") as {where, a, b, diff, lo, hi, p, df}."""
    out = []
    for r in rows:
        a, b = [s.strip() for s in r["contrast"].split(" - ")]
        out.append({"where": labels[r[by]] if by else None, "a": labels[a], "b": labels[b], "diff": r["estimate"],
                    "lo": r.get("lower.CL"), "hi": r.get("upper.CL"), "p": r["p.value"], "df": r.get("df")})
    return out


def mixed_sections(out: dict, term_names: dict[str, str], n_missing: int) -> list[dict]:
    """The mixed-model results as result sections."""
    item, val = tr("項目", "Item"), tr("値", "Value")
    P = tr("P 値", "P value")
    fixed = []
    for a in out["anova"]:
        p = a["Pr(>F)"]
        fixed.append([term_names.get(a["term"], a["term"]), p, stars(p), yes_no(p < 0.05), f"F ({a['NumDF']:.4g}, {a['DenDF']:.4g}) = {a['F value']:.4g}"])
    rand = []
    for v in out["varcorr"]:
        name = {"subject": tr("個体", "Subject"), "subject:rowf": tr("個体 x 行の要因", "Subject x Row Factor"),
                "subject:colf": tr("個体 x 列の要因", "Subject x Column Factor"), "Residual": tr("残差", "Residual")}.get(v["grp"], v["grp"])
        rand.append([name, v["sdcor"], v["vcov"]])
    lrt = [r for r in out["ranova"] if r.get("LRT") is not None]
    sections = [
        section(tr("固定効果(タイプ III)", "Fixed effects (type III)"), [tr("要因", "Effect"), P, tr("P 値の要約", "P value summary"),
                                                                tr("統計的に有意 (P < 0.05)?", "Statistically significant (P < 0.05)?"), "F (DFn, DFd)"], fixed),
        section(tr("変量効果", "Random effects"), ["", "SD", tr("分散", "Variance")], rand),
    ]
    if lrt:
        r = next((x for x in lrt if "(1 | subject)" == str(x.get("_row", "")).strip()), lrt[0])
        sections.append(section(tr("対応づけは有効だったか", "Was the matching effective?"), [item, val], [
            [tr("カイ二乗, df", "Chi-square, df"), f"{r['LRT']:.4g}, {int(r['Df'])}"], [P, r["Pr(>Chisq)"]], [tr("P 値の要約", "P value summary"), stars(r["Pr(>Chisq)"])],
            [tr("対応づけは有意に有効 (P < 0.05)?", "Is there significant matching (P < 0.05)?"), yes_no(r["Pr(>Chisq)"] < 0.05)]]))
    sections.append(section(tr("データの要約", "Data summary"), [item, val], [
        [tr("値の数", "Number of values"), out["nobs"]], [tr("個体の数", "Number of subjects"), out["nsubj"]], [tr("欠損値の数", "Number of missing values"), n_missing]]))
    return sections


def adjust_pairs(found: list[dict], method: str, alpha: float, by_family: bool) -> None:
    """Add p_adj to comparisons whose P values came uncorrected from R (Bonferroni, Šidák, ...)."""
    groups = {}
    for r in found:
        groups.setdefault(r["where"] if by_family else None, []).append(r)
    for fam in groups.values():
        adj, _ = mc.adjust([r["p"] for r in fam], method, alpha)
        for r, p in zip(fam, adj):
            r["p_adj"] = float(p)


MIXED_NOTE_BOTH = (
    "欠損値があるため、反復測定の分散分析のかわりに混合効果モデルをあてはめています(行と列の要因は固定効果。個体、個体 x 行、個体 x 列が変量効果。REML)。"
    "固定効果の検定はタイプ III で、分母の自由度は Satterthwaite の方法です。変量効果の分散がすべて正なら、欠損がないときは反復測定の分散分析と同じ結果になるモデルです。",
    "Because values are missing, a mixed-effects model is fitted instead of repeated measures ANOVA (row and column factors fixed; subject, subject x row and subject x column random; REML). "
    "Fixed effects are tested with Type III tests and Satterthwaite's denominator degrees of freedom. When all variance components are positive, this model gives the repeated measures ANOVA results for complete data.")

MIXED_NOTE = (
    "欠損値があるため、反復測定の分散分析のかわりに混合効果モデルをあてはめています(処置は固定効果、個体は変量効果、複合対称、REML)。"
    "固定効果の検定はタイプ III で、分母の自由度は Satterthwaite の方法です。"
    "欠損が完全に無作為に生じている場合にだけ妥当です。",
    "Because values are missing, a mixed-effects model is fitted instead of repeated measures ANOVA (fixed treatment effects, random subjects, compound symmetry, REML). "
    "Fixed effects are tested with Type III tests and Satterthwaite's denominator degrees of freedom. "
    "The model is valid only if values are missing completely at random.")
