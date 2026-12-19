"""Analyses of grouped tables: ordinary (not repeated-measures) two-way ANOVA.
Sums of squares and tests come from statsmodels."""
from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from . import mc, rbridge, rjobs
from .column import conf_of, flip, mc_section, mc_title, pairwise_estimates, pct, yes_no
from .lang import tr
from .result import lib, refs, section, stars
from .tables import TableError, to_long


def two_way_anova(table: dict, opt: dict) -> dict:
    df = to_long(table)
    if df.empty:
        raise TableError(tr("データがありません。", "There are no data."))
    typ = int(opt.get("ss_type", 3))
    if typ not in (2, 3):
        raise TableError(tr("平方和のタイプは II か III を選んでください。", "The sums of squares must be Type II or Type III."))
    row_ids = sorted(df["row"].unique())
    grp_ids = sorted(df["group_idx"].unique())
    row_name = {i: df.loc[df["row"] == i, "row_label"].iloc[0] or tr(f"行 {i + 1}", f"Row {i + 1}") for i in row_ids}
    grp_name = {j: df.loc[df["group_idx"] == j, "group"].iloc[0] for j in grp_ids}
    if len(row_ids) < 2 or len(grp_ids) < 2:
        raise TableError(tr("二元配置には 2 行以上・2 列以上が必要です。", "Two-way ANOVA needs at least two rows and two columns."))
    main_only = opt.get("model", "full") == "main"  # "Fit only main effects" (no interaction term)
    if main_only and opt.get("compare", "none") != "none":
        raise TableError(tr("主効果だけのモデルでは、まだ多重比較を使えません。多重比較は「なし」にしてください。",
                            "Multiple comparisons are not yet available with the main-effects-only model; choose no comparisons."))
    counts = df.groupby(["row", "group_idx"]).size().unstack(fill_value=0)
    if not main_only and (counts.reindex(index=row_ids, columns=grp_ids, fill_value=0) == 0).any().any():
        raise TableError(tr("値が 1 つもないセルがあります。空のセルがある二元配置は解析できません。",
                            "At least one cell has no values. Two-way ANOVA cannot be computed with an empty cell."))
    df = df.assign(
        A=pd.Categorical([f"r{i}" for i in df["row"]], categories=[f"r{i}" for i in row_ids]),
        B=pd.Categorical([f"g{j}" for j in df["group_idx"]], categories=[f"g{j}" for j in grp_ids]),
    )
    interaction = len(df) > len(row_ids) * len(grp_ids) and not main_only
    alpha = 1 - conf_of(opt)
    notes = []
    row_factor = opt.get("row_factor") or tr("行の要因", "Row Factor")
    col_factor = opt.get("col_factor") or tr("列の要因", "Column Factor")
    # centred on the grand mean: the ANOVA is unchanged, and a large common level of the values (10^12 + small
    # differences) no longer costs the effects their accuracy (as in one-way ANOVA)
    df = df.assign(centered=df["value"] - df["value"].mean())
    formula = "centered ~ C(A, Sum) * C(B, Sum)" if interaction else "centered ~ C(A, Sum) + C(B, Sum)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a rank-deficient design is refused just below
        model = smf.ols(formula, df).fit()
    if np.linalg.matrix_rank(model.model.exog) < model.model.exog.shape[1]:
        # only possible without the interaction term (every cell has values otherwise): rows and columns overlap completely
        raise TableError(tr("値のあるセルの並びでは、行の効果と列の効果を分けられません(行と列が完全に重なっている、または表が 2 つ以上のつながっていない部分に分かれている)。主効果だけのモデルでも解析できません。",
                            "With these filled cells the row effect and the column effect cannot be told apart (rows and columns are completely confounded, or the table falls into unconnected parts). "
                            "Even the main-effects-only model cannot be fitted."))
    aov = anova_lm(model, typ=typ)
    label = {"C(A, Sum):C(B, Sum)": tr("交互作用", "Interaction"), "C(A, Sum)": row_factor, "C(B, Sum)": col_factor,
             "Residual": tr("残差", "Residual")}
    order = ["C(A, Sum):C(B, Sum)", "C(A, Sum)", "C(B, Sum)"]
    res = aov.loc["Residual"]
    P, summ = tr("P 値", "P value"), tr("P 値の要約", "P value summary")
    total = float(model.centered_tss)
    src_rows, table_rows = [], []
    for k in order:
        if k not in aov.index:
            continue
        r = aov.loc[k]
        src_rows.append([label[k], 100 * r["sum_sq"] / total, r["PR(>F)"], stars(r["PR(>F)"]), yes_no(r["PR(>F)"] < 0.05)])
        table_rows.append([label[k], r["sum_sq"], r["df"], r["sum_sq"] / r["df"],
                           f"F ({int(r['df'])}, {int(res['df'])}) = {r['F']:.4g}", r["PR(>F)"]])
    table_rows.append([label["Residual"], res["sum_sq"], res["df"], res["sum_sq"] / res["df"] if res["df"] else None, None, None])
    eff_rows = []
    if opt.get("effect_sizes"):  # eta² = SS_effect / SS_total, partial eta² = SS_effect / (SS_effect + SS_error), f = sqrt(peta² / (1 - peta²))
        for k in order:
            if k in aov.index:
                ss = float(aov.loc[k, "sum_sq"])
                pe = ss / (ss + float(res["sum_sq"]))
                eff_rows.append([label[k], ss / total, pe, float(np.sqrt(pe / (1 - pe))) if pe < 1 else None])
    if main_only:
        notes.append(tr("主効果だけのモデル(交互作用の項なし)をあてはめています。交互作用がないと仮定できるときに使います。",
                        "A main-effects-only model (no interaction term) was fitted. Use it only when no interaction can be assumed."))
    elif not interaction:
        notes.append(tr("各セルの値が 1 つずつのため、交互作用なしのモデルであてはめています。",
                        "Each cell has a single value, so the model is fitted without the interaction."))
    notes.append(tr(f"平方和はタイプ {'III' if typ == 3 else 'II'} です。反復測定としては扱っていません。",
                    f"Sums of squares are Type {'III' if typ == 3 else 'II'}. The data are not treated as repeated measures."))
    item, val = tr("項目", "Item"), tr("値", "Value")
    sections = [
        section(tr("変動要因", "Source of Variation"), [tr("変動要因", "Source of Variation"), tr("全変動に占める割合 (%)", "% of total variation"), P, summ,
                                                       tr("有意?", "Significant?")], src_rows),
        section(tr("分散分析表", "ANOVA table"), ["", "SS", "DF", "MS", "F (DFn, DFd)", P], table_rows),
        section(tr("データの要約", "Data summary"), [item, val], [
            [tr("列(列の要因)の数", "Number of columns (Column Factor)"), len(grp_ids)],
            [tr("行(行の要因)の数", "Number of rows (Row Factor)"), len(row_ids)], [tr("値の数", "Number of values"), len(df)]]),
    ]
    if eff_rows:
        sections.append(section(tr("効果量", "Effect sizes"), [tr("変動要因", "Source of Variation"), "η²", tr("偏 η²", "Partial η²"), tr("Cohen の f", "Cohen's f")], eff_rows))
        notes.append(tr("η² = その要因の平方和 ÷ 全平方和、偏 η² = その要因の平方和 ÷(その要因 + 残差の平方和)、Cohen の f = √(偏 η² /(1 − 偏 η²))。",
                        "eta² = SS of the effect / SS total; partial eta² = SS of the effect / (SS of the effect + SS residual); Cohen's f = sqrt(partial eta² / (1 - partial eta²))."))
    methods = [f"statsmodels OLS + anova_lm(typ={typ}) — {lib('statsmodels')}"]
    ref = ["anova", "type3"]
    comps = []

    compare = opt.get("compare", "none")
    if compare != "none":
        method = opt.get("method") or "sidak"
        if method in ("tukey", "dunnett"):
            if opt.get("family_scope", "per") == "all":
                raise TableError(tr("Tukey / Dunnett は「行(列)ごとに 1 つのファミリー」のときに使えます。", "Tukey and Dunnett are available with one family per row (or column)."))
            if not interaction:
                raise TableError(tr("多重比較には各セルに 2 つ以上の値が必要です。", "Multiple comparisons need at least two values in each cell."))
            if method == "tukey" and opt.get("versus") == "control":
                raise TableError(tr("対照との比較には Dunnett(または Šidák など)を選んでください。", "Choose Dunnett (or Šídák etc.) to compare with a control."))
            job = rjobs.job_two_way_pairs(table, {**opt, "method": method})
            found = rjobs.pairs(rjobs.run(job), job["labels"], job["by"])
            conf_txt = pct(1 - alpha)
            where = tr("行", "Row") if compare == "within_rows" else tr("列", "Column")
            out_rows = [[f["where"], f"{f['a']} vs. {f['b']}", f["diff"], f["lo"], f["hi"], yes_no(f["p"] < alpha), stars(f["p"]), float(f["p"])] for f in found]
            if compare == "within_rows":
                comps = [{"row": f["where"], "a": f["a"], "b": f["b"], "p": float(f["p"])} for f in found]
            sections += mc_section(method, [where, mc_title(method), tr("平均の差", "Mean Diff."),
                                            tr(f"差の {conf_txt} CI 下限", f"{conf_txt} CI of diff., lower"),
                                            tr(f"差の {conf_txt} CI 上限", f"{conf_txt} CI of diff., upper"),
                                            tr("有意?", "Significant?"), tr("要約", "Summary"), tr("補正後 P 値", "Adjusted P Value")], out_rows, alpha,
                                   len({f["where"] for f in found}))
            notes.append(tr("多重比較の誤差分散は、交互作用ありのモデルの残差(全セルでプール)です。この多重比較は R の emmeans で計算しています。",
                            "Multiple comparisons use the residual of the model with interaction (pooled over all cells). They are computed by emmeans in R."))
            methods.append(f"R: emmeans::emmeans(lm(value ~ row * column)) + contrast(adjust = '{'tukey' if method == 'tukey' else 'mvt'}') — {rbridge.lib('emmeans', 'mvtnorm')}")
            ref += (["tukey"] if method == "tukey" else ["dunnett"]) + ["emmeans"]
        else:
            if method not in mc.CORRECTIONS:
                raise TableError(tr(
                    "未対応の多重比較の方法です。", "Unknown multiple comparisons method."))
            if not interaction:
                raise TableError(tr("多重比較には各セルに 2 つ以上の値が必要です。", "Multiple comparisons need at least two values in each cell."))
            scope = opt.get("family_scope", "per")
            df = df.assign(cell=pd.Categorical(
                [f"c{i}_{j}" for i, j in zip(df["row"], df["group_idx"])],
                categories=[f"c{i}_{j}" for i in row_ids for j in grp_ids]))
            cell_model = smf.ols("centered ~ C(cell)", df).fit()  # differences between cell means: unchanged by the centring

            def estimates(ci_alpha):
                return pairwise_estimates(cell_model, "C(cell)", None, ci_alpha)

            def get(table_, c1, c2):
                return table_.get((c1, c2)) or flip(table_[(c2, c1)])

            raw = estimates(None)
            families = []
            def level_pairs(ids, names_):
                if opt.get("versus") == "control":
                    ctrl = next((x for x in ids if names_[x] == opt.get("control")), ids[0])
                    return [(x, ctrl) for x in ids if x != ctrl]
                return list(combinations(ids, 2))

            if compare == "within_rows":
                for i in row_ids:
                    families.append([{"where": row_name[i], "row": row_name[i], "a": grp_name[j1], "b": grp_name[j2],
                                      "cells": (f"c{i}_{j1}", f"c{i}_{j2}")} for j1, j2 in level_pairs(grp_ids, grp_name)])
            else:
                for j in grp_ids:
                    families.append([{"where": grp_name[j], "group": grp_name[j], "a": row_name[i1], "b": row_name[i2],
                                      "cells": (f"c{i1}_{j}", f"c{i2}_{j}")} for i1, i2 in level_pairs(row_ids, row_name)])
            if scope == "all":
                families = [[c for fam in families for c in fam]]
            conf_txt = pct(1 - alpha)
            out_rows = []
            any_ci = True
            for fam in families:
                adj, ci_alpha = mc.adjust([get(raw, *c["cells"])["p"] for c in fam], method, alpha)
                est = estimates(ci_alpha) if ci_alpha else None
                any_ci = any_ci and ci_alpha is not None
                for c, p in zip(fam, adj):
                    e = get(est, *c["cells"]) if est else get(raw, *c["cells"])
                    out_rows.append([c["where"], f"{c['a']} vs. {c['b']}", e["diff"], e["lo"] if est else None, e["hi"] if est else None,
                                     yes_no(p < alpha), stars(p), float(p)])
                    if "row" in c:
                        comps.append({"row": c["row"], "a": c["a"], "b": c["b"], "p": float(p)})
            where = tr("行", "Row") if compare == "within_rows" else tr("列", "Column")
            sections += mc_section(method, [where, mc_title(method), tr("平均の差", "Mean Diff."),
                                            tr(f"差の {conf_txt} CI 下限", f"{conf_txt} CI of diff., lower"),
                                            tr(f"差の {conf_txt} CI 上限", f"{conf_txt} CI of diff., upper"),
                                            tr("有意?", "Significant?"), tr("要約", "Summary"), mc.p_header(method)], out_rows, alpha, len(families))
            notes.append(tr("多重比較の誤差分散は、交互作用ありのモデルの残差(全セルでプール)です。", "Multiple comparisons use the residual of the model with interaction (pooled over all cells)."))
            if not any_ci:
                notes.append(tr("この方法では、多重比較に対応する信頼区間は計算できません。", "This method has no matching simultaneous confidence intervals."))
            methods.append(f"statsmodels OLS (cell means model).t_test_pairwise + multipletests — {lib('statsmodels')}")
            ref += mc.references(method)

    return {"title": tr("通常の二元配置分散分析", "Ordinary two-way ANOVA"), "sections": sections, "notes": notes,
            "methods": methods, "references": refs(*ref), "comparisons": comps}
