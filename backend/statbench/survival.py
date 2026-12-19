"""Survival tables: Kaplan-Meier curves and their comparison.

Table layout: X = elapsed time, one subject per row; in the column of the subject's
group, 1 = death / event and 0 = censored (the codes can be changed). Rows with X <= 0 and other
codes are ignored.

Libraries: scikit-survival (Kaplan-Meier with the log-log ("asymmetrical") CI),
statsmodels (Greenwood SE, log-rank and Gehan-Breslow-Wilcoxon tests, Cox regression, median).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from sksurv.nonparametric import kaplan_meier_estimator
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from .column import conf_of, pct, yes_no
from .lang import tr
from .result import lib, section, stars
from .tables import TableError, _num

REFS = {
    "km": "Kaplan EL, Meier P (1958) Nonparametric estimation from incomplete observations. J Am Stat Assoc 53:457-481.",
    "greenwood": "Greenwood M (1926) The natural duration of cancer. Reports on Public Health and Medical Subjects 33:1-26. HMSO, London.",
    "loglog": "Kalbfleisch JD, Prentice RL (2002) The Statistical Analysis of Failure Time Data, 2nd ed. Wiley, Hoboken.",
    "logrank": "Mantel N (1966) Evaluation of survival data and two new rank order statistics arising in its consideration. Cancer Chemother Rep 50:163-170.",
    "gehan": "Gehan EA (1965) A generalized Wilcoxon test for comparing arbitrarily singly-censored samples. Biometrika 52:203-223.",
    "breslow": "Breslow N (1970) A generalized Kruskal-Wallis test for comparing K samples subject to unequal patterns of censorship. Biometrika 57:579-594.",
    "cox": "Cox DR (1972) Regression models and life-tables. J R Stat Soc B 34:187-220.",
    "brookmeyer": "Brookmeyer R, Crowley J (1982) A confidence interval for the median survival time. Biometrics 38:29-41.",
    "sksurv": "Pölsterl S (2020) scikit-survival: a library for time-to-event analysis built on top of scikit-learn. J Mach Learn Res 21(212):1-6.",
}


def subjects(table: dict, opt: dict | None = None) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """{group: (times, event flags)} and the number of rows ignored (X <= 0 or missing, or another code)."""
    opt = opt or {}
    ev_code = _num(opt.get("event_code", 1))
    ce_code = _num(opt.get("censor_code", 0))
    if ev_code is None or ce_code is None or ev_code == ce_code:
        raise TableError(tr("死亡(イベント)と打ち切りのコードは、異なる数にしてください。", "The codes for death/event and censored must be two different numbers."))
    groups = [str(g) for g in table.get("groups", [])]
    labels = table.get("rowLabels") or []
    out = {g: ([], []) for g in groups}
    ignored = 0
    for i, row in enumerate(table.get("values", [])):
        x = _num(labels[i]) if i < len(labels) else None
        for j, g in enumerate(groups):
            cell = row[j] if j < len(row) else []
            raw = cell[0] if cell else None
            if raw is None or str(raw).strip() == "":
                continue
            if str(raw).strip().endswith("*"):
                ignored += 1
                continue
            y = _num(raw)
            if x is None or x <= 0 or y not in (ev_code, ce_code):
                ignored += 1
                continue
            out[g][0].append(x)
            out[g][1].append(y == ev_code)
    data = {g: (np.array(t, float), np.array(e, bool)) for g, (t, e) in out.items() if t}
    if not data:
        raise TableError(tr("データがありません。X に時間(0 より大)、各群の列に 1(死亡/イベント)か 0(打ち切り)を入れてください。",
                            "There are no data. Enter the time (> 0) as X and 1 (death/event) or 0 (censored) in the column of each group."))
    return data, ignored


def km(times: np.ndarray, events: np.ndarray, conf: float = 0.95):
    """Kaplan-Meier steps: (time, survival, lower, upper) at each distinct time, starting at (0, 1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t, s, ci = kaplan_meier_estimator(events, times, conf_level=conf, conf_type="log-log")
    lo, hi = ci[0].astype(float), ci[1].astype(float)
    zero = s <= 0
    lo[zero], hi[zero] = np.nan, np.nan
    return np.r_[0.0, t], np.r_[1.0, s], np.r_[1.0, lo], np.r_[1.0, hi]



def _flat_at_half(sf, m):
    """The median when the Kaplan-Meier curve is horizontal at exactly 50%. Returns (median, open_ended).
    The average of the first and last
    times at which survival is 50% (Machin's suggestion; R survfit does the same). statsmodels returns the end of
    the flat part instead. When the curve stays at 50% until the end of follow-up, the median is the time at which
    it reached 50%, as R survfit reports it (statsmodels returns none); open_ended is then True, because the true
    median may be later."""
    prob, times = np.asarray(sf.surv_prob, float), np.asarray(sf.surv_times, float)
    at = np.flatnonzero(np.isclose(prob, 0.5, rtol=0, atol=1e-12))
    if at.size and at[0] + 1 < len(times):
        return float((times[at[0]] + times[at[0] + 1]) / 2), False
    if at.size:
        return float(times[at[0]]), True
    return m, False


def _upper_limit(sf, hi):
    """The upper confidence limit of the median as R survfit reports it: where survival has dropped to 0 the
    confidence band of the curve cannot be computed, so a limit that statsmodels places at that time is undefined."""
    prob, times = np.asarray(sf.surv_prob, float), np.asarray(sf.surv_times, float)
    if hi is not None and np.isfinite(hi) and len(times) and prob[-1] <= 0 and float(hi) >= times[-1]:
        return None
    return hi


def survival(table: dict, opt: dict) -> dict:
    data, ignored = subjects(table, opt)
    conf = conf_of(opt)
    percent = opt.get("tabulate", "percent") == "percent"
    scale, unit = (100, "%") if percent else (1, "")
    names = list(data)
    item, val = tr("項目", "Item"), tr("値", "Value")
    P = tr("P 値", "P value")
    notes, methods, keys = [], [], ["km", "greenwood", "loglog", "sksurv"]
    sections = []

    # ---------------------------------------------------------------- comparison
    if len(names) >= 2:
        t_all = np.concatenate([data[g][0] for g in names])
        e_all = np.concatenate([data[g][1] for g in names]).astype(float)
        g_all = np.concatenate([np.full(len(data[g][0]), k) for k, g in enumerate(names)])
        k = len(names)
        sig = tr("生存曲線に有意差あり?", "Are the survival curves sig different?")
        for key, wt, ja, en in (("logrank", None, "Log-rank (Mantel-Cox) 検定", "Log-rank (Mantel-Cox) test"),
                                ("gehan", "gb", "Gehan-Breslow-Wilcoxon 検定", "Gehan-Breslow-Wilcoxon test")):
            if key not in (opt.get("tests") or ["logrank", "gehan"]):
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                chi2, p = survdiff(t_all, e_all, g_all, weight_type=wt)
            sections.append(section(tr(ja, en), [item, val], [
                [tr("χ²", "Chi square"), float(chi2)], ["df", k - 1], [P, float(p)], [tr("P 値の要約", "P value summary"), stars(p)], [sig, yes_no(p < 0.05)]]))
            methods.append(f"statsmodels.duration.survfunc.survdiff(weight_type={wt!r}) — {lib('statsmodels')}")
            keys += ["logrank"] if wt is None else ["gehan", "breslow"]
        if k > 2:
            notes.append(tr("3 群以上の log-rank 検定は行列の形の統計量です(SPSS・SAS と同じ方式)。傾向の log-rank 検定は Python のライブラリにないため、行っていません。",
                            "With three or more groups the log-rank statistic is the matrix form (the same method as SPSS and SAS). The log-rank test for trend is not in any Python library and is not done."))
            compare = opt.get("compare", "none")  # pairwise log-rank tests after the overall test
            if compare != "none":
                from itertools import combinations
                from . import mc
                control = opt.get("control") if opt.get("control") in names else names[0]
                pairs = list(combinations(names, 2)) if compare == "all" else [(g, control) for g in names if g != control]
                method = opt.get("method") or "holm-sidak"
                alpha = float(opt.get("alpha") or 0.05)
                raw = []
                for ga, gb in pairs:
                    tt = np.r_[data[ga][0], data[gb][0]]
                    ee = np.r_[data[ga][1], data[gb][1]].astype(float)
                    gg = np.r_[np.zeros(len(data[ga][0])), np.ones(len(data[gb][0]))]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        c2, pp = survdiff(tt, ee, gg)
                    raw.append((float(c2), float(pp)))
                adj, _ = mc.adjust([p_ for _, p_ in raw], method, alpha)
                fdr = method.startswith("fdr_")
                rows_mc = [[f"{ga} vs. {gb}", c2, p_, float(a_), stars(a_) if not fdr else "", yes_no(a_ < alpha)]
                           for (ga, gb), (c2, p_), a_ in zip(pairs, raw, adj)]
                s_mc = section(tr("対比較(log-rank 検定)", "Multiple comparisons (log-rank tests)"),
                               [tr("比較", "Comparison"), tr("χ²", "Chi square"), tr("個別の P 値", "Individual P value"),
                                tr("q 値", "q value") if fdr else (tr("個別の P 値", "Individual P value") if method == "lsd" else tr("補正後 P 値", "Adjusted P value")),
                                tr("要約", "Summary"), tr("発見?", "Discovery?") if fdr else tr("有意?", "Significant?")], rows_mc)
                s_mc["tab"] = tr("多重比較", "Multiple comparisons")
                sections.append(s_mc)
                notes.append(tr(f"群の組ごとに log-rank 検定を行い、{mc.CORRECTIONS[method][1]} で補正しています(既定は Holm-Šídák)。",
                                f"A log-rank test was run for each pair of groups and corrected by {mc.CORRECTIONS[method][2]} (Holm-Šídák by default)."))
                methods.append(f"statsmodels survdiff per pair + multipletests — {lib('statsmodels')}")

    # ---------------------------------------------------------------- medians, hazard ratio
    med_rows = []
    medians = {}
    for g in names:
        t, e = data[g]
        sf = SurvfuncRight(t, e.astype(float))
        m = sf.quantile(0.5)
        m = float(m) if m is not None and np.isfinite(m) else None
        m, open_ended = _flat_at_half(sf, m)
        medians[g] = m
        if open_ended:
            notes.append(tr(f"「{g}」: 生存率が 50% ちょうどのまま追跡が終わっています。中央値は 50% に達した時刻(R の survfit と同じ)で、本当の中央値はこの値以上の可能性があります。",
                            f"\"{g}\": survival is exactly 50% at the end of follow-up. The median shown is the time at which it reached 50% (as R survfit reports); the true median may be later."))
        try:  # Brookmeyer-Crowley interval with the complementary log-log transform
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lo_m, hi_m = sf.quantile_ci(0.5, alpha=1 - conf, method="cloglog")
            hi_m = _upper_limit(sf, hi_m)
            # no lower limit can be computed (R survfit: NA): "undefined", not 0
            lo_m = float(lo_m) if lo_m is not None and np.isfinite(lo_m) else tr("未定義", "Undefined")
            hi_m = float(hi_m) if hi_m is not None and np.isfinite(hi_m) else tr("+∞(未定義)", "+infinity (undefined)")
        except Exception:  # noqa: BLE001
            lo_m = hi_m = None
        med_rows.append([g, m if m is not None else tr("未定義", "Undefined"), lo_m, hi_m])
    sections.append(section(tr("生存期間の中央値", "Median survival"), ["", tr("中央値", "Median survival"),
                                                                  tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")], med_rows))
    methods.append(f"statsmodels.duration.survfunc.SurvfuncRight.quantile(0.5), quantile_ci(method='cloglog') — {lib('statsmodels')}")
    keys.append("brookmeyer")
    if any(m is None for m in medians.values()):
        notes.append(tr("生存率が 50% を下回らない群の中央値は「未定義」です。", "The median is undefined for a group whose survival never drops below 50%."))
    if len(names) == 2:
        a, b = names
        if medians[a] and medians[b]:
            sections.append(section(tr("中央値の比", "Ratio of median survival"), [item, val], [[tr(f"比 ({a} / {b})", f"Ratio ({a} / {b})"), medians[a] / medians[b]],
                                                                                              [tr(f"逆数 ({b} / {a})", f"Reciprocal ({b} / {a})"), medians[b] / medians[a]]]))
        t_all = np.r_[data[a][0], data[b][0]]
        e_all = np.r_[data[a][1], data[b][1]].astype(float)
        x = np.r_[np.zeros(len(data[a][0])), np.ones(len(data[b][0]))][:, None]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = PHReg(t_all, x, status=e_all, ties="breslow").fit()
            z = float(np.exp(-fit.params[0]))  # a relative to b
            ci = np.exp(-fit.conf_int(alpha=1 - conf)[0])[::-1]
            sections.append(section(tr("ハザード比(Cox 比例ハザードモデル)", "Hazard Ratio (Cox proportional hazards)"),
                                    ["", tr("比", "Ratio"), tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")], [
                [f"{a} / {b}", z, float(ci[0]), float(ci[1])], [f"{b} / {a}", 1 / z, 1 / float(ci[1]), 1 / float(ci[0])]]))
            methods.append(f"statsmodels.duration.hazard_regression.PHReg(ties='breslow') — {lib('statsmodels')}")
            keys.append("cox")
            notes.append(tr("ハザード比は Cox 比例ハザードモデル(同順位は Breslow 法、R の coxph(ties='breslow') と同じ)で求めています。O/E から計算する Mantel-Haenszel 法と log-rank 法のハザード比は Python のライブラリにありません。値は通常ごく近くなります。",
                            "The hazard ratio comes from a Cox proportional hazards model (Breslow ties, as R coxph(ties='breslow')). The ratios computed from observed/expected counts (Mantel-Haenszel and log-rank methods) are not in any Python library; the values are usually very close."))
        except Exception:  # e.g. no events in one group
            notes.append(tr("ハザード比は計算できませんでした(一方の群にイベントがない場合など)。", "The hazard ratio could not be computed (for example, a group has no events)."))

    # ---------------------------------------------------------------- tables of the curves
    tab_s = tr("生存率", "Survival proportions")
    tab_n = tr("リスク集合の大きさ", "Number at risk")
    lo_h, hi_h = tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")
    head = tr("生存率 (%)", "Percent survival") if percent else tr("生存率", "Fraction survival")
    all_times = np.unique(np.concatenate([data[g][0] for g in names]))
    risk_rows = [[float(t)] + [int((data[g][0] >= t).sum()) for g in names] for t in all_times]
    for g in names:
        t, e = data[g]
        tt, s, lo, hi = km(t, e, conf)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sf = SurvfuncRight(t, e.astype(float))
        # Greenwood SE at each step; between event times the curve, and so its SE, stays the same
        et, ese = np.asarray(sf.surv_times, float), np.asarray(sf.surv_prob_se, float)
        idx = np.searchsorted(et, tt, side="right") - 1
        se = np.where(idx >= 0, ese[np.clip(idx, 0, None)] if len(ese) else np.nan, 0.0)
        rows = [[float(x), sv * scale, None if not np.isfinite(l_) else l_ * scale, None if not np.isfinite(h_) else h_ * scale,
                 float(e_) * scale if np.isfinite(e_) else None]
                for x, sv, l_, h_, e_ in zip(tt, s, lo, hi, se)]
        s_ = section(g, [tr("時間", "Time"), head, lo_h, hi_h, tr("標準誤差", "SE")], rows)
        s_["tab"] = tab_s
        sections.append(s_)
    s_ = section(tab_n, [tr("時間", "Time"), *names], risk_rows)
    s_["tab"] = tab_n
    sections.append(s_)
    methods.append(f"sksurv.nonparametric.kaplan_meier_estimator(conf_type='log-log') — {lib('scikit-survival')}")
    methods.append(f"Greenwood SE: statsmodels.duration.survfunc.SurvfuncRight.surv_prob_se — {lib('statsmodels')}")
    notes.append(tr("生存率の信頼区間は log-log 変換による非対称の区間です(R の survfit(conf.type='log-log') と同じ)。標準誤差は Greenwood の式です。",
                    "The CIs of the survival fractions are asymmetrical, from the log-log transform (same as R survfit(conf.type='log-log')). SEs use Greenwood's formula."))

    n_rows = [[g, len(data[g][0]), int(data[g][1].sum()), int((~data[g][1]).sum())] for g in names]
    sections.append(section(tr("解析したデータ", "Data analyzed"), ["", tr("被験者の数", "Number of subjects"), tr("死亡 / イベント", "Deaths/events"), tr("打ち切り", "Censored")], n_rows))
    if ignored:
        notes.append(tr(f"{ignored} 個の値を除きました(X が 0 以下か空、除外した値、または死亡・打ち切りのどちらのコードでもない値)。",
                        f"{ignored} value(s) were ignored (X is zero, negative or blank, the value is excluded, or it is neither the death nor the censored code)."))
    return {"title": tr("生存曲線", "Survival curve"), "sections": sections, "notes": notes, "methods": methods,
            "references": [REFS[k] for k in dict.fromkeys(keys) if k in REFS]}
