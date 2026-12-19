"""Survival tables with competing risks: cumulative incidence of each type of event.

Table layout: the ordinary Survival table (X = elapsed time, one subject per row, a code in the
column of the subject's group). Here the code is 0 = censored (the code can be changed) and
1, 2, 3 ... = the type of the event. Rows with X <= 0 and codes that are not whole positive numbers
are ignored.

Library: scikit-survival, sksurv.nonparametric.cumulative_incidence_competing_risks (the
Aalen-Johansen estimate; pointwise log-log confidence intervals from the variance estimator chosen).
No test between groups is done: Gray's test and Fine-Gray regression are not in any installed Python
library.
"""
from __future__ import annotations

import warnings

import numpy as np
from sksurv.nonparametric import cumulative_incidence_competing_risks, kaplan_meier_estimator

from .column import conf_of, pct
from .lang import tr
from .result import lib, section
from .tables import TableError, _num

REFS = {
    "kp": "Kalbfleisch JD, Prentice RL (2002) The Statistical Analysis of Failure Time Data, 2nd ed. Wiley, Hoboken (chapter 8, competing risks).",
    "aj": "Aalen OO, Johansen S (1978) An empirical transition matrix for non-homogeneous Markov chains based on censored observations. Scand J Stat 5:141-150.",
    "aalen": "Aalen O (1978) Nonparametric estimation of partial transition probabilities in multiple decrement models. Ann Stat 6:534-545.",
    "pintilie": "Pintilie M (2006) Competing Risks: A Practical Perspective. Wiley, Chichester (equation 4.5).",
    "dinse": "Dinse GE, Larson MG (1986) A note on semi-Markov models for partially censored data. Biometrika 73:379-386.",
    "sksurv": "Pölsterl S (2020) scikit-survival: a library for time-to-event analysis built on top of scikit-learn. J Mach Learn Res 21(212):1-6.",
}
VAR_TYPES = ("Aalen", "Dinse", "Dinse_Approx")


def subjects(table: dict, opt: dict | None = None) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], int]:
    """{group: (times, codes)} with code 0 = censored and 1, 2, ... = the event types as entered,
    and the number of values ignored (X <= 0 or missing, excluded, or a code that is not a whole positive number)."""
    opt = opt or {}
    ce = _num(opt.get("censor_code", 0))
    if ce is None:
        raise TableError(tr("打ち切りのコードを数で指定してください。", "Give the code of censored subjects as a number."))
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
            if x is None or x <= 0 or y is None or (y != ce and (y < 1 or y != int(y))):
                ignored += 1
                continue
            out[g][0].append(x)
            out[g][1].append(0 if y == ce else int(y))
    data = {g: (np.array(t, float), np.array(e, int)) for g, (t, e) in out.items() if t}
    if not data:
        raise TableError(tr("データがありません。X に時間(0 より大)、各群の列に 0(打ち切り)か 1, 2, …(イベントの種類)を入れてください。",
                            "There are no data. Enter the time (> 0) as X and 0 (censored) or 1, 2, ... (the type of event) in the column of each group."))
    return data, ignored


def type_names(opt: dict, types: list[int]) -> dict[int, str]:
    """Names of the event types: as entered ({"1": "Relapse", ...}), otherwise "Event 1" ..."""
    given = opt.get("event_names") or {}
    out = {}
    for c in types:
        name = given.get(str(c), given.get(c)) if isinstance(given, dict) else None
        out[c] = str(name).strip() if name not in (None, "") and str(name).strip() else tr(f"イベント {c}", f"Event {c}")
    return out


def estimate(times: np.ndarray, codes: np.ndarray, conf: float = 0.95, ci: bool = True, var_type: str = "Aalen") -> dict:
    """Cumulative incidence curves of one group.

    Returns {"time", "types" (the codes present, ascending), "total" (any event), "cif" {code: curve},
    "lo"/"hi" {code or "total": limits or None}, "ci_failed"}; every curve starts at time 0 with 0.
    The library wants the risks numbered 1..k without gaps, so the codes present are renumbered for the call."""
    present = sorted(int(c) for c in np.unique(codes) if c > 0)
    if not present:
        return {"time": np.r_[0.0, np.unique(times)], "types": [], "total": None, "cif": {}, "lo": {}, "hi": {}, "ci_failed": False}
    renum = np.zeros(len(codes), int)
    for k, c in enumerate(present):
        renum[codes == c] = k + 1
    lo, hi, failed = {}, {}, False
    if len(present) == 1:
        # one type of event only: nothing competes, the cumulative incidence is 1 - Kaplan-Meier (the library's
        # competing-risks function does not accept a single risk), with the log-log interval of the Kaplan-Meier estimate
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if ci:
                t, s, km_ci = kaplan_meier_estimator(renum > 0, times, conf_level=conf, conf_type="log-log")
                l_, h_ = 1.0 - km_ci[1].astype(float), 1.0 - km_ci[0].astype(float)
                edge = (s <= 0) | (s >= 1)
                l_[edge], h_[edge] = np.nan, np.nan
                lo = {present[0]: np.r_[np.nan, l_], "total": np.r_[np.nan, l_]}
                hi = {present[0]: np.r_[np.nan, h_], "total": np.r_[np.nan, h_]}
            else:
                t, s = kaplan_meier_estimator(renum > 0, times)
        inc = np.r_[0.0, 1.0 - s]
        return {"time": np.r_[0.0, t], "types": present, "total": inc, "cif": {present[0]: inc}, "lo": lo, "hi": hi, "ci_failed": False, "single": True}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if ci:
            t, inc, band = cumulative_incidence_competing_risks(renum, times, conf_level=conf, conf_type="log-log", var_type=var_type)
        else:
            t, inc = cumulative_incidence_competing_risks(renum, times)
            band = None
    if band is not None:
        band = np.asarray(band, float)
        # a variance that cannot be computed (the Dinse-Larson estimators divide by zero when the last subject at risk
        # has an event) comes back as limits equal to the estimate: no interval is reported then
        failed = any(issubclass(w.category, RuntimeWarning) for w in caught) or not np.all(np.isfinite(band[1:]))
        if not failed:
            for k, c in enumerate(present):
                l_, h_ = band[k + 1, 0].copy(), band[k + 1, 1].copy()
                zero = inc[k + 1] <= 0  # before the first event of this type there is no interval
                l_[zero], h_[zero] = np.nan, np.nan
                lo[c], hi[c] = np.r_[np.nan, l_], np.r_[np.nan, h_]
        # any event: 1 - Kaplan-Meier of event-free survival, with its log-log interval at the level asked for
        # (the library's own "total" interval is always 95%)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _t, s, km_ci = kaplan_meier_estimator(renum > 0, times, conf_level=conf, conf_type="log-log")
        l_, h_ = 1.0 - km_ci[1].astype(float), 1.0 - km_ci[0].astype(float)
        edge = (s <= 0) | (s >= 1)
        l_[edge], h_[edge] = np.nan, np.nan
        lo["total"], hi["total"] = np.r_[np.nan, l_], np.r_[np.nan, h_]
    return {"time": np.r_[0.0, t], "types": present, "total": np.r_[0.0, inc[0]],
            "cif": {c: np.r_[0.0, inc[k + 1]] for k, c in enumerate(present)}, "lo": lo, "hi": hi, "ci_failed": failed}


def cumulative_incidence(table: dict, opt: dict) -> dict:
    data, ignored = subjects(table, opt)
    conf = conf_of(opt)
    want_ci = opt.get("ci", "log-log") != "none"
    var_type = opt.get("var_type") if opt.get("var_type") in VAR_TYPES else "Aalen"
    show_total = opt.get("total", True) is not False
    percent = opt.get("tabulate", "percent") == "percent"
    scale = 100 if percent else 1
    names = list(data)
    types = sorted({int(c) for g in names for c in np.unique(data[g][1]) if c > 0})
    if not types:
        raise TableError(tr("イベントが 1 つもありません(すべて打ち切り)。", "There are no events (every subject is censored)."))
    label = type_names(opt, types)
    any_label = tr("いずれかのイベント", "Any event")
    head = tr("累積発生率 (%)", "Cumulative incidence (%)") if percent else tr("累積発生率", "Cumulative incidence")
    lo_h, hi_h = tr(f"{pct(conf)} CI 下限", f"{pct(conf)} CI, lower"), tr(f"{pct(conf)} CI 上限", f"{pct(conf)} CI, upper")
    tab_c = tr("累積発生率の曲線", "Cumulative incidence curves")
    notes, sections, curve_sections, curves, end_rows = [], [], [], [], []
    styles = ["-", "--", ":", "-."]

    def num(v):
        return None if v is None or not np.isfinite(v) else float(v) * scale

    for gi, g in enumerate(names):
        t, e = data[g]
        est = estimate(t, e, conf, want_ci, var_type)
        if est["ci_failed"]:
            notes.append(tr(f"「{g}」: 選んだ分散の推定法({var_type})では信頼区間を計算できませんでした(リスク集合の最後の 1 人がイベントのとき、この式は 0 で割ることになります)。Aalen の方法を選んでください。",
                            f"\"{g}\": the confidence intervals could not be computed with the variance estimator chosen ({var_type}): its formula divides by zero when the last subject at risk has an event. Choose Aalen's estimator."))
        absent = [label[c] for c in types if c not in est["types"]]
        if absent and est["types"]:
            notes.append(tr(f"「{g}」: {', '.join(absent)} は 1 件もありません(累積発生率は 0)。", f"\"{g}\": no events of type {', '.join(absent)} (cumulative incidence 0)."))
        if est.get("single") and len(types) > 1:
            notes.append(tr(f"「{g}」: イベントが 1 種類だけなので、累積発生率は 1 − Kaplan-Meier です(信頼区間は Kaplan-Meier 推定の log-log 区間)。",
                            f"\"{g}\": only one type of event, so the cumulative incidence is 1 - Kaplan-Meier (its interval is the log-log interval of the Kaplan-Meier estimate)."))
        if not est["types"]:
            notes.append(tr(f"「{g}」: イベントが 1 件もないため、曲線はありません。", f"\"{g}\": no events, so there are no curves."))
            continue
        tt = est["time"]
        todo = [(c, label[c], est["cif"][c], est["lo"].get(c), est["hi"].get(c)) for c in est["types"]]
        if show_total and len(types) > 1:
            todo.append(("total", any_label, est["total"], est["lo"].get("total"), est["hi"].get("total")))
        for c, name, y, l_, h_ in todo:
            cols = [tr("時間", "Time"), head] + ([lo_h, hi_h] if want_ci else [])
            rows = [[float(x), num(v)] + ([num(l_[i]) if l_ is not None else None, num(h_[i]) if h_ is not None else None] if want_ci else [])
                    for i, (x, v) in enumerate(zip(tt, y))]
            s_ = section(f"{g}: {name}" if len(names) > 1 else name, cols, rows)
            s_["tab"] = tab_c
            curve_sections.append(s_)
            n_ev = int((e > 0).sum()) if c == "total" else int((e == c).sum())
            end_rows.append([g, name, n_ev, float(tt[-1]), num(y[-1])] + ([num(l_[-1]) if l_ is not None else None, num(h_[-1]) if h_ is not None else None] if want_ci else []))
            idx = types.index(c) if c != "total" else len(types)
            curve = {"name": f"{g}: {name}" if len(names) > 1 else name, "t": tt, "s": y,
                     # several groups: one colour per group and one line pattern per type of event; one group: one colour per type
                     "color": gi if len(names) > 1 else idx, "ls": styles[idx % len(styles)] if len(names) > 1 else "-"}
            if want_ci and l_ is not None and h_ is not None:
                curve["lo"], curve["hi"] = l_, h_
            curves.append(curve)
    if not curves:
        raise TableError(tr("イベントが 1 つもありません(すべて打ち切り)。", "There are no events (every subject is censored)."))
    end_cols = [tr("群", "Group"), tr("イベントの種類", "Type of event"), tr("イベントの数", "Number of events"), tr("最後の時刻", "Last time"), head] + ([lo_h, hi_h] if want_ci else [])
    sections.append(section(tr("追跡の最後の時刻での累積発生率", "Cumulative incidence at the end of follow-up"), end_cols, end_rows))
    count_rows = [[g, len(data[g][0]), *[int((data[g][1] == c).sum()) for c in types], int((data[g][1] == 0).sum())] for g in names]
    sections.append(section(tr("解析したデータ", "Data analyzed"), ["", tr("被験者の数", "Number of subjects"), *[label[c] for c in types], tr("打ち切り", "Censored")], count_rows))
    sections += curve_sections
    methods = [f"sksurv.nonparametric.cumulative_incidence_competing_risks(conf_type={'log-log' if want_ci else None!r}"
               + (f", var_type={var_type!r}, conf_level={conf:g}" if want_ci else "") + f") — {lib('scikit-survival')}"]
    if len(types) == 1:
        notes.append(tr("イベントの種類が 1 つだけです(競合リスクなし)。累積発生率は 1 − Kaplan-Meier で、信頼区間は Kaplan-Meier 推定の log-log 区間を 1 から引いたものです。",
                        "There is only one type of event (no competing risk). The cumulative incidence is 1 - Kaplan-Meier, and its interval is 1 minus the log-log interval of the Kaplan-Meier estimate."))
        methods = [f"sksurv.nonparametric.kaplan_meier_estimator(conf_type={'log-log' if want_ci else None!r}) — {lib('scikit-survival')}"]
    notes.append(tr("累積発生率は、ほかの種類のイベントを競合リスクとして扱う Aalen-Johansen 型の推定値です(scikit-survival)。「1 − Kaplan-Meier」(ほかのイベントを打ち切りとして扱う方法)とは違い、種類ごとの累積発生率の和が「いずれかのイベント」の累積発生率になります。",
                    "The cumulative incidence is the Aalen-Johansen type estimate, which treats the other types of event as competing risks (scikit-survival). Unlike 1 - Kaplan-Meier (which would treat the other events as censored), the incidences of the types add up to the incidence of any event."))
    refs_ = ["kp", "aj", "sksurv"]
    if want_ci:
        how = {"Aalen": tr("Aalen の分散推定(Pintilie 2006 の式 4.5)", "Aalen's variance estimator (equation 4.5 of Pintilie 2006)"),
               "Dinse": tr("Dinse と Larson の分散推定(1986、式 4 と 5)", "the variance estimator of Dinse and Larson (1986, equations 4 and 5)"),
               "Dinse_Approx": tr("Dinse と Larson の分散推定の近似(1986、式 6)", "the approximate variance estimator of Dinse and Larson (1986, equation 6)")}[var_type]
        notes.append(tr(f"信頼区間は各時刻ごとの区間で、log-log 変換による非対称の区間です。分散は {how} です。Aalen の方法は R の cmprsk::cuminc の分散に対応しますが、種類の違うイベントが同じ時刻に起きたとき、またリスク集合の最後の 1 人がイベントのときの最後の時刻では、値が少し違います(scikit-survival の文書にある差)。",
                        f"The confidence intervals are pointwise and asymmetrical (log-log transform); the variance is {how}. Aalen's estimator corresponds to the variance of R cmprsk::cuminc, but the values differ slightly after events of different types at the same time, and at the last time when the last subject at risk has an event (a difference documented by scikit-survival)."))
        refs_ += ["aalen", "pintilie"] if var_type == "Aalen" else ["dinse"]
        if show_total and len(types) > 1:
            notes.append(tr("「いずれかのイベント」の信頼区間は、イベントなしの生存率の Kaplan-Meier 推定の log-log 区間を 1 から引いたものです(kaplan_meier_estimator)。",
                            "The interval of \"Any event\" is 1 minus the log-log interval of the Kaplan-Meier estimate of event-free survival (kaplan_meier_estimator)."))
            methods.append(f"sksurv.nonparametric.kaplan_meier_estimator(conf_type='log-log') — {lib('scikit-survival')}")
    notes.append(tr("群の間の検定は行っていません。Gray の検定と Fine-Gray 回帰は、導入されている Python のライブラリにありません(R では cmprsk パッケージの cuminc と crr)。",
                    "No test between groups is done. Gray's test and Fine-Gray regression are not in any installed Python library (in R: cuminc and crr of the cmprsk package)."))
    if ignored:
        notes.append(tr(f"{ignored} 個の値を除きました(X が 0 以下か空、除外した値、または打ち切りのコードでも 1 以上の整数でもない値)。",
                        f"{ignored} value(s) were ignored (X is zero, negative or blank, the value is excluded, or it is neither the censored code nor a whole number of 1 or more)."))
    x_title = table.get("xTitle") or tr("時間", "Time")
    graph = {"table": {"type": "survcurves", "curves": curves, "xTitle": x_title, "groups": [], "nrep": 1, "rowLabels": [], "values": [],
                       "yTitles": [tr("累積発生率 (%)", "Cumulative incidence (%)"), tr("累積発生率", "Cumulative incidence")]},
             "spec": {"legend": True, "xLabel": x_title}}
    return {"title": tr("累積発生率(競合リスク)", "Cumulative incidence (competing risks)"), "sections": sections, "notes": notes, "methods": methods,
            "references": [REFS[k] for k in dict.fromkeys(refs_)], "graph": graph}
