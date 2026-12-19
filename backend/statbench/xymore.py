"""More XY analyses: area under curve; smooth, differentiate or integrate; fit
spline / LOWESS; Deming (Model II) linear regression; interpolate a standard curve; row means with
SD or SEM (also for Grouped tables).

scipy.integrate, scipy.signal.savgol_filter, scipy.interpolate, statsmodels lowess, scipy.odr, lmfit,
scipy.optimize.brentq.
"""
from __future__ import annotations

import warnings

import numpy as np
from lmfit import Model
from scipy import integrate, interpolate, odr, optimize, signal, stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from . import xy
from .column import conf_of, pct
from .lang import tr
from .result import lib, section
from .tables import TableError, _num, to_long

REFS = {
    "savgol": "Savitzky A, Golay MJE (1964) Smoothing and differentiation of data by simplified least squares procedures. Anal Chem 36:1627-1639.",
    "lowess": "Cleveland WS (1979) Robust locally weighted regression and smoothing scatterplots. J Am Stat Assoc 74:829-836.",
    "akima": "Akima H (1970) A new method of interpolation and smooth curve fitting based on local procedures. J ACM 17:589-602.",
    "deming": "Deming WE (1943) Statistical Adjustment of Data. Wiley, New York.",
    "linnet": "Linnet K (1993) Evaluation of regression procedures for methods comparison studies. Clin Chem 39:424-432.",
    "odr": "Boggs PT, Rogers JE (1990) Orthogonal distance regression. Contemp Math 112:183-194.",
}


def _means_by_x(table: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{data set: (sorted X, mean Y at each X)} of an XY table."""
    df = to_long(table)
    out = {}
    for g in [str(x) for x in table.get("groups", [])]:
        d = df[df["group"] == g]
        if d.empty:
            continue
        m = d.groupby("x")["value"].mean().sort_index()
        out[g] = (m.index.to_numpy(float), m.to_numpy(float))
    if not out:
        raise TableError(tr("データがありません。X 列に数値があるか確かめてください。", "There are no data. Check that the X column holds numbers."))
    return out


def _xy_table(x, ys: dict, x_title: str = "") -> dict:
    names = list(ys)
    return {"type": "xy", "groups": names, "nrep": 1, "xTitle": x_title, "rowLabels": [repr(float(v)) for v in x],
            "values": [[[("" if ys[g][i] is None or not np.isfinite(ys[g][i]) else repr(float(ys[g][i])))] for g in names] for i in range(len(x))]}


# ------------------------------------------------------------------------------ area under curve
def auc(table: dict, opt: dict) -> dict:
    data = _means_by_x(table)
    base = float(opt.get("baseline", 0) or 0)
    below = bool(opt.get("below"))
    try:
        min_frac = float(opt.get("min_height", 10)) / 100
    except (TypeError, ValueError):
        min_frac = 0.10
    item, val = tr("項目", "Item"), tr("値", "Value")
    sections, notes = [], []
    tot_rows = {k: [k] for k in (tr("全体の面積", "Total Area"), tr("ピークの面積の合計", "Total Peak Area"), tr("ピークの数", "Number of Peaks"))}
    names = list(data)
    for g, (x, y) in data.items():
        if len(x) < 2:
            raise TableError(tr(f"{g}: 2 点以上が必要です。", f"{g}: at least two points are needed."))
        h = y - base
        # split at the baseline crossings (linear interpolation between points)
        xs, hs = [x[0]], [h[0]]
        for i in range(1, len(x)):
            if h[i - 1] * h[i] < 0:
                lo_, hi_ = (i - 1, i) if h[i - 1] < h[i] else (i, i - 1)  # np.interp needs increasing h
                xc = float(np.interp(0.0, [h[lo_], h[hi_]], [x[lo_], x[hi_]]))
                xs.append(xc), hs.append(0.0)
            xs.append(x[i]), hs.append(h[i])
        xs, hs = np.array(xs), np.array(hs)
        thr = min_frac * (float(y.max()) - float(y.min()))
        # regions run from one point on the baseline to the next
        cut = [0] + [i for i in range(1, len(xs) - 1) if hs[i] == 0] + [len(xs) - 1]
        peaks = []
        for a, b in zip(cut[:-1], cut[1:]):
            seg_x, seg_h = xs[a:b + 1], hs[a:b + 1]
            if np.all(seg_h == 0):
                continue
            k = int(np.argmax(np.abs(seg_h)))
            if (seg_h[k] > 0 or below) and abs(seg_h[k]) >= thr:
                peaks.append([float(seg_x[0]), float(seg_x[-1]), float(seg_x[k]), float(seg_h[k] + base), float(integrate.trapezoid(seg_h, seg_x))])
        total = float(integrate.trapezoid(h, x))
        peak_total = float(sum(p[4] for p in peaks))
        for p in peaks:
            p.append(p[4] / peak_total if peak_total else None)
        tot_rows[tr("全体の面積", "Total Area")].append(total)
        tot_rows[tr("ピークの面積の合計", "Total Peak Area")].append(peak_total)
        tot_rows[tr("ピークの数", "Number of Peaks")].append(len(peaks))
        s = section(g, [tr("始まりの X", "Starting X"), tr("終わりの X", "Ending X"), tr("ピークの X", "Peak X"), tr("ピークの Y", "Peak Y"), tr("面積", "Area"), tr("全体に占める割合", "Fraction of total area")],
                    peaks or [[None] * 6])
        s["tab"] = tr("ピーク", "Peaks")
        sections.append(s)
    sections.insert(0, section(tr("曲線下面積", "Area under curve"), ["", *names], list(tot_rows.values())))
    notes += [tr(f"ベースライン Y = {base:g}。台形公式(X の間隔は不揃いでも可)、外挿なし。平均を結んだ線の下の面積です。全体の面積はベースラインより下の部分を負として足したもの、ピークは{'ベースラインの上と下' if below else 'ベースラインより上'}で、高さが Y の範囲の {min_frac * 100:g}% 未満のものは数えません。",
                  f"Baseline Y = {base:g}. Trapezoid rule (unequal X spacing is fine), no extrapolation; the area under the line joining the means. Total area counts regions below the baseline as negative; peaks are those {'above and below' if below else 'above'} the baseline, ignoring peaks less than {min_frac * 100:g}% of the range of Y high."),
              tr("反復値からの面積の標準誤差・信頼区間(Gagnon-Peterson 法)は Python のライブラリにないため出しません。", "The SE and CI of the area from replicates (Gagnon-Peterson method) are not in any Python library and are not reported.")]
    return {"title": tr("曲線下面積", "Area under curve"), "sections": sections, "notes": notes,
            "methods": [f"scipy.integrate.trapezoid — {lib('scipy')}"], "references": []}


# ------------------------------------------------------------------------------ smooth, differentiate, integrate
def smooth(table: dict, opt: dict) -> dict:
    data = _means_by_x(table)
    k = int(opt.get("neighbors", 0) or 0)
    order = int(opt.get("order", 2) or 2)
    what = opt.get("calc", "none")  # none | d1 | d2 | integral
    start = float(opt.get("start", 0) or 0)
    out, xs_all = {}, None
    notes, methods = [], []
    for g, (x, y) in data.items():
        xx, yy = x, y
        if what in ("d1", "d2"):
            for _ in range(1 if what == "d1" else 2):
                if len(xx) < 2:
                    raise TableError(tr(f"{g}: 点が足りません。", f"{g}: not enough points."))
                yy = np.diff(yy) / np.diff(xx)
                xx = (xx[:-1] + xx[1:]) / 2
        elif what == "integral":
            yy = integrate.cumulative_trapezoid(yy, xx, initial=0) + start
        if k > 0:
            win = 2 * k + 1
            if len(yy) < win:
                raise TableError(tr(f"{g}: 平滑化の点の数(両側 {k} 点 = {win} 点)より点が少ないです。", f"{g}: fewer points than the smoothing window ({win})."))
            if order >= win:
                raise TableError(tr("多項式の次数は、平均する点の数より小さくしてください。", "The polynomial order must be smaller than the number of points averaged."))
            yy = signal.savgol_filter(yy, win, order, mode="interp")
        out[g] = (xx, yy)
    if what in ("d1", "d2"):
        notes.append(tr("微分は隣り合う点の傾き ΔY/ΔX で、X はその 2 点の中点です。2 次の微分はこれを 2 回行います。", "The derivative is the slope ΔY/ΔX between adjacent points, at the midpoint X; the second derivative repeats it."))
        methods.append(f"numpy.diff — {lib('numpy')}")
    if what == "integral":
        notes.append(tr(f"積分は台形公式の累積で、最初の点の値を {start:g} としています。", f"The integral is the cumulative trapezoid sum, starting at {start:g}."))
        methods.append(f"scipy.integrate.cumulative_trapezoid — {lib('scipy')}")
    if k > 0:
        notes.append(tr(f"平滑化は Savitzky-Golay 法(両側 {k} 点、{order} 次の多項式)。X が等間隔であることを前提にします。微分・積分をしたときは、その結果を平滑化します。",
                        f"Smoothing: Savitzky-Golay ({k} neighbors on each side, polynomial of order {order}); it assumes equally spaced X. With a derivative or integral, the result is smoothed."))
        methods.append(f"scipy.signal.savgol_filter — {lib('scipy')}")
    sections = [section(g, ["X", "Y"], [[float(a), float(b)] for a, b in zip(*out[g])]) for g in out]
    xs = np.unique(np.concatenate([v[0] for v in out.values()]))
    ys = {g: [float(v[1][np.searchsorted(v[0], x)]) if np.any(np.isclose(v[0], x)) else None for x in xs] for g, v in out.items()}
    title = {"none": tr("平滑化した曲線", "Smoothed curve"), "d1": tr("1 次の微分", "First derivative"), "d2": tr("2 次の微分", "Second derivative"), "integral": tr("積分", "Integral")}[what]
    return {"title": title, "sections": sections, "notes": notes, "methods": methods, "references": [REFS["savgol"]] if k > 0 else [],
            "graph": {"table": _xy_table(xs, ys, table.get("xTitle", "")), "spec": {"error": "none", "connect": True, "legend": len(out) > 1}}}


# ------------------------------------------------------------------------------ spline / LOWESS
def spline(table: dict, opt: dict) -> dict:
    data = _means_by_x(table)
    method = opt.get("method", "lowess")
    npts = int(opt.get("points", 200) or 200)
    curves, sections, methods, notes, keys = [], [], [], [], []
    for g, (x, y) in data.items():
        xs = np.linspace(x.min(), x.max(), npts)
        if method == "lowess":
            frac = float(opt.get("frac", 2 / 3))
            df = to_long(table)
            d = df[df["group"] == g]
            fitted = lowess(d["value"].to_numpy(float), d["x"].to_numpy(float), frac=frac, it=3, xvals=xs)
            ys = fitted
            if not keys:
                methods.append(f"statsmodels.nonparametric.smoothers_lowess.lowess(frac={frac:g}, it=3) — {lib('statsmodels')}")
                keys.append("lowess")
                notes.append(tr(f"LOWESS は各点の近くの {frac * 100:.0f}% の点に重みつきの直線を当てはめます(頑健化 3 回)。割合は直接指定します。",
                                f"LOWESS fits a weighted line to the nearest {frac * 100:.0f}% of the points around each X (3 robustness iterations). The fraction is set directly."))
        elif method in ("cubic", "akima"):
            if len(x) < 3:
                raise TableError(tr(f"{g}: スプラインには 3 点以上が必要です。", f"{g}: a spline needs at least three points."))
            f = interpolate.CubicSpline(x, y, bc_type="natural") if method == "cubic" else interpolate.Akima1DInterpolator(x, y)
            ys = f(xs)
            if not keys:
                methods.append(f"scipy.interpolate.{'CubicSpline(bc_type=natural)' if method == 'cubic' else 'Akima1DInterpolator'} — {lib('scipy')}")
                keys.append("akima" if method == "akima" else "")
                notes.append(tr("スプラインは平均の点をすべて通る曲線です。", "The spline goes through every mean."))
        elif method == "smoothing":
            if len(x) < 5:
                raise TableError(tr(f"{g}: 平滑化スプラインには 5 点以上が必要です。", f"{g}: a smoothing spline needs at least five points."))
            f = interpolate.make_smoothing_spline(x, y)
            ys = f(xs)
            if not keys:
                methods.append(f"scipy.interpolate.make_smoothing_spline (lam by GCV) — {lib('scipy')}")
                keys.append("")
                notes.append(tr("平滑化スプラインの滑らかさは一般化交差検証 (GCV) で自動的に決まります。", "The smoothness of the smoothing spline is chosen automatically by generalized cross-validation (GCV)."))
        else:
            raise TableError(tr(f"未対応の方法です: {method}", f"Unknown method: {method}"))
        curves.append({"group": g, "x": xs, "y": ys})
        s = section(g, ["X", "Y"], [[float(a), float(b)] for a, b in zip(xs[:: max(1, npts // 50)], ys[:: max(1, npts // 50)])])
        s["tab"] = tr("曲線の点", "Curve points")
        sections.append(s)
    head = section(tr("曲線", "Curve"), [tr("項目", "Item"), tr("値", "Value")], [[tr("方法", "Method"), {"lowess": "LOWESS", "cubic": tr("3 次スプライン", "Cubic spline"), "akima": "Akima spline", "smoothing": tr("平滑化スプライン", "Smoothing spline")}[method]],
                                                                               [tr("データセットの数", "Data sets"), len(data)]])
    return {"title": tr("スプライン / LOWESS", "Spline / LOWESS"), "sections": [head, *sections], "notes": notes, "methods": methods,
            "references": [REFS[k] for k in keys if k in REFS], "curves": curves}


# ------------------------------------------------------------------------------ Deming regression
def deming(table: dict, opt: dict) -> dict:
    df = to_long(table)
    conf = conf_of(opt)
    try:
        ratio = float(opt.get("ratio", 1) or 1)  # SD of X errors / SD of Y errors
    except (TypeError, ValueError):
        ratio = 1.0
    if ratio <= 0:
        raise TableError(tr("SD の比は正の数にしてください。", "The ratio of SDs must be positive."))
    names = [str(g) for g in table.get("groups", []) if (df["group"] == str(g)).any()]
    if not names:
        raise TableError(tr("データがありません。", "There are no data."))
    item = tr("項目", "Item")
    rows = {k: [k] for k in [tr("傾き", "Slope"), tr("傾きの SE", "Slope: Std. Error"), tr(f"傾きの {pct(conf)} CI", f"Slope: {pct(conf)} CI"),
                             tr("Y 切片", "Y-intercept"), tr("Y 切片の SE", "Y-intercept: Std. Error"), tr(f"Y 切片の {pct(conf)} CI", f"Y-intercept: {pct(conf)} CI"),
                             tr("X 切片", "X-intercept"), tr("1/傾き", "1/slope"), tr("点の数", "Number of points")]}
    curves = []
    for g in names:
        d = df[df["group"] == g]
        x, y = d["x"].to_numpy(float), d["value"].to_numpy(float)
        if len(x) < 3:
            raise TableError(tr(f"{g}: 3 点以上が必要です。", f"{g}: at least three points are needed."))
        start = np.polyfit(x, y, 1)[::-1]
        out = odr.ODR(odr.RealData(x, y, sx=ratio, sy=1.0), odr.unilinear, beta0=[start[1], start[0]]).run()
        slope, icpt = float(out.beta[0]), float(out.beta[1])
        se_s, se_i = float(out.sd_beta[0]), float(out.sd_beta[1])
        tq = stats.t.ppf(0.5 + conf / 2, len(x) - 2)
        vals = [slope, se_s, f"{slope - tq * se_s:.4g} {tr('〜', 'to')} {slope + tq * se_s:.4g}", icpt, se_i, f"{icpt - tq * se_i:.4g} {tr('〜', 'to')} {icpt + tq * se_i:.4g}",
                -icpt / slope if slope else None, 1 / slope if slope else None, len(x)]
        for r, v in zip(rows.values(), vals):
            r.append(v)
        xs = np.linspace(x.min(), x.max(), 50)
        curves.append({"group": g, "x": xs, "y": icpt + slope * xs})
    notes = [tr(f"Deming 回帰: X と Y の両方に誤差があると考えます。X の誤差の SD / Y の誤差の SD = {ratio:g}{'(同じ)' if ratio == 1 else ''}。直交距離回帰 (scipy.odr) で解き、標準誤差は scipy.odr の値、信頼区間は自由度 n − 2 の t 分布です。標準誤差と信頼区間は、計算方法の違うほかのソフトとわずかに違うことがあります(傾きと切片は同じ)。",
                f"Deming regression: both X and Y have errors; SD of X errors / SD of Y errors = {ratio:g}{' (the same)' if ratio == 1 else ''}. Solved by orthogonal distance regression (scipy.odr); standard errors from scipy.odr, CIs from the t distribution with n - 2 df. SEs and CIs may differ slightly from software that computes them differently (slope and intercept do not).")]
    return {"title": tr("Deming 回帰", "Deming (Model II) linear regression"), "sections": [section(tr("最良あてはめ値", "Best-fit values"), [item, *names], list(rows.values()))],
            "notes": notes, "methods": [f"scipy.odr.ODR(unilinear, sx={ratio:g}, sy=1) — {lib('scipy')}"], "references": [REFS["deming"], REFS["linnet"], REFS["odr"]], "curves": curves}


# ------------------------------------------------------------------------------ interpolate a standard curve
def interpolate_curve(table: dict, opt: dict) -> dict:
    """Standards = rows with X and Y; unknowns = rows with Y and no X."""
    model_key = opt.get("model", "line")
    groups = [str(g) for g in table.get("groups", [])]
    labels = table.get("rowLabels") or []
    std, unk = {g: ([], []) for g in groups}, {g: [] for g in groups}
    for i, row in enumerate(table.get("values", [])):
        x = _num(labels[i]) if i < len(labels) else None
        for j, g in enumerate(groups):
            for raw in (row[j] if j < len(row) else []):
                if isinstance(raw, str) and raw.strip().endswith("*"):
                    continue
                v = _num(raw)
                if v is None:
                    continue
                if x is None:
                    unk[g].append((i, v))
                else:
                    std[g][0].append(x), std[g][1].append(v)
    names = [g for g in groups if std[g][0]]
    if not names:
        raise TableError(tr("標準のデータ(X と Y の両方がある行)がありません。", "There are no standards (rows with both X and Y)."))
    if not any(unk[g] for g in names):
        raise TableError(tr("未知の値(Y だけで X が空の行)がありません。表の下に、X を空けて Y だけを入れてください。", "There are no unknowns. Below the standards, enter Y values with the X cell left blank."))
    sections, curves, notes, methods = [], [], [], []
    for g in names:
        x, y = np.array(std[g][0]), np.array(std[g][1])
        if model_key == "line":
            b, a = np.polyfit(x, y, 1)
            f = lambda xx, a=a, b=b: a + b * xx  # noqa: E731
            methods.append(f"numpy.polyfit(deg=1) — {lib('numpy')}") if not methods else None
        else:
            spec = xy.MODELS.get(model_key)
            if spec is None:
                raise TableError(tr(f"未対応のモデルです: {model_key}", f"Unknown model: {model_key}"))
            m = Model(spec["func"], independent_vars=["x"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = m.fit(y, m.make_params(**spec["guess"](x, y)), x=x)
            f = lambda xx, res=res: res.eval(x=np.asarray(xx, float))  # noqa: E731
            if not methods:
                methods.append(f"lmfit.Model.fit — {lib('lmfit')}")
        lo, hi = float(x.min()), float(x.max())
        grid = np.linspace(lo, hi, 400)
        fy = np.asarray(f(grid), float)
        rows = []
        for i, v in unk[g]:
            sol = None
            s = np.sign(fy - v)
            idx = np.where(s[:-1] * s[1:] <= 0)[0]
            if len(idx):
                k = idx[0]
                try:
                    sol = optimize.brentq(lambda xx: float(f(np.array([xx]))[0]) - v, grid[k], grid[k + 1])
                except ValueError:
                    sol = None
            name = str(labels[i]) if i < len(labels) and str(labels[i]).strip() else tr(f"行 {i + 1}", f"Row {i + 1}")
            rows.append([name, v, sol if sol is not None else tr("範囲外", "Out of range")])
        sections.append(section(g, [tr("未知の値", "Unknown"), "Y", tr("内挿した X", "Interpolated X")], rows))
        curves.append({"group": g, "x": grid, "y": fy})
    methods.append(f"scipy.optimize.brentq — {lib('scipy')}")
    model_name = tr("直線", "Straight line") if model_key == "line" else next((m["label"] for m in xy.model_catalog() if m["key"] == model_key), model_key)
    notes.append(tr(f"標準曲線: {model_name}。X が空で Y だけある行を未知の値として、標準の X の範囲内で曲線から X を求めます(範囲外は求めません)。",
                    f"Standard curve: {model_name}. Rows with Y and no X are the unknowns; X is read from the curve within the range of the standards (no extrapolation)."))
    return {"title": tr("標準曲線からの内挿", "Interpolate a standard curve"), "sections": sections, "notes": notes, "methods": methods, "references": [], "curves": curves}


# ------------------------------------------------------------------------------ row means
def row_means(table: dict, opt: dict) -> dict:
    df = to_long(table)
    what = opt.get("calc", "sem")  # total | sd | sem | cv | median, and ci | median_q | geo_sd | geo_ci
    try:
        conf = float(opt.get("conf", 95)) / 100
    except (TypeError, ValueError):
        conf = 0.95
    scope = opt.get("scope", "each")  # each data set | whole table
    key = "x" if table.get("type") == "xy" else "row_label"
    order = df.drop_duplicates("row").sort_values("row")
    lab = [(f"{r[key]:g}" if table.get("type") == "xy" else (r["row_label"] or tr(f"行 {int(r['row']) + 1}", f"Row {int(r['row']) + 1}"))) for _, r in order.iterrows()]
    def summ(v):
        v = np.asarray(v, float)
        n = len(v)
        if what == "total":
            return [float(v.sum()), n]
        if what == "median":
            return [float(np.median(v)), float(v.min()), float(v.max()), n]
        if what == "median_q":  # quartiles by the (n+1)p method
            q1, med, q3 = np.percentile(v, [25, 50, 75], method="weibull") if n > 1 else (None, float(v[0]), None)
            return [float(med), None if q1 is None else float(q1), None if q3 is None else float(q3), n]
        if what in ("geo_sd", "geo_ci"):
            if np.any(v <= 0):
                return [None, None, None, n] if what == "geo_ci" else [None, None, n]
            lv = np.log10(v)
            gm = 10 ** float(lv.mean())
            if what == "geo_sd":
                return [gm, 10 ** float(lv.std(ddof=1)) if n > 1 else None, n]
            if n < 2:
                return [gm, None, None, n]
            lo, hi = stats.t.interval(conf, n - 1, loc=lv.mean(), scale=stats.sem(lv))
            return [gm, 10 ** float(lo), 10 ** float(hi), n]
        if what == "ci":
            m = float(v.mean())
            if n < 2:
                return [m, None, None, n]
            lo, hi = stats.t.interval(conf, n - 1, loc=m, scale=stats.sem(v))
            return [m, float(lo), float(hi), n]
        m = float(v.mean())
        sd = float(v.std(ddof=1)) if n > 1 else None
        if what == "sd":
            return [m, sd, n]
        if what == "cv":
            return [m, 100 * sd / m if sd is not None and m else None, n]
        return [m, float(stats.sem(v)) if n > 1 else None, n]
    head = {"total": [tr("合計", "Total"), "N"], "median": [tr("中央値", "Median"), tr("最小", "Min"), tr("最大", "Max"), "N"],
            "sd": [tr("平均", "Mean"), "SD", "N"], "sem": [tr("平均", "Mean"), "SEM", "N"], "cv": [tr("平均", "Mean"), "%CV", "N"],
            "ci": [tr("平均", "Mean"), tr(f"{conf * 100:g}% CI 下限", f"Lower {conf * 100:g}% CI"), tr(f"{conf * 100:g}% CI 上限", f"Upper {conf * 100:g}% CI"), "N"],
            "median_q": [tr("中央値", "Median"), tr("25 パーセンタイル", "25% Percentile"), tr("75 パーセンタイル", "75% Percentile"), "N"],
            "geo_sd": [tr("幾何平均", "Geometric mean"), tr("幾何 SD 因子", "Geometric SD factor"), "N"],
            "geo_ci": [tr("幾何平均", "Geometric mean"), tr(f"{conf * 100:g}% CI 下限", f"Lower {conf * 100:g}% CI"), tr(f"{conf * 100:g}% CI 上限", f"Upper {conf * 100:g}% CI"), "N"]}.get(what)
    if head is None:
        raise TableError(tr(f"未対応の計算です: {what}", f"Unknown calculation: {what}"))
    sections = []
    if scope == "each":
        for g in [str(x) for x in table.get("groups", []) if (df["group"] == str(x)).any()]:
            d = df[df["group"] == g]
            rows = [[lab[i], *summ(d.loc[d["row"] == r, "value"])] for i, r in enumerate(order["row"]) if (d["row"] == r).any()]
            sections.append(section(g, ["", *head], rows))
    else:
        rows = []
        for i, r in enumerate(order["row"]):
            means = df[df["row"] == r].groupby("group")["value"].mean()
            rows.append([lab[i], *summ(means)])
        sections.append(section(tr("表全体", "Whole table"), ["", *head], rows))
    notes = [tr("各行の値(副列の反復値)から計算します。" if scope == "each" else "各行で、データセットごとの平均を 1 つの値として扱い、その平均などを求めます(重みなし)。",
                "Computed from the values (replicates in subcolumns) of each row." if scope == "each" else "For each row, the mean of each data set counts as one value (unweighted).")]
    return {"title": tr("行の平均・合計", "Row means / totals"), "sections": sections, "notes": notes, "methods": [f"numpy / scipy.stats.sem — {lib('scipy')}"], "references": []}
