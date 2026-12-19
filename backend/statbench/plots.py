"""Graphs. The same matplotlib code draws the on-screen preview (SVG) and the
exported file (SVG / PDF / PNG), so what is exported is what was shown.

Everything adjustable lives in the graph "spec" (a flat dict). `Style` reads it
and supplies the defaults, so a missing or blank key always means "default".
"""
from __future__ import annotations

import textwrap
import warnings
import io
import threading

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import font_manager, ticker
from matplotlib.figure import Figure
from scipy import stats

from .lang import tr
from .result import stars
from .tables import TableError, _num as _tnum, is_summary, summary_cells, to_long, x_values

_LOCK = threading.Lock()

PALETTES = {
    "okabe": ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"],
    "gray": ["#222222", "#777777", "#AAAAAA", "#555555", "#CCCCCC", "#999999"],
    "tab10": ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"],
    "pastel": ["#8DA0CB", "#FC8D62", "#66C2A5", "#E78AC3", "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3"],
    "black": ["#000000"],
}
# qualitative colour maps that ship with matplotlib, offered as further colour schemes
for _name in ("Set1", "Set2", "Dark2", "Paired", "Accent", "tab20"):
    PALETTES[_name] = [matplotlib.colors.to_hex(c) for c in matplotlib.colormaps[_name].colors]
# sequential maps sampled at six points, for ordered groups (doses, time points)
for _name in ("viridis", "plasma", "Blues", "Greys"):
    _cm = matplotlib.colormaps[_name]
    PALETTES[f"{_name}6"] = [matplotlib.colors.to_hex(_cm(x)) for x in (np.linspace(0.0, 0.9, 6) if _name in ("viridis", "plasma") else np.linspace(0.35, 1.0, 6))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

_SANS = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
_SERIF = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
_CJK = ["Noto Sans CJK JP", "Hiragino Sans", "Yu Gothic", "Meiryo", "IPAexGothic", "TakaoGothic"]
_HAVE: set[str] | None = None


def _have() -> set[str]:
    global _HAVE
    if _HAVE is None:
        _HAVE = {f.name for f in font_manager.fontManager.ttflist}
    return _HAVE


def font_choices() -> list[str]:
    """Fonts offered in the UI (only those installed on this machine)."""
    return [f for f in _SANS + _SERIF + _CJK if f in _have()]


def _font_stack(choice: str | None) -> list[str]:
    have = _have()
    stack = [choice] if choice and choice in have else []
    stack += [f for f in _SANS + _CJK if f in have and f not in stack]
    return stack or ["DejaVu Sans"]


def _num(v):
    try:
        if v in (None, "") or isinstance(v, bool):
            return None
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class Style:
    def __init__(self, spec: dict, kind: str):
        self.spec = spec or {}
        self.kind = kind

    def n(self, key: str, default: float, lo: float | None = None, hi: float | None = None) -> float:
        v = _num(self.spec.get(key))
        v = default if v is None else v
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        return v

    def opt(self, key: str):
        return _num(self.spec.get(key))

    def s(self, key: str, default: str = "") -> str:
        v = self.spec.get(key)
        return default if v in (None, "") else str(v)

    def b(self, key: str, default: bool = False) -> bool:
        v = self.spec.get(key)
        return default if v is None else bool(v)

    def group(self, name: str) -> dict:
        return (self.spec.get("groupStyle") or {}).get(name) or {}

    def visible(self, names: list[str]) -> list[str]:
        return [g for g in names if not self.group(g).get("hidden")]

    def color(self, name: str, index: int) -> str:
        pal = PALETTES.get(self.s("palette", "okabe"), PALETTES["okabe"])
        return self.group(name).get("color") or pal[index % len(pal)]

    def marker(self, name: str, index: int) -> str:
        default = MARKERS[index % len(MARKERS)] if self.kind == "xy" else "o"
        m = self.group(name).get("marker")
        return m if m in MARKERS else default

    def point_colors(self, color: str, filled_default: bool):
        """(face, edge) of an individual data point."""
        mode = self.s("pointStyle", "auto")
        if mode == "auto":
            mode = "group" if filled_default else "white"
        return {"group": (color, color), "open": ("white", color),
                "black": ("black", "black")}.get(mode, ("white", "black"))

    def err(self, centre, lo, hi):
        if self.s("errDir", "both") == "up":
            return [[0], [hi - centre]]
        return [[centre - lo], [hi - centre]]


def _summary(v: np.ndarray, err: str):
    """Centre and error-bar ends for one set of replicates."""
    n = len(v)
    if err == "median_iqr":
        q1, med, q3 = np.percentile(v, [25, 50, 75], method="weibull")
        return float(med), float(q1), float(q3)
    if err in ("geo_sd", "geo_ci"):  # geometric mean with geometric SD factor (x / ÷) or 95% CI
        if np.any(v <= 0):
            m = float(np.mean(v))
            return m, m, m
        lv = np.log10(v)
        gm = 10 ** float(lv.mean())
        if n < 2:
            return gm, gm, gm
        if err == "geo_sd":
            f = 10 ** float(lv.std(ddof=1))
            return gm, gm / f, gm * f
        lo, hi = stats.t.interval(0.95, n - 1, loc=lv.mean(), scale=stats.sem(lv))
        return gm, 10 ** float(lo), 10 ** float(hi)
    m = float(np.mean(v))
    if n < 2 or err == "none":
        return m, m, m
    if err == "sd":
        s = float(np.std(v, ddof=1))
        return m, m - s, m + s
    sem = float(stats.sem(v))
    if err == "sem":
        return m, m - sem, m + sem
    if err == "ci95":
        if sem == 0:
            return m, m, m
        lo, hi = stats.t.interval(0.95, n - 1, loc=m, scale=sem)
        return m, float(lo), float(hi)
    return m, m, m


def _entered(rec, err: str):
    """Centre and error-bar ends of one cell of a table entered as mean and error, for the error the graph asks for."""
    m, sd, sem, n = rec["mean"], rec["sd"], rec["sem"], rec["n"]
    ok = lambda v: v is not None and np.isfinite(v)  # noqa: E731
    if err == "none":
        return m, m, m
    if err == "sd" and ok(sd):
        return m, m - sd, m + sd
    if err == "sem" and ok(sem):
        return m, m - sem, m + sem
    if err == "ci95" and ok(sem) and ok(n) and n > 1:
        h = float(stats.t.ppf(0.975, n - 1)) * sem
        return m, m - h, m + h
    return m, rec["lo"], rec["hi"]  # as entered


def _x_errors(table: dict) -> dict[float, float]:
    """X error values entered beside X ("numbers with error values"), keyed by X."""
    if table.get("xFormat") != "err":
        return {}
    xs, errs = x_values(table), table.get("xErr") or []
    return {x: _tnum(errs[i]) for i, x in enumerate(xs) if x is not None and i < len(errs) and _tnum(errs[i]) is not None}


def _p_label(p, mode: str) -> str:
    if mode == "p":
        return "P<0.0001" if p < 0.0001 else f"P={p:.4f}" if p < 0.1 else f"P={p:.2f}"
    return stars(p)


def _jitter(n: int, width: float, seed: int) -> np.ndarray:
    if n <= 1 or width <= 0:
        return np.zeros(n)
    return np.random.default_rng(seed).uniform(-width, width, n)


class _Brackets:
    """Stacks significance brackets above the data without overlaps."""

    def __init__(self, ax, log: bool, st: Style):
        self.ax, self.log, self.st = ax, log, st
        self.items = []

    def _t(self, y):
        return np.log10(y) if self.log else y

    def _inv(self, t):
        return 10 ** t if self.log else t

    def add(self, x1, x2, p):
        if p is None or (self.st.b("hideNs") and p >= 0.05):
            return
        self.items.append((min(x1, x2), max(x1, x2), _p_label(p, self.st.s("bracketLabel", "stars"))))

    def draw(self, tops: dict[float, float]) -> float | None:
        """tops: x position -> highest drawn y. Returns the new top, if any."""
        if not self.items:
            return None
        st = self.st
        lo, hi = self.ax.get_ylim()
        span = self._t(hi) - self._t(lo)
        gap = st.n("bracketGap", 1.0, 0.2, 5)
        size = st.n("bracketSize", st.n("fontSize", 10), 3, 40)
        pad, tick = 0.035 * span * gap, 0.015 * span
        texth = 0.075 * span * gap * size / 10
        level = {x: self._t(y) for x, y in tops.items() if y is not None and (not self.log or y > 0)}
        top = None
        for x1, x2, label in sorted(self.items, key=lambda it: (it[1] - it[0], it[0])):
            inside = [x for x in level if x1 - 1e-9 <= x <= x2 + 1e-9]
            if not inside:
                continue
            y = max(level[x] for x in inside) + pad
            self.ax.plot([x1, x1, x2, x2], [self._inv(y), self._inv(y + tick), self._inv(y + tick), self._inv(y)],
                         color="black", lw=st.n("bracketWidth", 0.8, 0.1, 5), clip_on=False, solid_capstyle="butt")
            is_star = set(label) <= {"*"}
            self.ax.text((x1 + x2) / 2, self._inv(y + tick - (0.012 * span if is_star else 0)), label,
                         ha="center", va="bottom", fontsize=size, color="black")
            for x in inside:
                level[x] = y + tick + texth
            top = max(top or -np.inf, y + tick + texth)
        return None if top is None else self._inv(top)


def _errorbar(ax, st: Style, x, centre, lo, hi, cap_default=4.0):
    w = st.n("errWidth", 0.9, 0.1, 6)
    ax.errorbar(x, centre, yerr=st.err(centre, lo, hi), fmt="none", ecolor="black", elinewidth=w,
                capsize=st.n("capSize", cap_default, 0, 30), capthick=w, zorder=4)


def _points(ax, st: Style, x, v, color, marker, filled_default, seed, jitter_default, size_default=5.0):
    face, edge = st.point_colors(color, filled_default)
    size = st.n("markerSize", size_default, 0.5, 30)
    ax.scatter(x + _jitter(len(v), st.n("jitter", jitter_default, 0, 0.45), seed), v, s=size ** 2, marker=marker,
               zorder=3, facecolor=face, edgecolor=edge, linewidth=st.n("markerEdge", 0.8, 0, 5),
               alpha=st.n("pointAlpha", 0.9, 0.05, 1))


def _rotate_labels(ax, st: Style, labels):
    rot = st.n("xRotate", 0, -90, 90)
    ax.set_xticklabels(labels, rotation=rot, ha="right" if rot > 0 else "left" if rot < 0 else "center",
                       rotation_mode="anchor" if rot else "default")
    ax._statbench_auto_labels = st.opt("xRotate") is None  # without an angle of the user's own, _fit_labels turns the names if they overlap


def _fit_forest(fig, axes: list) -> None:
    """Forest plots in a narrow place (a layout with several columns, or a small width of the graph): the names of the studies and the
    values at the right are made smaller, down to 4 pt, until the plot itself has about 40% of the width; of the numbers at the minor ticks
    of a log axis, only those that do not run into each other are kept. Nothing changes where the plot has 30% of the width or more."""
    todo = [ax for ax in axes if getattr(ax, "_statbench_forest", None) is not None]
    if not todo:
        return
    changed = []
    for _ in range(2):  # the second time with the widths of the new layout, in case the first step was not enough
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "axes sizes collapsed": the case that is repaired here
            fig.draw_without_rendering()
        again = False
        for ax in todo:
            names = [t for t in ax.get_yticklabels() if t.get_text()]
            texts = names + ax._statbench_forest
            width = ax.get_figure(root=False).bbox.width
            need = max((t.get_window_extent().width for t in names), default=0.0) + max((t.get_window_extent().width for t in ax._statbench_forest), default=0.0)
            # the width the plot gets: as laid out, or (where the layout gave up, the texts being wider than the place) what is left beside the texts; can be negative
            have = min(ax.bbox.width, width - need - 20 * fig.dpi / 72)
            if not texts or need <= 0 or have >= 0.3 * width or min(t.get_fontsize() for t in texts) <= 4.0:
                continue
            for t in texts:
                t.set_fontsize(max(4.0, t.get_fontsize() * max(0.0, need - (0.4 * width - have)) / need))
            again = True
            if ax not in changed:
                changed.append(ax)
        if not again:
            break
    if not changed:
        return
    for keep in ((2, 5), (3,), ()):  # fewer and fewer numbers at the minor ticks of the log axis, until none touch
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig.draw_without_rendering()
        crowded = []
        for ax in changed:
            boxes = sorted((t.get_window_extent() for t in ax.get_xticklabels(which="both") if t.get_text() and t.get_visible()), key=lambda b: b.x0)
            if ax.get_xscale() == "log" and any(a.x1 + 2 > b.x0 for a, b in zip(boxes, boxes[1:])):
                ax.xaxis.set_minor_formatter(ticker.FuncFormatter(
                    lambda x, pos, keep=keep: f"{x:.15g}" if x > 0 and round(x / 10 ** np.floor(np.log10(x))) in keep and 1e-4 < x < 1e6 else ""))
                crowded.append(ax)
        changed = crowded
        if not changed:
            break


def _fit_labels(fig, axes: list) -> None:
    """Names of the categories on the X axis that would run into each other are slanted (45 degrees), or upright when even slanted ones
    would touch. Names that fit, and graphs with an angle set by the user (0 included), are left as they are."""
    todo = []
    for ax in axes:
        texts = [t for t in ax.get_xticklabels() if t.get_text()]
        if getattr(ax, "_statbench_auto_labels", False) and len(texts) > 1:
            lo, hi = ax.get_xlim()
            # surely enough room, even if the plot area took only 40% of the graph: no need to lay the graph out first
            if max(t.get_window_extent().width for t in texts) > 0.4 * ax.figure.bbox.width / abs(hi - lo):
                todo.append((ax, texts))
    if not todo:
        return
    fig.draw_without_rendering()  # the final size of the axes
    for ax, texts in todo:
        boxes = sorted((t.get_window_extent() for t in texts), key=lambda b: b.x0)
        gap = 3 * fig.dpi / 72
        if all(a.x1 + gap <= b.x0 for a, b in zip(boxes, boxes[1:])):
            continue
        pitch = min(b.x0 + b.x1 - a.x0 - a.x1 for a, b in zip(boxes, boxes[1:])) / 2
        for angle in (45, 90):
            # a very long name is broken into lines, so that the names take at most about 45% of the height of the graph
            room = 0.45 * ax.figure.bbox.height / np.sin(np.radians(angle))
            names = []
            for t in texts:
                name, width = t.get_text(), t.get_window_extent().width
                names.append("\n".join(textwrap.wrap(name, max(1, int(len(name) * room / width)))) if width > room else name)
            lines = max(n.count("\n") + 1 for n in names)
            if pitch * np.sin(np.radians(angle)) >= max(b.height for b in boxes) * lines:
                break
        ax.set_xticks(ax.get_xticks(), [dict(zip((t.get_text() for t in texts), names)).get(t.get_text(), "") for t in ax.get_xticklabels()],
                      rotation=angle, ha="right" if angle == 45 else "center", rotation_mode="anchor" if angle == 45 else "default")


def _draw_column(ax, table: dict, st: Style):
    df = to_long(table)
    names = st.visible([g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()])
    if not names:
        raise TableError(tr("表示するデータがありません。", "There are no data to plot."))
    style = st.s("style", "scatter")
    err = st.s("error", "sd")
    show_points = st.b("showPoints", True)
    ylog = st.b("yLog")
    bar_w = st.n("barWidth", 0.62, 0.05, 1)
    tops = {}
    pair_lines = st.b("pairLines")
    if pair_lines:  # one line per row (subject) across the groups; points must sit on the lines
        st.spec = {**st.spec, "jitter": 0}
        wide = df[df["group"].isin(names)].pivot(index="row", columns="group", values="value").reindex(columns=names)
        xs = np.arange(len(names))
        for _, vals in wide.iterrows():
            ok = vals.notna().to_numpy()
            if ok.sum() > 1:
                ax.plot(xs[ok], vals.to_numpy(float)[ok], color="#888888", lw=st.n("pairWidth", 0.7, 0.1, 5), zorder=2.5)
    for i, g in enumerate(names):
        c = st.color(g, i)
        mk = st.marker(g, i)
        v = df.loc[df["group"] == g, "value"].to_numpy(float)
        centre, lo, hi = _summary(v, err)
        top = float(np.max(v))
        if style == "bar":
            ax.bar(i, centre, width=bar_w, color=c, edgecolor="black", linewidth=st.n("barEdge", 0.8, 0, 5),
                   alpha=st.n("barAlpha", 0.85, 0, 1), zorder=2)
            if err != "none" and len(v) > 1:
                _errorbar(ax, st, i, centre, lo, hi)
            top = max(top if show_points else centre, hi)
        elif style == "box":
            lw = st.n("barEdge", 0.8, 0.1, 5)
            ax.boxplot(v, positions=[i], widths=bar_w * 0.9, patch_artist=True, showfliers=not show_points,
                       boxprops=dict(facecolor=c, alpha=st.n("barAlpha", 0.6, 0, 1), linewidth=lw),
                       medianprops=dict(color="black", linewidth=st.n("meanWidth", 1.2, 0.1, 6)),
                       whiskerprops=dict(linewidth=lw), capprops=dict(linewidth=lw), zorder=2)
        elif style == "violin" and len(v) > 1 and np.ptp(v) > 0:
            parts = ax.violinplot(v, positions=[i], widths=min(1.0, bar_w * 1.15), showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor(c)
                body.set_edgecolor("black")
                body.set_alpha(st.n("barAlpha", 0.5, 0, 1))
                body.set_linewidth(st.n("barEdge", 0.8, 0, 5))
            med = float(np.median(v))
            ax.plot([i - 0.15, i + 0.15], [med, med], color="black", lw=st.n("meanWidth", 1.2, 0.1, 6), zorder=4)
        else:  # scatter with a centre line and error bars
            half = st.n("meanLen", 0.5, 0.05, 1) / 2
            ax.plot([i - half, i + half], [centre, centre], color="black", lw=st.n("meanWidth", 1.2, 0.1, 6),
                    zorder=4, solid_capstyle="butt")
            if err != "none" and len(v) > 1:
                _errorbar(ax, st, i, centre, lo, hi, cap_default=5.0)
            top = max(top, hi)
        if show_points:
            _points(ax, st, i, v, c, mk, style == "scatter", i, 0.12)
        tops[i] = top
    ax.set_xticks(range(len(names)))
    _rotate_labels(ax, st, names)
    ax.set_xlim(-0.6, len(names) - 0.4)
    if ylog:
        ax.set_yscale("log")
    elif style == "bar" and st.opt("yMin") is None and min(ax.get_ylim()) >= 0:
        ax.set_ylim(bottom=0)
    br = _Brackets(ax, ylog, st)
    pos = {g: i for i, g in enumerate(names)}
    letters = st.spec.get("letters") if isinstance(st.spec.get("letters"), dict) else None
    if letters:  # compact letter display, instead of brackets
        lo, hi = ax.get_ylim()
        pad = 0.04 * (hi - lo)
        for g, i in pos.items():
            if g in letters and i in tops:
                ax.annotate(letters[g], (i, tops[i] + pad), ha="center", va="bottom", fontsize=st.n("bracketSize", st.n("fontSize", 10, 3, 40), 3, 60), annotation_clip=False)
        ax.set_ylim(lo, max(hi, max(tops.values()) + pad * 4))
        return None, tops, False
    for c in st.spec.get("comparisons") or []:
        if c.get("row") is None and c.get("a") in pos and c.get("b") in pos:
            br.add(pos[c["a"]], pos[c["b"]], c.get("p"))
    return br, tops, False


def _draw_stacked(ax, st: Style, cells: dict, row_ids: list, row_name: dict, names: list):
    """Stacked bars of a Grouped table.

    Each row is one bar and the data sets (columns) are stacked in it, each starting at the
    top of the one below. With stackBy = "rows" the table is read the other way round: each data set is
    one bar and the rows are stacked (e.g. rows = cell populations, columns = groups of mice).
    cells: (row id, data set) -> (centre, lo, hi), the centre being the mean (or median) the graph plots.
    """
    by_rows = st.s("stackBy", "columns") == "rows"
    bars = names if by_rows else [row_name[i] for i in row_ids]
    segs = [(i, row_name[i]) for i in row_ids] if by_rows else list(enumerate(names))
    width = st.n("barWidth", 0.62, 0.05, 1)
    up = st.s("errDir", "") != "both"  # above only unless asked: the lower half would lie on the segment below
    ew = st.n("errWidth", 0.9, 0.1, 6)
    if st.b("yLog"):
        raise TableError(tr("積み上げ棒グラフは対数軸にできません。", "Stacked bars cannot use a logarithmic axis."))
    pos = np.zeros(len(bars))
    neg = np.zeros(len(bars))
    for j, (key, label) in enumerate(segs):
        c = st.color(label, j)
        labelled = False
        for b, bar in enumerate(bars):
            cell = cells.get((key, bar) if by_rows else (row_ids[b], label))
            if cell is None or not np.isfinite(cell[0]):
                continue
            centre, lo, hi = cell
            base = pos if centre >= 0 else neg
            bottom = base[b]
            ax.bar(b, centre, bottom=bottom, width=width, color=c, edgecolor="black", linewidth=st.n("barEdge", 0.8, 0, 5),
                   alpha=st.n("barAlpha", 0.85, 0, 1), zorder=2, label=None if labelled else label)
            labelled = True
            top = bottom + centre
            if hi != lo and st.s("error", "sd") != "none":
                yerr = [[0 if up else centre - lo], [hi - centre]]
                ax.errorbar(b, top, yerr=yerr, fmt="none", ecolor="black", elinewidth=ew, capsize=st.n("capSize", 3, 0, 30), capthick=ew, zorder=4)
            base[b] = top
    ax._statbench_reverse_legend = True  # the top segment first, as the bars are read
    ax.set_xticks(range(len(bars)))
    _rotate_labels(ax, st, bars)
    ax.set_xlim(-0.6, len(bars) - 0.4)
    if st.opt("yMin") is None and min(ax.get_ylim()) >= 0:
        ax.set_ylim(bottom=0)
    return None, {}, True


def _draw_grouped(ax, table: dict, st: Style):
    if is_summary(table):
        return _draw_grouped_entered(ax, table, st)
    df = to_long(table)
    names = st.visible([g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()])
    if df.empty or not names:
        raise TableError(tr("表示するデータがありません。", "There are no data to plot."))
    row_ids = sorted(df["row"].unique())
    row_name = {i: df.loc[df["row"] == i, "row_label"].iloc[0] or tr(f"行 {i + 1}", f"Row {i + 1}") for i in row_ids}
    err = st.s("error", "sd")
    show_points = st.b("showPoints", True)
    k = len(names)
    w = st.n("clusterWidth", 0.8, 0.1, 1) / k
    tops, xpos = {}, {}
    if st.s("style", "bar") == "stacked":
        cells = {}
        for i in row_ids:
            for g in names:
                v = df.loc[(df["row"] == i) & (df["group"] == g), "value"].to_numpy(float)
                if len(v):
                    cells[(i, g)] = _summary(v, err)
        return _draw_stacked(ax, st, cells, row_ids, row_name, names)
    if st.s("style", "bar") == "line":  # one line per group across the rows (e.g. a time course)
        size, lw, ew = st.n("markerSize", 5.5, 0.5, 30), st.n("lineWidth", 1.4, 0.1, 8), st.n("errWidth", 0.9, 0.1, 6)
        for j, g in enumerate(names):
            c, mk = st.color(g, j), st.marker(g, j) if st.group(g).get("marker") else MARKERS[j % len(MARKERS)]
            face, edge = st.point_colors(c, True)
            xs, ys, lo, hi = [], [], [], []
            for ci, i in enumerate(row_ids):
                v = df.loc[(df["row"] == i) & (df["group"] == g), "value"].to_numpy(float)
                if not len(v):
                    continue
                centre, l, h_ = _summary(v, err)
                xs.append(ci), ys.append(centre), lo.append(centre - l), hi.append(h_ - centre)
                if show_points:
                    ax.scatter(np.full(len(v), ci) + _jitter(len(v), st.n("jitter", 0.06, 0, 0.45), ci * 100 + j), v,
                               s=(size * 0.55) ** 2, color=c, alpha=0.45, zorder=2, linewidth=0)
            yerr = [np.zeros(len(ys)), hi] if st.s("errDir", "both") == "up" else [lo, hi]
            ax.errorbar(xs, ys, yerr=yerr, marker=mk, markerfacecolor=face, markeredgecolor=edge,
                        markeredgewidth=st.n("markerEdge", 0.8, 0, 5), color=c, ecolor=c, markersize=size, lw=lw,
                        ls=st.group(g).get("line") or "-", elinewidth=ew, capsize=st.n("capSize", 3, 0, 30),
                        capthick=ew, zorder=3, label=g)
        ax.set_xticks(range(len(row_ids)))
        _rotate_labels(ax, st, [row_name[i] for i in row_ids])
        ax.set_xlim(-0.4, len(row_ids) - 0.6)
        if st.b("yLog"):
            ax.set_yscale("log")
        return None, {}, True
    for ci, i in enumerate(row_ids):
        for j, g in enumerate(names):
            c = st.color(g, j)
            v = df.loc[(df["row"] == i) & (df["group"] == g), "value"].to_numpy(float)
            x = ci + (j - (k - 1) / 2) * w
            xpos[(row_name[i], g)] = x
            if not len(v):
                continue
            centre, lo, hi = _summary(v, err)
            ax.bar(x, centre, width=w * st.n("barWidth", 0.9, 0.05, 1), color=c, edgecolor="black",
                   linewidth=st.n("barEdge", 0.8, 0, 5), alpha=st.n("barAlpha", 0.85, 0, 1), zorder=2,
                   label=g if ci == 0 else None)
            if err != "none" and len(v) > 1:
                _errorbar(ax, st, x, centre, lo, hi, cap_default=3.0)
            if show_points:
                _points(ax, st, x, v, c, st.marker(g, j), False, ci * 100 + j, w * 0.2, size_default=3.8)
            tops[x] = max(float(np.max(v)) if show_points else centre, hi)
    ax.set_xticks(range(len(row_ids)))
    _rotate_labels(ax, st, [row_name[i] for i in row_ids])
    ax.set_xlim(-0.6, len(row_ids) - 0.4)
    ylog = st.b("yLog")
    if ylog:
        ax.set_yscale("log")
    elif st.opt("yMin") is None and min(ax.get_ylim()) >= 0:
        ax.set_ylim(bottom=0)
    br = _Brackets(ax, ylog, st)
    for c in st.spec.get("comparisons") or []:
        a, b = xpos.get((c.get("row"), c.get("a"))), xpos.get((c.get("row"), c.get("b")))
        if a is not None and b is not None:
            br.add(a, b, c.get("p"))
    return br, tops, True


def _draw_xy(ax, table: dict, st: Style):
    if is_summary(table):
        return _draw_xy_entered(ax, table, st)
    df = to_long(table)
    names = st.visible([g for g in map(str, table.get("groups", [])) if (df["group"] == g).any()])
    if df.empty or not names:
        raise TableError(tr("表示するデータがありません。X 列に数値が入っているか確認してください。", "There are no data to plot. Check that the X column holds numbers."))
    err = st.s("error", "sd")
    curves = {c.get("group"): c for c in (st.spec.get("curves") or []) if not c.get("alt")}
    alt_curves = [c for c in (st.spec.get("curves") or []) if c.get("alt")]  # a second curve per data set (comparison of two models)
    size = st.n("markerSize", 5.5, 0.5, 30)
    edge = st.n("markerEdge", 0.8, 0, 5)
    lw = st.n("lineWidth", 1.4, 0.1, 8)
    ew = st.n("errWidth", 0.9, 0.1, 6)
    for j, g in enumerate(names):
        c = st.color(g, j)
        mk = st.marker(g, j)
        ls = st.group(g).get("line") or "-"
        face, edgec = st.point_colors(c, True)
        d = df[df["group"] == g]
        xs = np.sort(d["x"].unique())
        if st.b("showPoints") and err == "none":
            ax.scatter(d["x"], d["value"], s=size ** 2, marker=mk, facecolor=face, edgecolor=edgec,
                       linewidth=edge, zorder=3, label=g, alpha=st.n("pointAlpha", 1, 0.05, 1))
            ys = np.array([d.loc[d["x"] == x, "value"].mean() for x in xs])
        else:
            summ = [_summary(d.loc[d["x"] == x, "value"].to_numpy(float), err) for x in xs]
            ys = np.array([s[0] for s in summ])
            lo = np.array([s[1] for s in summ])
            hi = np.array([s[2] for s in summ])
            yerr = [np.zeros_like(ys), hi - ys] if st.s("errDir", "both") == "up" else [ys - lo, hi - ys]
            xe = _x_errors(table)
            ax.errorbar(xs, ys, yerr=yerr, xerr=[xe.get(x, 0.0) for x in xs] if xe else None, fmt=mk, markerfacecolor=face, markeredgecolor=edgec, markeredgewidth=edge,
                        ecolor=c, markersize=size, elinewidth=ew, capsize=st.n("capSize", 3, 0, 30), capthick=ew,
                        zorder=3, label=g, linestyle="none")
            if st.b("showPoints"):
                ax.scatter(d["x"], d["value"], s=(size * 0.55) ** 2, color=c, alpha=0.45, zorder=2, linewidth=0)
        if g in curves:
            ax.plot(curves[g]["x"], curves[g]["y"], color=c, lw=lw, ls=ls, zorder=2, label=curves[g].get("label"))
        elif st.b("connect"):
            ax.plot(xs, ys, color=c, lw=lw, ls=ls, zorder=2)
        for a in alt_curves:
            if a.get("group") == g:
                ax.plot(a["x"], a["y"], color=c, lw=lw, ls=a.get("line") or "--", zorder=2, label=a.get("label"))
    if st.b("xLog"):
        ax.set_xscale("log")
    if st.b("yLog"):
        ax.set_yscale("log")
    return None, {}, len(names) > 1 or bool(alt_curves)


def _draw_nested(ax, table: dict, st: Style):
    """Nested data: each subcolumn's values side by side within its column, with the column mean."""
    if st.s("style") == "superplot":  # values coloured by biological replicate, replicate means, mean and error of those means
        from .superplot import draw as draw_superplot
        return draw_superplot(ax, table, st)
    from .nested import nested_long
    d = nested_long(table)
    names = st.visible([g for g in map(str, table.get("groups", [])) if (d["trt"] == g).any()])
    if not names:
        raise TableError(tr("表示するデータがありません。", "There are no data to plot."))
    size = st.n("markerSize", 4.5, 0.5, 30)
    tops = {}
    for i, g in enumerate(names):
        c = st.color(g, i)
        sub = sorted(d.loc[d["trt"] == g, "k"].unique())
        w = 0.8 / max(1, len(sub))
        for j, k in enumerate(sub):
            v = d.loc[(d["trt"] == g) & (d["k"] == k), "y"].to_numpy(float)
            x = i + (j - (len(sub) - 1) / 2) * w
            face, edge = st.point_colors(c, True)
            ax.scatter(x + _jitter(len(v), w * 0.18, i * 100 + j), v, s=size ** 2, marker=st.marker(g, i), facecolor=face, edgecolor=edge,
                       linewidth=st.n("markerEdge", 0.8, 0, 5), zorder=3, alpha=st.n("pointAlpha", 0.9, 0.05, 1))
            ax.plot([x - w * 0.35, x + w * 0.35], [v.mean()] * 2, color=c, lw=st.n("meanWidth", 1.0, 0.1, 6), zorder=4)
        allv = d.loc[d["trt"] == g, "y"].to_numpy(float)
        ax.plot([i - 0.45, i + 0.45], [allv.mean()] * 2, color="black", lw=st.n("meanWidth", 1.0, 0.1, 6) * 1.4, zorder=5)
        tops[float(i)] = float(allv.max())
    ax.set_xticks(range(len(names)))
    _rotate_labels(ax, st, names)
    ax.set_xlim(-0.6, len(names) - 0.4)
    if st.b("yLog"):
        ax.set_yscale("log")
    return None, tops, False


def _draw_survival(ax, table: dict, st: Style):
    """Kaplan-Meier staircase per group, censored subjects as ticks."""
    from .survival import km, subjects  # here, so that plots does not need scikit-survival until used
    data, _ = subjects(table, st.spec.get("codes") or {})
    names = st.visible(list(data))
    if not names:
        raise TableError(tr("表示するデータがありません。", "There are no data to plot."))
    scale = 1 if st.s("survScale", "percent") == "fraction" else 100
    lw = st.n("lineWidth", 1.4, 0.1, 8)
    size = st.n("markerSize", 5.5, 0.5, 30)
    for j, g in enumerate(names):
        c = st.color(g, j)
        t, e = data[g]
        tt, s, lo, hi = km(t, e, 0.95)
        if st.s("survError", "none") == "ci":
            ax.fill_between(tt, np.nan_to_num(lo, nan=0) * scale, np.nan_to_num(hi, nan=0) * scale, step="post", color=c, alpha=0.18, linewidth=0, zorder=1)
        # the last step runs on to the last subject's time (censored subjects extend the curve)
        xs, ys = np.r_[tt, max(t.max(), tt[-1])], np.r_[s, s[-1]] * scale
        ax.step(xs, ys, where="post", color=c, lw=lw, ls=st.group(g).get("line") or "-", zorder=3, label=g)
        if st.b("censorTicks", True):
            ct = t[~e]
            if len(ct):
                sv = s[np.searchsorted(tt, ct, side="right") - 1] * scale
                ax.scatter(ct, sv, marker="|", s=(size * 1.2) ** 2, color=c, linewidths=lw, zorder=4)
    ax.set_ylim(0, 1.05 * scale)
    lo_x = 0.0
    ax.set_xlim(left=lo_x)
    if not st.spec.get("yLabel"):
        ax.set_ylabel(tr("生存率 (%)", "Percent survival") if scale == 100 else tr("生存率", "Fraction survival"))
    return None, {}, len(names) > 1


def _draw_pie(ax, table: dict, st: Style):
    """Pie (or donut) chart of one column of a Parts-of-whole table."""
    from .contingency import _counts_any
    m, rnames, cnames = _counts_any(table)
    if not cnames:
        raise TableError(tr("表示するデータがありません。", "There are no data to plot."))
    col = st.s("pieColumn", cnames[0])
    j = cnames.index(col) if col in cnames else 0
    v = m[:, j]
    keep = v > 0
    vals, labels = v[keep], [r for r, k in zip(rnames, keep) if k]
    if (v < 0).any() or not len(vals):
        raise TableError(tr("円グラフには 0 以上の値が必要です。", "A pie chart needs values of zero or more."))
    colors = [st.color(lab, i) for i, lab in enumerate(labels)]
    show = st.s("pieLabels", "percent")
    fs = st.n("fontSize", 10, 3, 40)
    fmt = (lambda q: f"{q:.{int(st.n('pieDecimals', 0, 0, 4))}f}%") if show in ("percent", "both") else None
    wedge = {"edgecolor": "white" if st.s("pieEdge", "white") == "white" else "black", "linewidth": st.n("barEdge", 0.8, 0, 5)}
    if st.b("donut"):
        wedge["width"] = 0.45
    wedges, *_ = ax.pie(vals, colors=colors, autopct=fmt, startangle=90, counterclock=False, wedgeprops=wedge,
                        pctdistance=0.78 if st.b("donut") else 0.65, textprops={"fontsize": fs},
                        labels=labels if show in ("names", "both") else None)
    for w, lab in zip(wedges, labels):
        w.set_label(lab)
    ax.set_aspect("equal")
    if not st.spec.get("title"):
        ax.set_title(cnames[j], fontsize=st.n("titleSize", fs + 1, 3, 60))
    return None, {}, show not in ("names", "both")


def _draw_xy_entered(ax, table: dict, st: Style):
    sc = summary_cells(table)
    names = st.visible([g for g in map(str, table.get("groups", [])) if (sc["group"] == g).any()])
    if sc.empty or not names:
        raise TableError(tr("表示するデータがありません。X 列に数値が入っているか確認してください。", "There are no data to plot. Check that the X column holds numbers."))
    err = st.s("error", "sd")
    curves = {c.get("group"): c for c in (st.spec.get("curves") or [])}
    size, edge, lw, ew = st.n("markerSize", 5.5, 0.5, 30), st.n("markerEdge", 0.8, 0, 5), st.n("lineWidth", 1.4, 0.1, 8), st.n("errWidth", 0.9, 0.1, 6)
    xerr = _x_errors(table)
    for j, g in enumerate(names):
        c, mk = st.color(g, j), st.marker(g, j)
        face, edgec = st.point_colors(c, True)
        d = sc[sc["group"] == g].sort_values("x")
        parts = [_entered(r, err) for _, r in d.iterrows()]
        xs = d["x"].to_numpy(float)
        ys = np.array([p_[0] for p_ in parts])
        lo, hi = np.array([p_[1] for p_ in parts]), np.array([p_[2] for p_ in parts])
        yerr = [np.zeros_like(ys), hi - ys] if st.s("errDir", "both") == "up" else [ys - lo, hi - ys]
        xe = [xerr.get(x, 0.0) for x in xs] if xerr else None
        ax.errorbar(xs, ys, yerr=yerr, xerr=xe, fmt=mk, markerfacecolor=face, markeredgecolor=edgec, markeredgewidth=edge, ecolor=c, markersize=size,
                    elinewidth=ew, capsize=st.n("capSize", 3, 0, 30), capthick=ew, zorder=3, label=g, linestyle="none")
        if g in curves:
            ax.plot(curves[g]["x"], curves[g]["y"], color=c, lw=lw, ls=st.group(g).get("line") or "-", zorder=2)
        elif st.b("connect"):
            ax.plot(xs, ys, color=c, lw=lw, ls=st.group(g).get("line") or "-", zorder=2)
    if st.b("xLog"):
        ax.set_xscale("log")
    if st.b("yLog"):
        ax.set_yscale("log")
    return None, {}, len(names) > 1


def _draw_grouped_entered(ax, table: dict, st: Style):
    sc = summary_cells(table)
    names = st.visible([g for g in map(str, table.get("groups", [])) if (sc["group"] == g).any()])
    if sc.empty or not names:
        raise TableError(tr("表示するデータがありません。", "There are no data to plot."))
    row_ids = sorted(sc["row"].unique())
    row_name = {i: sc.loc[sc["row"] == i, "row_label"].iloc[0] or tr(f"行 {i + 1}", f"Row {i + 1}") for i in row_ids}
    err = st.s("error", "sd")
    k = len(names)
    w = st.n("clusterWidth", 0.8, 0.1, 1) / k
    tops, xpos = {}, {}
    if st.s("style", "bar") == "stacked":
        cells = {}
        for _, r in sc[sc["group"].isin(names)].iterrows():
            cells[(r["row"], r["group"])] = _entered(r, err)
        return _draw_stacked(ax, st, cells, row_ids, row_name, names)
    line = st.s("style", "bar") == "line"
    for j, g in enumerate(names):
        c = st.color(g, j)
        pts = []
        for ci, i in enumerate(row_ids):
            r = sc[(sc["row"] == i) & (sc["group"] == g)]
            if r.empty:
                continue
            centre, lo, hi = _entered(r.iloc[0], err)
            x = ci if line else ci + (j - (k - 1) / 2) * w
            xpos[(row_name[i], g)] = x
            pts.append((x, centre, lo, hi))
            if not line:
                ax.bar(x, centre, width=w * st.n("barWidth", 0.9, 0.05, 1), color=c, edgecolor="black", linewidth=st.n("barEdge", 0.8, 0, 5),
                       alpha=st.n("barAlpha", 0.85, 0, 1), zorder=2, label=g if ci == 0 else None)
                if hi != lo:
                    _errorbar(ax, st, x, centre, lo, hi, cap_default=3.0)
            tops[x] = max(centre, hi)
        if line and pts:
            xs, ys, lo, hi = (np.array(v) for v in zip(*pts))
            yerr = [np.zeros_like(ys), hi - ys] if st.s("errDir", "both") == "up" else [ys - lo, hi - ys]
            ew = st.n("errWidth", 0.9, 0.1, 6)
            ax.errorbar(xs, ys, yerr=yerr, marker=MARKERS[j % len(MARKERS)], color=c, ecolor=c, markersize=st.n("markerSize", 5.5, 0.5, 30), lw=st.n("lineWidth", 1.4, 0.1, 8),
                        elinewidth=ew, capsize=st.n("capSize", 3, 0, 30), capthick=ew, zorder=3, label=g)
    ax.set_xticks(range(len(row_ids)))
    _rotate_labels(ax, st, [row_name[i] for i in row_ids])
    ax.set_xlim(-0.6, len(row_ids) - 0.4)
    if st.b("yLog"):
        ax.set_yscale("log")
    elif st.opt("yMin") is None and min(ax.get_ylim()) >= 0:
        ax.set_ylim(bottom=0)
    br = _Brackets(ax, st.b("yLog"), st)
    for cmp in st.spec.get("comparisons") or []:
        a_, b_ = xpos.get((cmp.get("row"), cmp.get("a"))), xpos.get((cmp.get("row"), cmp.get("b")))
        if a_ is not None and b_ is not None:
            br.add(a_, b_, cmp.get("p"))
    return br, tops, True


class _PlainLog(ticker.LogFormatterMathtext):
    """Labels of a log axis as ordinary numbers (0.3, 1, 3, 10) instead of powers of ten; which ticks get a label is matplotlib's own choice."""
    def __call__(self, x, pos=None):
        label = super().__call__(x, pos)
        return f"{x:.15g}" if label and 1e-4 < x < 1e6 else label


def _plain_log(axis) -> None:
    axis.set_major_formatter(_PlainLog())
    axis.set_minor_formatter(_PlainLog(minor_thresholds=(1, 0.4)))


def _axis_ticks(axis, st: Style, prefix: str, log: bool):
    step, minor, dec = st.opt(prefix + "Step"), st.opt(prefix + "Minor"), st.opt(prefix + "Decimals")
    if not log:
        if step and step > 0:
            lo, hi = axis.get_view_interval()
            if abs(hi - lo) / step <= 200:  # guard against a typo creating thousands of ticks
                axis.set_major_locator(ticker.MultipleLocator(step))
        if minor and minor >= 2:
            axis.set_minor_locator(ticker.AutoMinorLocator(int(min(minor, 10))))
        if dec is not None and dec >= 0:
            axis.set_major_formatter(ticker.FormatStrFormatter(f"%.{int(min(dec, 8))}f"))


def _finish_axes(ax, st: Style, kind: str, bracket_top, want_legend: bool):
    spec = st.spec
    aw = st.n("axisWidth", 0.8, 0.1, 5)
    box = st.s("frame", "open") == "box"
    for side in ("top", "right"):
        ax.spines[side].set_visible(box)
    for side in ax.spines:
        ax.spines[side].set_linewidth(aw)
    tl = st.n("tickLength", 4, 0, 20)
    ax.tick_params(which="major", direction=st.s("tickDir", "out"), length=tl, width=st.n("tickWidth", aw, 0.1, 5))
    ax.tick_params(which="minor", direction=st.s("tickDir", "out"), length=tl * 0.6, width=st.n("tickWidth", aw, 0.1, 5) * 0.8)
    fs = st.n("fontSize", 10, 3, 40)
    if spec.get("title"):
        ax.set_title(spec["title"], fontsize=st.n("titleSize", fs + 1, 3, 60),
                     fontweight="bold" if st.b("titleBold") else "normal")
    lab = dict(fontsize=st.n("labelSize", fs, 3, 60), fontweight="bold" if st.b("labelBold") else "normal")
    if spec.get("xLabel"):
        ax.set_xlabel(spec["xLabel"], **lab)
    if spec.get("yLabel"):
        ax.set_ylabel(spec["yLabel"], **lab)
    ax.tick_params(labelsize=st.n("tickSize", fs, 3, 60))

    if spec.get("arrows"):  # the automatic ranges hold the arrows (biplot) as well as the points; an arrow that ends outside the axes is not drawn
        ax.update_datalim([(0.0, 0.0)] + [(a["x"], a["y"]) for a in spec["arrows"]])
        ax.autoscale_view()
    # ranges first, then ticks (tick spacing depends on the final range)
    lo, hi = ax.get_ylim()
    if bracket_top is not None and bracket_top > hi:
        hi = bracket_top
    # reference lines (e.g. the limits of agreement of a Bland-Altman plot) stay inside the automatic range
    refs_ = [y for y in (_num(part.strip()) for part in str(spec.get("hLines") or "").replace("、", ",").split(",")) if y is not None]
    if refs_ and not st.b("yLog"):
        pad = 0.05 * ((max(refs_ + [hi]) - min(refs_ + [lo])) or 1)
        lo, hi = min(lo, min(refs_) - pad), max(hi, max(refs_) + pad)
    ymin, ymax = st.opt("yMin"), st.opt("yMax")
    if st.b("yLog"):
        ymin = ymin if ymin and ymin > 0 else None
        ymax = ymax if ymax and ymax > 0 else None
    ax.set_ylim(lo if ymin is None else ymin, hi if ymax is None else ymax)
    if kind == "xy":
        xmin, xmax = st.opt("xMin"), st.opt("xMax")
        if st.b("xLog"):
            xmin = xmin if xmin and xmin > 0 else None
            xmax = xmax if xmax and xmax > 0 else None
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo if xmin is None else xmin, hi if xmax is None else xmax)
        _axis_ticks(ax.xaxis, st, "x", st.b("xLog"))
        rot = st.n("xRotate", 0, -90, 90)
        if rot:
            ax.tick_params(axis="x", labelrotation=rot)
    if st.b("yLog") and spec.get("logPlain"):  # graphs whose values are read as ordinary numbers (Bayes factors)
        _plain_log(ax.yaxis)
    _axis_ticks(ax.yaxis, st, "y", st.b("yLog"))

    if st.b("gridY"):
        ax.grid(axis="y", color="#cccccc", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
    for part in str(spec.get("hLines") or "").replace("、", ",").split(","):
        y = _num(part.strip())
        if y is not None:
            ax.axhline(y, color="black", linewidth=aw, linestyle=(0, (4, 3)), zorder=1)
    for part in str(spec.get("vLines") or "").replace("、", ",").split(","):
        x = _num(part.strip())
        if x is not None:
            ax.axvline(x, color="black", linewidth=aw, linestyle=(0, (4, 3)), zorder=1)
    # labelled points and arrows from the origin (PCA loading plots and biplots)
    old_fs = st.n("labelSize", fs - 2, 3, 60)  # without a setting of their own, as before: axis-title size if set, else base - 2
    lab_fs = st.n("pointLabelSize", old_fs, 3, 60)  # labels of points
    arrow_fs = st.n("arrowLabelSize", old_fs, 3, 60)  # names of arrows
    arrow_texts = []
    own_colour = st.s("arrowColor")  # the user's colour for the arrows and their names
    own_colour = own_colour if matplotlib.colors.is_color_like(own_colour) else ""
    arrow_lw = st.n("arrowWidth", aw * 1.2, 0.1, 20)  # the user's thickness (pt); without one, as before
    arrow_head = 10 * max(1.0, arrow_lw / (aw * 1.2))  # 10 = matplotlib's default head; a thicker arrow gets a head in proportion
    arrow_head = st.n("arrowHeadSize", arrow_head, 1, 200)  # the user's head size (matplotlib's mutation_scale; 10 = the usual head)
    for a in spec.get("arrows") or []:
        a = {**a, "color": own_colour or a.get("color", "#c0392b")}
        ax.annotate("", xy=(a["x"], a["y"]), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=a["color"], lw=arrow_lw, mutation_scale=arrow_head), zorder=4)
        arrow_texts.append(ax.annotate(str(a.get("text", "")), (a["x"], a["y"]), xytext=(3, 3), textcoords="offset points", fontsize=arrow_fs, color=a.get("color", "#c0392b"), zorder=5))
    point_labels = spec.get("labels") or []
    repel = bool(spec.get("labelRepel")) and len(point_labels) > 1
    if not repel:
        for p in point_labels:
            ax.annotate(str(p.get("text", "")), (p["x"], p["y"]), xytext=(4, 3), textcoords="offset points", fontsize=lab_fs, zorder=5)

    if want_legend and st.b("legend", True):
        handles, labels = ax.get_legend_handles_labels()
        if handles and getattr(ax, "_statbench_reverse_legend", False):
            handles, labels = handles[::-1], labels[::-1]
        if handles:
            pos = st.s("legendPos", "right")
            kw = dict(frameon=st.b("legendFrame"), fontsize=st.n("legendSize", fs - 1, 3, 60))
            if pos == "right":
                ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.01, 1.0), **kw)
            elif pos == "top":
                ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(labels), **kw)
            else:
                ax.legend(handles, labels, loc=pos if pos in (
                    "upper right", "upper left", "lower right", "lower left", "best") else "best", **kw)
    if repel:  # last, when the axes have their final ranges: the labels are moved apart and joined to their points by thin lines
        _repel_labels(ax, point_labels, lab_fs, arrow_texts, bool(spec.get("labelAvoidLines")))


def _line_points(ax) -> np.ndarray:
    """Points along every drawn line (curves and reference lines) inside the axes, about 4 pt apart, in data coordinates."""
    ax.figure.canvas.draw()  # the final size of the axes
    box, step, out = ax.bbox, ax.figure.dpi * 4 / 72, []
    for line in ax.get_lines():
        if line.get_linestyle() in ("None", "none", "", " "):
            continue
        xy = line.get_transform().transform(np.asarray(line.get_xydata(), float))
        for a, b in zip(xy[:-1], xy[1:]):
            if np.isfinite(a).all() and np.isfinite(b).all():
                out.append(a + (b - a) * np.linspace(0, 1, int(min(np.hypot(*(b - a)) / step, 400)) + 2)[:, None])
    if not out:
        return np.empty((0, 2))
    pts = np.vstack(out)
    pts = pts[(pts[:, 0] >= box.x0) & (pts[:, 0] <= box.x1) & (pts[:, 1] >= box.y0) & (pts[:, 1] <= box.y1)]
    return ax.transData.inverted().transform(pts) if len(pts) else np.empty((0, 2))


def _repel_labels(ax, point_labels: list, fontsize: float, fixed: list, avoid_lines: bool = False) -> None:
    """Labels that do not overlap each other, the points or the fixed texts (the names at the biplot arrows), nor the drawn lines if asked for; adjustText.
    A fixed number of iterations, not a time limit, so the same graph always comes out the same."""
    try:
        from adjustText import adjust_text
    except ImportError:  # the library is missing: labels at their points, as without the option
        for p in point_labels:
            ax.annotate(str(p.get("text", "")), (p["x"], p["y"]), xytext=(4, 3), textcoords="offset points", fontsize=fontsize, zorder=5)
        return
    texts = [ax.text(p["x"], p["y"], str(p.get("text", "")), fontsize=fontsize, zorder=5) for p in point_labels]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        more = _line_points(ax) if avoid_lines and len(texts) <= 20 else np.empty((0, 2))  # with many labels there is no room to keep clear of the lines, and it is slow
        adjust_text(texts, x=[p["x"] for p in point_labels] + more[:, 0].tolist(), y=[p["y"] for p in point_labels] + more[:, 1].tolist(),
                    target_x=[p["x"] for p in point_labels], target_y=[p["y"] for p in point_labels], objects=fixed or None, ax=ax, iter_lim=300,
                    arrowprops=dict(arrowstyle="-", color="#555555", lw=0.5, shrinkA=1, shrinkB=3))


def _graph_size(st: Style, table: dict) -> tuple[float, float]:
    """Width and height of a graph in inches (its own setting, or the default for its kind; a forest plot grows with its number of studies)."""
    kind = table.get("type", "column")
    w_in = st.opt("widthMm") / 25.4 if st.opt("widthMm") else st.opt("width")
    h_in = st.opt("heightMm") / 25.4 if st.opt("heightMm") else st.opt("height")
    return (min(40, max(1, w_in or (4.2 if kind in ("xy", "survival", "parts") else 3.6 if kind == "column" else 4.8))),
            min(40, max(1, h_in or (max(3.2, 0.9 + 0.24 * (len(table.get("studies") or []) + len(table.get("pooled") or []))) if kind == "forest" else 3.2))))


def mv_graph(table: dict, spec: dict) -> tuple[dict, dict]:
    """A graph of a Multiple-variables table (bubble plots, bar / box / violin /
    scatter graphs): with a categorical X the table becomes a Column table (one data set per level);
    with a numeric X it becomes a bubble plot (point size and colour from other variables)."""
    from .correlation import mv_frame
    w = mv_frame(table)
    cols = list(w.columns)
    is_cat = {c: isinstance(w[c].dtype, pd.CategoricalDtype) for c in cols}
    x = spec.get("mvX") if spec.get("mvX") in cols else next((c for c in cols if is_cat[c]), cols[0] if cols else None)
    y = spec.get("mvY") if spec.get("mvY") in cols and spec.get("mvY") != x else next((c for c in cols if c != x and not is_cat[c]), None)
    if x is None or y is None or is_cat[y]:
        raise TableError(tr("グラフの Y にする数値の変数がありません。", "There is no numeric variable to plot on Y."))
    out = {**spec, "yLabel": spec.get("yLabel") or y}
    if is_cat[x]:
        d = w[[x, y]].dropna()
        levels = [lv for lv in w[x].cat.categories if (d[x] == lv).any()]
        vals = [d.loc[d[x] == lv, y].to_numpy(float) for lv in levels]
        n = max((len(v) for v in vals), default=0)
        tab = {"type": "column", "groups": levels, "nrep": 1, "values": [[[repr(float(v[i]))] if i < len(v) else [] for v in vals] for i in range(n)]}
        return tab, {**out, "xLabel": spec.get("xLabel") or x}
    color, size = spec.get("mvColor"), spec.get("mvSize")
    keep = [x, y] + [c for c in (color, size) if c in cols]
    d = w[keep].dropna()
    return {"type": "bubble", "x": d[x].tolist(), "y": d[y].tolist(), "xTitle": x,
            "color": None if color not in cols else [str(v) if is_cat[color] else float(v) for v in d[color]], "colorName": color if color in cols else None,
            "colorIsCat": bool(color in cols and is_cat[color]),
            "size": None if size not in cols or is_cat[size] else d[size].astype(float).tolist(), "sizeName": size if size in cols else None}, {**out, "xLabel": spec.get("xLabel") or x}


def _draw_bubble(ax, table: dict, st: "Style") -> None:
    """Bubble plot: X and Y from two variables; symbol size and colour from others."""
    xs, ys = np.asarray(table["x"], float), np.asarray(table["y"], float)
    size = table.get("size")
    base = st.n("markerSize", 6, 0.5, 30)
    if size is not None:
        sv = np.asarray(size, float)
        lo, hi = np.nanmin(sv), np.nanmax(sv)
        s = (base * (0.5 + 1.5 * (sv - lo) / (hi - lo if hi > lo else 1))) ** 2
    else:
        s = np.full(len(xs), base ** 2)
    alpha = st.n("pointAlpha", 0.7 if size is not None else 1, 0.05, 1)
    color = table.get("color")
    if color is not None and table.get("colorIsCat"):
        levels = list(dict.fromkeys(color))
        for j, lv in enumerate(levels):
            m = np.array([c == lv for c in color])
            ax.scatter(xs[m], ys[m], s=s[m], color=st.color(lv, j), alpha=alpha, edgecolor="black", linewidth=0.4, label=f"{table.get('colorName')} = {lv}", zorder=3)
            if st.b("hulls") and m.sum() >= 3:  # convex hulls around each group
                from scipy.spatial import ConvexHull, QhullError
                pts = np.c_[xs[m], ys[m]]
                try:
                    hull = ConvexHull(pts)
                    ring = pts[np.r_[hull.vertices, hull.vertices[:1]]]
                    ax.fill(ring[:, 0], ring[:, 1], color=st.color(lv, j), alpha=0.15, zorder=1)
                    ax.plot(ring[:, 0], ring[:, 1], color=st.color(lv, j), lw=1, zorder=2)
                except QhullError:
                    pass
        if st.b("legend", True):
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    elif color is not None:
        sc = ax.scatter(xs, ys, s=s, c=np.asarray(color, float), cmap=st.s("cmap", "viridis"), alpha=alpha, edgecolor="black", linewidth=0.4, zorder=3)
        ax.figure.colorbar(sc, ax=ax, shrink=0.8, label=table.get("colorName") or "")
    else:
        ax.scatter(xs, ys, s=s, color=st.color("pts", 0), alpha=alpha, edgecolor="black", linewidth=0.4, zorder=3)
    if table.get("line"):  # a fitted line through the points (robust regression)
        ax.plot(table["line"]["x"], table["line"]["y"], color=st.s("lineColor", "black"), lw=st.n("lineWidth", 1.4, 0.1, 8), zorder=2)
    ax.set_xlabel(st.spec.get("xLabel") or table.get("xTitle") or "")
    ax.set_ylabel(st.spec.get("yLabel") or "")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if table.get("sizeName") and size is not None:  # below the title of the X axis, so that a long name does not narrow the graph
        if not ax.get_xlabel():
            ax.set_xlabel(" ")
        ax.annotate(tr(f"点の大きさ: {table['sizeName']}", f"Symbol size: {table['sizeName']}"), xy=(0.5, 0.0), xycoords=ax.xaxis.label, xytext=(0, -4), textcoords="offset points",
                    fontsize=st.n("fontSize", 10, 3, 40) * 0.8, ha="center", va="top", annotation_clip=False)


def _draw_dendrogram(ax, table: dict, st: "Style") -> None:
    """Dendrogram of a hierarchical clustering; branches coloured by cluster when clusters are defined."""
    from scipy.cluster.hierarchy import dendrogram
    Z = np.asarray(table["linkage"], float)
    labels = table.get("labels")
    member = table.get("clusters")
    thr = None
    if member:
        k = len(set(member))
        thr = float(Z[-(k - 1), 2]) if k > 1 else None
    pal = [st.color(f"c{i}", i) for i in range(10)]
    from scipy.cluster import hierarchy
    hierarchy.set_link_color_palette([matplotlib.colors.to_hex(c) for c in pal])
    dendrogram(Z, labels=labels, ax=ax, color_threshold=thr if thr is not None else 0, above_threshold_color="#555555",
               leaf_font_size=st.n("labelSize", st.n("fontSize", 10, 3, 40) - 2, 3, 60), leaf_rotation=90 if len(labels or []) > 12 else 0)
    hierarchy.set_link_color_palette(None)
    if thr is not None:
        ax.axhline(thr, color="#999999", linewidth=0.8, linestyle=(0, (4, 3)))
    ax.set_ylabel(st.spec.get("yLabel") or tr("結合の高さ", "Height"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if st.spec.get("title"):
        ax.set_title(st.spec["title"])


def _draw_heatmap(ax, table: dict, st: "Style") -> None:
    """Heat map of the scaled data, rows and columns in dendrogram order."""
    from scipy.cluster.hierarchy import leaves_list
    m = np.asarray(table["matrix"], float)
    rows, cols = list(table["rows"]), list(table["cols"])
    ri = leaves_list(np.asarray(table["rowLinkage"], float)) if table.get("rowLinkage") else np.arange(len(rows))
    ci = leaves_list(np.asarray(table["colLinkage"], float)) if table.get("colLinkage") else np.arange(len(cols))
    m = m[np.ix_(ri, ci)]
    lim = float(np.nanmax(np.abs(m))) or 1.0
    vmin, vmax = st.opt("vmin"), st.opt("vmax")
    im = ax.imshow(m, aspect="auto" if not st.b("annotate") else "equal", cmap=st.s("cmap", "RdBu_r"), vmin=-lim if vmin is None else vmin, vmax=lim if vmax is None else vmax, interpolation="nearest")
    if st.b("annotate") and m.size <= 400:  # the values in the cells (correlation matrix)
        for (i, j), v in np.ndenumerate(m):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=st.n("labelSize", st.n("fontSize", 10, 3, 40) - 3, 3, 60),
                        color="white" if abs(v) > 0.6 * (vmax or lim) else "black")
    fs = st.n("labelSize", st.n("fontSize", 10, 3, 40) - 2, 3, 60)
    ax.set_xticks(range(len(ci)), [cols[i] for i in ci], rotation=90, fontsize=fs)
    ax.set_yticks(range(len(ri)), [rows[i] for i in ri], fontsize=fs if len(ri) <= 60 else 0)
    ax.figure.colorbar(im, ax=ax, shrink=0.8)
    if st.spec.get("title"):
        ax.set_title(st.spec["title"])


def _draw_survcurves(ax, table: dict, st: "Style") -> None:
    """Estimated survival curves from a Cox model, as staircases."""
    scale = 1 if st.s("survScale", "percent") == "fraction" else 100
    for j, c in enumerate(table.get("curves") or []):
        # optional per curve: "color" (index into the colour scheme), "ls" (line pattern), "lo" / "hi" (confidence limits)
        colour = st.color(c["name"], int(c["color"]) if c.get("color") is not None else j)
        ax.step(c["t"], np.asarray(c["s"], float) * scale, where="post", color=colour, lw=st.n("lineWidth", 1.4, 0.1, 8), ls=c.get("ls") or "-", label=c["name"])
        if st.s("survError", "none") == "ci" and c.get("lo") is not None and c.get("hi") is not None:
            lo_, hi_, mid = (np.array([np.nan if v is None else v for v in c[k]], float) for k in ("lo", "hi", "s"))
            ax.fill_between(c["t"], np.where(np.isfinite(lo_), lo_, mid) * scale, np.where(np.isfinite(hi_), hi_, mid) * scale, step="post", color=colour, alpha=0.18, linewidth=0, zorder=1)
    ax.set_ylim(0, 1.05 * scale)
    ax.set_xlim(left=0)
    ax.set_xlabel(st.spec.get("xLabel") or table.get("xTitle") or "")
    y_titles = table.get("yTitles") or [tr("生存率 (%)", "Percent survival"), tr("生存率", "Fraction survival")]  # [as percents, as fractions]
    ax.set_ylabel(st.spec.get("yLabel") or (y_titles[0] if scale == 100 else y_titles[1]))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if st.b("legend", True) and len(table.get("curves") or []) > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)


def _draw_forest(ax, table: dict, st: "Style") -> None:
    """Forest plot of a meta-analysis: one line per study (estimate and confidence interval, the area of the square
    in proportion to the study's weight), then the pooled estimates as diamonds that span their intervals."""
    studies, pooled = table.get("studies") or [], table.get("pooled") or []
    ratio = bool(table.get("ratio")) and st.b("forestExp", True)  # log ratios are shown as ratios on a log axis
    f = (lambda v: float(np.exp(v))) if ratio else float
    wkey = "w_fe" if st.s("forestWeights", "re") == "fe" else "w_re"
    wts = np.array([s.get(wkey) or 0.0 for s in studies], float)
    wmax = float(wts.max()) if len(wts) and wts.max() > 0 else 1.0
    base = st.n("markerSize", 7, 0.5, 30)
    lw = st.n("lineWidth", 1.2, 0.1, 8)
    fs = st.n("fontSize", 10, 3, 40)
    n = len(studies)
    c = st.color("studies", 0)
    ys, labels, texts = [], [], []
    for i, s in enumerate(studies):
        y = n + len(pooled) - i
        ax.plot([f(s["lo"]), f(s["hi"])], [y, y], color=c, lw=lw, zorder=2, solid_capstyle="butt")
        ax.scatter([f(s["eff"])], [y], s=max(base ** 2 * 4 * wts[i] / wmax, 4.0), marker="s", color=c, linewidth=0, zorder=3)
        ys.append(y), labels.append(s["name"]), texts.append(s)
    for j, s in enumerate(pooled):
        y = len(pooled) - j - 0.25
        cj = st.color(s["name"], j + 1)
        ax.fill([f(s["lo"]), f(s["eff"]), f(s["hi"]), f(s["eff"])], [y, y + 0.3, y, y - 0.3], color=cj, zorder=3, linewidth=0)
        ys.append(y), labels.append(s["name"]), texts.append(s)
    ax.axvline(1.0 if ratio else 0.0, color="black", linewidth=st.n("axisWidth", 0.8, 0.1, 5), linestyle=(0, (4, 3)), zorder=1)
    if st.b("forestLine", True) and pooled:  # a thin line at the last pooled estimate (random effects), through the studies
        ax.axvline(f(pooled[-1]["eff"]), color=st.color(pooled[-1]["name"], len(pooled)), linewidth=0.6, linestyle=(0, (1, 2)), zorder=1)
    if ratio:
        ax.set_xscale("log")
        _plain_log(ax.xaxis)
    ax.set_yticks(ys, labels)
    ax.set_ylim(0.2, n + len(pooled) + 0.7)
    ax.tick_params(axis="y", length=0)
    ax._statbench_forest = []  # the texts beside the plot; _fit_forest makes them smaller where the graph is narrow
    if st.b("forestValues", True):  # estimate and interval as text, to the right of the plot
        for y, s in zip(ys, texts):
            ax._statbench_forest += [ax.annotate(f"{f(s['eff']):.2f} [{f(s['lo']):.2f}, {f(s['hi']):.2f}]", xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                        fontsize=st.n("tickSize", fs, 3, 60) * 0.9, ha="left", va="center", annotation_clip=False)]
    ax.set_xlabel(st.spec.get("xLabel") or table.get("xTitle") or "")
    _finish_axes(ax, st, "xy", None, False)
    ax.spines["left"].set_visible(st.s("frame", "open") == "box")


def _draw_graph(ax, table: dict, st: Style) -> None:
    kind = table.get("type", "column")
    if kind == "forest":
        return _draw_forest(ax, table, st)
    if kind == "bubble":
        return _draw_bubble(ax, table, st)
    if kind == "survcurves":
        return _draw_survcurves(ax, table, st)
    if kind == "dendrogram":
        return _draw_dendrogram(ax, table, st)
    if kind == "heatmap":
        return _draw_heatmap(ax, table, st)
    draw = {"column": _draw_column, "xy": _draw_xy, "grouped": _draw_grouped, "contingency": _draw_grouped,
            "survival": _draw_survival, "parts": _draw_pie, "nested": _draw_nested}.get(kind)
    if draw is None:
        raise TableError(tr(f"この種類の表 ({kind}) にはグラフがありません。", f"There is no graph for this kind of table ({kind})."))
    br, tops, want_legend = draw(ax, table, st)
    if kind == "parts":  # no axes; only the title and the legend
        ax.set_axis_off()
        _pie_legend(ax, st, want_legend)
        return
    top = br.draw(tops) if br else None
    _finish_axes(ax, st, "xy" if kind == "survival" else kind, top, want_legend)
    if kind == "column" and isinstance(st.spec.get("estimation"), dict):
        _estimation_axis(ax, st)
    if kind == "survival" and st.b("riskTable"):
        _risk_table(ax, table, st)


def _risk_table_height(table: dict, st: "Style") -> float:
    """Inches added under a survival graph for its number-at-risk table (0 when there is none)."""
    if not st.b("riskTable"):
        return 0.0
    fs = st.n("fontSize", 10, 3, 40) * 0.85
    n = len([g for g in table.get("groups", [])])
    return ((n + 1) * fs * 1.5 + 8) / 72


def _risk_table(ax, table: dict, st: "Style") -> None:
    """The "Number at risk" table under a Kaplan-Meier graph, at the major ticks of the X axis.
    A subject counts as at risk at time t when its time is t or later (events and censorings at t
    included); with the option, the cumulative number censored up to and including t is added."""
    from .survival import subjects
    data, _ = subjects(table, st.spec.get("codes") or {})
    names = st.visible(list(data))
    lo, hi = ax.get_xlim()
    ticks = [t for t in ax.get_xticks() if lo - 1e-9 <= t <= hi + 1e-9]
    base_fs = st.n("fontSize", 10, 3, 40)
    fs = base_fs * 0.85
    show_cens = st.b("riskCensored")
    title = tr("リスク集合の大きさ(打ち切り数)", "Number at risk (number censored)") if show_cens else tr("リスク集合の大きさ", "Number at risk")
    line = fs * 1.5  # points per text line
    top = -(base_fs * 1.9 + (st.n("xLabelSize", base_fs, 3, 60) * 1.5 if (st.spec.get("xLabel") or table.get("xTitle")) else 0) + 6)  # below the tick labels (and the axis title)
    kw = dict(xycoords=("axes fraction", "axes fraction"), textcoords="offset points", fontsize=fs, va="top", annotation_clip=False)
    ax.annotate(title, xy=(0, 0), xytext=(-fs * 4, top), fontweight="bold", ha="left", **kw)
    for j, g in enumerate(names):
        t, e = data[g]
        y = top - (j + 1) * line
        ax.annotate(g, xy=(0, 0), xytext=(-fs * 2.5, y), ha="right", color=st.color(g, j), **kw)
        for x in ticks:
            n = int((t >= x).sum())
            txt = f"{n} ({int(((~e) & (t <= x)).sum())})" if show_cens else str(n)
            ax.annotate(txt, xy=(x, 0), xycoords=("data", "axes fraction"), xytext=(0, y), textcoords="offset points", fontsize=fs, ha="center", va="top", annotation_clip=False)


def _estimation_axis(ax, st: "Style") -> None:
    """Estimation plot: the difference and its CI on a right axis whose 0 lies at the mean of
    the first group (so the difference lines up with the mean of the second)."""
    e = st.spec["estimation"]
    if e.get("items"):  # several differences from one control group, each with its interval
        return _estimation_axis_items(ax, st, e)
    diff, lo, hi, ref = float(e["diff"]), float(e["lo"]), float(e["hi"]), float(e["ref"])
    x = 2.0
    x0, _x1 = ax.get_xlim()
    ax.set_xlim(x0, x + 0.6)
    ylo, yhi = ax.get_ylim()
    ylo, yhi = min(ylo, ref + lo), max(yhi, ref + hi)
    pad = 0.04 * (yhi - ylo)
    ax.set_ylim(ylo - pad, yhi + pad)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim()[0] - ref, ax.get_ylim()[1] - ref)
    aw = st.n("axisWidth", 0.8, 0.1, 5)
    ax2.errorbar([x], [diff], yerr=[[diff - lo], [hi - diff]], fmt="o", color="black", markersize=st.n("markerSize", 5.5, 0.5, 30),
                 elinewidth=st.n("errWidth", 0.9, 0.1, 6), capsize=st.n("capSize", 3, 0, 30), zorder=4)
    ax2.axhline(0, color="#888888", linewidth=aw, linestyle=(0, (4, 3)), zorder=1)
    ax2.axhline(diff, xmin=0, xmax=1, color="#bbbbbb", linewidth=aw * 0.8, linestyle=(0, (2, 3)), zorder=1)
    for side in ("top", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_linewidth(aw)
    fs = st.n("fontSize", 10, 3, 40)
    ax2.set_ylabel(f"{e.get('label', '')} ({e.get('conf', '95%')} CI)", fontsize=st.n("yLabelSize", fs, 3, 60))
    ticks = list(ax.get_xticks())
    labels = [t.get_text() for t in ax.get_xticklabels()]
    ax.set_xticks(ticks + [x], labels + [st.spec.get("estimationTick") or "Δ"])


def _estimation_axis_items(ax, st: "Style", e: dict) -> None:
    """Estimation plot with a control group: to the right of the groups, the difference of each group
    from the control with its confidence interval, on a right axis whose 0 lies at the mean of the control."""
    items, ref = e["items"], float(e["ref"])
    ticks = list(ax.get_xticks())
    labels = [t.get_text() for t in ax.get_xticklabels()]
    xs = [len(ticks) + i for i in range(len(items))]
    x0, _x1 = ax.get_xlim()
    ax.set_xlim(x0, xs[-1] + 0.6)
    ylo, yhi = ax.get_ylim()
    ylo, yhi = min([ylo] + [ref + float(it["lo"]) for it in items]), max([yhi] + [ref + float(it["hi"]) for it in items])
    pad = 0.04 * (yhi - ylo)
    ax.set_ylim(ylo - pad, yhi + pad)
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim()[0] - ref, ax.get_ylim()[1] - ref)
    aw = st.n("axisWidth", 0.8, 0.1, 5)
    for x, it in zip(xs, items):
        d = float(it["diff"])
        ax2.errorbar([x], [d], yerr=[[d - float(it["lo"])], [float(it["hi"]) - d]], fmt="o", color="black", markersize=st.n("markerSize", 5.5, 0.5, 30),
                     elinewidth=st.n("errWidth", 0.9, 0.1, 6), capsize=st.n("capSize", 3, 0, 30), zorder=4)
    ax2.axhline(0, color="#888888", linewidth=aw, linestyle=(0, (4, 3)), zorder=1)
    ax.axvline(len(ticks) - 0.5, color="#bbbbbb", linewidth=aw * 0.8, linestyle=(0, (2, 3)), zorder=1)
    for side in ("top", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["right"].set_linewidth(aw)
    fs = st.n("fontSize", 10, 3, 40)
    ax2.set_ylabel(f"{e.get('label', '')} ({e.get('conf', '95%')} CI)", fontsize=st.n("yLabelSize", fs, 3, 60))
    ax.set_xticks(ticks + xs, labels + [str(it.get("tick", "Δ")) for it in items])


def _pie_legend(ax, st: Style, want: bool):
    if want and st.b("legend", True):
        h_, l_ = ax.get_legend_handles_labels()
        if h_:
            ax.legend(h_, l_, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=st.b("legendFrame"), fontsize=st.n("legendSize", st.n("fontSize", 10) - 1, 3, 60))
    if st.spec.get("title"):
        fs = st.n("fontSize", 10, 3, 40)
        ax.set_title(st.spec["title"], fontsize=st.n("titleSize", fs + 1, 3, 60), fontweight="bold" if st.b("titleBold") else "normal")


PAPERS = {"A4": (210.0, 297.0), "Letter": (215.9, 279.4)}


def _panel_label(i: int, style: str) -> str:
    s, i = "", i + 1
    while i > 0:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s.lower() if style == "lower" else s


def render_layout(page: dict, items: list, fmt: str = "pdf", preview: bool = False) -> tuple[bytes, list[list[float]]]:
    """One page with a grid of graphs. `items` holds, row by row, {"table", "spec"}
    for each placed graph or None for an empty place. Every graph is drawn on the page with the same
    code as on its own, so PDF and SVG output stays editable vector graphics. Returns the image and
    the box of each place as [left, top, right, bottom] fractions of the page (top-left origin)."""
    if fmt not in ("svg", "pdf", "png"):
        raise TableError(tr("出力形式は svg / pdf / png のいずれかです。", "The format must be svg, pdf or png."))
    rows = int(min(6, max(1, _num(page.get("rows")) or 1)))
    cols = int(min(6, max(1, _num(page.get("cols")) or 1)))
    w_mm, h_mm = PAPERS.get(page.get("paper"), PAPERS["A4"])
    if page.get("orientation") == "landscape":
        w_mm, h_mm = h_mm, w_mm
    margin = min(40.0, max(0.0, _num(page.get("marginMm")) or 12.0)) / 25.4
    label_style = page.get("labels", "upper")
    label_size = _num(page.get("labelSize")) or 14
    first = next((it for it in items if it), None)
    font = page.get("fontFamily") or (first["spec"].get("fontFamily") if first else None)
    rc = {"font.family": _font_stack(font), "font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False}
    with _LOCK, matplotlib.rc_context(rc):
        W_in, H_in = w_mm / 25.4, h_mm / 25.4
        fig = Figure(figsize=(W_in, H_in), layout="constrained")
        gap = min(30.0, max(0.0, _num(page.get("gapMm")) or 6.0)) / 25.4  # space between panels
        fig.get_layout_engine().set(w_pad=gap / 2, h_pad=gap / 2, wspace=0, hspace=0)
        if page.get("title"):
            fig.suptitle(page["title"], fontsize=_num(page.get("titleSize")) or 14, fontweight="bold")
        # the page margin is an empty band of places around the grid (constrained layout keeps ratios)
        cell_w, cell_h = (W_in - 2 * margin) / cols, (H_in - 2 * margin) / rows
        grid = fig.subfigures(rows + 2, cols + 2, squeeze=False, wspace=0, hspace=0,
                              width_ratios=[margin] + [cell_w] * cols + [margin], height_ratios=[margin] + [cell_h] * rows + [margin])
        subs = [[grid[r + 1][c + 1] for c in range(cols)] for r in range(rows)]
        n, drawn = 0, []
        for r in range(rows):
            for c in range(cols):
                sub = subs[r][c]
                idx = r * cols + c
                it = items[idx] if idx < len(items) else None
                if it:
                    if it["table"].get("type") == "multiple":
                        t_, s_ = mv_graph(it["table"], it.get("spec") or {})
                        it = {**it, "table": t_, "spec": s_}
                    st_ = Style(it.get("spec") or {}, it["table"].get("type", "column"))
                    if page.get("fit", "keep") == "keep":
                        # the graph keeps its own size, centred in its place; never larger than the place
                        gw, gh = _graph_size(st_, it["table"])
                        gw, gh = min(gw, cell_w - gap), min(gh, cell_h - gap)
                        px, py = max(0.0, (cell_w - gw) / 2), max(0.0, (cell_h - gh) / 2)
                        inner = sub.subfigures(3, 3, squeeze=False, wspace=0, hspace=0, width_ratios=[px or 1e-3, gw, px or 1e-3],
                                               height_ratios=[py or 1e-3, gh, py or 1e-3])
                        sub = inner[1][1]
                    ax = sub.add_subplot()
                    _draw_graph(ax, it["table"], st_)
                    drawn.append(ax)
                    if label_style != "none":  # as the panel's title, so the layout keeps room for it
                        sub.suptitle(_panel_label(n, label_style), x=0.0, ha="left", fontsize=label_size, fontweight="bold")
                    n += 1
                elif preview:  # an empty place, shown on screen only
                    sub.patch.set_edgecolor("#b9c0cb")
                    sub.patch.set_linestyle((0, (4, 3)))
                    sub.patch.set_linewidth(1.0)
                    sub.text(0.5, 0.5, tr("(空き)\nダブルクリックでグラフを置く", "(empty)\ndouble-click to place a graph"), ha="center", va="center",
                             color="#9aa3b0", fontsize=10, transform=sub.transSubfigure)
        _fit_forest(fig, drawn)
        _fit_labels(fig, drawn)
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=_num(page.get("dpi")) or 300)
        W, H = fig.bbox.width, fig.bbox.height
        boxes = []
        for r in range(rows):
            for c in range(cols):
                b = subs[r][c].bbox
                boxes.append([round(b.x0 / W, 4), round(1 - b.y1 / H, 4), round(b.x1 / W, 4), round(1 - b.y0 / H, 4)])
        return buf.getvalue(), boxes


def render(table: dict, spec: dict, fmt: str = "svg") -> bytes:
    return render_with_layout(table, spec, fmt)[0]


def render_with_layout(table: dict, spec: dict, fmt: str = "svg") -> tuple[bytes, list[float]]:
    """Render, and also return the plot area as [left, top, right, bottom] fractions of the
    image (top-left origin). The UI uses it to tell a click on the data from a click on an axis."""
    if fmt not in ("svg", "pdf", "png"):
        raise TableError(tr("出力形式は svg / pdf / png のいずれかです。", "The format must be svg, pdf or png."))
    if table.get("type") == "multiple":
        table, spec = mv_graph(table, spec)
    kind = table.get("type", "column")
    st = Style(spec, kind)
    fontsize = st.n("fontSize", 10, 3, 40)
    width, height = _graph_size(st, table)  # size in mm; `width` / `height` (inches) are still read from older projects
    rc = {
        "font.family": _font_stack(st.s("fontFamily")), "font.size": fontsize,
        "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False,
    }
    extra = _risk_table_height(table, st) if kind == "survival" else 0.0  # the constrained layout makes room for the table
    with _LOCK, matplotlib.rc_context(rc):
        fig = Figure(figsize=(width, height + extra), layout="constrained")
        ax = fig.add_subplot()
        _draw_graph(ax, table, st)
        _fit_forest(fig, [ax])
        _fit_labels(fig, [ax])
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=st.n("dpi", 300, 50, 1200),
                    transparent=st.b("transparent"))
        box = ax.get_position()  # final position, after the constrained layout ran in savefig
        return buf.getvalue(), [round(box.x0, 4), round(1 - box.y1, 4), round(box.x1, 4), round(1 - box.y0, 4)]
