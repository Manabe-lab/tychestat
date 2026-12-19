"""SuperPlots of Nested tables (Lord SJ, Velle KB, Mullins RD, Fritz-Laylin LK (2020) SuperPlots:
communicating reproducibility and variability in cell biology. J Cell Biol 219:e202001064).

Columns = treatments, subcolumns = biological replicates (experiments, animals), the values stacked
down a subcolumn = the technical replicates or cells of that biological replicate. The graph shows

- every value as a small point, coloured by its biological replicate (the same subcolumn number has
  the same colour in every column);
- the mean of each biological replicate as a large marker in the same colour;
- the mean of those replicate means with its SD, SEM or 95% CI as a line with error bars: N is the
  number of biological replicates, not the number of values.

Nothing here is an analysis: means from numpy, SD / SEM / CI from the same function the other graphs
use (numpy and scipy.stats). The test of the columns is the nested t test / nested one-way ANOVA.
"""
from __future__ import annotations

import numpy as np

from .lang import tr
from .tables import TableError

ERRORS = ("sd", "sem", "ci95", "none")


def replicate_means(table: dict) -> dict[str, dict[int, float]]:
    """{column: {subcolumn index (0-based): mean of its values}}, in the order of the table."""
    from .nested import nested_long
    d = nested_long(table)
    out = {}
    for g in map(str, table.get("groups", [])):
        sub = d[d["trt"] == g]
        if len(sub):
            out[g] = {int(k): float(np.mean(sub.loc[sub["k"] == k, "y"].to_numpy(float))) for k in sorted(sub["k"].unique())}
    return out


def draw(ax, table: dict, st):
    from .nested import nested_long
    from .plots import MARKERS, PALETTES, _errorbar, _jitter, _rotate_labels, _summary
    d = nested_long(table)
    names = st.visible([g for g in map(str, table.get("groups", [])) if (d["trt"] == g).any()])
    if not names:
        raise TableError(tr("表示するデータがありません。", "There are no data to plot."))
    pal = PALETTES.get(st.s("palette", "okabe"), PALETTES["okabe"])
    err = st.s("error", "sd")
    err = err if err in ERRORS else "sd"
    small = st.n("markerSize", 3.0, 0.5, 30)
    big = st.n("superMeanSize", 9.0, 1, 40)
    alpha = st.n("pointAlpha", 0.45, 0.05, 1)
    spread = st.n("jitter", 0.28, 0, 0.45)
    shapes = st.b("superShapes")
    edge = st.n("markerEdge", 0.8, 0, 5)
    means_by = replicate_means(table)
    tops, seen = {}, set()
    for i, g in enumerate(names):
        sub = d[d["trt"] == g]
        ks = sorted(int(k) for k in sub["k"].unique())
        step = min(0.12, 0.5 / max(1, len(ks)))
        for j, k in enumerate(ks):
            colour = pal[k % len(pal)]
            marker = MARKERS[k % len(MARKERS)] if shapes else "o"
            v = sub.loc[sub["k"] == k, "y"].to_numpy(float)
            if st.b("showPoints", True):
                ax.scatter(i + _jitter(len(v), spread, i * 100 + k), v, s=small ** 2, marker=marker, facecolor=colour, edgecolor="none",
                           alpha=alpha, zorder=2)
            # the mean of this biological replicate; the legend names each replicate once
            ax.scatter([i + (j - (len(ks) - 1) / 2) * step], [means_by[g][k]], s=big ** 2, marker=marker, facecolor=colour, edgecolor="black",
                       linewidth=edge, zorder=5, label=None if k in seen else tr(f"反復 {k + 1}", f"Replicate {k + 1}"))
            seen.add(k)
        m = np.array([means_by[g][k] for k in ks], float)
        centre, lo, hi = _summary(m, err)
        half = st.n("meanLen", 0.6, 0.05, 1) / 2
        ax.plot([i - half, i + half], [centre, centre], color="black", lw=st.n("meanWidth", 1.2, 0.1, 6), zorder=4, solid_capstyle="butt")
        if err != "none" and len(m) > 1:
            _errorbar(ax, st, i, centre, lo, hi, cap_default=5.0)
        tops[float(i)] = max(float(sub["y"].max()) if st.b("showPoints", True) else float(m.max()), hi)
    ax.set_xticks(range(len(names)))
    _rotate_labels(ax, st, names)
    ax.set_xlim(-0.6, len(names) - 0.4)
    if st.b("yLog"):
        ax.set_yscale("log")
    return None, tops, True
