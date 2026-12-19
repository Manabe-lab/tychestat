"""How the graphs of the 2026-12-14 analyses are drawn: ordinary numbers on the log axes, the note on symbol size below the X title, labels clear of the lines."""
import numpy as np
import pytest

from statbench import plots
from statbench.server import ANALYSES as A


def _axes(table, spec):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(4.8, 3.2), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    plots._draw_graph(ax, table, plots.Style(spec, table["type"]))
    fig.canvas.draw()
    return fig, ax


def _bf():
    v = [[[23], [34]], [[38], [43]], [[41], [46]], [[45], [59]], [[45], [65]], [[47], [65]], [[54], [71]], [[54], [77]]]
    t = {"type": "column", "groups": ["Control", "Treated"], "nrep": 1, "values": v}
    r = A["two_group"](t, {"test": "unpaired_t", "a": "Control", "b": "Treated", "bayes": True, "bf_robust": True})
    return next(g for g in r["graphs"] if g["key"] == "bf_robust")


def test_bayes_factor_axis_is_labelled_with_ordinary_numbers():
    g = _bf()
    _, ax = _axes(g["table"], g["spec"])
    shown = [x.get_text() for x in ax.get_yticklabels(which="both") if x.get_text()]
    assert "1" in shown and "3" in shown and not any("10^" in x or "times" in x for x in shown)


def test_labels_of_the_robustness_plot_do_not_touch_the_lines():
    g = _bf()
    fig, ax = _axes(g["table"], g["spec"])
    names = {p["text"] for p in g["spec"]["labels"]}
    texts = [x for x in ax.texts if x.get_text() in names]
    pts = ax.transData.transform(plots._line_points(ax))
    assert len(texts) == 3 and len(pts) > 100
    for x in texts:
        b = x.get_window_extent(fig.canvas.get_renderer())
        assert not ((pts[:, 0] > b.x0) & (pts[:, 0] < b.x1) & (pts[:, 1] > b.y0 + 1) & (pts[:, 1] < b.y1 - 1)).any(), x.get_text()


def test_symbol_size_note_does_not_narrow_the_graph():
    t = {"type": "bubble", "x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0], "xTitle": "Dose", "size": [0.1, 1.0, 1.0]}
    w = [_axes({**t, "sizeName": n}, {"xLabel": "Dose"})[1].get_position().width for n in (None, "weight (small = down-weighted)")]
    assert w[1] == pytest.approx(w[0], abs=0.02)


def test_plain_log_formatter_keeps_powers_for_extreme_values():
    f = plots._PlainLog()
    f.create_dummy_axis()
    f.axis.set_view_interval(1e-6, 1e8)
    f.set_locs(np.array([1e-6, 1.0, 1e3, 1e8]))
    assert f(1.0) == "1" and f(1e3) == "1000" and "10^" in f(1e8)


def test_forest_plot_grows_with_the_studies_wherever_it_is_drawn():
    def size(n, **spec):
        t = {"type": "forest", "studies": [{}] * n, "pooled": [{}] * 2}
        return plots._graph_size(plots.Style(spec, "forest"), t)
    assert size(13) == pytest.approx((4.8, 0.9 + 0.24 * 15)) and size(3)[1] == 3.2 and size(13, heightMm=50.8)[1] == pytest.approx(2.0)


def _names_drawn(rows, spec=None, kind="grouped"):
    from matplotlib.figure import Figure
    t = {"type": "grouped", "groups": ["WT", "KO"], "nrep": 2, "rowLabels": rows, "values": [[[5, 6], [4, 3]] for _ in rows]}
    if kind == "column":
        t = {"type": "column", "groups": rows, "nrep": 1, "values": [[[k + i] for i in range(len(rows))] for k in (3, 4, 6)]}
    fig = Figure(figsize=(4.8, 3.2), layout="constrained")
    ax = fig.add_subplot()
    plots._draw_graph(ax, t, plots.Style(spec or {}, t["type"]))
    plots._fit_labels(fig, [ax])
    fig.draw_without_rendering()
    return ax, [x for x in ax.get_xticklabels() if x.get_text()]


LONG = ["Rater 1: judged as severe", "Rater 1: judged as moderate", "Rater 1: judged as mild", "Normal"]


@pytest.mark.parametrize("kind", ["grouped", "column"])
def test_names_that_would_overlap_are_slanted(kind):
    _, texts = _names_drawn(LONG, kind=kind)
    assert [" ".join(x.get_text().split()) for x in texts] == LONG and {x.get_rotation() for x in texts} == {45.0}


def test_names_that_fit_or_have_an_angle_of_the_user_are_left_alone():
    assert {x.get_rotation() for x in _names_drawn(["A", "B", "C"])[1]} == {0.0}
    assert {x.get_rotation() for x in _names_drawn(LONG, {"xRotate": 0})[1]} == {0.0}
    assert {x.get_rotation() for x in _names_drawn(LONG, {"xRotate": 30})[1]} == {30.0}


def test_many_names_stand_upright_and_do_not_touch():
    _, texts = _names_drawn([f"Treatment {i}" for i in range(20)])
    boxes = [x.get_window_extent() for x in texts]
    assert {x.get_rotation() for x in texts} == {90.0} and all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:]))


def test_very_long_names_are_broken_into_lines_and_leave_room_for_the_graph():
    rows = [f"A very very long name of a treatment condition number {i} with dose 100 mg/kg" for i in range(4)]
    ax, texts = _names_drawn(rows)
    assert [" ".join(x.get_text().split()) for x in texts] == rows
    assert ax.get_position().height > 0.4


def _forest_table(pooled="Random effects (DerSimonian-Laird)"):
    names = ["Aronson 1948", "Ferguson & Simes 1949", "Hart & Sutherland 1977", "Comstock & Webster 1969"]
    st = [{"name": n, "eff": -0.5 - 0.1 * i, "lo": -1.4 - 0.1 * i, "hi": 0.4 - 0.1 * i, "w_re": 1.0 + i, "w_fe": 1.0 + i} for i, n in enumerate(names)]
    return {"type": "forest", "ratio": True, "xTitle": "Risk ratio (log scale)", "studies": st,
            "pooled": [{"name": pooled, "eff": -0.7, "lo": -1.0, "hi": -0.4}]}


def _forest_in_layout(cols, **kw):
    """The forest plot as it is drawn in the first place of a page with `cols` columns: share of the place taken by the plot, font size of the names."""
    import matplotlib.figure
    made = []
    orig = matplotlib.figure.Figure.savefig

    def keep(self, *a, **k):
        made.append(self)
        return orig(self, *a, **k)
    matplotlib.figure.Figure.savefig = keep
    try:
        plots.render_layout({"rows": 2, "cols": cols, "dpi": 72}, [{"table": _forest_table(**kw), "spec": {}}], "png")
    finally:
        matplotlib.figure.Figure.savefig = orig
    ax = made[0].axes[0]
    names = [t for t in ax.get_yticklabels() if t.get_text()]
    boxes = sorted((t.get_window_extent() for t in ax.get_xticklabels(which="both") if t.get_text()), key=lambda b: b.x0)
    return ax.bbox.width / ax.get_figure(root=False).bbox.width, names[0].get_fontsize(), all(a.x1 <= b.x0 for a, b in zip(boxes, boxes[1:])), len(boxes)


def test_forest_plot_in_one_column_is_drawn_as_before():
    share, size, _, _ = _forest_in_layout(1, pooled="Random effects")
    assert size == 10.0 and share >= 0.3


@pytest.mark.parametrize("cols", [2, 3])
def test_forest_plot_keeps_its_plot_in_a_narrow_place(cols):
    share, size, apart, shown = _forest_in_layout(cols)
    # smaller names and values (not below 4 pt), the plot keeps its part of the width; before, it had 5% or less
    assert share > (0.3 if cols == 2 else 0.2) and 4.0 <= size < 10.0
    assert apart and shown >= 1  # the numbers of the axis do not touch
