"""How graphs are drawn: the note on symbol size below the X title."""
import pytest

from statbench import plots


def _axes(table, spec):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(4.8, 3.2), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    plots._draw_graph(ax, table, plots.Style(spec, table["type"]))
    fig.canvas.draw()
    return fig, ax


def test_symbol_size_note_does_not_narrow_the_graph():
    t = {"type": "bubble", "x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0], "xTitle": "Dose", "size": [0.1, 1.0, 1.0]}
    w = [_axes({**t, "sizeName": n}, {"xLabel": "Dose"})[1].get_position().width for n in (None, "weight (small = down-weighted)")]
    assert w[1] == pytest.approx(w[0], abs=0.02)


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
