"""Stacked bar graphs of Grouped tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from statbench import plots  # noqa: E402
from statbench.plots import Style, _draw_grouped  # noqa: E402

# rows = cell populations, columns = groups of mice, subcolumns = mice (percent of live cells)
FACS = {"type": "grouped", "groups": ["WT", "KO"], "nrep": 3, "rowLabels": ["CD4", "CD8", "B"],
        "values": [[["30", "32", "34"], ["20", "22", ""]], [["10", "12", "14"], ["15", "17", ""]], [["50", "48", "46"], ["55", "52", ""]]]}


def _bars(table, spec):
    fig, ax = plt.subplots()
    _draw_grouped(ax, table, Style(spec, "grouped"))
    out = sorted((round(p.get_x() + p.get_width() / 2, 6), round(p.get_y(), 6), round(p.get_height(), 6)) for p in ax.patches)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    plt.close(fig)
    return out, labels


def test_one_bar_per_row():
    bars, labels = _bars(FACS, {"style": "stacked", "error": "sd"})
    assert labels == ["CD4", "CD8", "B"]
    # CD4 bar: WT mean 32 from 0, KO mean 21 on top of it
    assert (0.0, 0.0, 32.0) in bars and (0.0, 32.0, 21.0) in bars


def test_rows_stacked_in_one_bar_per_group():
    bars, labels = _bars(FACS, {"style": "stacked", "stackBy": "rows", "error": "sd"})
    assert labels == ["WT", "KO"]
    wt = [b for b in bars if b[0] == 0.0]
    assert [b[2] for b in sorted(wt, key=lambda b: b[1])] == [32.0, 12.0, 48.0]
    assert sum(b[2] for b in wt) == pytest.approx(92.0)
    ko = [b for b in bars if b[0] == 1.0]
    assert sum(b[2] for b in ko) == pytest.approx(21 + 16 + 53.5)


def test_entered_means_are_stacked():
    t = {"type": "grouped", "yFormat": "mean_sd_n", "groups": ["WT", "KO"], "nrep": 3, "rowLabels": ["CD4", "CD8"],
         "values": [[["32", "2", "3"], ["21", "1", "2"]], [["12", "2", "3"], ["16", "1", "2"]]]}
    bars, _ = _bars(t, {"style": "stacked", "stackBy": "rows"})
    assert (1.0, 21.0, 16.0) in bars


@pytest.mark.parametrize("spec", [{"style": "stacked"}, {"style": "stacked", "stackBy": "rows", "errDir": "both", "error": "sem"}])
def test_render(spec):
    assert plots.render(FACS, spec, "svg").startswith(b"<?xml")
