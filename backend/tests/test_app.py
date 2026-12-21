"""API, table handling, graphs and the notebook export."""
import json

import pytest
from fastapi.testclient import TestClient

from statbench import notebook, plots, tables
from statbench.server import app

from test_against_r import DOSE, PLANT, TOOTH

client = TestClient(app)


def test_long_form_skips_empty_and_text_cells():
    t = {"type": "column", "groups": ["a", "b"], "nrep": 1,
         "values": [[["1.5"], [""]], [["x"], ["2"]], [[None], ["1,234.5"]]]}
    df = tables.to_long(t)
    assert df["value"].tolist() == [1.5, 2.0, 1234.5]
    assert df["group"].tolist() == ["a", "b", "b"]


def test_xy_rows_without_numeric_x_are_dropped():
    t = {"type": "xy", "groups": ["g"], "nrep": 2, "rowLabels": ["1", "", "abc", "4"],
         "values": [[[1, 2]], [[3, 4]], [[5, 6]], [[7, None]]]}
    df = tables.to_long(t)
    assert df["x"].tolist() == [1.0, 1.0, 4.0]


def test_duplicate_group_names_are_refused():
    t = {"type": "column", "groups": ["a", "a"], "nrep": 1, "values": [[[1], [2]]]}
    with pytest.raises(tables.TableError):
        tables.to_long(t)


def test_long_csv():
    text = client.post("/api/long_csv", json={"table": TOOTH}).text.splitlines()
    assert text[0] == "row,group,rep,value"
    assert text[1] == "0.5,OJ,2,21.5"
    assert len(text) == 24


def test_analyze_endpoint_and_json_safety():
    r = client.post("/api/analyze", json={"table": PLANT, "kind": "one_way", "options": {"compare": "all"}})
    assert r.status_code == 200
    body = r.json()
    table = [s for s in body["sections"] if s["title"] == "分散分析表"][0]
    assert table["rows"][1][4] is None and table["rows"][2][3] is None  # empty cells -> null
    assert len(body["comparisons"]) == 3


def test_user_errors_are_400_with_a_message():
    two = {"type": "column", "groups": ["a", "b"], "nrep": 1, "values": [[[1], [2]], [[2], [3]]]}
    r = client.post("/api/analyze", json={"table": two, "kind": "one_way", "options": {}})
    assert r.status_code == 400 and "3 群以上" in r.json()["error"]
    r = client.post("/api/analyze", json={"table": two, "kind": "nope", "options": {}})
    assert r.status_code == 400


@pytest.mark.parametrize("table,spec", [
    (PLANT, {"style": "scatter"}), (PLANT, {"style": "bar", "error": "sem"}),
    (PLANT, {"style": "box", "yLog": True}), (PLANT, {"style": "violin", "error": "median_iqr"}),
    (DOSE, {"error": "sem", "connect": True}), (DOSE, {"error": "none", "showPoints": True}),
    (TOOTH, {"error": "ci95"}),
])
def test_graphs_render_in_every_format(table, spec):
    comps = [{"a": "ctrl", "b": "trt2", "p": 0.2}, {"a": "trt1", "b": "trt2", "p": 0.012},
             {"row": "0.5", "a": "OJ", "b": "VC", "p": 0.0001}]
    spec = {**spec, "comparisons": comps, "title": "題", "yLabel": "値 (単位)"}
    svg = plots.render(table, spec, "svg")
    assert svg.lstrip().startswith(b"<?xml") and b"<text" in svg  # text stays editable
    assert plots.render(table, spec, "pdf").startswith(b"%PDF")
    assert plots.render(table, spec, "png").startswith(b"\x89PNG")


def test_brackets_follow_the_analysis():
    spec = {"comparisons": [{"a": "trt1", "b": "trt2", "p": 0.012}, {"a": "ctrl", "b": "trt1", "p": 0.39}]}
    svg = plots.render(PLANT, spec, "svg").decode()
    assert ">*<" in svg and ">ns<" in svg
    svg = plots.render(PLANT, {**spec, "hideNs": True, "bracketLabel": "p"}, "svg").decode()
    assert "P=0.0120" in svg and ">ns<" not in svg


def test_plot_endpoint():
    r = client.post("/api/plot", json={"table": PLANT, "spec": {}, "format": "svg"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("image/svg")
    empty = {"type": "column", "groups": ["a"], "nrep": 1, "values": []}
    assert client.post("/api/plot", json={"table": empty, "spec": {}, "format": "svg"}).status_code == 400


def test_notebook_reruns_the_project():
    project = {
        "name": "試験",
        "tables": [{"id": "t1", "name": "plant", **PLANT}, {"id": "t2", "name": "dose", **DOSE}],
        "analyses": [
            {"id": "a3", "name": "ANOVA", "tableId": "t1", "kind": "one_way", "options": {"compare": "all"}},
            {"id": "a4", "name": "4PL", "tableId": "t2", "kind": "nonlinear", "options": {"model": "logdose4"}},
        ],
        "graphs": [
            {"id": "g5", "name": "fig", "tableId": "t1", "analysisId": "a3", "spec": {"style": "bar", "curves": [1]}},
            {"id": "g6", "name": "fig2", "tableId": "t2", "analysisId": "a4", "spec": {}},
        ],
    }
    r = client.post("/api/notebook", json={"project": project})
    assert r.status_code == 200
    nb = r.json()
    assert nb["nbformat"] == 4 and json.dumps(nb)
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) == 1 + 2 + 2 + 1 + 2  # libraries, tables, analyses, graph setup, graphs
    # the analysis part uses only the general libraries ...
    analysis_part = "\n".join(code[:5])
    assert "statbench" not in analysis_part and "TycheStat がなくても実行できます" in nb["cells"][0]["source"]
    import contextlib, io
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for src in code[:5]:
            exec(src, ns)
    assert ns["anova"].loc["C(group)", "PR(>F)"] == pytest.approx(0.01590995833)
    assert list(ns["comparisons"]["adjusted P"]) == [pytest.approx(v, rel=1e-4) for v in (0.3908711442, 0.1979959913, 0.01200642398)]
    assert ns["fits"]["Drug A"].params["Top"].value == pytest.approx(100.4385891, rel=1e-5)
    # ... and only the optional graph section needs the app
    shown = []
    original = notebook.show_graph
    notebook.show_graph = lambda t, s: shown.append(plots.render(t, s, "svg")[:5])
    try:
        for src in code[5:]:
            exec(src, ns)
    finally:
        notebook.show_graph = original
    assert shown == [b"<?xml", b"<?xml"]
    assert ns["g1_spec"]["comparisons"] == ns["g1_analysis"]["comparisons"] and len(ns["g2_spec"]["curves"][0]["x"]) == 200


def test_fine_graph_options_are_applied():
    spec = {
        "style": "bar", "widthMm": 60, "heightMm": 50, "fontSize": 8, "titleSize": 12, "title": "T",
        "yMin": 0, "yMax": 8, "yStep": 2, "yMinor": 2, "yDecimals": 1, "frame": "box", "axisWidth": 1.5,
        "tickDir": "in", "gridY": True, "hLines": "5, 6", "barWidth": 0.4, "capSize": 8, "errDir": "up",
        "markerSize": 3, "pointStyle": "black", "xRotate": 45, "fontFamily": "DejaVu Sans",
        "groupStyle": {"trt1": {"color": "#ff0000", "marker": "s"}, "trt2": {"hidden": True}},
        "comparisons": [{"a": "ctrl", "b": "trt1", "p": 0.005}, {"a": "ctrl", "b": "trt2", "p": 0.005}],
    }
    svg = plots.render(PLANT, spec, "svg").decode()
    assert 'width="170.07' in svg  # 60 mm = 170.08 pt
    assert "#ff0000" in svg and ">trt2<" not in svg  # custom colour, hidden group
    assert svg.count(">**<") == 1  # the bracket to the hidden group is dropped
    for label in (">0.0<", ">2.0<", ">8.0<"):
        assert label in svg
    assert ">3.0<" not in svg


def test_blank_and_bad_option_values_fall_back_to_defaults():
    spec = {"yMin": "", "yMax": "abc", "yStep": "0", "fontSize": "", "markerSize": "-3", "widthMm": "x",
            "groupStyle": {"nobody": {"color": "#000"}}, "legendPos": "nowhere", "hLines": "a,,1e999"}
    for t in (PLANT, DOSE, TOOTH):
        assert plots.render(t, spec, "svg").lstrip().startswith(b"<?xml")


def test_xy_options():
    spec = {"xStep": 1, "xMin": -10, "xMax": -4, "lineWidth": 3, "legendPos": "top", "connect": True,
            "groupStyle": {"Drug A": {"line": "--", "marker": "D"}}, "pointStyle": "open"}
    svg = plots.render(DOSE, spec, "svg").decode()
    assert ">-10<" in svg and ">-4<" in svg
    assert "stroke-dasharray" in svg


def _xlsx(sheets):
    import io
    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_import_excel_and_csv():
    import base64
    from statbench import importer
    data = _xlsx({"raw": [[None, None, None], [None, "WT", "KO"], [None, 1.5, 2], [None, 3, None], [None, None, None]],
                  "empty": [], "calc": [["a"], ["=1+1"]]})
    sheets = importer.read("book.xlsx", data)
    assert [s["name"] for s in sheets] == ["raw", "calc"]
    assert sheets[0]["rows"] == [["WT", "KO"], [1.5, 2], [3, ""]]  # empty edges trimmed
    r = client.post("/api/import", json={"name": "book.xlsx", "data": base64.b64encode(data).decode()})
    assert r.status_code == 200 and r.json()["sheets"][0]["rows"][1] == [1.5, 2]
    csv_bytes = "群A,群B\n1.5,2\n3,\n".encode("cp932")
    assert importer.read("d.csv", csv_bytes)[0]["rows"] == [["群A", "群B"], [1.5, 2.0], [3.0, ""]]
    assert importer.read("d.txt", b"x\ty\n1\t2\n")[0]["rows"] == [["x", "y"], [1.0, 2.0]]
    r = client.post("/api/import", json={"name": "old.xls", "data": base64.b64encode(b"junk").decode()})
    assert r.status_code == 400 and ".xlsx" in r.json()["error"]
    r = client.post("/api/import", json={"name": "bad.xlsx", "data": base64.b64encode(b"PKjunk").decode()})
    assert r.status_code == 400


def test_repeated_measures_graphs_and_api():
    from test_against_r import MIXED, RM1
    svg = plots.render(RM1, {"pairLines": True}, "svg").decode()
    assert svg.count("#888888") >= 7  # one connecting line per subject
    line = plots.render(MIXED, {"style": "line", "error": "sem", "groupStyle": {"B": {"line": "--"}}}, "svg").decode()
    assert "stroke-dasharray" in line and ">t3<" in line
    r = client.post("/api/analyze", json={"table": MIXED, "kind": "rm_two_way", "options": {"compare": "within_rows"}})
    assert r.status_code == 200 and len(r.json()["comparisons"]) == 4
    bad = {**RM1, "values": RM1["values"] + [[[1], [None], [2], [3]]]}
    r = client.post("/api/analyze", json={"table": bad, "kind": "rm_one_way", "options": {}})
    assert r.status_code == 400 and "欠損" in r.json()["error"]


def test_plot_reports_where_the_plot_area_is():
    r = client.post("/api/plot", json={"table": PLANT, "spec": {"yLabel": "y"}, "format": "svg"})
    left, top, right, bottom = map(float, r.headers["x-plot-box"].split(","))
    assert 0 < left < right <= 1 and 0 <= top < bottom < 1
    assert left > 0.1 and bottom < 0.95  # room for the axis labels outside the plot area


def test_language_cookie_reaches_the_analysis_code():
    from statbench import lang
    seen = {}
    from statbench import server
    original = server.ANALYSES["descriptive"]
    server.ANALYSES["descriptive"] = lambda t, o: seen.setdefault("lang", lang.current()) and {"title": lang.tr("日本語", "English"), "sections": []}
    try:
        en = client.post("/api/analyze", json={"table": PLANT, "kind": "descriptive"}, cookies={"tychestat_lang": "en"})
        seen.clear()
        ja = client.post("/api/analyze", json={"table": PLANT, "kind": "descriptive"})
    finally:
        server.ANALYSES["descriptive"] = original
    assert en.json()["title"] == "English" and ja.json()["title"] == "日本語"
    assert lang.current() == "ja"  # nothing leaks out of the request


def test_notebook_handles_a_subset_of_data_sets_and_english():
    project = {"name": "p", "tables": [{"id": "t1", "name": "plant", **PLANT}],
               "analyses": [{"id": "a1", "name": "t", "tableId": "t1", "kind": "two_group", "datasets_in_table": [0, 2],
                             "options": {"test": "unpaired_t", "a": "ctrl", "b": "trt2"}},
                            {"id": "a2", "name": "kw", "tableId": "t1", "kind": "one_way", "datasets_in_table": [0, 1, 2],
                             "options": {"test": "kruskal", "compare": "all"}}], "graphs": []}
    nb = client.post("/api/notebook", json={"project": project}, cookies={"tychestat_lang": "en"}).json()
    assert "It runs without TycheStat." in nb["cells"][0]["source"]
    code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
    r = any("Rscript" in c for c in code[2:])  # then a cell that prints the versions of R follows the prelude
    assert ("R.version.string" in code[1]) == r
    assert "t1['trt2']" in code[2 + r] and "# two-tailed" in code[2 + r] and "multiple comparisons" in code[3 + r]
    import contextlib, io
    ns = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for src in code:
            exec(src, ns)
    assert ns["p_value"] == pytest.approx(0.04685138, rel=1e-6)  # ctrl vs trt2, R: t.test(var.equal = TRUE)


def test_scatter_without_points_and_table_select():
    from statbench import tables
    svg = plots.render(PLANT, {"style": "scatter", "showPoints": False}, "svg").decode()
    with_points = plots.render(PLANT, {"style": "scatter", "showPoints": True}, "svg").decode()
    assert len(svg) < len(with_points)
    sub = tables.select(PLANT, [2, 0])
    assert sub["groups"] == ["trt2", "ctrl"] and sub["values"][0] == [[6.31], [4.17]]


def test_ping_and_idle_setting():
    from statbench import server
    assert client.get("/api/ping").json() == {"ok": True}
    assert server.IDLE_EXIT == 0  # the idle shutdown is off unless a launcher asks for it


def test_layout_page_with_several_graphs():
    from test_against_r import TOOTH
    items = [{"table": PLANT, "spec": {"style": "bar", "comparisons": [{"a": "ctrl", "b": "trt2", "p": 0.01}], "title": "Plants"}},
             {"table": DOSE, "spec": {"error": "sem", "xLabel": "log[M]"}}, None, {"table": TOOTH, "spec": {}}]
    page = {"paper": "A4", "orientation": "portrait", "rows": 2, "cols": 2, "title": "Figure 1", "labels": "upper"}
    svg, boxes = plots.render_layout(page, items, "svg")
    text = svg.decode()
    assert 'width="595.27' in text  # A4 width in points
    for s in (">A<", ">B<", ">C<", "Figure 1", "Plants", "log[M]", ">*<"):
        assert s in text, s
    assert ">D<" not in text  # three graphs, so three panel letters; the empty place gets none
    assert len(boxes) == 4 and boxes[0][0] < boxes[1][0] and boxes[0][1] < boxes[2][1]
    pdf, _ = plots.render_layout({**page, "orientation": "landscape", "paper": "Letter", "labels": "lower"}, items, "pdf")
    assert pdf.startswith(b"%PDF")
    r = client.post("/api/layout", json={"page": page, "items": items, "format": "png", "preview": True})
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG") and len(json.loads(r.headers["x-slot-boxes"])) == 4


def test_download_listing(tmp_path, monkeypatch):
    import hashlib
    from statbench import server
    (tmp_path / "TycheStat-0.1.0-setup.exe").write_bytes(b"MZ installer")
    (tmp_path / "TycheStat-0.1.0-portable.zip").write_bytes(b"PK portable")
    (tmp_path / "TycheStat-0.1.0-macos-arm64.zip").write_bytes(b"PK mac")
    (tmp_path / ".hidden").write_bytes(b"x")
    monkeypatch.setattr(server, "DOWNLOADS", tmp_path)
    files = client.get("/api/downloads").json()["files"]
    assert [(f["name"], f["platform"], f["kind"]) for f in files] == [
        ("TycheStat-0.1.0-macos-arm64.zip", "macos", "app"), ("TycheStat-0.1.0-setup.exe", "windows", "installer"),
        ("TycheStat-0.1.0-portable.zip", "windows", "portable")]
    assert files[1]["sha256"] == hashlib.sha256(b"MZ installer").hexdigest() and files[1]["size"] == 12
    monkeypatch.setattr(server, "DOWNLOADS", None)
    assert client.get("/api/downloads").json() == {"files": []} and client.get("/api/meta").json()["downloads"] is False


def test_downloads_are_served_only_from_their_folder(tmp_path):
    import os, subprocess, sys, time, urllib.error, urllib.request
    (tmp_path / "TycheStat-0.1.0-setup.exe").write_bytes(b"MZ installer")
    env = {**os.environ, "TYCHESTAT_DOWNLOADS": str(tmp_path)}
    proc = subprocess.Popen([sys.executable, "-m", "statbench", "--no-browser", "--port", "8781"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen("http://127.0.0.1:8781/api/meta", timeout=1)
                break
            except Exception:
                time.sleep(0.25)
        assert urllib.request.urlopen("http://127.0.0.1:8781/downloads/TycheStat-0.1.0-setup.exe").read() == b"MZ installer"
        assert json.load(urllib.request.urlopen("http://127.0.0.1:8781/api/meta"))["downloads"] is True
        for bad in ("/downloads/../statbench/server.py", "/downloads/%2e%2e/statbench/server.py", "/downloads/nothing.exe"):
            try:
                urllib.request.urlopen("http://127.0.0.1:8781" + bad)
                raise AssertionError(bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404, bad
    finally:
        proc.terminate()
        proc.wait(timeout=10)
