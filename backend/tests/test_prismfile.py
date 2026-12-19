"""Reading GraphPad Prism .pzfx files (synthetic examples; no real data)."""
import base64

import pytest
from fastapi.testclient import TestClient

from statbench import column, prismfile
from statbench.server import app
from statbench.tables import TableError, to_long

NS = 'xmlns="http://graphpad.com/prism/Prism.htm" '


def pzfx(tables: str, ns: bool = True, info: str = "") -> bytes:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<GraphPadPrismFile {NS if ns else ''}PrismXMLVersion="5.00">
<Created><OriginalVersion CreatedByProgram="GraphPad Prism" CreatedByVersion="10.2.2.397"/></Created>
<InfoSequence><Ref ID="Info0" Selected="1"/></InfoSequence>
{info}
<TableSequence><Ref ID="Table0"/></TableSequence>
{tables}
<Template>AAAA</Template>
</GraphPadPrismFile>""".encode("utf-8")


def col(title, *subs, tag="YColumn"):
    body = "".join("<Subcolumn>" + "".join(f"<d>{v}</d>" if v is not None else "<d/>" for v in sub) + "</Subcolumn>" for sub in subs)
    return f'<{tag} Width="80" Decimals="2" Subcolumns="{len(subs)}"><Title>{title}</Title>{body}</{tag}>'


COLUMN = f"""<Table ID="Table0" XFormat="none" TableType="OneWay" EVFormat="AsteriskAfterNumber"><Title>Plant <B>weights</B></Title>
{col("ctrl", [4.17, 5.58, 5.18])}{col("trt<Sup>1</Sup>", [4.81, "4.17*", 4.41])}{col("trt2", [6.31, 5.12])}</Table>"""
GROUPED = f"""<Table ID="Table1" XFormat="none" YFormat="replicates" Replicates="3" TableType="TwoWay" EVFormat="AsteriskAfterNumber"><Title>Doses</Title>
<RowTitlesColumn Width="90"><Subcolumn><d>0.5 mg</d><d>1 mg</d></Subcolumn></RowTitlesColumn>
{col("OJ", [15.2, 19.7], [21.5, 23.3], [17.6, None])}{col("VC", [4.2, 16.5], [11.5, 16.5], [7.3, 15.2])}</Table>"""
XY = f"""<Table ID="Table2" XFormat="numbers" YFormat="replicates" Replicates="2" TableType="XY" EVFormat="AsteriskAfterNumber"><Title>Dose response</Title>
{col("log[M]", [-9, -8, -7], tag="XColumn")}{col("Drug A", [6.4, 14.6, 62.5], [8.3, 13.1, 53.5])}</Table>"""
SDN = """<Table ID="Table3" XFormat="none" YFormat="SDN" TableType="TwoWay"><Title>Means</Title><YColumn Subcolumns="3"><Title>A</Title></YColumn></Table>"""
CONT = """<Table ID="Table4" TableType="Contingency"><Title>Counts</Title><YColumn Subcolumns="1"><Title>A</Title></YColumn></Table>"""
SURV = f"""<Table ID="Table5" XFormat="numbers" TableType="Survival"><Title>Survival</Title>{col("Days", [5, 8, 12, 9], tag="XColumn")}{col("Ctrl", [1, 0, 1, None])}{col("Drug", [None, None, None, 1])}</Table>"""
CONT2 = f"""<Table ID="Table6" TableType="Contingency"><Title>Outcome</Title><RowTitlesColumn><Subcolumn><d>Treated</d><d>Placebo</d></Subcolumn></RowTitlesColumn>{col("Yes", [76, 129])}{col("No", [399, 332])}</Table>"""
NESTED = f"""<Table ID="Table7" TableType="Nested"><Title>Rooms</Title>{col("Method A", [21, 26], [18, 25])}{col("Method B", [26, 34], [38, 44])}</Table>"""
INFO = """<Info ID="Info0"><Title>Project info 1</Title><Notes>line one
line two</Notes><Constant><Name>Experiment Date</Name><Value>2024-08-17</Value></Constant><Constant><Name>Experimenter</Name><Value>someone</Value></Constant></Info>"""


@pytest.mark.parametrize("ns", [True, False])
def test_reads_column_grouped_and_xy_tables(ns):
    out = prismfile.read(pzfx(COLUMN + GROUPED + XY + SDN + CONT, ns=ns, info=INFO))
    assert out["version"] == "10.2.2.397"
    c, g, x = out["tables"]
    assert (c["name"], c["type"], c["groups"], c["nrep"]) == ("Plant weights", "column", ["ctrl", "trt1", "trt2"], 1)
    assert c["values"][1] == [["5.58"], ["4.17*"], ["5.12"]] and c["values"][2] == [["5.18"], ["4.41"], [""]]
    assert (g["type"], g["nrep"], g["rowLabels"], g["groups"]) == ("grouped", 3, ["0.5 mg", "1 mg"], ["OJ", "VC"])
    assert g["values"][1][0] == ["19.7", "23.3", ""]
    assert (x["type"], x["xTitle"], x["rowLabels"], x["nrep"]) == ("xy", "log[M]", ["-9", "-8", "-7"], 2)
    assert x["values"][2] == [["62.5", "53.5"]]
    assert [s["name"] for s in out["skipped"]] == ["Means", "Counts"]
    assert "SDN" in out["skipped"][0]["reason"]
    assert out["infos"] == [{"name": "Project info 1", "constants": [["Experiment Date", "2024-08-17"], ["Experimenter", "someone"]], "notes": "line one\nline two"}]


def test_imported_tables_can_be_analysed_and_excluded_values_are_left_out():
    t = prismfile.read(pzfx(COLUMN))["tables"][0]
    df = to_long(t)
    assert len(df) == 7  # 8 cells, the excluded 4.17* is not used
    assert column.descriptive(t, {})["sections"][0]["rows"][0] == ["値の数", 3, 2, 2]


def test_excluded_attribute_is_also_understood():
    table = COLUMN.replace("<d>4.17*</d>", '<d Excluded="1">4.17</d>')
    assert prismfile.read(pzfx(table))["tables"][0]["values"][1][1] == ["4.17*"]


def test_refuses_binary_and_unsafe_files():
    with pytest.raises(TableError) as e:
        prismfile.read(b"PCFFGRA4" + b"\x00" * 50)
    assert ".pzfx" in str(e.value)
    with pytest.raises(TableError):
        prismfile.read(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaa">]><GraphPadPrismFile/>')
    with pytest.raises(TableError):
        prismfile.read(b"<?xml version='1.0'?><Other/>")


def test_import_endpoint():
    client = TestClient(app)
    r = client.post("/api/import_prism", json={"name": "x.pzfx", "data": base64.b64encode(pzfx(GROUPED + CONT)).decode()})
    assert r.status_code == 200 and len(r.json()["tables"]) == 1 and len(r.json()["skipped"]) == 1
    r = client.post("/api/import_prism", json={"name": "x.pzf", "data": base64.b64encode(b"PCFF....").decode()})
    assert r.status_code == 400


def test_more_table_kinds():
    from statbench import contingency, nested, survival
    out = prismfile.read(pzfx(SURV + CONT2 + NESTED))
    t = {x["name"]: x for x in out["tables"]}
    assert t["Survival"]["type"] == "survival" and t["Survival"]["rowLabels"] == ["5", "8", "12", "9"]
    data, _ = survival.subjects(t["Survival"])
    assert len(data["Ctrl"][0]) == 3 and len(data["Drug"][0]) == 1
    assert t["Outcome"]["type"] == "contingency" and t["Outcome"]["showRowTitles"]
    m, rows, cols = contingency.counts(t["Outcome"])
    assert m.tolist() == [[76, 399], [129, 332]] and rows == ["Treated", "Placebo"]
    assert t["Rooms"]["type"] == "nested" and t["Rooms"]["nrep"] == 2
    assert len(nested.nested_long(t["Rooms"])) == 8
