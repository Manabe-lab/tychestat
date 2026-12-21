"""The exported notebook reproduces the app, for every analysis.

Cases: tests/data/notebook_cases.jsonl.gz — the analysis calls of the test suite, one per analysis and
distinct set of options (recorded by tools/record_analysis_calls.py; record again after adding an analysis
or an option). For each case the notebook is built as the app exports it, executed, and compared with the
app's result by tests/nbcheck.py:

- the notebook runs without error and without TycheStat;
- every P value the app shows is computed by the notebook (relative 1e-6);
- of all the app's numbers, the share the notebook reproduces does not fall below FLOOR for that analysis
  (the notebook does not print every derived number the app shows: confidence limits as text, every row of
  a ROC table ...; FLOOR records where each analysis stands so that it can only improve).

Every analysis of the app must have notebook code and at least one case.
"""
import gzip
import json
import pathlib

import pytest

import nbcheck
from statbench import lang, nbcode, notebook, rbridge, server

DATA = pathlib.Path(__file__).parent / "data" / "notebook_cases.jsonl.gz"
CASES = [json.loads(line) for line in gzip.open(DATA, "rt", encoding="utf-8")]
# analyses no test of the suite calls directly
CASES += [
    {"kind": "spline", "table": {"type": "xy", "groups": ["Y"], "nrep": 1, "rowLabels": [str(x) for x in range(1, 11)],
                                 "values": [[[str(v)]] for v in (1.2, 1.9, 3.2, 3.8, 5.1, 6.3, 6.8, 8.4, 8.9, 10.2)]}, "options": opt}
    for opt in ({}, {"method": "cubic"}, {"method": "akima"})
]
# comparison of two nonlinear models, cumulative incidence with competing risks (the data of tests/test_batch_d.py)
CASES += json.loads((pathlib.Path(__file__).parent / "data" / "notebook_cases_d.json").read_text(encoding="utf-8"))
from test_regmeta import NB_CASES as _REGMETA_CASES  # noqa: E402 - robust / negative binomial / ordinal regression, partial correlation, meta-analysis

CASES += _REGMETA_CASES

# share of the app's numbers (0-1) the notebook reproduces, per analysis, measured 2026-12-07 and rounded down
FLOOR = json.loads((pathlib.Path(__file__).parent / "data" / "notebook_coverage.json").read_text(encoding="utf-8"))
# equivalence tests, estimation plot and Bayes factors: cases and floors in files of their own (plain text)
CASES += [json.loads(line) for line in (DATA.parent / "notebook_cases_estimation.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
FLOOR.update(json.loads((DATA.parent / "notebook_coverage_estimation.json").read_text(encoding="utf-8")))

# agreement (ICC, kappa) and sample size / power: the cases and floors of tests/test_agreement_power.py
import test_agreement_power as _agreement  # noqa: E402

CASES += [{"kind": k, "table": t, "options": o} for k, t, o in _agreement.CASES]
FLOOR.update({"icc": 1.0, "cohen_kappa": 1.0, "fleiss_kappa": 1.0, "power": 0.95})

# Bayesian mixed-effects model: optional libraries (cases with few draws, so that they run in seconds)
from statbench import bayesmixed as _bayes  # noqa: E402

BAYES = {"bayes_nested", "bayes_rm"}
if _bayes.available():
    CASES += json.loads((DATA.parent / "notebook_cases_bayes.json").read_text(encoding="utf-8"))
    FLOOR.update({k: 0.95 for k in BAYES})
OPTIONAL = set() if _bayes.available() else BAYES

_reports = {}


def _report(i):
    if i not in _reports:
        c = CASES[i]
        _reports[i] = nbcheck.compare(c["kind"], c["table"], c["options"])
    return _reports[i]


def test_every_analysis_has_notebook_code_and_a_case():
    assert set(server.ANALYSES) == set(nbcode.GENERATORS)
    assert set(nbcode.GENERATORS) - OPTIONAL == {c["kind"] for c in CASES}
    assert set(FLOOR) == set(nbcode.GENERATORS) - OPTIONAL


@pytest.mark.parametrize("i", range(len(CASES)), ids=lambda i: f"{CASES[i]['kind']}-{i}")
def test_notebook_reproduces_the_p_values(i):
    rep = _report(i)
    if rep.app_error:
        if not rbridge.capabilities()["available"]:
            pytest.skip("needs R")
        pytest.fail(f"the app refuses a recorded case: {rep.app_error}")
    assert rep.nb_error is None, f"{rep.nb_error}\n--- code ---\n{rep.code}"
    assert not rep.p_missing, "P values of the app the notebook does not compute:\n" + "\n".join(map(str, rep.p_missing)) + f"\n--- code ---\n{rep.code}"


@pytest.mark.parametrize("kind", sorted(set(nbcode.GENERATORS) - OPTIONAL))
def test_share_of_reproduced_numbers_does_not_fall(kind):
    reps = [_report(i) for i, c in enumerate(CASES) if c["kind"] == kind]
    reps = [r for r in reps if not r.app_error and not r.nb_error]
    total, missing = sum(len(r.numbers) for r in reps), [n for r in reps for n in r.missing]
    share = 1.0 if not total else 1 - len(missing) / total
    assert share >= FLOOR[kind] - 1e-9, (f"{kind}: the notebook reproduces {share:.3f} of the app's numbers, below the recorded {FLOOR[kind]}.\n"
                                         "Not reproduced (first 15):\n" + "\n".join(map(str, missing[:15])))


def test_one_notebook_with_several_tables_and_analyses_runs_as_a_file(tmp_path):
    """The .ipynb as written to disk: valid JSON in notebook format 4, and its cells run in order in one namespace."""
    picks = {}
    for c in CASES:
        picks.setdefault(c["kind"], c)
    kinds = ["two_group", "one_way", "two_way_anova", "linear_regression", "contingency", "survival", "multiple_regression", "nested"]
    project = {"name": "all", "tables": [], "analyses": []}
    for n, k in enumerate(kinds):
        project["tables"].append({**picks[k]["table"], "id": f"T{n}", "name": k})
        project["analyses"].append({"id": f"A{n}", "name": k, "kind": k, "tableId": f"T{n}", "options": picks[k]["options"]})
    lang.set("en")
    try:
        nb = notebook.build(project, "test")
    finally:
        lang.set("ja")
    path = tmp_path / "project.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    back = json.loads(path.read_text(encoding="utf-8"))
    assert back["nbformat"] == 4 and all(c["cell_type"] in ("code", "markdown") for c in back["cells"])
    code = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in back["cells"] if c["cell_type"] == "code"]
    uses_r = any("Rscript" in c for c in code[2:])  # then a cell that prints the versions of R and its packages follows the prelude
    assert len(code) == 1 + uses_r + 2 * len(kinds)  # the prelude, then one data cell and one analysis cell each
    ns, pool = {"__name__": "__main__"}, []
    import contextlib
    import io
    import warnings
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        for src in code:
            assert "statbench" not in src
            nbcheck._run_cell(src, ns, pool)
