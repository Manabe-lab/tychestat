"""The nested t test on data where statsmodels' L-BFGS fit of the mixed model fails.

Before 2026-12-16 the fit was accepted although it had stopped at a between-subject variance of exactly 0 with an
infinite likelihood; the nested t test then gave a SEM of about 0.38 for these data instead of 1.639 (so a far too small P).
Reference: R 4.6.0, lme4 2.0.6, lmerTest 3.2.1 — lmer(y ~ trt + (1 | sub), REML = TRUE).
"""
import numpy as np
import pytest

from statbench import nbcode, nested


def _table():
    rng = np.random.default_rng(3)
    cols = [[[round(float(10 + 1.5 * j + b + rng.normal(0, 2)), 3) for _ in range(20)] for b in rng.normal(0, 1.0, 3)] for j in range(2)]
    return {"type": "nested", "groups": ["Control", "Drug"], "nrep": 3, "values": [[[cols[j][m][r] for m in range(3)] for j in range(2)] for r in range(20)]}


def test_nested_t_matches_lme4_when_lbfgs_fails():
    res = nested.nested(_table(), {})
    sec = res["sections"]
    assert sec[0]["rows"][0][1] == pytest.approx(0.578239451596, rel=1e-5)  # P value (df 4)
    diff, se = map(float, sec[1]["rows"][2][1].split(" ± "))
    assert diff == pytest.approx(0.9903833333, rel=1e-3) and se == pytest.approx(1.638868223, rel=1e-3)
    assert sec[2]["rows"][0][2] == pytest.approx(3.801067964, rel=1e-4)  # variance among subcolumns
    assert sec[2]["rows"][1][2] == pytest.approx(4.555312284, rel=1e-4)  # residual variance


def test_notebook_code_makes_the_same_refit():
    t = _table()
    ns = {}
    exec(nbcode.PRELUDE, ns)
    exec(nbcode.data_cell("t1", t), ns)
    exec(nbcode.GENERATORS["nested"]("t1", t, {}), ns)
    assert np.isfinite(ns["m"].llf)
    assert ns["p_value"] == pytest.approx(nested.nested(t, {})["sections"][0]["rows"][0][1], rel=1e-6)
