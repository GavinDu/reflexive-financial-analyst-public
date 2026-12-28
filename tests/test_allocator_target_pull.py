"""target_pull: weights answer a view in proportion to its size, and settle near the target
without one (issue: a 0.25%-a-year view used to swing a fund across its whole band, and with
no view the solver returned an arbitrary corner of the bands)."""

from itertools import pairwise

import numpy as np
import pytest

from reflexive.research.allocator import cvar_allocate
from rfa.allocate import apply as allocate

TARGET = np.array([0.0, 0.45, 0.43, 0.10, 0.02])  # CASH, stocks, bonds, gold, bitcoin
BAND, PULL = 0.05, 0.02
STEP = BAND / 5


def _scenarios(seed=7, months=146):
    rng = np.random.default_rng(seed)
    vol = np.array([0.0, 0.045, 0.015, 0.04, 0.20])
    return rng.normal(0.004, 1.0, (months, 5)) * vol


def _solve(mu, w_prev=None, pull=PULL, **kw):
    lo = np.clip(TARGET - BAND, 0, 1)
    hi = np.clip(TARGET + BAND, 0, 1)
    w_prev = np.array([1.0, 0, 0, 0, 0]) if w_prev is None else np.asarray(w_prev, float)
    extra = {} if pull is None else {"target": TARGET, "target_band": BAND, "target_pull": pull}
    return cvar_allocate(
        _scenarios(), np.asarray(mu, float), w_prev, np.array([0, 5e-4, 5e-4, 5e-4, 5e-4]),
        0.5, hi, w_min=lo, **extra, **kw,
    )


def test_no_view_settles_near_target():
    r = _solve([0.0] * 5)
    assert r is not None
    assert np.all(np.abs(r["w"] - TARGET) <= STEP + 1e-7), r["w"]


def test_view_moves_weight_in_proportion():
    moved = []
    for view in (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02):
        r = _solve([0, view, 0, 0, 0])
        moved.append(r["w"][1] - TARGET[1])
    assert all(b >= a - 1e-9 for a, b in pairwise(moved)), moved
    assert moved[1] <= 0.5 * BAND, moved  # a small view no longer takes the whole band
    assert moved[-1] >= 0.75 * BAND - 1e-9, moved  # a view equal to the pull nearly does


def test_without_pull_a_small_view_takes_the_whole_band():
    # The behaviour the option exists for, kept as the default.
    r = _solve([0, 0.0025, 0, 0, 0], pull=None)
    assert r["w"][1] == pytest.approx(TARGET[1] + BAND, abs=1e-7)


def test_drift_inside_the_first_step_does_not_trade():
    w_prev = TARGET + np.array([0.005, -0.005, 0.0, 0.0, 0.0])
    r = _solve([0.0] * 5, w_prev=w_prev)
    assert r["turnover"] == pytest.approx(0.0, abs=1e-7)


def test_costs_describe_only_the_trade():
    w_prev = TARGET + np.array([0.0, 0.04, -0.04, 0.0, 0.0])
    r = _solve([0.0] * 5, w_prev=w_prev, sell_cost=np.array([0, 0.001, 0, 0, 0]))
    sold = np.maximum(w_prev - r["w"], 0)
    assert r["tax_cost"] == pytest.approx(0.001 * sold[1], abs=1e-9)
    assert r["trading_cost"] == pytest.approx(5e-4 * np.abs(r["w"] - w_prev)[1:].sum(), abs=1e-9)


@pytest.mark.parametrize(
    "kw",
    [
        {"target": TARGET, "target_band": BAND},  # a mix without a pull
        {"target": TARGET, "target_band": BAND, "target_pull": 0.0},
        {"target": TARGET[:4], "target_band": BAND, "target_pull": PULL},
        {"target": TARGET * 2, "target_band": BAND, "target_pull": PULL},
        {"target": TARGET, "target_band": 0.0, "target_pull": PULL},
    ],
)
def test_bad_pull_inputs_are_refused(kw):
    with pytest.raises(ValueError):
        cvar_allocate(
            _scenarios(), np.zeros(5), np.array([1.0, 0, 0, 0, 0]), np.full(5, 5e-4),
            0.5, np.ones(5), **kw,
        )


def _doc(allocation):
    assets = ["CASH", "VT", "BND"]
    return {
        "book": {"positions": [{"ticker": a, "weight": float(a == "CASH")} for a in assets],
                 "total_market_value": 1.0},
        "policy": {"allocation": allocation},
        "strategic": {"assets": assets, "mu": [0.0, 0.01, 0.0]},
        "scenarios": {"assets": assets, "returns": _scenarios()[:, :3].tolist()},
    }


def test_pull_needs_a_target_mix():
    out = allocate(_doc({"es_budget": 0.5, "cost": [0, 5e-4, 5e-4], "target_pull": 0.02}))
    assert out["proposal"] == {"status": "not_ready", "reason_code": "invalid_allocation_policy"}


def test_pull_reaches_the_allocator():
    base = {"es_budget": 0.5, "cost": [0, 5e-4, 5e-4],
            "target_weights": {"CASH": 0.0, "VT": 0.6, "BND": 0.4}, "target_band": 0.05}
    jump = allocate(_doc(base))["proposal"]
    graded = allocate(_doc({**base, "target_pull": 0.02}))["proposal"]
    assert jump["status"] == graded["status"] == "candidate", (jump, graded)
    vt = jump["assets"].index("VT")
    assert jump["weights"][vt] == pytest.approx(0.65, abs=1e-7)
    assert 0.6 <= graded["weights"][vt] < 0.65
