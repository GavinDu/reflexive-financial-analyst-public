"""#151: benchmark OOS cannot silently delete source bars or invalid folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.baselines import ladder_samples, walk_forward_ladder


def _panels(n=850):
    idx = pd.bdate_range("2022-01-03", periods=n, tz="UTC")
    returns = 0.0002 + 0.004 * np.sin(np.arange(n) / 11)
    prices = pd.Series(100 * np.exp(np.cumsum(returns)), index=idx)
    vix = pd.Series(18.0 + np.sin(np.arange(n) / 13), index=idx)
    return prices, vix


def test_complete_baselines_retain_deterministic_research_only_scores():
    px, iv = _panels()
    a = walk_forward_ladder(px, iv, min_train=756)
    b = walk_forward_ladder(px, iv, min_train=756)
    pd.testing.assert_frame_equal(a["folds"], b["folds"], check_exact=True)
    for key in (
        "mean",
        "n_folds",
        "verdict",
        "candidate",
        "baseline",
        "mean_crps",
        "original_market_pit_attested",
        "broker_execution_allowed",
    ):
        assert a["comparison"][key] == b["comparison"][key]
    # Four folds are underpowered, so the CI is intentionally NaN. NaN !=
    # NaN under Python equality; that is NOT numerical nondeterminism.
    assert a["comparison"]["verdict"].startswith("INCONCLUSIVE")
    assert all(np.isnan(x) for x in a["comparison"]["ci"])
    assert all(np.isnan(x) for x in b["comparison"]["ci"])
    assert a["comparison"]["broker_execution_allowed"] is False
    assert a["comparison"]["original_market_pit_attested"] is False
    assert len(a["folds"]) > 0
    samples = ladder_samples(px, iv, px.index[756])
    assert all(np.isfinite(x).all() for x in samples.values())


@pytest.mark.parametrize(
    "kind,pattern",
    [
        ("missing-price", "complete finite positive"),
        ("zero-price", "complete finite positive"),
        ("negative-price", "complete finite positive"),
        ("infinite-price", "complete finite positive"),
        ("missing-iv", "same-session complete"),
        ("zero-iv", "same-session complete"),
        ("infinite-iv", "same-session complete"),
        ("missing-iv-row", "same-session complete"),
    ],
)
def test_no_missing_historical_stress_observation_may_be_skipped(kind, pattern):
    px, iv = _panels()
    if kind == "missing-price":
        px.iloc[500] = np.nan
    elif kind == "zero-price":
        px.iloc[500] = 0
    elif kind == "negative-price":
        px.iloc[500] = -1
    elif kind == "infinite-price":
        px.iloc[500] = np.inf
    elif kind == "missing-iv":
        iv.iloc[500] = np.nan
    elif kind == "zero-iv":
        iv.iloc[500] = 0
    elif kind == "infinite-iv":
        iv.iloc[500] = np.inf
    else:
        iv = iv.drop(iv.index[500])
    with pytest.raises(ValueError, match=pattern):
        ladder_samples(px, iv, px.index[756])
    with pytest.raises(ValueError, match=pattern):
        walk_forward_ladder(px, iv, min_train=756)


@pytest.mark.parametrize(
    "kind",
    [
        "price-strings",
        "price-bools",
        "vix-strings",
        "vix-bools",
        "duplicate-price-time",
        "reverse-vix-time",
        "mixed-timezone",
    ],
)
def test_untyped_or_conflicting_source_clocks_rejected(kind):
    px, iv = _panels()
    if kind == "price-strings":
        px = px.astype(str)
    elif kind == "price-bools":
        px = px > 100
    elif kind == "vix-strings":
        iv = iv.astype(str)
    elif kind == "vix-bools":
        iv = iv > 15
    elif kind == "duplicate-price-time":
        px.index = pd.DatetimeIndex([px.index[0]] * len(px))
    elif kind == "reverse-vix-time":
        iv = iv.iloc[::-1]
    else:
        iv.index = iv.index.tz_localize(None)
    with pytest.raises(ValueError, match="typed price and IV|clock awareness"):
        walk_forward_ladder(px, iv, min_train=756)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0},
        {"horizon": True},
        {"horizon": "21"},
        {"horizon": 253},
        {"min_train": True},
        {"min_train": 40},
        {"step": 0},
        {"step": 1},
        {"step": 20},
        {"step": True},
        {"step": "21"},
        {"candidate": "unregistered"},
    ],
)
def test_invalid_or_overlapping_baseline_protocol_is_not_scored(kwargs):
    px, iv = _panels()
    with pytest.raises(ValueError, match="baseline|unsupported"):
        walk_forward_ladder(px, iv, **kwargs)


def test_future_only_poison_cannot_modify_an_earlier_b0_b1_b2_forecast():
    px, iv = _panels()
    t = px.index[500]
    base = ladder_samples(px, iv, t, horizon=21)
    changed_px, changed_iv = px.copy(), iv.copy()
    changed_px.iloc[501:] *= 0.02
    changed_iv.iloc[501:] = 0
    future = ladder_samples(changed_px, changed_iv, t, horizon=21)
    for key in ("B0", "B1", "B2"):
        np.testing.assert_array_equal(base[key], future[key])
