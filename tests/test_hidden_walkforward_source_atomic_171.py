"""#171: no incomplete price evidence or overlapping hidden-factor OOS dates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.hidden.walkforward import (
    _validate_walk_forward_source,
    walk_forward_event_score,
)


def _prices(n=350):
    dates = pd.bdate_range("2022-01-03", periods=n, tz="UTC")
    matrix = np.arange(n, dtype=float) * 0.001
    return pd.DataFrame(
        {
            "GLD": 100 * np.exp(matrix + 0.02 * np.sin(np.arange(n) / 12)),
            "VOO": 100 * np.exp(matrix + 0.02 * np.cos(np.arange(n) / 7)),
            "TLT": 100 * np.exp(-matrix / 2 + 0.01 * np.sin(np.arange(n) / 3)),
        },
        index=dates,
    )


def _check(panel, **edits):
    args = {
        "horizon": 5,
        "step": 63,
        "n_factors": 2,
        "min_events": 3,
        "z_thresh": 2.5,
        "min_assets": 2,
        "shrink_k": 20.0,
    } | edits
    _validate_walk_forward_source(panel, "GLD", **args)


def test_clean_observation_panel_and_nonoverlap_protocol_are_accepted():
    assert _check(_prices()) is None
    assert _check(_prices(), horizon=21, step=21, shrink_k=None) is None


@pytest.mark.parametrize(
    "kind,pattern",
    [
        ("missing", "complete finite positive"),
        ("zero", "complete finite positive"),
        ("negative", "complete finite positive"),
        ("infinite", "complete finite positive"),
        ("boolean", "typed numeric"),
        ("numeric-string", "typed numeric"),
        ("duplicate-date", "ordered unique"),
        ("reversed-dates", "ordered unique"),
        ("two-bars-same-UTC-date", "one EOD observation"),
    ],
)
def test_invalid_source_denied_before_any_factor_fitting(kind, pattern, monkeypatch):
    panel = _prices()
    if kind == "missing":
        panel.iloc[200, 0] = np.nan
    elif kind == "zero":
        panel.iloc[200, 0] = 0
    elif kind == "negative":
        panel.iloc[200, 0] = -1.0
    elif kind == "infinite":
        panel.iloc[200, 0] = np.inf
    elif kind == "boolean":
        panel["GLD"] = panel["GLD"] > 0
    elif kind == "numeric-string":
        panel["GLD"] = panel["GLD"].astype(str)
    elif kind == "duplicate-date":
        panel.index = pd.DatetimeIndex([panel.index[0]] * len(panel))
    elif kind == "reversed-dates":
        panel = panel.iloc[::-1]
    else:
        index = list(panel.index)
        index[1] = index[0] + pd.Timedelta(hours=2)
        panel.index = pd.DatetimeIndex(index)
    from reflexive.research.hidden import factors

    monkeypatch.setattr(
        factors,
        "extract_latent_factors",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("PCA must not run on missing price")
        ),
    )
    with pytest.raises(ValueError, match=pattern):
        walk_forward_event_score(
            panel,
            "GLD",
            horizon=5,
            step=63,
            n_factors=2,
            min_events=3,
            min_assets=2,
            z_thresh=2.5,
        )


@pytest.mark.parametrize(
    "options",
    [
        {"horizon": 0},
        {"horizon": -5},
        {"horizon": True},
        {"horizon": "5"},
        {"step": 0},
        {"step": 4},
        {"step": True},
        {"step": "63"},
        {"n_factors": 0},
        {"n_factors": 4},
        {"n_factors": True},
        {"min_events": -1},
        {"min_assets": 0},
        {"min_assets": 4},
        {"z_thresh": -1.0},
        {"z_thresh": float("nan")},
        {"z_thresh": True},
        {"shrink_k": -20.0},
        {"shrink_k": 0.0},
        {"shrink_k": float("inf")},
        {"shrink_k": "20"},
    ],
)
def test_invalid_or_overlapping_hidden_oos_protocol_fails_closed(options):
    with pytest.raises(ValueError, match="invalid or overlapping"):
        _check(_prices(), **options)


def test_hidden_walkforward_cannot_reference_unobserved_target_asset():
    panel = _prices()
    with pytest.raises(ValueError, match="ordered unique"):
        _validate_walk_forward_source(
            panel,
            "BTC-USD",
            horizon=5,
            step=63,
            n_factors=2,
            min_events=3,
            min_assets=2,
            z_thresh=2.5,
            shrink_k=20.0,
        )
