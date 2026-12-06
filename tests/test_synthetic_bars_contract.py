"""Deterministic synthetic market-data contract tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from reflexive.core.state import make_synthetic_bars


def test_synthetic_bars_are_repeatable_for_fixed_seed_and_asof() -> None:
    kwargs = {
        "tickers": ["SYN_EQ_A", "SYN_BOND_B"],
        "years": 1,
        "seed": 20261206,
        "asof": "2026-12-04",
    }
    first = make_synthetic_bars(**kwargs)
    second = make_synthetic_bars(**kwargs)
    pd.testing.assert_frame_equal(first["close"], second["close"])
    pd.testing.assert_frame_equal(first["volume"], second["volume"])
    for field in ("Open", "High", "Low", "Close"):
        pd.testing.assert_frame_equal(
            first["ohlc"][field], second["ohlc"][field]
        )
    assert first["close"].index[-1] == pd.Timestamp("2026-12-04")
    assert first["close"].columns.tolist() == ["SYN_EQ_A", "SYN_BOND_B"]
    assert np.isfinite(first["close"].to_numpy(dtype=float)).all()
    assert np.isfinite(first["volume"].to_numpy(dtype=float)).all()
    assert (first["close"] > 0).all().all()
    assert (first["volume"] >= 0).all().all()


def test_synthetic_bars_seed_changes_values_but_not_calendar() -> None:
    common = {
        "tickers": ["SYN_EQ_A"],
        "years": 1,
        "asof": "2026-12-04",
    }
    first = make_synthetic_bars(**common, seed=101)
    second = make_synthetic_bars(**common, seed=202)
    pd.testing.assert_index_equal(first["close"].index, second["close"].index)
    assert not first["close"].equals(second["close"])
