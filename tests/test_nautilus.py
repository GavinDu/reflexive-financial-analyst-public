"""Tests for the NautilusTrader engine adapter + sandbox wiring."""
from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip("nautilus_trader",
                    reason="nautilus_trader not installed (optional extra)")

from reflexive import backtest
from reflexive.bayes.investigate.store import Store
from reflexive.research.nautilus import (run_nautilus_backtest,
                                       walk_forward_nautilus)
from reflexive.research.registry import (Registry, finalize_promotion, record_decision,
                                request_approval, run_promotion_protocol)
from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from reflexive.core import strategies


@pytest.fixture(scope="module")
def frames():
    return make_synthetic_bars(years=3, seed=21)


@pytest.fixture(scope="module")
def state(frames):
    return build_state_from_frames(frames["close"], frames["volume"],
                                   frames["ohlc"])


@pytest.fixture(scope="module")
def weights(state):
    return strategies.strategy_weekly_trend(state, ticker="SPY")


def test_nautilus_run_sane(frames, weights):
    out = run_nautilus_backtest(frames["close"], weights,
                                ohlc=frames["ohlc"], volume=frames["volume"])
    assert len(out["returns"]) > 500
    assert out["returns"].notna().all()
    assert out["n_trades"] > 10
    assert out["equity"].iloc[0] == pytest.approx(1_000_000.0)
    # fills are real order states, not vectorized marks
    assert out["fills"] is not None and len(out["fills"]) > 0
    assert set(out["fills"]["status"].unique()) == {"FILLED"}


def test_nautilus_deterministic(frames, weights):
    a = run_nautilus_backtest(frames["close"], weights,
                              ohlc=frames["ohlc"])["returns"]
    b = run_nautilus_backtest(frames["close"], weights,
                              ohlc=frames["ohlc"])["returns"]
    pd.testing.assert_series_equal(a, b)


def test_nautilus_parity_with_vectorized(frames, weights):
    out = run_nautilus_backtest(frames["close"], weights,
                                ohlc=frames["ohlc"], volume=frames["volume"])
    vb = backtest(frames["close"], weights)
    r1 = vb["returns"].reindex(out["returns"].index).fillna(0)
    corr = r1.corr(out["returns"])
    assert corr > 0.95, f"engine parity broke: corr={corr:.3f}"
    sh_n = out["returns"].mean() * 252 / (out["returns"].std() * 252 ** 0.5)
    assert abs(sh_n - vb["stats"]["sharpe"]) < 0.35


def test_nautilus_multi_asset(frames, state):
    w = strategies.strategy_monthly_macro_regime(state)
    out = run_nautilus_backtest(frames["close"], w, ohlc=frames["ohlc"],
                                volume=frames["volume"])
    assert out["n_trades"] > 5
    assert out["returns"].notna().all()


def test_promotion_protocol_nautilus_engine(frames, tmp_path):
    reg = Registry(root=tmp_path / "research")
    cand = reg.register(name="nt weekly", kind="strategy",
                        target="reflexive.core.strategies.strategy_weekly_trend",
                        params={"ticker": "SPY"})
    report = run_promotion_protocol(
        cand.id, frames["close"], build_state_from_frames, reg,
        train_days=252, test_days=63, engine="nautilus",
        ohlc=frames["ohlc"], volume=frames["volume"])
    assert report["engine"] == "nautilus"
    assert report["n_folds"] >= 3
    assert len(report["gates"]) == 6
    # approval gate still applies on the nautilus path
    store = Store(":memory:")
    request_approval(cand.id, reg, store, actor="test")
    record_decision(cand.id, reg, store, "approve", reviewer="Synthetic Investor")
    assert finalize_promotion(cand.id, reg, store).status == "promoted"
    store.close()


def test_promotion_protocol_bad_engine(frames, tmp_path):
    reg = Registry(root=tmp_path / "research")
    cand = reg.register(name="bad engine", kind="strategy",
                        target="reflexive.core.strategies.strategy_weekly_trend")
    with pytest.raises(ValueError):
        run_promotion_protocol(cand.id, frames["close"], build_state_from_frames,
                               reg, engine="quantum")
