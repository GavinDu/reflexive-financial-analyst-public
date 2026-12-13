"""Tests for the NautilusTrader engine adapter + sandbox wiring."""

from __future__ import annotations

import pandas as pd
import pytest

pytest.importorskip(
    "nautilus_trader", reason="nautilus_trader not installed (optional extra)"
)

from reflexive import backtest
from reflexive.bayes.investigate.store import Store
from reflexive.core import strategies
from reflexive.core.state import build_state_from_frames, make_synthetic_bars
from reflexive.research.nautilus import run_nautilus_backtest, walk_forward_nautilus
from reflexive.research.registry import (
    Registry,
    request_approval,
    run_promotion_protocol,
)


@pytest.fixture(scope="module")
def frames():
    return make_synthetic_bars(
        years=3, seed=21, asof="2026-12-04", equity_cent_grid=True
    )


@pytest.fixture(scope="module")
def state(frames):
    return build_state_from_frames(frames["close"], frames["volume"], frames["ohlc"])


@pytest.fixture(scope="module")
def weights(state):
    # Legacy trend research may short on bearish scenarios; this
    # event-driven adapter deliberately accepts only unlevered long-only
    # values until borrow/margin evidence exists.
    return (
        strategies.strategy_weekly_trend(state, ticker="SPY")
        .dropna(how="all")
        .clip(lower=0)
    )


def test_nautilus_run_sane(frames, weights):
    out = run_nautilus_backtest(
        frames["close"], weights, ohlc=frames["ohlc"], volume=frames["volume"]
    )
    assert len(out["returns"]) > 500
    assert out["returns"].notna().all()
    assert out["n_trades"] > 10
    assert out["equity"].iloc[0] == pytest.approx(1_000_000.0)
    # fills are real order states, not vectorized marks
    assert out["fills"] is not None and len(out["fills"]) > 0
    assert set(out["fills"]["status"].unique()) == {"FILLED"}
    assert len(out["fills"]) == out["stats"]["total_orders"] == out["n_trades"]
    assert out["native_submitted_orders_matched_report_rows"] is True
    assert out["native_final_orders_have_prior_target_coverage"] is True
    assert out["native_order_submission_timestamps_attested"] is False
    assert out["native_simulator_initiation_vs_target_clock_checked"] is True
    assert out["original_broker_initiation_clock_attested"] is False
    assert out["native_per_execution_fill_sequence_attested"] is False
    assert out["native_account_reconciled"] is True
    assert out["native_position_scope"] == "registered_target_instruments"
    assert set(out["native_positions_snapshot"]) == set(weights.columns)
    assert out["native_position_unregistered_source_symbols"] == [
        symbol for symbol in frames["close"].columns if symbol not in weights.columns
    ]
    assert out["liquidity_source_attested"] is False
    assert out["native_executions"] is not None
    assert len(out["native_executions"]) == len(out["fills"])


def test_nautilus_deterministic(frames, weights):
    # Determinism is measured on a funded synthetic execution path with
    # observed simulated volume. Missing volume is not a liquidity guarantee.
    a = run_nautilus_backtest(
        frames["close"], weights, ohlc=frames["ohlc"], volume=frames["volume"]
    )["returns"]
    b = run_nautilus_backtest(
        frames["close"], weights, ohlc=frames["ohlc"], volume=frames["volume"]
    )["returns"]
    pd.testing.assert_series_equal(a, b)


def test_nautilus_missing_and_supplied_zero_volume_fail_closed_distinctly():
    from reflexive.research.nautilus import NautilusOrderExecutionError

    idx = pd.bdate_range("2026-11-02", periods=5, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0, 103.0, 105.0]}, index=idx)
    targets = pd.DataFrame({"SPY": [0.25]}, index=idx[:1])
    rejected = {}
    for label, volume in (
        ("missing", None),
        ("provided_zero", pd.DataFrame({"SPY": [0] * len(idx)}, index=idx)),
    ):
        try:
            run_nautilus_backtest(
                close, targets, volume=volume, starting_balance=100_000.0, cost_bps=5.0
            )
        except NautilusOrderExecutionError as exc:
            rejected[label] = exc
        else:
            pytest.fail(f"{label} volume unexpectedly produced an executable order")

    assert rejected["missing"].volume_mode == "missing_unknown_no_liquidity"
    assert rejected["provided_zero"].volume_mode == "provided_all_zero"
    for exc in rejected.values():
        assert exc.order_report["status"].tolist() == ["REJECTED"]
        assert exc.order_report["filled_qty"].astype(str).tolist() == ["0"]
        assert exc.order_report["liquidity_side"].tolist() == ["NO_LIQUIDITY_SIDE"]
        assert exc.execution_report is not None and exc.execution_report.empty


def test_nautilus_close_only_missing_volume_requires_explicit_capacity_model():
    idx = pd.bdate_range("2026-11-02", periods=5, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0, 103.0, 105.0]}, index=idx)
    targets = pd.DataFrame({"SPY": [0.25]}, index=idx[:1])
    out = run_nautilus_backtest(
        close,
        targets,
        starting_balance=100_000.0,
        cost_bps=5.0,
        assumed_volume_per_bar=1_000_000,
    )

    assert out["volume_mode"] == "explicit_constant_model"
    assert out["assumed_volume_per_bar"] == 1_000_000
    assert out["ohlc_mode"] == "synthetic_close_only_flat_bar"
    assert out["market_ohlcv_source_attested"] is False
    assert out["liquidity_source_attested"] is False
    assert out["source_truth_attested"] is False
    assert out["security_settlement_mode"] == "synthetic_T_plus_1_observed_session"
    assert out["security_settlement_attested"] is False
    assert out["fills"]["status"].tolist() == ["FILLED"]
    assert out["native_account_reconciled"] is True
    assert out["native_fee_usd"].sum() == pytest.approx(12.52)
    assert out["native_cash_snapshot"]["balance_total_usd"] == pytest.approx(74_939.48)
    assert out["native_positions_snapshot"]["SPY"] == pytest.approx(248.0)


def test_nautilus_unfunded_target_remains_all_cash_without_order():
    idx = pd.bdate_range("2026-11-02", periods=4, tz="UTC")
    close = pd.DataFrame({"SPY": [100.0, 101.0, 102.0, 103.0]}, index=idx)
    targets = pd.DataFrame({"SPY": [1.0]}, index=idx[:1])
    out = run_nautilus_backtest(
        close,
        targets,
        starting_balance=50.0,
        cost_bps=5.0,
        assumed_volume_per_bar=1_000_000,
    )

    assert out["n_trades"] == 0
    assert out["fills"].empty
    assert isinstance(out["native_executions"], pd.DataFrame)
    assert len(out["native_executions"]) == 0
    assert out["equity"].eq(50.0).all()
    assert out["native_cash_snapshot"]["balance_total_usd"] == pytest.approx(50.0)
    assert out["native_positions_snapshot"]["SPY"] == pytest.approx(0.0)


def test_nautilus_divergence_is_descriptive_not_unproved_sharpe_parity(frames, weights):
    out = run_nautilus_backtest(
        frames["close"], weights, ohlc=frames["ohlc"], volume=frames["volume"]
    )
    vb = backtest(frames["close"], weights)
    r1 = vb["returns"].reindex(out["returns"].index).fillna(0)
    # Different order/cash/fee semantics are not a reason to force a
    # coincidental correlation or Sharpe tolerance into an approval rule.
    assert len(r1) == len(out["returns"])
    assert out["parity_certified"] is False
    assert out["source_truth_attested"] is False
    assert out["promotion_authorized"] is False
    assert out["broker_execution_allowed"] is False


def test_nautilus_multi_asset(frames, state):
    ix = frames["close"].index
    # Test the engine's fill path, not whether a particular research
    # strategy emits unsupported shorts or NaN indicator warm-up.
    w = pd.DataFrame(
        {"SPY": [0.2, 0.3, 0.1, 0.2], "GLD": [0.3, 0.1, 0.3, 0.4]},
        index=ix[[0, 70, 140, 210]],
    )
    out = run_nautilus_backtest(
        frames["close"], w, ohlc=frames["ohlc"], volume=frames["volume"]
    )
    assert out["n_trades"] > 0
    assert out["returns"].notna().all()
    assert out["broker_execution_allowed"] is False


def test_promotion_protocol_nautilus_engine(frames, tmp_path):
    reg = Registry(root=tmp_path / "research")
    cand = reg.register(
        name="nt weekly",
        kind="strategy",
        target="reflexive.core.strategies.strategy_weekly_trend",
        params={"ticker": "SPY"},
    )
    # The requested trend strategy can enter an explicit -100% short.
    # The pinned Nautilus EOD adapter does not model borrow/margin
    # liquidation and MUST refuse this proposed research workflow.
    with pytest.raises(ValueError, match="long-only"):
        run_promotion_protocol(
            cand.id,
            frames["close"],
            build_state_from_frames,
            reg,
            train_days=252,
            test_days=63,
            engine="nautilus",
            ohlc=frames["ohlc"],
            volume=frames["volume"],
        )
    store = Store(":memory:")
    try:
        with pytest.raises(ValueError, match="need 'backtested'"):
            request_approval(cand.id, reg, store, actor="test")
    finally:
        store.close()


def test_promotion_protocol_bad_engine(frames, tmp_path):
    reg = Registry(root=tmp_path / "research")
    cand = reg.register(
        name="bad engine",
        kind="strategy",
        target="reflexive.core.strategies.strategy_weekly_trend",
    )
    with pytest.raises(ValueError):
        run_promotion_protocol(
            cand.id, frames["close"], build_state_from_frames, reg, engine="quantum"
        )


def test_nautilus_sparse_signal_is_exactly_one_next_session_order():
    # A large later price movement must not silently convert a single EOD
    # target into continuous daily rebalancing in the native strategy.
    idx = pd.bdate_range("2026-03-02", periods=7, tz="UTC")
    px = pd.DataFrame(
        {"SPY": [100.0, 100.0, 150.0, 80.0, 130.0, 90.0, 100.0]}, index=idx
    )
    signals = pd.DataFrame({"SPY": [0.5]}, index=idx[:1])
    result = run_nautilus_backtest(
        px, signals, cost_bps=0.0, assumed_volume_per_bar=1_000_000
    )
    assert result["n_trades"] == 1
    assert len(result["fills"]) == 1
    assert result["returns"].iloc[0] == pytest.approx(0.0)
    # The entry session can bear modeled spread/execution cost, but cannot
    # harvest a positive pre-entry price move.
    assert -0.01 < result["returns"].iloc[1] <= 0.0
    assert result["broker_execution_allowed"] is False


def test_pinned_native_walk_forward_requires_one_persistent_account():
    # Real pinned NautilusTrader, not a fake: two train-end decisions in
    # one continuous CASH account. No daily target rebalance and no restart.
    idx = pd.bdate_range("2026-09-01", periods=10, tz="UTC")
    prices = pd.DataFrame(
        {"SPY": [100.0, 100.0, 100.0, 100.0, 100.0, 200.0, 80.0, 100.0, 150.0, 70.0]},
        index=idx,
    )

    def state_builder(train, volume, macro):
        return train

    def target(state):
        desired = 0.25 if state.index[-1] == idx[3] else 0.7
        return pd.DataFrame({"SPY": [desired]}, index=state.index[-1:])

    out = walk_forward_nautilus(
        prices,
        state_builder,
        target,
        train_days=4,
        test_days=3,
        starting_balance=100_000.0,
        cost_bps=0.0,
        assumed_volume_per_bar=1_000_000,
    )
    pd.testing.assert_index_equal(out["returns"].index, idx[4:10])
    assert out["n_folds"] == 2
    assert out["native_engine_runs"] == 1
    assert out["native_account_reconciled"] is True
    assert out["security_settlement_mode"] == "synthetic_T_plus_1_observed_session"
    assert out["security_settlement_attested"] is False
    assert [fold["signal_at"] for fold in out["folds"]] == [
        str(idx[3]),
        str(idx[6]),
    ]
    # Exactly one target per fold, possibly with a skipped/no-op native
    # order if an existing position already matches target rounding.
    assert out["stats"]["n_native_orders"] <= 2
    assert sum(f["n_trades"] for f in out["folds"]) == (out["stats"]["n_native_orders"])
    assert -0.001 < out["returns"].iloc[0] <= 0.0
    assert out["modeled_cross_fold_account_continuity"] is True
    assert out["cross_fold_account_continuity_verified"] is False
    assert out["economic_oos_promotion_eligible"] is False
    assert out["broker_execution_allowed"] is False


def test_point_in_time_vintage_clocks_align_when_walk_forward_slices_panels(frames):
    close = frames["close"].iloc[:252].copy()
    volume = frames["volume"].iloc[:252].copy()
    macro = frames["macro"].iloc[:252].copy()
    ohlc = {name: panel.iloc[:252].copy() for name, panel in frames["ohlc"].items()}

    state = build_state_from_frames(close, volume, ohlc, macro)

    assert state.close.index.equals(close.index.intersection(state.close.index))
    assert state.data_provenance["price_point_in_time_status"] == "synthetic_local_first_observed"
    assert state.data_provenance["price_source_use_receipts"]
