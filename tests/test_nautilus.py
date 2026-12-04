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
    # Legacy trend research may short on bearish scenarios; this
    # event-driven adapter deliberately accepts only unlevered long-only
    # values until borrow/margin evidence exists.
    return strategies.strategy_weekly_trend(state, ticker="SPY").dropna(
        how="all").clip(lower=0)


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
    assert len(out["fills"]) == out["stats"]["total_orders"] == out["n_trades"]
    assert out["native_submitted_orders_matched_report_rows"] is True
    assert out["native_final_orders_have_prior_target_coverage"] is True
    assert out["native_order_submission_timestamps_attested"] is False
    assert out["native_simulator_initiation_vs_target_clock_checked"] is True
    assert out["original_broker_initiation_clock_attested"] is False
    assert out["native_per_execution_fill_sequence_attested"] is False

    # These assertions execute against the *actual pinned v1 simulator*
    # on the native CI job; pure pandas fixtures alone cannot certify
    # native ReportProvider fields, account state or event clock behavior.
    receipts = out["native_individual_execution_reconciliation"]
    assert receipts["status"] == "MODEL_ONLY_EXECUTIONS_RECONCILED"
    assert receipts["n_orders"] == out["n_trades"]
    assert receipts["n_executions"] >= receipts["n_orders"]
    assert receipts["original_broker_receipts_attested"] is False
    assert receipts["modeled_commission_cash_ledger_reconciled"] is False
    assert out["native_individual_execution_source_clock_attested"] is False
    assert out["native_individual_execution_fees_reconciled"] is False

    research = out["native_individual_eod_cash_ledger"]
    assert research["broker_execution_allowed"] is False
    assert research["market_data_first_available_attested"] is False
    assert research["market_execution_prices_attested"] is False
    assert research["native_simulator_fee_ledger_reconciled"] is False
    assert research["n_individual_executions"] == receipts["n_executions"]
    if research["status"] == "MODEL_ONLY_EOD_CASH_LEDGER":
        assert research["research_eod_nav"].notna().all()
        assert research["economic_performance_certified"] is False
    else:
        assert research["status"].startswith("INCONCLUSIVE_")
        assert research["research_eod_nav"] is None
        assert research["research_eod_holdings"] is None


def test_nautilus_deterministic(frames, weights):
    # Determinism is measured on a funded synthetic execution path with
    # observed simulated volume. Missing volume is not a liquidity guarantee.
    a = run_nautilus_backtest(frames["close"], weights,
                              ohlc=frames["ohlc"],
                              volume=frames["volume"])["returns"]
    b = run_nautilus_backtest(frames["close"], weights,
                              ohlc=frames["ohlc"],
                              volume=frames["volume"])["returns"]
    pd.testing.assert_series_equal(a, b)


def test_nautilus_no_volume_ohlc_does_not_hide_unfunded_aggregate_fill(frames, weights):
    # This specific synthetic no-volume stream generates a June 18 modeled
    # gross+fee purchase of $1,000,023.73 on a $1m initial cash account.
    # Do not silently net away the intraday overdraw or drop failed orders.
    with pytest.raises(ValueError, match="exceeded available cash"):
        run_nautilus_backtest(frames["close"], weights,
                              ohlc=frames["ohlc"])


def test_nautilus_divergence_is_descriptive_not_unproved_sharpe_parity(frames, weights):
    out = run_nautilus_backtest(frames["close"], weights,
                                ohlc=frames["ohlc"], volume=frames["volume"])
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
    w = pd.DataFrame({"SPY": [0.2, 0.3, 0.1, 0.2],
                      "GLD": [0.3, 0.1, 0.3, 0.4]},
                     index=ix[[0, 70, 140, 210]])
    out = run_nautilus_backtest(frames["close"], w, ohlc=frames["ohlc"],
                                volume=frames["volume"])
    assert out["n_trades"] > 0
    assert out["returns"].notna().all()
    assert out["broker_execution_allowed"] is False


def test_promotion_protocol_nautilus_engine(frames, tmp_path):
    reg = Registry(root=tmp_path / "research")
    cand = reg.register(name="nt weekly", kind="strategy",
                        target="reflexive.core.strategies.strategy_weekly_trend",
                        params={"ticker": "SPY"})
    # The requested trend strategy can enter an explicit -100% short.
    # The pinned Nautilus EOD adapter does not model borrow/margin
    # liquidation and MUST refuse this proposed research workflow.
    with pytest.raises(ValueError, match="long-only"):
        run_promotion_protocol(
            cand.id, frames["close"], build_state_from_frames, reg,
            train_days=252, test_days=63, engine="nautilus",
            ohlc=frames["ohlc"], volume=frames["volume"])
    store = Store(":memory:")
    try:
        with pytest.raises(ValueError, match="need 'backtested'"):
            request_approval(cand.id, reg, store, actor="test")
    finally:
        store.close()


def test_promotion_protocol_bad_engine(frames, tmp_path):
    reg = Registry(root=tmp_path / "research")
    cand = reg.register(name="bad engine", kind="strategy",
                        target="reflexive.core.strategies.strategy_weekly_trend")
    with pytest.raises(ValueError):
        run_promotion_protocol(cand.id, frames["close"], build_state_from_frames,
                               reg, engine="quantum")


def test_nautilus_sparse_signal_is_exactly_one_next_session_order():
    # A large later price movement must not silently convert a single EOD
    # target into continuous daily rebalancing in the native strategy.
    idx = pd.bdate_range("2026-03-02", periods=7, tz="UTC")
    px = pd.DataFrame({"SPY": [100., 100., 150., 80., 130., 90., 100.]},
                      index=idx)
    signals = pd.DataFrame({"SPY": [0.5]}, index=idx[:1])
    result = run_nautilus_backtest(px, signals, cost_bps=0.)
    assert result["n_trades"] == 1
    assert len(result["fills"]) == 1
    assert result["returns"].iloc[0] == pytest.approx(0.)
    # The entry session can bear modeled spread/execution cost, but cannot
    # harvest a positive pre-entry price move.
    assert -0.01 < result["returns"].iloc[1] <= 0.
    assert result["broker_execution_allowed"] is False


def test_pinned_native_walk_forward_requires_one_persistent_account():
    # Real pinned NautilusTrader, not a fake: two train-end decisions in
    # one continuous CASH account. No daily target rebalance and no restart.
    idx = pd.bdate_range("2026-09-01", periods=10, tz="UTC")
    prices = pd.DataFrame(
        {"SPY": [100., 100., 100., 100., 100.,
                 200., 80., 100., 150., 70.]},
        index=idx,
    )

    def state_builder(train, volume, macro):
        return train

    def target(state):
        desired = .25 if state.index[-1] == idx[3] else .7
        return pd.DataFrame({"SPY": [desired]}, index=state.index[-1:])

    out = walk_forward_nautilus(
        prices, state_builder, target,
        train_days=4, test_days=3, starting_balance=100_000.,
        cost_bps=0.,
    )
    pd.testing.assert_index_equal(out["returns"].index, idx[4:10])
    assert out["n_folds"] == 2
    assert out["native_engine_runs"] == 1
    assert [fold["signal_at"] for fold in out["folds"]] == [
        str(idx[3]), str(idx[6]),
    ]
    # Exactly one target per fold, possibly with a skipped/no-op native
    # order if an existing position already matches target rounding.
    assert out["stats"]["n_native_orders"] <= 2
    assert sum(f["n_trades"] for f in out["folds"]) == (
        out["stats"]["n_native_orders"])
    assert -0.001 < out["returns"].iloc[0] <= 0.
    assert out["modeled_cross_fold_account_continuity"] is True
    assert out["cross_fold_account_continuity_verified"] is False
    assert out["economic_oos_promotion_eligible"] is False
    assert out["broker_execution_allowed"] is False
