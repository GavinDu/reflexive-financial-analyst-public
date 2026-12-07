"""P66: Nautilus single-funded-account walk-forward continuity.

Pure contracts exercise event scheduling even without optional Nautilus.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research import nautilus


def fixture():
    dates = pd.bdate_range("2026-09-01", periods=10, tz="UTC")
    return dates, pd.DataFrame({"SPY": np.arange(100.0, 110.0)}, index=dates)


def test_folds_use_one_funded_native_account_with_two_prior_instructions(monkeypatch):
    dates, close = fixture()
    calls = []
    train_windows = []

    def build_state(train, volume, macro):
        train_windows.append(train.index.copy())
        return train

    def weight_fn(state):
        # Deliberately increase allocation at the second fold.
        weight = 0.25 if state.index[-1] == dates[3] else 0.75
        return pd.DataFrame({"SPY": [weight]}, index=state.index[-1:])

    def one_engine_run(marks, signals, **kwargs):
        calls.append((marks.copy(), signals.copy(), kwargs))
        nav = pd.Series(
            [10_000.0, 9_999.0, 10_050.0, 10_025.0, 10_000.0, 10_100.0, 10_150.0],
            index=marks.index,
        )
        ret = nav.pct_change().fillna(0.0)
        fills = pd.DataFrame([{"ts_last": dates[4].value}, {"ts_last": dates[7].value}])
        return {
            "equity": nav,
            "returns": ret,
            "n_trades": 2,
            "fills": fills,
            "broker_execution_allowed": False,
            "native_submitted_orders_matched_report_rows": True,
        }

    monkeypatch.setattr(nautilus, "run_nautilus_backtest", one_engine_run)
    out = nautilus.walk_forward_nautilus(
        close,
        build_state,
        weight_fn,
        train_days=4,
        test_days=3,
        starting_balance=10000.0,
    )
    assert len(calls) == 1
    frame, signals, kwargs = calls[0]
    pd.testing.assert_index_equal(frame.index, dates[3:10])
    pd.testing.assert_index_equal(signals.index, dates[[3, 6]])
    assert signals.SPY.to_list() == pytest.approx([0.25, 0.75])
    assert kwargs["starting_balance"] == pytest.approx(10000.0)
    for j, window in enumerate(train_windows):
        pd.testing.assert_index_equal(window, dates[j * 3 : j * 3 + 4])
    assert out["n_folds"] == 2
    assert out["native_engine_runs"] == 1
    assert out["stats"]["n_native_orders"] == 2
    assert [f["n_trades"] for f in out["folds"]] == [1, 1]
    assert out["stats"]["total_return"] == pytest.approx(0.015)
    pd.testing.assert_index_equal(out["equity"].index, dates[4:10])
    assert out["equity"].iloc[-1] == pytest.approx(1.015)
    assert out["modeled_cross_fold_account_continuity"] is True
    assert out["cross_fold_account_continuity_verified"] is False
    assert out["economic_oos_promotion_eligible"] is False
    assert out["broker_execution_allowed"] is False


def test_strictly_prior_signals_and_nonoverlapping_folds_are_required():
    _, close = fixture()
    for bad in (0, 1, 2, 4, True, "3"):
        with pytest.raises(ValueError, match="nonoverlapping contiguous"):
            nautilus.walk_forward_nautilus(
                close, None, None, train_days=4, test_days=3, step_days=bad
            )


@pytest.mark.parametrize(
    "bad_mode",
    [
        "pre_signal_return",
        "wrong_native_index",
        "missing_nav",
        "nav_return_mismatch",
        "unreported_order",
        "forged_broker_permission",
        "all_cash_phantom_gain",
        "all_cash_phantom_loss",
    ],
)
def test_no_promotion_from_malformed_native_account_evidence(monkeypatch, bad_mode):
    dates, close = fixture()

    def builder(train, volume, macro):
        return train

    def target(train):
        return pd.DataFrame({"SPY": [0.25]}, index=train.index[-1:])

    def native(marks, weights, **kwargs):
        nav = pd.Series(np.full(len(marks), 10000.0), index=marks.index)
        rets = pd.Series(np.zeros(len(marks)), index=marks.index)
        out = {
            "equity": nav,
            "returns": rets,
            "fills": None,
            "n_trades": 0,
            "broker_execution_allowed": False,
            "native_submitted_orders_matched_report_rows": True,
        }
        if bad_mode == "pre_signal_return":
            out["returns"] = rets.copy()
            out["returns"].iloc[0] = 0.01
        elif bad_mode == "wrong_native_index":
            out["equity"] = nav.copy()
            out["equity"].index = dates[2:9]
        elif bad_mode == "missing_nav":
            out["equity"] = None
        elif bad_mode == "nav_return_mismatch":
            out["returns"] = rets.copy()
            out["returns"].iloc[2] = 0.2
        elif bad_mode == "all_cash_phantom_gain":
            out["equity"] = nav.copy()
            out["equity"].iloc[3:] = 10001.0
            out["returns"] = out["equity"].pct_change().fillna(0.0)
        elif bad_mode == "all_cash_phantom_loss":
            out["equity"] = nav.copy()
            out["equity"].iloc[3:] = 9999.0
            out["returns"] = out["equity"].pct_change().fillna(0.0)
        elif bad_mode == "unreported_order":
            out["n_trades"] = 1
        elif bad_mode == "forged_broker_permission":
            out["broker_execution_allowed"] = True
        return out

    monkeypatch.setattr(nautilus, "run_nautilus_backtest", native)
    with pytest.raises((ValueError, TypeError), match="Nautilus OOS"):
        nautilus.walk_forward_nautilus(
            close, builder, target, train_days=4, test_days=3
        )


def test_universe_drift_must_not_silently_orphan_old_holdings(monkeypatch):
    dates, close = fixture()
    close["GLD"] = 90.0

    def builder(train, *args, **kwargs):
        return train

    def weights(train):
        if train.index[-1] == dates[3]:
            return pd.DataFrame({"SPY": [0.5]}, index=train.index[-1:])
        return pd.DataFrame({"GLD": [0.5]}, index=train.index[-1:])

    monkeypatch.setattr(
        nautilus,
        "run_nautilus_backtest",
        lambda *a, **k: pytest.fail("invalid universe reached engine"),
    )
    with pytest.raises(ValueError, match="universe changed"):
        nautilus.walk_forward_nautilus(
            close, builder, weights, train_days=4, test_days=3
        )
