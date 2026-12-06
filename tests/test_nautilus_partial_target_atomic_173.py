"""#173: unknown individual target != intentional zero-weight liquidation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research import nautilus


def _case():
    dates = pd.bdate_range("2026-11-02", periods=10, tz="UTC")
    close = pd.DataFrame(
        {
            "SPY": [100.0] * 10,
            "GLD": [150.0] * 10,
        },
        index=dates,
    )
    return dates, close


def _native_stub(calls):
    def native(close, targets, **kwargs):
        calls.append(targets.copy())
        nav = pd.Series([10000.0] * len(close), index=close.index)
        return {
            "returns": nav.pct_change().fillna(0.0),
            "equity": nav,
            "fills": None,
            "n_trades": 0,
            "broker_execution_allowed": False,
            "native_submitted_orders_matched_report_rows": True,
        }

    return native


def test_partial_nan_cannot_turn_into_gl_d_liquidation(monkeypatch):
    _, prices = _case()
    reached = []

    def invalid_target(state):
        return pd.DataFrame({"SPY": [0.4], "GLD": [np.nan]}, index=state.index[-1:])

    monkeypatch.setattr(
        nautilus, "run_nautilus_backtest", lambda *a, **kw: reached.append(True)
    )
    with pytest.raises(ValueError, match="partially unknown target weights"):
        nautilus.walk_forward_nautilus(
            prices,
            lambda train, volume, macro: train,
            invalid_target,
            train_days=4,
            test_days=3,
            starting_balance=10000.0,
        )
    assert reached == []


def test_fully_undefined_indicator_is_explicit_synthetic_cash_not_source_intent(
    monkeypatch,
):
    dates, prices = _case()
    calls = []
    monkeypatch.setattr(nautilus, "run_nautilus_backtest", _native_stub(calls))

    def no_signal(state):
        return pd.DataFrame({"SPY": [np.nan], "GLD": [np.nan]}, index=state.index[-1:])

    report = nautilus.walk_forward_nautilus(
        prices,
        lambda train, volume, macro: train,
        no_signal,
        train_days=4,
        test_days=3,
        starting_balance=10000.0,
    )
    assert len(calls) == 1
    assert calls[0].index.equals(dates[[3, 6]])
    assert (calls[0] == 0.0).all().all()
    assert report["n_undefined_signals_modeled_as_cash"] == 2
    assert all(
        f["all_undefined_signal_treated_as_synthetic_cash"] for f in report["folds"]
    )
    assert report["all_undefined_cash_policy_source_intent_attested"] is False
    assert report["broker_execution_allowed"] is False


def test_valid_two_asset_targets_remain_same_single_funded_engine(monkeypatch):
    _, prices = _case()
    calls = []
    monkeypatch.setattr(nautilus, "run_nautilus_backtest", _native_stub(calls))

    def valid(state):
        return pd.DataFrame({"SPY": [0.4], "GLD": [0.3]}, index=state.index[-1:])

    report = nautilus.walk_forward_nautilus(
        prices,
        lambda train, volume, macro: train,
        valid,
        train_days=4,
        test_days=3,
        starting_balance=10000.0,
    )
    assert len(calls) == 1
    assert calls[0]["SPY"].to_list() == [0.4, 0.4]
    assert calls[0]["GLD"].to_list() == [0.3, 0.3]
    assert report["n_undefined_signals_modeled_as_cash"] == 0
    assert report["native_engine_runs"] == 1
    assert report["economic_oos_promotion_eligible"] is False


@pytest.mark.parametrize(
    "bad",
    [
        "0.3",
        True,
        -0.01,
        float("inf"),
        1.2,
    ],
)
def test_invalid_final_fold_target_is_refused_before_native_engine(monkeypatch, bad):
    _, prices = _case()
    called = []
    monkeypatch.setattr(
        nautilus, "run_nautilus_backtest", lambda *a, **kw: called.append(True)
    )

    def target(state):
        return pd.DataFrame({"SPY": [bad], "GLD": [0.2]}, index=state.index[-1:])

    with pytest.raises(ValueError, match="target weights"):
        nautilus.walk_forward_nautilus(
            prices,
            lambda train, volume, macro: train,
            target,
            train_days=4,
            test_days=3,
            starting_balance=10000.0,
        )
    assert called == []
