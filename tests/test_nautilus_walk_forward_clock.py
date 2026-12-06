"""P65 quant challenger: native walk-forward clocks and fold economics.

Pure-contract tests also run when optional NautilusTrader is NOT installed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research import nautilus


def _fixture():
    index = pd.bdate_range("2026-09-01", periods=10, tz="UTC")
    prices = pd.DataFrame({"SPY": np.linspace(100.0, 110.0, 10)}, index=index)
    return index, prices


def test_native_walk_forward_uses_one_persistent_account(monkeypatch):
    # P65 timing regression now has one native call for all test folds.
    index, prices = _fixture()
    observed = []

    def builder(train, volume, macro):
        return train

    def target(state):
        return pd.DataFrame({"SPY": [0.5]}, index=state.index[-1:])

    def native(close, weights, **kwargs):
        observed.append((close.index.copy(), weights.copy()))
        nav = pd.Series([1_000.0] * len(close), index=close.index)
        return {
            "returns": nav.pct_change().fillna(0.0),
            "equity": nav,
            "fills": None,
            "n_trades": 0,
            "broker_execution_allowed": False,
            "native_submitted_orders_matched_report_rows": True,
        }

    monkeypatch.setattr(nautilus, "run_nautilus_backtest", native)
    out = nautilus.walk_forward_nautilus(
        prices,
        builder,
        target,
        train_days=4,
        test_days=3,
        starting_balance=1_000.0,
    )
    assert len(observed) == 1
    pd.testing.assert_index_equal(observed[0][0], index[3:])
    pd.testing.assert_index_equal(observed[0][1].index, index[[3, 6]])
    assert out["n_folds"] == 2
    assert len(out["returns"]) == 6
    pd.testing.assert_index_equal(out["returns"].index, index[4:10])
    assert out["daily_rebalance_assumed"] is False
    assert out["modeled_cross_fold_account_continuity"] is True
    assert out["cross_fold_account_continuity_verified"] is False
    assert out["economic_oos_promotion_eligible"] is False
    assert out["broker_execution_allowed"] is False


@pytest.mark.parametrize("step", [0, 1, 2, 4, -1, True, "3"])
def test_native_walk_forward_blocks_overlapping_gapped_or_untyped_folds(step):
    _, prices = _fixture()
    with pytest.raises(ValueError, match="nonoverlapping contiguous"):
        nautilus.walk_forward_nautilus(
            prices, None, None, train_days=4, test_days=3, step_days=step
        )


@pytest.mark.parametrize("train,test", [(True, 3), (4, False), (0, 3), (4, 1)])
def test_native_walk_forward_invalid_train_test_size_fails_before_engine(train, test):
    _, prices = _fixture()
    with pytest.raises(ValueError, match="train_days and test_days"):
        nautilus.walk_forward_nautilus(
            prices, None, None, train_days=train, test_days=test
        )


def test_native_walk_forward_refuses_pre_signal_pnl_and_wrong_sessions(monkeypatch):
    _idx, prices = _fixture()

    def stub(close, targets, **kwargs):
        nav = pd.Series([1_000.0] * len(close), index=close.index)
        return {
            "returns": pd.Series([0.02] + [0.0] * (len(close) - 1), index=close.index),
            "equity": nav,
            "fills": None,
            "n_trades": 0,
            "broker_execution_allowed": False,
            "native_submitted_orders_matched_report_rows": True,
        }

    monkeypatch.setattr(nautilus, "run_nautilus_backtest", stub)
    with pytest.raises(ValueError, match="pre-signal profit"):
        nautilus.walk_forward_nautilus(
            prices,
            lambda *a, **k: prices,
            lambda s: pd.DataFrame({"SPY": [0.3]}, index=s.index[-1:]),
            train_days=4,
            test_days=3,
        )


def test_native_walk_forward_rejects_unaligned_observation_panels():
    index, prices = _fixture()
    bad_volume = pd.DataFrame({"SPY": [100.0] * 10}, index=index + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="volume must align"):
        nautilus.walk_forward_nautilus(
            prices, None, None, train_days=4, test_days=3, volume=bad_volume
        )


def test_optimistic_quant_gates_cannot_promote_native_reset_cash_folds(
    tmp_path, monkeypatch
):
    # Adversarial challenger: even if all numerical risk/performance gates
    # report PASS, stitched native folds lack a continuous funded book.
    from reflexive.research import registry as registry_module
    from reflexive.research.registry import Registry
    from reflexive.research.risk import risk_report

    idx, prices = _fixture()
    registry = Registry(root=tmp_path / "research")
    candidate = registry.register(
        name="native noncontiguous capital",
        kind="strategy",
        target="reflexive.core.strategies.strategy_weekly_trend",
        params={"ticker": "SPY"},
    )
    heldout = pd.Series([0.0, 0.01, 0.02, 0.03, 0.01, 0.02], index=idx[4:10])

    def spoof_optimistic_native(*args, **kwargs):
        return {
            "returns": heldout,
            "risk": risk_report(heldout),
            "stats": {"total_return": 0.10, "n_days": 6, "n_folds": 2},
            "n_folds": 2,
            "cross_fold_account_continuity_verified": False,
        }

    monkeypatch.setattr(nautilus, "walk_forward_nautilus", spoof_optimistic_native)
    monkeypatch.setattr(
        registry_module,
        "_regime_labels",
        lambda close, build: pd.Series(["bull"] * len(close), index=close.index),
    )
    monkeypatch.setattr(
        registry_module,
        "promotion_gates",
        lambda *args: [
            {
                "gate": "fake_all_passed",
                "value": 10.0,
                "threshold": 1.0,
                "op": ">=",
                "passed": True,
            }
        ],
    )

    report = registry_module.run_promotion_protocol(
        candidate.id,
        prices,
        lambda *args: None,
        registry,
        train_days=4,
        test_days=3,
        engine="nautilus",
    )
    assert report["all_passed"] is False
    assert report["native_cross_fold_account_continuity_verified"] is False
    native_gates = [
        g
        for g in report["gates"]
        if g["gate"] == "native_cross_fold_account_continuity"
    ]
    assert len(native_gates) == 1 and native_gates[0]["passed"] is False
    assert report["paper_risk_on_allowed"] is False
    assert report["broker_execution_allowed"] is False
