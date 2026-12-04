"""#203: native final-order clocks must be exact observed EOD bar events.

These are pure pandas contract tests: no optional native engine can be faked
into a verified broker execution by a same-day timestamp or a local hash.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from reflexive.research.engine_comparison import (
    _modeled_native_ledger, _native_final_source_bar_positions,
)


def _case():
    source = pd.bdate_range("2026-11-09", periods=6, tz="UTC") + (
        pd.Timedelta(hours=21))
    close = pd.DataFrame({"GLD": [100.0] * len(source)}, index=source)
    # One modeled BUY at the next source event, then a delayed modeled SELL
    # at another *observed* source event.
    fills = pd.DataFrame([
        {"ts_last": int(source[1].value), "status": "FILLED",
         "instrument_id": "GLD.SIM", "side": "BUY",
         "filled_qty": 1, "avg_px": 100.0},
        {"ts_last": int(source[3].value), "status": "FILLED",
         "instrument_id": "GLD.SIM", "side": "SELL",
         "filled_qty": 1, "avg_px": 100.0},
    ], index=pd.Index(["client-1", "client-2"], name="client_order_id"))
    return close, fills


def _report(close, fills):
    return {
        "equity": pd.Series(1000.0, index=close.index),
        "n_trades": len(fills), "fills": fills,
    }


def test_no_order_native_cash_cannot_accrue_unmodeled_profit_or_loss():
    close, _ = _case()
    stable = {
        "equity": pd.Series(1000.0, index=close.index),
        "n_trades": 0,
        "fills": pd.DataFrame(),
    }
    zero = _modeled_native_ledger(close, stable, 5.0)
    assert not zero["modeled_fee_fraction"].any()
    assert not zero["modeled_turnover_fraction"].any()
    assert not zero["modeled_held_weights"].to_numpy().any()

    for sign in (-1, 1):
        forged = {**stable, "equity": stable["equity"].copy()}
        forged["equity"].iloc[-1] += sign * 50
        with pytest.raises(ValueError, match="no-order cash NAV changes"):
            _modeled_native_ledger(close, forged, 5.0)


def test_native_final_clocks_match_exact_observed_eod_not_utc_date():
    close, fills = _case()
    positions = _native_final_source_bar_positions(close.index, fills)
    assert positions == [1, 3]
    modeled = _modeled_native_ledger(close, _report(close, fills), 5.0)
    weights = modeled["modeled_held_weights"]["GLD"]
    assert weights.iloc[0] == 0.0
    assert weights.iloc[1] == pytest.approx(0.1)
    assert weights.iloc[2] == pytest.approx(0.1)
    assert weights.iloc[3] == 0.0
    assert modeled["modeled_turnover_fraction"].iloc[1] == pytest.approx(.1)
    assert modeled["modeled_turnover_fraction"].iloc[3] == pytest.approx(.1)


def test_equivalent_timezone_aware_final_clock_is_accepted():
    close, fills = _case()
    # Force the target column to retain exact heterogeneous objects
    # *before* assigning a Timestamp, never lossy float epoch nanoseconds.
    fills["ts_last"] = fills["ts_last"].astype(object)
    fills.at["client-1", "ts_last"] = close.index[1].tz_convert(
        "America/New_York")
    assert _native_final_source_bar_positions(close.index, fills) == [1, 3]


@pytest.mark.parametrize("shift", [
    pd.Timedelta(nanoseconds=-1),
    pd.Timedelta(nanoseconds=1),
    pd.Timedelta(minutes=-1),
    pd.Timedelta(hours=-10),
    pd.Timedelta(hours=2),
])
def test_a_same_day_but_not_exact_source_bar_refuses_optimistic_exposure(shift):
    close, fills = _case()
    altered = fills.copy()
    altered.at["client-1", "ts_last"] = int((close.index[1] + shift).value)
    with pytest.raises(ValueError, match="exact observed source EOD bar"):
        _modeled_native_ledger(close, _report(close, altered), 0.0)


@pytest.mark.parametrize("invalid", [
    True, 1.8e18, "2026-11-10T21:00:00Z", pd.NaT,
    pd.Timestamp("2026-11-10T21:00:00"),
    np.float64(1.8e18),
])
def test_untyped_or_naive_timestamp_never_becomes_a_source_receipt(invalid):
    close, fills = _case()
    altered = fills.copy()
    altered["ts_last"] = altered["ts_last"].astype(object)
    altered.at["client-1", "ts_last"] = invalid
    with pytest.raises((TypeError, ValueError),
                       match="exact UTC nanoseconds|aware UTC clock"):
        _native_final_source_bar_positions(close.index, altered)


def test_native_reconciliation_rejects_cancelled_or_duplicate_final_orders():
    close, fills = _case()
    cancelled = fills.copy()
    cancelled.at["client-1", "status"] = "CANCELED"
    with pytest.raises(ValueError, match="canceled, duplicated or unfilled"):
        _modeled_native_ledger(close, _report(close, cancelled), 0.0)

    duplicate = fills.copy()
    duplicate.index = pd.Index(["same", "same"])
    with pytest.raises(ValueError, match="unique order identity"):
        _modeled_native_ledger(close, _report(close, duplicate), 0.0)


def test_unknown_session_and_naive_source_clock_fail_without_native_engine():
    close, fills = _case()
    unknown = fills.copy()
    unknown.at["client-1", "ts_last"] = int(
        (close.index[-1] + pd.Timedelta(days=1)).value)
    with pytest.raises(ValueError, match="exact observed source EOD bar"):
        _modeled_native_ledger(close, _report(close, unknown), 0.0)
    with pytest.raises(ValueError, match="aware source bars"):
        _native_final_source_bar_positions(
            close.index.tz_localize(None), fills)


@pytest.mark.parametrize("bad_id", ["", " ", 17, True, "x" * 129])
def test_final_report_must_have_real_bounded_client_order_identity(bad_id):
    close, fills = _case()
    malformed = fills.copy()
    malformed.index = pd.Index([bad_id, "client-2"])
    with pytest.raises(ValueError, match="bounded client order identity"):
        _native_final_source_bar_positions(close.index, malformed)


@pytest.mark.parametrize("invalid_field", ["filled_qty", "avg_px"])
def test_native_boolean_fill_amount_cannot_become_one_share_or_one_dollar(
        invalid_field):
    close, fills = _case()
    forged = fills.copy()
    forged[invalid_field] = forged[invalid_field].astype(object)
    forged.at["client-1", invalid_field] = True
    with pytest.raises(ValueError, match="invalid boolean native modeled fill"):
        _modeled_native_ledger(close, _report(close, forged), 0.0)


@pytest.mark.parametrize("invalid", [True, 2.0, "2", -1])
def test_native_report_count_must_be_a_nonnegative_integer(invalid):
    close, fills = _case()
    bad = _report(close, fills)
    bad["n_trades"] = invalid
    with pytest.raises(ValueError, match="integer final order count"):
        _modeled_native_ledger(close, bad, 0.0)


@pytest.mark.parametrize("bad_fee", [True, -1.0, 1001., float("nan")])
def test_cost_policy_cannot_convert_boolean_or_invalid_bps(bad_fee):
    close, fills = _case()
    with pytest.raises(ValueError, match="bounded numeric costs"):
        _modeled_native_ledger(close, _report(close, fills), bad_fee)


@pytest.mark.parametrize("bad_nav", [True, float("nan"), 0., -1.])
def test_modeled_nav_must_be_complete_positive_numeric(bad_nav):
    close, fills = _case()
    bad = _report(close, fills)
    nav = bad["equity"].astype(object)
    nav.iloc[2] = bad_nav
    bad["equity"] = nav
    with pytest.raises(ValueError, match="matched finite positive NAV"):
        _modeled_native_ledger(close, bad, 0.0)


@pytest.mark.parametrize("value", [0.5, 1.25, 2**53])
def test_equity_native_final_order_cannot_use_fractional_or_unrepresentable_lots(
        value):
    close, fills = _case()
    invalid = fills.copy()
    invalid.at["client-1", "filled_qty"] = value
    with pytest.raises(ValueError, match="invalid native final fill"):
        _modeled_native_ledger(close, _report(close, invalid), 0.0)


@pytest.mark.parametrize("field,value", [
    ("side", True),
    ("instrument_id", True),
    ("instrument_id", 123),
])
def test_native_final_order_side_and_instrument_cannot_be_coerced(
        field, value):
    close, fills = _case()
    invalid = fills.copy()
    invalid[field] = invalid[field].astype(object)
    invalid.at["client-1", field] = value
    with pytest.raises(ValueError, match="instrument/side must be typed"):
        _modeled_native_ledger(close, _report(close, invalid), 0.0)


def test_two_intraday_ticks_on_one_utc_date_are_not_two_eod_sessions():
    close, fills = _case()
    same_day = close.index[1] - pd.Timedelta(hours=2)
    index = close.index.insert(1, same_day)
    assert index.is_unique and index.is_monotonic_increasing
    with pytest.raises(ValueError, match="multiple bars per UTC session"):
        _native_final_source_bar_positions(index, fills)


@pytest.mark.parametrize("attack,expected", [
    ("off-bar-final", "exact observed source EOD bar"),
    ("created-after-fill", "preceded modeled order creation"),
    ("created-before-signal", "without prior eligible signal"),
    ("valid", None),
])
def test_full_comparator_rechecks_native_fill_and_initiation_clocks(
        monkeypatch, attack, expected):
    from importlib import import_module
    from reflexive.research.engine_comparison import run_engine_comparison

    close, fills = _case()
    targets = pd.DataFrame({"GLD": [0.5, 0.0]},
                           index=close.index[[0, 2]])
    changed = fills.copy()
    changed["ts_init"] = [int(close.index[1].value),
                          int(close.index[3].value)]
    if attack == "off-bar-final":
        changed.at["client-1", "ts_last"] = int(
            (close.index[1] + pd.Timedelta(seconds=1)).value)
    elif attack == "created-after-fill":
        changed.at["client-1", "ts_init"] = int(close.index[2].value)
    elif attack == "created-before-signal":
        changed.at["client-1", "ts_init"] = int(close.index[0].value)

    def modeled_engine(name):
        def run(p, w, *, cost_bps):
            nav = pd.Series(1000.0, index=p.index)
            zeros = pd.Series(0.0, index=p.index)
            positions = pd.DataFrame(0.0, index=p.index, columns=p.columns)
            out = {"returns": zeros, "equity": nav}
            if name == "canonical":
                out.update(held_weights=positions, fees=zeros, turnover=zeros)
            elif name == "vectorbt":
                out.update(modeled_held_weights=positions,
                           modeled_fee_fraction=zeros,
                           modeled_turnover_fraction=zeros,
                           stats={"n_orders": 0})
            else:
                out.update(n_trades=2, fills=changed,
                           execution_fidelity="fixture_unverified")
            return out
        return run

    modules = (
        ("reflexive.research.backtest", "backtest", "canonical"),
        ("reflexive.research.vectorbt_engine", "run_vectorbt_backtest",
         "vectorbt"),
        ("reflexive.research.nautilus", "run_nautilus_backtest", "nautilus"),
    )
    for module, name, engine in modules:
        monkeypatch.setattr(import_module(module), name, modeled_engine(engine))
    if expected is None:
        result = run_engine_comparison(close, targets, cost_bps=0.0)
        audit = result["comparison"][
            "native_final_order_source_bar_clock_audit"]
        assert audit["matched_next_actionable_order_initiations"] == 2
        assert audit["individual_native_fill_events_reconciled"] is False
        assert audit["multi_execution_timing_requires_issue_205"] is True
        assert result["comparison"]["broker_execution_allowed"] is False
    else:
        with pytest.raises(ValueError, match=expected):
            run_engine_comparison(close, targets, cost_bps=0.0)


def test_no_claim_that_native_final_order_reconciles_real_exchange_subfills():
    close, fills = _case()
    report = _modeled_native_ledger(close, _report(close, fills), 0.0)
    assert set(report) == {
        "modeled_held_weights",
        "modeled_fee_fraction",
        "modeled_turnover_fraction",
    }
    assert not {"original_broker_fills", "venue_queue_attested",
                "paper_risk_on_allowed"}.intersection(report)
